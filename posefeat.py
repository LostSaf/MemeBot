"""
Pose representation and matching for meme-mirror -- 3D version.

Input is MediaPipe's `pose_world_landmarks`: the same 33 points as the 2D
output, but in metres with the hip midpoint at the origin. x follows the image
to the right, y points down, and z is depth (smaller = closer to the camera).
Because it is metric 3D, there is no aspect-ratio correction to get wrong and a
limb pointed at the camera keeps its full length instead of vanishing.

A pose feature has three parts, all expressed in a body-aligned frame
(lateral, axial, forward) so camera position and yaw drop out:

  bones    -- unit 3D direction of each limb segment. Invariant to translation,
              scale, limb length, and to the camera being off to one side.
  anchors  -- where each hand sits relative to its own shoulder, in arm
              lengths. Coarse "where is the hand" information that directions
              lack. Measured from the shoulder in arm units (not from the head
              in torso units) so that body proportions cancel out: short arms
              on a long torso otherwise put relaxed hands where hands-on-hips
              would be.
  contacts -- how close each hand is to the eyes and to the mouth, as a soft
              0..1 proximity. Thinking (fist at chin) and facepalm (palm over
              eyes) have nearly identical arm directions and hands only ~8cm
              apart; a linear anchor distance barely separates them, but a
              proximity that saturates near the face does. Contacts are
              weighted by how close the hand is in either pose, so they cost
              nothing for poses where the hands are nowhere near the face.

Distances are aggregated as a weighted RMS rather than a weighted mean, so one
badly-wrong limb dominates instead of being averaged away: a pose is wrong if
*any* limb is wrong.

All landmark indices follow MediaPipe's 33-point pose topology.
"""

from __future__ import annotations
import numpy as np

FEATURE_VERSION = 2   # bump when the feature layout changes; old indexes are refused

# ---------------------------------------------------------------- landmarks
NOSE = 0
L_EYE, R_EYE = 2, 5
MOUTH_L, MOUTH_R = 9, 10
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_PINKY, R_PINKY = 17, 18
L_INDEX, R_INDEX = 19, 20
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28

SHOULDER_MID = -1  # sentinel: computed, not a real landmark

# (name, start_idx, end_idx, weight)
# Arms carry nearly all the meme signal. Legs are deliberately weighted low:
# in standing meme poses they barely vary, so a high weight just dilutes the
# arm signal without adding discriminative power.
BONES = [
    ("l_upperarm", L_SHOULDER, L_ELBOW, 1.00),
    ("l_forearm",  L_ELBOW,    L_WRIST, 1.00),
    ("r_upperarm", R_SHOULDER, R_ELBOW, 1.00),
    ("r_forearm",  R_ELBOW,    R_WRIST, 1.00),
    ("l_thigh",    L_HIP,      L_KNEE,  0.25),
    ("r_thigh",    R_HIP,      R_KNEE,  0.25),
    ("l_shin",     L_KNEE,     L_ANKLE, 0.15),
    ("r_shin",     R_KNEE,     R_ANKLE, 0.15),
    ("head",       SHOULDER_MID, NOSE,  0.60),
]

BONE_NAMES = [b[0] for b in BONES]
N_BONES = len(BONES)
WEIGHTS = np.array([b[3] for b in BONES], dtype=np.float32)

# hand = knuckle centre (MediaPipe's index and pinky points sit near the
# knuckles). That is the part of the hand that actually touches the face.
HANDS = [(L_INDEX, L_PINKY, L_WRIST), (R_INDEX, R_PINKY, R_WRIST)]
ARM_ROOTS = [(L_SHOULDER, L_ELBOW), (R_SHOULDER, R_ELBOW)]
N_HANDS = 2
ANCHOR_WEIGHTS = np.array([1.0, 1.0], dtype=np.float32)
FACE_TARGETS = [(L_EYE, R_EYE), (MOUTH_L, MOUTH_R)]   # eyes, mouth
N_TARGETS = len(FACE_TARGETS)

# index remaps when mirroring left <-> right
_MIRROR_BONE = np.array([2, 3, 0, 1, 5, 4, 7, 6, 8], dtype=np.int32)
_MIRROR_HAND = np.array([1, 0], dtype=np.int32)

# A hand this far (in arm lengths) from its reference position scores the
# maximum anchor penalty of 1.0. Roughly a head-and-a-half of travel.
ANCHOR_SCALE = 0.5
# Contact proximity falls to 1/e at this distance (torso lengths, ~9cm).
CONTACT_RADIUS = 0.18

BONE_MIX = 1.0      # relative contribution of the bone term
ANCHOR_MIX = 0.85   # ...the anchor term
CONTACT_MIX = 2.0   # ...and the contact term (only active near the face)

MIN_TOTAL_WEIGHT = 1.6  # below this much visible evidence, refuse to score


# ---------------------------------------------------------------- extraction
def landmarks_to_arrays(world_landmarks, landmarks=None):
    """
    MediaPipe landmark lists -> (xyz (33,3) metres, vis (33,)).

    `world_landmarks` is result.pose_world_landmarks[i]. Visibility is taken
    from `landmarks` (result.pose_landmarks[i]) when given, since that is the
    list MediaPipe documents it on; world landmarks carry a copy in most builds.
    """
    xyz = np.array([[lm.x, lm.y, lm.z] for lm in world_landmarks], dtype=np.float32)
    src = landmarks if landmarks is not None else world_landmarks
    vis = np.array(
        [float(getattr(lm, "visibility", 0.0) or 0.0) for lm in src],
        dtype=np.float32,
    )
    if vis.max() <= 1e-6:  # some builds leave visibility at 0
        vis = np.ones(len(xyz), dtype=np.float32)
    return xyz, vis


def body_frame(xyz: np.ndarray):
    """
    Returns (origin, R (3x3, rows = lateral, axial, forward), torso_len) or None.

    axial   = hips -> shoulders ("up")
    lateral = subject's left -> right, from both hip and shoulder lines
    forward = the way the face points. Its sign comes from the nose rather than
              from a cross product, so the frame means the same anatomical
              thing whether or not the skeleton was mirrored on the way in
              (the app flips the webcam image; meme photos are not flipped).
    """
    hip_mid = (xyz[L_HIP] + xyz[R_HIP]) * 0.5
    sh_mid = (xyz[L_SHOULDER] + xyz[R_SHOULDER]) * 0.5
    up = sh_mid - hip_mid
    torso = float(np.linalg.norm(up))
    if torso < 1e-4:
        return None
    up = up / torso

    lat = (xyz[R_HIP] - xyz[L_HIP]) + (xyz[R_SHOULDER] - xyz[L_SHOULDER])
    lat = lat - np.dot(lat, up) * up
    n = float(np.linalg.norm(lat))
    if n < 1e-4:
        return None
    lat = lat / n

    fwd = np.cross(up, lat)
    if np.dot(xyz[NOSE] - sh_mid, fwd) < 0:
        fwd = -fwd
    return hip_mid, np.stack([lat, up, fwd]).astype(np.float32), torso


def extract_feature(xyz: np.ndarray, vis: np.ndarray):
    """Returns (feature_dict, ok)."""
    fr = body_frame(xyz)
    if fr is None:
        return None, False
    _, R, torso = fr
    sh_mid = (xyz[L_SHOULDER] + xyz[R_SHOULDER]) * 0.5

    bones = np.zeros((N_BONES, 3), dtype=np.float32)
    bconf = np.zeros(N_BONES, dtype=np.float32)
    for i, (_, s, e, _) in enumerate(BONES):
        if s == SHOULDER_MID:
            p0, c0 = sh_mid, min(vis[L_SHOULDER], vis[R_SHOULDER])
        else:
            p0, c0 = xyz[s], vis[s]
        v = xyz[e] - p0
        n = float(np.linalg.norm(v))
        if n < 0.05 * torso:
            continue  # collapsed joint; direction is meaningless
        bones[i] = R @ (v / n)
        bconf[i] = min(c0, vis[e])

    face = [(xyz[a] + xyz[b]) * 0.5 for a, b in FACE_TARGETS]
    fconf = [min(vis[a], vis[b]) for a, b in FACE_TARGETS]

    anchors = np.zeros((N_HANDS, 3), dtype=np.float32)
    aconf = np.zeros(N_HANDS, dtype=np.float32)
    contacts = np.zeros((N_HANDS, N_TARGETS), dtype=np.float32)
    cconf = np.zeros((N_HANDS, N_TARGETS), dtype=np.float32)
    for h, (ix, pk, wr) in enumerate(HANDS):
        hand = (xyz[ix] + xyz[pk]) * 0.5
        hconf = min(vis[ix], vis[pk], vis[wr])
        sh, el = ARM_ROOTS[h]
        reach = float(np.linalg.norm(xyz[el] - xyz[sh]) + np.linalg.norm(xyz[wr] - xyz[el])
                      + np.linalg.norm(hand - xyz[wr]))
        if reach > 1e-4:
            anchors[h] = (R @ (hand - xyz[sh])) / reach
            aconf[h] = min(hconf, vis[sh], vis[el])
        for t in range(N_TARGETS):
            d = float(np.linalg.norm(hand - face[t])) / torso
            contacts[h, t] = np.exp(-(d / CONTACT_RADIUS) ** 2)
            cconf[h, t] = min(hconf, fconf[t])

    torso_conf = float(min(vis[L_HIP], vis[R_HIP], vis[L_SHOULDER], vis[R_SHOULDER]))
    return {
        "bones": bones,
        "bconf": bconf * torso_conf,
        "anchors": anchors,
        "aconf": aconf * torso_conf,
        "contacts": contacts,
        "cconf": cconf * torso_conf,
    }, True


def mirror_feature(f: dict) -> dict:
    b = f["bones"][_MIRROR_BONE].copy()
    b[:, 0] *= -1.0
    a = f["anchors"][_MIRROR_HAND].copy()
    a[:, 0] *= -1.0
    return {
        "bones": b, "bconf": f["bconf"][_MIRROR_BONE].copy(),
        "anchors": a, "aconf": f["aconf"][_MIRROR_HAND].copy(),
        # face targets sit on the midline, so only the hands swap
        "contacts": f["contacts"][_MIRROR_HAND].copy(),
        "cconf": f["cconf"][_MIRROR_HAND].copy(),
    }


def average_features(fs):
    """Average several observations of one pose (used when recording)."""
    B = np.stack([f["bones"] for f in fs])
    BC = np.stack([f["bconf"] for f in fs])
    acc = (B * BC[:, :, None]).sum(axis=0)
    n = np.linalg.norm(acc, axis=1, keepdims=True)
    n[n < 1e-6] = 1.0
    mean = lambda k: np.stack([f[k] for f in fs]).mean(axis=0).astype(np.float32)
    return {
        "bones": (acc / n).astype(np.float32),
        "bconf": BC.mean(axis=0).astype(np.float32),
        "anchors": mean("anchors"), "aconf": mean("aconf"),
        "contacts": mean("contacts"), "cconf": mean("cconf"),
    }


def feature_evidence(f: dict) -> float:
    """How much visible signal this observation carries."""
    return float((WEIGHTS * f["bconf"]).sum())


# ---------------------------------------------------------------- serialize
def feature_to_json(f: dict) -> dict:
    return {k: np.asarray(v).tolist() for k, v in f.items()}


def feature_from_json(d: dict) -> dict:
    return {k: np.array(v, dtype=np.float32) for k, v in d.items()}


# ---------------------------------------------------------------- matching
def pose_distance(q: dict, r: dict) -> float:
    """
    Weighted RMS distance. 0 = identical. Roughly comparable in scale to the
    per-bone cosine distance of the worst-matching limb.
    Anything invisible in either pose contributes nothing.
    """
    wb = WEIGHTS * q["bconf"] * r["bconf"]
    db = 1.0 - np.sum(q["bones"] * r["bones"], axis=1)          # 0..2

    wa = ANCHOR_WEIGHTS * q["aconf"] * r["aconf"]
    da = np.linalg.norm(q["anchors"] - r["anchors"], axis=1) / ANCHOR_SCALE
    da = np.clip(da, 0.0, 1.0)   # cap so a wild outlier can't swamp everything

    # contact only counts where at least one of the two poses touches the face
    wc = q["cconf"] * r["cconf"] * np.maximum(q["contacts"], r["contacts"])
    dc = np.abs(q["contacts"] - r["contacts"])                  # 0..1

    if float(wb.sum()) < MIN_TOTAL_WEIGHT:
        return float("inf")
    total = float(BONE_MIX * wb.sum() + ANCHOR_MIX * wa.sum() + CONTACT_MIX * wc.sum())
    num = (BONE_MIX * float((wb * db * db).sum())
           + ANCHOR_MIX * float((wa * da * da).sum())
           + CONTACT_MIX * float((wc * dc * dc).sum()))
    return float(np.sqrt(num / total))


def best_distance(q: dict, r: dict, allow_mirror: bool = True) -> float:
    d = pose_distance(q, r)
    if allow_mirror:
        d = min(d, pose_distance(mirror_feature(q), r))
    return d


def rank(q: dict, entries):
    """entries: dicts with 'feat' and optional 'allow_mirror'.
    Returns [(index, distance), ...] sorted ascending."""
    out = [
        (i, best_distance(q, e["feat"], e.get("allow_mirror", True)))
        for i, e in enumerate(entries)
    ]
    out.sort(key=lambda t: t[1])
    return out
