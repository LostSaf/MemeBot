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

FEATURE_VERSION = 4   # bump when the feature layout or frame changes; old indexes are refused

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
MIN_OVERLAP = 1.2       # body visible in both poses before comparing bodies

# Shoulder-joint width -> torso-length units (hip-to-shoulder is ~1.4x the
# distance between MediaPipe's shoulder points). Keeps every "torso length"
# constant meaningful when the hips aren't visible.
TORSO_PER_SHOULDER = 1.4
# MediaPipe world landmarks have y pointing down, aligned with the camera.
CAMERA_UP = np.array([0.0, -1.0, 0.0], dtype=np.float32)


# ---------------------------------------------------------------- face
# MediaPipe Face Landmarker's 52 expression scores ("blendshapes"), minus
# `_neutral`. Each is 0..1: jawOpen, mouthSmileLeft, browInnerUp, ...
BLEND_NAMES = [
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft",
    "browOuterUpRight", "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight",
    "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight",
    "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft", "eyeSquintRight",
    "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft", "jawOpen", "jawRight",
    "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft",
    "mouthFrownRight", "mouthFunnel", "mouthLeft", "mouthLowerDownLeft",
    "mouthLowerDownRight", "mouthPressLeft", "mouthPressRight", "mouthPucker",
    "mouthRight", "mouthRollLower", "mouthRollUpper", "mouthShrugLower",
    "mouthShrugUpper", "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft",
    "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft",
    "noseSneerRight",
]
N_BLEND = len(BLEND_NAMES)
_BLEND_INDEX = {n: i for i, n in enumerate(BLEND_NAMES)}


def _mirror_name(n):
    return n.replace("Left", "#").replace("Right", "Left").replace("#", "Right")


_MIRROR_BLEND = np.array([_BLEND_INDEX[_mirror_name(n)] for n in BLEND_NAMES], np.int32)
# Gaze is mostly incidental -- you're looking at the screen -- so it counts
# for less than the expression itself. Side-eye memes still register.
BLEND_WEIGHTS = np.array([0.5 if n.startswith("eyeLook") else 1.0 for n in BLEND_NAMES],
                         dtype=np.float32)
FACE_FLOOR = 0.10   # scores below this are resting-face noise, not expression


def calibrate_face(face, baseline):
    """
    Expression scores are pitched differently for every face: one person's
    relaxed brows read 0.6 "raised", another's 0.05. Subtract this person's
    resting level, so a resting face is ~0 everywhere and only *changes* from
    it count. Plain subtraction, deliberately not rescaled back to 0..1: a
    score that rests high saturates near 1 when the expression is made, and
    stretching that remainder overshoots. Measured on a real session, the
    stretched version let more resting frames through (3.6% vs 2.4%) and
    recognised a shocked face less reliably.
    """
    if face is None or baseline is None:
        return face
    b = np.asarray(baseline, dtype=np.float32)
    return np.clip(face - b, 0.0, 1.0).astype(np.float32)


def face_vector(categories) -> np.ndarray:
    """Face Landmarker blendshapes (Category list, or (name, score) pairs) -> (N_BLEND,)."""
    v = np.zeros(N_BLEND, dtype=np.float32)
    for c in categories:
        name, score = (c.category_name, c.score) if hasattr(c, "category_name") else c
        i = _BLEND_INDEX.get(name)
        if i is not None:
            v[i] = float(score)
    return v


# ---------------------------------------------------------------- hands
# Hand Landmarker gives 21 points per hand. Each hand is reduced to a small,
# camera-independent description of its shape:
#   thumb..pinky -- how extended each finger is, 0 (curled) .. 1 (straight)
#   thumb_up     -- thumb direction, +1 pointing up, -1 down (thumbs up/down)
#   palm_facing  -- +1 palm toward the camera, -1 back of the hand
#   pinch        -- thumb tip touching index tip (OK sign)
HAND_DIMS = ["thumb", "index", "middle", "ring", "pinky", "thumb_up", "palm_facing", "pinch"]
N_HAND_DIM = len(HAND_DIMS)
HAND_DIM_WEIGHTS = np.array([1, 1, 1, 1, 1, 0.8, 0.5, 0.8], dtype=np.float32)
HAND_DIM_RANGE = np.array([1, 1, 1, 1, 1, 2, 2, 1], dtype=np.float32)
_FINGERS = [(5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)]


def hand_vector(w: np.ndarray, slot: int) -> np.ndarray:
    """
    w: (21,3) hand world landmarks (metres, camera-aligned, y down).
    slot: 0 = the pose's left hand, 1 = right. Needed only for the palm sign,
    which flips between a left and a right hand.
    """
    palm = float(np.linalg.norm(w[9] - w[0])) or 1e-3
    v = np.zeros(N_HAND_DIM, dtype=np.float32)
    # thumb: extended when its tip is far from the index knuckle
    v[0] = np.clip((np.linalg.norm(w[4] - w[5]) / palm - 0.35) / 0.5, 0, 1)
    for k, (mcp, pip, dip, tip) in enumerate(_FINGERS, start=1):
        chain = (np.linalg.norm(w[pip] - w[mcp]) + np.linalg.norm(w[dip] - w[pip])
                 + np.linalg.norm(w[tip] - w[dip]))
        straight = np.linalg.norm(w[tip] - w[mcp]) / max(chain, 1e-6)
        v[k] = np.clip((straight - 0.55) / 0.4, 0, 1)
    t = w[4] - w[2]
    v[5] = float(-t[1] / max(np.linalg.norm(t), 1e-6))           # y is down
    n = np.cross(w[5] - w[0], w[17] - w[0])
    nz = float(n[2] / max(np.linalg.norm(n), 1e-6))              # z is away
    v[6] = nz if slot == 0 else -nz
    v[7] = float(np.exp(-(np.linalg.norm(w[4] - w[8]) / palm / 0.35) ** 2))
    return v


SIGNATURE_LEVEL = 0.30  # a meme expression this strong is part of its signature
SIGNATURE_MIX = 1.0     # distance floor = this x the biggest missing signature piece

BODY_CONTEXT = 0.25  # body weight for face/hand memes: some context, not much
FACE_MIX = 1.5
HAND_MIX = 1.5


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


def body_frame(xyz: np.ndarray, vis: np.ndarray):
    """
    Returns (R (3x3, rows = lateral, axial, forward), scale) or None.

    axial   = hips -> shoulders ("up") when the hips are in frame. A laptop
              webcam usually sees only head, shoulders and arms, and then
              MediaPipe's hip positions are guesses; so as hip visibility
              drops, "up" blends toward the camera's own up axis instead.
              The two agree for someone upright in front of a level camera,
              which is how both webcam use and meme photos look.
    lateral = subject's left -> right, from the shoulder line (plus the hip
              line when the hips are visible)
    forward = the way the face points. Its sign comes from the nose rather than
              from a cross product, so the frame means the same anatomical
              thing whether or not the skeleton was mirrored on the way in
              (the app flips the webcam image; meme photos are not flipped).
    scale   = shoulder width, converted to roughly torso-length units, so it
              never depends on the hips either.
    """
    sh_lat = xyz[R_SHOULDER] - xyz[L_SHOULDER]
    width = float(np.linalg.norm(sh_lat))
    if width < 1e-4:
        return None
    scale = width * TORSO_PER_SHOULDER
    sh_mid = (xyz[L_SHOULDER] + xyz[R_SHOULDER]) * 0.5

    hip_w = float(np.clip((min(vis[L_HIP], vis[R_HIP]) - 0.3) / 0.4, 0.0, 1.0))
    up = CAMERA_UP.copy()
    lat = sh_lat / width
    if hip_w > 0:
        hip_up = sh_mid - (xyz[L_HIP] + xyz[R_HIP]) * 0.5
        n = float(np.linalg.norm(hip_up))
        if n > 1e-4:
            up = hip_w * hip_up / n + (1.0 - hip_w) * up
        hip_lat = xyz[R_HIP] - xyz[L_HIP]
        n = float(np.linalg.norm(hip_lat))
        if n > 1e-4:
            lat = lat + hip_w * hip_lat / n
    up = up / np.linalg.norm(up)

    lat = lat - np.dot(lat, up) * up
    n = float(np.linalg.norm(lat))
    if n < 1e-4:
        return None
    lat = lat / n

    fwd = np.cross(up, lat)
    if np.dot(xyz[NOSE] - sh_mid, fwd) < 0:
        fwd = -fwd
    return np.stack([lat, up, fwd]).astype(np.float32), scale


def empty_extras():
    return {
        "face": np.zeros(N_BLEND, np.float32), "fconf": np.zeros(1, np.float32),
        "hands": np.zeros((N_HANDS, N_HAND_DIM), np.float32),
        "hconf": np.zeros(N_HANDS, np.float32),
    }


def extract_feature(xyz, vis, face=None, hands=None):
    """
    Returns (feature_dict, ok).

    face:  (N_BLEND,) expression scores from face_vector(), or None
    hands: {slot: (N_HAND_DIM,) from hand_vector()}, slot 0 = left, 1 = right
    xyz may be None when no body was detected (a face-only meme); the body
    parts of the feature are then zero-confidence.
    """
    if xyz is None:
        f = {"bones": np.zeros((N_BONES, 3), np.float32), "bconf": np.zeros(N_BONES, np.float32),
             "anchors": np.zeros((N_HANDS, 3), np.float32), "aconf": np.zeros(N_HANDS, np.float32),
             "contacts": np.zeros((N_HANDS, N_TARGETS), np.float32),
             "cconf": np.zeros((N_HANDS, N_TARGETS), np.float32)}
        f.update(_extras(face, hands))
        return f, (face is not None or bool(hands))
    fr = body_frame(xyz, vis)
    if fr is None:
        return extract_feature(None, None, face, hands)
    R, torso = fr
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

    face_pts = [(xyz[a] + xyz[b]) * 0.5 for a, b in FACE_TARGETS]
    face_conf = [min(vis[a], vis[b]) for a, b in FACE_TARGETS]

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
            d = float(np.linalg.norm(hand - face_pts[t])) / torso
            contacts[h, t] = np.exp(-(d / CONTACT_RADIUS) ** 2)
            cconf[h, t] = min(hconf, face_conf[t])

    # Shoulders only: the hips are often out of frame at a desk, and the frame
    # no longer needs them. Leg bones still carry their own visibility.
    torso_conf = float(min(vis[L_SHOULDER], vis[R_SHOULDER]))
    f = {
        "bones": bones,
        "bconf": bconf * torso_conf,
        "anchors": anchors,
        "aconf": aconf * torso_conf,
        "contacts": contacts,
        "cconf": cconf * torso_conf,
    }
    f.update(_extras(face, hands))
    return f, True


def _extras(face, hands):
    e = empty_extras()
    if face is not None:
        e["face"][:] = face
        e["fconf"][0] = 1.0
    for slot, v in (hands or {}).items():
        e["hands"][slot] = v
        e["hconf"][slot] = 1.0
    return e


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
        "face": f["face"][_MIRROR_BLEND].copy(), "fconf": f["fconf"].copy(),
        "hands": f["hands"][_MIRROR_HAND].copy(), "hconf": f["hconf"][_MIRROR_HAND].copy(),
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
        "face": mean("face"), "fconf": mean("fconf"),
        "hands": mean("hands"), "hconf": mean("hconf"),
    }


def feature_evidence(f: dict) -> float:
    """How much visible body signal this observation carries."""
    return float((WEIGHTS * f["bconf"]).sum())


def usable(f: dict) -> bool:
    """Enough to match on: a visible body, or a face, or a hand."""
    return (feature_evidence(f) >= MIN_TOTAL_WEIGHT or float(f["fconf"][0]) > 0.5
            or float(f["hconf"].max()) > 0.5)


# ---------------------------------------------------------------- serialize
def feature_to_json(f: dict) -> dict:
    return {k: np.asarray(v).tolist() for k, v in f.items()}


def feature_from_json(d: dict) -> dict:
    f = empty_extras()
    f.update({k: np.array(v, dtype=np.float32) for k, v in d.items()})
    return f


# ---------------------------------------------------------------- matching
def pose_distance(q: dict, r: dict, use=("body",)) -> float:
    """
    Weighted RMS distance. 0 = identical. Roughly comparable in scale to the
    per-bone cosine distance of the worst-matching limb.
    Anything invisible in either pose contributes nothing.

    `use` says what the library entry is about: "body", "face", "hands", or a
    mix. Body always contributes, but only as light context (BODY_CONTEXT)
    for a pure face or hand meme. Face and hands only count when asked for, so
    your expression never gets in the way of a T-pose.
    """
    body_w = 1.0 if "body" in use else BODY_CONTEXT
    wb = WEIGHTS * q["bconf"] * r["bconf"]
    db = 1.0 - np.sum(q["bones"] * r["bones"], axis=1)          # 0..2
    # enough body visible in *both*: the overlap, not the product, of the two
    # confidences (a product squares a 0.7-visible meme into "not there")
    overlap = float((WEIGHTS * np.minimum(q["bconf"], r["bconf"])).sum())
    if "body" in use and overlap < MIN_OVERLAP:
        return float("inf")

    wa = ANCHOR_WEIGHTS * q["aconf"] * r["aconf"]
    da = np.linalg.norm(q["anchors"] - r["anchors"], axis=1) / ANCHOR_SCALE
    da = np.clip(da, 0.0, 1.0)   # cap so a wild outlier can't swamp everything

    # contact only counts where at least one of the two poses touches the face
    wc = q["cconf"] * r["cconf"] * np.maximum(q["contacts"], r["contacts"])
    dc = np.abs(q["contacts"] - r["contacts"])                  # 0..1

    total = body_w * float(BONE_MIX * wb.sum() + ANCHOR_MIX * wa.sum()
                           + CONTACT_MIX * wc.sum())
    num = body_w * (BONE_MIX * float((wb * db * db).sum())
                    + ANCHOR_MIX * float((wa * da * da).sum())
                    + CONTACT_MIX * float((wc * dc * dc).sum()))

    if "face" in use:
        if float(q["fconf"][0] * r["fconf"][0]) < 0.5:
            return float("inf")          # a face meme needs a face
        # an expression only counts where one of the two faces is showing it
        wf = BLEND_WEIGHTS * np.maximum(np.maximum(q["face"], r["face"]) - FACE_FLOOR, 0)
        df = np.abs(q["face"] - r["face"])
        total += FACE_MIX * float(wf.sum())
        num += FACE_MIX * float((wf * df * df).sum())
        # The meme's signature: every expression it shows strongly (gaze
        # included, at full weight) must be there in yours. The average above
        # lets one shared feature carry the match -- a pucker you make while
        # concentrating matched "pucker + eyes rolled up" -- so the biggest
        # missing piece sets a floor on the distance.
        sig = r["face"] >= SIGNATURE_LEVEL
        if sig.any():
            sig_miss = float(np.max(np.maximum(r["face"][sig] - q["face"][sig], 0)))
        else:
            sig_miss = 0.0
    else:
        sig_miss = 0.0

    if "hands" in use:
        hc = q["hconf"] * r["hconf"]
        if float(hc.max()) < 0.5:
            return float("inf")          # a hand meme needs at least one hand
        for h in range(N_HANDS):
            if hc[h] < 0.5:
                continue
            dh = np.abs(q["hands"][h] - r["hands"][h]) / HAND_DIM_RANGE
            total += HAND_MIX * float(HAND_DIM_WEIGHTS.sum())
            num += HAND_MIX * float((HAND_DIM_WEIGHTS * dh * dh).sum())

    if total < 1e-6:
        return float("inf")
    return max(float(np.sqrt(num / total)), SIGNATURE_MIX * sig_miss)


def best_distance(q: dict, r: dict, allow_mirror: bool = True, use=("body",)) -> float:
    d = pose_distance(q, r, use)
    if allow_mirror:
        d = min(d, pose_distance(mirror_feature(q), r, use))
    return d


# Accept a match below THRESHOLD, and only if it beats the runner-up by MARGIN.
# Both come from sweeping test_separability.py; see the README.
THRESHOLD = 0.40
MARGIN = 0.05
# When a body-only meme and a meme that also checks your hands or face fit
# equally well (pointing vs finger guns: same arm), the more specific one wins
# by this much per extra thing it checks -- the body-only meme simply can't see
# the difference. Hidden entries get no bonus.
SPECIFICITY_BONUS = 0.05


def rank(q: dict, entries):
    """entries: dicts with 'feat' and optional 'allow_mirror', 'use', 'hidden'.
    Returns [(index, score), ...] sorted ascending, where score is the
    distance minus any specificity bonus."""
    out = []
    q_body = feature_evidence(q) >= MIN_TOTAL_WEIGHT
    for i, e in enumerate(entries):
        use = e.get("use") or ("body",)
        if e.get("hidden") and "body" in use and feature_evidence(e["feat"]) < MIN_TOTAL_WEIGHT:
            # a `neutral` recorded sitting close to the camera has no body in it:
            # it can vouch for a resting face, but not for a body it never saw
            if q_body:
                out.append((i, float("inf")))
                continue
            use = tuple(u for u in use if u != "body") or ("face",)
        d = best_distance(q, e["feat"], e.get("allow_mirror", True), use)
        if not e.get("hidden"):
            d -= SPECIFICITY_BONUS * sum(1 for m in ("face", "hands") if m in use)
        out.append((i, d))
    out.sort(key=lambda t: t[1])
    return out
