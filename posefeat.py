"""
Pose representation and matching for meme-mirror.

A pose feature has two parts:

  bones   -- unit direction of each limb segment, in a torso-aligned frame.
             Invariant to translation, scale, camera distance and limb length.
  anchors -- where each wrist sits relative to the head, measured in torso
             lengths. Directions alone cannot tell "hand at chin" from "hand
             over eyes" from "hand at temple", because those three poses have
             nearly identical joint angles. The anchors carry that information.

Distances are aggregated as a weighted RMS rather than a weighted mean. With a
plain mean, one badly-wrong limb out of nine gets divided by the total weight
and nearly vanishes -- two poses differing by 70 degrees at one shoulder scored
0.107, inside the confusable band. RMS makes a single large error dominate,
which is the behaviour you want: a pose is wrong if *any* limb is wrong.

All landmark indices follow MediaPipe's 33-point pose topology.
"""

from __future__ import annotations
import numpy as np

# ---------------------------------------------------------------- landmarks
NOSE = 0
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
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

ANCHORS = [("l_hand", L_WRIST, 1.0), ("r_hand", R_WRIST, 1.0)]
N_ANCHORS = len(ANCHORS)
ANCHOR_WEIGHTS = np.array([a[2] for a in ANCHORS], dtype=np.float32)

# index remaps when mirroring left <-> right
_MIRROR_BONE = np.array([2, 3, 0, 1, 5, 4, 7, 6, 8], dtype=np.int32)
_MIRROR_ANCHOR = np.array([1, 0], dtype=np.int32)

# A hand this far (in torso lengths) from its reference position scores the
# maximum anchor penalty of 1.0. Roughly a head-and-a-half of travel.
ANCHOR_SCALE = 0.55

BONE_MIX = 1.0     # relative contribution of the bone term
ANCHOR_MIX = 0.85  # ...and the anchor term

MIN_TOTAL_WEIGHT = 1.6  # below this much visible evidence, refuse to score


# ---------------------------------------------------------------- extraction
def landmarks_to_arrays(landmarks, aspect: float):
    """
    Convert a MediaPipe NormalizedLandmark list -> (xy (33,2), vis (33,)).

    `aspect` is frame_width / frame_height. MediaPipe normalizes x and y to
    0..1 independently, so on a 16:9 frame the x axis is squashed relative to
    y. Multiplying x back by the aspect ratio restores square units. Skip this
    and every angle you compute is wrong -- and wrong by a different amount for
    your webcam than for the meme images, which is worse than useless.
    """
    xy = np.array([[lm.x, lm.y] for lm in landmarks], dtype=np.float32)
    xy[:, 0] *= aspect

    vis = np.array(
        [float(getattr(lm, "visibility", 0.0) or 0.0) for lm in landmarks],
        dtype=np.float32,
    )
    if vis.max() <= 1e-6:  # some builds leave visibility at 0
        inside = (
            (xy[:, 0] > -0.1 * aspect) & (xy[:, 0] < 1.1 * aspect)
            & (xy[:, 1] > -0.1) & (xy[:, 1] < 1.1)
        )
        vis = inside.astype(np.float32)
    return xy, vis


def extract_feature(xy: np.ndarray, vis: np.ndarray):
    """
    Returns (feature_dict, ok).

    Torso frame: origin at hip midpoint, +y along hips->shoulders ("up"),
    +x perpendicular (subject's image-right). Scale unit = torso length.
    """
    hip_mid = (xy[L_HIP] + xy[R_HIP]) * 0.5
    sh_mid = (xy[L_SHOULDER] + xy[R_SHOULDER]) * 0.5

    up = sh_mid - hip_mid
    torso = float(np.linalg.norm(up))
    if torso < 1e-4:
        return None, False
    up = up / torso
    right = np.array([-up[1], up[0]], dtype=np.float32)  # image y grows downward
    R = np.stack([right, up])  # rows -> (lateral, axial)

    bones = np.zeros((N_BONES, 2), dtype=np.float32)
    bconf = np.zeros(N_BONES, dtype=np.float32)
    for i, (_, s, e, _) in enumerate(BONES):
        if s == SHOULDER_MID:
            p0, c0 = sh_mid, min(vis[L_SHOULDER], vis[R_SHOULDER])
        else:
            p0, c0 = xy[s], vis[s]
        v = xy[e] - p0
        n = float(np.linalg.norm(v))
        if n < 0.05 * torso:
            continue  # foreshortened to nothing; direction is meaningless
        bones[i] = R @ (v / n)
        bconf[i] = min(c0, vis[e])

    # Hands relative to the head, in torso units.
    anchors = np.zeros((N_ANCHORS, 2), dtype=np.float32)
    aconf = np.zeros(N_ANCHORS, dtype=np.float32)
    for i, (_, idx, _) in enumerate(ANCHORS):
        anchors[i] = (R @ (xy[idx] - xy[NOSE])) / torso
        aconf[i] = min(vis[idx], vis[NOSE])

    torso_conf = float(min(vis[L_HIP], vis[R_HIP], vis[L_SHOULDER], vis[R_SHOULDER]))
    return {
        "bones": bones,
        "bconf": bconf * torso_conf,
        "anchors": anchors,
        "aconf": aconf * torso_conf,
    }, True


def mirror_feature(f: dict) -> dict:
    b = f["bones"][_MIRROR_BONE].copy()
    b[:, 0] *= -1.0
    a = f["anchors"][_MIRROR_ANCHOR].copy()
    a[:, 0] *= -1.0
    return {
        "bones": b, "bconf": f["bconf"][_MIRROR_BONE].copy(),
        "anchors": a, "aconf": f["aconf"][_MIRROR_ANCHOR].copy(),
    }


def average_features(fs):
    """Average several observations of one pose (used when recording)."""
    B = np.stack([f["bones"] for f in fs])
    BC = np.stack([f["bconf"] for f in fs])
    acc = (B * BC[:, :, None]).sum(axis=0)
    n = np.linalg.norm(acc, axis=1, keepdims=True)
    n[n < 1e-6] = 1.0
    return {
        "bones": (acc / n).astype(np.float32),
        "bconf": BC.mean(axis=0).astype(np.float32),
        "anchors": np.stack([f["anchors"] for f in fs]).mean(axis=0).astype(np.float32),
        "aconf": np.stack([f["aconf"] for f in fs]).mean(axis=0).astype(np.float32),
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
    Bones or anchors invisible in either pose contribute nothing.
    """
    wb = WEIGHTS * q["bconf"] * r["bconf"]
    db = 1.0 - np.sum(q["bones"] * r["bones"], axis=1)          # 0..2

    wa = ANCHOR_WEIGHTS * q["aconf"] * r["aconf"]
    da = np.linalg.norm(q["anchors"] - r["anchors"], axis=1) / ANCHOR_SCALE
    da = np.clip(da, 0.0, 1.0)   # cap so a wild outlier can't swamp everything

    total = float(BONE_MIX * wb.sum() + ANCHOR_MIX * wa.sum())
    if float(wb.sum()) < MIN_TOTAL_WEIGHT or total < 1e-6:
        return float("inf")

    num = BONE_MIX * float((wb * db * db).sum()) + \
        ANCHOR_MIX * float((wa * da * da).sum())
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
