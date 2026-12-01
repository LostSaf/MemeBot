#!/usr/bin/env python3
"""
Validate the matching math without a camera, a model file, or any meme images.

Builds synthetic 3D skeletons for the seed poses (in MediaPipe's world-landmark
convention), runs them through the real feature extractor, and prints the
distance matrix. Then perturbs each one -- landmark noise with extra depth
noise, different body proportions, the camera off to one side or above, and a
mirrored input -- to confirm it still ranks itself first by a healthy margin.

This tests the METRIC, not your library. It proves the features are invariant
to scale, proportion and viewpoint, and that poses which differ geometrically
also differ numerically. It cannot tell you whether your actual meme images or
recordings will separate -- only `indexer.py check` on real data can do that.
"""
import numpy as np
import posefeat as pf

RNG = np.random.default_rng(7)


# ------------------------------------------------------------- coordinates
# MediaPipe world landmarks: x = image right, y = down, z = away from camera,
# origin at the hip midpoint. For a subject facing the camera that makes their
# left +x, up -y and forward (toward the camera) -z. Everything below is
# written in body terms (left, up, forward) and converted once here.
def P(left, up, fwd):
    return np.array([left, -up, -fwd], dtype=np.float64)


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def arm_dir(side, out, up, fwd):
    """A limb direction given as (outward, up, forward) for either arm."""
    return unit(P(out if side == "L" else -out, up, fwd))


UPPER, FORE, KNUCKLE = 0.28, 0.26, 0.08   # metres


def base_body(torso=1.0):
    t = 0.50 * torso                       # hip-to-shoulder height
    return {
        pf.L_HIP: P(0.10, 0, 0), pf.R_HIP: P(-0.10, 0, 0),
        pf.L_SHOULDER: P(0.18, t, 0), pf.R_SHOULDER: P(-0.18, t, 0),
        pf.NOSE: P(0.0, t + 0.18, 0.10),
        pf.L_EYE: P(0.035, t + 0.21, 0.08), pf.R_EYE: P(-0.035, t + 0.21, 0.08),
        pf.MOUTH_L: P(0.025, t + 0.135, 0.085), pf.MOUTH_R: P(-0.025, t + 0.135, 0.085),
        7: P(0.075, t + 0.19, 0.0), 8: P(-0.075, t + 0.19, 0.0),     # ears
        pf.L_KNEE: P(0.11, -0.45, 0.02), pf.R_KNEE: P(-0.11, -0.45, 0.02),
        pf.L_ANKLE: P(0.11, -0.88, 0.0), pf.R_ANKLE: P(-0.11, -0.88, 0.0),
    }


FACE = (pf.NOSE, pf.L_EYE, pf.R_EYE, pf.MOUTH_L, pf.MOUTH_R, 7, 8)


def tilt_head(j, deg):
    """Pitch the head forward about the neck (facepalm drops the head)."""
    if not deg:
        return
    neck = (j[pf.L_SHOULDER] + j[pf.R_SHOULDER]) / 2 + P(0, 0.05, 0)
    th = np.deg2rad(deg)
    up, fwd = P(0, 1, 0), P(0, 0, 1)
    for k in FACE:
        v = j[k] - neck
        u, f = v @ up, v @ fwd
        j[k] = neck + (v - u * up - f * fwd) \
            + (u * np.cos(th) - f * np.sin(th)) * up \
            + (u * np.sin(th) + f * np.cos(th)) * fwd


def place_hand(j, side, wrist, hand_dir):
    """Index and pinky knuckles from the wrist and the direction of the hand."""
    side_axis = unit(np.cross(hand_dir, P(0, 0, 1)) if abs(hand_dir @ P(0, 0, 1)) < 0.9
                     else np.cross(hand_dir, P(0, 1, 0)))
    ix, pk = (pf.L_INDEX, pf.L_PINKY) if side == "L" else (pf.R_INDEX, pf.R_PINKY)
    j[ix] = wrist + KNUCKLE * hand_dir + 0.022 * side_axis
    j[pk] = wrist + (KNUCKLE - 0.01) * hand_dir - 0.022 * side_axis


def fk(j, side, upper_dir, fore_dir, arm=1.0):
    sh = j[pf.L_SHOULDER if side == "L" else pf.R_SHOULDER]
    el = sh + UPPER * arm * arm_dir(side, *upper_dir)
    fd = arm_dir(side, *fore_dir)
    wr = el + FORE * arm * fd
    j[pf.L_ELBOW if side == "L" else pf.R_ELBOW] = el
    j[pf.L_WRIST if side == "L" else pf.R_WRIST] = wr
    place_hand(j, side, wr, fd)


def ik(j, side, target, hand_dir, pole, arm=1.0):
    """
    Put the knuckles on `target` (a point on the face) and solve the elbow.
    `pole` is the rough direction the elbow points; it is what separates a
    salute (elbow out) from a facepalm (elbow down and forward).
    """
    a, b = UPPER * arm, FORE * arm
    sh = j[pf.L_SHOULDER if side == "L" else pf.R_SHOULDER]
    hd = arm_dir(side, *hand_dir)
    wr = target - KNUCKLE * hd
    d = wr - sh
    L = min(float(np.linalg.norm(d)), a + b - 1e-3)
    u = d / np.linalg.norm(d)
    pv = arm_dir(side, *pole)
    pv = unit(pv - (pv @ u) * u)
    x = (a * a - b * b + L * L) / (2 * L)
    el = sh + u * x + pv * np.sqrt(max(a * a - x * x, 0.0))
    wr = sh + u * L
    j[pf.L_ELBOW if side == "L" else pf.R_ELBOW] = el
    j[pf.L_WRIST if side == "L" else pf.R_WRIST] = wr
    place_hand(j, side, wr, hd)


def eyes(j):  return (j[pf.L_EYE] + j[pf.R_EYE]) / 2
def mouth(j): return (j[pf.MOUTH_L] + j[pf.MOUTH_R]) / 2


REST = ((0.12, -1, 0.02), (0.10, -1, 0.10))

# Each spec: per arm either ("fk", upper_dir, fore_dir) or
# ("ik", target(j) -> point, hand_dir, elbow_pole); plus optional head tilt.
SPECS = {
    # Hidden "no meme" class: just standing there. Without it, relaxed arms
    # sit only ~0.28 from hands_on_hips and idling would trigger that meme.
    "neutral":       {"L": ("fk",) + REST, "R": ("fk",) + REST},
    "t_pose":        {"L": ("fk", (1, 0, 0), (1, 0, 0)), "R": ("fk", (1, 0, 0), (1, 0, 0))},
    "arms_up":       {"L": ("fk", (0.05, 1, 0), (0.05, 1, 0)), "R": ("fk", (0.05, 1, 0), (0.05, 1, 0))},
    "arms_crossed":  {"L": ("fk", (0.05, -1, 0.45), (-1, 0.05, 0.25)),
                      "R": ("fk", (0.05, -1, 0.45), (-1, 0.05, 0.25))},
    "hands_on_hips": {"L": ("fk", (0.75, -0.65, -0.2), (-0.55, -0.8, 0.15)),
                      "R": ("fk", (0.75, -0.65, -0.2), (-0.55, -0.8, 0.15))},
    "flex":          {"L": ("fk", (1, 0.05, 0), (0, 1, 0)), "R": ("fk", (1, 0.05, 0), (0, 1, 0))},
    "bolt":          {"L": ("fk", (1, 1, 0.2), (1, 1, 0.2)),
                      "R": ("fk", (0.15, -1, 0.35), (-0.9, -0.35, 0.35))},
    "point_forward": {"L": ("fk", (0.1, 0.05, 1), (0.05, 0.05, 1)), "R": ("fk",) + REST},
    # the head-touch poses that 2D directions could barely separate
    "thinker":       {"L": ("ik", lambda j: mouth(j) + P(0, -0.055, 0.025),
                            (0, 1, 0.1), (0.15, -1, 0.6)),
                      "R": ("fk",) + REST},
    "facepalm":      {"L": ("ik", lambda j: eyes(j) + P(0, 0.02, 0.04),
                            (0, 1, -0.2), (0.4, -1, 0.6)),
                      "R": ("fk",) + REST, "tilt": 18},
    "salute":        {"L": ("ik", lambda j: j[pf.L_EYE] + P(0.045, 0.03, -0.01),
                            (-0.7, 0.4, 0.2), (1, -0.1, 0.1)),
                      "R": ("fk",) + REST},
}

# ---- face and hand memes ------------------------------------------------
# "face" is a dict of expression scores (MediaPipe blendshape names, 0..1).
# "hands" maps slot (0 = left, 1 = right) to the 8 hand values in
# posefeat.HAND_DIMS: thumb, index, middle, ring, pinky extension, thumb_up,
# palm_facing, pinch. "use" is what the meme is about.
CHEST = ((0.2, -1, 0.3), (0.1, 0.8, 0.8))          # forearm raised in front
FORWARD = ((0.1, 0.1, 1), (0.05, 0.25, 1))         # arm out toward the camera


def _face(**kw):
    return kw


SPECS.update({
    "shocked":       {"use": ["face"], "face": _face(jawOpen=.7, eyeWideLeft=.6, eyeWideRight=.6,
                      browInnerUp=.6, browOuterUpLeft=.5, browOuterUpRight=.5)},
    "side_eye":      {"use": ["face"], "face": _face(eyeLookOutLeft=.8, eyeLookInRight=.8,
                      browDownLeft=.3, mouthPressLeft=.3)},
    "smirk":         {"use": ["face"], "face": _face(mouthSmileLeft=.7, mouthDimpleLeft=.3,
                      cheekSquintLeft=.3)},
    "wink":          {"use": ["face"], "face": _face(eyeBlinkLeft=.9, eyeSquintLeft=.5,
                      mouthSmileLeft=.4, mouthSmileRight=.4)},
    "big_grin":      {"use": ["face"], "face": _face(mouthSmileLeft=.9, mouthSmileRight=.9,
                      cheekSquintLeft=.5, cheekSquintRight=.5, jawOpen=.3,
                      eyeSquintLeft=.4, eyeSquintRight=.4)},
    "disgust":       {"use": ["face"], "face": _face(noseSneerLeft=.6, noseSneerRight=.6,
                      mouthUpperUpLeft=.6, mouthUpperUpRight=.6, browDownLeft=.5,
                      browDownRight=.5)},
    "duck_face":     {"use": ["face"], "face": _face(mouthPucker=.9, mouthFunnel=.3)},
    "angry":         {"use": ["face"], "face": _face(browDownLeft=.8, browDownRight=.8,
                      mouthPressLeft=.5, mouthPressRight=.5, eyeSquintLeft=.4,
                      eyeSquintRight=.4)},
    "sad":           {"use": ["face"], "face": _face(mouthFrownLeft=.7, mouthFrownRight=.7,
                      browInnerUp=.6, mouthShrugLower=.4)},
    "puffed_cheeks": {"use": ["face"], "face": _face(cheekPuff=.8, mouthClose=.3)},

    "thumbs_up":     {"use": ["hands"], "L": ("fk",) + CHEST, "hands": {0: [1, 0, 0, 0, 0, 1, 0, 0]}},
    "thumbs_down":   {"use": ["hands"], "L": ("fk",) + CHEST, "hands": {0: [1, 0, 0, 0, 0, -1, 0, 0]}},
    "peace":         {"use": ["hands"], "L": ("fk",) + CHEST, "hands": {0: [0, 1, 1, 0, 0, 0, 1, 0]}},
    "ok_hand":       {"use": ["hands"], "L": ("fk",) + CHEST, "hands": {0: [.5, .3, 1, 1, 1, .3, 1, 1]}},
    "rock_on":       {"use": ["hands"], "L": ("fk",) + CHEST, "hands": {0: [0, 1, 0, 0, 1, 0, 1, 0]}},
    "finger_guns":   {"use": ["hands"], "L": ("fk",) + FORWARD, "hands": {0: [1, 1, 0, 0, 0, 1, 0, 0]}},
    "talk_to_hand":  {"use": ["hands", "body"], "L": ("fk",) + FORWARD,
                      "hands": {0: [1, 1, 1, 1, 1, .2, 1, 0]}},
    "shush":         {"use": ["body", "hands"],
                      "L": ("ik", lambda j: mouth(j) + P(0, 0.0, 0.04), (0, 1, 0.1), (0.15, -1, 0.6)),
                      "hands": {0: [0, 1, 0, 0, 0, 0, 0, 0]}},
    "mind_blown":    {"use": ["body", "face"],
                      "L": ("ik", lambda j: j[pf.L_EYE] + P(0.05, 0.03, -0.01), (0, 1, 0), (1, -0.3, 0.2)),
                      "R": ("ik", lambda j: j[pf.R_EYE] + P(-0.05, 0.03, -0.01), (0, 1, 0), (1, -0.3, 0.2)),
                      "face": _face(jawOpen=.6, eyeWideLeft=.5, eyeWideRight=.5, browInnerUp=.5)},
})
SPECS["neutral"]["use"] = ["body", "face"]   # a resting face is part of "no meme"

NO_MIRROR = {"bolt"}


def skeleton(name, arm=1.0, torso=1.0):
    spec = SPECS[name]
    j = base_body(torso)
    tilt_head(j, spec.get("tilt", 0))
    for side in ("L", "R"):
        s = spec.get(side, ("fk",) + REST)
        if s[0] == "fk":
            fk(j, side, s[1], s[2], arm)
        else:
            ik(j, side, s[1](j), s[2], s[3], arm)
    xyz = np.zeros((33, 3), np.float32)
    for k, v in j.items():
        xyz[k] = v
    return xyz


POSES = {name: skeleton(name) for name in SPECS}


def rot(yaw_deg, pitch_deg):
    y, p = np.deg2rad(yaw_deg), np.deg2rad(pitch_deg)
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    return (Rx @ Ry).astype(np.float32)


LOWER_BODY = (pf.L_HIP, pf.R_HIP, pf.L_KNEE, pf.R_KNEE, pf.L_ANKLE, pf.R_ANKLE)


def face_of(name, noise=0.0, rng=RNG):
    """Expression vector for a spec (resting face if it has none), with noise."""
    v = np.zeros(pf.N_BLEND, np.float32)
    for k, val in SPECS[name].get("face", {}).items():
        v[pf.BLEND_NAMES.index(k)] = val
    if noise:
        v = v + rng.normal(0, noise, v.shape).astype(np.float32)
    return np.clip(v, 0, 1)


def resting_face(rng=RNG):
    """What a face does while you're concentrating on something else: a bit of
    everything, nothing much, and gaze wandering toward the screen."""
    v = rng.uniform(0, 0.12, pf.N_BLEND).astype(np.float32)
    for k in ("eyeLookDownLeft", "eyeLookDownRight"):
        v[pf.BLEND_NAMES.index(k)] = rng.uniform(0.1, 0.45)
    return v


def hands_of(name, noise=0.0, rng=RNG):
    out = {}
    for slot, vals in SPECS[name].get("hands", {}).items():
        v = np.array(vals, np.float32)
        if noise:
            v = v + rng.normal(0, noise, v.shape).astype(np.float32)
            v[:5] = np.clip(v[:5], 0, 1)
            v[5:7] = np.clip(v[5:7], -1, 1)
            v[7] = np.clip(v[7], 0, 1)
        out[slot] = v
    return out


def seed_feature(name):
    """The library entry `indexer.py seed` writes for a spec."""
    face = face_of(name)
    return feat_of(POSES[name], face=face, hands=hands_of(name))


def feat_of(xyz, jitter=0.0, yaw=0.0, pitch=0.0, reflect=False, hide_hips=False,
            rng=RNG, face=None, hands=None):
    """
    jitter is in metres; depth gets twice as much, because monocular depth is
    MediaPipe's least reliable axis. reflect mirrors the image without
    relabelling sides -- what happens to a skeleton whose handedness convention
    differs (e.g. synthetic vs. webcam), which the body frame must absorb.
    hide_hips is the laptop-webcam case: hips and legs out of frame, so their
    visibility is ~0 and MediaPipe's positions for them are guesses.
    """
    x = xyz.copy()
    vis = np.ones(33, np.float32)
    if hide_hips:
        for k in LOWER_BODY:
            vis[k] = 0.01
            x[k] += rng.normal(0, 0.10, 3).astype(np.float32)
    if yaw or pitch:
        x = x @ rot(yaw, pitch).T
    if reflect:
        x[:, 0] *= -1
    if jitter:
        x = x + rng.normal(0, jitter, x.shape).astype(np.float32) * np.array([1, 1, 2], np.float32)
    f, ok = pf.extract_feature(x, vis, face, hands)
    assert ok
    return f


CONDITIONS = [
    # label,                        jitter, arm,  torso, yaw, pitch, reflect, hide_hips
    ("light noise",                  0.008, 1.00, 1.00,   0,   0, False, False),
    ("short arms, long torso",       0.015, 0.85, 1.12,   0,   0, False, False),
    ("long arms, short torso",       0.020, 1.15, 0.90,   0,   0, False, False),
    ("camera 30deg to the side",     0.015, 1.00, 1.00,  30,   0, False, False),
    ("camera above, 20deg down",     0.015, 1.00, 1.00,   0,  20, False, False),
    ("mirrored handedness",          0.015, 1.00, 1.00,   0,   0, True,  False),
    ("hips out of frame (laptop)",   0.015, 1.00, 1.00,   0,   0, False, True),
    ("hips out, camera 10deg below", 0.015, 0.92, 1.05,  10, -10, False, True),
    ("heavy noise",                  0.030, 0.92, 1.05, -15,  10, False, False),
]
TRIALS = 20


def query(name, xyz, jit, yaw, pitch, refl, hide, rng=RNG):
    """A noisy live observation of `name`. Every query has a face -- a webcam
    always sees one -- so body poses carry a random resting face, and face
    and hand memes get noise on their expressions and fingers too."""
    noise = 0.03 + 3 * jit
    spec = SPECS[name]
    face = face_of(name, noise, rng) if "face" in spec else resting_face(rng)
    return feat_of(xyz, jit, yaw, pitch, refl, hide, rng=rng, face=face,
                   hands=hands_of(name, noise, rng))


def library():
    ids = list(SPECS)
    entries = [{"id": i, "feat": seed_feature(i), "allow_mirror": i not in NO_MIRROR,
                "use": SPECS[i].get("use", ["body"])} for i in ids]
    return ids, entries


def calibration_check(ids, entries, hidden, trials=200, rng=RNG):
    """
    A face whose *resting* scores are high -- brows reading ~0.6 "raised", as
    measured on a real webcam session -- sitting still in the neutral pose.
    Uncalibrated, that resting face drifts toward the brow-raising memes;
    calibrated against its own baseline it should trigger nothing. Also checks
    that a real expression still comes through after calibration.
    """
    bias = np.zeros(pf.N_BLEND, np.float32)
    for k, v in (("browOuterUpLeft", .65), ("browInnerUp", .6), ("browOuterUpRight", .5),
                 ("eyeLookDownLeft", .3), ("eyeLookDownRight", .3)):
        bias[pf.BLEND_NAMES.index(k)] = v
    xyz = skeleton("neutral")

    def shows(raw, baseline):
        f = feat_of(xyz, 0.01, rng=rng, face=pf.calibrate_face(raw, baseline))
        r = pf.rank(f, entries)
        top, d0, d1 = ids[r[0][0]], r[0][1], r[1][1]
        return top if d0 < pf.THRESHOLD and d1 - d0 >= pf.MARGIN and top not in hidden else None

    print()
    print("face calibration (resting face with brows reading ~0.6 'raised'):")
    res = {}
    for label, baseline in (("uncalibrated", None), ("calibrated", bias)):
        fired = [shows(np.clip(bias + resting_face(rng) * 0.5, 0, 1), baseline)
                 for _ in range(trials)]
        res[label] = sum(x is not None for x in fired)
        print(f"  {label:13s} memes shown while resting: {res[label]}/{trials}")
    # a real expression on the same face must still read after calibration
    shocked = np.clip(bias + face_of("shocked"), 0, 1)
    got = sum(shows(np.clip(shocked + rng.normal(0, .05, pf.N_BLEND), 0, 1), bias) == "shocked"
              for _ in range(trials))
    print(f"  calibrated, pulling a shocked face: recognised {got}/{trials}")
    return res["calibrated"] <= 0.01 * trials and got >= 0.9 * trials


def main():
    ids, entries = library()

    pairs = []
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            d = min(pf.best_distance(entries[a]["feat"], entries[b]["feat"],
                                     entries[b]["allow_mirror"], entries[b]["use"]),
                    pf.best_distance(entries[b]["feat"], entries[a]["feat"],
                                     entries[a]["allow_mirror"], entries[a]["use"]))
            pairs.append((d, ids[a], ids[b]))
    pairs.sort()
    print(f"{len(ids)} library entries. Closest pairs:")
    for d, a, b in pairs[:10]:
        print(f"  {d:0.3f}  {a} / {b}" + ("   <-- CONFUSABLE" if d < 0.30 else ""))

    print()
    print(f"robustness: {TRIALS} noisy trials per pose per condition;"
          " each must rank itself #1")
    print("Each frame is judged the way the app judges it: a meme is shown only")
    print(f"if it scores under {pf.THRESHOLD} and beats the runner-up by {pf.MARGIN}.")
    print(f"{'pose':15s}{'shown':>7s}{'p95 self':>10s}  wrong memes shown")
    fails, n, easy_fails, hits, easy_hits, easy_n = 0, 0, 0, 0, 0, 0
    selfs, margins = [], []
    hidden = {i for i in ids if SPECS[i].get("hidden") or i == "neutral"}
    for label, jit, arm, tor, yaw, pitch, refl, hide in CONDITIONS:
        print(f"-- {label}")
        easy = label == CONDITIONS[0][0]
        for name in ids:
            xyz = skeleton(name, arm, tor)
            ds, bad, ok_n = [], [], 0
            for _ in range(TRIALS):
                ranked = pf.rank(query(name, xyz, jit, yaw, pitch, refl, hide), entries)
                top, d0, d1 = ids[ranked[0][0]], ranked[0][1], ranked[1][1]
                shown = top if (d0 < pf.THRESHOLD and d1 - d0 >= pf.MARGIN
                                and top not in hidden) else None
                want = None if name in hidden else name
                n += 1
                if shown == want:
                    ok_n += 1
                elif shown is not None:
                    bad.append(shown)          # the bad case: the wrong meme
                if top == name:
                    ds.append(d0)
                    margins.append(d1 - d0)
            fails += len(bad)
            hits += ok_n
            selfs += ds
            if easy:
                easy_fails += len(bad)
                easy_hits += ok_n
                easy_n += TRIALS
            if bad or easy or ok_n < TRIALS * 0.8:
                p95 = f"{np.percentile(ds, 95):10.3f}" if ds else f"{'-':>10s}"
                res = f"{len(bad)}x -> {sorted(set(bad))}" if bad else ""
                print(f"{name:15s}{ok_n / TRIALS:7.0%}{p95}  {res}")

    print()
    print(f"right result shown: {hits / n:.1%} of all frames, "
          f"{easy_hits / easy_n:.1%} under light noise")
    print(f"wrong meme shown:   {fails}/{n} frames ({fails / n:.2%}), "
          f"{easy_fails} under light noise")
    print(f"self-distance  p95 {np.percentile(selfs, 95):0.3f}   p99 "
          f"{np.percentile(selfs, 99):0.3f}  -> THRESHOLD must exceed this")
    print(f"margin  p1 {np.percentile(margins, 1):0.3f}   p5 "
          f"{np.percentile(margins, 5):0.3f}  -> MARGIN must be under this")
    cal_ok = calibration_check(ids, entries, hidden)
    # Showing nothing is a mild failure (the vote smooths it over); showing the
    # wrong meme is the bad one. The later conditions are deliberate stress
    # tests, so they get a little slack.
    ok = easy_fails == 0 and easy_hits >= 0.95 * easy_n and fails <= 0.005 * n and cal_ok
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
