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

NO_MIRROR = {"bolt"}


def skeleton(name, arm=1.0, torso=1.0):
    spec = SPECS[name]
    j = base_body(torso)
    tilt_head(j, spec.get("tilt", 0))
    for side in ("L", "R"):
        s = spec[side]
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


def feat_of(xyz, jitter=0.0, yaw=0.0, pitch=0.0, reflect=False, rng=RNG):
    """
    jitter is in metres; depth gets twice as much, because monocular depth is
    MediaPipe's least reliable axis. reflect mirrors the image without
    relabelling sides -- what happens to a skeleton whose handedness convention
    differs (e.g. synthetic vs. webcam), which the body frame must absorb.
    """
    x = xyz.copy()
    if yaw or pitch:
        x = x @ rot(yaw, pitch).T
    if reflect:
        x[:, 0] *= -1
    if jitter:
        x = x + rng.normal(0, jitter, x.shape).astype(np.float32) * np.array([1, 1, 2], np.float32)
    f, ok = pf.extract_feature(x, np.ones(33, np.float32))
    assert ok
    return f


CONDITIONS = [
    # label,                         jitter, arm,  torso, yaw, pitch, reflect
    ("light noise",                   0.008, 1.00, 1.00,   0,   0, False),
    ("short arms, long torso",        0.015, 0.85, 1.12,   0,   0, False),
    ("long arms, short torso",        0.020, 1.15, 0.90,   0,   0, False),
    ("camera 30deg to the side",      0.015, 1.00, 1.00,  30,   0, False),
    ("camera above, 20deg down",      0.015, 1.00, 1.00,   0,  20, False),
    ("mirrored handedness",           0.015, 1.00, 1.00,   0,   0, True),
    ("heavy noise",                   0.030, 0.92, 1.05, -15,  10, False),
]
TRIALS = 20


def main():
    ids = list(POSES)
    feats = {k: feat_of(v) for k, v in POSES.items()}
    entries = [{"feat": feats[i], "allow_mirror": i not in NO_MIRROR} for i in ids]

    print("distance matrix (mirror-aware)")
    print(f"{'':15s}" + "".join(f"{i[:7]:>8s}" for i in ids))
    pairs = []
    for a in ids:
        row = f"{a:<15s}"
        for b in ids:
            if a == b:
                row += "       ."
                continue
            d = pf.best_distance(feats[a], feats[b], b not in NO_MIRROR)
            row += f"{d:8.3f}"
            if a < b:
                pairs.append((d, a, b))
        print(row)

    pairs.sort()
    print("\nclosest pairs:")
    for d, a, b in pairs[:6]:
        print(f"  {d:0.3f}  {a} / {b}" + ("   <-- CONFUSABLE" if d < 0.30 else ""))

    print(f"\nrobustness: {TRIALS} noisy trials per pose per condition;"
          " each must rank itself #1")
    print(f"{'pose':15s}{'p95 self':>9s}{'min margin':>11s}  result")
    worst_self, worst_margin, fails, n, easy_fails = 0.0, 9.9, 0, 0, 0
    selfs, margins = [], []
    for label, jit, arm, tor, yaw, pitch, refl in CONDITIONS:
        print(f"-- {label}")
        for name in ids:
            xyz = skeleton(name, arm, tor)
            ds, ms, bad = [], [], []
            for _ in range(TRIALS):
                f = feat_of(xyz, jit, yaw, pitch, refl)
                ranked = pf.rank(f, entries)
                top, d0, d1 = ids[ranked[0][0]], ranked[0][1], ranked[1][1]
                n += 1
                if top != name:
                    fails += 1
                    bad.append(top)
                ds.append(d0)
                ms.append(d1 - d0)
            selfs += ds
            margins += ms
            if label == CONDITIONS[0][0]:
                easy_fails += len(bad)
            p95 = float(np.percentile(ds, 95))
            worst_self = max(worst_self, p95)
            worst_margin = min(worst_margin, min(ms))
            res = "ok" if not bad else f"{len(bad)}x MISMATCH -> {sorted(set(bad))}"
            print(f"{name:15s}{p95:9.3f}{min(ms):11.3f}  {res}")

    print(f"\nmismatches: {fails}/{n}  (light noise: {easy_fails})")
    print(f"self-distance  p95 {np.percentile(selfs, 95):0.3f}   p99 "
          f"{np.percentile(selfs, 99):0.3f}  -> THRESHOLD must exceed this")
    print(f"margin  p1 {np.percentile(margins, 1):0.3f}   p5 "
          f"{np.percentile(margins, 5):0.3f}  -> MARGIN must be under this")
    # The later conditions are deliberate stress tests, and the app's vote
    # absorbs the odd single-frame miss. Fail on any miss in the easy case, or
    # on more than 1% overall.
    ok = easy_fails == 0 and fails <= 0.01 * n
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
