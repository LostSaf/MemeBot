#!/usr/bin/env python3
"""
Validate the matching math without a camera, a model file, or any meme images.

Builds synthetic 33-point skeletons for the seed poses, runs them through the
real feature extractor, and prints the distance matrix. Then perturbs each one
with landmark noise and different body proportions to confirm it still ranks
itself first by a healthy margin.

This tests the METRIC, not your library. It proves the features are invariant
to scale and proportion and that poses which differ geometrically also differ
numerically. It cannot tell you whether your actual meme images will separate
-- only `indexer.py check` on real data can do that.
"""
import numpy as np
import posefeat as pf

RNG = np.random.default_rng(7)

# canonical body in image coords (y grows downward), roughly 1.0 tall
BASE = {
    pf.NOSE: (0.00, -0.62),
    pf.L_SHOULDER: (-0.17, -0.45), pf.R_SHOULDER: (0.17, -0.45),
    pf.L_HIP: (-0.11, 0.00), pf.R_HIP: (0.11, 0.00),
    pf.L_KNEE: (-0.12, 0.42), pf.R_KNEE: (0.12, 0.42),
    pf.L_ANKLE: (-0.12, 0.84), pf.R_ANKLE: (0.12, 0.84),
}
UPPER, FORE = 0.26, 0.25

# For poses where the hand lands on the head, specifying joint angles gives a
# poor approximation. Place the hand directly and solve the elbow instead.
CHIN = (0.00, -0.56)
EYES = (0.00, -0.65)
TEMPLE = (-0.09, -0.68)


def fk(shoulder, up_deg, fore_deg, side):
    """Forward kinematics. Angles in degrees from straight-down, + = outward."""
    sx, sy = BASE[shoulder]
    s = 1.0 if side == "r" else -1.0
    a, b = np.deg2rad(up_deg), np.deg2rad(fore_deg)
    ex, ey = sx + s * UPPER * np.sin(a), sy + UPPER * np.cos(a)
    return (ex, ey), (ex + s * FORE * np.sin(b), ey + FORE * np.cos(b))


def ik(shoulder, hand, elbow_out):
    """
    Two-link IK: given a hand target, find the elbow. elbow_out pushes the
    elbow laterally (+1 = away from the body, -1 = tucked in), which is what
    actually distinguishes a salute from a facepalm.
    """
    s = np.array(BASE[shoulder], np.float32)
    h = np.array(hand, np.float32)
    d = h - s
    L = float(np.linalg.norm(d))
    L = min(L, UPPER + FORE - 1e-3)
    u = d / max(np.linalg.norm(d), 1e-6)
    perp = np.array([-u[1], u[0]], np.float32) * elbow_out
    a = (UPPER**2 - FORE**2 + L**2) / (2 * L)
    hgt = np.sqrt(max(UPPER**2 - a**2, 0.0))
    elbow = s + u * a + perp * hgt
    return tuple(elbow), tuple(h)


def build(spec):
    xy = np.zeros((33, 2), np.float32)
    for k, v in BASE.items():
        xy[k] = v
    (le, lw), (re, rw) = spec
    xy[pf.L_ELBOW], xy[pf.L_WRIST] = le, lw
    xy[pf.R_ELBOW], xy[pf.R_WRIST] = re, rw
    return xy


REST_L = fk(pf.L_SHOULDER, 8, 8, "l")
REST_R = fk(pf.R_SHOULDER, 8, 8, "r")

POSES = {
    "t_pose":        build((fk(pf.L_SHOULDER, 90, 90, "l"), fk(pf.R_SHOULDER, 90, 90, "r"))),
    "arms_up":       build((fk(pf.L_SHOULDER, 178, 178, "l"), fk(pf.R_SHOULDER, 178, 178, "r"))),
    "arms_crossed":  build((fk(pf.L_SHOULDER, 30, 128, "l"), fk(pf.R_SHOULDER, 30, 128, "r"))),
    "hands_on_hips": build((fk(pf.L_SHOULDER, 58, -32, "l"), fk(pf.R_SHOULDER, 58, -32, "r"))),
    "flex":          build((fk(pf.L_SHOULDER, 90, 174, "l"), fk(pf.R_SHOULDER, 90, 174, "r"))),
    "bolt":          build((fk(pf.L_SHOULDER, 138, 152, "l"), fk(pf.R_SHOULDER, 38, -28, "r"))),
    # the three head-touch poses that the first metric could not separate
    "thinker":       build((ik(pf.L_SHOULDER, CHIN, -1.0), REST_R)),
    "facepalm":      build((ik(pf.L_SHOULDER, EYES, -1.0), REST_R)),
    "salute":        build((ik(pf.L_SHOULDER, TEMPLE, +1.0), REST_R)),
}

NO_MIRROR = {"bolt"}


def feat_of(xy, jitter=0.0, torso_scale=1.0, arm_scale=1.0):
    x = xy.copy()
    if arm_scale != 1.0:
        for s, e in ((pf.L_SHOULDER, pf.L_ELBOW), (pf.R_SHOULDER, pf.R_ELBOW)):
            x[e] = x[s] + (x[e] - x[s]) * arm_scale
        for e, w in ((pf.L_ELBOW, pf.L_WRIST), (pf.R_ELBOW, pf.R_WRIST)):
            x[w] = x[e] + (x[w] - x[e]) * arm_scale
    if torso_scale != 1.0:
        x[:, 1] *= torso_scale
    if jitter:
        x = x + RNG.normal(0, jitter, x.shape).astype(np.float32)
    x = x * 0.5 + np.array([0.5, 0.5], np.float32)     # into 0..1 frame space
    f, ok = pf.extract_feature(x, np.ones(33, np.float32))
    assert ok
    return f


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
        print(f"  {d:0.3f}  {a} / {b}" + ("   <-- CONFUSABLE" if d < 0.15 else ""))

    print("\nrobustness (perturbed query must still rank itself #1)")
    print(f"{'pose':15s}{'self':>8s}{'next':>9s}{'margin':>8s}  result")
    worst_margin, worst_self, fails = 9.9, 0.0, 0
    for jit, arms, tor in ((0.006, 1.00, 1.00), (0.012, 0.82, 1.12), (0.020, 1.18, 0.90)):
        print(f"-- jitter={jit}  arm_scale={arms}  torso_scale={tor}")
        for name in ids:
            f = feat_of(POSES[name], jitter=jit, torso_scale=tor, arm_scale=arms)
            ranked = pf.rank(f, entries)
            top, d0, d1 = ids[ranked[0][0]], ranked[0][1], ranked[1][1]
            ok = top == name
            fails += (not ok)
            worst_margin = min(worst_margin, d1 - d0)
            worst_self = max(worst_self, d0)
            print(f"{name:15s}{d0:8.3f}{d1:9.3f}{d1 - d0:8.3f}  "
                  f"{'ok' if ok else 'MISMATCH -> ' + top}")

    print(f"\nmismatches: {fails}")
    print(f"worst self-distance:  {worst_self:0.3f}  -> THRESHOLD must exceed this")
    print(f"smallest margin:      {worst_margin:0.3f}  -> MARGIN must be under this")


if __name__ == "__main__":
    main()
