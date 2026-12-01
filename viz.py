"""
Drawing helpers: the 2D skeleton over the camera image, and a 3D view of what
the matcher actually compares.

The 3D view is rebuilt from the *feature*, not the raw landmarks: every bone
is drawn at a fixed canonical length along its measured direction, in the body
frame. That is exactly the information `posefeat.pose_distance` sees, so if your
figure and the library ghost look different here, that is why they don't match.
"""
from __future__ import annotations
import math

import cv2
import numpy as np

import posefeat as pf

# ------------------------------------------------------------------ 2D overlay
_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28),
    (15, 17), (15, 19), (17, 19), (16, 18), (16, 20), (18, 20),
]
_FACE = (0, 2, 5, 9, 10)
VIS_OK = 0.5

GOOD = (90, 230, 120)
BAD = (60, 60, 235)
GHOST = (90, 200, 90)
YOU = (255, 220, 120)
DIM = (110, 110, 110)
TEXT = (210, 210, 210)


def draw_landmarks(frame, landmarks):
    """Skeleton over the (already mirrored) camera frame, in place.
    Green = MediaPipe can see it; red = out of frame or occluded, so its
    position is a guess. Returns a hint string, or '' if all is well."""
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    vis = [float(getattr(lm, "visibility", 1.0) or 0.0) for lm in landmarks]
    for a, b in _CONNECTIONS:
        ok = vis[a] >= VIS_OK and vis[b] >= VIS_OK
        cv2.line(frame, pts[a], pts[b], GOOD if ok else BAD, 2, cv2.LINE_AA)
    for i in list(range(11, 29)) + list(_FACE):
        cv2.circle(frame, pts[i], 4, GOOD if vis[i] >= VIS_OK else BAD, -1, cv2.LINE_AA)
    if min(vis[pf.L_WRIST], vis[pf.R_WRIST]) < VIS_OK:
        return "a hand is out of frame -- step back"
    if min(vis[pf.L_SHOULDER], vis[pf.R_SHOULDER]) < VIS_OK:
        return "shoulders not visible"
    return ""


def screen_side(landmarks):
    """+1 if the subject's right shoulder is drawn on the right of the camera
    panel, else -1. Lets the 3D view face the same way as the video."""
    if landmarks is None:
        return 1.0
    return 1.0 if landmarks[pf.R_SHOULDER].x > landmarks[pf.L_SHOULDER].x else -1.0


_HAND_CONN = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
              (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
              (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
HAND_COLORS = [(255, 160, 60), (60, 200, 255)]     # left, right
FACE_DOTS = (235, 235, 235)


def draw_observation(frame, obs):
    """Everything the tracker found, over the (mirrored) camera frame:
    body skeleton, all 478 face points, and each hand's 21 points."""
    warn = draw_landmarks(frame, obs.pose2d) if obs.pose2d is not None else \
        "no body found -- step back into view"
    h, w = frame.shape[:2]
    if obs.face2d is not None:
        for lm in obs.face2d:
            cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 1, FACE_DOTS, -1)
    for slot, lms in obs.hands2d:
        pts = [(int(p.x * w), int(p.y * h)) for p in lms]
        col = HAND_COLORS[slot]
        for a, b in _HAND_CONN:
            cv2.line(frame, pts[a], pts[b], col, 1, cv2.LINE_AA)
        for p in pts:
            cv2.circle(frame, p, 2, col, -1, cv2.LINE_AA)
    return warn


_windows = set()


def show(name, img):
    """cv2.imshow in a window you can resize, maximise, or make full screen
    with `f`. (OpenCV's default window is locked to the image's size.)"""
    if name not in _windows:
        cv2.namedWindow(name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(name, img.shape[1], img.shape[0])
        _windows.add(name)
    cv2.imshow(name, img)


def toggle_fullscreen(name):
    full = cv2.getWindowProperty(name, cv2.WND_PROP_FULLSCREEN) == cv2.WINDOW_FULLSCREEN
    cv2.setWindowProperty(name, cv2.WND_PROP_FULLSCREEN,
                          cv2.WINDOW_NORMAL if full else cv2.WINDOW_FULLSCREEN)


def fit(img, w, h):
    """Letterbox to exactly w x h without distorting aspect."""
    ih, iw = img.shape[:2]
    s = min(w / iw, h / ih)
    nw, nh = max(1, int(iw * s)), max(1, int(ih * s))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((h, w, 3), np.uint8)
    canvas[(h - nh) // 2:(h - nh) // 2 + nh, (w - nw) // 2:(w - nw) // 2 + nw] = small
    return canvas


# ------------------------------------------------------------------ 3D figure
# canonical body in the feature's frame: (lateral -> subject's right, up, forward)
_SH = {"l": np.array([-0.18, 0.50, 0.0]), "r": np.array([0.18, 0.50, 0.0])}
_HIP = {"l": np.array([-0.10, 0.0, 0.0]), "r": np.array([0.10, 0.0, 0.0])}
_LEN = {"upperarm": 0.28, "forearm": 0.26, "thigh": 0.45, "shin": 0.43, "head": 0.20}


def idx_of(name):
    return pf.BONE_NAMES.index(name)


def figure_from_feature(f):
    """-> list of (p0, p1, confidence) segments plus hand points."""
    b, c = f["bones"], f["bconf"]
    segs = [(_SH["l"], _SH["r"], 1.0), (_HIP["l"], _HIP["r"], 1.0),
            (_SH["l"], _HIP["l"], 1.0), (_SH["r"], _HIP["r"], 1.0)]
    legs_seen = float(c[idx_of("l_thigh")]) >= 0.25 or float(c[idx_of("r_thigh")]) >= 0.25
    idx = {n: i for i, n in enumerate(pf.BONE_NAMES)}
    hands = []
    for s in ("l", "r"):
        el = _SH[s] + b[idx[f"{s}_upperarm"]] * _LEN["upperarm"]
        wr = el + b[idx[f"{s}_forearm"]] * _LEN["forearm"]
        segs += [(_SH[s], el, c[idx[f"{s}_upperarm"]]), (el, wr, c[idx[f"{s}_forearm"]])]
        hands.append(wr)
        if legs_seen:   # out-of-frame legs are pure guesswork; don't draw them
            kn = _HIP[s] + b[idx[f"{s}_thigh"]] * _LEN["thigh"]
            an = kn + b[idx[f"{s}_shin"]] * _LEN["shin"]
            segs += [(_HIP[s], kn, c[idx[f"{s}_thigh"]]), (kn, an, c[idx[f"{s}_shin"]])]
    neck = (_SH["l"] + _SH["r"]) / 2
    head = neck + b[idx["head"]] * _LEN["head"]
    segs.append((neck, head, c[idx["head"]]))
    return segs, hands, head


def _project(p, yaw, side, mode):
    lat, up, fwd = float(p[0]), float(p[1]), float(p[2])
    if mode == "side":
        return fwd, up
    # yaw orbits the camera around the body's up axis
    x = lat * math.cos(yaw) + fwd * math.sin(yaw)
    return side * x, up


def _draw_figure(img, f, yaw, side, mode, center, scale, color, thick, touch=None):
    segs, hands, head = figure_from_feature(f)
    to_px = lambda p: (int(center[0] + _project(p, yaw, side, mode)[0] * scale),
                       int(center[1] - _project(p, yaw, side, mode)[1] * scale))
    for p0, p1, conf in segs:
        col = color if conf >= 0.25 else DIM
        cv2.line(img, to_px(p0), to_px(p1), col, thick, cv2.LINE_AA)
    cv2.circle(img, to_px(head), max(4, int(0.08 * scale)), color, thick, cv2.LINE_AA)
    for h, hand in enumerate(hands):
        hot = touch is not None and float(f["contacts"][h].max()) > 0.4
        cv2.circle(img, to_px(hand), 5 if hot else 3, (0, 200, 255) if hot else color,
                   -1, cv2.LINE_AA)


def render_3d(w, h, you, ghost=None, ghost_label="", dist=None, side=1.0, t=0.0):
    """
    Panel, top to bottom:
      3D view    -- slowly orbiting body-frame figure
      side view  -- forward = right; shows depth (an arm pointed at the
                    camera is a horizontal line here)
      readout    -- the strongest facial expressions and each hand's fingers,
                    yours next to the closest meme's
    `you` and `ghost` are features (either may be None). Hands glowing orange
    are touching the face (contact > 0.4).
    """
    img = np.full((h, w, 3), 22, np.uint8)
    top_h, side_h = int(h * 0.48), int(h * 0.22)
    read_y = top_h + side_h
    for y in (top_h, read_y):
        cv2.line(img, (0, y), (w, y), (60, 60, 60), 1)
    yaw = 0.6 * math.sin(t * 0.6)                 # gentle +-34deg orbit

    has_body = lambda f: f is not None and pf.feature_evidence(f) >= 0.5
    views = [("3D (orbiting)", "orbit", (w // 2, int(top_h * 0.58)), top_h / 2.2),
             ("side view", "side", (w // 2, top_h + int(side_h * 0.56)), side_h / 2.2)]
    for title, mode, center, scale in views:
        if has_body(ghost):
            _draw_figure(img, ghost, yaw, side, mode, center, scale, GHOST, 1)
        if has_body(you):
            _draw_figure(img, you, yaw, side, mode, center, scale, YOU, 2, touch=True)
        y0 = 18 if mode == "orbit" else top_h + 18
        cv2.putText(img, title, (8, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.45, DIM, 1, cv2.LINE_AA)

    cv2.putText(img, "you", (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.55, YOU, 1, cv2.LINE_AA)
    if ghost is not None:
        txt = f"closest: {ghost_label}"[:38] + (f"  d={dist:0.2f}" if dist is not None else "")
        cv2.putText(img, txt, (8, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GHOST, 1, cv2.LINE_AA)
    if you is None:
        cv2.putText(img, "no usable pose", (8, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    BAD, 1, cv2.LINE_AA)
    _readout(img, read_y, w, h, you, ghost)
    return img


def _readout(img, y0, w, h, you, ghost):
    """Expression bars (you vs meme) and finger states per hand."""
    font, y = cv2.FONT_HERSHEY_SIMPLEX, y0 + 18
    cv2.putText(img, "face", (8, y), font, 0.45, DIM, 1, cv2.LINE_AA)
    faces = [f for f in (you, ghost) if f is not None and float(f["fconf"][0]) > 0.5]
    if not faces:
        cv2.putText(img, "no face", (60, y), font, 0.45, DIM, 1, cv2.LINE_AA)
    else:
        # the strongest expressions in either face
        combo = np.max(np.stack([f["face"] for f in faces]), axis=0)
        bar_x, bar_w = 150, w - 160
        for i in np.argsort(-combo)[:4]:
            y += 17
            name = pf.BLEND_NAMES[i]
            cv2.putText(img, name[:17], (8, y), font, 0.4, TEXT, 1, cv2.LINE_AA)
            for f, col, dy in ((you, YOU, -5), (ghost, GHOST, 1)):
                if f is not None and float(f["fconf"][0]) > 0.5:
                    v = float(f["face"][i])
                    cv2.rectangle(img, (bar_x, y + dy), (bar_x + int(bar_w * v), y + dy + 4),
                                  col, -1)
    y += 24
    for slot, name in ((0, "L hand"), (1, "R hand")):
        if y > h - 8:
            break
        cv2.putText(img, name, (8, y), font, 0.42, HAND_COLORS[slot], 1, cv2.LINE_AA)
        x = 70
        for f, col in ((you, YOU), (ghost, GHOST)):
            if f is None or float(f["hconf"][slot]) < 0.5:
                cv2.putText(img, "-", (x + 30, y), font, 0.42, DIM, 1, cv2.LINE_AA)
            else:
                v = f["hands"][slot]
                for k in range(5):                        # one dot per finger
                    cx = x + k * 13
                    cv2.circle(img, (cx, y - 4), 5, col, -1 if v[k] > 0.5 else 1, cv2.LINE_AA)
                tag = "up" if v[5] > 0.6 else "down" if v[5] < -0.6 else ""
                if v[7] > 0.6:
                    tag += " pinch"
                cv2.putText(img, tag, (x + 66, y), font, 0.38, col, 1, cv2.LINE_AA)
            x += (w - 70) // 2
        y += 20
