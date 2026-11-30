#!/usr/bin/env python3
"""
meme-mirror runtime.

Threading model
---------------
  [capture thread]  cap.read() -> latest_frame (slot of 1, always overwritten)
  [main thread]     read slot -> pose -> match -> render -> imshow
  [audio]           simpleaudio play_buffer() is already non-blocking

The capture thread exists so that the camera's internal buffer never backs up.
If you call cap.read() from the same loop that does inference, OpenCV hands you
whatever is oldest in the driver queue and you accumulate a growing delay -- the
loop still reports 25 FPS while showing you a frame from 400ms ago. Overwriting
a single slot guarantees we always work on the newest frame and drop the rest.

Rendering and pose estimation stay on the same thread: at lite-model speeds the
inference is ~12-18ms on a modern CPU, well inside a 20 FPS budget, and a third
thread would only add a queue hop's worth of latency for no gain.
"""

from __future__ import annotations
import argparse
import json
import os
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

import posefeat as pf

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(HERE, "library")
INDEX = os.path.join(LIB, "index.json")
MODEL = os.path.join(HERE, "models", "pose_landmarker_lite.task")

# ------------------------------------------------------------------ tuning
# Both defaults come from sweeping test_separability.py's conditions (noise,
# proportions, camera angle, mirroring), not from guessing. At 0.40 / 0.05 the
# right meme is shown on ~98% of single frames with 3 wrong in 1400, standing
# still triggers nothing, and the vote below smooths out the rest. Raising the
# threshold past 0.40 starts
# letting unlisted poses (a one-handed wave) trigger memes. Standing still is
# handled by the hidden `neutral` pose, not by the threshold.
DEFAULT_THRESHOLD = 0.40   # accept a match below this distance
MARGIN = 0.05              # winner must beat runner-up by this much
VOTE_WINDOW = 5            # frames of history considered
VOTE_NEEDED = 3            # ...of which this many must agree
RELEASE_FRAMES = 6         # frames of disagreement before dropping to NO MATCH
SOUND_COOLDOWN = 1.2       # seconds before the same meme's sound can retrigger
PANEL_W = 640              # each half of the split view


# ------------------------------------------------------------------- audio
class Audio:
    """
    simpleaudio if available, else winsound on Windows, else a silent no-op.
    Never blocks the loop.

    winsound plays one sound at a time (a new one cuts off the previous), which
    is fine here: matches are debounced and a fresh match should win anyway.
    """

    def __init__(self):
        self.backend = None
        self.buffers = {}
        try:
            import simpleaudio  # noqa
            self.sa = simpleaudio
            self.backend = "simpleaudio"
        except Exception:
            try:
                import winsound  # noqa
                self.ws = winsound
                self.backend = "winsound"
            except Exception:
                print("[audio] no audio backend (pip install simpleaudio) -- running silent")

    def load(self, path):
        if self.backend is None or not path or not os.path.exists(path):
            return None
        try:
            if self.backend == "simpleaudio":
                obj = self.sa.WaveObject.from_wave_file(path)
            else:
                obj = path   # winsound plays straight from the file
            self.buffers[path] = obj
            return obj
        except Exception as e:
            print(f"[audio] cannot load {path}: {e}")
            return None

    def play(self, path):
        obj = self.buffers.get(path)
        if obj is None:
            return
        try:
            if self.backend == "simpleaudio":
                obj.play()          # returns immediately
            else:
                self.ws.PlaySound(obj, self.ws.SND_FILENAME | self.ws.SND_ASYNC
                                  | self.ws.SND_NODEFAULT)
        except Exception:
            pass


# ----------------------------------------------------------------- capture
class Camera(threading.Thread):
    """Grabs frames as fast as the device allows into a single-slot buffer."""

    def __init__(self, index=0, width=960, height=540):
        super().__init__(daemon=True)
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            sys.exit(f"cannot open camera {index}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        try:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # honoured on some backends
        except Exception:
            pass
        self._lock = threading.Lock()
        self._frame = None
        self._stamp = 0.0
        self._seq = 0
        self.running = True

    def run(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.005)
                continue
            with self._lock:
                self._frame = frame
                self._stamp = time.time()
                self._seq += 1

    def latest(self):
        with self._lock:
            if self._frame is None:
                return None, 0.0, -1
            return self._frame, self._stamp, self._seq

    def stop(self):
        self.running = False
        time.sleep(0.05)
        self.cap.release()


# ---------------------------------------------------------------- matching
class Matcher:
    def __init__(self, entries, threshold, margin):
        self.entries = entries
        self.threshold = threshold
        self.margin = margin
        self.votes = deque(maxlen=VOTE_WINDOW)
        self.current = None
        self.miss_streak = 0
        self.last_played = {}

    def candidate(self, feat):
        """Single-frame decision, before any smoothing."""
        if feat is None:
            return None, float("inf")
        ranked = pf.rank(feat, self.entries)
        if not ranked:
            return None, float("inf")
        (i0, d0) = ranked[0]
        d1 = ranked[1][1] if len(ranked) > 1 else float("inf")
        thr = self.entries[i0].get("threshold") or self.threshold
        if d0 > thr:
            return None, d0
        if (d1 - d0) < self.margin:
            return None, d0        # two memes tied -- refuse rather than guess
        if self.entries[i0].get("hidden"):
            return None, d0        # confidently "just standing there"
        return i0, d0

    def update(self, feat):
        """Returns (entry_index_or_None, changed, single_frame_distance)."""
        idx, dist = self.candidate(feat)
        self.votes.append(idx)

        counts = {}
        for v in self.votes:
            if v is not None:
                counts[v] = counts.get(v, 0) + 1

        winner = None
        if counts:
            best = max(counts.items(), key=lambda kv: kv[1])
            if best[1] >= VOTE_NEEDED:
                winner = best[0]

        changed = False
        if winner is not None:
            self.miss_streak = 0
            if winner != self.current:
                self.current = winner
                changed = True
        else:
            self.miss_streak += 1
            if self.miss_streak >= RELEASE_FRAMES and self.current is not None:
                self.current = None
                changed = True

        return self.current, changed, dist

    def should_play(self, idx, now):
        last = self.last_played.get(idx, -1e9)
        if now - last < SOUND_COOLDOWN:
            return False
        self.last_played[idx] = now
        return True


# ---------------------------------------------------------------- rendering
def fit(img, w, h):
    """Letterbox to exactly w x h without distorting aspect."""
    ih, iw = img.shape[:2]
    s = min(w / iw, h / ih)
    nw, nh = max(1, int(iw * s)), max(1, int(ih * s))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((h, w, 3), np.uint8)
    canvas[(h - nh) // 2:(h - nh) // 2 + nh, (w - nw) // 2:(w - nw) // 2 + nw] = small
    return canvas


def placeholder(w, h, text):
    c = np.full((h, w, 3), 18, np.uint8)
    for i, line in enumerate(text.split("\n")):
        cv2.putText(c, line, (24, h // 2 - 20 + i * 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (110, 110, 110), 2)
    return c


def draw_hud(panel, fps, latency_ms, dist, label):
    h = panel.shape[0]
    cv2.rectangle(panel, (0, h - 46), (panel.shape[1], h), (0, 0, 0), -1)
    txt = f"{fps:4.1f} fps   {latency_ms:5.1f} ms   d={dist:0.3f}"
    cv2.putText(panel, txt, (12, h - 16), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (200, 200, 200), 1)
    if label:
        cv2.putText(panel, label, (12, 34), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (60, 235, 120), 2)


# -------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    ap.add_argument("--margin", type=float, default=MARGIN)
    ap.add_argument("--debug", action="store_true",
                    help="print the top 3 candidates every frame")
    args = ap.parse_args()

    if not os.path.exists(INDEX):
        sys.exit("No library/index.json -- run `python indexer.py build` first.")
    with open(INDEX) as f:
        index = json.load(f)
    if index.get("version", 1) != pf.FEATURE_VERSION:
        sys.exit("library/index.json is from an older feature version (2D). "
                 "Run `python indexer.py seed` and re-record your poses.")
    entries = index["entries"]
    if not entries:
        sys.exit("Index is empty.")

    for e in entries:
        e["feat"] = pf.feature_from_json(e["feat"])

    audio = Audio()
    for e in entries:
        p = os.path.join(LIB, e["sound"]) if e.get("sound") else None
        e["_sound_path"] = p
        audio.load(p)
        ip = os.path.join(LIB, e["image"]) if e.get("image") else None
        img = cv2.imread(ip) if ip and os.path.exists(ip) else None
        e["_panel"] = fit(img, PANEL_W, PANEL_W) if img is not None else \
            placeholder(PANEL_W, PANEL_W, f"{e['label']}\n(no image on disk)")

    if not os.path.exists(MODEL):
        sys.exit(f"Missing {MODEL} -- see README.md for the download command.")
    landmarker = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_segmentation_masks=False,
        )
    )

    cam = Camera(args.camera)
    cam.start()
    matcher = Matcher(entries, args.threshold, args.margin)

    idle = placeholder(PANEL_W, PANEL_W, "no match\nstrike a pose")
    fps_hist = deque(maxlen=30)
    last_seq = -1
    t_start = time.time()
    prev_t = time.time()

    print("running -- q to quit, d toggles debug")
    while True:
        frame, stamp, seq = cam.latest()
        if frame is None or seq == last_seq:
            time.sleep(0.002)
            continue
        last_seq = seq

        frame = cv2.flip(frame, 1)          # mirror: you move right, image right

        res = landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB,
                     data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)),
            int((time.time() - t_start) * 1000),
        )

        feat = None
        if res.pose_landmarks and res.pose_world_landmarks:
            xyz, vis = pf.landmarks_to_arrays(res.pose_world_landmarks[0],
                                              res.pose_landmarks[0])
            f, ok = pf.extract_feature(xyz, vis)
            if ok and pf.feature_evidence(f) >= pf.MIN_TOTAL_WEIGHT:
                feat = f

        cur, changed, dist = matcher.update(feat)
        now = time.time()

        if cur is not None and changed and matcher.should_play(cur, now):
            audio.play(entries[cur]["_sound_path"])

        if args.debug and feat is not None:
            top = pf.rank(feat, entries)[:3]
            print("  " + "  ".join(f"{entries[i]['id']}:{d:0.3f}" for i, d in top))

        left = fit(frame, PANEL_W, PANEL_W)
        right = entries[cur]["_panel"] if cur is not None else idle
        label = entries[cur]["label"] if cur is not None else ""

        dt = now - prev_t
        prev_t = now
        if dt > 0:
            fps_hist.append(1.0 / dt)
        fps = sum(fps_hist) / len(fps_hist) if fps_hist else 0.0
        draw_hud(left, fps, (now - stamp) * 1000.0,
                 dist if dist != float("inf") else 9.999, label)

        cv2.imshow("meme mirror", np.hstack([left, right]))
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("d"):
            args.debug = not args.debug

    cam.stop()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
