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

import posefeat as pf
import viz
from indexer import find_image
from tracking import Tracker

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(HERE, "library")
INDEX = os.path.join(LIB, "index.json")

# ------------------------------------------------------------------ tuning
# Threshold and margin live in posefeat (shared with the test) and come from
# sweeping test_separability.py's conditions, not from guessing. Standing
# still is handled by the hidden `neutral` entry, not by the threshold.
DEFAULT_THRESHOLD = pf.THRESHOLD   # accept a match below this distance
MARGIN = pf.MARGIN                 # winner must beat runner-up by this much
VOTE_WINDOW = 5            # frames of history considered
VOTE_NEEDED = 3            # ...of which this many must agree
RELEASE_FRAMES = 6         # frames of disagreement before dropping to NO MATCH
SOUND_COOLDOWN = 1.2       # seconds before the same meme's sound can retrigger
PANEL_W = 640              # camera and meme panels (square)
VIEW_W = 400               # the 3D view panel between them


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
fit = viz.fit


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


# ------------------------------------------------------------- calibration
CALIB_FRAMES = 30          # ~1.5 s of resting face


def apply_baseline(entries, baseline):
    """Your own recordings were stored with raw expression scores; measure
    them from your resting face, like the live feed. Synthetic seeds are
    already pure expressions, and meme images are other people's faces, so
    neither is touched."""
    for e in entries:
        if e.get("source") == "webcam":
            e["feat"]["face"] = pf.calibrate_face(e["_face_raw"], baseline)


def save_baseline(baseline):
    with open(INDEX, encoding="utf-8") as f:
        idx = json.load(f)
    idx["face_baseline"] = np.round(baseline, 4).tolist()
    with open(INDEX, "w", encoding="utf-8", newline="\n") as f:
        json.dump(idx, f, indent=1, ensure_ascii=False)


# -------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    ap.add_argument("--margin", type=float, default=MARGIN)
    ap.add_argument("--debug", action="store_true",
                    help="print the top 3 candidates every frame")
    ap.add_argument("--no-3d", action="store_true",
                    help="hide the skeleton overlay and 3D view")
    ap.add_argument("--body-only", action="store_true",
                    help="skip the face and hand models (faster on slow machines)")
    ap.add_argument("--dump", metavar="FILE.jsonl",
                    help="append raw 3D landmarks + top matches per frame, for tuning")
    args = ap.parse_args()

    if not os.path.exists(INDEX):
        sys.exit("No library/index.json -- run `python indexer.py build` first.")
    with open(INDEX, encoding="utf-8") as f:
        index = json.load(f)
    if index.get("version", 1) != pf.FEATURE_VERSION:
        sys.exit("library/index.json was built by an older version of the matcher. "
                 "Run `python indexer.py seed` and re-record your poses.")
    entries = index["entries"]
    if not entries:
        sys.exit("Index is empty.")

    for e in entries:
        e["feat"] = pf.feature_from_json(e["feat"])
        e["_face_raw"] = e["feat"]["face"].copy()
    baseline = index.get("face_baseline")
    apply_baseline(entries, baseline)
    print("[face] calibrated to your resting face" if baseline else
          "[face] not calibrated -- press c with a relaxed face, or record `neutral`")

    audio = Audio()
    for e in entries:
        p = os.path.join(LIB, e["sound"]) if e.get("sound") else None
        e["_sound_path"] = p
        audio.load(p)
        ip = find_image(e.get("image"))
        img = cv2.imread(ip) if ip else None
        e["_panel"] = fit(img, PANEL_W, PANEL_W) if img is not None else \
            placeholder(PANEL_W, PANEL_W, f"{e['label']}\n(no image on disk)")

    tracker = Tracker(video=True, face=not args.body_only, hands=not args.body_only,
                      face_baseline=baseline)
    calib = None          # list of raw faces while `c` calibration is running

    cam = Camera(args.camera)
    cam.start()
    matcher = Matcher(entries, args.threshold, args.margin)

    idle = placeholder(PANEL_W, PANEL_W, "no match\nstrike a pose")
    dump = open(args.dump, "a") if args.dump else None
    fps_hist = deque(maxlen=30)
    last_seq = -1
    t_start = time.time()
    prev_t = time.time()

    print("running -- q quit, f full screen, c calibrate your resting face, d debug")
    while True:
        frame, stamp, seq = cam.latest()
        if frame is None or seq == last_seq:
            time.sleep(0.002)
            continue
        last_seq = seq

        frame = cv2.flip(frame, 1)          # mirror: you move right, image right

        obs = tracker.process(frame, (time.time() - t_start) * 1000)
        feat = obs.feat
        hint, side = "", viz.screen_side(obs.pose2d)
        if not args.no_3d:
            hint = viz.draw_observation(frame, obs)

        if calib is not None:                       # `c` was pressed
            if obs.face_raw is not None:
                calib.append(obs.face_raw)
            hint = f"calibrating: relax your face... {len(calib)}/{CALIB_FRAMES}"
            feat = None                             # don't trigger memes meanwhile
            if len(calib) >= CALIB_FRAMES:
                baseline = np.mean(calib, axis=0)
                tracker.face_baseline = baseline
                apply_baseline(entries, baseline)
                save_baseline(baseline)
                calib = None
                print("[face] recalibrated")

        cur, changed, dist = matcher.update(feat)
        now = time.time()

        if cur is not None and changed and matcher.should_play(cur, now):
            audio.play(entries[cur]["_sound_path"])

        top = pf.rank(feat, entries)[:3] if feat is not None else []
        if args.debug and top:
            print("  " + "  ".join(f"{entries[i]['id']}:{d:0.3f}" for i, d in top))
        if dump is not None and feat is not None:
            dump.write(json.dumps({
                "t": round(now - t_start, 3),
                "xyz": obs.xyz.round(4).tolist() if obs.xyz is not None else None,
                "vis": obs.vis.round(3).tolist() if obs.vis is not None else None,
                "face": feat["face"].round(3).tolist() if feat["fconf"][0] else None,
                "hands": {int(h): feat["hands"][h].round(3).tolist()
                          for h in range(2) if feat["hconf"][h]},
                "top": [[entries[i]["id"], round(d, 4)] for i, d in top],
                "shown": entries[cur]["id"] if cur is not None else None,
            }) + "\n")

        left = fit(frame, PANEL_W, PANEL_W)
        if hint:
            cv2.putText(left, hint, (12, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        viz.BAD, 2, cv2.LINE_AA)
        right = entries[cur]["_panel"] if cur is not None else idle
        label = entries[cur]["label"] if cur is not None else ""

        dt = now - prev_t
        prev_t = now
        if dt > 0:
            fps_hist.append(1.0 / dt)
        fps = sum(fps_hist) / len(fps_hist) if fps_hist else 0.0
        draw_hud(left, fps, (now - stamp) * 1000.0,
                 dist if dist != float("inf") else 9.999, label)

        panels = [left, right]
        if not args.no_3d:
            ghost, glabel, gdist = None, "", None
            if top:
                g = entries[top[0][0]]
                ghost, glabel, gdist = g["feat"], g["label"], top[0][1]
                # if the match was made mirrored, draw the ghost mirrored too
                use = g.get("use") or ("body",)
                if g.get("allow_mirror", True) and \
                        pf.pose_distance(pf.mirror_feature(feat), ghost, use) < \
                        pf.pose_distance(feat, ghost, use):
                    ghost = pf.mirror_feature(ghost)
            panels.insert(1, viz.render_3d(VIEW_W, PANEL_W, feat, ghost, glabel,
                                           gdist, side, now - t_start))
        viz.show("meme mirror", np.hstack(panels))
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("d"):
            args.debug = not args.debug
        if k == ord("c") and calib is None:
            calib = []
        if k == ord("f"):
            viz.toggle_fullscreen("meme mirror")

    cam.stop()
    cv2.destroyAllWindows()
    if dump is not None:
        dump.close()
        print(f"wrote {args.dump}")


if __name__ == "__main__":
    main()
