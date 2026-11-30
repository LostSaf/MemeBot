#!/usr/bin/env python3
"""
Build library/index.json -- the offline half of meme-mirror.

Modes
-----
  python indexer.py build
      Run pose estimation over every image listed in library/manifest.json and
      write out normalized feature vectors.

  python indexer.py record --id salute
      Strike the pose in front of your webcam and capture it directly. This is
      the most reliable way to add a pose: it never fails, and it captures the
      pose the way *your* body and *your* camera actually see it.

  python indexer.py seed
      Fill the index from built-in synthetic skeletons so the app runs right
      away, before you have recorded anything. Replace them with `record`.

  python indexer.py check
      Print the pairwise distance matrix for everything in the index. Any pair
      closer than ~0.15 will be confusable at runtime -- fix it before you
      wonder why the app keeps flickering between two memes.
"""

from __future__ import annotations
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

import posefeat as pf

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(HERE, "library")
MANIFEST = os.path.join(LIB, "manifest.json")
INDEX = os.path.join(LIB, "index.json")
MODEL_IMAGE = os.path.join(HERE, "models", "pose_landmarker_full.task")
MODEL_VIDEO = os.path.join(HERE, "models", "pose_landmarker_lite.task")


# ------------------------------------------------------------------ helpers
def make_landmarker(model_path, mode):
    if not os.path.exists(model_path):
        sys.exit(
            f"Missing model file: {model_path}\n"
            "Download it, e.g.:\n"
            "  curl -L -o models/pose_landmarker_lite.task \\\n"
            "    https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
        )
    opts = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=mode,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_segmentation_masks=False,
    )
    return vision.PoseLandmarker.create_from_options(opts)


def to_mp_image(bgr):
    return mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
    )


def load_manifest():
    if not os.path.exists(MANIFEST):
        sys.exit(f"No manifest at {MANIFEST}. See README.md.")
    with open(MANIFEST) as f:
        return json.load(f)


def save_manifest(m):
    with open(MANIFEST, "w") as f:
        json.dump(m, f, indent=2)


def load_index():
    fresh = {"version": pf.FEATURE_VERSION, "entries": []}
    if not os.path.exists(INDEX):
        return fresh
    with open(INDEX) as f:
        idx = json.load(f)
    old = idx.get("version", 1)
    if old != pf.FEATURE_VERSION:
        backup = os.path.join(LIB, f"index.v{old}.json")
        os.replace(INDEX, backup)
        print(f"index.json used feature version {old}; this code uses "
              f"{pf.FEATURE_VERSION}. Moved it to {os.path.basename(backup)} and "
              "started fresh -- re-record or re-seed your poses.")
        return fresh
    return idx


def make_entry(item, feat, source, prev=None):
    prev = prev or {}
    return {
        "id": item["id"],
        "label": item.get("label", item["id"]),
        "image": item.get("image", prev.get("image")),
        "sound": item.get("sound", prev.get("sound")),
        "allow_mirror": bool(item.get("allow_mirror", True)),
        "hidden": bool(item.get("hidden", False)),
        "threshold": item.get("threshold"),
        "feat": pf.feature_to_json(feat),
        "source": source,
    }


def feature_from_result(res):
    """First detected person -> (feature, evidence) or (None, reason)."""
    if not res.pose_landmarks or not res.pose_world_landmarks:
        return None, "no pose detected"
    xyz, vis = pf.landmarks_to_arrays(res.pose_world_landmarks[0], res.pose_landmarks[0])
    feat, ok = pf.extract_feature(xyz, vis)
    if not ok:
        return None, "degenerate torso"
    eff = pf.feature_evidence(feat)
    if eff < pf.MIN_TOTAL_WEIGHT:
        return None, f"too little visible (evidence {eff:.2f})"
    return feat, eff


def save_index(idx):
    with open(INDEX, "w") as f:
        json.dump(idx, f, indent=2)
    print(f"wrote {INDEX}  ({len(idx['entries'])} poses)")


def entry_feat(e):
    return pf.feature_from_json(e["feat"])


# ------------------------------------------------------------------- build
def cmd_build(args):
    manifest = load_manifest()
    landmarker = make_landmarker(MODEL_IMAGE, vision.RunningMode.IMAGE)
    index = load_index()
    by_id = {e["id"]: e for e in index["entries"]}

    for item in manifest["poses"]:
        pid = item["id"]
        img_rel = item.get("image")
        if not img_rel:
            print(f"  {pid:16s} no image -- skipped (use `record` for this one)")
            continue
        img_path = os.path.join(LIB, img_rel)
        if not os.path.exists(img_path):
            print(f"  {pid:16s} MISSING {img_rel}")
            continue

        bgr = cv2.imread(img_path)
        if bgr is None:
            print(f"  {pid:16s} unreadable image")
            continue
        feat, info = feature_from_result(landmarker.detect(to_mp_image(bgr)))
        if feat is None:
            print(f"  {pid:16s} {info} -- skipped (record it from webcam instead)")
            continue

        by_id[pid] = make_entry(item, feat, "image")
        print(f"  {pid:16s} ok (eff weight {info:.2f})")

    index["entries"] = list(by_id.values())
    save_index(index)
    cmd_check(args)


# ------------------------------------------------------------------ record
def cmd_record(args):
    manifest = load_manifest()
    item = next((p for p in manifest["poses"] if p["id"] == args.id), None)
    if item is None:
        item = {"id": args.id, "label": args.id}
        manifest["poses"].append(item)
        save_manifest(manifest)
        print(f"added '{args.id}' to manifest -- fill in image/sound later")

    landmarker = make_landmarker(MODEL_VIDEO, vision.RunningMode.VIDEO)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        sys.exit("cannot open camera")

    feats = []
    t0 = time.time()
    frame_i = 0
    print("Get into position. Capturing 20 frames after a 4 second countdown.")

    while True:
        ok, bgr = cap.read()
        if not ok:
            continue
        bgr = cv2.flip(bgr, 1)
        frame_i += 1
        res = landmarker.detect_for_video(to_mp_image(bgr), int((time.time() - t0) * 1000))

        elapsed = time.time() - t0
        remaining = args.delay - elapsed
        vis_frame = bgr.copy()

        if remaining > 0:
            cv2.putText(vis_frame, f"{remaining:0.1f}", (30, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 220, 255), 4)
        elif res.pose_landmarks:
            f, _ = feature_from_result(res)
            if f is not None:
                feats.append(f)
            cv2.putText(vis_frame, f"capturing {len(feats)}/20", (30, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

        cv2.imshow("record pose (q to abort)", vis_frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            cap.release(); cv2.destroyAllWindows(); sys.exit("aborted")
        if len(feats) >= 20:
            break

    cap.release()
    cv2.destroyAllWindows()

    feat = pf.average_features(feats)
    index = load_index()
    by_id = {e["id"]: e for e in index["entries"]}
    by_id[args.id] = make_entry(item, feat, "webcam", by_id.get(args.id))
    index["entries"] = list(by_id.values())
    save_index(index)
    cmd_check(args)


# -------------------------------------------------------------------- seed
def cmd_seed(args):
    """
    Fill the index from the synthetic skeletons in test_separability.py, so the
    app runs before you have recorded or sourced anything. These are idealized
    stick figures, not real bodies: treat them as a starting point and replace
    each one with `record` as you go. Recorded or image-built entries are left
    alone unless --force is given.
    """
    import test_separability as ts

    manifest = load_manifest()
    items = {p["id"]: p for p in manifest["poses"]}
    index = load_index()
    by_id = {e["id"]: e for e in index["entries"]}

    for pid, xy in ts.POSES.items():
        prev = by_id.get(pid)
        if prev and prev.get("source") != "synthetic" and not args.force:
            print(f"  {pid:16s} kept existing {prev.get('source')} entry")
            continue
        item = items.get(pid, {"id": pid, "label": pid,
                               "allow_mirror": pid not in ts.NO_MIRROR})
        by_id[pid] = make_entry(item, ts.feat_of(xy), "synthetic")
        print(f"  {pid:16s} seeded")

    missing = [p for p in items if p not in by_id]
    for pid in missing:
        print(f"  {pid:16s} no synthetic skeleton -- record it: "
              f"python indexer.py record --id {pid}")

    index["entries"] = list(by_id.values())
    save_index(index)
    cmd_check(args)


# ------------------------------------------------------------------- check
def cmd_check(args):
    index = load_index()
    es = index["entries"]
    if len(es) < 2:
        return
    arrs = [entry_feat(e) for e in es]
    ids = [e["id"] for e in es]
    width = max(len(i) for i in ids) + 1

    print("\npairwise distance (lower = more confusable; <0.30 is trouble)")
    print(" " * width + "".join(f"{i[:6]:>7s}" for i in ids))
    worst = []
    for a in range(len(es)):
        row = f"{ids[a]:<{width}s}"
        for b in range(len(es)):
            if a == b:
                row += "      ."
                continue
            d = pf.best_distance(arrs[a], arrs[b],
                                 es[b].get("allow_mirror", True))
            row += f"{d:7.3f}"
            if a < b:
                worst.append((d, ids[a], ids[b]))
        print(row)

    worst.sort()
    print("\nclosest pairs:")
    for d, x, y in worst[:5]:
        flag = "  <-- CONFUSABLE" if d < 0.30 else ""
        print(f"  {d:0.3f}  {x} / {y}{flag}")


# -------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build"); b.set_defaults(fn=cmd_build)

    r = sub.add_parser("record"); r.set_defaults(fn=cmd_record)
    r.add_argument("--id", required=True)
    r.add_argument("--camera", type=int, default=0)
    r.add_argument("--delay", type=float, default=4.0)

    s = sub.add_parser("seed"); s.set_defaults(fn=cmd_seed)
    s.add_argument("--force", action="store_true",
                   help="overwrite recorded/image entries too")

    c = sub.add_parser("check"); c.set_defaults(fn=cmd_check)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
