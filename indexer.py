#!/usr/bin/env python3
"""
Build library/index.json -- the offline half of meme-mirror.

Modes
-----
  python indexer.py import library/collection --csv library/collection/Index.csv
      Add every image in a folder to the manifest (labels from the CSV's
      "Meme" column), then build them. Each meme is matched on whatever was
      found in it: body, face expression and/or hands.

  python indexer.py build [--only a,b]
      Run body, face and hand detection over every image listed in
      library/manifest.json and write out feature vectors.

  python indexer.py record --id salute
      Strike the pose in front of your webcam and capture it directly. This is
      the most reliable way to add a pose: it captures it the way *your* body
      and *your* camera actually see it. Works for any meme -- including ones
      whose picture has no detectable person (a penguin, a cartoon).

  python indexer.py record-all [--missing] [--only a,b]
      Walk through every pose in the manifest in turn, with on-screen
      instructions, recording each from your webcam. Progress is saved per pose.

  python indexer.py calibrate
      Capture your resting face so expression scores are measured from *your*
      neutral (recording `neutral` does this too; the app's `c` key redoes it).

  python indexer.py seed
      Fill the index from built-in synthetic poses so the app runs right away,
      before you have recorded anything. Replace them with `record`.

  python indexer.py check
      Print the closest pairs in the index. Anything under ~0.30 will be
      confusable at runtime -- fix it before you wonder why the app flickers.
"""

from __future__ import annotations
import argparse
import csv
import json
import os
import re
import sys
import time

import cv2
import numpy as np

import posefeat as pf
import viz

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(HERE, "library")
MANIFEST = os.path.join(LIB, "manifest.json")
INDEX = os.path.join(LIB, "index.json")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


# ------------------------------------------------------------------ helpers
def find_image(rel):
    """
    Resolve a manifest image path (relative to library/). If the exact file
    isn't there, accept the same name with any common image extension, so
    dropping in `t_pose.png` works when the manifest says `t_pose.jpg`.
    Returns an absolute path or None.
    """
    if not rel:
        return None
    path = os.path.join(LIB, rel)
    if os.path.exists(path):
        return path
    stem = os.path.splitext(path)[0]
    for ext in IMAGE_EXTS:
        for cand in (stem + ext, stem + ext.upper()):
            if os.path.exists(cand):
                return cand
    return None


def load_manifest():
    if not os.path.exists(MANIFEST):
        sys.exit(f"No manifest at {MANIFEST}. See README.md.")
    with open(MANIFEST, encoding="utf-8") as f:
        return json.load(f)


def save_manifest(m):
    with open(MANIFEST, "w", encoding="utf-8", newline="\n") as f:
        json.dump(m, f, indent=2, ensure_ascii=False)


def load_index():
    fresh = {"version": pf.FEATURE_VERSION, "entries": []}
    if not os.path.exists(INDEX):
        return fresh
    with open(INDEX, encoding="utf-8") as f:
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


def save_index(idx):
    with open(INDEX, "w", encoding="utf-8", newline="\n") as f:
        json.dump(idx, f, indent=1, ensure_ascii=False)
    print(f"wrote {INDEX}  ({len(idx['entries'])} poses)")


EXPRESSIVE = 0.35   # a face needs one expression at least this strong to count


def detected_use(feat):
    """What a feature actually contains: body, face and/or hands. A face only
    counts if it shows a real expression -- a calm or merely glancing face
    would match every calm face in front of the camera."""
    use = []
    if pf.feature_evidence(feat) >= pf.MIN_TOTAL_WEIGHT:
        use.append("body")
    if float(feat["fconf"][0]) > 0.5 and \
            float((pf.BLEND_WEIGHTS * feat["face"]).max()) >= EXPRESSIVE:
        use.append("face")
    if float(feat["hconf"].max()) > 0.5:
        use.append("hands")
    return use


def make_entry(item, feat, source, prev=None, use=None):
    prev = prev or {}
    return {
        "id": item["id"],
        "label": item.get("label", item["id"]),
        "image": item.get("image", prev.get("image")),
        "sound": item.get("sound", prev.get("sound")),
        "allow_mirror": bool(item.get("allow_mirror", True)),
        "hidden": bool(item.get("hidden", False)),
        "threshold": item.get("threshold"),
        "use": item.get("use") or use or ["body"],
        "feat": pf.feature_to_json(feat),
        "source": source,
    }


def entry_feat(e):
    return pf.feature_from_json(e["feat"])


# ------------------------------------------------------------------- build
def build_items(items, force=False):
    """Detect body/face/hands in each item's image. Returns (built, failed)."""
    from tracking import Tracker, POSE_FULL
    tracker = Tracker(video=False, pose_model=POSE_FULL)
    index = load_index()
    by_id = {e["id"]: e for e in index["entries"]}
    built, failed = [], []

    for item in items:
        pid = item["id"]
        img_rel = item.get("image")
        if not img_rel:
            continue
        img_path = find_image(img_rel)
        if img_path is None:
            print(f"  {pid:28s} MISSING {img_rel}")
            failed.append(pid)
            continue
        bgr = cv2.imread(img_path)
        if bgr is None:
            print(f"  {pid:28s} unreadable image")
            failed.append(pid)
            continue
        feat = tracker.process(bgr).feat
        if feat is None:
            print(f"  {pid:28s} nothing detected -- record it: "
                  f"python indexer.py record --id {pid}")
            failed.append(pid)
            continue
        prev = by_id.get(pid)
        if prev and prev.get("source") == "webcam" and not force:
            print(f"  {pid:28s} kept your webcam recording (--force to replace)")
            continue
        use = detected_use(feat)
        if not use:
            print(f"  {pid:28s} nothing distinctive (calm face, no body) -- record it: "
                  f"python indexer.py record --id {pid}")
            by_id.pop(pid, None)
            failed.append(pid)
            continue
        by_id[pid] = make_entry(item, feat, "image", prev, use)
        print(f"  {pid:28s} ok -- matches on {' + '.join(by_id[pid]['use'])}")
        built.append(pid)

    index["entries"] = list(by_id.values())
    save_index(index)
    return built, failed


def cmd_build(args):
    items = load_manifest()["poses"]
    if args.only:
        want = set(args.only.split(","))
        items = [p for p in items if p["id"] in want]
    build_items(items, args.force)
    cmd_check(args)


# ------------------------------------------------------------------ import
def _slug(name):
    s = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return s[:48] or "meme"


def cmd_import(args):
    """Add every image in a folder to the manifest, then build those entries."""
    folder = os.path.abspath(args.folder)
    if not folder.startswith(LIB + os.sep):
        sys.exit(f"put the images inside {LIB} first, so the manifest can point at them")
    labels = {}
    if args.csv:
        with open(args.csv, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                fn = row.get("Filename") or row.get("filename")
                name = row.get("Meme") or row.get("meme") or row.get("label")
                if fn and name:
                    labels[os.path.splitext(fn)[0]] = name

    manifest = load_manifest()
    have = {p["id"] for p in manifest["poses"]}
    by_image = {p.get("image"): p for p in manifest["poses"]}
    new = []
    for fn in sorted(os.listdir(folder)):
        stem, ext = os.path.splitext(fn)
        if ext.lower() not in IMAGE_EXTS:
            continue
        rel = os.path.relpath(os.path.join(folder, fn), LIB).replace(os.sep, "/")
        if rel in by_image:
            item = by_image[rel]
            item.pop("use", None)        # re-importing: the image decides again
            new.append(item)
            continue
        pid = _slug(re.sub(r"^\d+_", "", stem))
        while pid in have:
            pid += "_2"
        have.add(pid)
        item = {"id": pid, "label": labels.get(stem, stem.replace("_", " ")),
                "image": rel, "sound": f"sounds/{pid}.wav", "allow_mirror": True,
                "collection": os.path.basename(folder)}
        manifest["poses"].append(item)
        new.append(item)
    print(f"{len(new)} images from {folder}")

    built, failed = build_items(new, args.force)
    # remember what each meme matches on, so a later webcam recording of it
    # keeps the same focus (a face meme stays a face meme)
    index = {e["id"]: e for e in load_index()["entries"]}
    for item in new:
        if item["id"] in built and not item.get("use"):
            item["use"] = index[item["id"]]["use"]
    save_manifest(manifest)
    print(f"\nbuilt {len(built)}; {len(failed)} had nothing detectable -- those "
          "still work if you record a pose for them:\n  "
          + "\n  ".join(failed) if failed else f"\nbuilt {len(built)}")
    print("run `python make_sounds.py` to give the new entries a sound")


# ------------------------------------------------------------------ record
class Quit(Exception):
    pass


# A body pose is only recorded from frames where the arms are clearly seen.
# (A laptop webcam crops arms held out or up; a take of guessed arms looked
# exactly like arms-down and made a T-pose 0.10 from thinker.)
MIN_RECORD_EVIDENCE = 2.2


class Recorder:
    """
    Webcam capture shared by `record` and `record-all`: one camera and one
    tracker for the whole session (VIDEO mode needs timestamps that only ever
    increase), with the overlays and 3D view on screen so you can see what is
    being captured.
    """
    N_FRAMES = 20
    WINDOW = "record pose -- space: start now, s: skip, f: full screen, q: quit"

    def __init__(self, camera):
        from tracking import Tracker
        self.tracker = Tracker(video=True)
        self.cap = cv2.VideoCapture(camera)
        if not self.cap.isOpened():
            sys.exit("cannot open camera")
        self.t0 = time.time()

    def close(self):
        self.cap.release()
        cv2.destroyAllWindows()

    def capture(self, item, delay, ghost=None, ghost_img=None, wait=True):
        """Wait for space (unless wait=False), count down `delay` seconds, then
        average N_FRAMES frames that actually show the pose. Returns the
        feature, or None if skipped. Raises Quit on q."""
        label = item.get("label", item["id"])
        hint = item.get("hint", "")
        use = item.get("use") or ["body"]
        feats, t_start, started = [], None if wait else time.time(), False
        while len(feats) < self.N_FRAMES:
            ok, bgr = self.cap.read()
            if not ok:
                continue
            bgr = cv2.flip(bgr, 1)
            now = time.time()
            obs = self.tracker.process(bgr, (now - self.t0) * 1000)
            remaining = delay - (now - t_start) if t_start is not None else delay
            if t_start is not None and remaining <= 0:
                started = True
            warn = viz.draw_observation(bgr, obs)
            missing = self._missing(obs.feat, use, item.get("hidden"))
            if started and not missing:
                feats.append(obs.feat)
            elif started:
                warn = missing
            h, w = bgr.shape[:2]
            cv2.rectangle(bgr, (0, 0), (w, 92), (0, 0, 0), -1)
            cv2.putText(bgr, label[:40], (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                        (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(bgr, hint[:70], (16, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (200, 200, 200), 1, cv2.LINE_AA)
            if t_start is None:
                cv2.putText(bgr, "press SPACE when ready", (16, h - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 220, 255), 2, cv2.LINE_AA)
            elif not started:
                cv2.putText(bgr, f"{remaining:0.1f}", (w - 130, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 220, 255), 4, cv2.LINE_AA)
            else:
                cv2.putText(bgr, f"hold it... {len(feats)}/{self.N_FRAMES}",
                            (16, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                            (0, 255, 0), 2, cv2.LINE_AA)
            if warn:
                cv2.putText(bgr, warn, (16, 122), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            viz.BAD, 2, cv2.LINE_AA)

            panels = [bgr, viz.render_3d(360, h, obs.feat, ghost,
                                         "current entry" if ghost else "", None,
                                         viz.screen_side(obs.pose2d), now - self.t0)]
            if ghost_img is not None:
                panels.append(viz.fit(ghost_img, h, h))
            viz.show(self.WINDOW, np.hstack(panels))
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                raise Quit()
            if k == ord("f"):
                viz.toggle_fullscreen(self.WINDOW)
            if k == ord("s"):
                return None
            if k == ord(" "):
                if t_start is None:
                    t_start = time.time()      # start the countdown
                else:
                    started = True             # skip the rest of it
        return pf.average_features(feats)

    @staticmethod
    def _missing(feat, use, hidden):
        """'' if this frame shows what the pose is about, else what's missing.
        A take must contain its own subject: a face pose needs your face, a
        hand pose a hand, and a body pose clearly visible arms (MediaPipe
        still guesses arms it can't see -- usually "down by your sides" --
        and a take of guesses records the wrong pose). Hidden poses are
        exempt from the arms rule: `neutral` *is* how you sit, hands
        off-frame and all."""
        if feat is None:
            return "can't see you"
        if "face" in use and float(feat["fconf"][0]) < 0.5:
            return "face not visible"
        if "hands" in use and float(feat["hconf"].max()) < 0.5:
            return "hand not visible -- hold it up in frame"
        if "body" in use and not hidden and pf.feature_evidence(feat) < MIN_RECORD_EVIDENCE:
            return "arms not clearly visible -- step back"
        return ""


def _record_items(args, items):
    """Record each manifest item in turn, saving after every pose."""
    index = load_index()
    by_id = {e["id"]: e for e in index["entries"]}
    rec = Recorder(args.camera)
    done = []
    try:
        for i, item in enumerate(items):
            pid = item["id"]
            prev = by_id.get(pid)
            ghost = pf.feature_from_json(prev["feat"]) if prev else None
            ip = find_image(item.get("image"))
            print(f"[{i + 1}/{len(items)}] {pid}: {item.get('hint', '')}")
            feat = rec.capture(item, args.delay, ghost, cv2.imread(ip) if ip else None)
            if feat is None:
                print("    skipped")
                continue
            use = item.get("use") or (prev or {}).get("use") or ["body"]
            by_id[pid] = make_entry(item, feat, "webcam", prev, use)
            index["entries"] = list(by_id.values())
            if pid == "neutral":
                set_baseline(index, feat)
            save_index(index)
            done.append(pid)
    except Quit:
        print("stopped -- everything recorded so far is saved")
    finally:
        rec.close()
    return done


def set_baseline(index, feat):
    """Your resting expression scores become the face calibration baseline.
    Recordings keep raw scores; the app calibrates them and the live face
    with whatever baseline is current, so recalibrating never goes stale."""
    if float(feat["fconf"][0]) < 0.5:
        print("    no face seen -- face calibration unchanged")
        return
    index["face_baseline"] = np.round(feat["face"], 4).tolist()
    top = np.argsort(-feat["face"])[:3]
    print("    face calibrated; your resting face reads "
          + ", ".join(f"{pf.BLEND_NAMES[i]} {feat['face'][i]:.2f}" for i in top))


def cmd_calibrate(args):
    """Capture just your resting face (a few seconds) as the calibration."""
    rec = Recorder(args.camera)
    try:
        feat = rec.capture({"id": "calibration", "label": "Face calibration", "use": ["face"],
                            "hint": "Relax your face and look at the screen, as you "
                                    "normally would"}, args.delay)
    except Quit:
        feat = None
    finally:
        rec.close()
    if feat is None:
        sys.exit("calibration cancelled")
    index = load_index()
    set_baseline(index, feat)
    save_index(index)


def cmd_record(args):
    manifest = load_manifest()
    item = next((p for p in manifest["poses"] if p["id"] == args.id), None)
    if item is None:
        item = {"id": args.id, "label": args.id}
        manifest["poses"].append(item)
        save_manifest(manifest)
        print(f"added '{args.id}' to manifest -- fill in image/sound later")
    if _record_items(args, [item]):
        cmd_check(args)


def cmd_record_all(args):
    """Walk through every pose in the manifest, recording each from webcam."""
    items = load_manifest()["poses"]
    if args.only:
        want = set(args.only.split(","))
        items = [p for p in items if p["id"] in want]
    if args.missing:
        have = {e["id"] for e in load_index()["entries"] if e.get("source") == "webcam"}
        items = [p for p in items if p["id"] not in have]
    if not items:
        sys.exit("nothing to record")
    print(f"Recording {len(items)} poses. Stand back so your head, shoulders and "
          "both hands are in frame.")
    print(f"Each pose: press SPACE when ready, {args.delay:.0f}s to get into position, then hold "
          "for about a second. The meme is shown on the right when it has one.\n")
    if _record_items(args, items):
        cmd_check(args)


# -------------------------------------------------------------------- seed
def cmd_seed(args):
    """
    Fill the index from the synthetic poses in test_separability.py, so the app
    runs before you have recorded or sourced anything. These are idealized
    stick figures and hand-set expressions, not real people: treat them as a
    starting point and replace each one with `record` as you go. Recorded or
    image-built entries are left alone unless --force is given.
    """
    import test_separability as ts

    items = {p["id"]: p for p in load_manifest()["poses"]}
    index = load_index()
    by_id = {e["id"]: e for e in index["entries"]}

    for pid in ts.SPECS:
        prev = by_id.get(pid)
        if prev and prev.get("source") != "synthetic" and not args.force:
            print(f"  {pid:16s} kept existing {prev.get('source')} entry")
            continue
        item = items.get(pid, {"id": pid, "label": pid,
                               "allow_mirror": pid not in ts.NO_MIRROR})
        by_id[pid] = make_entry(item, ts.seed_feature(pid), "synthetic",
                                use=ts.SPECS[pid].get("use"))
        print(f"  {pid:16s} seeded")

    index["entries"] = list(by_id.values())
    save_index(index)
    cmd_check(args)


# ------------------------------------------------------------------- check
def cmd_check(args):
    es = [e for e in load_index()["entries"]]
    if len(es) < 2:
        return
    for e in es:
        e["feat_arr"] = entry_feat(e)
    lib = [{"feat": e["feat_arr"], "allow_mirror": e.get("allow_mirror", True),
            "use": e.get("use"), "hidden": e.get("hidden")} for e in es]
    # Perform each entry exactly and rank the library the way the app does
    # (each entry's own focus, plus the specificity rule). The margin is how
    # far ahead it wins; small margins are where noise will cause trouble.
    rows = []
    for a, e in enumerate(es):
        ranked = pf.rank(e["feat_arr"], lib)
        rest = [(i, d) for i, d in ranked if i != a]
        own = next(d for i, d in ranked if i == a)
        rows.append((rest[0][1] - own, e["id"], es[rest[0][0]]["id"]))
    rows.sort()
    print(f"\n{len(es)} entries. Tightest margins (performing the first, how far "
          f"ahead of the second it wins; under {pf.MARGIN} the app won't choose):")
    for m, x, y in rows[:args_top(args)]:
        flag = "  <-- CONFUSABLE" if m < 2 * pf.MARGIN else ""
        print(f"  {m:+0.3f}  {x} vs {y}{flag}")


def args_top(args):
    return getattr(args, "top", None) or 10


# -------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build"); b.set_defaults(fn=cmd_build)
    b.add_argument("--only", help="comma-separated pose ids")
    b.add_argument("--force", action="store_true",
                   help="replace webcam recordings with image-derived poses")

    im = sub.add_parser("import"); im.set_defaults(fn=cmd_import)
    im.add_argument("folder", help="folder of images, inside library/")
    im.add_argument("--csv", help="CSV with Filename and Meme columns, for labels")
    im.add_argument("--force", action="store_true",
                    help="replace webcam recordings with image-derived poses")

    r = sub.add_parser("record"); r.set_defaults(fn=cmd_record)
    r.add_argument("--id", required=True)
    r.add_argument("--camera", type=int, default=0)
    r.add_argument("--delay", type=float, default=3.0)

    ra = sub.add_parser("record-all"); ra.set_defaults(fn=cmd_record_all)
    ra.add_argument("--camera", type=int, default=0)
    ra.add_argument("--delay", type=float, default=3.0,
                    help="seconds to get into each pose")
    ra.add_argument("--only", help="comma-separated pose ids")
    ra.add_argument("--missing", action="store_true",
                    help="skip poses already recorded from webcam")

    cal = sub.add_parser("calibrate"); cal.set_defaults(fn=cmd_calibrate)
    cal.add_argument("--camera", type=int, default=0)
    cal.add_argument("--delay", type=float, default=3.0)

    s = sub.add_parser("seed"); s.set_defaults(fn=cmd_seed)
    s.add_argument("--force", action="store_true",
                   help="overwrite recorded/image entries too")

    c = sub.add_parser("check"); c.set_defaults(fn=cmd_check)
    c.add_argument("--top", type=int, default=10)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
