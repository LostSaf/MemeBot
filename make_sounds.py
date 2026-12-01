#!/usr/bin/env python3
"""
Write a short synthesized placeholder sound for every pose in the manifest.

Each pose gets its own little motif, so you can tell matches apart by ear
without sourcing any audio. Output is 16-bit mono PCM .wav, the only format
the app's players accept. Existing files are never overwritten unless you pass
--force, so real sounds you drop into library/sounds/ are safe.

  python make_sounds.py
"""
from __future__ import annotations
import argparse
import json
import os
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(HERE, "library")
MANIFEST = os.path.join(LIB, "manifest.json")
RATE = 22050

# note names -> Hz (equal temperament, A4 = 440)
_SEMI = {"C": -9, "D": -7, "E": -5, "F": -4, "G": -2, "A": 0, "B": 2}


def hz(note: str) -> float:
    name, octave = note[:-1], int(note[-1])
    semis = _SEMI[name[0]] + (1 if "#" in name else 0) - (1 if name.endswith("b") else 0)
    return 440.0 * 2 ** ((semis + 12 * (octave - 4)) / 12)


# id -> (waveform, [(note or None for rest, seconds), ...])
MOTIFS = {
    "t_pose":        ("square",   [("C5", .09), ("C5", .09), ("G5", .22)]),
    "arms_up":       ("triangle", [("C5", .08), ("E5", .08), ("G5", .08), ("C6", .30)]),
    "thinker":       ("sine",     [("A4", .18), (None, .05), ("E5", .18), ("C5", .30)]),
    "arms_crossed":  ("square",   [("E4", .14), ("C4", .30)]),
    "hands_on_hips": ("triangle", [("G4", .10), ("C5", .10), ("G4", .10), ("C5", .22)]),
    "flex":          ("saw",      [("C4", .08), ("G4", .08), ("C5", .32)]),
    "bolt":          ("saw",      [("G5", .05), ("D6", .05), ("G6", .28)]),
    "facepalm":      ("sine",     [("D5", .16), ("C#5", .16), ("C5", .16), ("B4", .40)]),
    "point_forward": ("square",   [("A5", .10), (None, .04), ("A5", .10), ("E6", .22)]),
    "salute":        ("triangle", [("G4", .12), ("C5", .12), ("E5", .12), ("G5", .34)]),
}
_SCALE = ["C5", "D5", "E5", "G5", "A5", "C6", "D6", "E6"]
_SHAPES = ["sine", "triangle", "square", "saw"]


def motif_for(pid: str):
    """A deterministic little tune for any id without a hand-written motif, so
    every imported meme gets its own recognisable sound."""
    import zlib
    h = zlib.crc32(pid.encode("utf-8"))
    notes = []
    for k in range(3 + h % 2):
        notes.append((_SCALE[(h >> (3 * k + 2)) % len(_SCALE)], 0.08 + 0.04 * ((h >> (k + 11)) % 3)))
    notes[-1] = (notes[-1][0], 0.26)
    return _SHAPES[(h >> 20) % len(_SHAPES)], notes


def tone(freq: float, secs: float, shape: str) -> np.ndarray:
    t = np.arange(int(RATE * secs)) / RATE
    ph = (freq * t) % 1.0
    if shape == "square":
        y = np.where(ph < 0.5, 1.0, -1.0) * 0.55
    elif shape == "triangle":
        y = 4.0 * np.abs(ph - 0.5) - 1.0
    elif shape == "saw":
        y = (2.0 * ph - 1.0) * 0.6
    else:
        y = np.sin(2 * np.pi * freq * t)
    # 5ms attack, exponential decay: no clicks, sounds plucked rather than buzzy
    env = np.minimum(1.0, t / 0.005) * np.exp(-t * 4.0 / max(secs, 1e-3))
    return y * env


def render(shape: str, notes) -> np.ndarray:
    parts = [np.zeros(int(RATE * d)) if n is None else tone(hz(n), d, shape)
             for n, d in notes]
    y = np.concatenate(parts + [np.zeros(int(RATE * 0.03))])
    return (y / max(np.abs(y).max(), 1e-6) * 0.7 * 32767).astype(np.int16)


def write_wav(path: str, pcm: np.ndarray):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite existing files")
    args = ap.parse_args()

    with open(MANIFEST) as f:
        poses = json.load(f)["poses"]
    for p in poses:
        rel = p.get("sound")
        if not rel:
            continue
        path = os.path.join(LIB, rel)
        if os.path.exists(path) and not args.force:
            print(f"  {p['id']:16s} exists, kept")
            continue
        write_wav(path, render(*(MOTIFS.get(p["id"]) or motif_for(p["id"]))))
        print(f"  {p['id']:16s} wrote {rel}")


if __name__ == "__main__":
    main()
