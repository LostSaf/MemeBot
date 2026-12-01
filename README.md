# meme mirror

Webcam in, meme out. Strike a pose, pull a face or make a hand sign, and the
matching meme appears beside you with a sound effect.

```
pip install -r requirements.txt
mkdir -p models
M=https://storage.googleapis.com/mediapipe-models
curl -L -o models/pose_landmarker_lite.task $M/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
curl -L -o models/pose_landmarker_full.task $M/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
curl -L -o models/face_landmarker.task      $M/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
curl -L -o models/hand_landmarker.task      $M/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task

python test_separability.py          # validates the math, needs nothing else
python indexer.py seed               # starter index: stick figures + set expressions
python indexer.py import library/collection --csv library/collection/Index.csv
python make_sounds.py                # a chime per meme
python indexer.py record-all         # record every pose as *you* do it
python app.py                        # run it
```

Three MediaPipe models run on every frame: **pose** (33 body points, in 3D),
**face** (478 points plus 52 expression scores — jaw open, smile, brow raise,
wink, side-eye…) and **hands** (21 points per hand, reduced to which fingers
are out, thumb up/down, palm facing, pinch). Each meme says what it's about
with `"use"`: `body`, `face`, `hands` or a mix. A face meme matches on your
expression; a body meme ignores your face, so a smile never spoils a T-pose.
Pose `lite` runs live and `full` indexes still images. Face and hands add
about 17 ms a frame; `app.py --body-only` skips them.

**Face calibration.** Expression scores are pitched differently for every
face — on one real webcam session, a relaxed face read its brows as ~0.6
"raised" — so a resting face can half-match brow-raising memes. Recording
`neutral` saves your resting scores as a baseline (so does
`indexer.py calibrate`, or pressing `c` in the app with a relaxed face), and
from then on only *changes* from your resting face count. Replaying that
session, calibration cut single-frame face-meme false alarms on resting frames
from 6.2% to 2.4%. Recordings keep raw scores and are calibrated at load, so
recalibrating never leaves them stale; meme images are other people's faces
and are left as they are.

The window shows your camera with every detected point (green body joints,
red when out of frame; white face mesh; orange/blue hands), a 3D view of you
against the closest meme, and bars comparing your expression and fingers with
that meme's.

**Importing a folder of memes** (`indexer.py import`): every image is run
through all three models and becomes an entry that matches on whatever was
found. Faces only count when they show a real expression, since a calm face
would match everyone. Images with nothing usable (cartoons, animals, text)
are still added, and work as soon as you `record` a pose for them. Keep meme
images out of git (`library/collection/` is ignored): they're other people's
pictures.

`seed` gets the app running before you've recorded anything, using the same
idealized skeletons the separability test uses. They're stick figures, not real
bodies, so matches will be looser than recorded ones. `record` replaces a
seeded entry, and `seed` never overwrites a recorded one unless you pass
`--force`. `make_sounds.py` likewise only fills in missing `.wav` files.

**Windows:** use Python 3.12 in a venv (`py -3.12 -m venv .venv`, then
`.venv\Scripts\activate`). `simpleaudio` is skipped there because it has no
prebuilt wheel and needs the MSVC build tools. The app falls back to the
standard library's `winsound`, which plays one sound at a time.

---

## Where I pushed back on your architecture

Your two-stage split (offline index, online lookup) is right and I kept it. Two
changes inside it:

**Neither raw coordinates nor joint angles — bone directions plus hand anchors.**
Raw landmark coordinates are unusable: they encode where you're standing and how
far from the camera. Joint angles are the standard answer and they're close, but
a scalar angle per joint throws away which way the limb points once you're in 3D
projection, and elbow angle alone can't tell a raised arm from a lowered one.

What's in `posefeat.py` is the unit **3D direction vector** of each limb
segment, taken from MediaPipe's `pose_world_landmarks` (the same model's
metric 3D skeleton, in metres, hip-centred) and expressed in a body-aligned
frame: up along hips→shoulders, lateral along the hip and shoulder lines,
forward toward the face. That's invariant to translation, scale, limb length
and camera viewpoint — your proportions versus the meme subject's stop
mattering, and so does the camera being off to one side. The forward axis takes
its sign from the nose rather than a cross product, so it means the same thing
whether or not the image was mirrored (the webcam is; meme photos aren't).
Mirror invariance is a second scoring pass with left/right swapped and the
lateral axis negated, so you don't have to pose left-handed.

The first version was 2D, from the normalized image landmarks. Two things were
wrong with that. MediaPipe normalizes x and y **independently**, so every angle
needed an aspect-ratio correction that differed between a 16:9 webcam and a 4:5
meme. More importantly, a limb pointed at the camera shrinks to nothing in 2D,
so `point_forward` was unusable and anything shot from an angle was distorted.
On the same stick figures and stress conditions, 2D missed 50 of 1200 trials
(39 of them from camera angle) and 3D misses 8, none from angle.

**Bone directions alone are not enough.** Thinking-man, facepalm and salute have
nearly identical arm directions — the difference is *where the hand lands*
(chin, eyes, temple). So each feature also carries:

- **anchors** — each hand's position relative to its own shoulder, in arm
  lengths. Measuring from the shoulder in arm units makes proportions cancel;
  measuring from the head in torso units (the first version) let short arms on
  a long torso put relaxed hands where hands-on-hips would be.
- **contacts** — how close each hand's knuckles are to the eyes and to the
  mouth, as a soft 0..1 proximity that saturates near the face. A linear
  distance barely tells "fist under chin" from "palm over eyes" (~8 cm apart);
  a proximity does. Contacts are weighted by how close the hand is in either
  pose, so they cost nothing for poses where the hands are nowhere near the face.

That took thinker/facepalm from 0.131 apart (deep in the confusable band) to
0.330, which the margin rule can now separate.

**A hidden `neutral` pose.** Arms relaxed at your sides is only ~0.33 from
hands-on-hips, so idling would keep triggering it. Rather than lower the
threshold for everything, `neutral` is a real library entry marked
`"hidden": true`: standing there matches it, and the app treats that match as
"no meme". Record your own (`indexer.py record --id neutral`) first. It's the
entry that benefits most from being your body rather than a stick figure.

**Weighted RMS, not weighted mean.** A mean divides one badly-wrong limb by the
total weight of nine bones, and a 70° shoulder error came out as 0.107 — nothing.
RMS lets a single wrong limb dominate, which is the semantics you want: the pose
is wrong if *any* part of it is wrong. Legs are also down-weighted hard (0.15–0.25
vs 1.0 for arms), because in standing meme poses they barely vary and just dilute
the arm signal.

---

## Design questions, answered

**Similarity metric and threshold.** Weighted RMS over per-bone cosine distance,
per-hand anchor distance, and face-contact difference. Both defaults come from
measurement, not intuition. `test_separability.py` perturbs each pose with
landmark noise (doubled in depth, MediaPipe's weakest axis), ±15% arm and ±12%
torso length, the camera 30° to the side or 20° above, and mirrored
handedness, 20 trials each, and reports:

```
mismatches: 9/1540  (light noise: 0)
self-distance  p95 0.258   p99 0.381  -> THRESHOLD must exceed this
margin  p1 0.051   p5 0.157  -> MARGIN must be under this
```

Hence `DEFAULT_THRESHOLD = 0.40` and `MARGIN = 0.05`. Sweeping the threshold:
at 0.40 the right meme is shown on ~98% of single frames, standing still
triggers nothing, and above 0.40 unlisted poses (a one-handed wave) start
triggering memes. The test passes if light noise has zero misses and the
overall miss rate is at most 1%.

**The no-match state you asked for** is enforced two ways. A candidate is
rejected if its distance exceeds the threshold, *and* separately if it fails to
beat the runner-up by `MARGIN`. That second rule is the one that matters: when
two memes are nearly tied, showing neither is better than showing a coin flip.
The HUD prints the live distance so you can see how close you are.

**Debouncing.** Majority vote over a sliding 5-frame window, needing 3 agreeing
frames to latch a match. Releasing back to no-match is deliberately more
sluggish — 6 consecutive frames of disagreement — so a moment of bad tracking
doesn't blink the meme off. Sound has a separate 1.2s per-meme cooldown, so
re-entering the same pose quickly won't machine-gun the audio. At 25 FPS the
3-frame vote costs about 120ms, which is what buys you the rest of the 300ms
budget.

**Threading.** Capture runs on its own thread writing into a **single-slot
buffer that's always overwritten**; the main thread runs pose → match → render.
The reason isn't throughput, it's staleness: if you call `cap.read()` inline,
OpenCV hands you the oldest frame in the driver queue, and you silently
accumulate delay. The loop will happily report 25 FPS while showing you a frame
from 400ms ago — you'd be chasing a latency bug that your FPS counter says
doesn't exist. Overwriting one slot guarantees you always process the newest
frame and drop the rest. Inference stays on the main thread on purpose: lite is
~12–18ms on CPU, comfortably inside budget, and a third thread would add a queue
hop of latency for nothing.

---

## Adding your own poses

`indexer.py record --id my_pose` is the reliable path — it captures the pose as
*your* body and *your* camera actually see it, and it never fails to detect.
`indexer.py build` runs over meme images in `manifest.json`, which is more
faithful to the source but fails on stylized art, heavy crops, and cartoons.

Either way, **run `indexer.py check` afterward.** It prints the pairwise distance
matrix and flags anything under 0.30. This is the whole game: a library of poses
that are individually great but mutually confusable will flicker, and you'll
blame the debouncing when the real problem is the library.

Still the closest pairs in the shipped manifest:

- **thinker / facepalm, 0.330 apart.** Separable now, but it's still the pair
  that misses most under heavy noise, and it depends on MediaPipe placing the
  knuckles accurately near your face. If they trade places on your webcam,
  record both, and run `check`.
- **neutral / hands_on_hips, 0.331 apart.** Record your own `neutral` so that
  it reflects how *you* stand.
- **A hand resting on your chest reads as thinker.** It's the same arm shape
  with the hand a few centimetres lower, and the stress test triggers it almost
  every time. Expect it, or give thinker a lower per-pose `threshold` in the
  manifest if it bothers you.
- **Depth is estimated, not measured.** A single camera can't see depth, and
  MediaPipe's z is a learned guess, accurate to a few centimetres at best. That
  is enough for limb directions, and why `point_forward` works now, but it's
  the first thing to suspect if a pose that differs mainly in depth is flaky.

---

## Sourcing memes and sounds

The honest answer: **most meme images are somebody's copyrighted photograph**,
and the meme layer on top doesn't change that. The template you're thinking of
usually traces back to a press photo, a film still, or a photographer's portrait.

For a personal project that never leaves your machine, the practical risk is
essentially nil, and a fair-dealing/fair-use argument is plausible — transformative,
non-commercial, no market substitution. I'm not a lawyer and that's not legal
advice; it's a description of where the actual risk lies. The moment it becomes a
public demo, a portfolio piece with hosted assets, a video, or anything with a
payment attached, that changes and you'd want to swap in licensed assets.

If you want it clean from the start:

- **Images** — Wikimedia Commons, Openverse, Pexels, Unsplash (check each item's
  licence individually, not the site's general vibe). Or shoot the poses yourself
  and caption them; a meme mirror where the memes are *you* is arguably funnier.
- **Sounds** — Freesound (filter to CC0), Pixabay audio, Zapsplat with attribution.
  Avoid the famous stings; the well-known ones are almost all owned.
- **Don't** scrape KnowYourMeme or Google Images programmatically. That's a ToS
  problem in addition to a copyright one.

The code is deliberately agnostic — `manifest.json` points at local files and
doesn't care where they came from. An entry with no image still works; you get a
label card and the sound.

---

## If you miss the latency target

Profile in this order. The HUD shows measured end-to-end latency (capture
timestamp → display) and rolling FPS, so you have numbers before you start.

1. **Confirm you're actually late.** Wave your hand and watch the HUD's ms
   figure. If FPS is fine but latency is high, it's staleness, not compute —
   check that the capture thread is running and `CAP_PROP_BUFFERSIZE` took
   effect on your backend (it's ignored on some).
2. **Camera exposure.** The single most common cause, and nobody expects it. In
   dim rooms webcams silently drop to 15 or even 10 FPS to lengthen exposure.
   No amount of code tuning fixes this. Turn on a light, or pin
   `CAP_PROP_AUTO_EXPOSURE` and `CAP_PROP_FPS`.
3. **Capture resolution.** 960×540 is the default; 640×360 roughly halves the
   colour-convert and resize cost. Pose accuracy barely moves — the model
   downsamples internally anyway.
4. **The `cv2.cvtColor` + `mp.Image` construction** per frame. Reuse buffers if
   this shows up hot.
5. **The model.** If you swapped to `full` or `heavy` for the live loop, swap
   back to `lite`. Heavy is 5–10x slower and adds nothing for poses this coarse.
6. **The vote window.** `VOTE_NEEDED = 3` is ~120ms at 25 FPS. Dropping to 2
   buys you 40ms at the cost of more flicker. Do this last — it trades
   correctness for a number.

Matching itself is not worth profiling at this scale: ten entries × nine bones is
microseconds. If you grow past a few hundred poses, vectorize `rank()` into a
single matrix multiply against a stacked array rather than reaching for a
nearest-neighbour library.
