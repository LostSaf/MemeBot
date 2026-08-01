# meme mirror

Webcam in, meme out. Hold a pose, the matching meme appears beside you with a
sound effect.

```
pip install -r requirements.txt
mkdir -p models
curl -L -o models/pose_landmarker_lite.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
curl -L -o models/pose_landmarker_full.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task

python test_separability.py          # validates the math, needs nothing else
python indexer.py record --id t_pose # add poses from your webcam
python app.py                        # run it
```

`lite` is for the live loop, `full` for indexing still images — indexing is
offline so you can afford the slower, more accurate model there.

---

## Where I pushed back on your architecture

Your two-stage split (offline index, online lookup) is right and I kept it. Two
changes inside it:

**Neither raw coordinates nor joint angles — bone directions plus hand anchors.**
Raw landmark coordinates are unusable: they encode where you're standing and how
far from the camera. Joint angles are the standard answer and they're close, but
a scalar angle per joint throws away which way the limb points once you're in 3D
projection, and elbow angle alone can't tell a raised arm from a lowered one.

What's in `posefeat.py` is the unit **direction vector** of each limb segment,
expressed in a torso-aligned frame (origin at hip midpoint, up-axis along
hips→shoulders). That's translation-, scale-, and rotation-invariant, and
invariant to limb length — your proportions versus the meme subject's stop
mattering. Mirror invariance is a second scoring pass with left/right swapped
and the lateral axis negated, so you don't have to pose left-handed.

One thing MediaPipe will silently do to you: it normalizes x and y to 0..1
**independently**, so on a 16:9 frame the x axis is compressed by 1.78x relative
to y. Every angle you compute is wrong until you multiply x back by the aspect
ratio — and wrong by a *different* amount for your 16:9 webcam than for a 4:5
meme screenshot. `landmarks_to_arrays` handles it.

**Bone directions alone are not enough, and the test proved it.** Thinking-man,
facepalm and salute have nearly identical joint angles — the difference is
entirely *where the hand lands* (chin, eyes, temple), which a direction vector
cannot see. In the first version, salute and thinker scored 0.107 apart, deep
inside the confusable band. So each feature also carries **anchors**: the
position of each wrist relative to the head, in torso-length units. That
recovers the distinction and pushed salute/thinker to 0.848.

**Weighted RMS, not weighted mean.** A mean divides one badly-wrong limb by the
total weight of nine bones, and a 70° shoulder error came out as 0.107 — nothing.
RMS lets a single wrong limb dominate, which is the semantics you want: the pose
is wrong if *any* part of it is wrong. Legs are also down-weighted hard (0.15–0.25
vs 1.0 for arms), because in standing meme poses they barely vary and just dilute
the arm signal.

---

## Design questions, answered

**Similarity metric and threshold.** Weighted RMS over per-bone cosine distance
plus per-hand euclidean distance. Both defaults come from measurement, not
intuition — `test_separability.py` perturbs each pose with landmark noise and
±18% limb-length / ±12% torso-length changes and reports:

```
worst self-distance:  0.229  -> THRESHOLD must exceed this
smallest margin:      0.015  -> MARGIN must be under this
```

Hence `DEFAULT_THRESHOLD = 0.35` (headroom over 0.229) and `MARGIN = 0.05`.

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

Two known-difficult seeds in the shipped manifest:

- **thinker and facepalm sit 0.131 apart** even with anchors. That's a real
  physical similarity, not a metric failure — chin and eyes are a few centimetres
  apart. Pick one, or keep both and accept that the margin rule will sometimes
  correctly refuse to choose.
- **point_forward is pointed at the camera**, so the arm is foreshortened to
  almost zero 2D length and `extract_feature` drops those bones as meaningless.
  Record it rather than indexing it, and expect it to be the weakest entry. The
  principled fix is switching to `pose_world_landmarks` (metric 3D) for that pose
  class; I left the pipeline 2D because 2D matches how memes are framed.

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
