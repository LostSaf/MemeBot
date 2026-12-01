"""
Runs MediaPipe's three landmark models on a frame and turns the result into a
matcher feature:

  pose  -- 33 body points, 2D and metric 3D   (pose_landmarker_*.task)
  face  -- 478 face points + 52 expression scores (face_landmarker.task)
  hands -- 21 points per hand, up to two hands   (hand_landmarker.task)

Face and hands are optional: if their model files are missing the tracker
runs body-only and says so once.
"""
from __future__ import annotations
import os
from dataclasses import dataclass, field

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

import posefeat as pf

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")
POSE_LITE = os.path.join(MODELS, "pose_landmarker_lite.task")
POSE_FULL = os.path.join(MODELS, "pose_landmarker_full.task")
FACE_MODEL = os.path.join(MODELS, "face_landmarker.task")
HAND_MODEL = os.path.join(MODELS, "hand_landmarker.task")
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/{0}/{1}/float16/latest/{1}.task"


@dataclass
class Observation:
    pose2d: list | None = None        # normalized pose landmarks (for drawing)
    face2d: list | None = None        # normalized face landmarks (for drawing)
    hands2d: list = field(default_factory=list)   # [(slot, normalized landmarks)]
    feat: dict | None = None          # matcher feature, or None
    xyz: np.ndarray | None = None     # pose world landmarks (for --dump)
    vis: np.ndarray | None = None
    face_raw: np.ndarray | None = None  # expression scores before calibration


def _require(path):
    if not os.path.exists(path):
        name = os.path.basename(path)[:-5]
        kind = name.replace("_lite", "").replace("_full", "")
        url = MODEL_URL.format(kind, name)
        raise SystemExit(f"Missing model {path}\nDownload it with:\n  curl -L -o {path} {url}")


class Tracker:
    """
    face_baseline: this person's resting expression scores (see
    posefeat.calibrate_face). When set, features carry calibrated scores and
    obs.face_raw keeps the originals. Leave it None to get raw scores, which
    is what recordings store.
    """

    def __init__(self, video=True, pose_model=POSE_LITE, face=True, hands=True,
                 face_baseline=None):
        mode = vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE
        base = lambda p: mp_python.BaseOptions(model_asset_path=p)
        self.video = video
        self.face_baseline = face_baseline
        _require(pose_model)
        self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=base(pose_model), running_mode=mode, num_poses=1,
            min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5, output_segmentation_masks=False))
        self.face = self.hands = None
        if face and os.path.exists(FACE_MODEL):
            self.face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                base_options=base(FACE_MODEL), running_mode=mode, num_faces=1,
                output_face_blendshapes=True))
        elif face:
            print(f"[tracker] no {FACE_MODEL} -- running without face expressions")
        if hands and os.path.exists(HAND_MODEL):
            self.hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
                base_options=base(HAND_MODEL), running_mode=mode, num_hands=2,
                min_hand_detection_confidence=0.5))
        elif hands:
            print(f"[tracker] no {HAND_MODEL} -- running without finger shapes")
        self._last_ms = -1

    def process(self, bgr, ts_ms=None) -> Observation:
        img = mp.Image(image_format=mp.ImageFormat.SRGB,
                       data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if self.video:
            ts = max(int(ts_ms), self._last_ms + 1)
            self._last_ms = ts
            run = lambda m: m.detect_for_video(img, ts)
        else:
            run = lambda m: m.detect(img)

        obs = Observation()
        rp = run(self.pose)
        if rp.pose_landmarks and rp.pose_world_landmarks:
            obs.pose2d = rp.pose_landmarks[0]
            obs.xyz, obs.vis = pf.landmarks_to_arrays(rp.pose_world_landmarks[0],
                                                      rp.pose_landmarks[0])

        face = None
        if self.face is not None:
            rf = run(self.face)
            if rf.face_landmarks:
                obs.face2d = rf.face_landmarks[0]
                if rf.face_blendshapes:
                    obs.face_raw = pf.face_vector(rf.face_blendshapes[0])
                    face = pf.calibrate_face(obs.face_raw, self.face_baseline)

        hands = {}
        if self.hands is not None:
            rh = run(self.hands)
            for i, lm in enumerate(rh.hand_landmarks):
                slot = self._slot(lm, obs.pose2d, rh.handedness[i] if rh.handedness else None)
                if slot is None or slot in hands:
                    continue
                world = np.array([[p.x, p.y, p.z] for p in rh.hand_world_landmarks[i]],
                                 dtype=np.float32)
                hands[slot] = pf.hand_vector(world, slot)
                obs.hands2d.append((slot, lm))

        f, ok = pf.extract_feature(obs.xyz, obs.vis, face, hands)
        if ok and pf.usable(f):
            obs.feat = f
        return obs

    @staticmethod
    def _slot(hand_lm, pose2d, handedness):
        """
        Which arm does this hand belong to? Nearest pose wrist when there is a
        body, so a hand is always paired with the arm the matcher sees. With no
        body (a face-and-hand close-up), fall back to MediaPipe's handedness.
        """
        w = np.array([hand_lm[0].x, hand_lm[0].y])
        if pose2d is not None:
            d = [np.linalg.norm(w - np.array([pose2d[i].x, pose2d[i].y]))
                 for i in (pf.L_WRIST, pf.R_WRIST)]
            if min(d) < 0.25:
                return int(np.argmin(d))
        if handedness:
            return 0 if handedness[0].category_name == "Left" else 1
        return None
