"""
Head Pose Estimation using MediaPipe Tasks API (FaceLandmarker) + OpenCV solvePnP.
Compatible with mediapipe >= 0.10.x and Python 3.12+.
Returns yaw, pitch, roll in degrees.

Uses 14 landmarks for robust PnP estimation.
Includes One Euro Filter for smooth, low-latency output.

Requires the model file: face_landmarker.task
Auto-downloads on first run if missing.
"""

import os
import math
import sys
import time
import urllib.request
import cv2
import numpy as np

# 14 landmarks for robust head pose estimation
# Covers forehead, eyes, nose, cheeks, mouth, chin
POSE_LANDMARKS = [
    1,    # nose tip
    33,   # left eye inner corner
    263,  # right eye inner corner
    61,   # left mouth corner
    291,  # right mouth corner
    199,  # chin bottom
    10,   # forehead top center
    152,  # chin tip
    234,  # left cheek
    454,  # right cheek
    127,  # left brow outer
    356,  # right brow outer
    4,    # nose bridge
    168,  # between eyes (glabella)
]

LEFT_EYE_TOP = [160, 158]
LEFT_EYE_BOTTOM = [153, 144]
RIGHT_EYE_TOP = [385, 387]
RIGHT_EYE_BOTTOM = [373, 380]
LEFT_EYE_CORNERS = [33, 133]
RIGHT_EYE_CORNERS = [362, 263]
RIGHT_IRIS = [468, 469, 470, 471, 472]
LEFT_IRIS = [473, 474, 475, 476, 477]

# Corresponding 3D model points (generic face, mm-scale)
MODEL_POINTS = np.array([
    [0.0,    0.0,     0.0],      # 1   nose tip
    [-225.0, 170.0,  -135.0],    # 33  left eye inner
    [225.0,  170.0,  -135.0],    # 263 right eye inner
    [-150.0, -150.0, -125.0],    # 61  left mouth corner
    [150.0,  -150.0, -125.0],    # 291 right mouth corner
    [0.0,    -330.0,  -65.0],    # 199 chin bottom
    [0.0,    450.0,  -100.0],    # 10  forehead top
    [0.0,    -280.0,  -50.0],    # 152 chin tip
    [-400.0, 100.0,  -200.0],    # 234 left cheek
    [400.0,  100.0,  -200.0],    # 454 right cheek
    [-330.0, 250.0,  -120.0],    # 127 left brow outer
    [330.0,  250.0,  -120.0],    # 356 right brow outer
    [0.0,    60.0,    25.0],     # 4   nose bridge
    [0.0,    250.0,  -80.0],     # 168 glabella
], dtype=np.float64)

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")

MEDIAPIPE_STARTUP_HINT = (
    "[Init] Loading MediaPipe face tracking. First launch can take a few "
    "seconds while importing dependencies or downloading the model."
)

_mp = None
_mp_python = None
_vision = None


# ── One Euro Filter ──────────────────────────────────────────
# Smooth when slow, responsive when fast.
# Reference: Casiez et al., "1€ Filter", CHI 2012
class OneEuroFilter:
    def __init__(self, min_cutoff=1.0, beta=0.007, d_cutoff=1.0):
        self.min_cutoff = min_cutoff   # minimum cutoff frequency (Hz), lower = smoother
        self.beta = beta               # speed coefficient, higher = more responsive to fast moves
        self.d_cutoff = d_cutoff
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None

    def _alpha(self, cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t=None):
        if t is None:
            t = time.time()
        if self.t_prev is None:
            self.x_prev = x
            self.t_prev = t
            self.dx_prev = 0.0
            return x

        dt = t - self.t_prev
        if dt <= 0:
            dt = 1 / 30.0  # fallback ~30fps
        self.t_prev = t

        # Derivative (speed)
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        self.dx_prev = dx_hat

        # Adaptive cutoff
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)

        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev = x_hat
        return x_hat


def _ensure_model():
    """Download the FaceLandmarker model if it doesn't exist."""
    if not os.path.exists(MODEL_PATH):
        print(f"[HeadPose] Downloading face_landmarker.task ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print(f"[HeadPose] Model saved to {MODEL_PATH}")


def _load_mediapipe():
    """Import MediaPipe lazily so module import stays lightweight."""
    global _mp, _mp_python, _vision
    if _mp is not None:
        return _mp, _mp_python, _vision

    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
    except ImportError as exc:
        raise RuntimeError(
            "MediaPipe is not available. Install dependencies with "
            "`python -m pip install -r requirements.txt`."
        ) from exc

    _mp = mp
    _mp_python = mp_python
    _vision = vision
    return _mp, _mp_python, _vision


def print_mediapipe_startup_hint(stream=None):
    """Emit a clear startup hint before MediaPipe begins importing."""
    target = stream or sys.stdout
    print(MEDIAPIPE_STARTUP_HINT, file=target, flush=True)


def _dist2d(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def _mean_xy(landmarks, indices):
    points = [(landmarks[idx].x, landmarks[idx].y) for idx in indices if idx < len(landmarks)]
    if not points:
        return None
    xs, ys = zip(*points)
    return float(np.mean(xs)), float(np.mean(ys))


def compute_eye_metrics(landmarks):
    """Return normalized iris Y position and average eye openness."""
    def eye_gaze_ratio(top_idxs, bottom_idxs, iris_idxs):
        top = _mean_xy(landmarks, top_idxs)
        bottom = _mean_xy(landmarks, bottom_idxs)
        iris = _mean_xy(landmarks, iris_idxs)
        if not top or not bottom or not iris:
            return None
        eye_height = bottom[1] - top[1]
        if abs(eye_height) < 1e-6:
            return None
        ratio = (iris[1] - top[1]) / eye_height
        return max(0.0, min(1.0, ratio))

    def eye_ear(top_idxs, bottom_idxs, corner_idxs):
        top = _mean_xy(landmarks, top_idxs)
        bottom = _mean_xy(landmarks, bottom_idxs)
        corners = _mean_xy(landmarks, corner_idxs)
        if not top or not bottom or not corners:
            return None
        left_corner = (landmarks[corner_idxs[0]].x, landmarks[corner_idxs[0]].y)
        right_corner = (landmarks[corner_idxs[1]].x, landmarks[corner_idxs[1]].y)
        horiz = _dist2d(left_corner, right_corner)
        if horiz < 1e-6:
            return None
        vert = _dist2d(top, bottom)
        return vert / horiz

    gaze_values = [
        eye_gaze_ratio(LEFT_EYE_TOP, LEFT_EYE_BOTTOM, LEFT_IRIS),
        eye_gaze_ratio(RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM, RIGHT_IRIS),
    ]
    gaze_values = [value for value in gaze_values if value is not None]
    eye_gaze_y = float(np.mean(gaze_values)) if gaze_values else None

    left_ear_value = eye_ear(LEFT_EYE_TOP, LEFT_EYE_BOTTOM, LEFT_EYE_CORNERS)
    right_ear_value = eye_ear(RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM, RIGHT_EYE_CORNERS)
    ear_values = [v for v in [left_ear_value, right_ear_value] if v is not None]
    eye_ear_value = float(np.mean(ear_values)) if ear_values else None

    return eye_gaze_y, eye_ear_value, left_ear_value, right_ear_value


class HeadPoseEstimator:
    def __init__(self, smooth=True, min_cutoff=1.5, beta=0.01, verbose=True):
        if verbose and _mp is None:
            print_mediapipe_startup_hint()

        _ensure_model()
        mp, mp_python, vision = _load_mediapipe()
        self._mp = mp

        base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)
        self._camera_matrix = None
        self._dist_coeffs = np.zeros((4, 1), dtype=np.float64)
        self._frame_ts = 0

        # One Euro Filters for yaw, pitch, roll
        self._smooth = smooth
        if smooth:
            self._yaw_filter = OneEuroFilter(min_cutoff=min_cutoff, beta=beta)
            self._pitch_filter = OneEuroFilter(min_cutoff=min_cutoff, beta=beta)
            self._roll_filter = OneEuroFilter(min_cutoff=min_cutoff, beta=beta)

        # Store previous rvec/tvec for solvePnP warm-start
        self._prev_rvec = None
        self._prev_tvec = None

        # Last detected landmarks (exposed for direct 2D access)
        self.last_landmarks = None

    def _get_camera_matrix(self, frame_w, frame_h):
        if self._camera_matrix is None or self._camera_matrix[0, 2] != frame_w / 2:
            focal_length = frame_w
            cx, cy = frame_w / 2, frame_h / 2
            self._camera_matrix = np.array([
                [focal_length, 0, cx],
                [0, focal_length, cy],
                [0, 0, 1],
            ], dtype=np.float64)
        return self._camera_matrix

    def estimate(self, frame):
        """
        Estimate head pose from a BGR frame.

        Returns:
            dict with 'yaw', 'pitch', 'roll' (degrees, filtered),
            'raw_yaw', 'raw_pitch', 'raw_roll' (unfiltered),
            'nose_x', 'nose_y' (normalized 0-1),
            'mouth_ratio' (0-1, higher = more open),
            'eye_gaze_y' (0=looking up, 1=looking down),
            'eye_ear' (average eye openness ratio),
            or None if no face detected.
        """
        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)

        self._frame_ts += 33
        results = self.landmarker.detect_for_video(mp_image, self._frame_ts)

        if not results.face_landmarks or len(results.face_landmarks) == 0:
            return None

        landmarks = results.face_landmarks[0]
        self.last_landmarks = landmarks

        # Extract 2D image points for 14 landmarks
        image_points = np.array([
            [landmarks[idx].x * w, landmarks[idx].y * h]
            for idx in POSE_LANDMARKS
        ], dtype=np.float64)

        cam_matrix = self._get_camera_matrix(w, h)

        # Use previous solution as initial guess for temporal coherence
        use_extrinsic = self._prev_rvec is not None
        success, rvec, tvec = cv2.solvePnP(
            MODEL_POINTS, image_points, cam_matrix, self._dist_coeffs,
            rvec=self._prev_rvec, tvec=self._prev_tvec,
            useExtrinsicGuess=use_extrinsic,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not success:
            return None

        self._prev_rvec = rvec.copy()
        self._prev_tvec = tvec.copy()

        rotation_mat, _ = cv2.Rodrigues(rvec)
        proj_matrix = np.hstack((rotation_mat, tvec))
        euler = cv2.decomposeProjectionMatrix(proj_matrix)[6]

        raw_pitch = float(euler[0, 0])
        raw_yaw = float(euler[1, 0])
        raw_roll = float(euler[2, 0])

        # Normalize pitch: decomposeProjectionMatrix can return pitch near ±180°
        # when looking straight ahead. Shift so forward-facing = ~0°.
        if raw_pitch > 90:
            raw_pitch -= 180
        elif raw_pitch < -90:
            raw_pitch += 180

        # Apply One Euro Filter
        t = time.time()
        if self._smooth:
            yaw = self._yaw_filter(raw_yaw, t)
            pitch = self._pitch_filter(raw_pitch, t)
            roll = self._roll_filter(raw_roll, t)
        else:
            yaw, pitch, roll = raw_yaw, raw_pitch, raw_roll

        # Nose tip
        nose = landmarks[1]

        # Mouth openness
        upper_lip = landmarks[13]
        lower_lip = landmarks[14]
        face_top = landmarks[10]
        face_bottom = landmarks[152]
        face_height = ((face_top.x - face_bottom.x)**2 + (face_top.y - face_bottom.y)**2) ** 0.5
        mouth_gap = ((upper_lip.x - lower_lip.x)**2 + (upper_lip.y - lower_lip.y)**2) ** 0.5
        mouth_ratio = mouth_gap / face_height if face_height > 0 else 0.0
        eye_gaze_y, eye_ear_value, left_ear_val, right_ear_val = compute_eye_metrics(landmarks)

        # ── Iris-based gaze (week6-style) ──
        # Iris landmarks 468-472 (left), 473-477 (right). Offset of iris
        # center from midpoint of eye corners = horizontal gaze vector.
        gaze_x = None
        gaze_y = None
        try:
            if len(landmarks) >= 478:
                l_iris = landmarks[468]
                r_iris = landmarks[473]
                l_inner = landmarks[133]; l_outer = landmarks[33]
                r_inner = landmarks[362]; r_outer = landmarks[263]
                l_off_x = l_iris.x - (l_inner.x + l_outer.x) / 2
                r_off_x = r_iris.x - (r_inner.x + r_outer.x) / 2
                l_off_y = l_iris.y - (l_inner.y + l_outer.y) / 2
                r_off_y = r_iris.y - (r_inner.y + r_outer.y) / 2
                gaze_x = (l_off_x + r_off_x) / 2
                gaze_y = (l_off_y + r_off_y) / 2
        except Exception:
            pass

        # Extract blendshapes if available
        blendshapes = {}
        if results.face_blendshapes and len(results.face_blendshapes) > 0:
            for bs in results.face_blendshapes[0]:
                blendshapes[bs.category_name] = round(bs.score, 4)

        return {
            "yaw": round(yaw, 2),
            "pitch": round(pitch, 2),
            "roll": round(roll, 2),
            "raw_yaw": round(raw_yaw, 1),
            "raw_pitch": round(raw_pitch, 1),
            "raw_roll": round(raw_roll, 1),
            "nose_x": round(nose.x, 4),
            "nose_y": round(nose.y, 4),
            "mouth_ratio": round(mouth_ratio, 4),
            "eye_gaze_y": round(eye_gaze_y, 4) if eye_gaze_y is not None else None,
            "eye_ear": round(eye_ear_value, 4) if eye_ear_value is not None else None,
            "left_ear": round(left_ear_val, 4) if left_ear_val is not None else None,
            "right_ear": round(right_ear_val, 4) if right_ear_val is not None else None,
            "gaze_x": round(gaze_x, 5) if gaze_x is not None else None,
            "gaze_y": round(gaze_y, 5) if gaze_y is not None else None,
            "blendshapes": blendshapes,
        }

    def close(self):
        self.landmarker.close()


# Quick standalone test
if __name__ == "__main__":
    cap = cv2.VideoCapture(0)
    estimator = HeadPoseEstimator()

    print("Head Pose Estimator (14-point + One Euro Filter) — press 'q' to quit")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        pose = estimator.estimate(frame)
        if pose:
            text = f"Yaw:{pose['yaw']:+6.1f}  Pitch:{pose['pitch']:+6.1f}  Roll:{pose['roll']:+6.1f}"
            raw = f"Raw  Y:{pose['raw_yaw']:+6.1f}  P:{pose['raw_pitch']:+6.1f}  Mouth:{pose['mouth_ratio']:.3f}"
            cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, raw, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

        cv2.imshow("Head Pose", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    estimator.close()
