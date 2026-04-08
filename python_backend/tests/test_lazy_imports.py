import contextlib
import io
import subprocess
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import head_pose
import head_mouse


class LazyImportSmokeTests(unittest.TestCase):
    def run_python(self, code):
        return subprocess.run(
            [sys.executable, "-c", code],
            cwd=BACKEND_DIR,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

    def test_head_pose_module_import_is_lazy(self):
        result = self.run_python("import sys, head_pose; print('mediapipe' in sys.modules)")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "False")

    def test_head_mouse_module_import_is_lazy(self):
        result = self.run_python("import sys, head_mouse; print('mediapipe' in sys.modules)")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "False")

    def test_estimator_prints_startup_hint_before_loading(self):
        class FakeLandmarkerInstance:
            def close(self):
                return None

        class FakeFaceLandmarker:
            @staticmethod
            def create_from_options(options):
                return FakeLandmarkerInstance()

        class FakeFaceLandmarkerOptions:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        fake_mp = types.SimpleNamespace()
        fake_mp_python = types.SimpleNamespace(
            BaseOptions=lambda model_asset_path: {"model_asset_path": model_asset_path}
        )
        fake_vision = types.SimpleNamespace(
            RunningMode=types.SimpleNamespace(VIDEO="video"),
            FaceLandmarkerOptions=FakeFaceLandmarkerOptions,
            FaceLandmarker=FakeFaceLandmarker,
        )

        output = io.StringIO()
        with (
            mock.patch.object(head_pose, "_mp", None),
            mock.patch.object(head_pose, "_ensure_model"),
            mock.patch.object(
                head_pose,
                "_load_mediapipe",
                return_value=(fake_mp, fake_mp_python, fake_vision),
            ) as load_mediapipe,
            contextlib.redirect_stdout(output),
        ):
            estimator = head_pose.HeadPoseEstimator(verbose=True)

        self.assertIn("Loading MediaPipe face tracking", output.getvalue())
        load_mediapipe.assert_called_once()
        estimator.close()


class HeadMouseStateTests(unittest.TestCase):
    def make_landmarks(self):
        return [types.SimpleNamespace(x=0.5, y=0.5) for _ in range(400)]

    def test_ready_timeout_resets_lock_state(self):
        landmarks = self.make_landmarks()

        with (
            mock.patch.object(head_mouse.pyautogui, "size", return_value=(1920, 1080)),
            mock.patch.object(head_mouse.pyautogui, "moveTo"),
            mock.patch.object(head_mouse.pyautogui, "click"),
            mock.patch.object(head_mouse.time, "time", return_value=10.0),
        ):
            mouse = head_mouse.HeadMouse(show_cursor_overlay=False)
            mouse.calibrated = True
            mouse.neutral_x = 320.0
            mouse.neutral_y = 240.0
            mouse.ready = True
            mouse._ready_start = 6.0
            mouse._filter_x.x_prev = 320.0
            mouse._filter_y.x_prev = 240.0
            mouse._filter_x.t_prev = 9.9
            mouse._filter_y.t_prev = 9.9

            with mock.patch.object(head_mouse, "get_face_center", return_value=(320.0, 240.0)):
                state = mouse.update(landmarks, 640, 480)

        self.assertFalse(state["ready"])
        self.assertEqual(state["dwell_progress"], 0.0)

    def test_click_resets_ready_state_after_confirmed_blink(self):
        landmarks = self.make_landmarks()

        with (
            mock.patch.object(head_mouse.pyautogui, "size", return_value=(1920, 1080)),
            mock.patch.object(head_mouse.pyautogui, "moveTo"),
            mock.patch.object(head_mouse.pyautogui, "click") as click_mock,
            mock.patch.object(head_mouse.time, "time", return_value=10.0),
            mock.patch.object(head_mouse, "compute_ear", return_value=0.3),
        ):
            mouse = head_mouse.HeadMouse(show_cursor_overlay=False)
            mouse.calibrated = True
            mouse.neutral_x = 320.0
            mouse.neutral_y = 240.0
            mouse.ready = True
            mouse._ready_start = 9.7
            mouse._ready_x = 960.0
            mouse._ready_y = 540.0
            mouse._eye_closed = True
            mouse._eye_close_start = 9.8
            mouse._last_click = 0.0
            mouse._filter_x.x_prev = 320.0
            mouse._filter_y.x_prev = 240.0
            mouse._filter_x.t_prev = 9.9
            mouse._filter_y.t_prev = 9.9

            with mock.patch.object(head_mouse, "get_face_center", return_value=(320.0, 240.0)):
                state = mouse.update(landmarks, 640, 480)

        self.assertTrue(state["clicked"])
        self.assertFalse(state["ready"])
        click_mock.assert_called_once()


class HeadPoseMetricTests(unittest.TestCase):
    def make_landmarks(self):
        return [types.SimpleNamespace(x=0.5, y=0.5) for _ in range(478)]

    def test_compute_eye_metrics_returns_gaze_and_eye_opening(self):
        landmarks = self.make_landmarks()

        for idx in head_pose.LEFT_EYE_TOP + head_pose.RIGHT_EYE_TOP:
            landmarks[idx].y = 0.40
        for idx in head_pose.LEFT_EYE_BOTTOM + head_pose.RIGHT_EYE_BOTTOM:
            landmarks[idx].y = 0.60

        landmarks[head_pose.LEFT_EYE_CORNERS[0]].x = 0.40
        landmarks[head_pose.LEFT_EYE_CORNERS[1]].x = 0.60
        landmarks[head_pose.RIGHT_EYE_CORNERS[0]].x = 0.40
        landmarks[head_pose.RIGHT_EYE_CORNERS[1]].x = 0.60

        for idx in head_pose.LEFT_IRIS + head_pose.RIGHT_IRIS:
            landmarks[idx].y = 0.45

        eye_gaze_y, eye_ear = head_pose.compute_eye_metrics(landmarks)

        self.assertIsNotNone(eye_gaze_y)
        self.assertIsNotNone(eye_ear)
        self.assertAlmostEqual(eye_gaze_y, 0.25, places=2)
        self.assertGreater(eye_ear, 0.9)


if __name__ == "__main__":
    unittest.main()
