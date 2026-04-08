"""
Head Mouse Controller with Dwell + Blink-to-Click.

Moves the system cursor via head position tracking (8 face landmarks).
Click: cursor stays still 0.5s -> "READY" ring appears -> blink to confirm click.
Shows a small cursor overlay so you can see locking progress near the pointer.

Standalone usage:
    python head_mouse.py            # default
    python head_mouse.py --no-preview   # hide OpenCV window

Integrated usage:
    from head_mouse import HeadMouse
    mouse = HeadMouse()
"""

import sys
import time
import math
import cv2
import numpy as np
import pyautogui

from head_pose import HeadPoseEstimator

# ── Landmarks to track (averaged for stability) ──────────
TRACK_LANDMARKS = [
    1,    # nose tip
    4,    # nose bridge
    10,   # forehead top center
    168,  # glabella (between eyes)
    105,  # left eyebrow inner
    334,  # right eyebrow inner
    107,  # left eyebrow mid
    336,  # right eyebrow mid
]

# ── Eye landmarks for EAR (Eye Aspect Ratio) ─────────────
# Each list: [outer_corner, upper_outer, upper_inner, inner_corner, lower_inner, lower_outer]
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# ── Cursor movement ──────────────────────────────────────
RANGE_X = 53.0        # camera px of head movement = full screen width
RANGE_Y = 30.0        # camera px of head movement = full screen height
DEADZONE_PX = 2.0     # ignore tiny movements
SMOOTHING = 0.65      # EMA smoothing factor (higher = smoother but laggier)
CALIBRATION_FRAMES = 60  # ~2 sec at 30fps

# ── Dwell detection ──────────────────────────────────────
DWELL_RADIUS = 35      # screen px — cursor must stay within this circle
DWELL_TIME = 0.5       # seconds of stillness to enter ready state

# ── Ready state ──────────────────────────────────────────
READY_TIMEOUT = 3.0    # seconds — ready state expires if no blink

# ── Blink detection ──────────────────────────────────────
EAR_THRESHOLD = 0.21   # EAR below this = eye closed
BLINK_MIN_MS = 150     # ms — shorter than this is a natural blink, ignore
BLINK_MAX_MS = 800     # ms — longer than this is just eyes closed, ignore
CLICK_COOLDOWN = 0.5   # seconds between clicks

# ── Cursor overlay ────────────────────────────────────────
CURSOR_OVERLAY_SIZE = 84
CURSOR_OVERLAY_OFFSET_X = 18
CURSOR_OVERLAY_OFFSET_Y = 18
CURSOR_OVERLAY_SHOW_THRESHOLD = 0.05
CURSOR_OVERLAY_FLASH_TIME = 0.35

pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0


# ── One Euro Filter (same as head_cursor.py) ─────────────
class OneEuroFilter1D:
    def __init__(self, min_cutoff=1.5, beta=0.007, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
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
            return x
        dt = max(t - self.t_prev, 1e-6)
        self.t_prev = t
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        self.dx_prev = dx_hat
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev = x_hat
        return x_hat


# ── Helpers ──────────────────────────────────────────────

def _dist2d(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def compute_ear(landmarks, eye_indices):
    """Eye Aspect Ratio — drops to ~0.1 when eye is closed."""
    pts = [(landmarks[i].x, landmarks[i].y) for i in eye_indices]
    vert1 = _dist2d(pts[1], pts[5])
    vert2 = _dist2d(pts[2], pts[4])
    horiz = _dist2d(pts[0], pts[3])
    if horiz < 1e-6:
        return 0.3  # fallback
    return (vert1 + vert2) / (2.0 * horiz)


def get_face_center(landmarks, cam_w, cam_h):
    """Average tracked landmark positions in camera pixels."""
    xs = [landmarks[idx].x * cam_w for idx in TRACK_LANDMARKS]
    ys = [landmarks[idx].y * cam_h for idx in TRACK_LANDMARKS]
    return float(np.mean(xs)), float(np.mean(ys))


class CursorOverlay:
    """Windows-native cursor overlay with a label and progress bar."""

    PM_REMOVE = 0x0001
    WM_SETFONT = 0x0030
    SW_HIDE = 0
    SW_SHOWNOACTIVATE = 4
    SWP_NOSIZE = 0x0001
    SWP_NOACTIVATE = 0x0010
    SWP_SHOWWINDOW = 0x0040
    WS_CHILD = 0x40000000
    WS_VISIBLE = 0x10000000
    WS_POPUP = 0x80000000
    WS_EX_TOPMOST = 0x00000008
    WS_EX_TRANSPARENT = 0x00000020
    WS_EX_TOOLWINDOW = 0x00000080
    WS_EX_LAYERED = 0x00080000
    WS_EX_NOACTIVATE = 0x08000000
    SS_CENTER = 0x00000001
    PBM_SETRANGE32 = 0x0406
    PBM_SETPOS = 0x0402
    PBM_SETSTATE = 0x0410
    PBST_NORMAL = 0x0001
    PBST_ERROR = 0x0002
    PBST_PAUSED = 0x0003
    LWA_ALPHA = 0x00000002
    ICC_PROGRESS_CLASS = 0x00000020
    COLOR_WINDOW = 5
    DEFAULT_GUI_FONT = 17
    IDC_ARROW = 32512
    HWND_TOPMOST = -1

    def __init__(self):
        self.enabled = False
        self._visible = False
        self._flash_until = 0.0
        self._hwnd = None
        self._label_hwnd = None
        self._progress_hwnd = None
        self._font = None

        if sys.platform != "win32":
            print("[CursorOverlay] Disabled: Windows overlay is only supported on win32.")
            return

        try:
            import ctypes
            from ctypes import wintypes

            self._ctypes = ctypes
            self._wintypes = wintypes
            self._user32 = ctypes.windll.user32
            self._gdi32 = ctypes.windll.gdi32
            self._kernel32 = ctypes.windll.kernel32
            self._comctl32 = ctypes.windll.comctl32
            self._kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
            self._kernel32.GetModuleHandleW.restype = ctypes.c_void_p
            self._user32.LoadCursorW.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            self._user32.LoadCursorW.restype = ctypes.c_void_p
            self._user32.RegisterClassW.argtypes = [ctypes.c_void_p]
            self._user32.RegisterClassW.restype = wintypes.ATOM
            self._user32.CreateWindowExW.argtypes = [
                wintypes.DWORD,
                wintypes.LPCWSTR,
                wintypes.LPCWSTR,
                wintypes.DWORD,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            self._user32.CreateWindowExW.restype = ctypes.c_void_p
            self._user32.SetLayeredWindowAttributes.argtypes = [
                ctypes.c_void_p,
                wintypes.COLORREF,
                wintypes.BYTE,
                wintypes.DWORD,
            ]
            self._user32.SetLayeredWindowAttributes.restype = wintypes.BOOL
            self._user32.SetWindowPos.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                wintypes.UINT,
            ]
            self._user32.SetWindowPos.restype = wintypes.BOOL
            self._user32.ShowWindow.argtypes = [ctypes.c_void_p, ctypes.c_int]
            self._user32.ShowWindow.restype = wintypes.BOOL
            self._user32.SetWindowTextW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
            self._user32.SetWindowTextW.restype = wintypes.BOOL
            self._user32.SendMessageW.argtypes = [
                ctypes.c_void_p,
                wintypes.UINT,
                wintypes.WPARAM,
                wintypes.LPARAM,
            ]
            self._user32.SendMessageW.restype = ctypes.c_ssize_t
            self._user32.DestroyWindow.argtypes = [ctypes.c_void_p]
            self._user32.DestroyWindow.restype = wintypes.BOOL
            self._user32.PeekMessageW.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                wintypes.UINT,
                wintypes.UINT,
                wintypes.UINT,
            ]
            self._user32.PeekMessageW.restype = wintypes.BOOL
            self._user32.TranslateMessage.argtypes = [ctypes.c_void_p]
            self._user32.TranslateMessage.restype = wintypes.BOOL
            self._user32.DispatchMessageW.argtypes = [ctypes.c_void_p]
            self._user32.DispatchMessageW.restype = ctypes.c_ssize_t
            self._user32.DefWindowProcW.argtypes = [
                wintypes.HWND,
                wintypes.UINT,
                wintypes.WPARAM,
                wintypes.LPARAM,
            ]
            self._user32.DefWindowProcW.restype = ctypes.c_ssize_t
            self._create_window()
            self.enabled = True
        except Exception as exc:
            print(f"[CursorOverlay] Disabled: {exc}")
            self.close()

    def _create_window(self):
        ctypes = self._ctypes
        wintypes = self._wintypes

        WNDPROC = ctypes.WINFUNCTYPE(
            ctypes.c_ssize_t,
            wintypes.HWND,
            wintypes.UINT,
            wintypes.WPARAM,
            wintypes.LPARAM,
        )

        class WNDCLASSW(ctypes.Structure):
            _fields_ = [
                ("style", wintypes.UINT),
                ("lpfnWndProc", WNDPROC),
                ("cbClsExtra", ctypes.c_int),
                ("cbWndExtra", ctypes.c_int),
                ("hInstance", ctypes.c_void_p),
                ("hIcon", ctypes.c_void_p),
                ("hCursor", ctypes.c_void_p),
                ("hbrBackground", ctypes.c_void_p),
                ("lpszMenuName", wintypes.LPCWSTR),
                ("lpszClassName", wintypes.LPCWSTR),
            ]

        class INITCOMMONCONTROLSEX(ctypes.Structure):
            _fields_ = [
                ("dwSize", wintypes.DWORD),
                ("dwICC", wintypes.DWORD),
            ]

        @WNDPROC
        def wnd_proc(hwnd, msg, wparam, lparam):
            return self._user32.DefWindowProcW(hwnd, msg, wparam, lparam)

        self._wnd_proc = wnd_proc
        self._class_name = "HeadMouseCursorOverlay"
        hinstance = self._kernel32.GetModuleHandleW(None)

        icc = INITCOMMONCONTROLSEX(
            dwSize=ctypes.sizeof(INITCOMMONCONTROLSEX),
            dwICC=self.ICC_PROGRESS_CLASS,
        )
        self._comctl32.InitCommonControlsEx(ctypes.byref(icc))

        wnd_class = WNDCLASSW()
        wnd_class.lpfnWndProc = self._wnd_proc
        wnd_class.hInstance = hinstance
        wnd_class.hCursor = self._user32.LoadCursorW(None, self.IDC_ARROW)
        wnd_class.hbrBackground = ctypes.c_void_p(self.COLOR_WINDOW + 1)
        wnd_class.lpszClassName = self._class_name
        self._user32.RegisterClassW(ctypes.byref(wnd_class))

        ex_style = (
            self.WS_EX_TOPMOST
            | self.WS_EX_LAYERED
            | self.WS_EX_TRANSPARENT
            | self.WS_EX_TOOLWINDOW
            | self.WS_EX_NOACTIVATE
        )
        self._hwnd = self._user32.CreateWindowExW(
            ex_style,
            self._class_name,
            "",
            self.WS_POPUP,
            0,
            0,
            CURSOR_OVERLAY_SIZE,
            CURSOR_OVERLAY_SIZE,
            None,
            None,
            hinstance,
            None,
        )
        if not self._hwnd:
            raise ctypes.WinError()

        self._user32.SetLayeredWindowAttributes(self._hwnd, 0, 235, self.LWA_ALPHA)

        self._label_hwnd = self._user32.CreateWindowExW(
            0,
            "STATIC",
            "",
            self.WS_CHILD | self.WS_VISIBLE | self.SS_CENTER,
            10,
            16,
            CURSOR_OVERLAY_SIZE - 20,
            18,
            self._hwnd,
            None,
            hinstance,
            None,
        )
        self._progress_hwnd = self._user32.CreateWindowExW(
            0,
            "msctls_progress32",
            "",
            self.WS_CHILD | self.WS_VISIBLE,
            14,
            48,
            CURSOR_OVERLAY_SIZE - 28,
            10,
            self._hwnd,
            None,
            hinstance,
            None,
        )

        self._font = self._gdi32.GetStockObject(self.DEFAULT_GUI_FONT)
        self._user32.SendMessageW(self._label_hwnd, self.WM_SETFONT, self._font, 1)
        self._user32.SendMessageW(self._progress_hwnd, self.PBM_SETRANGE32, 0, 100)
        self._user32.ShowWindow(self._hwnd, self.SW_HIDE)

    def hide(self):
        if not self.enabled or not self._visible:
            return
        self._user32.ShowWindow(self._hwnd, self.SW_HIDE)
        self._visible = False
        self._pump()

    def reset(self):
        self._flash_until = 0.0
        self.hide()

    def show_state(self, state):
        if not self.enabled:
            return

        now = time.time()
        if state.get("clicked"):
            self._flash_until = now + CURSOR_OVERLAY_FLASH_TIME

        ready = state.get("ready", False)
        progress = state.get("dwell_progress", 0.0)
        show = ready or progress >= CURSOR_OVERLAY_SHOW_THRESHOLD or now < self._flash_until
        if not show:
            self.hide()
            return

        left = int(state["cursor_x"]) + CURSOR_OVERLAY_OFFSET_X
        top = int(state["cursor_y"]) + CURSOR_OVERLAY_OFFSET_Y
        self._user32.SetWindowPos(
            self._hwnd,
            self.HWND_TOPMOST,
            left,
            top,
            0,
            0,
            self.SWP_NOSIZE | self.SWP_NOACTIVATE | self.SWP_SHOWWINDOW,
        )
        self._redraw(state, now)
        self._user32.ShowWindow(self._hwnd, self.SW_SHOWNOACTIVATE)
        self._visible = True
        self._pump()

    def _redraw(self, state, now):
        if now < self._flash_until:
            label = "CLICK"
            position = 100
            bar_state = self.PBST_ERROR
        elif state.get("ready"):
            remaining = max(0.0, 1.0 - state.get("ready_elapsed", 0.0) / READY_TIMEOUT)
            label = "LOCK"
            position = int(remaining * 100)
            bar_state = self.PBST_NORMAL
        else:
            progress = max(0.0, min(1.0, state.get("dwell_progress", 0.0)))
            label = f"{int(progress * 100)}%"
            position = int(progress * 100)
            bar_state = self.PBST_PAUSED

        self._user32.SetWindowTextW(self._label_hwnd, label)
        self._user32.SendMessageW(self._progress_hwnd, self.PBM_SETSTATE, bar_state, 0)
        self._user32.SendMessageW(self._progress_hwnd, self.PBM_SETPOS, position, 0)

    def _pump(self):
        if not self.enabled:
            return
        try:
            msg = self._wintypes.MSG()
            while self._user32.PeekMessageW(self._ctypes.byref(msg), None, 0, 0, self.PM_REMOVE):
                self._user32.TranslateMessage(self._ctypes.byref(msg))
                self._user32.DispatchMessageW(self._ctypes.byref(msg))
        except Exception:
            self.close()

    def close(self):
        if self._progress_hwnd:
            try:
                self._user32.DestroyWindow(self._progress_hwnd)
            except Exception:
                pass
        if self._label_hwnd:
            try:
                self._user32.DestroyWindow(self._label_hwnd)
            except Exception:
                pass
        if self._hwnd:
            try:
                self._user32.DestroyWindow(self._hwnd)
            except Exception:
                pass
        self._progress_hwnd = None
        self._label_hwnd = None
        self._hwnd = None
        self.enabled = False
        self._visible = False


# ── HeadMouse class ──────────────────────────────────────

class HeadMouse:
    """
    Stateful head-mouse controller.  Call update() each frame with
    MediaPipe landmarks to move cursor and handle dwell + blink click.
    """

    def __init__(self, screen_w=None, screen_h=None, show_cursor_overlay=True):
        sw, sh = pyautogui.size()
        self.screen_w = screen_w or sw
        self.screen_h = screen_h or sh

        # Calibration
        self.calibrated = False
        self._cal_xs = []
        self._cal_ys = []
        self.neutral_x = 0.0
        self.neutral_y = 0.0

        # Cursor position (smoothed)
        self.cursor_x = self.screen_w / 2.0
        self.cursor_y = self.screen_h / 2.0
        self._filter_x = OneEuroFilter1D(min_cutoff=0.8, beta=0.005)
        self._filter_y = OneEuroFilter1D(min_cutoff=0.8, beta=0.005)

        # Dwell
        self._dwell_anchor_x = self.cursor_x
        self._dwell_anchor_y = self.cursor_y
        self._dwell_start = time.time()

        # Ready state
        self.ready = False
        self._ready_start = 0.0
        self._ready_x = 0.0
        self._ready_y = 0.0

        # Blink
        self._eye_closed = False
        self._eye_close_start = 0.0

        # Click guard
        self._last_click = 0.0

        self._cursor_overlay = CursorOverlay() if show_cursor_overlay else None

    def _reset_dwell_state(self, t=None):
        t = time.time() if t is None else t
        self._dwell_anchor_x = self.cursor_x
        self._dwell_anchor_y = self.cursor_y
        self._dwell_start = t
        self.ready = False
        self._ready_start = 0.0
        self._ready_x = 0.0
        self._ready_y = 0.0

    def hide_cursor_overlay(self):
        if self._cursor_overlay:
            self._cursor_overlay.hide()

    def deactivate(self):
        self.hide_cursor_overlay()
        self._reset_dwell_state()
        self._eye_closed = False
        self._eye_close_start = 0.0

    def close(self):
        if self._cursor_overlay:
            self._cursor_overlay.close()
            self._cursor_overlay = None

    # ── Calibration ──────────────────────────────────────

    def feed_calibration(self, landmarks, cam_w, cam_h):
        """Feed one frame during calibration. Returns progress (0‒1) or -1 when done."""
        self.hide_cursor_overlay()
        t = time.time()
        raw_x, raw_y = get_face_center(landmarks, cam_w, cam_h)
        cx = self._filter_x(raw_x, t)
        cy = self._filter_y(raw_y, t)
        self._cal_xs.append(cx)
        self._cal_ys.append(cy)

        if len(self._cal_xs) >= CALIBRATION_FRAMES:
            self.neutral_x = float(np.median(self._cal_xs))
            self.neutral_y = float(np.median(self._cal_ys))
            self.calibrated = True
            return -1  # done
        return len(self._cal_xs) / CALIBRATION_FRAMES

    def recalibrate(self):
        self._cal_xs.clear()
        self._cal_ys.clear()
        self.calibrated = False
        self.cursor_x = self.screen_w / 2.0
        self.cursor_y = self.screen_h / 2.0
        self._filter_x = OneEuroFilter1D(min_cutoff=0.8, beta=0.005)
        self._filter_y = OneEuroFilter1D(min_cutoff=0.8, beta=0.005)
        self._reset_dwell_state()
        self.hide_cursor_overlay()

    # ── Per-frame update ─────────────────────────────────

    def update(self, landmarks, cam_w, cam_h):
        """
        Call every frame after calibration.
        Returns a state dict for visualization.
        """
        t = time.time()

        # ── 1. Head → cursor ─────────────────────────────
        raw_x, raw_y = get_face_center(landmarks, cam_w, cam_h)
        cx = self._filter_x(raw_x, t)
        cy = self._filter_y(raw_y, t)

        dx = cx - self.neutral_x
        dy = cy - self.neutral_y
        if abs(dx) < DEADZONE_PX:
            dx = 0.0
        if abs(dy) < DEADZONE_PX:
            dy = 0.0

        norm_x = max(-1.0, min(1.0, dx / RANGE_X))
        norm_y = max(-1.0, min(1.0, dy / RANGE_Y))

        target_x = (0.5 + norm_x * 0.5) * self.screen_w
        target_y = (0.5 + norm_y * 0.5) * self.screen_h

        self.cursor_x = self.cursor_x * SMOOTHING + target_x * (1 - SMOOTHING)
        self.cursor_y = self.cursor_y * SMOOTHING + target_y * (1 - SMOOTHING)
        self.cursor_x = max(5, min(self.screen_w - 5, self.cursor_x))
        self.cursor_y = max(5, min(self.screen_h - 5, self.cursor_y))

        pyautogui.moveTo(int(self.cursor_x), int(self.cursor_y), _pause=False)

        # ── 2. EAR + blink detection ─────────────────────
        ear_l = compute_ear(landmarks, LEFT_EYE)
        ear_r = compute_ear(landmarks, RIGHT_EYE)
        ear = (ear_l + ear_r) / 2.0

        blink_confirmed = False
        if ear < EAR_THRESHOLD:
            if not self._eye_closed:
                self._eye_closed = True
                self._eye_close_start = t
        else:
            if self._eye_closed:
                dur_ms = (t - self._eye_close_start) * 1000
                if BLINK_MIN_MS <= dur_ms <= BLINK_MAX_MS:
                    blink_confirmed = True
                self._eye_closed = False

        # ── 3. Dwell detection ───────────────────────────
        moved = math.sqrt(
            (self.cursor_x - self._dwell_anchor_x) ** 2
            + (self.cursor_y - self._dwell_anchor_y) ** 2
        )
        if moved > DWELL_RADIUS:
            # cursor moved out — reset
            self._reset_dwell_state(t)

        dwell_elapsed = t - self._dwell_start
        dwell_progress = min(1.0, dwell_elapsed / DWELL_TIME) if not self.ready else 1.0

        if dwell_elapsed >= DWELL_TIME and not self.ready:
            self.ready = True
            self._ready_start = t
            self._ready_x = self.cursor_x
            self._ready_y = self.cursor_y

        # ── 4. Ready timeout ─────────────────────────────
        ready_elapsed = (t - self._ready_start) if self.ready else 0.0
        if self.ready and ready_elapsed > READY_TIMEOUT:
            self._reset_dwell_state(t)
            ready_elapsed = 0.0
            dwell_progress = 0.0

        # ── 5. Click ─────────────────────────────────────
        clicked = False
        if self.ready and blink_confirmed and (t - self._last_click) > CLICK_COOLDOWN:
            pyautogui.click(int(self._ready_x), int(self._ready_y), _pause=False)
            clicked = True
            self._last_click = t
            self._reset_dwell_state(t)
            ready_elapsed = 0.0
            dwell_progress = 0.0

        state = {
            "cursor_x": self.cursor_x,
            "cursor_y": self.cursor_y,
            "ear": round(ear, 3),
            "eye_closed": self._eye_closed,
            "blink": blink_confirmed,
            "dwell_progress": round(dwell_progress, 2),
            "ready": self.ready,
            "ready_elapsed": round(ready_elapsed, 2),
            "clicked": clicked,
        }
        if self._cursor_overlay:
            self._cursor_overlay.show_state(state)
        return state


# ── Drawing helpers (OpenCV preview overlay) ─────────────

def draw_overlay(frame, state, cam_w, cam_h):
    """Draw dwell ring, blink indicator, and state text on preview frame."""
    h, w = frame.shape[:2]
    cx, cy = w // 2, h // 2  # draw ring at frame center

    progress = state["dwell_progress"]
    ready = state["ready"]
    ear = state["ear"]
    clicked = state["clicked"]
    eye_closed = state["eye_closed"]

    # ── Dwell progress arc ───────────────────────────
    ring_radius = 40
    ring_thickness = 4

    if ready:
        # Pulsing green ring — pulse via alpha
        pulse = 0.5 + 0.5 * math.sin(time.time() * 6)
        green = int(180 + 75 * pulse)
        color = (0, green, 0)
        cv2.circle(frame, (cx, cy), ring_radius, color, ring_thickness)
        # "BLINK" label
        cv2.putText(frame, "BLINK TO CLICK", (cx - 85, cy + ring_radius + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        # Countdown bar for ready timeout
        remaining = max(0, 1.0 - state["ready_elapsed"] / READY_TIMEOUT)
        bar_w = 120
        bar_x = cx - bar_w // 2
        bar_y = cy + ring_radius + 35
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + 6),
                      (60, 60, 60), -1)
        cv2.rectangle(frame, (bar_x, bar_y),
                      (bar_x + int(bar_w * remaining), bar_y + 6),
                      (0, 255, 0), -1)
    elif progress > 0.05:
        # Yellow arc showing dwell progress
        angle = int(360 * progress)
        cv2.ellipse(frame, (cx, cy), (ring_radius, ring_radius),
                    -90, 0, angle, (0, 220, 255), ring_thickness)
        # Dim background circle
        cv2.circle(frame, (cx, cy), ring_radius, (60, 60, 60), 1)

    # ── Click flash ──────────────────────────────────
    if clicked:
        cv2.circle(frame, (cx, cy), ring_radius + 15, (0, 255, 255), 3)
        cv2.putText(frame, "CLICK!", (cx - 35, cy - ring_radius - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    # ── EAR bar + blink indicator ────────────────────
    bar_x, bar_y = 10, h - 45
    bar_w, bar_h = 150, 12
    ear_norm = min(1.0, ear / 0.35)

    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                  (60, 60, 60), -1)
    ear_color = (0, 0, 255) if eye_closed else (0, 200, 0)
    cv2.rectangle(frame, (bar_x, bar_y),
                  (bar_x + int(bar_w * ear_norm), bar_y + bar_h),
                  ear_color, -1)
    # Threshold line
    thr_x = bar_x + int(bar_w * EAR_THRESHOLD / 0.35)
    cv2.line(frame, (thr_x, bar_y), (thr_x, bar_y + bar_h), (0, 255, 255), 2)
    cv2.putText(frame, f"EAR: {ear:.2f}", (bar_x, bar_y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

    if eye_closed:
        cv2.putText(frame, "EYE CLOSED", (bar_x + bar_w + 10, bar_y + bar_h),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    # ── State text ───────────────────────────────────
    if ready:
        state_text = "READY - Blink to click"
        state_color = (0, 255, 0)
    elif progress > 0.05:
        state_text = f"Dwelling... {int(progress * 100)}%"
        state_color = (0, 220, 255)
    else:
        state_text = "Moving"
        state_color = (200, 200, 200)

    cv2.putText(frame, state_text, (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, state_color, 2)

    # Cursor position
    cv2.putText(frame,
                f"Cursor: ({int(state['cursor_x'])}, {int(state['cursor_y'])})",
                (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)


# ── Standalone entry point ───────────────────────────────

def main():
    show_preview = "--no-preview" not in sys.argv

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    try:
        estimator = HeadPoseEstimator(smooth=False)
    except KeyboardInterrupt:
        print("\n[Init] MediaPipe startup was interrupted. Retry and allow a few seconds for the first launch.")
        cap.release()
        return
    except Exception as exc:
        print(f"[ERROR] Failed to initialize head pose tracking: {exc}")
        cap.release()
        return

    mouse = HeadMouse()

    cam_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cam_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print("=" * 55)
    print("  Head Mouse — Dwell + Blink Click")
    print("=" * 55)
    print(f"  Screen : {mouse.screen_w}x{mouse.screen_h}")
    print(f"  Camera : {cam_w}x{cam_h}")
    print(f"  Dwell  : {DWELL_TIME}s -> Ready -> Blink to click")
    print(f"  Timeout: Ready expires after {READY_TIMEOUT}s")
    print("  Keys   : 'r' = recalibrate, 'q' = quit")
    print("=" * 55)
    print("\n  >> Look at screen center for calibration...\n")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)

        pose = estimator.estimate(frame)

        if pose is None:
            mouse.hide_cursor_overlay()
            if show_preview:
                cv2.putText(frame, "No face detected", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                preview = cv2.resize(frame, (400, 300))
                cv2.imshow("Head Mouse", preview)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            continue

        landmarks = estimator.last_landmarks

        # ── Calibration phase ────────────────────────
        if not mouse.calibrated:
            progress = mouse.feed_calibration(landmarks, cam_w, cam_h)
            if show_preview:
                pct = 0 if progress == -1 else int(progress * 100)
                cv2.putText(frame, f"CALIBRATING  {pct}%", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                bar_w_px = 300
                cv2.rectangle(frame, (10, 50), (10 + bar_w_px, 65), (60, 60, 60), -1)
                cv2.rectangle(frame, (10, 50), (10 + int(bar_w_px * pct / 100), 65),
                              (0, 255, 255), -1)
                for idx in TRACK_LANDMARKS:
                    px = int(landmarks[idx].x * cam_w)
                    py = int(landmarks[idx].y * cam_h)
                    cv2.circle(frame, (px, py), 3, (0, 255, 255), -1)
                preview = cv2.resize(frame, (400, 300))
                cv2.imshow("Head Mouse", preview)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if progress == -1:
                print(f"  Calibrated! Neutral: ({mouse.neutral_x:.1f}, {mouse.neutral_y:.1f})")
                print("  Start moving your head to control cursor.\n")
            continue

        # ── Active phase ─────────────────────────────
        state = mouse.update(landmarks, cam_w, cam_h)

        if state["clicked"]:
            print(f"  [CLICK] at ({int(state['cursor_x'])}, {int(state['cursor_y'])})")

        if show_preview:
            # Draw tracked landmarks
            for idx in TRACK_LANDMARKS:
                px = int(landmarks[idx].x * cam_w)
                py = int(landmarks[idx].y * cam_h)
                cv2.circle(frame, (px, py), 3, (0, 255, 0), -1)
            # Draw eye landmarks
            for idx in LEFT_EYE + RIGHT_EYE:
                px = int(landmarks[idx].x * cam_w)
                py = int(landmarks[idx].y * cam_h)
                cv2.circle(frame, (px, py), 2, (255, 200, 0), -1)

            draw_overlay(frame, state, cam_w, cam_h)

            preview = cv2.resize(frame, (400, 300))
            cv2.imshow("Head Mouse", preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("r"):
                mouse.recalibrate()
                print("  >> Recalibrating... look at screen center.\n")

    cap.release()
    cv2.destroyAllWindows()
    estimator.close()
    mouse.close()
    print("Head mouse stopped.")


if __name__ == "__main__":
    main()
