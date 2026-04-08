"""
Main backend: OpenCV webcam + MediaPipe head pose + Hume AI emotions
→ WebSocket server broadcasting JSON to TamperMonkey client.

Usage:
    python main.py                # normal mode
    python main.py --mouse        # enable head-mouse cursor control
    set HUME_API_KEY=your_key_here
"""

import argparse
import asyncio
import json
import os
import time
import cv2
import websockets

# Load .env file (so you can put HUME_API_KEY in .env)
from dotenv import load_dotenv
load_dotenv()

from head_pose import HeadPoseEstimator
from hume_client import HumeClient
from head_mouse import HeadMouse, draw_overlay, TRACK_LANDMARKS, LEFT_EYE, RIGHT_EYE

# ── Config ──────────────────────────────────────────────
WS_HOST = "localhost"
WS_PORT = 8765
HTTP_PORT = 8766           # HTTP polling endpoint for TamperMonkey (CSP bypass)
HUME_INTERVAL = 1.5        # seconds between Hume API calls (cost control)
HEAD_POSE_FPS = 30         # head pose runs every frame, fast & local
SHOW_PREVIEW = True        # show OpenCV preview window
# ────────────────────────────────────────────────────────

connected_clients = set()

# Latest payload for HTTP polling
latest_payload = {}
latest_payload_json = "{}"
mouse_control_enabled = False
mouse_control_available = False


async def ws_handler(websocket, path=None):
    """Handle incoming WebSocket connections from TamperMonkey."""
    connected_clients.add(websocket)
    remote = websocket.remote_address
    print(f"[WS] Client connected: {remote}")
    try:
        async for msg in websocket:
            try:
                data = json.loads(msg)
                print(f"[WS] Received from browser: {data}")
            except json.JSONDecodeError:
                pass
    except websockets.exceptions.ConnectionClosed:
        pass
    finally:
        connected_clients.discard(websocket)
        print(f"[WS] Client disconnected: {remote}")


async def broadcast(data: dict):
    """Send JSON data to all connected browser clients + update HTTP cache."""
    global latest_payload, latest_payload_json
    latest_payload = data
    latest_payload_json = json.dumps(data)

    if not connected_clients:
        return
    msg = latest_payload_json
    tasks = [client.send(msg) for client in connected_clients.copy()]
    await asyncio.gather(*tasks, return_exceptions=True)


# ── Simple async HTTP server for TamperMonkey polling (bypasses CSP) ──

async def http_client_handler(reader, writer):
    """Handle a single HTTP request for polling data and control toggles."""
    global mouse_control_enabled
    try:
        request_line = await asyncio.wait_for(reader.readline(), timeout=5)
        if not request_line:
            return

        req = request_line.decode("utf-8", errors="ignore").strip()
        parts = req.split()
        method = parts[0].upper() if parts else ""
        path = parts[1] if len(parts) > 1 else "/"

        headers = {}
        # Read remaining headers (discard)
        while True:
            line = await asyncio.wait_for(reader.readline(), timeout=5)
            if line == b"\r\n" or line == b"\n" or not line:
                break
            try:
                name, value = line.decode("utf-8", errors="ignore").split(":", 1)
                headers[name.strip().lower()] = value.strip()
            except ValueError:
                continue

        body_bytes = b""
        content_length = int(headers.get("content-length", "0") or "0")
        if content_length > 0:
            body_bytes = await asyncio.wait_for(
                reader.readexactly(content_length), timeout=5
            )

        # Handle OPTIONS (CORS preflight)
        if method == "OPTIONS":
            response = (
                "HTTP/1.1 204 No Content\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                "Access-Control-Allow-Headers: *\r\n"
                "Content-Length: 0\r\n"
                "\r\n"
            )
            writer.write(response.encode())
            await writer.drain()
        elif method == "POST" and path == "/control":
            try:
                request = json.loads(body_bytes.decode("utf-8") or "{}")
            except json.JSONDecodeError:
                request = {}

            requested_enabled = bool(request.get("mouse_enabled"))
            if not mouse_control_available and requested_enabled:
                status = "HTTP/1.1 409 Conflict\r\n"
            else:
                mouse_control_enabled = requested_enabled if mouse_control_available else False
                status = "HTTP/1.1 200 OK\r\n"

            body = json.dumps({
                "mouse_control_enabled": mouse_control_enabled,
                "mouse_control_available": mouse_control_available,
            })
            response = (
                status
                + "Content-Type: application/json\r\n"
                + "Access-Control-Allow-Origin: *\r\n"
                + "Cache-Control: no-cache\r\n"
                + f"Content-Length: {len(body.encode())}\r\n"
                + "\r\n"
                + body
            )
            writer.write(response.encode())
            await writer.drain()
        elif method == "GET":
            body = latest_payload_json
            response = (
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: application/json\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Cache-Control: no-cache\r\n"
                f"Content-Length: {len(body.encode())}\r\n"
                "\r\n"
                + body
            )
            writer.write(response.encode())
            await writer.drain()
        else:
            body = json.dumps({"error": "not found"})
            response = (
                "HTTP/1.1 404 Not Found\r\n"
                "Content-Type: application/json\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                f"Content-Length: {len(body.encode())}\r\n"
                "\r\n"
                + body
            )
            writer.write(response.encode())
            await writer.drain()
    except Exception:
        pass
    finally:
        writer.close()


async def main():
    global mouse_control_enabled, mouse_control_available
    parser = argparse.ArgumentParser()
    parser.add_argument("--mouse", action="store_true",
                        help="Enable head-mouse cursor control (dwell + blink click)")
    args = parser.parse_args()

    mouse_mode = args.mouse
    mouse = HeadMouse() if mouse_mode else None
    mouse_control_available = mouse_mode
    mouse_control_enabled = False
    mouse_control_last_state = False

    print("=" * 60)
    print("  Tinder Face Controller — Python Backend")
    if mouse_mode:
        print("  [HEAD MOUSE] Dwell + Blink click ENABLED")
    print("=" * 60)

    # ── Init components ──
    try:
        head_estimator = HeadPoseEstimator(smooth=not mouse_mode)
    except KeyboardInterrupt:
        print("\n[Init] MediaPipe startup was interrupted. Retry and allow a few seconds for the first launch.")
        return
    except Exception as exc:
        print(f"[ERROR] Failed to initialize head pose tracking: {exc}")
        return

    # Hume AI is optional — runs in head-pose-only mode without API key
    hume = None
    hume_connected = False
    try:
        hume = HumeClient()
    except ValueError:
        print("[Hume] No API key found — running in head-pose-only mode")
        print("[Hume] To enable: set HUME_API_KEY env var before running")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # tell driver to keep only 1 frame
    cam_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cam_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if mouse_mode:
        print(f"[Mouse] Camera {cam_w}x{cam_h} — look at screen center to calibrate...")

    # Start WebSocket server
    server = await websockets.serve(ws_handler, WS_HOST, WS_PORT)
    print(f"[WS] Server running on ws://{WS_HOST}:{WS_PORT}")

    # Start HTTP polling server (TamperMonkey uses this to bypass CSP)
    http_server = await asyncio.start_server(
        http_client_handler, WS_HOST, HTTP_PORT
    )
    print(f"[HTTP] Polling endpoint: http://{WS_HOST}:{HTTP_PORT}/data")
    print("[INFO] Open Tinder in browser with TamperMonkey script active")
    if mouse_mode:
        print("[INFO] Press C in Tinder to enable cursor mode, Esc to return to gesture mode")
    print("[INFO] Press 'q' in the preview window to quit\n")

    # ── State ──
    last_hume_time = 0
    latest_emotions = {"emotions": [], "all_emotions": {}}
    hume_task = None  # background task so Hume never blocks the camera loop

    # Try connecting to Hume if client was created
    if hume:
        try:
            await hume.connect()
            hume_connected = True
            print("[Hume] Connected successfully")
        except Exception as e:
            print(f"[Hume] Failed to connect: {e}")
            print("[Hume] Running in head-pose-only mode")

    # ── Main loop ──
    async def hume_worker(frame_copy):
        """Hume call running in background — never blocks the camera loop."""
        nonlocal latest_emotions
        try:
            latest_emotions = await hume.analyze_frame(frame_copy)
        except Exception:
            pass

    try:
        while True:
            # Drain stale frames so we always process the LATEST one.
            # grab() is much cheaper than read() and just advances the buffer.
            for _ in range(2):
                cap.grab()
            ret, frame = cap.retrieve()
            if not ret:
                await asyncio.sleep(0.01)
                continue

            # Mirror frame for head mouse (natural direction)
            if mouse_mode:
                frame = cv2.flip(frame, 1)

            # 1) Head pose (every frame, ~30fps, local)
            pose = head_estimator.estimate(frame)
            head_data = pose if pose else {
                "yaw": 0, "pitch": 0, "roll": 0,
                "nose_x": 0.5, "nose_y": 0.5,
                "eye_gaze_y": None, "eye_ear": None,
            }

            # 2) Hume AI emotions — fire-and-forget background task.
            # Awaiting Hume directly would block the camera loop for 200-500ms,
            # filling the driver buffer with stale frames.
            now = time.time()
            if hume_connected and (now - last_hume_time) >= HUME_INTERVAL:
                if hume_task is None or hume_task.done():
                    last_hume_time = now
                    hume_task = asyncio.create_task(hume_worker(frame.copy()))

            # 3) Build & broadcast JSON
            payload = {
                "head": head_data,
                "emotions": latest_emotions.get("emotions", []),
                "all_emotions": latest_emotions.get("all_emotions", {}),
                "timestamp": round(now, 3),
                "hume_active": hume_connected,
                "mouse_control_enabled": mouse_control_enabled,
                "mouse_control_available": mouse_control_available,
            }
            await broadcast(payload)

            # 4) Head mouse (if enabled)
            mouse_state = None
            if mouse_mode and mouse_control_enabled != mouse_control_last_state:
                mouse.deactivate()
                mouse_control_last_state = mouse_control_enabled

            if mouse_mode and mouse_control_enabled and pose and head_estimator.last_landmarks:
                landmarks = head_estimator.last_landmarks
                if not mouse.calibrated:
                    progress = mouse.feed_calibration(landmarks, cam_w, cam_h)
                    if progress == -1:
                        print(f"[Mouse] Calibrated! Neutral: "
                              f"({mouse.neutral_x:.1f}, {mouse.neutral_y:.1f})")
                else:
                    mouse_state = mouse.update(landmarks, cam_w, cam_h)
                    if mouse_state["clicked"]:
                        print(f"[Mouse] CLICK at "
                              f"({int(mouse_state['cursor_x'])}, "
                              f"{int(mouse_state['cursor_y'])})")
            elif mouse_mode and mouse:
                mouse.hide_cursor_overlay()

            # 5) Preview window
            if SHOW_PREVIEW and pose:
                y = pose["yaw"]
                p = pose["pitch"]
                text = f"Yaw:{y:+.1f} Pitch:{p:+.1f}"
                color = (0, 255, 0)
                if y < -20:
                    text += "  SHAKE <<"
                    color = (0, 0, 255)
                elif y > 20:
                    text += "  SHAKE >>"
                    color = (0, 255, 255)

                if mouse_mode and mouse_control_enabled and mouse_state:
                    # Draw head mouse overlay instead of default text
                    draw_overlay(frame, mouse_state, cam_w, cam_h)
                    for idx in LEFT_EYE + RIGHT_EYE:
                        px = int(head_estimator.last_landmarks[idx].x * cam_w)
                        py = int(head_estimator.last_landmarks[idx].y * cam_h)
                        cv2.circle(frame, (px, py), 2, (255, 200, 0), -1)
                elif mouse_mode and mouse_control_enabled and not mouse.calibrated:
                    pct = int(len(mouse._cal_xs) / 60 * 100)
                    cv2.putText(frame, f"MOUSE CALIBRATING {pct}%", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                else:
                    cv2.putText(frame, text, (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

                # Show top emotion
                if latest_emotions.get("emotions"):
                    top = latest_emotions["emotions"][0]
                    emo_text = f"Emotion: {top['name']} ({top['score']:.2f})"
                    y_pos = 75 if mouse_mode else 60
                    cv2.putText(frame, emo_text, (10, y_pos),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)

            if SHOW_PREVIEW:
                cv2.imshow("Tinder Face Controller", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("r") and mouse_mode:
                    mouse.recalibrate()
                    print("[Mouse] Recalibrating... look at screen center.")

            # Yield to event loop. Use sleep(0) — the camera read itself
            # is the natural pacer; an extra 33ms sleep just lets the buffer
            # fill faster than we drain it.
            await asyncio.sleep(0)

    except KeyboardInterrupt:
        print("\n[INFO] Shutting down...")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        head_estimator.close()
        if mouse:
            mouse.close()
        if hume_connected:
            await hume.close()
        server.close()
        await server.wait_closed()
        http_server.close()
        await http_server.wait_closed()
        print("[INFO] Done.")


if __name__ == "__main__":
    asyncio.run(main())
