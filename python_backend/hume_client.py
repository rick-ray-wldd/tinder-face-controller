"""
Hume AI Expression Measurement Streaming Client.
Sends base64-encoded webcam frames and returns top emotions.
"""

import asyncio
import base64
import json
import os
import ssl
import cv2
import websockets
from dotenv import load_dotenv

load_dotenv()


HUME_WS_URL = "wss://api.hume.ai/v0/stream/models"
DEFAULT_TOP_N = 5


class HumeClient:
    """Async Hume AI streaming client using raw WebSocket (no SDK dependency)."""

    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.getenv("HUME_API_KEY", "")
        if not self.api_key:
            raise ValueError(
                "Hume API key required. Set HUME_API_KEY env var or pass api_key."
            )
        self._ws = None
        self._lock = asyncio.Lock()
        self._last_warn_t = 0.0  # for throttled warnings

    def _maybe_warn(self, msg: str, every_s: float = 30.0):
        """Print a warning at most once every `every_s` seconds."""
        import time as _t
        now = _t.time()
        if now - self._last_warn_t >= every_s:
            self._last_warn_t = now
            print(f"[HumeClient] {msg}")

    async def connect(self, quiet: bool = False):
        """Establish WebSocket connection to Hume streaming endpoint."""
        ssl_ctx = ssl.create_default_context()
        self._ws = await websockets.connect(
            HUME_WS_URL,
            additional_headers={"X-Hume-Api-Key": self.api_key},
            ssl=ssl_ctx,
            ping_interval=20,
            ping_timeout=10,
        )
        if not quiet:
            print("[HumeClient] Connected to Hume AI streaming API")

    def _is_closed(self):
        """Check if WebSocket is closed (compatible with websockets v12-v16)."""
        if self._ws is None:
            return True
        # v16 uses .state, older versions use .closed
        if hasattr(self._ws, "state"):
            from websockets.protocol import State
            return self._ws.state is State.CLOSED
        return getattr(self._ws, "closed", True)

    async def ensure_connected(self):
        """Reconnect if disconnected (Hume drops after 60s idle)."""
        if self._is_closed():
            await self.connect()

    async def analyze_frame(self, frame, top_n: int = DEFAULT_TOP_N) -> dict:
        """
        Send a BGR frame to Hume AI and return emotion predictions.

        Strategy: ALWAYS open a fresh WebSocket per call. Hume's streaming
        API closes the connection after each response, so reuse is futile —
        the second send() always hits a closed socket. Fresh connection
        per call adds ~100ms but is bullet-proof.
        """
        # Encode frame to JPEG then base64
        _, jpeg_buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        b64_data = base64.b64encode(jpeg_buf).decode("utf-8")

        payload = {
            "data": b64_data,
            "models": {"face": {"identify_faces": False}},
            "raw_text": False,
        }

        async with self._lock:
            response_raw = None
            ws = None
            try:
                # Fresh connection every call
                ssl_ctx = ssl.create_default_context()
                ws = await websockets.connect(
                    HUME_WS_URL,
                    additional_headers={"X-Hume-Api-Key": self.api_key},
                    ssl=ssl_ctx,
                    ping_interval=None,    # disabled — connection is one-shot
                    open_timeout=10,
                    close_timeout=2,
                )
                await ws.send(json.dumps(payload))
                response_raw = await asyncio.wait_for(ws.recv(), timeout=10)
            except Exception as e:
                self._maybe_warn(f"Hume call failed: {type(e).__name__}: {e}")
                return {"emotions": [], "all_emotions": {}}
            finally:
                if ws is not None:
                    try:
                        await ws.close()
                    except Exception:
                        pass

        response = json.loads(response_raw)

        # Parse face predictions
        face_preds = response.get("face", {}).get("predictions", [])
        if not face_preds:
            return {"emotions": [], "all_emotions": {}, "raw": response}

        emotions = face_preds[0].get("emotions", [])

        # Build full emotion dict
        all_emotions = {e["name"]: round(e["score"], 4) for e in emotions}

        # Sort by score descending, take top N
        sorted_emotions = sorted(emotions, key=lambda e: e["score"], reverse=True)
        top_emotions = [
            {"name": e["name"], "score": round(e["score"], 4)}
            for e in sorted_emotions[:top_n]
        ]

        return {
            "emotions": top_emotions,
            "all_emotions": all_emotions,
        }

    async def close(self):
        if not self._is_closed():
            await self._ws.close()
            print("[HumeClient] Disconnected from Hume AI")


# Quick standalone test
if __name__ == "__main__":
    async def test():
        client = HumeClient()
        await client.connect()

        cap = cv2.VideoCapture(0)
        ret, frame = cap.read()
        cap.release()

        if ret:
            result = await client.analyze_frame(frame)
            print("Top emotions:")
            for e in result["emotions"]:
                print(f"  {e['name']}: {e['score']:.4f}")
        else:
            print("Failed to capture frame")

        await client.close()

    asyncio.run(test())
