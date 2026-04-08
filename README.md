# Tinder Face Controller

Control Tinder.com with your face. Nod to like, shake to pass, tilt your head to flip through photos, open your mouth to read profiles. Built for the **多模態人機互動 (Multimodal HCI, CSIE7641)** course at NTU.

| Input | Action |
|---|---|
| 🔽 **Nod** (chin down) | Like (swipe right) |
| ↔ **Shake** (left-right) | Nope (swipe left) |
| 👀 **Look left / right** | Previous / next photo |
| 👅 **Open mouth / tongue** | Open profile |
| 🤐 **Close mouth ≥ 1.5 s** | Close profile |
| 🤖 **Auto Mode** *(optional)* | Hume AI watches your face and auto-swipes after learning your taste |

Everything runs **locally** — webcam → MediaPipe → head pose → Tampermonkey userscript on tinder.com. The only optional cloud component is Hume AI for emotion-based auto mode.

---

## Architecture

```
┌──────────────┐         ┌────────────────┐        ┌────────────────┐
│   Webcam     │ frames  │ Python backend │  HTTP  │  Tampermonkey  │
│ (OpenCV)     ├────────>│   main.py      ├───────>│   userscript   │
└──────────────┘         │                │  poll  │   on tinder.com│
                         │ • MediaPipe    │  10 Hz └────────┬───────┘
                         │ • solvePnP     │                 │
                         │ • Hume (opt)   │                 ▼ synthetic
                         └────────────────┘            DOM events
                                                      (clicks, keys)
```

The Tampermonkey script polls `http://localhost:8766/data` ten times per second, reads yaw / pitch / roll / blendshapes, and dispatches `KeyboardEvent` / `PointerEvent` / `MouseEvent` to Tinder. **No Tinder code is patched.**

---

## Quick Start

### 1. Prerequisites

- **Python 3.10+** (tested on 3.12 / 3.14)
- **Webcam**
- **Chrome / Edge / Firefox** with the [Tampermonkey](https://www.tampermonkey.net/) extension
- *(optional)* **Hume AI account** for emotion auto mode — [sign up free](https://beta.hume.ai/)

### 2. Clone and install

```bash
git clone https://github.com/<your-username>/tinder-face-controller.git
cd tinder-face-controller/python_backend

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. (Optional) Configure Hume AI

```bash
cp .env.example .env
# edit .env and paste your HUME_API_KEY=...
```

Skip this step if you don't want emotion auto mode — the app runs fine without it.

### 4. Start the backend

```bash
python main.py
```

You should see:

```
[WS]   Server running on ws://localhost:8765
[HTTP] Polling endpoint: http://localhost:8766/data
[INFO] Open Tinder in browser with TamperMonkey script active
```

A small OpenCV preview window opens showing your webcam with yaw/pitch overlays. The model file (`face_landmarker.task`, ~3 MB) is auto-downloaded on first run.

### 5. Install the userscript

1. Click the **Tampermonkey** icon → **Create a new script**
2. Open `tampermonkey/tinder_face.user.js` from this repo
3. Copy the entire file into the Tampermonkey editor
4. **Ctrl+S** to save
5. Make sure the script is **enabled** in the Tampermonkey dashboard

> ⚠ Chrome users: enable **Developer mode** in `chrome://extensions/` (top-right toggle) — required for Tampermonkey since Chrome 127.

### 6. Open Tinder

1. Go to <https://tinder.com> and log in
2. The first time, an **onboarding overlay** appears → click **Start Calibration**
3. Walk through the 7-step calibration (nod, shake, gaze L/C/R, mouth open, mouth close)
4. The HUD panel appears top-right — drag it anywhere by the `≡≡≡ drag ≡≡≡` bar
5. Start swiping with your face

---

## Keyboard Shortcuts

| Key | Action |
|---|---|
| `R` | Restart calibration |
| `P` | Pause / resume detection |
| `C` | Enter cursor mode (head-controlled mouse) |
| `G` | Return to gesture mode |
| `A` | Toggle emotion auto mode (after model is trained) |
| `Space` | Confirm a calibration step |

---

## Modes

### Gesture Mode (default)
Natural head and face gestures map directly to Tinder actions.

### Cursor Mode
Press `C`. Your nose becomes a cursor. Open your mouth to move, close it to click. Press `G` to go back.

### Auto Mode
After 10 manual swipes the system trains two emotion vectors (`like` / `nope`) from Hume AI. Toggle with `A`. The system observes your face for 5 s on each new card, then auto-swipes based on cosine similarity. Any manual nod / shake immediately overrides and re-trains.

> Auto Mode requires a working `HUME_API_KEY` with available credits.

---

## Project Structure

```
tinder_mini_project/
├── README.md
├── INPUT_DESIGN.md          ← course Q1 deliverable
├── INTERFACE_CHANGES.md     ← course Q2 deliverable
├── python_backend/
│   ├── main.py              ← entry point
│   ├── head_pose.py         ← MediaPipe + solvePnP head pose
│   ├── head_mouse.py        ← cursor mode logic
│   ├── hume_client.py       ← Hume AI streaming wrapper
│   ├── face_diagnostic.py   ← standalone webcam tester
│   ├── requirements.txt
│   └── .env.example
└── tampermonkey/
    └── tinder_face.user.js  ← inject this into tinder.com
```

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| HUD doesn't appear on Tinder | Check Tampermonkey dashboard — script must be enabled. Open DevTools (F12) Console; look for `[FC]` log lines |
| `Backend ● Disconnected` (red) in HUD | `python main.py` not running, or port 8766 blocked. Try opening <http://localhost:8766/data> in the browser |
| `Hume call failed: ... Exhausted credit balance` | Your free Hume credits ran out. Either add billing at <https://beta.hume.ai/> or remove `HUME_API_KEY` from `.env` to disable emotion mode |
| Webcam laggy / increasingly delayed | Close other apps using the camera; lower `cv2.CAP_PROP_FRAME_WIDTH/HEIGHT` in `main.py` |
| Calibration values too sensitive / not sensitive enough | Press `R` to recalibrate; do each gesture with your normal everyday amplitude |
| Click denied by Chrome on `localhost` | Allow insecure content for tinder.com in site settings |

---

## How It Works

### Head pose
`head_pose.py` runs MediaPipe FaceLandmarker (478 landmarks + 52 blendshapes) on every webcam frame, then feeds 14 reference points into OpenCV's `solvePnP` to recover yaw / pitch / roll in degrees. A One-Euro filter smooths the output.

### Gesture detection
`tinder_face.user.js` keeps an 800 ms sliding window of yaw and pitch. A nod fires when **the total pitch swing within the window exceeds the calibrated threshold** (50 % of the user's measured swing). Same logic for shake on yaw. This is more forgiving than zero-crossing detection — works for one-direction nods.

### Eye gaze
`gaze_x` is computed in `head_pose.py` as `iris_center − midpoint(eye_corners)` averaged over both eyes. The userscript runs a 3-step calibration (look at card, look left, look right) and uses dwell + post-trigger lockout to avoid the eye-rebound problem (looking back at the card after a side-glance).

### Mouth
Two MediaPipe blendshapes — `jawOpen` and `tongueOut` — plus a fallback `mouth_ratio` derived from upper/lower lip distance. Open mouth opens the profile and triggers paged scroll; closing the mouth for ≥ 1.5 s dismisses the profile.

### Emotion auto mode
`hume_client.py` streams JPEG-encoded frames to Hume's `wss://api.hume.ai/v0/stream/models` endpoint at 1.5 s intervals **as a background asyncio task** (so it never blocks the camera loop). After 10 manual swipes, it averages the emotion vectors per class, then classifies new cards by cosine similarity.

---

## Course Context

| Field | Value |
|---|---|
| Course | 多模態人機互動 (Multimodal HCI) |
| Code | CSIE7641 |
| Semester | 114-2 (2026 Spring) |
| University | National Taiwan University |

See `INPUT_DESIGN.md` and `INTERFACE_CHANGES.md` for the formal write-ups submitted as course deliverables.

---

## License

MIT — see [LICENSE](LICENSE).

---

## Acknowledgements

- [MediaPipe](https://github.com/google-ai-edge/mediapipe) for the face landmark model
- [Hume AI](https://hume.ai/) for the emotion analysis streaming API
- [Tampermonkey](https://www.tampermonkey.net/) for userscript injection
