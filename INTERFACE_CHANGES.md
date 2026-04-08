# Interface Changes on tinder.com

The Tampermonkey userscript injects an overlay layer on top of the existing Tinder web app **without modifying any Tinder code**. All interaction with Tinder happens through synthetic DOM events (clicks, key presses) that are indistinguishable from real user input. Below are every visible change made to the page.

## 1. Onboarding Overlay (full-screen, on first load)

A bilingual welcome screen appears when the page loads, listing every gesture, every keyboard shortcut, the backend connection status, and two buttons: **Start Calibration** and **Skip (use defaults)**.

- Dark blurred background covers the whole viewport
- Centred card explains all three control modes (Gesture / Cursor / Auto)
- Disappears once the user begins calibration

## 2. Guided Calibration Flow (7 steps)

Step-by-step full-screen overlay that walks the user through:

1. **Nod** — measure pitch range
2. **Shake** — measure yaw range
3. 🟢 **Look at the card** — green pulsing dot at viewport horizontal center → captures real gaze neutral
4. 🔴 **Look left** — red pulsing dot pinned to left screen edge → left gaze anchor
5. 🔴 **Look right** — red pulsing dot pinned to right screen edge → right gaze anchor
6. **Open mouth / tongue** — measure jawOpen / tongueOut peaks
7. **Close mouth** — measure baseline mouth_ratio when closed

Each step shows:
- A progress bar (1/7 … 7/7)
- An emoji icon and bilingual title / instruction
- Live numeric values updating at 80 ms intervals
- A pulsing red "REC ⏺" badge during the 3-second recording window

After all steps a summary screen lists every calibrated threshold and the keyboard shortcut legend.

## 3. Floating HUD Panel (active mode)

A draggable 280 px wide panel anchored to the top-right corner of the page. The user can grab the **≡≡≡ drag ≡≡≡** bar at the top to relocate it anywhere on the screen so it doesn't block the chat.

The HUD shows in real time:

- **Backend connection** indicator (green dot = connected, red = disconnected)
- **Mode badge** — `GESTURE` / `CURSOR` / `AUTO` / `PAUSED` (colour-coded)
- **Direction indicator** — `🔽 NOD READY` / `↔ SHAKE READY` / progress percentage
- **Yaw / Pitch** numeric values (degrees)
- **Shake range / Nod range** — current swing in window vs. required threshold, e.g. `12.0° / 16° (75%)`
- **Gaze X** raw iris offset value
- **Gaze state** — `center` / `left N%` / `right N%` / `🔒 lock 1.3 s` (during post-trigger lockout)
- **Tongue / Jaw** blendshape value
- **Mouth ratio** value
- **Auto Mode panel** — ON / OFF / training progress (e.g. `5L + 4N = 9/10`) and current emotion prediction
- **Emotion bars** — top 4 Hume AI emotions with coloured progress bars
- **Action log** — last few timestamped actions (e.g. `[11:14:13] 🔽 LIKE (nod)`)

## 4. Button Highlight Glow

When the user triggers a swipe, the corresponding gamepad button on Tinder gets a temporary CSS glow:

- **Like button** → green drop-shadow + 1.3× scale for 600 ms
- **Nope button** → red drop-shadow + 1.3× scale for 600 ms

This gives clear visual feedback that the gesture was recognised.

## 5. Bottom Help Bar (text only)

A static bilingual cheat-sheet across the bottom of the page lists keyboard / gesture mappings:

```
隱藏    ← 不    → 喜歡讚    ↑ 開啟個人資料    ↓ 關閉個人資料    ⌫ Super Like    ␣ 下一張照片
```

Always visible so the user can reference the mapping without leaving the page.

## 6. Face Cursor Overlay (Cursor Mode only)

When the user presses `C`:

- A 24 px circular overlay appears on screen following the head
- Yellow during calibration (collecting nose baseline samples)
- Green while moving (mouth open)
- Red while locked and clicking (mouth closed)
- Disappears when the user presses `G` to return to gesture mode

## 7. Keyboard Shortcuts Added

The script intercepts these keys (only when the user is not typing in an input field):

| Key | Action |
|---|---|
| `Space` | Confirm a calibration step |
| `P` | Pause / resume |
| `R` | Restart calibration |
| `C` | Enter Cursor Mode |
| `G` | Return to Gesture Mode |
| `A` | Toggle Auto Mode (after emotion model is trained) |

## What Is *Not* Changed

- No Tinder DOM elements are removed or restyled
- No Tinder JavaScript is patched or hooked
- All swipe / click / scroll actions are dispatched via standard `PointerEvent` / `MouseEvent` / `KeyboardEvent` sequences, identical to real user input
- Tinder's own UI (cards, buttons, chat) remains fully functional with mouse and keyboard at all times
