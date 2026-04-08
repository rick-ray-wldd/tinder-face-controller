# Input Design — Head, Face & Eye

All inputs are derived from a webcam feed processed by **MediaPipe FaceLandmarker** (478 landmarks + 52 blendshapes) and **OpenCV `solvePnP`** for head pose. The Python backend streams the values to a Tampermonkey userscript on tinder.com via HTTP polling (10 Hz).

## 1. Head Gestures → Swipe Decisions

| Input | Signal | Detection | Action |
|---|---|---|---|
| **Nod** (chin down or up-down) | `pitch` from `solvePnP` | Total pitch swing within 800 ms window > calibrated `nodRange` | **Like** (swipe right) |
| **Shake** (left-right) | `yaw` from `solvePnP` | Total yaw swing within 800 ms window > calibrated `shakeRange` | **Nope** (swipe left) |

Range-based detection (instead of strict zero-crossing) tolerates one-direction nods and slow movement. Each user calibrates their personal swing — threshold = 50 % of measured peak swing, clamped to a sane range.

## 2. Eye Gaze → Photo Navigation

Iris-based gaze tracking inspired by week 6 lecture material. The backend computes a 1-D `gaze_x` value per frame:

```
gaze_x = average of (iris_center − midpoint(eye_corners))
         for both eyes,  using landmarks 468/473 and 33/133/263/362
```

**3-point calibration** (simplified from week 6's 9-point polynomial fit):
- 🟢 **Look at the card** — captures the user's *real* neutral baseline (not viewport center, since the Tinder card sits center-right next to the HUD)
- 🔴 **Look at left dot** — left anchor
- 🔴 **Look at right dot** — right anchor

**Three-layer false-trigger protection** to handle the rebound problem (when the eye returns from the side toward the card it would otherwise re-trigger the opposite direction):

1. **Real center anchor** from the calibrated "look at card" position
2. **Dwell time** — must hold gaze in left/right zone for ≥ 350 ms before firing (filters quick saccades)
3. **Post-trigger lockout** — gaze input is ignored for 1.5 s after each trigger, giving the eye time to return to the card

| Input | Action |
|---|---|
| 👈 Look left (sustained) | Previous photo |
| 👉 Look right (sustained) | Next photo |

## 3. Mouth → Profile Interaction

| Input | Signal | Action |
|---|---|---|
| **Open mouth / stick out tongue** | Blendshapes `jawOpen` / `tongueOut`, fallback `mouth_ratio` | Open profile |
| **Keep mouth open** | Same signal continues above threshold | Scroll profile down (every 400 ms) |
| **Close mouth ≥ 1.5 s** | `mouth_ratio < mouthClosedMax` for 1500 ms | Close profile |

## 4. Emotion → Auto Mode (passive input)

The Hume AI streaming API analyses the user's face every 1.5 s and returns a 48-dim emotion vector. After **10 manual swipes**, the system computes mean `like_profile` and `nope_profile` vectors. With Auto Mode enabled (`A` key), each new card is observed for 5 s, then **cosine similarity** classifies the user's current emotional response and auto-swipes accordingly.

This is a *passive* input — the user does nothing extra; the system learns from natural facial reactions during normal manual swiping.

## 5. Face Cursor Mode (alternative pointer)

Toggled with the `C` key. A state machine drives an on-screen cursor:

- **Nose displacement** (from calibrated neutral) → cursor X/Y on screen, smoothed and X-mirrored
- **Mouth open** (`mouth_ratio > 0.04`) → cursor follows the head
- **Mouth close** (`mouth_ratio < 0.02`) → cursor locks in place and dispatches a click event at that location
- Press `G` to return to gesture mode

## Modality Coordination

| Concern | Mechanism |
|---|---|
| Mis-fire on startup | 3 s grace period blocks all actions after activation |
| Same gesture firing twice | 2 s cooldown for like/nope, 250 ms for photo nav |
| Manual override of Auto Mode | Any manual nod/shake immediately fires *and* trains the emotion model |
| Pause everything | `P` key — also clears gesture history to avoid stale-buffer triggers on resume |

## Why These Choices

- **Head for swipes** — large-amplitude, intentional, naturally maps to "yes / no"
- **Eyes for photos** — fine-grained, low-effort, doesn't interrupt visual attention on the card
- **Mouth for profile** — distinct channel, no conflict with head or eye signals
- **Emotion as observer** — zero extra effort from the user, model learns from natural behaviour
- **All thresholds calibrated per-user** — handles individual asymmetry, motion range, and eye baseline differences
