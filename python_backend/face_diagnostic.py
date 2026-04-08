"""
Face Diagnostic — standalone webcam test for Tinder Face Controller.

Tests whether your face is being detected correctly, and measures
the peak values / thresholds needed for each gesture.

Usage:
    python face_diagnostic.py

Controls:
    SPACE  — start recording the current step (4 seconds)
    N      — skip to next step
    R      — restart all tests
    Q/ESC  — quit
"""

import time
import statistics
import cv2
import numpy as np

from head_pose import HeadPoseEstimator


# ── Test steps ──────────────────────────────────────────────
STEPS = [
    {
        "id": "neutral",
        "title": "Step 1/7: Neutral baseline",
        "instruction": "Look straight, mouth closed",
        "track": ["yaw", "pitch", "roll", "blinkL", "blinkR",
                  "jawOpen", "tongueOut", "mouth_ratio", "left_ear", "right_ear"],
    },
    {
        "id": "nod",
        "title": "Step 2/7: Nod (up/down)",
        "instruction": "Nod 3-4 times naturally",
        "track": ["pitch"],
    },
    {
        "id": "shake",
        "title": "Step 3/7: Shake (left/right)",
        "instruction": "Shake head 3-4 times",
        "track": ["yaw"],
    },
    {
        "id": "wink_left",
        "title": "Step 4/7: Wink LEFT eye",
        "instruction": "Close only LEFT eye, 3 times",
        "track": ["blinkL", "blinkR", "left_ear", "right_ear"],
    },
    {
        "id": "wink_right",
        "title": "Step 5/7: Wink RIGHT eye",
        "instruction": "Close only RIGHT eye, 3 times",
        "track": ["blinkL", "blinkR", "left_ear", "right_ear"],
    },
    {
        "id": "tongue",
        "title": "Step 6/7: Open mouth / tongue",
        "instruction": "Open mouth wide (or stick out tongue)",
        "track": ["jawOpen", "tongueOut", "mouth_ratio"],
    },
    {
        "id": "mouth_close",
        "title": "Step 7/7: Closed mouth baseline",
        "instruction": "Close mouth naturally and hold still",
        "track": ["jawOpen", "mouth_ratio"],
    },
]

RECORD_SECONDS = 4


# ── Field extraction ───────────────────────────────────────
def get_field(pose, name):
    if pose is None:
        return None
    bs = pose.get("blendshapes", {}) or {}
    mapping = {
        "yaw": pose.get("yaw"),
        "pitch": pose.get("pitch"),
        "roll": pose.get("roll"),
        "blinkL": bs.get("eyeBlinkLeft"),
        "blinkR": bs.get("eyeBlinkRight"),
        "jawOpen": bs.get("jawOpen"),
        "tongueOut": bs.get("tongueOut"),
        "mouth_ratio": pose.get("mouth_ratio"),
        "left_ear": pose.get("left_ear"),
        "right_ear": pose.get("right_ear"),
    }
    return mapping.get(name)


def fmt(v, digits=3):
    if v is None:
        return "—"
    return f"{float(v):.{digits}f}"


def summarize(samples, fields):
    out = {}
    for f in fields:
        vals = [get_field(s, f) for s in samples]
        vals = [v for v in vals if v is not None]
        if not vals:
            out[f] = {"n": 0}
            continue
        out[f] = {
            "n": len(vals),
            "min": min(vals),
            "max": max(vals),
            "mean": statistics.fmean(vals),
            "range": max(vals) - min(vals),
        }
    return out


# ── Drawing helpers ────────────────────────────────────────
def draw_text(img, text, pos, size=0.6, color=(255, 255, 255), thick=1):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, size, color, thick, cv2.LINE_AA)


def draw_panel(frame, step, pose, recording, remain, step_idx, total):
    h, w = frame.shape[:2]
    # Top bar
    cv2.rectangle(frame, (0, 0), (w, 115), (25, 25, 35), -1)
    draw_text(frame, step["title"], (10, 25), 0.7, (255, 215, 0), 2)
    draw_text(frame, step["instruction"], (10, 50), 0.55, (200, 200, 200), 1)

    # Progress bar
    pct = step_idx / total
    cv2.rectangle(frame, (10, 60), (w - 10, 68), (60, 60, 80), -1)
    cv2.rectangle(frame, (10, 60), (10 + int((w - 20) * pct), 68), (255, 100, 100), -1)

    # Detection status
    detected = pose is not None
    bs_count = len(pose.get("blendshapes", {})) if pose else 0
    status_color = (50, 230, 110) if detected else (70, 70, 255)
    status_text = f"FACE: {'DETECTED' if detected else 'NOT FOUND'}   blendshapes: {bs_count}"
    draw_text(frame, status_text, (10, 92), 0.55, status_color, 2)

    # Bottom panel with live values for this step
    panel_y = h - 30 - 22 * (len(step["track"]) + 1)
    cv2.rectangle(frame, (0, panel_y), (w, h), (20, 20, 30), -1)
    draw_text(frame, "Live values:", (10, panel_y + 22), 0.55, (255, 215, 0), 1)
    for i, f in enumerate(step["track"]):
        v = get_field(pose, f)
        digits = 1 if f in ("yaw", "pitch", "roll") else 3
        draw_text(frame, f"  {f:<13} = {fmt(v, digits)}",
                  (10, panel_y + 45 + i * 22), 0.5, (200, 200, 200), 1)

    # Recording badge
    if recording:
        cv2.rectangle(frame, (w - 220, 75), (w - 10, 108), (0, 0, 220), -1)
        draw_text(frame, f"REC {remain:.1f}s", (w - 205, 98), 0.7, (255, 255, 255), 2)
    else:
        draw_text(frame, "[SPACE]=start  [N]=skip  [Q]=quit",
                  (w - 360, 25), 0.5, (180, 180, 180), 1)


# ── Report ─────────────────────────────────────────────────
def print_report(results):
    print("\n" + "=" * 72)
    print("  📊  FACE DIAGNOSTIC REPORT")
    print("=" * 72)

    # ── 1. Detection health ──
    total = sum(r["sample_count"] for r in results.values())
    detected = sum(r["detected_count"] for r in results.values())
    rate = (detected / total * 100) if total else 0
    print(f"\n1️⃣  Face detection health")
    print(f"   Total samples:    {total}")
    print(f"   Face detected:    {detected} ({rate:.1f}%)")
    if rate >= 95:
        verdict = "✅ excellent"
    elif rate >= 80:
        verdict = "⚠  marginal — check lighting / camera angle"
    else:
        verdict = "❌ poor — MediaPipe is losing your face"
    print(f"   Verdict:          {verdict}")

    # ── 2. Head range ──
    print(f"\n2️⃣  Head rotation range")
    nod = results.get("nod", {}).get("summary", {}).get("pitch")
    shake = results.get("shake", {}).get("summary", {}).get("yaw")
    neutral = results.get("neutral", {}).get("summary", {})

    if nod and nod.get("n"):
        r = nod["range"]
        v = "✅ good" if r >= 30 else ("⚠ small" if r >= 15 else "❌ too small")
        print(f"   Pitch (nod):      min={nod['min']:+6.1f}°  max={nod['max']:+6.1f}°  range={r:.1f}°  {v}")
    if shake and shake.get("n"):
        r = shake["range"]
        v = "✅ good" if r >= 40 else ("⚠ small" if r >= 20 else "❌ too small")
        print(f"   Yaw   (shake):    min={shake['min']:+6.1f}°  max={shake['max']:+6.1f}°  range={r:.1f}°  {v}")

    # Neutral drift
    if neutral.get("yaw", {}).get("n"):
        d = neutral["yaw"]["range"]
        v = "✅ stable" if d < 5 else "⚠ drifting"
        print(f"   Neutral yaw drift:   {d:.1f}°  {v}")
    if neutral.get("pitch", {}).get("n"):
        d = neutral["pitch"]["range"]
        v = "✅ stable" if d < 5 else "⚠ drifting"
        print(f"   Neutral pitch drift: {d:.1f}°  {v}")

    # ── 3. Wink blendshapes ──
    print(f"\n3️⃣  Wink detection (uses blendshape eyeBlinkLeft / eyeBlinkRight)")
    wl = results.get("wink_left", {}).get("summary", {})
    wr = results.get("wink_right", {}).get("summary", {})
    if wl:
        l_max = wl.get("blinkL", {}).get("max", 0) or 0
        r_peak = wl.get("blinkR", {}).get("max", 0) or 0
        margin = l_max - r_peak
        ok = margin >= 0.25 and l_max >= 0.35
        v = "✅ will trigger" if ok else ("⚠ marginal" if margin >= 0.15 else "❌ won't trigger")
        print(f"   Left wink:  blinkL_peak={l_max:.3f}  blinkR_during={r_peak:.3f}  margin={margin:+.3f}  {v}")
    if wr:
        r_max = wr.get("blinkR", {}).get("max", 0) or 0
        l_peak = wr.get("blinkL", {}).get("max", 0) or 0
        margin = r_max - l_peak
        ok = margin >= 0.25 and r_max >= 0.35
        v = "✅ will trigger" if ok else ("⚠ marginal" if margin >= 0.15 else "❌ won't trigger")
        print(f"   Right wink: blinkR_peak={r_max:.3f}  blinkL_during={l_peak:.3f}  margin={margin:+.3f}  {v}")

    # Natural asymmetry
    if neutral.get("blinkL", {}).get("n") and neutral.get("blinkR", {}).get("n"):
        bl = neutral["blinkL"]["mean"]
        br = neutral["blinkR"]["mean"]
        asym = abs(bl - br)
        v = "✅ symmetric" if asym < 0.05 else ("⚠ slight" if asym < 0.15 else "❌ strong")
        print(f"   Neutral baseline: L={bl:.3f}  R={br:.3f}  asym={asym:.3f}  {v}")

    # ── 4. Mouth / tongue ──
    print(f"\n4️⃣  Mouth / tongue")
    t = results.get("tongue", {}).get("summary", {})
    mc = results.get("mouth_close", {}).get("summary", {})
    if t:
        jaw = t.get("jawOpen", {}).get("max", 0) or 0
        tongue = t.get("tongueOut", {}).get("max", 0) or 0
        mr = t.get("mouth_ratio", {}).get("max", 0) or 0
        best = max(jaw, tongue, mr * 3)
        v = "✅ strong" if best >= 0.5 else ("⚠ weak" if best >= 0.3 else "❌ too small")
        print(f"   Open peak: jawOpen={jaw:.3f}  tongueOut={tongue:.3f}  mouth_ratio={mr:.3f}  {v}")
    if mc:
        mr = mc.get("mouth_ratio", {}).get("mean", 0) or 0
        v = "✅ truly closed" if mr < 0.02 else ("⚠ slightly open" if mr < 0.04 else "❌ not closed")
        print(f"   Closed baseline: mouth_ratio={mr:.3f}  {v}")

    # ── 5. Recommended thresholds ──
    print(f"\n5️⃣  Recommended thresholds for tinder_face.user.js")
    print(f"    (60% of measured peak, with sane clamps)")

    def clamp(lo, v, hi):
        return max(lo, min(hi, v))

    if nod:
        pos = max(5, clamp(0, nod["max"] or 0, 30) * 0.6)
        neg = min(-5, clamp(-30, nod["min"] or 0, 0) * 0.6)
        print(f"   T.nodPos   = {pos:+6.1f}°     (measured peak +{nod['max']:.1f}°)")
        print(f"   T.nodNeg   = {neg:+6.1f}°     (measured peak {nod['min']:+.1f}°)")
    if shake:
        pos = max(6, clamp(0, shake["max"] or 0, 40) * 0.6)
        neg = min(-6, clamp(-40, shake["min"] or 0, 0) * 0.6)
        print(f"   T.shakePos = {pos:+6.1f}°     (measured peak +{shake['max']:.1f}°)")
        print(f"   T.shakeNeg = {neg:+6.1f}°     (measured peak {shake['min']:+.1f}°)")
    if t:
        jaw = t.get("jawOpen", {}).get("max", 0) or 0
        tongue = t.get("tongueOut", {}).get("max", 0) or 0
        mr = t.get("mouth_ratio", {}).get("max", 0) or 0
        best = max(jaw, tongue, mr * 3)
        tongue_thresh = max(0.3, best * 0.6)
        print(f"   T.tongueOpen     = {tongue_thresh:.2f}   (peak signal {best:.2f})")
    if mc:
        mr = mc.get("mouth_ratio", {}).get("mean", 0) or 0
        mouth_closed_max = mr * 1.5 if mr > 0 else 0.02
        print(f"   T.mouthClosedMax = {mouth_closed_max:.3f}  (closed baseline {mr:.3f})")

    print("\n" + "=" * 72)
    print("  Copy these into tinder_face.user.js → finishCalibration()")
    print("  or let the in-app calibration flow compute them automatically.")
    print("=" * 72 + "\n")


# ── Main loop ──────────────────────────────────────────────
def main():
    print("[Diag] Opening webcam...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("[Diag] Initializing head pose estimator...")
    try:
        estimator = HeadPoseEstimator(smooth=False)
    except Exception as e:
        print(f"[ERROR] Failed to init HeadPoseEstimator: {e}")
        cap.release()
        return

    print("[Diag] Ready.\n")
    print("  SPACE = start recording current step")
    print("  N     = skip to next step")
    print("  R     = restart all tests")
    print("  Q     = quit\n")

    step_idx = 0
    recording = False
    record_started = 0.0
    samples = []
    results = {}

    win = "Face Diagnostic"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)

    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)

        pose = estimator.estimate(frame)

        # Recording
        if recording:
            samples.append(pose)
            elapsed = time.time() - record_started
            remain = max(0, RECORD_SECONDS - elapsed)
            if elapsed >= RECORD_SECONDS:
                # Finalize step
                recording = False
                step = STEPS[step_idx]
                detected_count = sum(1 for s in samples if s is not None)
                results[step["id"]] = {
                    "step": step,
                    "summary": summarize(samples, step["track"]),
                    "sample_count": len(samples),
                    "detected_count": detected_count,
                }
                print(f"[Diag] ✅ {step['id']}: {len(samples)} samples, "
                      f"{detected_count} detected")
                samples = []
                step_idx += 1
                if step_idx >= len(STEPS):
                    print_report(results)
                    step_idx = 0
                    results = {}
        else:
            remain = 0.0

        # Finished all steps → show idle text
        if step_idx < len(STEPS):
            step = STEPS[step_idx]
            draw_panel(frame, step, pose, recording, remain, step_idx, len(STEPS))
        else:
            # Should not reach here because we reset above, but safe:
            draw_text(frame, "All done — press R to restart or Q to quit",
                      (20, 40), 0.7, (50, 230, 110), 2)

        cv2.imshow(win, frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q") or key == 27:
            break
        elif key == 32 and not recording and step_idx < len(STEPS):  # SPACE
            recording = True
            record_started = time.time()
            samples = []
            print(f"[Diag] ⏺ Recording: {STEPS[step_idx]['id']}")
        elif key == ord("n"):
            if recording:
                recording = False
                samples = []
            step_idx = min(step_idx + 1, len(STEPS))
            print(f"[Diag] ⏭ Skipped to step {step_idx + 1}")
        elif key == ord("r"):
            recording = False
            samples = []
            step_idx = 0
            results = {}
            print("[Diag] 🔄 Restarted")

    cap.release()
    cv2.destroyAllWindows()
    estimator.close()
    print("[Diag] Done.")


if __name__ == "__main__":
    main()
