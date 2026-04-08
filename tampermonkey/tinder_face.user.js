// ==UserScript==
// @name         Tinder Face Controller
// @namespace    http://tampermonkey.net/
// @version      3.4
// @description  Control Tinder with face gestures — guided calibration + full gesture suite
// @match        https://tinder.com/*
// @match        https://*.tinder.com/*
// @grant        GM_xmlhttpRequest
// @connect      localhost
// @connect      127.0.0.1
// @run-at       document-end
// ==/UserScript==

(function () {
  "use strict";

  // ══════════════════════════════════════════════════════════════
  //  CONFIG
  // ══════════════════════════════════════════════════════════════
  const POLL_URL = "http://localhost:8766/data";
  const POLL_INTERVAL = 100;
  const RECONNECT_DELAY = 3000;

  // Cooldowns / timings
  const ACTION_COOLDOWN_MS = 2000;   // like / nope cooldown
  const PHOTO_COOLDOWN_MS  = 250;    // gaze photo nav cooldown
  const SCROLL_INTERVAL_MS = 400;    // profile scroll repeat interval
  const MOUTH_CLOSE_MS     = 1500;   // how long mouth must stay closed to dismiss profile
  const AUTO_OBSERVE_MS    = 5000;   // wait this long after each swipe before auto-acting
  const GRACE_PERIOD_MS    = 3000;   // ignore all gestures for this long after activation

  // ══════════════════════════════════════════════════════════════
  //  CALIBRATION STEPS  (order matters)
  // ══════════════════════════════════════════════════════════════
  const CALIB_STEPS = [
    {
      id: "nod",
      title: "Nod · 點頭",
      instruction: "Nod naturally, as if saying YES",
      detail: "上下點頭，像在說「是」",
      icon: "🔽",
      action: "Like (swipe right)",
      axis: "pitch",
      measure: "range",    // we record the range (max - min)
    },
    {
      id: "shake",
      title: "Shake · 搖頭",
      instruction: "Shake your head, as if saying NO",
      detail: "左右搖頭，像在說「不要」",
      icon: "↔️",
      action: "Nope (swipe left)",
      axis: "yaw",
      measure: "range",
    },
    {
      id: "gaze_center",
      title: "Look at the Card · 看卡片位置",
      instruction: "Look at the GREEN dot — this is where the Tinder card sits",
      detail: "眼睛看綠色的點（這就是 Tinder 卡片的位置）",
      icon: "🎯",
      action: "Neutral baseline · 中心參考點",
      measure: "gaze_x",
      dotPosition: "card",
    },
    {
      id: "gaze_left",
      title: "Look Left · 看螢幕左邊",
      instruction: "Keep head still, stare at the RED DOT on the left",
      detail: "頭保持不動，只有眼睛看螢幕左邊的紅點",
      icon: "👈",
      action: "Previous photo · 上一張",
      measure: "gaze_x",
      dotPosition: "left",
    },
    {
      id: "gaze_right",
      title: "Look Right · 看螢幕右邊",
      instruction: "Keep head still, stare at the RED DOT on the right",
      detail: "頭保持不動，只有眼睛看螢幕右邊的紅點",
      icon: "👉",
      action: "Next photo · 下一張",
      measure: "gaze_x",
      dotPosition: "right",
    },
    {
      id: "tongue",
      title: "Open Mouth / Tongue · 張嘴 / 伸舌",
      instruction: "Open your mouth wide (or stick out tongue)",
      detail: "用力張嘴，像在看牙醫",
      icon: "👅",
      action: "Open profile · 開啟個人資料",
      measure: "tongue_or_jaw",
    },
    {
      id: "mouth_close",
      title: "Close Mouth · 閉嘴",
      instruction: "Gently close your lips and hold still",
      detail: "嘴唇合攏，維持不動",
      icon: "🤐",
      action: "Close profile (1.5s) · 關閉個人資料",
      measure: "mouth_close",
    },
  ];

  // ══════════════════════════════════════════════════════════════
  //  STATE
  // ══════════════════════════════════════════════════════════════
  let phase = "waiting";  // waiting → calibrating → active
  let calibStep = 0;
  let calibRecording = false;
  let calibData = [];
  let calibResults = {};  // { nod: {threshold, ...}, shake: {...}, ... }

  // Thresholds (set after calibration)
  // Asymmetric crossing: each side (positive / negative) is calibrated independently
  // at 60% of the user's measured peak on that side.
  let T = {
    // Range-based detection: trigger when total swing (max-min) within window
    // exceeds these values. Much more forgiving than requiring strict crossings.
    nodRange:   16,   // pitch swing within window must exceed this
    shakeRange: 22,   // yaw swing within window must exceed this
    // Old asymmetric crossing values (kept for HUD display only)
    nodPos: 12, nodNeg: -8,
    shakePos: 14, shakeNeg: -14,
    // Gaze thresholds — set from calibration.
    //   gazeCenterX = where the user looks at the Tinder card (NOT viewport center).
    //   gazeLeftX / gazeRightX = extreme calibration anchors.
    // Detection: compare deviation from gazeCenterX, scaled by distance to L/R anchors.
    gazeCenterX: 0.0,
    gazeLeftX:  -0.010,
    gazeRightX: +0.010,
    tongueOpen: 0.5,
    mouthClosedMax: 0.015,
  };

  // Runtime state
  let backendConnected = false;
  let lastActionTime = 0;
  let lastPhotoTime = 0;
  let latestData = null;
  let paused = false;
  let activeStartTime = 0;       // when active mode started (grace period)

  // Gesture detection buffers (800ms window — long enough for slow nodders)
  const GESTURE_WINDOW = 800;
  const yawHistory = [];
  const pitchHistory = [];

  // Gaze state (edge trigger with hysteresis)
  let gazeState = "center";   // "center" | "left" | "right"
  let gazeSmX = null;          // smoothed gaze_x

  // Tongue / profile state
  let profileOpen = false;
  let tongueActive = false;
  let lastScrollTime = 0;

  // Mouth close timer
  let mouthClosedSince = 0;

  // ── Emotion Auto Mode (week5 style) ──
  const EMOTION_CALIBRATION_COUNT = 10;  // 5 like + 5 nope to train
  const AUTO_CONFIDENCE_MIN = 0.30;      // lower = more willing to auto-act
  let emotionAutoEnabled = false;   // toggled by 'A' key
  let emotionCalibrated = false;
  const likeSamples = [];
  const nopeSamples = [];
  let likeProfile = null;
  let nopeProfile = null;

  function emoToVector(allEmotions) {
    const keys = Object.keys(allEmotions).sort();
    return keys.map(k => allEmotions[k] || 0);
  }

  function cosineSimilarity(a, b) {
    if (!a || !b || a.length !== b.length) return 0;
    let dot = 0, magA = 0, magB = 0;
    for (let i = 0; i < a.length; i++) {
      dot += a[i] * b[i];
      magA += a[i] * a[i];
      magB += b[i] * b[i];
    }
    magA = Math.sqrt(magA);
    magB = Math.sqrt(magB);
    return (magA === 0 || magB === 0) ? 0 : dot / (magA * magB);
  }

  function meanVector(samples) {
    if (!samples.length) return null;
    const len = samples[0].length;
    const mean = new Array(len).fill(0);
    for (const s of samples) { for (let i = 0; i < len; i++) mean[i] += s[i]; }
    for (let i = 0; i < len; i++) mean[i] /= samples.length;
    return mean;
  }

  function classifyEmotion(allEmotions) {
    if (!likeProfile || !nopeProfile) return { action: null, confidence: 0 };
    const vec = emoToVector(allEmotions);
    if (!vec.length) return { action: null, confidence: 0 };
    const likeSim = cosineSimilarity(vec, likeProfile);
    const nopeSim = cosineSimilarity(vec, nopeProfile);
    const diff = likeSim - nopeSim;
    // Normalize: emotion vectors are very similar (cosine ~0.99), so diff is small (~0.001-0.05)
    const normConf = Math.min(1, Math.abs(diff) / 0.05);
    let action = null;
    if (diff > 0.005 && normConf >= AUTO_CONFIDENCE_MIN) action = "like";
    else if (diff < -0.005 && normConf >= AUTO_CONFIDENCE_MIN) action = "nope";
    return { action, confidence: normConf, likeSim, nopeSim, diff, vec };
  }

  function recordEmotionSample(action, allEmotions) {
    const vec = emoToVector(allEmotions);
    if (!vec.length) return;
    if (action === "like") likeSamples.push(vec);
    else if (action === "nope") nopeSamples.push(vec);
    const total = likeSamples.length + nopeSamples.length;
    if (total >= EMOTION_CALIBRATION_COUNT && likeSamples.length >= 2 && nopeSamples.length >= 2) {
      likeProfile = meanVector(likeSamples);
      nopeProfile = meanVector(nopeSamples);
      if (!emotionCalibrated) {
        emotionCalibrated = true;
        logAction(`Emotion model ready (${likeSamples.length}L / ${nopeSamples.length}N)`);
      }
    }
  }

  // ── Face Cursor Mode ──
  const MODE_GESTURE = "gesture";
  const MODE_CURSOR = "cursor";
  let controlMode = MODE_GESTURE;
  let cursorCalSamples = [];
  const CURSOR_CAL_COUNT = 20;       // ~2s of samples to calibrate neutral
  let cursorNeutralX = 0.5;
  let cursorNeutralY = 0.5;
  let cursorSmX = null, cursorSmY = null;
  const CURSOR_SMOOTHING = 0.6;      // higher = smoother, slower
  const CURSOR_RANGE_X = 0.12;       // nose_x delta for full screen width
  const CURSOR_RANGE_Y = 0.08;       // nose_y delta for full screen height
  const CURSOR_MOUTH_OPEN = 0.04;    // mouth_ratio > this = moving
  const CURSOR_MOUTH_CLOSE = 0.02;   // mouth_ratio < this = click
  let cursorState = "calibrating";   // calibrating → moving → locked
  let cursorClickSent = false;
  let cursorEl = null;               // visible cursor overlay element

  // ══════════════════════════════════════════════════════════════
  //  FACE CURSOR CONTROL
  // ══════════════════════════════════════════════════════════════
  function createCursorOverlay() {
    if (cursorEl) return;
    cursorEl = document.createElement("div");
    cursorEl.id = "fc-cursor";
    cursorEl.style.cssText = `
      position:fixed; width:24px; height:24px; border-radius:50%;
      background:rgba(255,70,70,0.7); border:2px solid #fff;
      pointer-events:none; z-index:999998; transform:translate(-50%,-50%);
      transition:background 0.2s; box-shadow:0 0 10px rgba(255,70,70,0.5);
      display:none;
    `;
    document.body.appendChild(cursorEl);
  }

  function removeCursorOverlay() {
    if (cursorEl) { cursorEl.remove(); cursorEl = null; }
  }

  function enterCursorMode() {
    controlMode = MODE_CURSOR;
    cursorCalSamples = [];
    cursorState = "calibrating";
    cursorClickSent = false;
    cursorSmX = null; cursorSmY = null;
    createCursorOverlay();
    if (cursorEl) { cursorEl.style.display = "block"; cursorEl.style.background = "rgba(255,255,0,0.7)"; }
    logAction("🖱 Cursor mode — calibrating, look at screen center...");
  }

  function exitCursorMode() {
    controlMode = MODE_GESTURE;
    removeCursorOverlay();
    logAction("🎭 Gesture mode restored");
  }

  function processCursorMode(data) {
    const head = data.head || {};
    const noseX = head.nose_x;
    const noseY = head.nose_y;
    const mouth = head.mouth_ratio || 0;
    if (noseX == null || noseY == null) return;

    // ── Calibration: collect neutral nose position ──
    if (cursorState === "calibrating") {
      cursorCalSamples.push({ x: noseX, y: noseY });
      if (cursorEl) {
        const pct = Math.round(cursorCalSamples.length / CURSOR_CAL_COUNT * 100);
        cursorEl.style.left = "50%"; cursorEl.style.top = "50%";
        cursorEl.style.background = "rgba(255,255,0,0.7)";
      }
      if (cursorCalSamples.length >= CURSOR_CAL_COUNT) {
        const xs = cursorCalSamples.map(s => s.x);
        const ys = cursorCalSamples.map(s => s.y);
        xs.sort((a,b) => a-b); ys.sort((a,b) => a-b);
        cursorNeutralX = xs[Math.floor(xs.length/2)];  // median
        cursorNeutralY = ys[Math.floor(ys.length/2)];
        cursorState = "moving";
        logAction("🖱 Calibrated! Open mouth to move, close to click");
      }
      return;
    }

    // ── Delta from neutral ──
    const dx = noseX - cursorNeutralX;
    const dy = noseY - cursorNeutralY;

    // ── State machine ──
    if (cursorState === "moving") {
      // Map to screen (note: camera is mirrored, so invert X)
      let normX = -dx / CURSOR_RANGE_X;  // invert X for mirror
      let normY = dy / CURSOR_RANGE_Y;
      normX = Math.max(-1, Math.min(1, normX));
      normY = Math.max(-1, Math.min(1, normY));

      const targetX = (0.5 + normX * 0.5) * window.innerWidth;
      const targetY = (0.5 + normY * 0.5) * window.innerHeight;

      // Smooth
      if (cursorSmX == null) { cursorSmX = targetX; cursorSmY = targetY; }
      cursorSmX = cursorSmX * CURSOR_SMOOTHING + targetX * (1 - CURSOR_SMOOTHING);
      cursorSmY = cursorSmY * CURSOR_SMOOTHING + targetY * (1 - CURSOR_SMOOTHING);

      // Clamp
      const cx = Math.max(5, Math.min(window.innerWidth - 5, cursorSmX));
      const cy = Math.max(5, Math.min(window.innerHeight - 5, cursorSmY));

      if (cursorEl) {
        cursorEl.style.left = cx + "px";
        cursorEl.style.top = cy + "px";
        cursorEl.style.background = "rgba(100,255,100,0.7)";
        cursorEl.style.boxShadow = "0 0 10px rgba(100,255,100,0.5)";
      }

      // Transition: mouth closed → lock & click
      if (mouth < CURSOR_MOUTH_CLOSE) {
        cursorState = "locked";
        cursorClickSent = false;
      }

    } else if (cursorState === "locked") {
      // Cursor stays put, do click
      if (cursorEl) {
        cursorEl.style.background = "rgba(255,70,70,0.9)";
        cursorEl.style.boxShadow = "0 0 15px rgba(255,70,70,0.8)";
      }

      if (!cursorClickSent) {
        const cx = cursorSmX || window.innerWidth / 2;
        const cy = cursorSmY || window.innerHeight / 2;
        const el = document.elementFromPoint(cx, cy);
        if (el) {
          const opts = { bubbles: true, cancelable: true, clientX: cx, clientY: cy, button: 0 };
          el.dispatchEvent(new PointerEvent("pointerdown", opts));
          el.dispatchEvent(new MouseEvent("mousedown", opts));
          el.dispatchEvent(new PointerEvent("pointerup", opts));
          el.dispatchEvent(new MouseEvent("mouseup", opts));
          el.dispatchEvent(new MouseEvent("click", opts));
          logAction("🖱 Click!");
        }
        cursorClickSent = true;
      }

      // Transition: mouth open → resume moving
      if (mouth > CURSOR_MOUTH_OPEN) {
        cursorState = "moving";
      }
    }
  }

  // ══════════════════════════════════════════════════════════════
  //  GESTURE DETECTION — week5 crossing-based approach
  //  Backend now normalizes pitch to ~0° for forward-facing.
  //  Detect: value must cross BOTH +threshold and -threshold within window.
  // ══════════════════════════════════════════════════════════════
  let lastGestureDebug = { yawRange: 0, pitchRange: 0, yaw: 0, pitch: 0 };

  function detectGesture(data) {
    const now = Date.now();
    const head = data.head || {};
    const yaw = head.yaw || 0;
    const pitch = head.pitch || 0;

    yawHistory.push({ value: yaw, time: now });
    pitchHistory.push({ value: pitch, time: now });
    while (yawHistory.length && now - yawHistory[0].time > GESTURE_WINDOW) yawHistory.shift();
    while (pitchHistory.length && now - pitchHistory[0].time > GESTURE_WINDOW) pitchHistory.shift();

    const yawVals = yawHistory.map(p => p.value);
    const pitchVals = pitchHistory.map(p => p.value);
    const yawMin = Math.min(...yawVals), yawMax = Math.max(...yawVals);
    const pitchMin = Math.min(...pitchVals), pitchMax = Math.max(...pitchVals);
    const yawRange = yawMax - yawMin;
    const pitchRange = pitchMax - pitchMin;

    // Range-based detection: total swing within window must exceed threshold.
    // Forgiving — works for unidirectional nodders (chin-down only) and slow movers.
    const isShake = yawRange   > T.shakeRange;
    const isNod   = pitchRange > T.nodRange;

    lastGestureDebug = { yawRange, pitchRange, yaw, pitch };

    // Debug log
    if (!detectGesture._lastLog || now - detectGesture._lastLog > 500) {
      detectGesture._lastLog = now;
      console.log(`[FC] yaw=${yaw.toFixed(1)} pitch=${pitch.toFixed(1)} | yawRange=${yawRange.toFixed(1)}/${T.shakeRange.toFixed(0)} pitchRange=${pitchRange.toFixed(1)}/${T.nodRange.toFixed(0)} | shake=${isShake} nod=${isNod}`);
    }

    // Mutual exclusion
    if (isShake && isNod) {
      return yawRange >= pitchRange
        ? { isNod: false, isShake: true }
        : { isNod: true, isShake: false };
    }
    return { isNod, isShake };
  }

  function clearGestureHistory() {
    yawHistory.length = 0;
    pitchHistory.length = 0;
  }

  // ══════════════════════════════════════════════════════════════
  //  GAZE DETECTION (iris-based, week6-style)
  //  Three layers of false-trigger protection:
  //   1. Real center anchor    — calibrated from "look at the card" step.
  //                               This is the natural gaze position, NOT viewport center.
  //   2. Dwell time            — must hold direction for GAZE_DWELL_MS before firing.
  //                               Filters out fast eye saccades.
  //   3. Post-trigger lockout  — after firing, ignore gaze for GAZE_LOCKOUT_MS.
  //                               Lets you return to look at the card without re-triggering.
  // ══════════════════════════════════════════════════════════════
  const GAZE_SMOOTH       = 0.5;    // 0 = no smoothing, 1 = infinite
  const GAZE_ENTER_FRAC   = 0.50;   // 50% toward extreme anchor counts as "looking that way"
  const GAZE_DWELL_MS     = 350;    // hold direction this long before firing
  const GAZE_LOCKOUT_MS   = 1500;   // ignore gaze entirely after firing

  let gazeDwellStart = 0;
  let gazeLockUntil = 0;

  function updateGaze(data) {
    const head = data.head || {};
    const raw = head.gaze_x;
    if (raw == null) return { lookLeft: false, lookRight: false };

    const now = Date.now();

    // ── Layer 3: post-trigger lockout ──
    if (now < gazeLockUntil) {
      gazeState = "center";
      gazeDwellStart = 0;
      gazeSmX = null;   // wipe smoothing so we start fresh after lockout
      return { lookLeft: false, lookRight: false };
    }

    // Smooth raw gaze_x
    gazeSmX = gazeSmX == null ? raw : gazeSmX * GAZE_SMOOTH + raw * (1 - GAZE_SMOOTH);
    const gx = gazeSmX;

    // ── Layer 1: real center anchor ──
    const center = T.gazeCenterX;  // calibrated from "look at card" step
    const leftIsNegative = T.gazeLeftX < T.gazeRightX;

    // Half-span = distance from center to each anchor (asymmetric)
    const leftSpan  = Math.abs(T.gazeLeftX  - center);
    const rightSpan = Math.abs(T.gazeRightX - center);
    if (leftSpan < 1e-4 || rightSpan < 1e-4) {
      return { lookLeft: false, lookRight: false };  // not calibrated
    }

    // Normalized signal: 0 at center, 1 at anchor
    const dev = gx - center;
    const lookingLeftRaw  = leftIsNegative ? -dev : dev;   // positive when toward left anchor
    const lookingRightRaw = leftIsNegative ?  dev : -dev;  // positive when toward right anchor
    const leftSignal  = lookingLeftRaw  / leftSpan;
    const rightSignal = lookingRightRaw / rightSpan;

    // Determine current direction
    let direction = "center";
    if (leftSignal > GAZE_ENTER_FRAC && leftSignal > rightSignal)       direction = "left";
    else if (rightSignal > GAZE_ENTER_FRAC && rightSignal > leftSignal) direction = "right";

    // ── Layer 2: dwell tracking ──
    if (direction === "center") {
      gazeDwellStart = 0;
      gazeState = "center";
      return { lookLeft: false, lookRight: false };
    }

    // Direction is left or right — start or continue dwell
    if (gazeState !== direction) {
      gazeDwellStart = now;
      gazeState = direction;
    }

    // Held long enough?
    if (gazeDwellStart > 0 && now - gazeDwellStart >= GAZE_DWELL_MS) {
      gazeDwellStart = 0;                    // prevent re-fire within same dwell
      gazeLockUntil = now + GAZE_LOCKOUT_MS; // start lockout
      return direction === "left"
        ? { lookLeft: true,  lookRight: false }
        : { lookLeft: false, lookRight: true  };
    }

    return { lookLeft: false, lookRight: false };
  }

  function clearGazeState() {
    gazeState = "center";
    gazeSmX = null;
    gazeDwellStart = 0;
    gazeLockUntil = 0;
  }

  // ══════════════════════════════════════════════════════════════
  //  TONGUE / MOUTH DETECTION
  // ══════════════════════════════════════════════════════════════
  function getTongueScore(data) {
    const head = data.head || {};
    const bs = head.blendshapes || {};
    // Prefer tongueOut blendshape if it actually fires (known to be 0 in some versions)
    if (bs.tongueOut !== undefined && bs.tongueOut > 0.1) return bs.tongueOut;
    // jawOpen alone is not reliable (0.1-0.2 when mouth is slightly open)
    // Require jawOpen to be significantly high
    if (bs.jawOpen !== undefined) return bs.jawOpen;
    // Last fallback: mouth_ratio (scaled)
    return (head.mouth_ratio || 0) * 2.5;
  }

  function isMouthClosedNow(data) {
    const head = data.head || {};
    const bs = head.blendshapes || {};
    const mr = head.mouth_ratio || 0;
    // Use mouth_ratio as primary (most reliable)
    // Mouth is "closed" when ratio is very low
    return mr < T.mouthClosedMax;
  }

  // ══════════════════════════════════════════════════════════════
  //  TINDER DOM HELPERS
  // ══════════════════════════════════════════════════════════════
  function findGamepadButton(label) {
    for (const btn of document.querySelectorAll(".gamepad-button")) {
      const h = btn.querySelector(".Hidden");
      if (h && h.textContent.includes(label)) return btn;
    }
    return null;
  }

  // ── Tinder Actions ──
  // Try multiple dispatch targets — Tinder may listen on document, window, or body
  function simKey(key, code, keyCode) {
    const opts = { key, code, keyCode, which: keyCode, bubbles: true, cancelable: true };
    const targets = [document, document.body, window];
    for (const t of targets) {
      try {
        t.dispatchEvent(new KeyboardEvent("keydown", opts));
        t.dispatchEvent(new KeyboardEvent("keyup", opts));
      } catch(e) {}
    }
  }

  function clickButton(label) {
    const btn = findGamepadButton(label);
    if (!btn) return false;
    // Full mouse event sequence for React compatibility
    const rect = btn.getBoundingClientRect();
    const x = rect.left + rect.width / 2, y = rect.top + rect.height / 2;
    const mouseOpts = { bubbles: true, cancelable: true, clientX: x, clientY: y, button: 0 };
    btn.dispatchEvent(new PointerEvent("pointerdown", mouseOpts));
    btn.dispatchEvent(new MouseEvent("mousedown", mouseOpts));
    btn.dispatchEvent(new PointerEvent("pointerup", mouseOpts));
    btn.dispatchEvent(new MouseEvent("mouseup", mouseOpts));
    btn.dispatchEvent(new MouseEvent("click", mouseOpts));
    return true;
  }

  function clickLike() {
    if (!clickButton("喜歡") && !clickButton("Like")) {
      simKey("ArrowRight", "ArrowRight", 39);
    }
  }
  function clickNope() {
    if (!clickButton("不")) {
      simKey("ArrowLeft", "ArrowLeft", 37);
    }
  }
  function nextPhoto()    { simKey(" ", "Space", 32); }
  function openProfile()  { simKey("ArrowUp", "ArrowUp", 38); }
  function closeProfile() { simKey("ArrowDown", "ArrowDown", 40); }

  function prevPhoto() {
    // No Tinder keyboard shortcut for prev photo — click left side of card
    const card = document.querySelector('.recsCardboard__card, [class*="gamepadPhotoCard"], .Expand');
    if (card) {
      const r = card.getBoundingClientRect();
      const x = r.left + r.width * 0.15, y = r.top + r.height * 0.3;
      const el = document.elementFromPoint(x, y);
      if (el) {
        el.dispatchEvent(new MouseEvent("click", { bubbles: true, cancelable: true, clientX: x, clientY: y }));
      }
    }
  }

  function scrollProfile() {
    // Find the scrollable card container and directly scrollBy
    // recsCardboard__cards has overflow:hidden but scrollHeight > clientHeight
    const selectors = [
      '.recsCardboard__cards',
      '.recsCardboard__cardsContainer',
      '[class*="recsCardboard__cards"]',
    ];
    for (const sel of selectors) {
      const el = document.querySelector(sel);
      if (el && el.scrollHeight > el.clientHeight + 5) {
        el.scrollBy({ top: 100, behavior: "smooth" });
        return;
      }
    }
    // Fallback: find any scrollable ancestor of the card
    let el = document.querySelector('section.tappable-view');
    while (el && el !== document.body) {
      if (el.scrollHeight > el.clientHeight + 5) {
        el.scrollBy({ top: 100, behavior: "smooth" });
        return;
      }
      el = el.parentElement;
    }
    // Last fallback
    window.scrollBy({ top: 100, behavior: "smooth" });
  }

  // ══════════════════════════════════════════════════════════════
  //  INJECT STYLES
  // ══════════════════════════════════════════════════════════════
  function injectStyles() {
    const s = document.createElement("style");
    s.textContent = `
      /* ── Calibration Overlay ── */
      #fc-overlay {
        position:fixed; inset:0; z-index:999999;
        background:rgba(0,0,0,0.85); backdrop-filter:blur(8px);
        display:flex; align-items:center; justify-content:center;
        font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif; color:#fff;
      }
      #fc-overlay .cal-box {
        background:rgba(30,30,45,0.95); border:1px solid rgba(255,255,255,0.15);
        border-radius:20px; padding:40px; max-width:520px; width:90%; text-align:center;
        box-shadow:0 20px 60px rgba(0,0,0,0.5);
      }
      #fc-overlay h1 { font-size:28px; margin:0 0 8px; }
      #fc-overlay .subtitle { color:#aaa; font-size:14px; margin-bottom:24px; }
      #fc-overlay .step-icon { font-size:64px; margin:16px 0; }
      #fc-overlay .step-title { font-size:22px; font-weight:700; margin:8px 0; }
      #fc-overlay .step-instr { font-size:16px; color:#ccc; margin:4px 0; }
      #fc-overlay .step-detail { font-size:13px; color:#888; margin:4px 0 16px; }
      #fc-overlay .step-action { font-size:13px; color:#17c0eb; margin-bottom:16px; }
      #fc-overlay .live-val { font-size:36px; font-weight:700; color:#FFD700; margin:12px 0; min-height:48px; }
      #fc-overlay .recording-badge {
        display:inline-block; padding:6px 16px; border-radius:20px;
        background:#ff4458; font-size:13px; font-weight:700; animation:fc-pulse 0.6s infinite alternate;
      }
      #fc-overlay .status-line { font-size:13px; color:#888; margin:8px 0; }
      #fc-overlay .progress-bar { width:100%; height:6px; background:rgba(255,255,255,0.1); border-radius:3px; margin:16px 0; overflow:hidden; }
      #fc-overlay .progress-fill { height:100%; background:linear-gradient(90deg,#ff6b6b,#FFD700); border-radius:3px; transition:width 0.3s; }
      #fc-overlay .btn {
        padding:12px 32px; border:none; border-radius:12px; font-size:15px; font-weight:700;
        cursor:pointer; margin:8px; transition:all 0.2s;
      }
      #fc-overlay .btn-primary { background:#ff6b6b; color:#fff; }
      #fc-overlay .btn-primary:hover { background:#ff4458; transform:scale(1.05); }
      #fc-overlay .btn-skip { background:rgba(255,255,255,0.1); color:#aaa; }
      #fc-overlay .btn-skip:hover { background:rgba(255,255,255,0.2); color:#fff; }
      #fc-overlay .key-hint { display:inline-block; background:rgba(255,255,255,0.15); padding:2px 10px; border-radius:6px; font-size:12px; color:#ccc; margin:0 4px; }
      @keyframes fc-pulse { from{opacity:1} to{opacity:0.5} }

      /* Gaze calibration dot */
      #fc-gaze-dot {
        position:fixed; width:70px; height:70px; border-radius:50%;
        z-index:1000001; top:50%; transform:translateY(-50%);
        animation:fc-dot-pulse 0.9s infinite alternate;
        pointer-events:none;
      }
      #fc-gaze-dot.red {
        background:radial-gradient(circle, #ff4458 30%, #880000 100%);
        box-shadow:0 0 40px #ff4458, 0 0 80px rgba(255,68,88,0.6);
      }
      #fc-gaze-dot.green {
        background:radial-gradient(circle, #2ee86e 30%, #006622 100%);
        box-shadow:0 0 40px #2ee86e, 0 0 80px rgba(46,232,110,0.6);
      }
      #fc-gaze-dot.left  { left:40px; }
      #fc-gaze-dot.right { right:40px; }
      /* "card" position = where the Tinder card sits (~horizontal viewport center). */
      #fc-gaze-dot.card  { left:50%; margin-left:-35px; }
      @keyframes fc-dot-pulse { from{transform:translateY(-50%) scale(1)} to{transform:translateY(-50%) scale(1.25)} }

      /* ── HUD (active mode) ── */
      #face-hud {
        position:fixed; top:10px; right:10px; width:280px;
        background:rgba(20,20,30,0.92); border:1px solid rgba(255,255,255,0.15);
        border-radius:14px; padding:14px; z-index:99999;
        font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
        color:#fff; font-size:12px; backdrop-filter:blur(10px);
        box-shadow:0 8px 32px rgba(0,0,0,0.4); cursor:default;
        transition:opacity 0.3s;
      }
      #face-hud.paused { opacity:0.4; }
      #face-hud-dragbar { cursor:grab; user-select:none; padding:2px 0 6px; text-align:center; border-bottom:1px solid rgba(255,255,255,0.1); margin:-2px -2px 8px; }
      #face-hud-dragbar:active { cursor:grabbing; }
      #face-hud-dragbar .drag-dots { color:#555; font-size:10px; letter-spacing:2px; }
      #face-hud h3 { margin:0 0 6px; font-size:14px; text-align:center; color:#ff6b6b; }
      .hud-row { display:flex; justify-content:space-between; margin:2px 0; align-items:center; }
      .hud-label { color:#aaa; font-size:11px; }
      .hud-value { font-weight:600; font-size:12px; }
      .hud-divider { border:none; border-top:1px solid rgba(255,255,255,0.1); margin:6px 0; }
      .status-dot { display:inline-block; width:7px; height:7px; border-radius:50%; margin-right:5px; }
      .status-dot.on { background:#2ee86e; }
      .status-dot.off { background:#ff4458; }
      #head-direction { text-align:center; font-size:20px; margin:2px 0; transition:all 0.15s; }
      .emo-bar-container { margin:2px 0; }
      .emo-bar-label { display:flex; justify-content:space-between; font-size:10px; margin-bottom:1px; }
      .emo-bar-track { width:100%; height:6px; background:rgba(255,255,255,0.1); border-radius:3px; overflow:hidden; }
      .emo-bar-fill { height:100%; border-radius:3px; transition:width 0.2s; }
      #action-log { margin-top:6px; padding-top:6px; border-top:1px solid rgba(255,255,255,0.1); font-size:10px; color:#888; max-height:50px; overflow-y:auto; }
      .gesture-indicator { display:inline-block; padding:1px 6px; border-radius:8px; font-size:10px; font-weight:600; margin:1px; }

      /* Button glow */
      .gamepad-button { transition:all 0.3s ease !important; }
      .gamepad-button.fc-glow-nope { filter:drop-shadow(0 0 20px #ff4458) drop-shadow(0 0 40px #ff4458) !important; transform:scale(1.3) !important; }
      .gamepad-button.fc-glow-like { filter:drop-shadow(0 0 20px #2ee86e) drop-shadow(0 0 40px #2ee86e) !important; transform:scale(1.3) !important; }
    `;
    document.head.appendChild(s);
  }

  // ══════════════════════════════════════════════════════════════
  //  CALIBRATION OVERLAY
  // ══════════════════════════════════════════════════════════════
  let overlayEl = null;
  let calibLiveInterval = null;
  const CALIB_RECORD_MS = 3000;

  function showCalibrationOverlay() {
    phase = "calibrating";
    calibStep = 0;
    calibResults = {};
    overlayEl = document.createElement("div");
    overlayEl.id = "fc-overlay";
    document.body.appendChild(overlayEl);
    showWelcomeScreen();
  }

  function showWelcomeScreen() {
    overlayEl.innerHTML = `
      <div class="cal-box" style="max-width:600px">
        <h1>🎭 Face Controller v3.4</h1>
        <div class="subtitle">Control Tinder with your face · 用臉控制 Tinder</div>

        <div style="text-align:left;margin:16px 0;font-size:13px;color:#ccc;line-height:1.9">
          <div style="color:#17c0eb;font-weight:700;margin:8px 0 4px">🎯 Gesture Mode · 手勢模式 (Default)</div>
          <div>🔽 <b>Nod</b> 點頭 → Like</div>
          <div>↔️ <b>Shake head</b> 搖頭 → Nope</div>
          <div>👈 <b>Look LEFT (eyes)</b> 眼睛看左 → Previous photo</div>
          <div>👉 <b>Look RIGHT (eyes)</b> 眼睛看右 → Next photo</div>
          <div>👅 <b>Open mouth / tongue</b> 張嘴 → Open profile</div>
          <div>👅 <b>Keep mouth open</b> 持續張嘴 → Scroll profile</div>
          <div>🤐 <b>Close mouth for 1.5s</b> 閉嘴 1.5 秒 → Close profile</div>

          <div style="color:#FFD700;font-weight:700;margin:12px 0 4px">🖱 Cursor Mode · 游標模式 (press C)</div>
          <div>👄 <b>Open mouth</b> 張嘴 → Move cursor with your head</div>
          <div>🤐 <b>Close mouth</b> 閉嘴 → Lock cursor and click</div>
          <div>Press <b>G</b> 按 G → Return to gesture mode</div>

          <div style="color:#2ee86e;font-weight:700;margin:12px 0 4px">🤖 Auto Mode · 自動模式</div>
          <div>After 10 manual swipes, press <b>A</b> to enable emotion-based auto-swiping.</div>
          <div>It waits ${(AUTO_OBSERVE_MS/1000).toFixed(0)}s after each swipe before acting.</div>
          <div>手動操作 10 次後按 <b>A</b> 開啟，每張卡片觀察 ${(AUTO_OBSERVE_MS/1000).toFixed(0)} 秒後自動判斷。</div>
        </div>

        <div style="margin:12px 0;font-size:12px;color:#888;line-height:1.8">
          Shortcuts · 快捷鍵：
          <span class="key-hint">P</span> Pause &nbsp;
          <span class="key-hint">R</span> Recalibrate &nbsp;
          <span class="key-hint">C</span> Cursor &nbsp;
          <span class="key-hint">G</span> Gesture &nbsp;
          <span class="key-hint">A</span> Auto
        </div>

        <div id="cal-connection" class="status-line">⏳ Waiting for backend... 等待後端連線</div>
        <div style="margin-top:16px">
          <button class="btn btn-primary" id="btn-start-cal">Start Calibration · 開始校準</button>
          <button class="btn btn-skip" id="btn-skip-cal">Skip (use defaults) · 跳過</button>
        </div>
      </div>
    `;
    document.getElementById("btn-start-cal").addEventListener("click", () => showCalibStep(0));
    document.getElementById("btn-skip-cal").addEventListener("click", () => finishCalibration(true));

    // Check connection
    if (backendConnected) {
      document.getElementById("cal-connection").innerHTML = '<span style="color:#2ee86e">✅ Backend connected · 後端已連線</span>';
    }
  }

  function showCalibStep(idx) {
    calibStep = idx;
    if (idx >= CALIB_STEPS.length) { finishCalibration(false); return; }
    const step = CALIB_STEPS[idx];
    const progress = Math.round((idx / CALIB_STEPS.length) * 100);

    overlayEl.innerHTML = `
      <div class="cal-box">
        <div class="progress-bar"><div class="progress-fill" style="width:${progress}%"></div></div>
        <div class="status-line">Step ${idx + 1} / ${CALIB_STEPS.length}</div>
        <div class="step-icon">${step.icon}</div>
        <div class="step-title">${step.title}</div>
        <div class="step-instr">${step.instruction}</div>
        <div class="step-detail">${step.detail}</div>
        <div class="step-action">Action · 對應功能：<b>${step.action}</b></div>
        <div id="cal-live" class="live-val">—</div>
        <div id="cal-status" class="status-line">Press <span class="key-hint">Space</span> when ready · 準備好後按 Space</div>
        <div style="margin-top:16px">
          <button class="btn btn-skip" id="btn-skip-step">Skip this step · 跳過</button>
        </div>
      </div>
    `;
    document.getElementById("btn-skip-step").addEventListener("click", () => showCalibStep(idx + 1));
    calibRecording = false;
    calibData = [];

    // Gaze calibration: show a dot at the correct position
    // - "card" (center) uses GREEN  → represents the Tinder card location
    // - "left" / "right" use RED    → calibration extremes
    const oldDot = document.getElementById("fc-gaze-dot");
    if (oldDot) oldDot.remove();
    if (step.dotPosition) {
      const dot = document.createElement("div");
      dot.id = "fc-gaze-dot";
      const color = step.dotPosition === "card" ? "green" : "red";
      dot.className = `${step.dotPosition} ${color}`;
      document.body.appendChild(dot);
    }

    // Show live values
    if (calibLiveInterval) clearInterval(calibLiveInterval);
    calibLiveInterval = setInterval(() => updateCalibLive(step), 80);
  }

  function updateCalibLive(step) {
    const el = document.getElementById("cal-live");
    if (!el || !latestData) return;
    const head = latestData.head || {};
    const bs = head.blendshapes || {};
    let display = "—";

    switch (step.measure) {
      case "range": {
        const val = step.axis === "pitch" ? (head.pitch || 0) : (head.yaw || 0);
        display = `${val.toFixed(1)}°`;
        break;
      }
      case "gaze_x": {
        const gx = head.gaze_x;
        display = gx != null ? `gaze_x = ${gx.toFixed(4)}` : "gaze_x = —";
        break;
      }
      case "tongue_or_jaw": {
        const tongue = bs.tongueOut != null ? bs.tongueOut.toFixed(2) : "?";
        const jaw = bs.jawOpen != null ? bs.jawOpen.toFixed(2) : "?";
        const mr = (head.mouth_ratio || 0).toFixed(3);
        display = `T:${tongue} J:${jaw} M:${mr}`;
        break;
      }
      case "mouth_close": {
        const mc = bs.mouthClose != null ? bs.mouthClose.toFixed(2) : "?";
        const mr = (head.mouth_ratio || 0).toFixed(3);
        display = `Close:${mc} Ratio:${mr}`;
        break;
      }
    }

    if (calibRecording) {
      const elapsed = Date.now() - calibData[0]?.time || 0;
      const remaining = Math.max(0, (CALIB_RECORD_MS - elapsed) / 1000);
      el.innerHTML = `<span style="color:#2ee86e">${display}</span>`;
      const statusEl = document.getElementById("cal-status");
      if (statusEl) {
        statusEl.innerHTML = `<span class="recording-badge">⏺ Recording ${remaining.toFixed(1)}s · 錄製中</span>`;
      }
    } else {
      el.textContent = display;
    }
  }

  function startCalibRecording() {
    if (calibRecording || phase !== "calibrating") return;
    calibRecording = true;
    calibData = [];
    setTimeout(() => finishCalibRecording(), CALIB_RECORD_MS);
  }

  function finishCalibRecording() {
    calibRecording = false;
    const step = CALIB_STEPS[calibStep];
    if (!step || calibData.length < 5) {
      showCalibStep(calibStep + 1);
      return;
    }

    // Analyze
    const result = analyzeCalibData(step, calibData);
    calibResults[step.id] = result;

    // Brief result display then next
    const el = document.getElementById("cal-status");
    if (el) {
      el.innerHTML = `<span style="color:#2ee86e">✅ Captured · 錄到：${result.display}</span>`;
    }
    setTimeout(() => showCalibStep(calibStep + 1), 1200);
  }

  function analyzeCalibData(step, data) {
    switch (step.measure) {
      case "range": {
        const vals = data.map(d => step.axis === "pitch" ? d.pitch : d.yaw);
        const posMax = Math.max(0, ...vals);   // largest positive (0 if none)
        const negMin = Math.min(0, ...vals);   // most negative (0 if none)
        const range = posMax - negMin;
        const maxAbs = Math.max(Math.abs(posMax), Math.abs(negMin));
        return {
          range, maxAbs, posMax, negMin,
          display: `+${posMax.toFixed(1)}° / ${negMin.toFixed(1)}° (range=${range.toFixed(1)}°)`,
        };
      }
      case "gaze_x": {
        const vals = data.map(d => d.gaze_x).filter(v => v != null);
        if (!vals.length) return { display: "no gaze data — backend missing gaze_x" };
        // Trim 10% on each end (outliers during eye saccades / blinks)
        vals.sort((a, b) => a - b);
        const trim = Math.floor(vals.length * 0.1);
        const kept = vals.slice(trim, vals.length - trim);
        const mean = kept.reduce((a, b) => a + b, 0) / kept.length;
        const min = kept[0], max = kept[kept.length - 1];
        return {
          mean, min, max, count: kept.length,
          display: `gaze_x mean=${mean.toFixed(4)}  range=[${min.toFixed(4)}..${max.toFixed(4)}]`,
        };
      }
      case "tongue_or_jaw": {
        const tongues = data.map(d => d.tongueOut).filter(v => v != null);
        const jaws = data.map(d => d.jawOpen).filter(v => v != null);
        const mrs = data.map(d => d.mouth_ratio).filter(v => v != null);
        const maxTongue = tongues.length ? Math.max(...tongues) : 0;
        const maxJaw = jaws.length ? Math.max(...jaws) : 0;
        const maxMr = mrs.length ? Math.max(...mrs) : 0;
        return { maxTongue, maxJaw, maxMr, display: `tongue=${maxTongue.toFixed(2)} jaw=${maxJaw.toFixed(2)} mouth=${maxMr.toFixed(3)}` };
      }
      case "mouth_close": {
        const closes = data.map(d => d.mouthClose).filter(v => v != null);
        const mrs = data.map(d => d.mouth_ratio).filter(v => v != null);
        const avgClose = closes.length ? closes.reduce((a,b)=>a+b,0)/closes.length : 0;
        const avgMr = mrs.length ? mrs.reduce((a,b)=>a+b,0)/mrs.length : 0;
        return { avgClose, avgMr, display: `close=${avgClose.toFixed(2)} ratio=${avgMr.toFixed(3)}` };
      }
    }
    return { display: "?" };
  }

  function finishCalibration(skipped) {
    if (calibLiveInterval) clearInterval(calibLiveInterval);
    const dot = document.getElementById("fc-gaze-dot");
    if (dot) dot.remove();

    if (!skipped) {
      // Range-based thresholds: 50% of the user's measured total swing.
      // Forgiving for unidirectional nods/shakes.
      const RATIO = 0.5;
      const nod = calibResults.nod;
      if (nod) {
        const totalRange = (nod.posMax || 0) - (nod.negMin || 0);
        T.nodRange = Math.max(8, Math.min(40, totalRange * RATIO));  // [8°, 40°]
        T.nodPos = nod.posMax || T.nodPos;     // for HUD only
        T.nodNeg = nod.negMin || T.nodNeg;
      }
      const shake = calibResults.shake;
      if (shake) {
        const totalRange = (shake.posMax || 0) - (shake.negMin || 0);
        T.shakeRange = Math.max(10, Math.min(60, totalRange * RATIO));  // [10°, 60°]
        T.shakePos = shake.posMax || T.shakePos;
        T.shakeNeg = shake.negMin || T.shakeNeg;
      }
      // Gaze anchors (week6-style iris offset)
      const gc = calibResults.gaze_center;
      const gl = calibResults.gaze_left;
      const gr = calibResults.gaze_right;
      if (gc && gc.mean != null) T.gazeCenterX = gc.mean;
      if (gl && gl.mean != null) T.gazeLeftX  = gl.mean;
      if (gr && gr.mean != null) T.gazeRightX = gr.mean;
      const tongue = calibResults.tongue;
      if (tongue) {
        const best = Math.max(tongue.maxTongue, tongue.maxJaw, tongue.maxMr * 3);
        T.tongueOpen = Math.max(0.3, best * 0.6);
      }
      const mc = calibResults.mouth_close;
      if (mc) {
        T.mouthClosedMax = mc.avgMr > 0 ? mc.avgMr * 1.5 : 0.02;
      }
    }

    // Show summary
    overlayEl.innerHTML = `
      <div class="cal-box">
        <h1>✅ Calibration Complete · 校準完成！</h1>
        <div class="subtitle">${skipped ? "Using default values · 使用預設值" : "Thresholds set from your motion · 已根據你的動作設定門檻"}</div>
        <div style="text-align:left;margin:16px 0;font-size:12px;color:#aaa;line-height:2">
          <div>Nod (Like) · 點頭：pitch swing ≥ ${T.nodRange.toFixed(1)}° within ${(GESTURE_WINDOW/1000).toFixed(1)}s</div>
          <div>Shake (Nope) · 搖頭：yaw swing ≥ ${T.shakeRange.toFixed(1)}° within ${(GESTURE_WINDOW/1000).toFixed(1)}s</div>
          <div>Gaze Center · 看卡片：gaze_x ≈ ${T.gazeCenterX.toFixed(4)}</div>
          <div>Gaze Left · 看左：gaze_x ≈ ${T.gazeLeftX.toFixed(4)}</div>
          <div>Gaze Right · 看右：gaze_x ≈ ${T.gazeRightX.toFixed(4)}</div>
          <div>Mouth open · 張嘴/舌頭：≥ ${T.tongueOpen.toFixed(2)}</div>
          <div>Mouth closed · 閉嘴 ratio：≤ ${T.mouthClosedMax.toFixed(3)}</div>
        </div>
        <div style="margin:16px 0;color:#888;font-size:12px">
          <span class="key-hint">P</span> Pause &nbsp;
          <span class="key-hint">R</span> Recalibrate &nbsp;
          <span class="key-hint">C</span> Cursor &nbsp;
          <span class="key-hint">G</span> Gesture &nbsp;
          <span class="key-hint">A</span> Auto Mode
        </div>
        <button class="btn btn-primary" id="btn-go">Start! · 開始使用</button>
      </div>
    `;
    document.getElementById("btn-go").addEventListener("click", () => {
      overlayEl.remove();
      overlayEl = null;

      // Reset ALL state before entering active mode
      clearGestureHistory();
      const now = Date.now();
      activeStartTime = now;          // grace period starts now
      lastActionTime = 0;
      lastPhotoTime = 0;
      lastScrollTime = 0;
      mouthClosedSince = 0;
      tongueActive = false;
      profileOpen = false;
      clearGazeState();

      phase = "active";
      buildHUD();
      logAction(`Face Controller activated (detection in ${(GRACE_PERIOD_MS/1000).toFixed(0)}s)`);
    });
  }

  // Collect data during calibration recording
  function collectCalibData(data) {
    if (!calibRecording) return;
    const head = data.head || {};
    const bs = head.blendshapes || {};
    calibData.push({
      time: Date.now(),
      yaw: head.yaw || 0,
      pitch: head.pitch || 0,
      roll: head.roll || 0,
      gaze_x: head.gaze_x,
      gaze_y: head.gaze_y,
      tongueOut: bs.tongueOut,
      jawOpen: bs.jawOpen,
      mouthClose: bs.mouthClose,
      mouth_ratio: head.mouth_ratio || 0,
    });
  }

  // ══════════════════════════════════════════════════════════════
  //  HUD (active mode)
  // ══════════════════════════════════════════════════════════════
  const EMO_COLORS = {
    Joy:"#FFD700", Amusement:"#FFA500", Excitement:"#FF6347", Interest:"#87CEEB",
    Surprise:"#17c0eb", Admiration:"#FF69B4", Calmness:"#90EE90", Sadness:"#6495ED",
    Disgust:"#9ACD32", Anger:"#FF4458", Fear:"#8B008B", Boredom:"#808080",
  };
  function getEmoColor(name) {
    for (const [k,v] of Object.entries(EMO_COLORS)) { if (name.toLowerCase().includes(k.toLowerCase())) return v; }
    return "#ff6b6b";
  }

  function buildHUD() {
    const hud = document.createElement("div");
    hud.id = "face-hud";
    hud.innerHTML = `
      <div id="face-hud-dragbar"><span class="drag-dots">≡≡≡ drag ≡≡≡</span></div>
      <h3>🎭 Face Controller <span id="fc-pause-badge" style="font-size:10px;color:#2ee86e">ACTIVE</span></h3>
      <div class="hud-row">
        <span class="hud-label"><span id="fc-dot" class="status-dot off"></span>Backend</span>
        <span id="fc-conn" class="hud-value" style="color:#ff4458">—</span>
      </div>
      <hr class="hud-divider">
      <div id="head-direction" style="font-size:18px">·</div>
      <div class="hud-row"><span class="hud-label">Yaw (Shake)</span><span id="h-yaw" class="hud-value">0</span></div>
      <div class="hud-row"><span class="hud-label">Pitch (Nod)</span><span id="h-pitch" class="hud-value">0</span></div>
      <div class="hud-row"><span class="hud-label" style="color:#ff4458">Shake range</span><span id="h-shake-pct" class="hud-value" style="color:#ff4458">0</span></div>
      <div class="hud-row"><span class="hud-label" style="color:#2ee86e">Nod range</span><span id="h-nod-pct" class="hud-value" style="color:#2ee86e">0</span></div>
      <hr class="hud-divider">
      <div id="fc-gestures" style="text-align:center;min-height:20px"></div>
      <hr class="hud-divider">
      <div class="hud-row"><span class="hud-label">👀 Gaze X</span><span id="h-gaze" class="hud-value">—</span></div>
      <div class="hud-row"><span class="hud-label">Gaze state</span><span id="h-gaze-state" class="hud-value">center</span></div>
      <div class="hud-row"><span class="hud-label">👅 Tongue/Jaw</span><span id="h-tongue" class="hud-value">—</span></div>
      <div class="hud-row"><span class="hud-label">👄 Mouth</span><span id="h-mouth" class="hud-value">—</span></div>
      <hr class="hud-divider">
      <div id="auto-mode-panel" style="margin:4px 0;padding:6px;background:rgba(255,255,255,0.05);border-radius:6px">
        <div class="hud-row">
          <span class="hud-label">🤖 Auto Mode</span>
          <span id="h-auto-status" class="hud-value" style="color:#888">OFF</span>
        </div>
        <div class="hud-row">
          <span class="hud-label">Training</span>
          <span id="h-auto-progress" class="hud-value" style="color:#aaa">0/10</span>
        </div>
        <div id="h-auto-prediction" style="text-align:center;font-size:11px;color:#888;margin-top:2px"></div>
      </div>
      <hr class="hud-divider">
      <div id="emotion-bars"></div>
      <div id="action-log"></div>
    `;
    document.body.appendChild(hud);

    // Drag
    const dragbar = document.getElementById("face-hud-dragbar");
    let dragging = false, dx = 0, dy = 0;
    dragbar.addEventListener("mousedown", e => {
      dragging = true;
      const r = hud.getBoundingClientRect();
      dx = e.clientX - r.left; dy = e.clientY - r.top;
      e.preventDefault(); e.stopPropagation();
    });
    document.addEventListener("mousemove", e => {
      if (!dragging) return;
      e.preventDefault();
      hud.style.left = Math.max(0, Math.min(window.innerWidth - hud.offsetWidth, e.clientX - dx)) + "px";
      hud.style.top = Math.max(0, Math.min(window.innerHeight - 40, e.clientY - dy)) + "px";
      hud.style.right = "auto";
    });
    document.addEventListener("mouseup", () => { dragging = false; });
  }

  function updateHUD(data) {
    if (!data || phase !== "active") return;
    const head = data.head || {};
    const emotions = data.emotions || [];

    // Connection
    const dot = document.getElementById("fc-dot");
    const conn = document.getElementById("fc-conn");
    if (dot) dot.className = "status-dot on";
    if (conn) { conn.textContent = "Connected"; conn.style.color = "#2ee86e"; }

    // Head values
    const setVal = (id, v) => { const el = document.getElementById(id); if (el) el.textContent = v; };
    setVal("h-yaw", `${(head.yaw||0).toFixed(1)}°`);
    setVal("h-pitch", `${(head.pitch||0).toFixed(1)}°`);

    // Show detection progress: percentage of required range
    const yr = lastGestureDebug.yawRange || 0;
    const pr = lastGestureDebug.pitchRange || 0;
    const shakePct = Math.min(100, Math.round(yr / T.shakeRange * 100));
    const nodPct   = Math.min(100, Math.round(pr / T.nodRange * 100));
    setVal("h-shake-pct", `${yr.toFixed(1)}° / ${T.shakeRange.toFixed(0)}° (${shakePct}%)`);
    setVal("h-nod-pct",   `${pr.toFixed(1)}° / ${T.nodRange.toFixed(0)}° (${nodPct}%)`);

    // Gaze / mouth
    setVal("h-gaze", head.gaze_x != null ? head.gaze_x.toFixed(4) : "—");
    const now = Date.now();
    let gazeLabel = gazeState;
    let gazeColor = "#888";
    if (now < gazeLockUntil) {
      const remain = ((gazeLockUntil - now) / 1000).toFixed(1);
      gazeLabel = `🔒 lock ${remain}s`;
      gazeColor = "#ff4458";
    } else if (gazeDwellStart > 0) {
      const held = now - gazeDwellStart;
      const pct = Math.min(100, Math.round(held / GAZE_DWELL_MS * 100));
      gazeLabel = `${gazeState} ${pct}%`;
      gazeColor = gazeState === "left" ? "#17c0eb" : "#FFD700";
    } else if (gazeState !== "center") {
      gazeColor = gazeState === "left" ? "#17c0eb" : "#FFD700";
    }
    setVal("h-gaze-state", gazeLabel);
    const gazeStateEl = document.getElementById("h-gaze-state");
    if (gazeStateEl) gazeStateEl.style.color = gazeColor;
    const tongueScore = getTongueScore(data);
    setVal("h-tongue", tongueScore.toFixed(2));
    setVal("h-mouth", (head.mouth_ratio || 0).toFixed(3));

    // Tongue indicator
    const tongueEl = document.getElementById("h-tongue");
    if (tongueEl) tongueEl.style.color = tongueScore > T.tongueOpen ? "#FFD700" : "#aaa";

    // Direction indicator — based on REAL detection progress, not raw pitch.
    // Shows "READY" when range is close to triggering threshold.
    const dirEl = document.getElementById("head-direction");
    if (dirEl) {
      if (nodPct >= 100) {
        dirEl.textContent = "🔽 NOD READY";
        dirEl.style.color = "#2ee86e";
      } else if (shakePct >= 100) {
        dirEl.textContent = "↔ SHAKE READY";
        dirEl.style.color = "#ff4458";
      } else if (nodPct >= 70) {
        dirEl.textContent = `🔽 nod ${nodPct}%`;
        dirEl.style.color = "#9eff9e";
      } else if (shakePct >= 70) {
        dirEl.textContent = `↔ shake ${shakePct}%`;
        dirEl.style.color = "#ff9eaa";
      } else {
        dirEl.textContent = "·";
        dirEl.style.color = "#666";
      }
    }

    // Emotions
    const barsEl = document.getElementById("emotion-bars");
    if (barsEl && emotions.length > 0) {
      barsEl.innerHTML = emotions.slice(0, 4).map(e => {
        const pct = Math.round(e.score * 100);
        return `<div class="emo-bar-container"><div class="emo-bar-label"><span>${e.name}</span><span>${pct}%</span></div><div class="emo-bar-track"><div class="emo-bar-fill" style="width:${pct}%;background:${getEmoColor(e.name)}"></div></div></div>`;
      }).join("");
    }

    // Pause badge
    const badge = document.getElementById("fc-pause-badge");
    if (badge) {
      const mode = paused ? "PAUSED" : controlMode === MODE_CURSOR ? "CURSOR" : emotionAutoEnabled ? "AUTO" : "GESTURE";
      const color = paused ? "#ff4458" : controlMode === MODE_CURSOR ? "#17c0eb" : emotionAutoEnabled ? "#FFD700" : "#2ee86e";
      badge.textContent = mode;
      badge.style.color = color;
    }
    const hud = document.getElementById("face-hud");
    if (hud) hud.className = paused ? "paused" : "";

    // Auto mode panel
    const autoStatus = document.getElementById("h-auto-status");
    const autoProgress = document.getElementById("h-auto-progress");
    if (autoStatus) {
      if (emotionAutoEnabled) {
        autoStatus.textContent = "ON";
        autoStatus.style.color = "#FFD700";
      } else if (emotionCalibrated) {
        autoStatus.textContent = "OFF (press A)";
        autoStatus.style.color = "#888";
      } else {
        autoStatus.textContent = "Training...";
        autoStatus.style.color = "#aaa";
      }
    }
    if (autoProgress) {
      const total = likeSamples.length + nopeSamples.length;
      autoProgress.textContent = `${likeSamples.length}L + ${nopeSamples.length}N = ${total}/${EMOTION_CALIBRATION_COUNT}`;
      autoProgress.style.color = emotionCalibrated ? "#2ee86e" : "#aaa";
    }
  }

  function updateAutoHUD(result) {
    const el = document.getElementById("h-auto-prediction");
    if (!el) return;
    if (!result || !result.action) {
      el.textContent = "observing...";
      el.style.color = "#888";
    } else {
      const conf = Math.round(result.confidence * 100);
      const color = result.action === "like" ? "#2ee86e" : "#ff4458";
      const label = result.action === "like" ? "LIKE" : "NOPE";
      el.innerHTML = `Predict: <b style="color:${color}">${label}</b> (${conf}%)`;
    }
  }

  function updateButtonHighlight(action) {
    if (action == null) return;   // null means "no change", don't clear active glow
    document.querySelectorAll(".fc-glow-nope,.fc-glow-like").forEach(el => {
      el.classList.remove("fc-glow-nope", "fc-glow-like");
    });
    let btn = null;
    if (action === "like")  btn = findGamepadButton("喜歡") || findGamepadButton("Like");
    else if (action === "nope") btn = findGamepadButton("不") || findGamepadButton("Nope");
    if (btn) {
      const cls = action === "like" ? "fc-glow-like" : "fc-glow-nope";
      btn.classList.add(cls);
      // Auto-clear after animation so next gesture starts clean
      setTimeout(() => btn.classList.remove(cls), 600);
    }
  }

  // ══════════════════════════════════════════════════════════════
  //  ACTION LOG
  // ══════════════════════════════════════════════════════════════
  function logAction(msg) {
    const log = document.getElementById("action-log");
    if (!log) return;
    const t = new Date().toLocaleTimeString();
    const entry = document.createElement("div");
    entry.textContent = `[${t}] ${msg}`;
    log.prepend(entry);
    while (log.children.length > 8) log.removeChild(log.lastChild);

    // Also show gesture indicator
    const gi = document.getElementById("fc-gestures");
    if (gi) {
      gi.innerHTML = `<span class="gesture-indicator" style="background:rgba(255,255,255,0.15)">${msg}</span>`;
      setTimeout(() => { if (gi) gi.innerHTML = ""; }, 2000);
    }
  }

  // ══════════════════════════════════════════════════════════════
  //  MAIN DECISION ENGINE
  // ══════════════════════════════════════════════════════════════
  function processData(data) {
    latestData = data;

    // Calibration phase: collect data only
    if (phase === "calibrating") {
      collectCalibData(data);
      const connEl = document.getElementById("cal-connection");
      if (connEl && backendConnected) {
        connEl.innerHTML = '<span style="color:#2ee86e">✅ Backend connected · 後端已連線</span>';
      }
      return;
    }

    if (phase !== "active") return;

    updateHUD(data);

    const now = Date.now();

    // ── GLOBAL GRACE PERIOD: block ALL actions after activation ──
    if (now - activeStartTime < GRACE_PERIOD_MS) {
      // Still in grace period — only update HUD, no actions
      return;
    }

    if (paused) {
      clearGestureHistory();   // prevent stale buffer triggering on resume
      return;
    }

    // ── Cursor mode: handle separately ──
    if (controlMode === MODE_CURSOR) {
      processCursorMode(data);
      return;
    }

    const head = data.head || {};

    // ── 1. Mouth close → dismiss profile (only when profile is open) ──
    if (profileOpen) {
      const closed = isMouthClosedNow(data);
      if (closed) {
        if (mouthClosedSince === 0) mouthClosedSince = now;
        if (now - mouthClosedSince >= MOUTH_CLOSE_MS) {
          closeProfile();
          profileOpen = false;
          tongueActive = false;
          mouthClosedSince = 0;
          lastActionTime = now;  // cooldown after closing
          logAction(`🤐 Profile closed (mouth ${(MOUTH_CLOSE_MS/1000).toFixed(1)}s)`);
          return;
        }
      } else {
        mouthClosedSince = 0;
      }

      // ── 2a. Tongue still out while profile open → scroll ──
      const tongueScore = getTongueScore(data);
      if (tongueScore > T.tongueOpen && (now - lastScrollTime) > SCROLL_INTERVAL_MS) {
        scrollProfile();
        lastScrollTime = now;
      }

      // Profile is open — don't process any other gestures
      return;
    }

    // ── Profile is NOT open below this point ──
    mouthClosedSince = 0;  // reset when profile not open

    // ── 2b. Tongue / jaw → open profile ──
    const tongueScore = getTongueScore(data);
    if (tongueScore > T.tongueOpen && (now - lastActionTime) > ACTION_COOLDOWN_MS) {
      if (!tongueActive) {
        tongueActive = true;
        profileOpen = true;
        openProfile();
        lastActionTime = now;
        lastScrollTime = now;
        logAction("👅 Profile opened");
        return;
      }
    } else {
      tongueActive = false;
    }

    // ── 3. Gaze detection → photo navigation ──
    const gaze = updateGaze(data);
    if (gaze.lookLeft && (now - lastPhotoTime) > PHOTO_COOLDOWN_MS) {
      // Click left side of photo card → previous photo
      const card = document.querySelector('section.tappable-view') || document.querySelector('.tappable-view');
      if (card) {
        const r = card.getBoundingClientRect();
        const x = r.left + r.width * 0.15;
        const y = r.top + r.height * 0.35;
        const el = document.elementFromPoint(x, y);
        if (el) {
          const opts = { bubbles: true, cancelable: true, clientX: x, clientY: y, button: 0 };
          el.dispatchEvent(new PointerEvent("pointerdown", opts));
          el.dispatchEvent(new MouseEvent("mousedown", opts));
          el.dispatchEvent(new PointerEvent("pointerup", opts));
          el.dispatchEvent(new MouseEvent("mouseup", opts));
          el.dispatchEvent(new MouseEvent("click", opts));
          lastPhotoTime = now;
          logAction("👈 Prev photo (look left)");
        }
      }
    }
    if (gaze.lookRight && (now - lastPhotoTime) > PHOTO_COOLDOWN_MS) {
      nextPhoto();  // Space key → next photo
      lastPhotoTime = now;
      logAction("👉 Next photo (look right)");
    }

    // ── 4. Nod / Shake → like / nope (also trains emotion model) ──
    if ((now - lastActionTime) < ACTION_COOLDOWN_MS) return;

    const gesture = detectGesture(data);
    const allEmo = data.all_emotions || {};

    if (gesture.isShake) {
      updateButtonHighlight("nope");
      clickNope();
      recordEmotionSample("nope", allEmo);
      const total = likeSamples.length + nopeSamples.length;
      logAction(`↔️ NOPE (shake) [${nopeSamples.length}N/${total}]`);
      lastActionTime = now;
      clearGestureHistory();
      return;
    }
    if (gesture.isNod) {
      updateButtonHighlight("like");
      clickLike();
      recordEmotionSample("like", allEmo);
      const total = likeSamples.length + nopeSamples.length;
      logAction(`🔽 LIKE (nod) [${likeSamples.length}L/${total}]`);
      lastActionTime = now;
      clearGestureHistory();
      return;
    }

    // ── 5. Emotion Auto Mode (wait AUTO_OBSERVE_MS after last action to observe new card) ──
    // Always update prediction HUD if model is calibrated, even when Auto Mode is OFF
    if (emotionCalibrated && Object.keys(allEmo).length > 0) {
      updateAutoHUD(classifyEmotion(allEmo));
    }
    if (emotionAutoEnabled && emotionCalibrated && Object.keys(allEmo).length > 0) {
      const result = classifyEmotion(allEmo);
      // Debug log
      if (!processData._lastAutoLog || now - processData._lastAutoLog > 1000) {
        processData._lastAutoLog = now;
        const elapsed = ((now - lastActionTime) / 1000).toFixed(1);
        console.log(`[FC AUTO] elapsed=${elapsed}s diff=${result.diff?.toFixed(4)} conf=${(result.confidence*100).toFixed(0)}% action=${result.action} | like=${result.likeSim?.toFixed(4)} nope=${result.nopeSim?.toFixed(4)}`);
      }
      if ((now - lastActionTime) < AUTO_OBSERVE_MS) return;  // still observing new card
      if (result.action === "like") {
        updateButtonHighlight("like");
        clickLike();
        // Reinforcement: feed back into model
        likeSamples.push(result.vec);
        likeProfile = meanVector(likeSamples);
        logAction(`🤖 Auto LIKE (${Math.round(result.confidence * 100)}%)`);
        lastActionTime = now;
        return;
      } else if (result.action === "nope") {
        updateButtonHighlight("nope");
        clickNope();
        nopeSamples.push(result.vec);
        nopeProfile = meanVector(nopeSamples);
        logAction(`🤖 Auto NOPE (${Math.round(result.confidence * 100)}%)`);
        lastActionTime = now;
        return;
      }
    }

  }

  // ══════════════════════════════════════════════════════════════
  //  KEYBOARD CONTROLS
  // ══════════════════════════════════════════════════════════════
  function installKeyboard() {
    document.addEventListener("keydown", (e) => {
      // Don't trigger when typing
      const tag = e.target?.tagName?.toLowerCase();
      if (tag === "input" || tag === "textarea" || e.target?.isContentEditable) return;
      if (e.repeat) return;

      if (e.code === "Space" && phase === "calibrating") {
        e.preventDefault();
        startCalibRecording();
        return;
      }
      if (e.code === "KeyP" && phase === "active") {
        e.preventDefault();
        paused = !paused;
        logAction(paused ? "⏸ Paused" : "▶️ Resumed");
        return;
      }
      if (e.code === "KeyC" && phase === "active") {
        e.preventDefault();
        if (controlMode !== MODE_CURSOR) enterCursorMode();
        return;
      }
      if (e.code === "KeyG" && phase === "active") {
        e.preventDefault();
        if (controlMode !== MODE_GESTURE) exitCursorMode();
        return;
      }
      if (e.code === "KeyA" && phase === "active") {
        e.preventDefault();
        if (!emotionCalibrated) {
          const total = likeSamples.length + nopeSamples.length;
          logAction(`Emotion model not ready (${total}/${EMOTION_CALIBRATION_COUNT}, swipe manually first)`);
          return;
        }
        emotionAutoEnabled = !emotionAutoEnabled;
        logAction(emotionAutoEnabled ? "🤖 Auto mode ON" : "🤖 Auto mode OFF");
        return;
      }
      if (e.code === "KeyR" && phase === "active") {
        e.preventDefault();
        const hud = document.getElementById("face-hud");
        if (hud) hud.remove();
        phase = "waiting";
        paused = false;
        profileOpen = false;
        tongueActive = false;
        showCalibrationOverlay();
        return;
      }
    });
  }

  // ══════════════════════════════════════════════════════════════
  //  HTTP POLLING
  // ══════════════════════════════════════════════════════════════
  function startPolling() {
    function poll() {
      GM_xmlhttpRequest({
        method: "GET",
        url: POLL_URL,
        timeout: 2000,
        onload(resp) {
          if (resp.status === 200) {
            if (!backendConnected) {
              backendConnected = true;
              console.log("[FaceCtrl] Backend connected");
            }
            try { processData(JSON.parse(resp.responseText)); }
            catch (e) { console.error("[FaceCtrl] Parse error:", e); }
          }
          setTimeout(poll, POLL_INTERVAL);
        },
        onerror() {
          if (backendConnected) {
            backendConnected = false;
            const dot = document.getElementById("fc-dot");
            const conn = document.getElementById("fc-conn");
            if (dot) dot.className = "status-dot off";
            if (conn) { conn.textContent = "Disconnected"; conn.style.color = "#ff4458"; }
          }
          setTimeout(poll, RECONNECT_DELAY);
        },
        ontimeout() {
          setTimeout(poll, RECONNECT_DELAY);
        },
      });
    }
    poll();
  }

  // ══════════════════════════════════════════════════════════════
  //  INIT
  // ══════════════════════════════════════════════════════════════
  function init() {
    console.log("[FaceCtrl] Tinder Face Controller v3.4 loaded");
    setTimeout(() => {
      injectStyles();
      installKeyboard();
      startPolling();
      showCalibrationOverlay();
    }, 2000);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
