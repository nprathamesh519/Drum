import { WebDrumAudioEngine } from "./audioEngine.js";
import {
  CYMBAL_IDS,
  DrumZoneManager,
  HandKinematicsTracker,
  WebStrikeDetector,
  ZONE_ACCENTS,
  loadSavedSettings,
  saveSettingsToLocalStorage,
} from "./drumEngine.js";

const MEDIAPIPE_BUNDLE_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";
const MEDIAPIPE_WASM_ROOT =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];

const KIT_STRIP_ORDER = [
  { id: "crash_cymbal", name: "Crash Cymbal", midi: 49, kind: "cymbal" },
  { id: "hi_hat", name: "Hi-Hat", midi: 42, kind: "cymbal" },
  { id: "high_tom", name: "High Tom", midi: 50, kind: "drum" },
  { id: "low_tom", name: "Floor Tom", midi: 43, kind: "drum" },
  { id: "snare", name: "Snare", midi: 38, kind: "drum" },
  { id: "kick", name: "Kick", midi: 36, kind: "kick" },
  { id: "ride_cymbal", name: "Ride Cymbal", midi: 51, kind: "cymbal" },
];

class GestureDrumWebApp {
  constructor() {
    this.audio = new WebDrumAudioEngine("./assets/samples", 1.35);
    this.zoneMapper = null;
    this.kinematics = new HandKinematicsTracker(0.55, 0.004, 0.08);
    this.strikeDetector = null;
    this.handLandmarker = null;
    this.settings = loadSavedSettings();

    this.videoReady = false;
    this.cameraError = "";
    this.editMode = false;
    this.dragZoneId = null;
    this.dragOrigPos = null;
    this.swapTargetId = null;
    this.padFlashUntil = new Map();
    this.recentHits = [];
    this.lastHitFlashUntil = 0;
    this.smoothedFps = 0;
    this.lastFrameTime = performance.now();
    this.stageGeom = { ox: 0, oy: 0, nw: 1280, nh: 720 };

    this._cacheDom();
    this._bindEvents();
  }

  _cacheDom() {
    this.dom = {
      video: document.getElementById("webcamVideo"),
      canvas: document.getElementById("stageCanvas"),
      overallLed: document.getElementById("overallLed"),
      overallStatus: document.getElementById("overallStatus"),
      cameraLed: document.getElementById("cameraLed"),
      cameraStatus: document.getElementById("cameraStatus"),
      audioLed: document.getElementById("audioLed"),
      audioStatus: document.getElementById("audioStatus"),
      stageBanner: document.getElementById("stageBanner"),
      stageBannerText: document.getElementById("stageBannerText"),
      retryCameraBtn: document.getElementById("retryCameraBtn"),
      editPadsBtn: document.getElementById("editPadsBtn"),
      layoutToolbar: document.getElementById("layoutToolbar"),
      layoutHint: document.getElementById("layoutHint"),
      presetRightBtn: document.getElementById("presetRightBtn"),
      presetLeftBtn: document.getElementById("presetLeftBtn"),
      presetCustomBtn: document.getElementById("presetCustomBtn"),
      flipLayoutBtn: document.getElementById("flipLayoutBtn"),
      saveLayoutBtn: document.getElementById("saveLayoutBtn"),
      exportJsonBtn: document.getElementById("exportJsonBtn"),
      doneLayoutBtn: document.getElementById("doneLayoutBtn"),
      kitPadsGrid: document.getElementById("kitPadsGrid"),
      leftHandBadge: document.getElementById("leftHandBadge"),
      rightHandBadge: document.getElementById("rightHandBadge"),
      activityBadge: document.getElementById("activityBadge"),
      fbHandText: document.getElementById("fbHandText"),
      fbActionText: document.getElementById("fbActionText"),
      fbStatusText: document.getElementById("fbStatusText"),
      fbTriggered: document.getElementById("fbTriggered"),
      fbLast: document.getElementById("fbLast"),
      fbConf: document.getElementById("fbConf"),
      fbVel: document.getElementById("fbVel"),
      confMeter: document.getElementById("confMeter"),
      velMeter: document.getElementById("velMeter"),
      recentList: document.getElementById("recentList"),
      volumeSlider: document.getElementById("volumeSlider"),
      volumePct: document.getElementById("volumePct"),
      muteBtn: document.getElementById("muteBtn"),
      testSoundBtn: document.getElementById("testSoundBtn"),
      sampleStatusTxt: document.getElementById("sampleStatusTxt"),
      audioStateTxt: document.getElementById("audioStateTxt"),
      audioDevTxt: document.getElementById("audioDevTxt"),
      unlockAudioBtn: document.getElementById("unlockAudioBtn"),
      onboardingModal: document.getElementById("onboardingModal"),
      startPlayingBtn: document.getElementById("startPlayingBtn"),
      helpBtn: document.getElementById("helpBtn"),
      settingsBtn: document.getElementById("settingsBtn"),
      settingsModal: document.getElementById("settingsModal"),
      spdSlider: document.getElementById("spdSlider"),
      spdValLbl: document.getElementById("spdValLbl"),
      scaleSlider: document.getElementById("scaleSlider"),
      scaleValLbl: document.getElementById("scaleValLbl"),
      settingsMsg: document.getElementById("settingsMsg"),
      resetSettingsBtn: document.getElementById("resetSettingsBtn"),
      saveSettingsBtn: document.getElementById("saveSettingsBtn"),
      closeSettingsBtn: document.getElementById("closeSettingsBtn"),
    };
    this.ctx2d = this.dom.canvas.getContext("2d");
  }

  async init() {
    this._buildKitStrip();
    this._syncSettingsUi();

    const params = new URLSearchParams(window.location.search);
    if (params.get("view") === "dashboard") {
      this.dom.onboardingModal.classList.add("hidden");
    } else if (params.get("view") === "edit") {
      this.dom.onboardingModal.classList.add("hidden");
      this._setEditMode(true);
    }

    this.zoneMapper = await DrumZoneManager.loadDefault("./assets/config/drum_mapping.json");
    this.zoneMapper.zoneScale = this.settings.zoneScale;
    this.strikeDetector = new WebStrikeDetector(this.zoneMapper, {
      strikeSpeedThreshold: this.settings.strikeSpeedThreshold,
    });

    // Start rendering stage pads immediately; preload audio & MediaPipe in parallel.
    this._loop();
    this.audio.preloadSamples().then(() => this._refreshAudioUi());
    this._initHandLandmarker();
  }

  _buildKitStrip() {
    this.dom.kitPadsGrid.innerHTML = "";
    this.kitPadElems = new Map();
    for (const pad of KIT_STRIP_ORDER) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "kit-pad";
      btn.style.borderColor = ZONE_ACCENTS[pad.id];
      const svgShape =
        pad.kind === "cymbal"
          ? `<ellipse cx="21" cy="14" rx="18" ry="8" fill="#2A261F" stroke="${ZONE_ACCENTS[pad.id]}" stroke-width="2"/><ellipse cx="21" cy="14" rx="5" ry="2.4" fill="${ZONE_ACCENTS[pad.id]}"/>`
          : `<circle cx="21" cy="14" r="12" fill="#18233B" stroke="${ZONE_ACCENTS[pad.id]}" stroke-width="2"/><circle cx="21" cy="14" r="6" fill="none" stroke="${ZONE_ACCENTS[pad.id]}" stroke-width="1"/>`;
      btn.innerHTML = `<svg class="pad-icon" viewBox="0 0 42 28">${svgShape}</svg><span class="pad-name">${pad.name}</span>`;
      btn.addEventListener("click", async () => {
        await this.audio.ensureUnlocked();
        this._triggerPadHit(pad.midi, 108, pad.id, pad.name, "Studio Pad Click");
      });
      this.dom.kitPadsGrid.appendChild(btn);
      this.kitPadElems.set(pad.id, btn);
    }
  }

  _bindEvents() {
    // Unlock browser Web Audio on first click anywhere
    const unlockOnce = async () => {
      await this.audio.ensureUnlocked();
      this._refreshAudioUi();
    };
    window.addEventListener("pointerdown", unlockOnce, { once: true });

    this.dom.startPlayingBtn.addEventListener("click", async () => {
      this.dom.onboardingModal.classList.add("hidden");
      await this.audio.ensureUnlocked();
      this._refreshAudioUi();
      await this._startCamera();
    });

    this.dom.helpBtn.addEventListener("click", () => {
      this.dom.onboardingModal.classList.remove("hidden");
    });

    this.dom.retryCameraBtn.addEventListener("click", () => this._startCamera());

    // Audio controls
    this.dom.volumeSlider.addEventListener("input", (e) => {
      const pct = Number(e.target.value);
      this.dom.volumePct.textContent = `${pct}%`;
      this.audio.setVolume(pct / 100);
    });

    this.dom.muteBtn.addEventListener("click", async () => {
      await this.audio.ensureUnlocked();
      this.audio.setMuted(!this.audio.muted);
      this._refreshAudioUi();
    });

    this.dom.unlockAudioBtn.addEventListener("click", async () => {
      await this.audio.ensureUnlocked();
      this._refreshAudioUi();
    });

    this.dom.testSoundBtn.addEventListener("click", async () => {
      if (this.audio.muted) {
        this.audio.setMuted(false);
      }
      await this.audio.playTestSequence((midi, vel) => {
        const match = KIT_STRIP_ORDER.find((p) => p.midi === midi) || KIT_STRIP_ORDER[4];
        this._recordUiHit(match.id, match.name, vel, "Audio Test", 1.0, true);
      });
      this._refreshAudioUi();
    });

    // Settings controls
    this.dom.settingsBtn.addEventListener("click", () => {
      this._syncSettingsUi();
      this.dom.settingsMsg.textContent = "";
      this.dom.settingsModal.classList.remove("hidden");
    });
    this.dom.closeSettingsBtn.addEventListener("click", () => {
      this.dom.settingsModal.classList.add("hidden");
    });
    this.dom.spdSlider.addEventListener("input", (e) => {
      this.settings.strikeSpeedThreshold = Number(e.target.value);
      this.dom.spdValLbl.textContent = this.settings.strikeSpeedThreshold.toFixed(2);
      if (this.strikeDetector) {
        this.strikeDetector.strikeSpeedThreshold = this.settings.strikeSpeedThreshold;
      }
    });
    this.dom.scaleSlider.addEventListener("input", (e) => {
      this.settings.zoneScale = Number(e.target.value);
      this.dom.scaleValLbl.textContent = `${this.settings.zoneScale.toFixed(2)}x`;
      if (this.zoneMapper) {
        this.zoneMapper.zoneScale = this.settings.zoneScale;
      }
    });
    this.dom.saveSettingsBtn.addEventListener("click", () => {
      saveSettingsToLocalStorage(this.settings);
      this.dom.settingsMsg.textContent = "Saved preferences in browser storage.";
    });
    this.dom.resetSettingsBtn.addEventListener("click", () => {
      this.settings = { strikeSpeedThreshold: 0.27, zoneScale: 1.0 };
      this._syncSettingsUi();
      if (this.strikeDetector) {
        this.strikeDetector.strikeSpeedThreshold = 0.27;
      }
      if (this.zoneMapper) {
        this.zoneMapper.zoneScale = 1.0;
      }
      saveSettingsToLocalStorage(this.settings);
      this.dom.settingsMsg.textContent = "Restored default sensitivity and pad size.";
    });

    // Edit Pads layout toolbar
    this.dom.editPadsBtn.addEventListener("click", () => this._setEditMode(!this.editMode));
    this.dom.doneLayoutBtn.addEventListener("click", () => this._setEditMode(false));
    this.dom.presetRightBtn.addEventListener("click", () => this._applyPreset("right_handed"));
    this.dom.presetLeftBtn.addEventListener("click", () => this._applyPreset("left_handed"));
    this.dom.presetCustomBtn.addEventListener("click", () => this._applyPreset("custom"));
    this.dom.flipLayoutBtn.addEventListener("click", () => {
      if (!this.zoneMapper) return;
      this.zoneMapper.flipHorizontal();
      this.dom.layoutHint.textContent = "Flipped left/right positions — click Save Layout";
      this.dom.layoutHint.style.color = "#FFC857";
    });
    this.dom.saveLayoutBtn.addEventListener("click", () => {
      if (!this.zoneMapper) return;
      this.zoneMapper.saveToLocalStorage();
      this.dom.layoutHint.textContent = "Saved layout to browser storage (Export JSON for drum_mapping.json)";
      this.dom.layoutHint.style.color = "#2EE59D";
    });
    this.dom.exportJsonBtn.addEventListener("click", () => this._downloadLayoutJson());

    // Canvas drag-to-move and swap
    this.dom.canvas.addEventListener("pointerdown", (e) => this._onCanvasPointerDown(e));
    this.dom.canvas.addEventListener("pointermove", (e) => this._onCanvasPointerMove(e));
    this.dom.canvas.addEventListener("pointerup", (e) => this._onCanvasPointerUp(e));
    this.dom.canvas.addEventListener("pointercancel", () => {
      this.dragZoneId = null;
      this.dragOrigPos = null;
      this.swapTargetId = null;
    });
  }

  _syncSettingsUi() {
    this.dom.spdSlider.value = String(this.settings.strikeSpeedThreshold);
    this.dom.spdValLbl.textContent = this.settings.strikeSpeedThreshold.toFixed(2);
    this.dom.scaleSlider.value = String(this.settings.zoneScale);
    this.dom.scaleValLbl.textContent = `${this.settings.zoneScale.toFixed(2)}x`;
  }

  _setEditMode(enabled) {
    this.editMode = Boolean(enabled);
    if (!this.editMode) {
      this.dragZoneId = null;
      this.dragOrigPos = null;
      this.swapTargetId = null;
      this.dom.layoutToolbar.classList.add("hidden");
      this.dom.editPadsBtn.textContent = "🎛 Edit Pads";
      this.dom.editPadsBtn.classList.remove("btn-purple");
      this.dom.canvas.style.cursor = "default";
    } else {
      this.dom.layoutToolbar.classList.remove("hidden");
      this.dom.editPadsBtn.textContent = "✓ Done Editing";
      this.dom.editPadsBtn.classList.add("btn-purple");
      this.dom.layoutHint.textContent = "Drag any pad to move • Drop onto another pad to swap";
      this.dom.layoutHint.style.color = "#00D2FF";
      this.dom.stageBanner.classList.add("hidden");
    }
  }

  _applyPreset(name) {
    if (!this.zoneMapper) return;
    const ok = this.zoneMapper.applyPreset(name);
    if (!ok) {
      this.dom.layoutHint.textContent = "No custom layout yet — drag a pad first";
      this.dom.layoutHint.style.color = "#FFC857";
      return;
    }
    const label =
      name === "left_handed" ? "Left-Handed (Flipped)" : name === "right_handed" ? "Right-Handed" : "Custom";
    this.dom.layoutHint.textContent = `Applied ${label} layout — click Save Layout to keep`;
    this.dom.layoutHint.style.color = "#FFC857";
  }

  _downloadLayoutJson() {
    if (!this.zoneMapper) return;
    const blob = new Blob([JSON.stringify(this.zoneMapper.toObject(), null, 2) + "\n"], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "drum_mapping.json";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    this.dom.layoutHint.textContent = "Downloaded drum_mapping.json!";
    this.dom.layoutHint.style.color = "#2EE59D";
  }

  _clientToNormalized(e) {
    const rect = this.dom.canvas.getBoundingClientRect();
    const imgAspect = this.dom.canvas.width / Math.max(1, this.dom.canvas.height);
    const boxAspect = rect.width / Math.max(1, rect.height);
    let drawW = rect.width;
    let drawH = rect.height;
    let offX = 0;
    let offY = 0;
    if (boxAspect > imgAspect) {
      drawW = rect.height * imgAspect;
      offX = (rect.width - drawW) * 0.5;
    } else {
      drawH = rect.width / imgAspect;
      offY = (rect.height - drawH) * 0.5;
    }
    const nx = Math.max(0.08, Math.min(0.92, (e.clientX - rect.left - offX) / Math.max(1, drawW)));
    const ny = Math.max(0.14, Math.min(0.88, (e.clientY - rect.top - offY) / Math.max(1, drawH)));
    return [nx, ny];
  }

  _onCanvasPointerDown(e) {
    if (!this.editMode || !this.zoneMapper) return;
    const [nx, ny] = this._clientToNormalized(e);
    const hit = this.zoneMapper.detectZone([nx, ny]);
    if (!hit) return;
    this.dragZoneId = hit.id;
    this.dragOrigPos = [hit.x, hit.y];
    this.swapTargetId = null;
    this.dom.canvas.setPointerCapture(e.pointerId);
    this.dom.layoutHint.textContent = `Moving ${hit.instrument} — drop onto another pad to swap`;
    this.dom.layoutHint.style.color = "#FFC857";
  }

  _onCanvasPointerMove(e) {
    if (!this.editMode || !this.zoneMapper) return;
    const [nx, ny] = this._clientToNormalized(e);
    if (!this.dragZoneId) {
      const hover = this.zoneMapper.detectZone([nx, ny]);
      this.dom.canvas.style.cursor = hover ? "grab" : "default";
      return;
    }
    this.dom.canvas.style.cursor = "grabbing";
    const target = this.zoneMapper.findSwapCandidate(this.dragZoneId, nx, ny);
    const moved = this.zoneMapper.moveZone(this.dragZoneId, nx, ny);
    this.swapTargetId = target ? target.id : null;
    if (target && moved) {
      this.dom.layoutHint.textContent = `Release to swap ${moved.instrument} <-> ${target.instrument}`;
      this.dom.layoutHint.style.color = "#2EE59D";
    } else if (moved) {
      this.dom.layoutHint.textContent = `Positioning ${moved.instrument} (${moved.x.toFixed(2)}, ${moved.y.toFixed(2)})`;
      this.dom.layoutHint.style.color = "#00D2FF";
    }
  }

  _onCanvasPointerUp(e) {
    if (!this.editMode || !this.zoneMapper || !this.dragZoneId) return;
    const [nx, ny] = this._clientToNormalized(e);
    const target = this.zoneMapper.findSwapCandidate(this.dragZoneId, nx, ny);
    if (target && this.dragOrigPos) {
      const [a, b] = this.zoneMapper.swapZones(this.dragZoneId, target.id, this.dragOrigPos);
      this.dom.layoutHint.textContent = `Swapped ${a.instrument} <-> ${b.instrument} (click Save Layout)`;
      this.dom.layoutHint.style.color = "#2EE59D";
    } else {
      const moved = this.zoneMapper.moveZone(this.dragZoneId, nx, ny);
      if (moved) {
        this.dom.layoutHint.textContent = `Moved ${moved.instrument} (click Save Layout to keep)`;
        this.dom.layoutHint.style.color = "#FFC857";
      }
    }
    this.dragZoneId = null;
    this.dragOrigPos = null;
    this.swapTargetId = null;
    this.dom.canvas.style.cursor = "grab";
  }

  async _initHandLandmarker() {
    try {
      this._setPill(this.dom.overallLed, this.dom.overallStatus, "yellow", "Loading Hand AI...");
      const vision = await import(MEDIAPIPE_BUNDLE_URL);
      const fileset = await vision.FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_ROOT);
      this.handLandmarker = await vision.HandLandmarker.createFromOptions(fileset, {
        baseOptions: {
          modelAssetPath: "./assets/models/hand_landmarker.task",
          delegate: "GPU",
        },
        runningMode: "VIDEO",
        numHands: 2,
        minHandDetectionConfidence: 0.5,
        minHandPresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });
    } catch (err) {
      this.cameraError = `Hand AI load issue (${err?.message || err}). Check internet for WASM CDN.`;
      this._setPill(this.dom.overallLed, this.dom.overallStatus, "red", "AI Load Error");
    }
  }

  async _startCamera() {
    this.cameraError = "";
    this._setPill(this.dom.cameraLed, this.dom.cameraStatus, "yellow", "Camera: Connecting...");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
        audio: false,
      });
      this.dom.video.srcObject = stream;
      await this.dom.video.play();
      this.videoReady = true;
      const vw = this.dom.video.videoWidth || 1280;
      const vh = this.dom.video.videoHeight || 720;
      this.dom.canvas.width = vw;
      this.dom.canvas.height = vh;
      this._setPill(this.dom.cameraLed, this.dom.cameraStatus, "green", `Camera: Connected (${vw}x${vh})`);
      this.dom.retryCameraBtn.classList.add("hidden");
    } catch (err) {
      this.videoReady = false;
      this.cameraError = `Camera access needed (${err?.message || "Allow camera permission"}).`;
      this._setPill(this.dom.cameraLed, this.dom.cameraStatus, "red", "Camera: Disconnected");
      this.dom.retryCameraBtn.classList.remove("hidden");
    }
  }

  _refreshAudioUi() {
    const info = this.audio.getInfo();
    this.dom.sampleStatusTxt.textContent = `${info.sampleCount}/7 Drum WAVs Loaded`;
    if (info.muted) {
      this.dom.muteBtn.textContent = "🔇 Unmute";
      this.dom.muteBtn.classList.add("btn-coral");
      this._setPill(this.dom.audioLed, this.dom.audioStatus, "red", "Audio: Muted");
      this.dom.audioStateTxt.textContent = "Audio Muted";
      this.dom.audioStateTxt.style.color = "#FF5C77";
      this.dom.audioDevTxt.textContent = "Unmute to hear drum hits";
    } else if (info.lastError) {
      this._setPill(this.dom.audioLed, this.dom.audioStatus, "red", "Audio: Error");
      this.dom.audioStateTxt.textContent = "Audio Error";
      this.dom.audioStateTxt.style.color = "#FF5C77";
      this.dom.audioDevTxt.textContent = info.lastError;
    } else if (info.state !== "running") {
      this._setPill(this.dom.audioLed, this.dom.audioStatus, "yellow", "Audio: Tap Enable");
      this.dom.audioStateTxt.textContent = "Click 'Enable Audio' or anywhere";
      this.dom.audioStateTxt.style.color = "#FFC857";
      this.dom.audioDevTxt.textContent = `${info.sampleCount}/7 WAVs preloaded • ${Math.round(info.sampleRate / 1000)}kHz`;
    } else {
      this.dom.muteBtn.textContent = "🔊 Mute";
      this.dom.muteBtn.classList.remove("btn-coral");
      this._setPill(this.dom.audioLed, this.dom.audioStatus, "green", "Audio: Speakers Ready");
      this.dom.audioStateTxt.textContent = "Web Audio Running";
      this.dom.audioStateTxt.style.color = "#2EE59D";
      this.dom.audioDevTxt.textContent = `Browser Output • ${Math.round(info.sampleRate / 1000)}kHz`;
    }
  }

  _setPill(ledEl, textEl, level, text) {
    ledEl.className = `led ${level}`;
    textEl.textContent = text;
  }

  _triggerPadHit(midi, velocity, zoneId, instrument, handLabel, conf = 0.96) {
    const soundOk = this.audio.trigger(midi, velocity);
    this._recordUiHit(zoneId, instrument, velocity, handLabel, conf, soundOk);
  }

  _recordUiHit(zoneId, instrument, velocity, handLabel, conf, soundOk) {
    const now = performance.now();
    this.padFlashUntil.set(zoneId, { expires: now + 280, velocity });
    this.lastHitFlashUntil = now + 450;

    this.dom.fbHandText.textContent = `Gesture detected: ${handLabel.toUpperCase()}`;
    this.dom.fbActionText.textContent = `Action: ${instrument.toUpperCase()} HIT`;
    this.dom.fbStatusText.textContent = soundOk
      ? "Status: Sound triggered successfully."
      : "Status: Hit detected (click Enable Audio or Unmute).";
    this.dom.fbStatusText.style.color = soundOk ? "#2EE59D" : "#FFC857";
    this.dom.fbTriggered.textContent = instrument;
    this.dom.fbLast.textContent = instrument;
    this.dom.fbConf.textContent = `${Math.round(conf * 100)}%`;
    this.dom.fbVel.textContent = `${velocity} / 127`;
    this.dom.confMeter.style.width = `${Math.round(conf * 100)}%`;
    this.dom.velMeter.style.width = `${Math.round((velocity / 127) * 100)}%`;

    this.recentHits.unshift(`${instrument} • ${handLabel} (Vel ${velocity})`);
    if (this.recentHits.length > 5) this.recentHits.pop();
    this.dom.recentList.innerHTML = this.recentHits.map((t) => `<li>• ${t}</li>`).join("");
  }

  _loop() {
    const nowMs = performance.now();
    const dtMs = Math.max(1, nowMs - this.lastFrameTime);
    this.lastFrameTime = nowMs;
    const instFps = 1000 / dtMs;
    this.smoothedFps = this.smoothedFps === 0 ? instFps : 0.15 * instFps + 0.85 * this.smoothedFps;

    const w = this.dom.canvas.width;
    const h = this.dom.canvas.height;
    const ctx = this.ctx2d;

    // 1. Draw webcam background (mirrored horizontally) or clean dark stage
    ctx.clearRect(0, 0, w, h);
    if (this.videoReady && this.dom.video.readyState >= 2) {
      ctx.save();
      ctx.translate(w, 0);
      ctx.scale(-1, 1);
      ctx.drawImage(this.dom.video, 0, 0, w, h);
      ctx.restore();
    } else {
      ctx.fillStyle = "#0D1322";
      ctx.fillRect(0, 0, w, h);
    }

    // 2. Run MediaPipe HandLandmarker on raw video (selfie-view handedness stays true!)
    let handsData = [];
    if (this.videoReady && this.handLandmarker && this.dom.video.readyState >= 2) {
      const result = this.handLandmarker.detectForVideo(this.dom.video, nowMs);
      const lmsList = result.landmarks || [];
      const handList = result.handedness || [];
      const seenCounts = new Map();

      for (let i = 0; i < lmsList.length; i++) {
        const rawHand = handList[i]?.[0];
        const handedness = (rawHand?.categoryName || rawHand?.displayName || "Unknown").trim();
        const confidence = rawHand?.score ?? 0.9;
        const count = seenCounts.get(handedness) || 0;
        seenCounts.set(handedness, count + 1);
        const handId = count === 0 ? handedness : `${handedness}_${count + 1}`;

        // Mirror x coordinates to align with mirrored webcam display
        const mirroredLms = lmsList[i].map((pt) => ({
          x: 1.0 - pt.x,
          y: pt.y,
          z: pt.z,
        }));
        const kin = this.kinematics.update(handId, handedness, confidence, mirroredLms, nowMs);
        const decision = this.strikeDetector ? this.strikeDetector.evaluate(kin) : null;
        if (decision?.strikeDetected && decision.zone) {
          this._triggerPadHit(
            decision.zone.midi_note,
            decision.velocity,
            decision.zone.id,
            decision.zone.instrument,
            `${handedness} Hand`,
            confidence
          );
        }
        handsData.push({ handedness, confidence, landmarks: mirroredLms, kin, decision });
      }
      this.kinematics.pruneMissing(new Set(handsData.map((h) => h.kin.handId)), nowMs / 1000);
    }

    // 3. Draw Drum Kit Pads & Edit Guides
    this._drawDrumZones(ctx, w, h, nowMs, handsData);

    // 4. Draw Hand Skeletons (L/R color-coded, wrist tag low out of face)
    for (const hObj of handsData) {
      this._drawHandSkeleton(ctx, w, h, hObj);
    }

    // 5. Sync Status Pills & Right Panel & Kit Strip Glow
    this._updateLivePanels(nowMs, handsData);
    requestAnimationFrame(() => this._loop());
  }

  _drawDrumZones(ctx, w, h, nowMs, handsData) {
    if (!this.zoneMapper) return;
    const scale = this.zoneMapper.zoneScale;
    const hoveredIds = new Set();
    for (const hObj of handsData) {
      if (hObj.decision?.zone) hoveredIds.add(hObj.decision.zone.id);
    }

    for (const z of this.zoneMapper.zones) {
      if (!z.enabled) continue;
      const [xMin, yMin, xMax, yMax] = this.zoneMapper.getBounds(z, scale);
      const cx = ((xMin + xMax) * 0.5) * w;
      const cy = ((yMin + yMax) * 0.5) * h;
      const rx = Math.max(24, ((xMax - xMin) * 0.44) * w);
      const ry = Math.max(22, ((yMax - yMin) * 0.44) * h);
      const accent = ZONE_ACCENTS[z.id] || "#00D2FF";
      const isCymbal = CYMBAL_IDS.has(z.id);
      const flash = this.padFlashUntil.get(z.id);
      const isHit = flash && flash.expires > nowMs;
      const isDrag = this.dragZoneId === z.id;
      const isSwap = this.swapTargetId === z.id;
      const isHover = hoveredIds.has(z.id);

      ctx.save();
      // Fill
      ctx.fillStyle = isHit
        ? isCymbal ? "rgba(128, 95, 42, 0.58)" : "rgba(70, 56, 138, 0.58)"
        : isCymbal ? "rgba(42, 38, 30, 0.44)" : "rgba(22, 26, 46, 0.48)";
      ctx.beginPath();
      if (isCymbal) {
        ctx.ellipse(cx, cy, rx, Math.max(16, ry * 0.72), 0, 0, Math.PI * 2);
      } else {
        ctx.arc(cx, cy, Math.min(rx, ry), 0, Math.PI * 2);
      }
      ctx.fill();

      // Ring
      ctx.strokeStyle = isHit ? "#FFFFFF" : isSwap ? "#2EE59D" : isDrag ? "#FFC857" : accent;
      ctx.lineWidth = isHit || isHover || isSwap || isDrag ? 3.5 : 2;
      ctx.stroke();

      if (isCymbal) {
        ctx.beginPath();
        ctx.ellipse(cx, cy, rx * 0.72, Math.max(10, ry * 0.52), 0, 0, Math.PI * 2);
        ctx.strokeStyle = accent;
        ctx.lineWidth = 1;
        ctx.stroke();

        ctx.beginPath();
        ctx.ellipse(cx, cy, rx * 0.24, Math.max(6, ry * 0.19), 0, 0, Math.PI * 2);
        ctx.fillStyle = accent;
        ctx.fill();
      } else {
        const rad = Math.min(rx, ry);
        ctx.beginPath();
        ctx.arc(cx, cy, rad * 0.80, 0, Math.PI * 2);
        ctx.strokeStyle = accent;
        ctx.lineWidth = 1;
        ctx.stroke();
        if (z.id === "kick") {
          ctx.beginPath();
          ctx.arc(cx, cy, rad * 0.34, 0, Math.PI * 2);
          ctx.lineWidth = 2;
          ctx.stroke();
        }
      }

      // Hit ripple
      if (isHit) {
        const progress = 1 - Math.max(0, flash.expires - nowMs) / 280;
        const grow = progress * 22;
        ctx.beginPath();
        if (isCymbal) {
          ctx.ellipse(cx, cy, rx + grow, Math.max(16, ry * 0.72) + grow * 0.72, 0, 0, Math.PI * 2);
        } else {
          ctx.arc(cx, cy, Math.min(rx, ry) + grow, 0, Math.PI * 2);
        }
        ctx.strokeStyle = accent;
        ctx.lineWidth = 2.5;
        ctx.stroke();
      }

      // Edit mode dashed box & swap badge
      if (this.editMode) {
        ctx.setLineDash([7, 4]);
        ctx.strokeStyle = isDrag ? "#FFC857" : isSwap ? "#2EE59D" : "#00D2FF";
        ctx.lineWidth = isDrag || isSwap ? 2.5 : 1.2;
        ctx.strokeRect(xMin * w, yMin * h, (xMax - xMin) * w, (yMax - yMin) * h);
        ctx.setLineDash([]);

        if (isSwap && this.dragZoneId) {
          const dZone = this.zoneMapper.getZoneById(this.dragZoneId);
          const badge = `DROP TO SWAP: ${dZone?.instrument || ""} <-> ${z.instrument}`;
          ctx.font = `bold ${Math.max(10, Math.round(Math.min(w, h) * 0.019))}px Segoe UI, sans-serif`;
          const tw = Math.min(w - 12, ctx.measureText(badge).width + 18);
          const bx = Math.max(tw / 2 + 6, Math.min(w - tw / 2 - 6, cx));
          const by = Math.max(18, yMin * h - 14);
          ctx.fillStyle = "rgba(16, 41, 34, 0.92)";
          ctx.fillRect(bx - tw / 2, by - 12, tw, 22);
          ctx.strokeStyle = "#2EE59D";
          ctx.lineWidth = 1;
          ctx.strokeRect(bx - tw / 2, by - 12, tw, 22);
          ctx.fillStyle = "#2EE59D";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(badge, bx, by - 1, tw - 10);
        } else if (isDrag && !this.swapTargetId) {
          const badge = `MOVING: ${z.instrument}`;
          ctx.font = `bold ${Math.max(10, Math.round(Math.min(w, h) * 0.019))}px Segoe UI, sans-serif`;
          const tw = Math.min(w - 12, ctx.measureText(badge).width + 18);
          const bx = Math.max(tw / 2 + 6, Math.min(w - tw / 2 - 6, cx));
          const by = Math.max(18, yMin * h - 14);
          ctx.fillStyle = "rgba(38, 30, 14, 0.92)";
          ctx.fillRect(bx - tw / 2, by - 12, tw, 22);
          ctx.strokeStyle = "#FFC857";
          ctx.lineWidth = 1;
          ctx.strokeRect(bx - tw / 2, by - 12, tw, 22);
          ctx.fillStyle = "#FFC857";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(badge, bx, by - 1, tw - 10);
        }
      }

      // Instrument label pill below pad
      const label = isHit ? z.instrument.toUpperCase() : z.instrument;
      ctx.font = "bold 13px Segoe UI, sans-serif";
      const padBottom = isCymbal ? cy + Math.max(16, ry * 0.72) : cy + Math.min(rx, ry);
      const ly = Math.min(h - 14, padBottom + 18);
      const lw = ctx.measureText(label).width + 16;
      ctx.fillStyle = isHit ? "rgba(45, 36, 95, 0.88)" : "rgba(14, 18, 32, 0.82)";
      ctx.fillRect(cx - lw / 2, ly - 11, lw, 22);
      ctx.fillStyle = "#F4F7FF";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(label, cx, ly);
      ctx.restore();
    }
  }

  _drawHandSkeleton(ctx, w, h, hObj) {
    const color = hObj.handedness === "Left" ? "#00D2FF" : hObj.handedness === "Right" ? "#2EE59D" : "#D2D7E1";
    const pts = hObj.landmarks.map((lm) => [lm.x * w, lm.y * h]);

    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.5;
    for (const [a, b] of HAND_CONNECTIONS) {
      ctx.beginPath();
      ctx.moveTo(pts[a][0], pts[a][1]);
      ctx.lineTo(pts[b][0], pts[b][1]);
      ctx.stroke();
    }

    for (let i = 0; i < pts.length; i++) {
      const r = i === 0 || i === 4 || i === 8 || i === 12 || i === 16 || i === 20 ? 5 : 3;
      ctx.beginPath();
      ctx.arc(pts[i][0], pts[i][1], r, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();
    }

    // Strike cursor ring
    const sx = hObj.kin.strikePoint[0] * w;
    const sy = hObj.kin.strikePoint[1] * h;
    ctx.beginPath();
    ctx.arc(sx, sy, 14, 0, Math.PI * 2);
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.2;
    ctx.stroke();

    // Wrist badge kept low near wrist so face stays uncovered
    const wx = Math.max(30, Math.min(w - 30, pts[0][0]));
    const wy = Math.min(h - 14, Math.max(24, pts[0][1] + 28));
    const tag = hObj.handedness.toUpperCase();
    ctx.font = "bold 12px Segoe UI, sans-serif";
    const tw = ctx.measureText(tag).width + 14;
    ctx.fillStyle = "rgba(16, 20, 34, 0.85)";
    ctx.fillRect(wx - tw / 2, wy - 10, tw, 20);
    ctx.fillStyle = color;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(tag, wx, wy);
    ctx.restore();
  }

  _updateLivePanels(nowMs, handsData) {
    const leftOn = handsData.some((h) => h.handedness === "Left");
    const rightOn = handsData.some((h) => h.handedness === "Right");

    this.dom.leftHandBadge.className = `hand-badge ${leftOn ? "left-on" : ""}`;
    this.dom.rightHandBadge.className = `hand-badge ${rightOn ? "right-on" : ""}`;

    const hitActive = nowMs < this.lastHitFlashUntil;
    this.dom.activityBadge.textContent = hitActive
      ? "● TRIGGERED"
      : leftOn || rightOn
      ? "● TRACKING"
      : "○ IDLE";
    this.dom.activityBadge.style.color = hitActive
      ? "#2EE59D"
      : leftOn || rightOn
      ? "#00D2FF"
      : "#6E81A8";

    if (this.videoReady) {
      this._setPill(
        this.dom.overallLed,
        this.dom.overallStatus,
        this.audio.muted ? "yellow" : "green",
        `Studio Live • ${Math.round(this.smoothedFps)} FPS`
      );
    } else if (this.cameraError) {
      this._setPill(this.dom.overallLed, this.dom.overallStatus, "red", "Action Needed");
    }

    if (this.editMode) {
      this.dom.stageBanner.classList.add("hidden");
    } else if (this.cameraError) {
      this.dom.stageBanner.classList.remove("hidden");
      this.dom.stageBanner.classList.add("center-mode");
      this.dom.stageBannerText.textContent = this.cameraError;
      this.dom.retryCameraBtn.classList.remove("hidden");
    } else if (!this.videoReady) {
      this.dom.stageBanner.classList.remove("hidden");
      this.dom.stageBanner.classList.add("center-mode");
      this.dom.stageBannerText.textContent = "Connect your webcam to play drums with your hands.";
      this.dom.retryCameraBtn.classList.remove("hidden");
    } else if (!leftOn && !rightOn) {
      this.dom.stageBanner.classList.remove("hidden");
      this.dom.stageBanner.classList.remove("center-mode");
      this.dom.stageBannerText.textContent = "Show 1 or 2 hands in front of your camera to start playing.";
      this.dom.retryCameraBtn.classList.add("hidden");
    } else {
      this.dom.stageBanner.classList.add("hidden");
      if (!hitActive) {
        const names = [leftOn ? "LEFT" : null, rightOn ? "RIGHT" : null].filter(Boolean).join(" & ");
        const aimed = handsData.find((h) => h.decision?.zone)?.decision?.zone?.instrument;
        this.dom.fbHandText.textContent = `Gesture detected: ${names} HAND`;
        this.dom.fbActionText.textContent = aimed ? `Aiming: ${aimed}` : "Action: Tracking smoothly";
        this.dom.fbStatusText.textContent = "Strike downward to play sound.";
      }
    }

    for (const [id, el] of this.kitPadElems.entries()) {
      const flash = this.padFlashUntil.get(id);
      el.classList.toggle("active", Boolean(flash && flash.expires > nowMs));
    }
  }
}

window.addEventListener("DOMContentLoaded", () => {
  const app = new GestureDrumWebApp();
  app.init();
});
