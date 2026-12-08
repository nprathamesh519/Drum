/**
 * Precision hand kinematics (One-Euro Filter), landing-first drum zone mapping,
 * drag/swap/preset layout management, and downward strike detection.
 */

export const DEFAULT_RIGHT_HANDED_POSITIONS = {
  crash_cymbal: [0.16, 0.28],
  high_tom: [0.39, 0.30],
  low_tom: [0.61, 0.30],
  ride_cymbal: [0.84, 0.28],
  hi_hat: [0.22, 0.60],
  snare: [0.50, 0.60],
  kick: [0.78, 0.60],
};

export const LEFT_HANDED_POSITIONS = Object.fromEntries(
  Object.entries(DEFAULT_RIGHT_HANDED_POSITIONS).map(([id, [x, y]]) => [
    id,
    [Number((1.0 - x).toFixed(4)), y],
  ])
);

export const ZONE_ACCENTS = {
  crash_cymbal: "#FFC857",
  hi_hat: "#FFD97D",
  high_tom: "#00D2FF",
  low_tom: "#4F9DFF",
  snare: "#2EE59D",
  kick: "#B56BFF",
  ride_cymbal: "#F4B942",
};

export const CYMBAL_IDS = new Set(["crash_cymbal", "hi_hat", "ride_cymbal"]);

const LAYOUT_STORAGE_KEY = "gesturedrum_layout_v1";
const SETTINGS_STORAGE_KEY = "gesturedrum_settings_v1";

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function round4(v) {
  return Number(v.toFixed(4));
}

function oneEuroAlpha(dt, cutoffHz) {
  const tau = 1.0 / (2.0 * Math.PI * Math.max(1e-3, cutoffHz));
  return clamp(dt / (dt + tau), 0.01, 1.0);
}

export const DEFAULT_CONFIG_FALLBACK = {
  active_preset: "right_handed",
  zones: [
    { id: "crash_cymbal", instrument: "Crash Cymbal", midi_note: 49, x: 0.16, y: 0.28, width: 0.2, height: 0.22, assigned_hand: null, enabled: true },
    { id: "high_tom", instrument: "High Tom", midi_note: 50, x: 0.39, y: 0.3, width: 0.18, height: 0.2, assigned_hand: null, enabled: true },
    { id: "low_tom", instrument: "Floor Tom", midi_note: 43, x: 0.61, y: 0.3, width: 0.18, height: 0.2, assigned_hand: null, enabled: true },
    { id: "ride_cymbal", instrument: "Ride Cymbal", midi_note: 51, x: 0.84, y: 0.28, width: 0.2, height: 0.22, assigned_hand: null, enabled: true },
    { id: "hi_hat", instrument: "Hi-Hat", midi_note: 42, x: 0.22, y: 0.6, width: 0.22, height: 0.22, assigned_hand: null, enabled: true },
    { id: "snare", instrument: "Snare", midi_note: 38, x: 0.5, y: 0.6, width: 0.24, height: 0.22, assigned_hand: null, enabled: true },
    { id: "kick", instrument: "Kick", midi_note: 36, x: 0.78, y: 0.6, width: 0.22, height: 0.22, assigned_hand: null, enabled: true },
  ],
};

export class DrumZoneManager {
  constructor(initialConfig = null, zoneScale = 1.0) {
    this.zoneScale = zoneScale;
    this.activePreset = "right_handed";
    this.savedPresets = {
      right_handed: structuredClone(DEFAULT_RIGHT_HANDED_POSITIONS),
      left_handed: structuredClone(LEFT_HANDED_POSITIONS),
    };
    this.zones = [];
    if (initialConfig) {
      this.loadFromObject(initialConfig);
    }
  }

  static async loadDefault(url = "./assets/config/drum_mapping.json") {
    const manager = new DrumZoneManager();
    try {
      const resp = await fetch(url);
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status}`);
      }
      const baseData = await resp.json();
      manager.loadFromObject(baseData);
    } catch (err) {
      console.warn(`Using built-in drum layout fallback (${err?.message || err}).`);
      manager.loadFromObject(DEFAULT_CONFIG_FALLBACK);
    }

    try {
      const savedRaw = localStorage.getItem(LAYOUT_STORAGE_KEY);
      if (savedRaw) {
        const savedData = JSON.parse(savedRaw);
        if (Array.isArray(savedData?.zones) && savedData.zones.length > 0) {
          manager.loadFromObject(savedData);
        }
      }
    } catch {
      // Ignore storage parsing issues and keep clean JSON defaults.
    }
    return manager;
  }

  loadFromObject(data) {
    const rawZones = Array.isArray(data?.zones) ? data.zones : [];
    this.zones = rawZones.map((item) => ({
      id: String(item.id),
      instrument: String(item.instrument),
      midi_note: Number(item.midi_note),
      x: Number(item.x),
      y: Number(item.y),
      width: Number(item.width),
      height: Number(item.height),
      assigned_hand: item.assigned_hand ?? null,
      enabled: item.enabled !== false,
    }));

    if (typeof data?.active_preset === "string") {
      this.activePreset = data.active_preset;
    }
    if (data?.presets && typeof data.presets === "object") {
      for (const [presetKey, posMap] of Object.entries(data.presets)) {
        if (!posMap || typeof posMap !== "object") continue;
        const parsed = {};
        for (const [zid, coords] of Object.entries(posMap)) {
          if (Array.isArray(coords) && coords.length >= 2) {
            parsed[zid] = [Number(coords[0]), Number(coords[1])];
          } else if (coords && typeof coords === "object") {
            parsed[zid] = [Number(coords.x), Number(coords.y)];
          }
        }
        this.savedPresets[presetKey] = parsed;
      }
    }
  }

  getZoneById(zoneId) {
    return this.zones.find((z) => z.id === zoneId) || null;
  }

  getBounds(zone, zoneScale = this.zoneScale) {
    const hw = (zone.width * zoneScale) / 2.0;
    const hh = (zone.height * zoneScale) / 2.0;
    return [
      Math.max(0.0, zone.x - hw),
      Math.max(0.0, zone.y - hh),
      Math.min(1.0, zone.x + hw),
      Math.min(1.0, zone.y + hh),
    ];
  }

  contains(zone, px, py, zoneScale = this.zoneScale) {
    const [xMin, yMin, xMax, yMax] = this.getBounds(zone, zoneScale);
    return px >= xMin && px <= xMax && py >= yMin && py <= yMax;
  }

  intersectsSegment(zone, p1, p2, zoneScale = this.zoneScale) {
    const [xMin, yMin, xMax, yMax] = this.getBounds(zone, zoneScale);
    const dx = p2[0] - p1[0];
    const dy = p2[1] - p1[1];
    let t0 = 0.0;
    let t1 = 1.0;

    const checks = [
      [-dx, p1[0] - xMin],
      [dx, xMax - p1[0]],
      [-dy, p1[1] - yMin],
      [dy, yMax - p1[1]],
    ];

    for (const [p, q] of checks) {
      if (Math.abs(p) < 1e-12) {
        if (q < 0.0) return null;
      } else {
        const r = q / p;
        if (p < 0.0) {
          if (r > t1) return null;
          if (r > t0) t0 = r;
        } else {
          if (r < t0) return null;
          if (r < t1) t1 = r;
        }
      }
    }
    return t0;
  }

  matchesHand(zone, hand) {
    if (!zone.enabled) return false;
    if (!zone.assigned_hand || !hand) return true;
    return zone.assigned_hand.trim().toLowerCase() === hand.trim().toLowerCase();
  }

  detectZone(currentPos, previousPos = null, hand = null) {
    const eligible = this.zones.filter((z) => this.matchesHand(z, hand));
    if (eligible.length === 0) return null;

    // Landing-first: prefer zones containing currentPos sorted by proportional center distance.
    const containing = eligible.filter((z) =>
      this.contains(z, currentPos[0], currentPos[1], this.zoneScale)
    );
    if (containing.length > 0) {
      const scale = Math.max(1e-6, this.zoneScale);
      containing.sort(
        (a, b) =>
          Math.hypot(
            (currentPos[0] - a.x) / (a.width * scale),
            (currentPos[1] - a.y) / (a.height * scale)
          ) -
          Math.hypot(
            (currentPos[0] - b.x) / (b.width * scale),
            (currentPos[1] - b.y) / (b.height * scale)
          )
      );
      return containing[0];
    }

    if (previousPos) {
      const hits = [];
      for (const z of eligible) {
        const t = this.intersectsSegment(z, previousPos, currentPos, this.zoneScale);
        if (t !== null) {
          hits.push({
            t,
            dist: Math.hypot(currentPos[0] - z.x, currentPos[1] - z.y),
            zone: z,
          });
        }
      }
      if (hits.length > 0) {
        hits.sort((a, b) => (a.t !== b.t ? a.t - b.t : a.dist - b.dist));
        return hits[0].zone;
      }
    }
    return null;
  }

  findTargetZone(currentPos, previousPos = null, vx = 0, vy = 0, lookaheadS = 0.04, hand = null) {
    const direct = this.detectZone(currentPos, previousPos, hand);
    if (direct) return { zone: direct, entered: true };

    if (lookaheadS > 0 && (Math.abs(vx) > 1e-6 || Math.abs(vy) > 1e-6)) {
      const projected = [currentPos[0] + vx * lookaheadS, currentPos[1] + vy * lookaheadS];
      const approaching = this.detectZone(projected, currentPos, hand);
      if (approaching) return { zone: approaching, entered: false };
    }
    return { zone: null, entered: false };
  }

  findSwapCandidate(excludeZoneId, px, py) {
    const matches = this.zones.filter(
      (z) => z.enabled && z.id !== excludeZoneId && this.contains(z, px, py, this.zoneScale)
    );
    if (matches.length === 0) return null;
    matches.sort(
      (a, b) => Math.hypot(px - a.x, py - a.y) - Math.hypot(px - b.x, py - b.y)
    );
    return matches[0];
  }

  moveZone(zoneId, x, y) {
    const zone = this.getZoneById(zoneId);
    if (!zone) return null;
    zone.x = round4(clamp(x, 0.08, 0.92));
    zone.y = round4(clamp(y, 0.14, 0.88));
    this.activePreset = "custom";
    this._snapshotCustomPreset();
    return zone;
  }

  swapZones(zoneIdA, zoneIdB, overridePosA = null) {
    const za = this.getZoneById(zoneIdA);
    const zb = this.getZoneById(zoneIdB);
    if (!za || !zb || zoneIdA === zoneIdB) return [za, zb];
    const posA = overridePosA ? [...overridePosA] : [za.x, za.y];
    const posB = [zb.x, zb.y];
    za.x = round4(posB[0]);
    za.y = round4(posB[1]);
    zb.x = round4(posA[0]);
    zb.y = round4(posA[1]);
    this.activePreset = "custom";
    this._snapshotCustomPreset();
    return [za, zb];
  }

  flipHorizontal() {
    for (const z of this.zones) {
      z.x = round4(clamp(1.0 - z.x, 0.08, 0.92));
    }
    this.activePreset = "custom";
    this._snapshotCustomPreset();
    return this.zones;
  }

  applyPreset(presetName) {
    const key = presetName.trim().toLowerCase().replace(/[-\s]+/g, "_");
    let canonical = key;
    if (key === "default" || key === "right") canonical = "right_handed";
    if (key === "left") canonical = "left_handed";

    const positions = this.savedPresets[canonical];
    if (!positions) return false;
    for (const z of this.zones) {
      if (positions[z.id]) {
        z.x = round4(positions[z.id][0]);
        z.y = round4(positions[z.id][1]);
      } else if (canonical === "left_handed") {
        z.x = round4(clamp(1.0 - z.x, 0.08, 0.92));
      }
    }
    this.activePreset = canonical;
    return true;
  }

  _snapshotCustomPreset() {
    this.savedPresets.custom = Object.fromEntries(
      this.zones.map((z) => [z.id, [z.x, z.y]])
    );
  }

  toObject() {
    const presetsOut = {};
    for (const [key, map] of Object.entries(this.savedPresets)) {
      presetsOut[key] = Object.fromEntries(
        Object.entries(map).map(([zid, [x, y]]) => [zid, { x: round4(x), y: round4(y) }])
      );
    }
    return {
      active_preset: this.activePreset,
      zones: this.zones.map((z) => ({ ...z })),
      presets: presetsOut,
    };
  }

  saveToLocalStorage() {
    try {
      localStorage.setItem(LAYOUT_STORAGE_KEY, JSON.stringify(this.toObject()));
      return true;
    } catch {
      return false;
    }
  }
}

export class HandKinematicsTracker {
  constructor(smoothingAlpha = 0.55, deadzone = 0.004, movingSpeedThreshold = 0.08) {
    this.smoothingAlpha = smoothingAlpha;
    this.deadzone = deadzone;
    this.movingSpeedThreshold = movingSpeedThreshold;
    this.states = new Map();
  }

  static computeStrikePoint(landmarks) {
    // Weighted toward index + middle fingertips for natural stick-snap responsiveness
    const palmIds = [0, 5, 9, 13, 17];
    let px = 0;
    let py = 0;
    for (const idx of palmIds) {
      px += landmarks[idx].x;
      py += landmarks[idx].y;
    }
    px /= palmIds.length;
    py /= palmIds.length;

    const ix = landmarks[8].x;
    const iy = landmarks[8].y;
    const mx = landmarks[12].x;
    const my = landmarks[12].y;
    return [0.40 * px + 0.30 * ix + 0.30 * mx, 0.40 * py + 0.30 * iy + 0.30 * my];
  }

  pruneMissing(activeIds, nowS) {
    for (const [id, st] of this.states.entries()) {
      if (!activeIds.has(id) && nowS - st.lastTs > 0.75) {
        this.states.delete(id);
      }
    }
  }

  update(handId, handedness, confidence, landmarks, nowMs) {
    const nowS = nowMs / 1000.0;
    const rawPoint = HandKinematicsTracker.computeStrikePoint(landmarks);
    const prev = this.states.get(handId);

    if (!prev) {
      const init = {
        strikePoint: rawPoint,
        vx: 0,
        vy: 0,
        ax: 0,
        ay: 0,
        dxFilt: 0,
        dyFilt: 0,
        peakDownAccel: 0,
        lastTs: nowS,
      };
      this.states.set(handId, init);
      return {
        handId,
        handedness,
        confidence,
        strikePoint: rawPoint,
        previousStrikePoint: null,
        vx: 0,
        vy: 0,
        speed: 0,
        ay: 0,
        peakDownwardAccel: 0,
        timestamp: nowS,
      };
    }

    const dt = Math.max(1e-3, nowS - prev.lastTs);
    const rawDx = rawPoint[0] - prev.strikePoint[0];
    const rawDy = rawPoint[1] - prev.strikePoint[1];
    const rawStep = Math.hypot(rawDx, rawDy);

    // Reject impossible single-frame teleports
    if (dt <= 0.12 && rawStep > 0.45) {
      prev.strikePoint = rawPoint;
      prev.vx = 0;
      prev.vy = 0;
      prev.ax = 0;
      prev.ay = 0;
      prev.dxFilt = 0;
      prev.dyFilt = 0;
      prev.peakDownAccel = 0;
      prev.lastTs = nowS;
      return {
        handId,
        handedness,
        confidence,
        strikePoint: rawPoint,
        previousStrikePoint: null,
        vx: 0,
        vy: 0,
        speed: 0,
        ay: 0,
        peakDownwardAccel: 0,
        timestamp: nowS,
      };
    }

    const aD = oneEuroAlpha(dt, 1.6);
    const dxFilt = prev.dxFilt + aD * (rawDx / dt - prev.dxFilt);
    const dyFilt = prev.dyFilt + aD * (rawDy / dt - prev.dyFilt);
    const derivSpeed = Math.hypot(dxFilt, dyFilt);

    const minCutoff = 1.5 + 3.0 * this.smoothingAlpha;
    const beta = 2.0 + 6.0 * this.smoothingAlpha;
    const posAlpha = oneEuroAlpha(dt, minCutoff + beta * derivSpeed);
    const sx = prev.strikePoint[0] + posAlpha * rawDx;
    const sy = prev.strikePoint[1] + posAlpha * rawDy;

    const dx = sx - prev.strikePoint[0];
    const dy = sy - prev.strikePoint[1];
    const stationary = Math.abs(dx) <= this.deadzone && Math.abs(dy) <= this.deadzone;
    const instVx = stationary ? 0 : dx / dt;
    const instVy = stationary ? 0 : dy / dt;

    const velAlpha = Math.min(0.92, 0.45 + 0.50 * this.smoothingAlpha);
    const vx = prev.vx + velAlpha * (instVx - prev.vx);
    const vy = prev.vy + velAlpha * (instVy - prev.vy);
    const speed = Math.hypot(vx, vy);

    const instAx = (vx - prev.vx) / dt;
    const instAy = (vy - prev.vy) / dt;
    const ax = prev.ax + velAlpha * (instAx - prev.ax);
    const ay = prev.ay + velAlpha * (instAy - prev.ay);
    const peakDownAccel = Math.max(Math.max(0, ay), prev.peakDownAccel * 0.85);

    const previousStrikePoint = prev.strikePoint;
    prev.strikePoint = [sx, sy];
    prev.vx = vx;
    prev.vy = vy;
    prev.ax = ax;
    prev.ay = ay;
    prev.dxFilt = dxFilt;
    prev.dyFilt = dyFilt;
    prev.peakDownAccel = peakDownAccel;
    prev.lastTs = nowS;

    return {
      handId,
      handedness,
      confidence,
      strikePoint: [sx, sy],
      previousStrikePoint,
      vx,
      vy,
      speed,
      ay,
      peakDownwardAccel: peakDownAccel,
      timestamp: nowS,
    };
  }
}

export class WebStrikeDetector {
  constructor(zoneMapper, options = {}) {
    this.zoneMapper = zoneMapper;
    this.minHandConfidence = options.minHandConfidence ?? 0.5;
    this.movingSpeedThreshold = options.movingSpeedThreshold ?? 0.08;
    this.strikeSpeedThreshold = options.strikeSpeedThreshold ?? 0.27;
    this.accelerationThreshold = options.accelerationThreshold ?? 0.30;
    this.downwardDominanceRatio = options.downwardDominanceRatio ?? 0.72;
    this.cooldownS = options.cooldownS ?? 0.17;
    this.rearmSpeedThreshold = options.rearmSpeedThreshold ?? 0.05;
    this.rearmMinLift = options.rearmMinLift ?? 0.015;
    this.approachLookaheadS = options.approachLookaheadS ?? 0.04;
    this.contexts = new Map();
  }

  estimateVelocity(speed) {
    const minS = 0.22;
    const maxS = 0.95;
    const norm = clamp((speed - minS) / Math.max(1e-6, maxS - minS), 0.0, 1.0);
    return Math.round(32 + norm * (127 - 32));
  }

  evaluate(kin) {
    const now = kin.timestamp;
    let ctx = this.contexts.get(kin.handId);
    if (!ctx) {
      ctx = { state: "IDLE", cooldownUntil: 0, lastStrikeY: 0, lastSeen: now };
      this.contexts.set(kin.handId, ctx);
    }
    ctx.lastSeen = now;

    if (kin.confidence < this.minHandConfidence) {
      ctx.state = "IDLE";
      return { state: ctx.state, strikeDetected: false, zone: null };
    }

    if (ctx.state === "STRIKE_DETECTED") {
      ctx.state = "COOLDOWN";
    }

    if (ctx.state === "COOLDOWN") {
      const lifted = ctx.lastStrikeY - kin.strikePoint[1] >= this.rearmMinLift;
      const slowedOrUp = kin.vy <= this.rearmSpeedThreshold;
      if (now >= ctx.cooldownUntil && (lifted || slowedOrUp)) {
        ctx.state = "REARMED";
      } else {
        return { state: ctx.state, strikeDetected: false, zone: null };
      }
    }

    const { zone, entered } = this.zoneMapper.findTargetZone(
      kin.strikePoint,
      kin.previousStrikePoint,
      kin.vx,
      kin.vy,
      this.approachLookaheadS,
      kin.handedness
    );

    if (kin.speed <= this.movingSpeedThreshold) {
      ctx.state = "IDLE";
      return { state: ctx.state, strikeDetected: false, zone: entered ? zone : null };
    }

    const isDownStrike =
      kin.vy > 0 &&
      kin.vy >= Math.abs(kin.vx) * this.downwardDominanceRatio &&
      kin.vy >= this.strikeSpeedThreshold * 0.65 &&
      kin.speed >= this.strikeSpeedThreshold &&
      Math.max(kin.peakDownwardAccel, Math.max(0, kin.ay)) >= this.accelerationThreshold;

    if (isDownStrike && zone) {
      if (entered) {
        ctx.state = "STRIKE_DETECTED";
        ctx.cooldownUntil = now + this.cooldownS;
        ctx.lastStrikeY = kin.strikePoint[1];
        return {
          state: ctx.state,
          strikeDetected: true,
          zone,
          velocity: this.estimateVelocity(kin.speed),
        };
      }
      ctx.state = "STRIKE_CANDIDATE";
    } else {
      ctx.state = "MOVING";
    }

    return { state: ctx.state, strikeDetected: false, zone };
  }
}

export function loadSavedSettings() {
  const defaults = { strikeSpeedThreshold: 0.27, zoneScale: 1.0 };
  try {
    const raw = localStorage.getItem(SETTINGS_STORAGE_KEY);
    if (!raw) return defaults;
    const data = JSON.parse(raw);
    return {
      strikeSpeedThreshold: clamp(Number(data.strikeSpeedThreshold ?? 0.27), 0.12, 0.80),
      zoneScale: clamp(Number(data.zoneScale ?? 1.0), 0.70, 1.35),
    };
  } catch {
    return defaults;
  }
}

export function saveSettingsToLocalStorage(settings) {
  try {
    localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(settings));
    return true;
  } catch {
    return false;
  }
}
