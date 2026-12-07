/**
 * Web Audio API drum engine with DynamicsCompressor loudness boost
 * and zero-latency sample triggering from the project's WAV samples.
 */

export const SAMPLE_DEFS = [
  { midi: 36, id: "kick", name: "Kick", file: "kick.wav" },
  { midi: 38, id: "snare", name: "Snare", file: "snare.wav" },
  { midi: 42, id: "hi_hat", name: "Hi-Hat", file: "hihat.wav" },
  { midi: 49, id: "crash_cymbal", name: "Crash Cymbal", file: "crash.wav" },
  { midi: 50, id: "high_tom", name: "High Tom", file: "high_tom.wav" },
  { midi: 43, id: "low_tom", name: "Floor Tom", file: "floor_tom.wav" },
  { midi: 51, id: "ride_cymbal", name: "Ride Cymbal", file: "ride.wav" },
];

export class WebDrumAudioEngine {
  constructor(samplesBaseUrl = "./assets/samples", masterVolume = 1.35) {
    this.samplesBaseUrl = samplesBaseUrl.replace(/\/+$/, "");
    this.masterVolume = masterVolume;
    this.muted = false;

    this.ctx = null;
    this.compressor = null;
    this.masterGain = null;
    this.buffersByMidi = new Map();
    this.rawBytesByMidi = new Map();
    this.loadedCount = 0;
    this.triggeredCount = 0;
    this.lastError = "";
    this.ready = false;
  }

  _ensureContext() {
    if (this.ctx) {
      return this.ctx;
    }
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) {
      throw new Error("Web Audio API is not supported in this browser.");
    }
    this.ctx = new AudioCtx({ latencyHint: "interactive" });
    this.compressor = this.ctx.createDynamicsCompressor();
    this.compressor.threshold.setValueAtTime(-14, this.ctx.currentTime);
    this.compressor.knee.setValueAtTime(12, this.ctx.currentTime);
    this.compressor.ratio.setValueAtTime(4, this.ctx.currentTime);
    this.compressor.attack.setValueAtTime(0.002, this.ctx.currentTime);
    this.compressor.release.setValueAtTime(0.12, this.ctx.currentTime);

    this.masterGain = this.ctx.createGain();
    this._applyGain();

    this.compressor.connect(this.masterGain);
    this.masterGain.connect(this.ctx.destination);
    return this.ctx;
  }

  _applyGain() {
    if (!this.masterGain || !this.ctx) {
      return;
    }
    const target = this.muted ? 0.0 : Math.max(0.0, Math.min(2.0, this.masterVolume));
    this.masterGain.gain.setTargetAtTime(target, this.ctx.currentTime, 0.008);
  }

  async preloadSamples() {
    try {
      this._ensureContext();
      const jobs = SAMPLE_DEFS.map(async (def) => {
        const resp = await fetch(`${this.samplesBaseUrl}/${def.file}`);
        if (!resp.ok) {
          throw new Error(`HTTP ${resp.status} loading ${def.file}`);
        }
        const arrayBuf = await resp.arrayBuffer();
        this.rawBytesByMidi.set(def.midi, arrayBuf);
        const audioBuf = await this.ctx.decodeAudioData(arrayBuf.slice(0));
        this.buffersByMidi.set(def.midi, audioBuf);
      });
      await Promise.all(jobs);
      this.loadedCount = this.buffersByMidi.size;
      this.ready = this.loadedCount > 0;
      this.lastError = "";
    } catch (err) {
      this.lastError = err?.message || String(err);
      this.ready = false;
    }
    return this.getInfo();
  }

  async ensureUnlocked() {
    try {
      const ctx = this._ensureContext();
      if (ctx.state === "suspended") {
        await ctx.resume();
      }
      if (this.buffersByMidi.size === 0) {
        await this.preloadSamples();
      }
      return ctx.state === "running";
    } catch (err) {
      this.lastError = err?.message || String(err);
      return false;
    }
  }

  setVolume(volume) {
    this.masterVolume = Math.max(0.0, Math.min(2.0, Number(volume) || 0));
    this._applyGain();
    return this.masterVolume;
  }

  setMuted(muted) {
    this.muted = Boolean(muted);
    this._applyGain();
    return this.muted;
  }

  trigger(midiNote, velocity = 105) {
    if (this.muted || !this.ctx || !this.compressor) {
      return false;
    }
    if (this.ctx.state === "suspended") {
      this.ctx.resume().catch(() => {});
    }
    const buffer = this.buffersByMidi.get(Number(midiNote));
    if (!buffer) {
      return false;
    }

    const src = this.ctx.createBufferSource();
    src.buffer = buffer;

    // Velocity gain curve with clear minimum floor so light taps remain audible.
    const clampedVel = Math.max(1, Math.min(127, Number(velocity) || 100));
    const gainValue = 0.62 + 0.68 * Math.pow(clampedVel / 127, 0.72);
    const voiceGain = this.ctx.createGain();
    voiceGain.gain.setValueAtTime(gainValue, this.ctx.currentTime);

    src.connect(voiceGain);
    voiceGain.connect(this.compressor);
    src.start(0);
    this.triggeredCount += 1;
    return true;
  }

  async playTestSequence(onNote = null) {
    await this.ensureUnlocked();
    const seq = [
      { midi: 36, velocity: 112, delay: 0 },
      { midi: 38, velocity: 108, delay: 190 },
      { midi: 42, velocity: 98, delay: 380 },
      { midi: 49, velocity: 115, delay: 570 },
    ];
    for (const step of seq) {
      window.setTimeout(() => {
        if (this.trigger(step.midi, step.velocity) && typeof onNote === "function") {
          onNote(step.midi, step.velocity);
        }
      }, step.delay);
    }
  }

  getInfo() {
    const state = this.ctx ? this.ctx.state : "uninitialized";
    return {
      ready: this.ready,
      state,
      sampleCount: this.loadedCount,
      sampleRate: this.ctx ? this.ctx.sampleRate : 48000,
      volume: this.masterVolume,
      muted: this.muted,
      triggeredCount: this.triggeredCount,
      lastError: this.lastError,
    };
  }
}
