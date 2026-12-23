// The live version of GunChamber's shots: the same mixing as LiveShot and LiveMixer in gunsound_prototype.cpp.
// Runs on the browser's audio thread. The echo itself is two convolvers in the page, between LiveShots and LiveFinish.
{
const PART = 0.65, REST = 0.119427, RATE = 48000, ROUGH = 4;
class Soften { // the recorder's treble loss
  constructor(c) { this.c = c; this.a = this.b = 0; }
  run(x) { const c = this.c, y = c.b0 * x + this.a; this.a = c.b1 * x - c.a1 * y + this.b; this.b = c.b2 * x - c.a2 * y; return y; }
}
// Mixes every shot in flight. Channels out: long echo, short echo, dry sound.
class LiveShots {
  constructor() { this.guns = {}; this.shots = []; this.waiting = []; }
  tell(m) {
    if (m.gun) this.guns[m.gun] = { ...m, n: m.data.length / (2 + ROUGH) };
    if (m.fire) this.waiting.push(m);
    if (m.clear) { this.waiting = []; this.shots = []; }
  }
  roll() { // picks two examples of what differs between shots, and how to blend them
    const one = Math.floor(Math.random() * ROUGH), two = (one + 1 + Math.floor(Math.random() * (ROUGH - 1))) % ROUGH;
    const turn = 0.5 * Math.random() * Math.PI, loud = 10 ** (0.03 * (Math.random() - 0.5));
    return { pick: [one, two], much: [1.155 * loud * Math.cos(turn), 1.155 * loud * Math.sin(turn)], loud };
  }
  process(out, n, frame) {
    this.waiting = this.waiting.filter(w => {
      const wait = Math.max(0, Math.round(w.at * RATE) - frame);
      if (wait >= n) return true;
      if (this.guns[w.fire]) this.shots.push({ g: this.guns[w.fire], at: 0, wait, ...(w.roll || this.roll()) });
      return false;
    });
    const [longEcho, shortEcho, dry] = out;
    for (const s of this.shots) {
      const { g, pick, much: m, loud } = s, d = g.data, N = g.n, echo = g.rings ? longEcho : shortEcho, send = loud * g.send;
      const a = (2 + pick[0]) * N, b = (2 + pick[1]) * N;
      for (let i = s.wait; i < n && s.at < N; i++, s.at++) {
        const t = s.at;
        dry[i] += loud * d[t] + m[0] * d[a + t] + m[1] * d[b + t];
        echo[i] += send * d[N + t];
      }
      s.wait = 0;
    }
    this.shots = this.shots.filter(s => s.at < s.g.n);
  }
}
// Overload, compression and clipping of the echo, then the dry sound on top. Channels in: echo left, echo right, dry.
class LiveFinish {
  constructor(c) { this.c = c; this.level = 0; this.soft = [new Soften(c), new Soften(c)]; this.up = Math.exp(-1 / (0.0015 * RATE)); this.down = Math.exp(-1 / (0.11 * RATE)); }
  process(input, out, n) {
    const { finish, loudness } = this.c, [L, R, dry] = input;
    for (let i = 0; i < n; i++) {
      const l = this.soft[0].run(Math.tanh(L[i] + 0.12) - REST), r = this.soft[1].run(Math.tanh(R[i] + 0.12) - REST);
      const now = Math.max(1.5 * Math.abs(dry[i]), Math.abs(l), Math.abs(r)), k = now > this.level ? this.up : this.down;
      this.level = k * this.level + (1 - k) * now + 1e-20;
      const g = finish * Math.max(1, this.level / 0.06) ** (1 / 3.6 - 1);
      out[0][i] = Math.tanh(l * g) * loudness * PART + dry[i]; out[1][i] = Math.tanh(r * g) * loudness * PART + dry[i];
    }
  }
}
globalThis.LiveShots = LiveShots; globalThis.LiveFinish = LiveFinish;
if (typeof registerProcessor === "function") {
  registerProcessor("live-shots", class extends AudioWorkletProcessor {
    constructor(o) { super(); this.core = new LiveShots(); this.port.onmessage = e => this.core.tell(e.data); }
    process(_, outs) { this.core.process(outs[0], outs[0][0].length, currentFrame); return true; }
  });
  registerProcessor("live-finish", class extends AudioWorkletProcessor {
    constructor(o) { super(); this.core = new LiveFinish(o.processorOptions); this.none = new Float32Array(128); }
    process(ins, outs) { const i = ins[0]; this.core.process([0, 1, 2].map(k => i[k] || this.none), outs[0], outs[0][0].length); return true; }
  });
}
}
