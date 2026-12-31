// Hand tracking and pinch detection. PinchTracker is pure logic (runs under node);
// createHands feeds it from MediaPipe's HandLandmarker.

const VISION = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/vision_bundle.mjs';
const MODEL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

export const TUNING = {
  // Gaps are thumb tip to index tip over palm length. On real photos a true grip reads anywhere from 0.25 to 0.55
  // depending on hand size in the picture, so the limits adapt to the hand instead of being fixed.
  close: 0.33,       // always a pinch below this...
  closeRatio: 0.62,  // ...or below this share of how wide the fingers were just open...
  closeMax: 0.5,     // ...but never above this
  spread: 0.2,       // released once the gap grows this much beyond the tightest grip...
  holdMin: 0.58, openMax: 0.72, // ...kept within these bounds
  openMin: 0.45,     // a new hand must open this far once before it can pinch
  peakFade: 0.08,    // per second: how fast "just open" is forgotten
  sensitivity: 1,    // user setting; higher pinches more easily
  curl: 0.5,         // index tip to its knuckle / palm length: below this is a fist, which cannot start a pinch
  debounce: 0.025,   // s a change must persist, and always over at least 2 updates
  grace: 0.35,       // s a vanished hand is kept
  palmCm: 9,         // wrist to middle knuckle, average adult
  vfov: 63,          // assumed camera vertical field of view, degrees
};
const FOCAL = 0.5 / Math.tan(TUNING.vfov * Math.PI / 360); // in image heights

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
const len = a => Math.hypot(...a);
const unit = a => { const l = len(a) || 1; return a.map(v => v / l); };
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

// One-Euro filter over a vector: all components share one cutoff, which rises with speed.
class OneEuro {
  constructor(minCutoff, beta, dCutoff = 4) { Object.assign(this, { minCutoff, beta, dCutoff }); }
  next(raw, dt) {
    if (!this.value) { this.speed = raw.map(() => 0); return this.value = raw; }
    const alpha = cutoff => 1 - Math.exp(-2 * Math.PI * cutoff * dt);
    const d = alpha(this.dCutoff);
    this.speed = this.speed.map((s, i) => s + d * ((raw[i] - this.value[i]) / dt - s));
    const a = alpha(this.minCutoff + this.beta * len(this.speed));
    return this.value = this.value.map((v, i) => v + a * (raw[i] - v));
  }
}

// Palm frame: x = pinky to index knuckle, y = wrist to middle knuckle, z = x cross y. w are points in three.js axes.
function palmQuat(w) {
  const y = unit(sub(w[9], w[0]));
  const across = sub(w[5], w[17]), k = dot(across, y);
  const side = across.map((v, i) => v - k * y[i]);
  if (len(side) < 1e-6) return null;
  const x = unit(side), z = cross(x, y);
  // Largest-component form (Shepperd), stable at every orientation.
  const [a, b, c] = [x[0], y[1], z[2]];
  const t = [1 + a - b - c, 1 - a + b - c, 1 - a - b + c, 1 + a + b + c];
  const xy = y[0] + x[1], xz = z[0] + x[2], yz = z[1] + y[2];
  const wx = y[2] - z[1], wy = z[0] - x[2], wz = x[1] - y[0];
  return unit([[t[0], xy, xz, wx], [xy, t[1], yz, wy], [xz, yz, t[2], wz], [wx, wy, wz, t[3]]][t.indexOf(Math.max(...t))]);
}

// Everything measured from one detection. Lengths in `image` are in image heights.
function measure(landmarks, world, aspect) {
  const image = landmarks.map(p => [p.x * aspect, p.y, p.z * aspect]);
  const w = world?.length ? world.map(p => [p.x, -p.y, -p.z]) : image.map(([x, y, z]) => [x, -y, -z]);
  const palm = len(sub(w[9], w[0])) || 1e-6, span = len(sub(image[9], image[0])) || 1e-6;
  // Image spread over world spread: both foreshorten alike, so the scale survives tilting the hand.
  const spread = pts => {
    const mean = i => pts.reduce((s, p) => s + p[i], 0) / pts.length, mx = mean(0), my = mean(1);
    return Math.sqrt(pts.reduce((s, p) => s + (p[0] - mx) ** 2 + (p[1] - my) ** 2, 0));
  };
  return {
    landmarks,
    wrist: image[0],
    mid: [(image[4][0] + image[8][0]) / 2, (image[4][1] + image[8][1]) / 2],
    size: Math.max(1e-4, palm * spread(image) / (spread(w) || 1e-6)),
    // Image and world landmarks err differently on real hands; at true contact at least one of them reads small.
    gap: Math.min(len(sub(image[4], image[8])) / span, len(sub(w[4], w[8])) / palm),
    curl: len(sub(image[8], image[5])) / span,
    quat: palmQuat(w),
  };
}

class Track {
  constructor(id) {
    Object.assign(this, { id, lost: 0, held: 0, frames: 0, armed: false, pinching: false, peak: 0, tight: 0, velocity: [0, 0] });
    this.pos = new OneEuro(1.5, 20);
    this.logSize = new OneEuro(1, 3);
    this.rot = new OneEuro(1.5, 5);
    this.points = Array.from({ length: 21 }, () => new OneEuro(6, 20));
  }

  // Where the wrist should be now, coasting for at most 0.1 s.
  predict(dt) {
    const t = Math.min(dt + this.lost, 0.1);
    return this.wrist.map((v, i) => i < 2 ? v + this.velocity[i] * t : v);
  }

  see(m, aspect, dt) {
    const elapsed = dt + this.lost;
    if (this.wrist) this.velocity = this.velocity.map((v, i) => v + 0.5 * ((m.wrist[i] - this.wrist[i]) / elapsed - v));
    this.wrist = m.wrist;
    this.lost = 0;
    this.aspect = aspect;
    this.pos.next(m.mid, elapsed);
    this.logSize.next([Math.log(m.size)], elapsed);
    const prev = this.rot.value;
    let q = m.quat ?? prev ?? [0, 0, 0, 1];
    if (prev && dot(q, prev) < 0) q = q.map(v => -v); // q and -q are the same rotation: stay on one side
    this.rot.value = unit(this.rot.next(q, elapsed));
    m.landmarks.forEach((p, i) => this.points[i].next([p.x * aspect, p.y, p.z * aspect], elapsed));
    this.pinch(m, dt);
  }

  pinch({ gap, curl }, dt) {
    // An unarmed hand (first seen maybe already pinched) waits for "open" before it may pinch.
    const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v)), wantsOpen = this.pinching || !this.armed;
    this.peak = Math.max(gap, this.peak - TUNING.peakFade * dt);
    if (this.pinching) this.tight = Math.min(this.tight, gap);
    const close = clamp(TUNING.closeRatio * this.peak, TUNING.close, TUNING.closeMax) * TUNING.sensitivity;
    const open = this.pinching ? Math.max(clamp(this.tight + TUNING.spread, TUNING.holdMin, TUNING.openMax), close + 0.08) : TUNING.openMin * TUNING.sensitivity;
    const change = wantsOpen ? gap > open : gap < close && curl > TUNING.curl;
    if (!change) { this.frames = this.held = 0; return; }
    if (this.frames++) this.held += dt;
    if (this.frames < 2 || this.held < TUNING.debounce) return;
    this.frames = this.held = 0;
    if (!this.armed) this.armed = true;
    else { this.setPinching(!this.pinching); this.tight = this.peak = gap; }
  }

  setPinching(on) {
    this.pinching = on;
    this[on ? 'justPinched' : 'justReleased'] = true;
  }

  snapshot() {
    const [x, y] = this.pos.value, size = Math.exp(this.logSize.value[0]);
    return {
      id: this.id, visible: this.lost === 0,
      pinching: this.pinching, justPinched: this.justPinched, justReleased: this.justReleased,
      x: x / this.aspect, y, size, depth: FOCAL * TUNING.palmCm / size,
      quat: [...this.rot.value],
      points: this.points.map(({ value: [px, py, pz] }) => ({ x: px / this.aspect, y: py, z: pz / this.aspect })),
    };
  }
}

export class PinchTracker {
  tracks = [];
  nextId = 1;

  reset() { this.tracks = []; }

  // result: HandLandmarkerResult; aspect: image width / height.
  update(result, aspect, dtSeconds) {
    const dt = Math.min(Math.max(dtSeconds || 0, 0.001), 0.25);
    const seen = (result?.landmarks ?? []).map((l, i) => measure(l, result.worldLandmarks?.[i], aspect));
    for (const t of this.tracks) t.justPinched = t.justReleased = false;

    const match = this.assign(seen, dt);
    const missing = this.tracks.filter(t => !match.includes(t));
    seen.forEach((m, i) => {
      let track = match[i];
      if (!track) {
        track = new Track(this.nextId++);
        track.justPinched = track.justReleased = false;
        this.tracks.push(track);
      }
      track.see(m, aspect, dt);
    });

    const gone = new Set();
    for (const t of missing) {
      t.lost += dt;
      if (t.lost < TUNING.grace) continue;
      gone.add(t);
      if (t.pinching) t.setPinching(false); // reported once below, then dropped
    }
    const hands = this.tracks.filter(t => !gone.has(t) || t.justReleased).map(t => t.snapshot());
    this.tracks = this.tracks.filter(t => !gone.has(t));
    return hands;
  }

  // Cheapest overall pairing of detections to tracks by distance to the predicted wrist (at most a handful of each).
  assign(seen, dt) {
    const cost = seen.map(m => this.tracks.map(t => {
      const p = t.predict(dt);
      return Math.hypot(m.wrist[0] - p[0], m.wrist[1] - p[1]) / Math.min(0.2 + 1.5 * (dt + t.lost), 0.6);
    }));
    const best = (i, used) => {
      if (i === seen.length) return { total: 0, picks: [] };
      const rest = best(i + 1, used);
      let win = { total: rest.total + 1, picks: [null, ...rest.picks] }; // 1 = the gate: farther than this is a new hand
      this.tracks.forEach((t, j) => {
        if (used.includes(t) || cost[i][j] >= 1) return;
        const r = best(i + 1, [...used, t]);
        if (r.total + cost[i][j] < win.total) win = { total: r.total + cost[i][j], picks: [t, ...r.picks] };
      });
      return win;
    };
    return best(0, []).picks;
  }
}

export async function createHands(fileset) {
  const { HandLandmarker } = await import(VISION);
  const create = delegate => HandLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: MODEL, delegate }, runningMode: 'VIDEO', numHands: 2,
  });
  let landmarker;
  try {
    landmarker = await create('GPU');
    // Some GPUs only fail on the first inference, so provoke that here. It also warms up the shaders.
    const blank = Object.assign(document.createElement('canvas'), { width: 64, height: 64 });
    blank.getContext('2d').fillRect(0, 0, 64, 64);
    landmarker.detectForVideo(blank, 0);
  } catch (error) {
    console.warn('Hand tracking: GPU unavailable, using CPU', error);
    try { landmarker?.close(); } catch { /* already broken */ }
    landmarker = await create('CPU');
  }
  const tracker = new PinchTracker();
  let last = 0;
  return {
    update(canvas, timestampMs, dtSeconds) {
      last = Math.max(timestampMs, last + 1); // MediaPipe rejects timestamps that do not increase
      return tracker.update(landmarker.detectForVideo(canvas, last), canvas.width / canvas.height, dtSeconds);
    },
    reset: () => tracker.reset(),
  };
}
