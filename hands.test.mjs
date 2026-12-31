import test from 'node:test';
import assert from 'node:assert/strict';
import { PinchTracker, TUNING } from './hands.js';

const ASPECT = 16 / 9, FOCAL = 0.5 / Math.tan(63 * Math.PI / 360), DT = 1 / 30;
const PINCHED = 0.018, OPEN = 0.065; // thumb-index gap in metres
const NONE = { landmarks: [], worldLandmarks: [] };

let seed = 1;
const rand = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
const gauss = () => Math.sqrt(-2 * Math.log(rand())) * Math.cos(2 * Math.PI * rand());

const rotate = ([x, y, z], [rx, ry, rz]) => {
  [y, z] = [y * Math.cos(rx) - z * Math.sin(rx), y * Math.sin(rx) + z * Math.cos(rx)];
  [x, z] = [x * Math.cos(ry) + z * Math.sin(ry), -x * Math.sin(ry) + z * Math.cos(ry)];
  return [x * Math.cos(rz) - y * Math.sin(rz), x * Math.sin(rz) + y * Math.cos(rz), z];
};

// Hand in metres, three.js axes, palm to camera, 9 cm palm; (x, y) is the wrist in the image, normalised.
function hand({ x = 0.5, y = 0.6, gap = OPEN, rot = [0, 0, 0], cm = 50, fist = false, noise = 0 } = {}) {
  const p = [[0, 0, 0], [.03, .02, .01], [.045, .045, .02], [.05, .065, .03], null];
  for (const [kx, ky] of [[.025, .088], [0, .09], [-.02, .085], [-.038, .075]])
    p.push(...(fist
      ? [[kx, ky, 0], [kx, ky + .01, .035], [kx, ky - .01, .04], [kx, ky - .025, .02]]
      : [[kx, ky, 0], [kx, ky + .035, .015], [kx, ky + .055, .025], [kx, ky + .07, .03]]));
  if (fist) p[4] = [p[8][0] - .005, p[8][1], p[8][2] + .018];
  else { p[8] = [.035 , .125, .045]; p[4] = [.035 + gap * .6, .125 - gap * .8, .045]; }
  const pts = p.map(v => rotate(v, rot).map(c => c + gauss() * noise));
  const Z = cm / 100;
  return {
    world: pts.map(([a, b, c]) => ({ x: a, y: -b, z: -c })),
    image: pts.map(([a, b, c]) => ({
      x: x + FOCAL * a / (Z - c) / ASPECT, y: y - FOCAL * b / (Z - c), z: -FOCAL * c / Z / ASPECT })),
  };
}
const frame = (...hands) => ({ landmarks: hands.map(h => h.image), worldLandmarks: hands.map(h => h.world) });
const run = (t, n, make, dt = DT) => Array.from({ length: n }, (_, i) => t.update(make(i), ASPECT, dt));
const count = (frames, key) => frames.flat().filter(h => h[key]).length;
const pinched = (opts = {}) => { // a tracker already holding something
  const t = new PinchTracker();
  run(t, 10, () => frame(hand(opts)));
  const f = run(t, 10, () => frame(hand({ ...opts, gap: PINCHED })));
  assert.equal(count(f, 'justPinched'), 1);
  assert.ok(f.at(-1)[0].pinching);
  return t;
};
const sd = a => { const m = a.reduce((s, v) => s + v) / a.length; return Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / a.length); };

for (const fps of [10, 15, 24, 30, 60, 120]) test(`pinch and release fire once, within 100 ms, at ${fps} fps`, () => {
  const t = new PinchTracker(), n = fps, dt = 1 / fps;
  run(t, n, () => frame(hand({ noise: .001 })), dt);
  for (const [gap, key] of [[PINCHED, 'justPinched'], [OPEN, 'justReleased']]) {
    const f = run(t, n, () => frame(hand({ gap, noise: .001 })), dt);
    assert.equal(count(f, key), 1);
    assert.equal(count(f, key === 'justPinched' ? 'justReleased' : 'justPinched'), 0);
    assert.ok(f.findIndex(h => h[0][key]) * dt <= 0.1001);
  }
});

test('irregular frame times: one pinch, one release', () => {
  const t = new PinchTracker(), all = [];
  for (let i = 0; i < 300; i++)
    all.push(t.update(frame(hand({ gap: i >= 100 && i < 200 ? PINCHED : OPEN, noise: .001 })), ASPECT, .008 + rand() * .09));
  assert.equal(count(all, 'justPinched'), 1);
  assert.equal(count(all, 'justReleased'), 1);
});

test('carrying survives landmark noise and isolated wild frames', () => {
  const t = pinched({ x: .3 });
  const f = run(t, 600, i => frame(hand({ gap: i % 7 === 0 ? .09 : PINCHED + .008, x: .3 + i / 1500, noise: .002 })));
  assert.equal(count(f, 'justReleased'), 0);
  assert.ok(f.every(h => h[0].pinching));
});

test('hysteresis: a gap between the thresholds changes nothing', () => {
  const gap = (TUNING.close + TUNING.open) / 2 * .09;
  assert.equal(count(run(pinched(), 60, () => frame(hand({ gap }))), 'justReleased'), 0);
  const t = new PinchTracker();
  run(t, 10, () => frame(hand()));
  assert.equal(count(run(t, 60, () => frame(hand({ gap }))), 'justPinched'), 0);
});

test('short dropout keeps the hand, its id, its pose and its pinch', () => {
  const t = pinched(), before = t.update(frame(hand({ gap: PINCHED })), ASPECT, DT)[0];
  for (const [h] of run(t, 8, () => NONE)) {
    assert.deepEqual([h.id, h.visible, h.pinching, h.x, h.y], [before.id, false, true, before.x, before.y]);
    assert.deepEqual(h.quat, before.quat);
  }
  const f = run(t, 10, () => frame(hand({ gap: PINCHED, x: .55 })));
  assert.ok(f.every(([h]) => h.id === before.id && h.visible && h.pinching && !h.justPinched));
});

for (const fps of [10, 30, 60]) test(`long dropout releases exactly once after ~0.35 s at ${fps} fps`, () => {
  const f = run(pinched(), fps, () => NONE, 1 / fps), at = f.findIndex(h => h[0]?.justReleased);
  assert.ok(Math.abs((at + 1) / fps - .35) <= 1 / fps + 1e-9);
  assert.equal(count(f, 'justReleased'), 1);
  assert.equal(f[at][0].pinching, false);
  assert.ok(f.slice(0, at).every(h => h[0].pinching) && f.slice(at + 1).every(h => h.length === 0));
});

test('an open hand that vanishes is dropped without a release', () => {
  const t = new PinchTracker();
  run(t, 10, () => frame(hand()));
  const f = run(t, 30, () => NONE);
  assert.equal(count(f, 'justReleased'), 0);
  assert.equal(f.at(-1).length, 0);
});

test('a hand first seen pinched must open before it can pinch', () => {
  const t = new PinchTracker();
  const f = run(t, 30, () => frame(hand({ gap: PINCHED, noise: .001 })));
  assert.equal(count(f, 'justPinched') + count(f, 'pinching'), 0);
  assert.equal(count(run(t, 5, () => frame(hand())), 'justReleased'), 0);
  assert.equal(count(run(t, 5, () => frame(hand({ gap: PINCHED }))), 'justPinched'), 1);
});

test('a fist is not a pinch, though its tips are close', () => {
  const t = new PinchTracker();
  run(t, 10, () => frame(hand()));
  assert.equal(count(run(t, 60, () => frame(hand({ fist: true, noise: .001 }))), 'justPinched'), 0);
});

for (const step of [.01, .05]) test(`two hands crossing keep ids and pinch states, ${step} widths per frame`, () => {
  const t = new PinchTracker();
  const at = (i, gap) => [hand({ x: .2 + i * step, y: .6, gap, noise: .001 }), hand({ x: .8 - i * step, y: .6, noise: .001 })];
  run(t, 5, () => frame(...at(0, OPEN)));
  const start = run(t, 5, () => frame(...at(0, PINCHED))).at(-1);
  const holder = start.find(h => h.pinching).id;
  const f = run(t, Math.round(.6 / step) + 1, i => { const h = at(i, PINCHED); return frame(...(rand() < .5 ? h.reverse() : h)); });
  assert.ok(f.every(hs => hs.length === 2 && hs.every(h => h.pinching === (h.id === holder))));
  const end = f.at(-1);
  assert.ok(end.find(h => h.id === holder).x > .7 && end.find(h => h.id !== holder).x < .4);
});

test('one of two hands vanishing does not disturb the other', () => {
  const t = pinched({ x: .3 }), right = hand({ x: .75 });
  run(t, 5, () => frame(hand({ x: .3, gap: PINCHED }), right));
  const f = run(t, 30, () => frame(right));
  assert.equal(count(f, 'justReleased'), 1);
  assert.equal(f.at(-1).length, 1);
  assert.ok(f.at(-1)[0].x > .7);
});

test('steady when still, little lag when moving', () => {
  const t = new PinchTracker(), raw = [], out = [];
  run(t, 200, () => {
    const h = hand({ noise: .001 });
    raw.push((h.image[4].x + h.image[8].x) / 2);
    return frame(h);
  }).forEach(h => out.push(h[0].x));
  assert.ok(sd(out.slice(30)) < sd(raw.slice(30)) * .6);
  let lag = 0; // sweep at 0.5 widths/s
  for (let i = 1; i <= 25; i++) {
    const h = hand({ x: .3 + i * DT * .5 }), truth = (h.image[4].x + h.image[8].x) / 2;
    if (i === 1) t.reset();
    const got = t.update(frame(h), ASPECT, DT)[0].x;
    if (i > 5) lag = Math.max(lag, truth - got);
  }
  assert.ok(lag / .5 < .02, `lag ${lag / .5 * 1000} ms`);
});

test('depth is right and size survives tilt', () => {
  // Tilting about the wrist really moves the hand's centre nearer or farther, so compare with that.
  for (const cm of [30, 50, 80]) for (const rot of [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1.2, 0], [.7, .7, 1]]) {
    const h = hand({ cm, rot }), truth = cm + 100 * h.world.reduce((s, p) => s + p.z, 0) / 21;
    const { depth } = run(new PinchTracker(), 60, () => frame(h)).at(-1)[0];
    assert.ok(Math.abs(depth / truth - 1) < .12, `${cm} cm, tilt ${rot}: ${depth} vs ${truth}`);
  }
});

test('quat matches the palm and turns continuously through full circles', () => {
  const settle = rot => run(new PinchTracker(), 60, () => frame(hand({ rot }))).at(-1)[0].quat;
  const near = (q, want) => assert.ok(Math.abs(q.reduce((s, v, i) => s + v * want[i], 0)) > .97, `${q}`);
  const s = Math.SQRT1_2;
  near(settle([0, 0, 0]), [0, 0, 0, 1]);
  near(settle([Math.PI / 2, 0, 0]), [s, 0, 0, s]);
  near(settle([0, Math.PI / 2, 0]), [0, s, 0, s]);
  near(settle([0, 0, Math.PI / 2]), [0, 0, s, s]);
  for (const axis of [0, 1, 2]) {
    const t = new PinchTracker();
    let prev;
    run(t, 240, i => frame(hand({ rot: [0, 1, 2].map(a => a === axis ? i * Math.PI / 60 : .2) }))).forEach(([{ quat: q }]) => {
      assert.ok(Math.abs(Math.hypot(...q) - 1) < 1e-9);
      if (prev) assert.ok(q.reduce((s, v, i) => s + v * prev[i], 0) > .99);
      prev = q;
    });
  }
});

test('odd input: null result, zero or missing dt, no world landmarks', () => {
  const t = new PinchTracker();
  assert.deepEqual(t.update(null, ASPECT, DT), []);
  for (const dt of [0, undefined, 5]) {
    const [h] = t.update({ landmarks: [hand().image] }, ASPECT, dt);
    assert.ok([h.x, h.y, h.size, h.depth, ...h.quat].every(Number.isFinite));
    assert.equal(h.points.length, 21);
  }
});
