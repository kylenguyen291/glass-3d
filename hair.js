// Haircut try-on: hides the person's own hair, then grows a 3D cut on their head.
// Head space: origin on the bridge of the nose, x to the image right, y up, z toward the camera, in centimetres of an average head.
import * as THREE from 'three';

const MODEL = 'https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite';
const C = [0, 1.8, -9.7], R = [7.6, 9.3, 9.6]; // the cranium as an ellipsoid
const N = 256, HALF = 128;                     // hair mask size, colour fill size
const STEPS = 9;                               // points along one strand

export const COLORS = [
  { id: 'own', name: 'My colour', rgb: null },
  { id: 'black', name: 'Black', rgb: [30, 27, 28] },
  { id: 'brown', name: 'Dark brown', rgb: [62, 42, 32] },
  { id: 'chestnut', name: 'Chestnut', rgb: [108, 64, 40] },
  { id: 'ash', name: 'Ash grey', rgb: [128, 126, 126] },
  { id: 'blond', name: 'Blond', rgb: [190, 152, 98] },
  { id: 'wine', name: 'Wine red', rgb: [96, 28, 38] },
];

const mix = (a, b, t) => a + (b - a) * t;
const clamp = (v, lo = 0, hi = 1) => Math.min(hi, Math.max(lo, v));
const smooth = (lo, hi, v) => { const t = clamp((v - lo) / (hi - lo)); return t * t * (3 - 2 * t); };

// Each cut answers: at this root, how long is the hair and which way does it start (a) and end (b)?
// r: root position. u: 0 on the centre line, 1 at the widest side. f: 1 at the hairline, 0 from the crown back. p: which side the parting is on.
// fade: heights between which the sides go from skin to stubble; max: how dark they get; side: length of the side hair in cm.
const parted = (share) => ({
  parting: share, topWidth: 0.86, fade: [-3.5, 5], max: 0.7, side: 1.5,
  grow(r, u, f, p) {
    const line = p * (1 - 2 * share) * 6.4, s = r[0] > line ? 1 : -1, big = share === 0.5 || s !== p;
    if (share === 0.5) return { line, L: mix(7.5, 10, f), a: [s * 0.75, 0.5, 0.35 * f], b: [s * 0.5, -1, 0.12 * f - 0.25 * (1 - f)], bend: 0.6, lift: 0.55, cling: 0.07 };
    return big
      ? { line, L: mix(7.5, 10, f), a: [s * 0.75, 0.75, 0.3 * f], b: [s * 0.5, -0.9, -0.15 - 0.3 * (1 - f)], bend: 0.65, lift: 0.85, cling: 0.13 }
      : { line, L: mix(4.5, 5.2, f), a: [s * 0.9, 0.2, 0.0], b: [s * 0.4, -1, -0.3], bend: 0.5, lift: 0.35, cling: 0.06 };
  },
});
export const STYLES = [
  { id: 'mohican', name: 'Mohican', vi: 'Mohican', topWidth: 0.5, fade: [-1.5, 6], max: 0.72, side: 0.35,
    grow(r, u, f) { const ridge = 1 - (u / 0.5) ** 2 * 0.55; return { L: mix(3.6, 5.4, f) * ridge, a: [-r[0] * 0.09, 1, 0.16 * f - 0.25 * (1 - f)], b: [-r[0] * 0.13, 1, -0.3], bend: 1, lift: 1.4 }; } },
  { id: 'quiff', name: 'Quiff', vi: 'Vuốt dựng', topWidth: 0.76, fade: [-2, 4.5], max: 0.78, side: 0.6,
    grow(r, u, f) { return { L: mix(3.8, 6.6, f) * (1 - 0.32 * (u / 0.76) ** 2), a: [r[0] * 0.02, 1, 0.5 * f - 0.4 * (1 - f)], b: [0, 0.1 * f, -1], bend: 0.85, lift: 1.1 }; } },
  { id: 'undercut', name: 'Undercut', vi: 'Undercut', topWidth: 0.74, fade: [-1, 7], max: 0.55, side: 0.25,
    grow(r, u, f) { return { L: mix(6.5, 10, f), a: [0, 0.6, -0.45], b: [0, -0.15, -1], bend: 0.45, lift: 0.5 * (1 - 0.5 * (u / 0.74) ** 2), cling: 0.08 }; } },
  { id: 'part46', name: 'Side part 4:6', vi: 'Rẽ ngôi 4/6', ...parted(0.4) },
  { id: 'part37', name: 'Side part 3:7', vi: 'Rẽ ngôi 3/7', ...parted(0.3) },
  { id: 'part55', name: 'Middle part 5:5', vi: 'Rẽ ngôi 5/5', ...parted(0.5) },
];

// ---------- where hair grows ----------
// How far back the hairline sits at each height: forehead corner, temple, sideburn, behind the ear.
function lineZ(y) {
  const pts = [[-6, -13.5], [-3.6, -12.2], [-3.2, -7.2], [0, -6.6], [2.4, -5.4], [4.4, -3.4], [5.7, -1.6], [6.4, 2]];
  if (y <= pts[0][0]) return -99;
  for (let i = 1; i < pts.length; i++) if (y <= pts[i][0]) return mix(pts[i - 1][1], pts[i][1], (y - pts[i - 1][0]) / (pts[i][0] - pts[i - 1][0]));
  return 99;
}
const onScalp = r => r[2] < lineZ(r[1]);
const isTop = (r, style) => r[1] > 5.2 - 0.25 * Math.max(0, -10 - r[2]) && Math.abs(r[0]) / R[0] < style.topWidth && r[2] > -18.6;

function random(seed) { let s = seed; return () => (s = (s * 16807) % 2147483647) / 2147483647; }

// ---------- strands ----------
function growHair(style, { length, volume, flip, density = 1 }) {
  const rnd = random(11), p = flip ? -1 : 1, pos = [], tan = [], info = [], index = [];
  const surface = (d) => [C[0] + d[0] * R[0], C[1] + d[1] * R[1], C[2] + d[2] * R[2]];
  const norm = v => { const l = Math.hypot(...v) || 1; return [v[0] / l, v[1] / l, v[2] / l]; };
  const normal = r => norm([(r[0] - C[0]) / R[0] ** 2, (r[1] - C[1]) / R[1] ** 2, (r[2] - C[2]) / R[2] ** 2]);

  // One path over the head, pushed out wherever it would sink into the skull.
  function path(root, g, hug) {
    const out = [root.slice()], q = root.slice(), a = norm(g.a), b = norm(g.b);
    let d = a.slice();
    for (let i = 1; i < STEPS; i++) {
      const t = i / (STEPS - 1), k = clamp(t / g.bend) ** 1.3;
      const want = norm([mix(a[0], b[0], k), mix(a[1], b[1], k), mix(a[2], b[2], k)]);
      d = norm([mix(d[0], want[0], 0.7), mix(d[1], want[1], 0.7), mix(d[2], want[2], 0.7)]);
      for (let c = 0; c < 3; c++) q[c] += d[c] * g.L / (STEPS - 1);
      const e = [(q[0] - C[0]) / R[0], (q[1] - C[1]) / R[1], (q[2] - C[2]) / R[2]], m = Math.hypot(...e), min = 1 + hug * (0.25 + 0.75 * Math.sin(Math.min(1, t * 1.6) * Math.PI / 2));
      const max = g.cling ? mix(1.55, 1 + g.cling, smooth(0.15, 0.95, t)) : 9; // combed hair falls back against the head
      const to = m < min ? min : m > max ? mix(m, max, 0.75) : m;
      if (to !== m) for (let c = 0; c < 3; c++) q[c] = C[c] + e[c] / m * to * R[c];
      out.push(q.slice());
    }
    return out;
  }
  function strand(line, shade, thick) {
    const base = pos.length / 3;
    for (let i = 0; i < STEPS; i++) {
      const a = line[Math.max(0, i - 1)], b = line[Math.min(STEPS - 1, i + 1)], t = norm([b[0] - a[0], b[1] - a[1], b[2] - a[2]]);
      for (const side of [-1, 1]) { pos.push(...line[i]); tan.push(...t); info.push(side, i / (STEPS - 1), shade, thick); }
      if (i < STEPS - 1) { const k = base + i * 2; index.push(k, k + 1, k + 2, k + 1, k + 3, k + 2); }
    }
  }

  const COUNT = 1700, golden = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < COUNT; i++) { // evenly spread locks over the head
    const y = 1 - (i + 0.5) / COUNT * 2, ring = Math.sqrt(1 - y * y), th = i * golden;
    const root = surface(norm([Math.cos(th) * ring + (rnd() - 0.5) * 0.05, y + (rnd() - 0.5) * 0.05, Math.sin(th) * ring + (rnd() - 0.5) * 0.05]));
    if (!onScalp(root)) continue;
    const f = smooth(-11, -2.5, root[2]), u = Math.abs(root[0]) / R[0], n = normal(root);
    if (isTop(root, style)) {
      const g = style.grow(root, u, f, p), lock = rnd();
      g.L *= length * mix(0.86, 1.1, lock);
      g.a = [g.a[0] + (rnd() - 0.5) * 0.22, g.a[1] * mix(0.55, 1, volume / 1.5), g.a[2] + (rnd() - 0.5) * 0.22];
      g.b = [g.b[0] + (rnd() - 0.5) * 0.2, g.b[1] + (rnd() - 0.5) * 0.16, g.b[2] + (rnd() - 0.5) * 0.2];
      const hug = 0.13 * g.lift * volume, guide = path(root, g, hug), many = Math.round(46 * density);
      for (let j = 0; j < many; j++) {
        const o = [(rnd() - 0.5) * 1.5, (rnd() - 0.5) * 1.1, (rnd() - 0.5) * 1.5];
        const r2 = surface(norm([(root[0] + o[0] - C[0]) / R[0], (root[1] + o[1] - C[1]) / R[1], (root[2] + o[2] - C[2]) / R[2]]));
        if (!onScalp(r2) || lineZ(r2[1]) - r2[2] < rnd() ** 2 * 1.3 || (g.line !== undefined && (r2[0] > g.line) !== (root[0] > g.line))) continue;
        const cut = mix(0.8, 1, rnd()), wig = rnd() * 6.28, amp = 0.1 * rnd(), shift = [r2[0] - root[0], r2[1] - root[1], r2[2] - root[2]];
        const line = [];
        for (let s = 0; s < STEPS; s++) { // hairs in a lock draw together toward the tip
          const t = s / (STEPS - 1) * cut, x = t * (STEPS - 1), k = Math.min(STEPS - 2, Math.floor(x)), fr = x - k, near = 1 - 0.62 * t ** 1.2, w = Math.sin(t * 5 + wig) * amp * t * 2;
          line.push([0, 1, 2].map(c => mix(guide[k][c], guide[k + 1][c], fr) + shift[c] * near + w * (c === 1 ? 0.5 : 1)));
        }
        strand(line, clamp(lock * 0.6 + rnd() * 0.4), 1);
      }
    } else { // short sides, combed down and back
      const up = smooth(style.fade[0], style.fade[1] + 1.5, root[1]);
      const L = style.side * mix(0.25, 1, up) * mix(0.8, 1.15, rnd()) * (style.side > 1 ? length : 1);
      if (L < 0.12) continue;
      for (let j = 0; j < 20 * density; j++) {
        const r2 = surface(norm([(root[0] + (rnd() - 0.5) * 1.2 - C[0]) / R[0], (root[1] + (rnd() - 0.5) * 1.2 - C[1]) / R[1], (root[2] + (rnd() - 0.5) * 1.2 - C[2]) / R[2]]));
        if (!onScalp(r2) || rnd() > 0.25 + up) continue;
        const n2 = normal(r2);
        strand(path(r2, { L, a: [n2[0] * 0.7, n2[1] * 0.4 - 0.35, n2[2] * 0.5 - 0.4], b: [n2[0] * 0.15, -0.8, -0.55], bend: 0.6 }, 0.012 * style.side), rnd(), 0.75);
      }
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute('along', new THREE.Float32BufferAttribute(tan, 3));
  geo.setAttribute('info', new THREE.Float32BufferAttribute(info, 4));
  geo.setIndex(index);
  return geo;
}

const strandMaterial = shared => new THREE.ShaderMaterial({
  uniforms: { ...shared, uWidth: { value: 0.1 } }, side: THREE.DoubleSide, transparent: true,
  vertexShader: `attribute vec3 along; attribute vec4 info; uniform float uWidth;
    varying vec3 vT; varying vec3 vV; varying vec3 vInfo; varying float vDeep; varying vec3 vN;
    void main() {
      vec4 mv = modelViewMatrix * vec4(position, 1.0);
      vT = normalize(mat3(modelViewMatrix) * along); vV = normalize(-mv.xyz);
      vec3 s = cross(vT, vV); float l = length(s); s = l > 0.001 ? s / l : vec3(1.0, 0.0, 0.0);
      mv.xyz += s * info.x * uWidth * info.w * 0.5 * mix(1.0, 0.35, info.y * info.y);
      vec3 e = (position - vec3(${C.map(v => v.toFixed(2))})) / vec3(${R.map(v => v.toFixed(2))});
      vDeep = length(e) - 1.0; vN = normalize(mat3(modelViewMatrix) * normalize(e));
      vInfo = info.yzw; gl_Position = projectionMatrix * mv;
    }`,
  fragmentShader: `uniform vec3 uColor; uniform float uLight;
    varying vec3 vT; varying vec3 vV; varying vec3 vInfo; varying float vDeep; varying vec3 vN;
    float shine(vec3 T, vec3 H, float e) { float d = dot(T, H); return pow(sqrt(max(0.0, 1.0 - d * d)), e); }
    void main() {
      vec3 L = normalize(vec3(0.25, 0.85, 0.55)), T = normalize(vT), H = normalize(L + normalize(vV));
      float d = dot(T, L), lit = sqrt(max(0.0, 1.0 - d * d));
      float wrap = 0.5 + 0.5 * dot(normalize(vN), L);
      float open = smoothstep(-0.02, 0.2, vDeep) * 0.4 + 0.6;           // roots and lower layers sit in shade
      float shade = (0.62 + 0.38 * lit) * mix(0.68, 1.08, wrap) * open * mix(0.72, 1.28, vInfo.y);
      vec3 shifted = normalize(T + normalize(vN) * (vInfo.y - 0.5) * 0.5);
      float s1 = shine(shifted, H, 70.0), s2 = shine(shifted, H, 14.0);
      vec3 col = uColor * shade * 1.25 + uColor * s2 * 0.35 * wrap + vec3(0.85, 0.9, 1.0) * s1 * 0.13 * wrap * open;
      gl_FragColor = vec4(col * uLight, 1.0 - smoothstep(0.82, 1.0, vInfo.x) * 0.7);
    }`,
});

// The scalp under the strands: dark on top, fading through stubble to skin on the sides.
const capMaterial = shared => new THREE.ShaderMaterial({
  uniforms: { ...shared, uFade: { value: new THREE.Vector2() }, uMax: { value: 0.8 }, uTop: { value: 0.7 } },
  transparent: true, depthWrite: false,
  vertexShader: `varying vec3 vP; void main() { vP = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
  fragmentShader: `uniform vec3 uColor; uniform float uLight, uMax, uTop; uniform vec2 uFade, uSize; uniform vec4 uCrop; uniform sampler2D uMask;
    varying vec3 vP;
    float hash(vec3 p) { return fract(sin(dot(p, vec3(127.1, 311.7, 74.7))) * 43758.5453); }
    float line(float y) {
      ${(() => { const p = [[-6, -13.5], [-3.6, -12.2], [-3.2, -7.2], [0, -6.6], [2.4, -5.4], [4.4, -3.4], [5.7, -1.6], [6.4, 2]]; return p.slice(1).map((b, i) => `if (y < ${b[0].toFixed(2)}) return mix(${p[i][1].toFixed(2)}, ${b[1].toFixed(2)}, clamp((y - (${p[i][0].toFixed(2)})) / ${(b[0] - p[i][0]).toFixed(2)}, 0.0, 1.0));`).join('\n      '); })()}
      return 99.0;
    }
    void main() {
      float grain = mix(hash(floor(vP * 19.0)), hash(floor(vP * 9.0 + 3.0)), 0.35), inside = smoothstep(-0.1, 0.7, line(vP.y) - vP.z + (grain - 0.5) * 0.5);
      if (vP.y < -6.0) discard;
      float top = smoothstep(4.6, 6.6, vP.y) * (1.0 - smoothstep(uTop - 0.04, uTop + 0.03, abs(vP.x) / ${R[0].toFixed(1)}));
      float sides = smoothstep(uFade.x, uFade.y, vP.y) * uMax * mix(0.72, 1.12, grain);
      vec2 uv = (vec2(gl_FragCoord.x, uSize.y - gl_FragCoord.y) - uCrop.xy) / uCrop.zw;
      float skin = texture2D(uMask, uv).g;                                 // ears and bare skin stay as they are
      float a = max(top * 0.92, sides * (1.0 - skin)) * inside;
      gl_FragColor = vec4(uColor * mix(0.95, 0.5, top) * uLight, a);
    }`,
});

// Paints over the person's own hair: with skin where the head is, with surroundings elsewhere.
const coverMaterial = (shared, skin) => new THREE.ShaderMaterial({
  uniforms: { ...shared, uFill: skin ? shared.uSkinFill : shared.uOutFill }, transparent: true, depthWrite: false, side: THREE.DoubleSide,
  polygonOffset: skin, polygonOffsetFactor: -1, polygonOffsetUnits: -4,
  vertexShader: skin ? `void main() { gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }` : `void main() { gl_Position = vec4(position.xy * 2.0, 0.9999, 1.0); }`,
  fragmentShader: `uniform vec2 uSize; uniform vec4 uCrop; uniform sampler2D uMask, uFill;
    float hash(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
    void main() {
      vec2 uv = (vec2(gl_FragCoord.x, uSize.y - gl_FragCoord.y) - uCrop.xy) / uCrop.zw;
      if (uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0) discard;
      float a = smoothstep(0.12, 0.45, texture2D(uMask, uv).r);
      if (a < 0.01) discard;
      gl_FragColor = vec4(texture2D(uFill, uv).rgb + (hash(gl_FragCoord.xy) - 0.5) * 0.018, a);
    }`,
});

// Spreads known colours into the gaps: average down to coarse levels, then fill back up.
function spreadColor(rgb, weight, size) {
  const levels = [{ c: rgb, w: weight, s: size }];
  while (levels.at(-1).s > 2) {
    const a = levels.at(-1), s = a.s >> 1, c = new Float32Array(s * s * 3), w = new Float32Array(s * s);
    for (let y = 0; y < s; y++) for (let x = 0; x < s; x++) {
      let W = 0, r = 0, g = 0, b = 0;
      for (const k of [(y * 2) * a.s + x * 2, (y * 2) * a.s + x * 2 + 1, (y * 2 + 1) * a.s + x * 2, (y * 2 + 1) * a.s + x * 2 + 1]) { const v = a.w[k]; W += v; r += a.c[k * 3] * v; g += a.c[k * 3 + 1] * v; b += a.c[k * 3 + 2] * v; }
      const o = y * s + x; if (W > 0) { c[o * 3] = r / W; c[o * 3 + 1] = g / W; c[o * 3 + 2] = b / W; } w[o] = Math.min(1, W);
    }
    levels.push({ c, w, s });
  }
  for (let l = levels.length - 2; l >= 0; l--) {
    const a = levels[l], b = levels[l + 1];
    for (let y = 0; y < a.s; y++) for (let x = 0; x < a.s; x++) {
      const o = y * a.s + x, v = a.w[o]; if (v >= 1) continue;
      const fx = clamp(x / 2 - 0.25, 0, b.s - 1), fy = clamp(y / 2 - 0.25, 0, b.s - 1), x0 = fx | 0, y0 = fy | 0, x1 = Math.min(b.s - 1, x0 + 1), y1 = Math.min(b.s - 1, y0 + 1), tx = fx - x0, ty = fy - y0;
      for (let c = 0; c < 3; c++) {
        const up = mix(mix(b.c[(y0 * b.s + x0) * 3 + c], b.c[(y0 * b.s + x1) * 3 + c], tx), mix(b.c[(y1 * b.s + x0) * 3 + c], b.c[(y1 * b.s + x1) * 3 + c], tx), ty);
        a.c[o * 3 + c] = mix(up, a.c[o * 3 + c], v);
      }
    }
  }
  return levels[0].c;
}

export class HairStudio {
  options = { length: 1, volume: 1, flip: false, hairline: 0, color: 'own' };
  style = null; segmenter = null; own = [30, 27, 28]; ownSeen = 0; ready = false;

  constructor(scene, head, faceGeo, skull) {
    const blank = (n) => { const t = new THREE.DataTexture(new Uint8Array(n * n * 4), n, n); t.minFilter = t.magFilter = THREE.LinearFilter; t.needsUpdate = true; return t; };
    this.shared = {
      uColor: { value: new THREE.Vector3(0.12, 0.1, 0.1) }, uLight: { value: 1 }, uSize: { value: new THREE.Vector2(1, 1) }, uCrop: { value: new THREE.Vector4(0, 0, 1, 1) },
      uMask: { value: blank(N) }, uSkinFill: { value: blank(HALF) }, uOutFill: { value: blank(HALF) },
    };
    this.root = new THREE.Group(); head.add(this.root);
    const ball = new THREE.SphereGeometry(1, 72, 54); ball.scale(...R); ball.translate(...C);
    const add = (parent, geo, mat, order) => { const m = new THREE.Mesh(geo, mat); m.renderOrder = order; m.frustumCulled = false; parent.add(m); return m; };
    const skin = coverMaterial(this.shared, true);
    const block = add(this.root, ball, new THREE.MeshBasicMaterial({ colorWrite: false }), 0); block.scale.setScalar(0.985); block.position.set(C[0] * 0.015, C[1] * 0.015, C[2] * 0.015);
    const paintBall = add(this.root, ball, skin, 0.4); paintBall.scale.copy(block.scale); paintBall.position.copy(block.position);
    this.parts = [block, paintBall,
      add(scene, new THREE.PlaneGeometry(1, 1), coverMaterial(this.shared, false), 0.3),
      add(scene, faceGeo, skin, 0.4)];
    this.paintSkull = add(head, skull.geometry, skin, 0.4); this.parts.push(this.paintSkull);
    this.skull = skull;
    this.cap = add(this.root, ball, capMaterial(this.shared), 0.5);
    this.strands = add(this.root, new THREE.BufferGeometry(), strandMaterial(this.shared), 0.6);
    this.parts.push(this.cap, this.strands);
    this.crop = document.createElement('canvas'); this.crop.width = this.crop.height = N;
    this.ctx = this.crop.getContext('2d', { willReadFrequently: true });
    this.show(false);
  }
  show(on) { for (const p of this.parts) p.visible = on; }

  async load(files, ImageSegmenter) {
    if (this.segmenter) return;
    const make = delegate => ImageSegmenter.createFromOptions(files, { baseOptions: { modelAssetPath: MODEL, delegate }, runningMode: 'VIDEO', outputConfidenceMasks: true, outputCategoryMask: false });
    this.segmenter = await make('GPU').catch(() => make('CPU'));
  }

  setStyle(id) { this.style = STYLES.find(s => s.id === id) ?? null; this.rebuild(); }
  set(options) {
    const old = this.options; this.options = { ...old, ...options };
    if (['length', 'volume', 'flip'].some(k => old[k] !== this.options[k])) this.dirty = true;
  }
  rebuild() {
    this.dirty = false;
    if (!this.style) return;
    this.strands.geometry.dispose();
    this.strands.geometry = growHair(this.style, this.options);
    this.cap.material.uniforms.uFade.value.set(...this.style.fade);
    this.cap.material.uniforms.uMax.value = this.style.max;
    this.cap.material.uniforms.uTop.value = this.style.topWidth;
  }

  // Once per frame, before rendering. face: { x, y, width } in frame pixels; fit: { half, midX, brow } in head space; brow = height of the top of the forehead.
  update(feed, visible, face, fit, light, stamp) {
    const on = !!(this.style && visible);
    if (on && this.dirty) this.rebuild();
    if (on && this.segmenter) {
      if (this.age === undefined || ++this.age >= 3 || !this.wasOn) { this.age = 0; this.read(feed, face, stamp); }
      const size = face.width * 3.3; // between readings the last result travels with the face
      this.shared.uCrop.value.set(face.x - size / 2, face.y - size * 0.47, size, size);
    }
    this.wasOn = on;
    this.show(on);
    if (!on) return;
    const sx = fit.half / 7.66, sy = fit.brow / 5;
    this.root.scale.set(sx, clamp(sy, sx * 0.85, sx * 1.2), sx);
    this.root.position.set(fit.midX, this.options.hairline / 10, 0);
    this.paintSkull.scale.copy(this.skull.scale); this.paintSkull.position.copy(this.skull.position);
    const rgb = COLORS.find(c => c.id === this.options.color)?.rgb ?? this.own;
    this.shared.uColor.value.set(...rgb.map(v => v / 255));
    this.shared.uLight.value = this.options.color === 'own' ? 1 : light;
    this.shared.uSize.value.set(feed.width, feed.height);
  }

  read(feed, face, stamp) {
    const size = face.width * 3.3, x0 = face.x - size / 2, y0 = face.y - size * 0.47;
    this.ctx.fillStyle = '#808080'; this.ctx.fillRect(0, 0, N, N);
    this.ctx.drawImage(feed, x0, y0, size, size, 0, 0, N, N);
    const px = this.ctx.getImageData(0, 0, N, N).data;
    let hair, skin;
    this.segmenter.segmentForVideo(this.crop, stamp, r => { hair = r.confidenceMasks[1].getAsFloat32Array().slice(); skin = r.confidenceMasks[3].getAsFloat32Array().slice(); r.confidenceMasks.forEach(m => m.close()); });
    if (!hair) return;
    { // thin strands over the forehead are often read as skin: anything much darker than the skin there is hair
      const lum = o => px[o * 4] * 0.3 + px[o * 4 + 1] * 0.59 + px[o * 4 + 2] * 0.11, seen = [];
      for (let o = 0; o < N * N; o += 11) if (skin[o] > 0.7) seen.push(lum(o));
      seen.sort((p, q) => p - q);
      const dark = (seen[seen.length >> 1] ?? 0) * 0.8, k = N / size, bottom = Math.round((face.y - y0 - face.width * 0.2) * k), cx = (face.x - x0) * k, half = face.width * 0.5 * k;
      for (let y = 0; y < bottom; y++) for (let x = Math.max(0, Math.round(cx - half)); x < Math.min(N, cx + half); x++) { const o = y * N + x; if (skin[o] > 0.2 && lum(o) < dark) hair[o] = 1; }
    }

    // Mask texture: hair grown by two pixels so no fringe of old hair is left.
    const mask = this.shared.uMask.value, md = mask.image.data, grown = new Float32Array(N * N);
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { const o = y * N + x; grown[o] = Math.max(hair[o], hair[y * N + Math.max(0, x - 2)], hair[y * N + Math.min(N - 1, x + 2)]); }
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { const o = y * N + x; md[o * 4] = Math.max(grown[o], grown[Math.max(0, y - 2) * N + x], grown[Math.min(N - 1, y + 2) * N + x]) * 255; md[o * 4 + 1] = skin[o] * 255; md[o * 4 + 3] = 255; }
    mask.needsUpdate = true;

    // Typical skin brightness, so brows, eyes and shadows are not smeared over the forehead.
    const tones = []; let hr = 0, hg = 0, hb = 0, hn = 0;
    for (let o = 0; o < N * N; o += 7) {
      const l = px[o * 4] * 0.3 + px[o * 4 + 1] * 0.59 + px[o * 4 + 2] * 0.11;
      if (skin[o] > 0.7) tones.push(l);
      if (hair[o] > 0.8) { hr += px[o * 4]; hg += px[o * 4 + 1]; hb += px[o * 4 + 2]; hn++; }
    }
    tones.sort((a, b) => a - b);
    const mid = tones[tones.length >> 1] ?? 128;
    if (hn > 60) { const k = this.ownSeen++ < 10 ? 0.4 : 0.03; this.own = [hr / hn, hg / hn, hb / hn].map((v, i) => mix(this.own[i], v, k)); }

    const sc = new Float32Array(HALF * HALF * 3), sw = new Float32Array(HALF * HALF), oc = new Float32Array(HALF * HALF * 3), ow = new Float32Array(HALF * HALF);
    for (let y = 0; y < HALF; y++) for (let x = 0; x < HALF; x++) {
      const h = y * HALF + x, o = y * 2 * N + x * 2, l = px[o * 4] * 0.3 + px[o * 4 + 1] * 0.59 + px[o * 4 + 2] * 0.11, old = md[o * 4] / 255;
      const inFrame = x0 + x / HALF * size >= 0 && x0 + x / HALF * size < feed.width && y0 + y / HALF * size >= 0 && y0 + y / HALF * size < feed.height;
      for (let c = 0; c < 3; c++) sc[h * 3 + c] = oc[h * 3 + c] = px[o * 4 + c];
      sw[h] = skin[o] > 0.7 && old < 0.05 && Math.abs(l - mid) < mid * 0.22 ? 1 : 0;
      ow[h] = inFrame && skin[o] < 0.05 && old < 0.05 ? 1 : 0;
    }
    for (const [tex, c, w] of [[this.shared.uSkinFill.value, sc, sw], [this.shared.uOutFill.value, oc, ow]]) {
      const f = spreadColor(c, w, HALF), d = tex.image.data;
      for (let i = 0; i < HALF * HALF; i++) { d[i * 4] = f[i * 3]; d[i * 4 + 1] = f[i * 3 + 1]; d[i * 4 + 2] = f[i * 3 + 2]; d[i * 4 + 3] = 255; }
      tex.needsUpdate = true;
    }
  }
}

// Small pictures of each cut for the buttons.
export function drawThumbnails(width = 220, height = 170) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
  renderer.setSize(width, height, false);
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(24, width / height, 1, 200), group = new THREE.Group();
  camera.position.set(0, 4, 62); camera.lookAt(0, 0.5, -7);
  group.rotation.y = 0.55; group.position.set(4.5, 0, -5); scene.add(group);
  const skin = new THREE.MeshLambertMaterial({ color: '#d8b49c' }), part = (sx, sy, sz, x, y, z) => { const m = new THREE.Mesh(new THREE.SphereGeometry(1, 40, 30), skin); m.scale.set(sx, sy, sz); m.position.set(x, y, z); group.add(m); };
  part(...R.map(v => v * 0.985), ...C); part(6.3, 9.6, 7.2, 0, -4, -7.6); part(1, 1.9, 1.3, 0, -3, 0); part(0.9, 2.6, 1.7, 7.4, -2, -8.6); part(0.9, 2.6, 1.7, -7.4, -2, -8.6); part(4.4, 9, 4.6, 0, -14, -10);
  scene.add(new THREE.HemisphereLight('#ffffff', '#8a7a72', 2.4)); const sun = new THREE.DirectionalLight('#fff', 1.2); sun.position.set(1, 2, 3); scene.add(sun);
  const none = new THREE.DataTexture(new Uint8Array(4), 1, 1); none.needsUpdate = true;
  const shared = { uColor: { value: new THREE.Vector3(0.17, 0.13, 0.11) }, uLight: { value: 1 }, uSize: { value: new THREE.Vector2(width, height) }, uCrop: { value: new THREE.Vector4(0, 0, 1, 1) }, uMask: { value: none } };
  const ball = new THREE.SphereGeometry(1, 72, 54); ball.scale(...R); ball.translate(...C);
  const cap = new THREE.Mesh(ball, capMaterial(shared)), strands = new THREE.Mesh(new THREE.BufferGeometry(), strandMaterial(shared)); strands.renderOrder = 1; strands.frustumCulled = false;
  strands.material.uniforms.uWidth.value = 0.16; group.add(cap, strands);
  const out = {};
  for (const s of STYLES) {
    strands.geometry.dispose(); strands.geometry = growHair(s, { length: 1, volume: 1, flip: false, density: 0.6 });
    cap.material.uniforms.uFade.value.set(...s.fade); cap.material.uniforms.uMax.value = s.max; cap.material.uniforms.uTop.value = s.topWidth;
    renderer.render(scene, camera);
    const c = document.createElement('canvas'); c.width = width; c.height = height; c.getContext('2d').drawImage(renderer.domElement, 0, 0); out[s.id] = c;
  }
  strands.geometry.dispose(); ball.dispose(); renderer.dispose(); renderer.forceContextLoss();
  return out;
}
