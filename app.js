import * as THREE from 'three';
import { FaceLandmarker, FilesetResolver, ImageSegmenter } from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/vision_bundle.mjs';
import { HairStudio, STYLES, COLORS, drawThumbnails } from './hair.js';
import { prepareGlasses, prepareArm, sampleFrames } from './glasses.js';

const $ = id => document.getElementById(id);
const FLIGHT_MM = 147;     // overall width of the sample pair, from DITA's product page
const FOV = 63;            // the camera angle MediaPipe assumes for its head pose
const IRIS_CM = 1.17;      // human irises are all close to 11.7 mm wide: our ruler
const BRIDGE = 168;        // landmark on the bridge of the nose
const BRIDGE_CANON = new THREE.Vector3(0, 3.27, 5.24); // same point in MediaPipe's head model

// ---------- scene ----------
const view = $('view');
const renderer = new THREE.WebGLRenderer({ canvas: view, antialias: true, stencil: true });
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(FOV, 16 / 9, 1, 500);
const feed = document.createElement('canvas'), feedCtx = feed.getContext('2d', { willReadFrequently: true });
let feedTex = null;

// Invisible copy of the head. It hides whatever part of the glasses is behind it.
const occluderMat = new THREE.MeshBasicMaterial({ colorWrite: false, side: THREE.DoubleSide });
const faceGeo = new THREE.BufferGeometry();
faceGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(478 * 3), 3));
// The face also marks its pixels, so the glasses' shadow lands on skin and never on the wall.
const faceMesh = new THREE.Mesh(faceGeo, new THREE.MeshBasicMaterial({ colorWrite: false, side: THREE.DoubleSide, stencilWrite: true, stencilRef: 1, stencilZPass: THREE.ReplaceStencilOp, stencilZFail: THREE.ReplaceStencilOp }));
faceMesh.frustumCulled = false; faceMesh.renderOrder = 0;
const skull = new THREE.Mesh(new THREE.SphereGeometry(1, 32, 24), occluderMat);
skull.renderOrder = 0;

const head = new THREE.Group();
head.add(skull);
const world = new THREE.Group();
world.add(faceMesh, head); world.visible = false;
scene.add(world);

const ARM_FADE = (() => { // arms fade out where the ear and hair would cover them
  const c = document.createElement('canvas'); c.width = 64; c.height = 1;
  const g = c.getContext('2d'), t = g.createLinearGradient(0, 0, 64, 0);
  t.addColorStop(0, '#fff'); t.addColorStop(0.8, '#fff'); t.addColorStop(1, '#000');
  g.fillStyle = t; g.fillRect(0, 0, 64, 1);
  return new THREE.CanvasTexture(c);
})();
const armGeo = new THREE.BoxGeometry(1, 1, 1);
{ // unit box from z=0 to z=1; u follows its length on every side
  armGeo.translate(0, 0, 0.5);
  const p = armGeo.attributes.position, uv = armGeo.attributes.uv;
  for (let i = 0; i < p.count; i++) uv.setXY(i, p.getZ(i), 0.5);
}

const hair = new HairStudio(world, head, faceGeo, skull);

// The shop table: a counter across the bottom of the picture.
// It sits high enough that your palm stays in the picture when you reach for a pair.
const TABLE_Y = -12.7, TABLE_Z = -33;
const ANY_FRONT = 19; // layers from here on ignore the face's depth
const table = (() => {
  const c = document.createElement('canvas'); c.width = 4; c.height = 128;
  const g = c.getContext('2d'), t = g.createLinearGradient(0, 0, 0, 128);
  t.addColorStop(0, '#fbfaf7'); t.addColorStop(0.05, '#d9dcd8'); t.addColorStop(1, '#eceeea');
  g.fillStyle = t; g.fillRect(0, 0, 4, 128);
  const map = new THREE.CanvasTexture(c); map.colorSpace = THREE.SRGBColorSpace;
  const m = new THREE.Mesh(new THREE.PlaneGeometry(240, 26), new THREE.MeshBasicMaterial({ map, transparent: true, opacity: 0.95, depthWrite: false }));
  m.rotation.x = -Math.PI / 2; m.position.set(0, TABLE_Y, -29); m.renderOrder = 20;
  scene.add(m);
  // Start a fresh depth layer before the table (so the face can't hide it) and before held pairs (so only the near finger does).
  for (const order of [ANY_FRONT - 1, 37]) {
    const wipe = new THREE.Mesh(new THREE.PlaneGeometry(0.01, 0.01), new THREE.MeshBasicMaterial({ transparent: true, colorWrite: false, depthWrite: false }));
    wipe.position.z = -50; wipe.renderOrder = order; wipe.frustumCulled = false;
    wipe.onBeforeRender = r => { r.state.buffers.depth.setMask(true); r.clearDepth(); }; // clearing obeys the last mask set
    scene.add(wipe);
  }
  return m;
})();
const spotTex = (() => {
  const c = document.createElement('canvas'); c.width = c.height = 64;
  const g = c.getContext('2d'), t = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  t.addColorStop(0, 'rgba(20,28,26,.45)'); t.addColorStop(1, 'rgba(20,28,26,0)');
  g.fillStyle = t; g.fillRect(0, 0, 64, 64);
  return new THREE.CanvasTexture(c);
})();

// ---------- state ----------
let landmarker = null, hands = null, source = null, stream = null, mirror = false, current = null, lastTime = -1, stamp = 0;
let unit = 1;              // scene units per real centimetre
let irisSamples = [], faceWidths = [], lost = 0;
const catalog = [], grips = new Map(); // grips: which hand holds which pair
let everWorn = false;
const fit = { eyeY: 0, ears: [[-7, 0, -7], [7, 0, -7]] };

// One Euro filter: steady when you hold still, quick when you move.
class Smooth {
  constructor(minCut, beta) { this.m = minCut; this.b = beta; this.x = null; this.dx = 0; }
  reset() { this.x = null; this.dx = 0; }
  next(v, dt) {
    if (this.x === null) { this.x = v; return v; }
    const a = c => 1 / (1 + 1 / (2 * Math.PI * c * dt));
    this.dx += a(1) * ((v - this.x) / dt - this.dx);
    this.x += a(this.m + this.b * Math.abs(this.dx)) * (v - this.x);
    return this.x;
  }
}
const sPos = [0, 1, 2].map(i => new Smooth(i === 2 ? 0.8 : 2, 0.6));
const sFace = Array.from({ length: 7 }, () => new Smooth(0.6, 0.1)); // eye height, then each ear x/y/z
const sBrow = new Smooth(0.6, 0.1);
const quat = new THREE.Quaternion(); let quatReady = false;
function resetTracking() {
  [...sPos, ...sFace, sBrow].forEach(s => s.reset()); quatReady = false;
  irisSamples = []; faceWidths = []; unit = 1;
}

// ---------- glasses model ----------
function tex(canvas) {
  const t = new THREE.CanvasTexture(canvas);
  t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8;
  return t;
}
// A 1-wide sheet, bent back toward the temples like a real frame front.
function sheet(ratio, pad = 0) {
  const w = 1 + pad * 2, h = 1 / ratio + pad * 2;
  const g = new THREE.PlaneGeometry(w, h, 40, 1), p = g.attributes.position;
  for (let i = 0; i < p.count; i++) p.setZ(i, -0.05 * (2 * p.getX(i)) ** 2);
  return g;
}
const ORDER = { worn: 0, table: 20, held: 40 };
function buildModel(d) {
  const root = new THREE.Group(), front = new THREE.Group(), geo = sheet(d.ratio), frameTex = tex(d.frame), lit = [];
  const put = (mesh, order) => { mesh.userData.order = order; mesh.frustumCulled = false; return mesh; };
  const shadow = put(new THREE.Mesh(sheet(d.ratio, d.pad), new THREE.MeshBasicMaterial({ map: tex(d.shadow), transparent: true, opacity: 0.3, depthWrite: false, stencilWrite: true, stencilRef: 1, stencilFunc: THREE.EqualStencilFunc, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -200 })), 1);
  shadow.position.set(0, -0.022, -0.03);
  front.add(shadow);
  // Several slices stacked front to back give the rim real thickness when you turn.
  const SLICES = 9, THICK = 0.024;
  for (let i = 0; i < SLICES; i++) {
    const isFront = i === SLICES - 1;
    const m = new THREE.MeshBasicMaterial({ map: frameTex, transparent: true, alphaTest: isFront ? 0.02 : 0.5, side: THREE.DoubleSide });
    m.userData.shade = isFront ? 1 : 0.6;
    const s = put(new THREE.Mesh(geo, m), 4 + i);
    s.position.z = -THICK * (1 - i / (SLICES - 1));
    front.add(s); lit.push(m);
  }
  // Tinted glass darkens what is behind it (multiply), then adds a faint sheen of its own.
  const lensTex = tex(d.lens), glass = o => new THREE.MeshBasicMaterial({ map: lensTex, transparent: true, depthWrite: false, side: THREE.DoubleSide, ...o });
  const lens = glass({ premultipliedAlpha: true, blending: THREE.CustomBlending, blendSrc: THREE.DstColorFactor, blendDst: THREE.OneMinusSrcAlphaFactor });
  const sheen = glass({});
  for (const m of [lens, sheen]) {
    const mesh = put(new THREE.Mesh(geo, m), 3);
    mesh.position.z = -THICK / 2; mesh.visible = d.kind !== 'none' && (m === lens || d.kind === 'tinted');
    front.add(mesh);
  }
  const arms = [-1, 1].map(() => {
    const m = new THREE.MeshBasicMaterial({ color: new THREE.Color().setRGB(...d.armColor.map(v => v / 255), THREE.SRGBColorSpace), alphaMap: ARM_FADE, transparent: true });
    m.userData.shade = 0.85; m.userData.base = m.color.clone();
    const a = put(new THREE.Mesh(armGeo, m), 2);
    root.add(a); lit.push(m);
    return a;
  });
  front.rotation.x = 0.07; // lower rim leans toward the cheeks, as on real frames
  root.add(front);
  const spot = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial({ map: spotTex, transparent: true, depthWrite: false }));
  spot.rotation.x = -Math.PI / 2; spot.renderOrder = 21;
  scene.add(root, spot);
  return { root, front, arms, lit, lens, sheen, shadow, spot };
}
// Swaps the plain bars for the real arms cut from a side photo.
function attachArm(item, arm) {
  const m = item.model;
  for (const a of m.arms) { m.root.remove(a); a.traverse(o => { if (o.isMesh) { if (o.geometry !== armGeo) o.geometry.dispose(); m.lit.splice(m.lit.indexOf(o.material), 1); o.material.dispose(); } }); }
  const map = tex(arm.image), fade = ARM_FADE.clone(); fade.needsUpdate = true;
  const geo = new THREE.BufferGeometry(), up = arm.hinge, down = arm.hinge - 1; // z: hinge to tip, y: around the hinge
  geo.setAttribute('position', new THREE.Float32BufferAttribute([0, up, 0, 0, up, 1, 0, down, 0, 0, down, 1], 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute([0, 1, 1, 1, 0, 0, 1, 0], 2));
  geo.setIndex([0, 2, 1, 1, 2, 3]);
  const LAYERS = 7;
  m.arms = [0, 1].map(() => {
    const g = new THREE.Group();
    for (let i = 0; i < LAYERS; i++) {
      const outer = i === 0 || i === LAYERS - 1;
      const mat = new THREE.MeshBasicMaterial({ map, alphaMap: fade, transparent: true, alphaTest: outer ? 0.05 : 0.5, side: THREE.DoubleSide });
      mat.userData.shade = outer ? 1 : 0.6;
      const layer = new THREE.Mesh(geo, mat);
      layer.position.x = (i / (LAYERS - 1) - 0.5) * 0.14; layer.userData.order = 2; layer.frustumCulled = false;
      g.add(layer); m.lit.push(mat);
    }
    m.root.add(g);
    return g;
  });
  m.arm = arm; m.fade = fade;
  setOrder(item);
}
function setOrder(item, layer = item.mode) {
  const base = ORDER[layer];
  item.model.root.traverse(o => { if (o.isMesh) o.renderOrder = base + 1 + o.userData.order; });
  item.model.shadow.visible = layer === 'worn';
}

// ---------- the pairs ----------
// Each pair is on the table, held, or worn. It glides to its new place, then follows it exactly.
function setMode(item, mode, seconds) {
  if (mode === 'worn') for (const o of catalog) if (o !== item && o.mode === 'worn') setMode(o, 'table', 0.5);
  item.rising = item.mode === 'table' && mode === 'worn'; // stay in front of the counter until clear of it
  item.mode = mode; item.t = 0; item.dur = seconds;
  item.from = { pos: item.pos.clone(), quat: item.quat.clone(), scale: item.scale };
  setOrder(item, item.rising ? 'table' : mode);
  if (mode === 'worn') everWorn = true;
  if (mode !== 'table') activate(item);
  markWorn();
}
function markWorn() { for (const i of catalog) i.button.setAttribute('aria-pressed', i.mode === 'worn'); }
function activate(item) {
  current = item;
  $('adjustName').textContent = item ? item.name : 'No pair selected';
  $('remove').disabled = !item;
  if (item) {
    $('width').value = item.width; $('tint').value = item.tint;
    $('tint').disabled = item.data.kind === 'none';
    note(item.data.warnings.join(' '));
  }
  showControls(); showFit();
}
function addGlasses(image, name, width = 140, data = prepareGlasses(image)) {
  const item = { name, data, width, tint: data.kind === 'tinted' ? 100 : 5, model: buildModel(data), mode: 'table', t: 1, dur: 1, lift: 0, near: 0,
    pos: new THREE.Vector3(0, TABLE_Y + 14, TABLE_Z), quat: new THREE.Quaternion(), scale: 0.6 };
  catalog.push(item);
  const b = document.createElement('button'), c = document.createElement('canvas'), label = document.createElement('span');
  c.width = data.frame.width; c.height = data.frame.height;
  const g = c.getContext('2d');
  if (data.kind === 'tinted') g.drawImage(data.lens, 0, 0);
  g.drawImage(data.frame, 0, 0);
  label.textContent = name; b.title = name; b.append(c, label);
  b.onclick = () => item.mode === 'worn' ? setMode(item, 'table', 0.5) : setMode(item, 'worn', 0.6);
  item.button = b; $('frames').append(b);
  setMode(item, 'table', 0.6);
  return item;
}
function removeGlasses(item) {
  catalog.splice(catalog.indexOf(item), 1); item.button.remove();
  for (const [k, g] of grips) if (g.item === item) grips.delete(k);
  scene.remove(item.model.root, item.model.spot);
  item.model.root.traverse(o => { if (o.isMesh) { if (o.geometry !== armGeo) o.geometry.dispose(); o.material.map?.dispose(); o.material.dispose(); } });
  activate(catalog.find(i => i.mode === 'worn') || catalog[0] || null);
}
function note(text) { $('note').textContent = text; $('note').hidden = !text; }

// ---------- per-frame work ----------
const local = new THREE.Vector3(), pts = Array.from({ length: 478 }, () => new THREE.Vector3());
const mat = new THREE.Matrix4(), rot = new THREE.Quaternion(), inv = new THREE.Quaternion(), tmpP = new THREE.Vector3(), tmpS = new THREE.Vector3();
const median = a => [...a].sort((x, y) => x - y)[a.length >> 1];

function track(result, dt) {
  const lm = result.faceLandmarks?.[0], m = result.facialTransformationMatrixes?.[0];
  if (!lm || !m) {
    if ((lost += dt) > (grips.size ? 1 : 0.3)) { /* a hand carrying glasses may cover the face for a moment */ world.visible = false; quatReady = false; sPos.forEach(s => s.reset()); }
    return;
  }
  lost = 0;
  mat.fromArray(m.data); mat.decompose(tmpP, rot, tmpS);
  const depth = -local.copy(BRIDGE_CANON).applyMatrix4(mat).z;
  const tan = Math.tan(FOV * Math.PI / 360), aspect = feed.width / feed.height, span = 2 * depth * tan * aspect;

  // Put every landmark in 3D so that it lands exactly on the same pixel of the video.
  const attr = faceGeo.attributes.position;
  for (let i = 0; i < 478; i++) {
    const z = depth + (lm[i].z - lm[BRIDGE].z) * span;
    pts[i].set((lm[i].x * 2 - 1) * z * tan * aspect, (1 - lm[i].y * 2) * z * tan, -z);
    attr.setXYZ(i, pts[i].x, pts[i].y, pts[i].z - 0.35);
  }
  attr.needsUpdate = true;

  const b = pts[BRIDGE];
  head.position.set(sPos[0].next(b.x, dt), sPos[1].next(b.y, dt), sPos[2].next(b.z, dt));
  if (!quatReady) { quat.copy(rot); quatReady = true; }
  else quat.slerp(rot, Math.min(1, dt * (10 + 260 * quat.angleTo(rot))));
  head.quaternion.copy(quat);

  // Measure in the head's own axes.
  inv.copy(rot).invert();
  const toHead = i => local.copy(pts[i]).sub(b).applyQuaternion(inv);
  let eye = 0; for (const i of [33, 133, 362, 263]) eye += toHead(i).y / 4;
  const eyeY = sFace[0].next(eye, dt);
  const ears = [234, 454].map((i, k) => { toHead(i); return ['x', 'y', 'z'].map((ax, j) => sFace[1 + k * 3 + j].next(local[ax], dt)); });

  const yaw = Math.abs(new THREE.Euler().setFromQuaternion(rot, 'YXZ').y);
  if (yaw < 0.22) {
    const iris = (pts[469].distanceTo(pts[471]) + pts[474].distanceTo(pts[476])) / 2;
    irisSamples.push(iris / IRIS_CM); if (irisSamples.length > 90) irisSamples.shift();
    faceWidths.push(pts[234].distanceTo(pts[454])); if (faceWidths.length > 90) faceWidths.shift();
    unit += (THREE.MathUtils.clamp(median(irisSamples), 0.75, 1.35) - unit) * Math.min(1, dt * 4);
  }

  const halfFace = (ears[1][0] - ears[0][0]) / 2, midX = (ears[1][0] + ears[0][0]) / 2, earZ = (ears[0][2] + ears[1][2]) / 2;
  skull.scale.set(Math.abs(halfFace) * 0.93, 10, 7.5);
  skull.position.set(midX, eyeY + 0.5, earZ - 2);
  fit.eyeY = eyeY; fit.ears = ears;
  fit.half = Math.abs(halfFace); fit.midX = midX; fit.brow = sBrow.next(toHead(10).y, dt);
  fit.face = { x: lm[BRIDGE].x * feed.width, y: lm[BRIDGE].y * feed.height, width: fit.half * 2 / span * feed.width };
  world.visible = true;
}

// ---------- picking up and putting on ----------
const TAN = Math.tan(FOV * Math.PI / 360);
const LEVEL = new THREE.Quaternion(), FWD = new THREE.Vector3(0, 0, 1);
const goal = { pos: new THREE.Vector3(), quat: new THREE.Quaternion(), scale: 1 };
const v1 = new THREE.Vector3(), v2 = new THREE.Vector3(), q1 = new THREE.Quaternion();
const smooth = x => { x = THREE.MathUtils.clamp(x, 0, 1); return x * x * (3 - 2 * x); };
const toScene = (x, y, d, out) => out.set((x * 2 - 1) * d * TAN * camera.aspect, (1 - y * 2) * d * TAN, -d);
const toScreen = p => ({ x: (p.x / (-p.z * TAN * camera.aspect) + 1) / 2, y: (1 - p.y / (-p.z * TAN)) / 2 });
const faceDepth = () => world.visible ? -head.position.z : 45;

const mouse = { id: 'mouse', x: 0, y: 0, visible: false, pinching: false, justPinched: false, justReleased: false };

// The pair under this point, or null. Hands get a generous margin.
function pairAt(p) {
  const held = new Set([...grips.values()].map(g => g.item));
  let best = null, score = 1;
  for (const item of catalog) {
    if (held.has(item) || (item.mode === 'worn' && !world.visible)) continue;
    const c = toScreen(item.pos), d = -item.pos.z, W = item.width / 10 * item.scale, H = W / item.data.ratio;
    const nx = Math.abs(p.x - c.x) / (W / (4 * d * TAN * camera.aspect) * 1.15 + 0.012);
    const ny = Math.abs(p.y - c.y) / (H / (4 * d * TAN) * 1.4 + 0.025 + (p.id !== 'mouse' && item.mode === 'table' && p.y < c.y ? 0.1 : 0)); // a hand can grab from a little above
    const s = Math.max(nx, ny);
    if (s < score) { score = s; best = item; }
  }
  return best;
}
function grab(p, item) {
  toScene(p.x, p.y, -item.pos.z, v1).sub(item.pos).applyQuaternion(q1.copy(item.quat).invert()).divideScalar(item.scale);
  const w = item.width / 20;
  const grip = new THREE.Vector3(THREE.MathUtils.clamp(v1.x, -w, w), THREE.MathUtils.clamp(v1.y, -w / item.data.ratio, w / item.data.ratio), 0);
  grips.set(p.id, { item, grip, hand0: p.quat ? new THREE.Quaternion(...p.quat) : null, quat0: item.mode === 'table' ? new THREE.Quaternion() : item.quat.clone(), p, dist: item.mode === 'worn' ? 0 : 9 });
  setMode(item, 'held', 0.18);
}
function letGo(id) {
  const g = grips.get(id); if (!g) return;
  grips.delete(id);
  if (g.dist < 0.75) setMode(g.item, 'worn', 0.25); else setMode(g.item, 'table', 0.5);
}
function heldGoal(g) {
  const { p, item } = g, fd = faceDepth();
  const d = p.depth ? THREE.MathUtils.clamp(p.depth * unit, 24, fd - 2) : THREE.MathUtils.lerp(33, fd - 3, smooth((0.9 - p.y) / 0.4));
  goal.scale = unit;
  goal.quat.copy(g.quat0);
  if (g.hand0 && p.quat) goal.quat.premultiply(q1.copy(g.hand0).invert()).premultiply(q1.set(...p.quat));
  const pull = item.near * 0.85; // close to the face, the pair lines itself up with your head
  if (world.visible) goal.quat.slerp(head.quaternion, pull);
  toScene(p.x, p.y, THREE.MathUtils.lerp(d, fd - 3, pull), goal.pos);
  goal.pos.sub(v1.copy(g.grip).multiplyScalar(unit).applyQuaternion(goal.quat));
  g.dist = 9; let near = 0;
  if (world.visible) {
    const a = toScreen(goal.pos), b = toScreen(head.position), faceW = Math.abs(fit.ears[1][0] - fit.ears[0][0]) / (2 * fd * TAN * camera.aspect);
    g.dist = Math.hypot(a.x - b.x, (a.y - b.y) / camera.aspect) / faceW;
    near = 1 - smooth((g.dist - 0.35) / 0.75);
  }
  item.near += (near - item.near) * 0.25;
}
function tableGoal(item, i) {
  const room = 2 * -TABLE_Z * TAN * camera.aspect * 0.94, step = Math.min(17, room / catalog.length);
  const H = item.width / 10 / item.data.ratio;
  goal.scale = Math.min(1, step / 16.5);
  goal.quat.copy(LEVEL);
  goal.pos.set((i - (catalog.length - 1) / 2) * step, TABLE_Y + H * goal.scale / 2 + item.lift * 1.3, TABLE_Z);
}
function wornGoal(item) {
  const H = item.width / 10 * unit / item.data.ratio;
  const y = fit.eyeY - 0.3 * unit + $('height').value / 10 * unit + (item.data.lensY - 0.5) * H;
  item.seat.set(0, y, (0.45 + $('depth').value / 10) * unit);
  goal.pos.copy(item.seat).applyQuaternion(head.quaternion).add(head.position);
  goal.quat.copy(head.quaternion); goal.scale = unit;
}
function shapePair(item) { // lengths here are real centimetres
  const { front, arms, root, spot } = item.model, d = item.data, W = item.width / 10, H = W / d.ratio;
  front.scale.setScalar(W);
  arms.forEach((a, k) => {
    const side = k ? 1 : -1;
    v1.set(side * (W / 2 - 0.12), (0.5 - d.hingeY) * H, -0.055 * W);
    if (item.mode === 'worn') {
      const e = fit.ears[k];
      v2.set(e[0] * 1.04 / unit, v1.y - 0.35, Math.min((e[2] - item.seat.z) / unit - 1.6, v1.z - 3));
    } else v2.set(side * (W / 2 - 0.5), v1.y - 0.5, -13);
    a.position.copy(v1);
    const reach = v1.distanceTo(v2), { arm, fade } = item.model, keep = 1 - 0.96 * item.near; // near the face, a held pair's arms draw back instead of crossing it
    if (arm) { // true proportions; when worn, the part behind the ear fades out
      a.scale.set(1, H * arm.height, H * arm.length);
      fade.repeat.x = item.mode === 'worn' ? H * arm.length / (reach + 1) : 0.5 / keep;
    } else a.scale.set(0.14, Math.min(0.42, 0.028 * W + 0.02), reach * keep);
    a.quaternion.setFromUnitVectors(FWD, v2.sub(v1).normalize());
  });
  root.position.copy(item.pos); root.quaternion.copy(item.quat); root.scale.setScalar(item.scale);
  root.visible = item.mode !== 'worn' || world.visible;
  spot.visible = item.mode === 'table';
  const s = W * item.scale;
  spot.position.set(item.pos.x, TABLE_Y + 0.02, TABLE_Z - 4 * item.scale); spot.scale.set(s * 1.25, 14 * item.scale, 1);
  spot.material.opacity = THREE.MathUtils.clamp(1 - (item.pos.y - H * item.scale / 2 - TABLE_Y) / 8, 0, 1);
}

// Rings show where each hand is; hidden finger shapes let the near finger cover the frame it holds.
const markers = Array.from({ length: 3 }, () => {
  const g = new THREE.Group();
  const mk = (a, b, color, op, o) => { const m = new THREE.Mesh(new THREE.RingGeometry(a, b, 40), new THREE.MeshBasicMaterial({ color, transparent: true, opacity: op, depthTest: false, depthWrite: false })); m.renderOrder = o; g.add(m); return m; };
  mk(0.8, 1.06, '#0f1716', 0.45, 60); mk(0.86, 1, '#ffffff', 1, 61);
  g.visible = false; scene.add(g);
  return g;
});
const fingerMat = new THREE.MeshBasicMaterial({ colorWrite: false, transparent: true });
const fingerGeo = new THREE.CapsuleGeometry(1, 1, 6, 12); // total height 3
const capsules = (n, order) => Array.from({ length: n }, () => { const m = new THREE.Mesh(fingerGeo, fingerMat); m.renderOrder = order; m.visible = false; m.frustumCulled = false; scene.add(m); return m; });
const fingers = capsules(4, 38);
// [from, to, radius in cm] for the whole hand, so your real hand shows in front of the table.
const BONES = [[1, 2, 1.3], [2, 3, 1.1], [3, 4, 1], ...[5, 9, 13, 17].flatMap(b => [[0, b, 1.7], [b, b + 1, 1], [b + 1, b + 2, 0.95], [b + 2, b + 3, 0.9]]), [5, 9, 1.3], [9, 13, 1.3], [13, 17, 1.3], [0, 1, 1.6]];
const handShapes = capsules(BONES.length * 2, ANY_FRONT), handOverFace = capsules(BONES.length * 2, 0.1); // table layer, face layer
function layBone(mesh, a, b, d, cm) {
  toScene(a.x, a.y, d, v1); toScene(b.x, b.y, d, v2);
  mesh.position.copy(v1).add(v2).multiplyScalar(0.5);
  mesh.scale.set(cm, Math.max(cm, (v1.distanceTo(v2) + 2 * cm) / 3), cm);
  mesh.quaternion.setFromUnitVectors(THREE.Object3D.DEFAULT_UP, v2.sub(v1).normalize());
  mesh.visible = true;
}

function interact(pointers, dt) {
  const seen = new Set(), hover = new Set();
  markers.forEach(m => { m.visible = false; }); for (const f of fingers) f.visible = false; for (const f of [...handShapes, ...handOverFace]) f.visible = false;
  let mi = 0, fi = 0, bi = 0;
  for (const p of pointers) {
    seen.add(p.id);
    if (p.justPinched && !grips.has(p.id)) { const at = p.press ? { ...p, ...p.press } : p, item = pairAt(at); if (item) grab({ ...p, x: at.x, y: at.y }, item); }
    const g = grips.get(p.id);
    if (g) g.p = p;
    if (p.justReleased) letGo(p.id);
    else if (!g && !p.pinching && p.visible) { const item = pairAt(p); if (item) hover.add(item); }
    if (p.id === 'mouse' || !p.visible) continue;
    const m = markers[mi++]; // smaller ring = fingers closed
    if (m) { m.visible = true; toScene(p.x, p.y, 20, m.position); m.scale.setScalar(p.pinching ? 0.32 : 0.6); }
    const cm = d => p.size / 9 * 2 * d * TAN; // one centimetre of this hand, drawn at depth d
    for (const [a, b, r] of BONES) if (bi < handShapes.length) {
      layBone(handShapes[bi], p.points[a], p.points[b], 15, r * cm(15));
      layBone(handOverFace[bi++], p.points[a], p.points[b], 15, r * cm(15));
    }
    if (g && fi < 4) {
      const chain = p.points[4].z < p.points[8].z ? [2, 3, 4] : [6, 7, 8], d = Math.max(8, -g.item.pos.z - 1.5 * unit);
      for (let k = 0; k < 2; k++) layBone(fingers[fi++], p.points[chain[k]], p.points[chain[k + 1]], d, 0.8 * cm(d));
    }
  }
  for (const id of [...grips.keys()]) if (!seen.has(id)) letGo(id); // that hand is gone

  catalog.forEach((item, i) => {
    item.seat ??= new THREE.Vector3();
    item.lift += ((hover.has(item) ? 1 : 0) - item.lift) * Math.min(1, dt * 12);
    const g = [...grips.values()].find(g => g.item === item);
    if (item.mode === 'held' && g) heldGoal(g);
    else { item.near = 0; item.mode === 'worn' ? wornGoal(item) : tableGoal(item, i); }
    item.t = Math.min(1, item.t + dt / item.dur);
    if (item.rising && item.t > 0.4) { item.rising = false; setOrder(item); }
    const k = smooth(item.t);
    if (k >= 1) { item.pos.copy(goal.pos); item.quat.copy(goal.quat); item.scale = goal.scale; }
    else { item.pos.lerpVectors(item.from.pos, goal.pos, k); item.quat.slerpQuaternions(item.from.quat, goal.quat, k); item.scale = THREE.MathUtils.lerp(item.from.scale, goal.scale, k); }
    shapePair(item);
  });

  const holding = [...grips.values()];
  hint(!world.visible ? 'Move so your whole face is in view'
    : holding.some(g => g.dist < 0.75) ? 'Let go to put them on'
    : holding.length ? 'Lift them to your face'
    : !everWorn && catalog.length ? 'Pinch a pair with your thumb and index finger' : '');
}

// Match the frame's brightness to the light in the room.
let light = 1, lightTick = 0;
const probe = document.createElement('canvas'); probe.width = probe.height = 16;
const probeCtx = probe.getContext('2d', { willReadFrequently: true });
function applyLook() {
  if (lightTick++ % 15 === 0) {
    probeCtx.drawImage(feed, 0, 0, 16, 16);
    const p = probeCtx.getImageData(0, 0, 16, 16).data;
    let sum = 0; for (let i = 0; i < p.length; i += 4) sum += p[i] * 0.3 + p[i + 1] * 0.59 + p[i + 2] * 0.11;
    light = THREE.MathUtils.clamp(0.55 + sum / 256 / 255, 0.6, 1);
    table.material.color.setScalar(light);
  }
  for (const { model, data, tint } of catalog) {
    for (const m of model.lit) { const s = m.userData.shade * light; m.userData.base ? m.color.copy(m.userData.base).multiplyScalar(s) : m.color.setScalar(s); }
    model.lens.opacity = tint / 100;
    if (data.kind === 'clear') model.lens.color.set('#2b2622');
    model.sheen.opacity = tint / 100 * 0.16; model.sheen.color.setScalar(light);
  }
}

let prev = performance.now(), readoutTick = 0, handErrors = 0, hairErrors = 0;
function loop(now) {
  requestAnimationFrame(loop);
  if (!source || !landmarker) return;
  const isVideo = source instanceof HTMLVideoElement;
  if (isVideo) {
    if (source.readyState < 2 || source.currentTime === lastTime) return;
    lastTime = source.currentTime;
  }
  const w = source.videoWidth || source.width, h = source.videoHeight || source.height;
  if (feed.width !== w || feed.height !== h || !feedTex) {
    feed.width = w; feed.height = h;
    feedTex?.dispose(); feedTex = tex(feed); feedTex.generateMipmaps = false; feedTex.minFilter = THREE.LinearFilter;
    scene.background = feedTex;
    renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
  }
  feedCtx.drawImage(source, 0, 0, w, h);
  feedTex.needsUpdate = true;
  const dt = Math.min(0.1, Math.max(0.001, (now - prev) / 1000)); prev = now;
  stamp = Math.max(stamp + 1, now);
  track(landmarker.detectForVideo(feed, stamp), dt); // same frame is tracked and shown, so glasses never trail the face
  let seen = [];
  if (hands) try { seen = hands.update(feed, stamp, dt); handErrors = 0; }
  catch (e) { console.error(e); if (++handErrors > 10) { hands = null; note('Hand tracking stopped. You can still drag glasses with the mouse.'); } }
  interact([...seen, mouse], dt);
  mouse.justPinched = mouse.justReleased = false;
  applyLook();
  try { hair.update(feed, world.visible, fit.face, fit, light, stamp); hairErrors = 0; }
  catch (e) { console.error(e); if (++hairErrors > 10) { hair.setStyle(null); hair.show(false); markHair(); hairNote('The haircut stopped working. Reload the page to try again.'); } }
  renderer.render(scene, camera);
  if (readoutTick++ % 20 === 0) showFit();
}

// ---------- readouts ----------
function hint(t) { $('hint').textContent = t; $('hint').hidden = !t; }
function showControls() {
  if (!current) return;
  const signed = v => (v > 0 ? '+' : '') + v + ' mm';
  $('oWidth').textContent = $('width').value + ' mm';
  $('oHeight').textContent = signed(+$('height').value);
  $('oDepth').textContent = signed(+$('depth').value);
  $('oTint').textContent = $('tint').disabled ? 'not available' : $('tint').value + '%';
}
function showFit() {
  if (!current || faceWidths.length < 15) return;
  const face = median(faceWidths) / unit * 10, gap = $('width').value - face;
  $('verdict').textContent = gap < -9 ? 'Likely too narrow for you' : gap > 9 ? 'Likely too wide for you' : 'Good width for your face';
  $('detail').textContent = `Your face is about ${Math.round(face)} mm wide, the frame is ${$('width').value} mm. This is an estimate, give or take 7 mm.`;
}

// ---------- inputs ----------
function begin(src, mirrored) {
  source = src; mirror = mirrored; lastTime = -1; resetTracking(); hands?.reset();
  view.classList.toggle('mirror', mirrored);
  $('start').hidden = true; $('save').disabled = $('switch').disabled = false;
}
function fail(text) { $('error').textContent = text; $('error').hidden = false; }
$('camera').onclick = async () => {
  $('error').hidden = true; $('camera').disabled = $('pickPhoto').disabled = true;
  let s = null;
  try {
    s = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' }, audio: false });
    const v = document.createElement('video');
    v.srcObject = s; v.muted = true; v.playsInline = true;
    await v.play(); stream = s; begin(v, true);
    s.getVideoTracks()[0].addEventListener('ended', () => { if (stream === s) { $('switch').click(); fail('The camera was disconnected. Reconnect it, then turn it on again.'); } });
  } catch (e) {
    s?.getTracks().forEach(t => t.stop());
    fail(e.name === 'NotAllowedError' ? 'Camera access is blocked. Open this page in Chrome and allow the camera, then try again.'
      : e.name === 'NotFoundError' ? 'No camera was found. You can use a photo instead.' : 'The camera could not start. Close other apps using it, then try again.');
  } finally { $('camera').disabled = $('pickPhoto').disabled = false; }
};
$('pickPhoto').onclick = () => $('faceFile').click();
$('faceFile').onchange = async e => {
  const f = e.target.files[0]; e.target.value = ''; if (!f) return;
  try {
    const b = await createImageBitmap(f), k = Math.min(1, 1280 / Math.max(b.width, b.height));
    const c = document.createElement('canvas'); c.width = Math.round(b.width * k); c.height = Math.round(b.height * k);
    c.getContext('2d').drawImage(b, 0, 0, c.width, c.height); begin(c, false);
  } catch { fail('That picture could not be opened. Try a JPG or PNG.'); }
};
$('switch').onclick = () => {
  stream?.getTracks().forEach(t => t.stop()); stream = null; source = null; world.visible = false; hint('');
  $('start').hidden = false; $('save').disabled = $('switch').disabled = true;
};
// Takes any mix of photos. Side views become arms for the front views they arrive with, or for the selected pair.
async function addAll(files) {
  const fronts = [], arms = [], notes = [];
  for (const file of files) {
    if (!file.type.startsWith('image/')) { notes.push(`${file.name} is not a picture. Use a JPG, PNG or WebP.`); continue; }
    try {
      const image = await createImageBitmap(file), arm = prepareArm(image);
      if (arm) { arms.push(arm); continue; }
      const data = prepareGlasses(image);
      const name = file.name && file.name !== 'image.png' ? file.name.replace(/\.[^.]+$/, '') : 'Pasted glasses';
      fronts.push({ data, name, angled: data.warnings.some(w => w.includes('front view')) });
    } catch (e) { notes.push(e.name === 'InvalidStateError' ? 'That picture could not be opened. Try a JPG or PNG.' : e.message); }
  }
  const straight = fronts.filter(f => !f.angled), used = straight.length ? straight : fronts;
  if (used.length < fronts.length) notes.push('Angled photos were skipped, because the front view is enough.');
  const items = used.map(f => addGlasses(null, f.name, 140, f.data));
  const targets = items.length ? items : current ? [current] : [];
  arms.slice(0, targets.length).forEach((arm, i) => attachArm(targets[i], arm));
  if (arms.length && !targets.length) notes.push('That is a side view. Add the front view of the same pair too.');
  else if (arms.length && !items.length) notes.push(`Side view used for the arms of ${current.name}.`);
  if (items.length) activate(items[0]);
  if (notes.length) note([...(items[0]?.data.warnings ?? []), ...notes].join(' '));
}
$('glassesFile').onchange = e => { const fs = [...e.target.files]; e.target.value = ''; addAll(fs); };
addEventListener('paste', e => { addAll([...e.clipboardData.files]); });
addEventListener('dragover', e => { e.preventDefault(); document.body.classList.add('drag'); });
addEventListener('dragleave', e => { if (!e.relatedTarget) document.body.classList.remove('drag'); });
addEventListener('drop', e => { e.preventDefault(); document.body.classList.remove('drag'); addAll([...e.dataTransfer.files]); });
$('remove').onclick = () => { if (current) removeGlasses(current); };
// The mouse can do everything a hand can: press to pinch, drag, let go.
function aim(e) {
  const r = view.getBoundingClientRect(), k = Math.min(r.width / view.width, r.height / view.height);
  const x = (e.clientX - r.left - r.width / 2) / (view.width * k) + 0.5;
  mouse.x = mirror ? 1 - x : x; mouse.y = (e.clientY - r.top - r.height / 2) / (view.height * k) + 0.5; mouse.visible = true;
}
view.addEventListener('pointermove', e => { aim(e); if (mouse.pinching && e.buttons === 0) { mouse.pinching = false; mouse.justReleased = true; } view.style.cursor = mouse.pinching ? 'grabbing' : pairAt(mouse) ? 'grab' : ''; });
view.addEventListener('pointerdown', e => { if (e.button !== 0 || e.ctrlKey) return; aim(e); view.setPointerCapture(e.pointerId); mouse.press = { x: mouse.x, y: mouse.y }; mouse.pinching = mouse.justPinched = true; });
for (const n of ['pointerup', 'pointercancel']) view.addEventListener(n, () => { if (mouse.pinching) { mouse.pinching = false; mouse.justReleased = true; } });
view.addEventListener('pointerleave', () => { if (!mouse.pinching) mouse.visible = false; });
$('width').addEventListener('input', () => { current.width = +$('width').value; });
$('tint').addEventListener('input', () => { current.tint = +$('tint').value; });
for (const id of ['width', 'height', 'depth', 'tint']) $(id).addEventListener('input', () => { showControls(); showFit(); });
$('save').onclick = () => {
  renderer.render(scene, camera);
  const c = document.createElement('canvas'); c.width = view.width; c.height = view.height;
  const g = c.getContext('2d'); if (mirror) { g.translate(c.width, 0); g.scale(-1, 1); }
  g.drawImage(view, 0, 0);
  c.toBlob(b => { const a = document.createElement('a'); a.href = URL.createObjectURL(b); a.download = 'glass-3d-look.png'; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000); });
};

// ---------- haircuts ----------
let vision = null, hairLoading = null;
function hairNote(t) { $('hairNote').textContent = t; $('hairNote').hidden = !t; }
function markHair() { document.querySelectorAll('#cuts button').forEach(b => b.setAttribute('aria-pressed', b.dataset.id === (hair.style?.id ?? ''))); $('flip').disabled = !hair.style?.parting || hair.style.parting === 0.5; }
async function pickCut(id) {
  hair.setStyle(id || null); markHair();
  if (!id || hair.segmenter) return;
  hairNote('Loading hair detection (16 MB, first time only)…');
  try { hairLoading ??= hair.load(vision, ImageSegmenter); await hairLoading; hairNote(''); }
  catch (e) { console.error(e); hairLoading = null; hairNote('Hair detection did not load, so your own hair stays visible under the cut. Check your connection and pick the cut again.'); }
}
{
  let pictures = {}; try { pictures = drawThumbnails(); } catch (e) { console.warn(e); }
  for (const s of [{ id: '', name: 'My own hair', vi: 'Tóc của bạn' }, ...STYLES]) {
    const b = document.createElement('button'), name = document.createElement('span'), vi = document.createElement('small');
    b.dataset.id = s.id; b.disabled = true; name.textContent = s.name; vi.textContent = s.vi; vi.lang = 'vi';
    if (pictures[s.id]) b.append(pictures[s.id]);
    b.append(name); if (s.vi !== s.name) b.append(vi);
    b.onclick = () => pickCut(s.id); $('cuts').append(b);
  }
  for (const c of COLORS) {
    const b = document.createElement('button'); b.title = c.name; b.setAttribute('aria-label', c.name); b.setAttribute('aria-pressed', c.id === 'own');
    if (c.rgb) b.style.background = `rgb(${c.rgb})`; else b.textContent = 'Mine';
    b.onclick = () => { hair.set({ color: c.id }); $('oColor').textContent = c.name; for (const o of $('colors').children) o.setAttribute('aria-pressed', o === b); };
    $('colors').append(b);
  }
  const bind = (id, out, key, scale, unit) => { const f = () => { hair.set({ [key]: $(id).value / scale }); $(out).textContent = (unit === ' mm' && $(id).value > 0 ? '+' : '') + $(id).value + unit; }; $(id).oninput = f; f(); };
  bind('hairLength', 'oLength', 'length', 100, '%'); bind('hairVolume', 'oVolume', 'volume', 100, '%'); bind('hairline', 'oHairline', 'hairline', 1, ' mm');
  $('flip').onclick = () => hair.set({ flip: !hair.options.flip });
  markHair();
  for (const [tab, panel] of [['tabGlasses', 'panelGlasses'], ['tabHair', 'panelHair']]) $(tab).onclick = () => {
    for (const [t, p] of [['tabGlasses', 'panelGlasses'], ['tabHair', 'panelHair']]) { $(t).setAttribute('aria-pressed', t === tab); $(p).hidden = p !== panel; }
  };
}

// ---------- start ----------
for (const s of sampleFrames()) addGlasses(s.image, s.name, s.width);
activate(catalog[0]);
(async () => { // a real pair, built from its front and side product photos
  const load = async f => createImageBitmap(await (await fetch(`samples/flight-006-${f}`)).blob());
  const item = addGlasses(await load('front.webp'), 'DITA Flight 006', FLIGHT_MM), arm = prepareArm(await load('side.png'));
  if (arm) attachArm(item, arm);
  catalog.unshift(catalog.pop()); $('frames').prepend(item.button); activate(item);
})().catch(e => console.warn('Sample pair not loaded', e));
{ // the tessellation lists edges three at a time, one triangle each
  const e = FaceLandmarker.FACE_LANDMARKS_TESSELATION, idx = [];
  for (let i = 0; i + 2 < e.length; i += 3) idx.push(e[i].start, e[i + 1].start, e[i + 2].start);
  faceGeo.setIndex(idx);
}
requestAnimationFrame(loop);
try {
  const files = await FilesetResolver.forVisionTasks('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm');
  vision = files;
  const make = delegate => FaceLandmarker.createFromOptions(files, {
    baseOptions: { modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task', delegate },
    runningMode: 'VIDEO', numFaces: 1, outputFacialTransformationMatrixes: true,
  });
  landmarker = await make('GPU').catch(() => make('CPU'));
  try {
    const mod = await import('./hands.js');
    hands = await mod.createHands(files);
    $('pinch').oninput = () => { mod.TUNING.sensitivity = $('pinch').value / 100; $('oPinch').textContent = $('pinch').value + '%'; };
    $('pinch').oninput();
  }
  catch (e) { console.error(e); note('Hand tracking did not load. You can still drag glasses with the mouse.'); }
  $('camera').disabled = $('pickPhoto').disabled = false; $('camera').textContent = 'Turn on camera';
  for (const b of $('cuts').children) b.disabled = false;
} catch (e) {
  console.error(e);
  $('camera').textContent = 'Face tracking did not load';
  fail('Check your internet connection, then reload the page.');
}

window.tryOn = { catalog, hair, pickCut, grips, head, world, fit, interact, get hands() { return hands; } }; // handy in the console
