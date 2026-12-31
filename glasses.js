// Turns a front-view glasses photo into: a frame cutout, a lens layer, and the measurements the 3D side needs.
const MAX = 1000;

function makeCanvas(w, h) {
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  return c;
}

// Labels connected regions of `mask` (4-neighbour) and returns their area and bounds.
function regions(mask, w, h) {
  const label = new Int32Array(w * h), out = [], stack = new Int32Array(w * h);
  for (let s = 0; s < w * h; s++) {
    if (!mask[s] || label[s]) continue;
    const r = { id: out.length + 1, area: 0, x0: w, x1: 0, y0: h, y1: 0 };
    let n = 0;
    stack[n++] = s; label[s] = r.id;
    while (n) {
      const p = stack[--n], x = p % w, y = (p / w) | 0;
      r.area++;
      if (x < r.x0) r.x0 = x; if (x > r.x1) r.x1 = x;
      if (y < r.y0) r.y0 = y; if (y > r.y1) r.y1 = y;
      if (x > 0 && mask[p - 1] && !label[p - 1]) { label[p - 1] = r.id; stack[n++] = p - 1; }
      if (x < w - 1 && mask[p + 1] && !label[p + 1]) { label[p + 1] = r.id; stack[n++] = p + 1; }
      if (y > 0 && mask[p - w] && !label[p - w]) { label[p - w] = r.id; stack[n++] = p - w; }
      if (y < h - 1 && mask[p + w] && !label[p + w]) { label[p + w] = r.id; stack[n++] = p + w; }
    }
    out.push(r);
  }
  return { label, list: out };
}

// Sliding max (sign 1) or min (sign -1) over a square of radius r.
function spread(src, w, h, r, sign) {
  const pass = (a, len, lines, step, next) => {
    const out = new a.constructor(w * h), win = new Int32Array(len);
    for (let l = 0; l < lines; l++) {
      let head = 0, tail = 0; // win holds positions still able to be the best, best first
      for (let k = 0; k < len + r; k++) {
        if (k < len) {
          const v = a[l * next + k * step] * sign;
          while (tail > head && a[l * next + win[tail - 1] * step] * sign <= v) tail--;
          win[tail++] = k;
        }
        if (k < r) continue;
        while (win[head] < k - 2 * r) head++;
        out[l * next + (k - r) * step] = a[l * next + win[head] * step];
      }
    }
    return out;
  };
  return pass(pass(src, w, h, 1, w), h, w, w, 1);
}

// Fits a smooth colour surface to the backdrop, so vignettes and gradients are not mistaken for glasses.
function fitBackdrop(px, w, h) {
  const N = 6, basis = (x, y) => { const u = x / w * 2 - 1, v = y / h * 2 - 1; return [1, u, v, u * v, u * u, v * v]; };
  const ring = Math.max(3, Math.round(Math.min(w, h) * 0.03)), pts = [];
  for (let y = 0; y < h; y += 5) for (let x = 0; x < w; x += 5) pts.push([x, y, x < ring || y < ring || x >= w - ring || y >= h - ring]);
  // Start from the most common border shade, then let nearby shades join in.
  const shade = new Array(32).fill(0), lum = (x, y) => { const i = (y * w + x) * 4; return (px[i] + px[i + 1] + px[i + 2]) / 3; };
  for (const [x, y, edge] of pts) if (edge) shade[lum(x, y) >> 3]++;
  const start = shade.indexOf(Math.max(...shade)) * 8 + 4;
  let coef = null;
  const at = (c, b) => { let s = 0; for (let k = 0; k < N; k++) s += c[k] * b[k]; return s; };
  for (let pass = 0; pass < 5; pass++) {
    const A = Array.from({ length: N }, () => new Float64Array(N + 3));
    for (const [x, y, edge] of pts) {
      if (pass < 2 && !edge) continue;
      const i = (y * w + x) * 4, b = basis(x, y);
      if (!coef ? Math.abs(lum(x, y) - start) > 45 : Math.max(...[0, 1, 2].map(c => Math.abs(px[i + c] - at(coef[c], b)))) > (pass < 3 ? 24 : 12)) continue;
      for (let r = 0; r < N; r++) { for (let c = 0; c < N; c++) A[r][c] += b[r] * b[c]; for (let c = 0; c < 3; c++) A[r][N + c] += b[r] * px[i + c]; }
    }
    for (let r = 0; r < N; r++) A[r][r] += 0.5; // keeps the solve stable
    for (let r = 0; r < N; r++) for (let q = 0; q < N; q++) {
      if (q === r) continue;
      const f = A[q][r] / A[r][r];
      for (let c = r; c < N + 3; c++) A[q][c] -= f * A[r][c];
    }
    coef = [0, 1, 2].map(c => A.map((row, r) => row[N + c] / row[r]));
  }
  const bg = new Float32Array(w * h * 3);
  for (let c = 0; c < 3; c++) {
    const [a, b, d, e, f, g] = coef[c];
    for (let y = 0, j = c; y < h; y++) {
      const v = y / h * 2 - 1, k0 = a + d * v + g * v * v, k1 = b + e * v;
      for (let x = 0; x < w; x++, j += 3) { const u = x / w * 2 - 1; bg[j] = Math.min(255, Math.max(0, k0 + (k1 + f * u) * u)); }
    }
  }
  return bg;
}

// Makes the backdrop transparent. Returns 'cutout' if it already was, 'busy' if the backdrop was too busy to trust.
function removeBackdrop(px, w, h) {
  let clear = 0;
  const n = w * h;
  for (let i = 3; i < px.length; i += 4) if (px[i] < 128) clear++;
  if (clear > n * 0.05) return 'cutout';

  const bg = fitBackdrop(px, w, h), diff = new Float32Array(n), grey = new Uint8Array(n);
  for (let p = 0; p < n; p++) {
    const r = bg[p * 3] - px[p * 4], g = bg[p * 3 + 1] - px[p * 4 + 1], b = bg[p * 3 + 2] - px[p * 4 + 2];
    diff[p] = Math.max(Math.abs(r), Math.abs(g), Math.abs(b));
    grey[p] = Math.max(r, g, b) - Math.min(r, g, b) < 22 && r + g + b > 0 ? 1 : 0;
  }
  const edge = [];
  for (let x = 0; x < w; x += 2) edge.push(diff[x], diff[n - 1 - x]);
  for (let y = 0; y < h; y += 2) edge.push(diff[y * w], diff[y * w + w - 1]);
  edge.sort((a, b) => a - b);
  const noise = edge[Math.floor(edge.length * 0.75)], lo = Math.min(40, Math.max(12, noise + 8));

  // Walk in from the border. A shadow darkens gradually, so walk through it; a real edge is a sudden change.
  const back = new Uint8Array(n), stack = new Int32Array(n);
  const peak = spread(diff, w, h, 2, 1), dip = spread(diff, w, h, 2, -1);
  let top = 0, limit = 120;
  const visit = q => {
    if (back[q] || !(diff[q] < lo || (grey[q] && diff[q] < limit && peak[q] - dip[q] < 18))) return;
    back[q] = 1; stack[top++] = q;
  };
  for (let x = 0; x < w; x++) for (const q of [x, n - 1 - x]) if (diff[q] < lo) visit(q);
  for (let y = 0; y < h; y++) for (const q of [y * w, y * w + w - 1]) if (diff[q] < lo) visit(q);
  const walk = () => {
    while (top) {
      const p = stack[--top], x = p % w;
      if (x > 0) visit(p - 1);
      if (x < w - 1) visit(p + 1);
      if (p >= w) visit(p - w);
      if (p < n - w) visit(p + w);
    }
  };
  walk();
  // Same again inside the lenses, but only for the faint grey of clear glass.
  limit = lo + 14;
  for (let p = 0; p < n; p++) if (diff[p] < lo && !back[p]) { visit(p); walk(); }

  // Next to the backdrop, opacity is how far the pixel has moved from backdrop colour to frame colour. Elsewhere the glasses are solid.
  const near = spread(back, w, h, 3, 1), high = spread(diff, w, h, 4, 1), backDiff = new Float32Array(n);
  for (let p = 0; p < n; p++) backDiff[p] = back[p] ? diff[p] : 999;
  const low = spread(backDiff, w, h, 3, -1);
  for (let p = 0; p < n; p++) {
    const i = p * 4;
    if (back[p]) { px[i + 3] = 0; continue; }
    if (!near[p]) continue;
    const a = Math.min(1, Math.max(0, (diff[p] - low[p]) / Math.max(12, (high[p] - low[p]) * 0.85)));
    if (a > 0.05 && a < 1) // take the backdrop colour back out of soft edges
      for (let c = 0; c < 3; c++) px[i + c] = (px[i + c] - (1 - a) * (bg[p * 3 + c] - (grey[p] ? low[p] : 0))) / a;
    px[i + 3] = Math.round(a * 255);
  }
  return noise > 32 ? 'busy' : 'plain';
}

// Fills the convex outline around every marked pixel. Lenses are convex, so this bridges glare and arms.
function hull(mask, w, h, side) {
  const pts = [], out = [], cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const from = side ? w >> 1 : 0, to = side ? w : w >> 1;
  for (let y = 0; y < h; y++) {
    let a = -1, b = -1;
    for (let x = from; x < to; x++) if (mask[y * w + x]) { if (a < 0) a = x; b = x; }
    if (a >= 0) pts.push([a, y], [b, y]);
  }
  const res = { mask: new Uint8Array(w * h), area: 0, x0: w, x1: 0, y0: h, y1: 0 };
  if (pts.length < 6) return res;
  pts.sort((p, q) => p[0] - q[0] || p[1] - q[1]);
  for (const list of [pts, [...pts].reverse()]) {
    const base = out.length;
    for (const p of list) { while (out.length > base + 1 && cross(out[out.length - 2], out[out.length - 1], p) <= 0) out.pop(); out.push(p); }
    out.pop();
  }
  const l = new Float32Array(h).fill(w), r = new Float32Array(h).fill(-1);
  out.forEach((a, i) => {
    const b = out[(i + 1) % out.length], y0 = Math.min(a[1], b[1]), y1 = Math.max(a[1], b[1]);
    for (let y = y0; y <= y1; y++) for (const x of y0 === y1 ? [a[0], b[0]] : [a[0] + (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1])]) { l[y] = Math.min(l[y], x); r[y] = Math.max(r[y], x); }
  });
  for (let y = 0; y < h; y++) for (let x = Math.ceil(l[y]); x <= r[y]; x++) {
    res.mask[y * w + x] = 1; res.area++;
    res.x0 = Math.min(res.x0, x); res.x1 = Math.max(res.x1, x); res.y0 = Math.min(res.y0, y); res.y1 = Math.max(res.y1, y);
  }
  return res;
}

// Finds a dark or coloured lens by growing outward from the middle of one side, stopping at edges.
function growLens(px, solid, holes, w, h, side) {
  const n = w * h, seeds = [];
  for (const v of [0.5, 0.3, 0.7]) for (const u of [0.25, 0.13, 0.17, 0.21, 0.29, 0.33, 0.37]) seeds.push(Math.round(v * h) * w + Math.round((side ? 1 - u : u) * w));
  // Loose first, then tighter: a lens that spills into the rim reaches the bridge or the hinge.
  for (const [step, far] of [[7, 190], [7, 75], [4, 40], [2, 20]]) {
    const mask = new Uint8Array(n), seen = new Uint8Array(n), stack = new Int32Array(n);
    let total = 0;
    for (const s of seeds) {
      if (!solid[s] || seen[s]) continue;
      let top = 0, x0 = w, x1 = 0, y0 = h, y1 = 0;
      const hit = [];
      stack[top++] = s; seen[s] = 1;
      while (top) {
        const p = stack[--top], x = p % w, y = (p - x) / w;
        hit.push(p); if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
        for (const q of [x > 0 ? p - 1 : -1, x < w - 1 ? p + 1 : -1, p - w, p + w]) {
          if (q < 0 || q >= n || seen[q] || !solid[q]) continue;
          let d = 0, f = 0;
          for (let c = 0; c < 3; c++) { d = Math.max(d, Math.abs(px[q * 4 + c] - px[p * 4 + c])); f = Math.max(f, Math.abs(px[q * 4 + c] - px[s * 4 + c])); }
          if (d <= step && f <= far) { seen[q] = 1; stack[top++] = q; }
        }
      }
      const [a, b] = side ? [w - 1 - x1, w - 1 - x0] : [x0, x1];
      if (a < w * 0.02 || b > w * 0.485 || hit.length < n * 0.004) continue;
      if (hit.length < (x1 - x0) * (y1 - y0) * 0.3 && x1 - x0 > w * 0.25) continue; // a ring is the rim, not the lens
      for (const p of hit) mask[p] = 1;
      total += hit.length;
    }
    if (total > n * 0.05) {
      for (let p = 0; p < n; p++) if (holes[p]) mask[p] = 1; // white glare looks like a hole
      const res = hull(mask, w, h, side); if (res.area > n * 0.1) return res;
    }
  }
  return null;
}

// Lens and rim share one colour: assume an even rim and take what is left inside the outline.
function guessLens(solid, w, h, side) {
  const inner = spread(solid, w, h, Math.max(3, Math.round(w * 0.03)), -1), found = regions(inner, w, h);
  let best = null;
  for (const r of found.list) if (((r.x0 + r.x1) / 2 > w / 2) === !!side && (!best || r.area > best.area)) best = r;
  if (!best || best.area < w * h * 0.08 || best.x1 - best.x0 > w * 0.48) return null;
  return hull(found.label.map(v => v === best.id ? 1 : 0), w, h, side);
}

// Removes arms, print and marks seen through a tinted lens. The lens itself is a smooth gradient:
// fit one, ignore what stands out, and paint the gradient over those spots.
function cleanLens(raw, mask, w, h) {
  const spots = []; for (let p = 0; p < w * h; p++) if (mask[p]) spots.push(p);
  const basis = p => { const x = (p % w) / w * 2 - 1, y = Math.floor(p / w) / h * 2 - 1; return [1, x, y, x * x, x * y, y * y]; };
  const step = Math.max(1, Math.floor(spots.length / 6000));
  let use = spots.filter((_, i) => i % step === 0), fit = null;
  const value = (b, c) => b.reduce((s, v, i) => s + v * fit[c][i], 0);
  const miss = p => { const b = basis(p); return Math.max(...[0, 1, 2].map(c => Math.abs(raw[p * 4 + c] - value(b, c)))); };
  for (let round = 0; round < 5; round++) {
    const A = Array.from({ length: 6 }, () => new Float64Array(9)); // normal equations, one right side per colour
    for (const p of use) { const b = basis(p); for (let i = 0; i < 6; i++) { for (let j = 0; j < 6; j++) A[i][j] += b[i] * b[j]; for (let c = 0; c < 3; c++) A[i][6 + c] += b[i] * raw[p * 4 + c]; } }
    for (let i = 0; i < 6; i++) {
      let m = i; for (let r = i; r < 6; r++) if (Math.abs(A[r][i]) > Math.abs(A[m][i])) m = r;
      [A[i], A[m]] = [A[m], A[i]];
      if (Math.abs(A[i][i]) < 1e-9) return;
      for (let r = 0; r < 6; r++) if (r !== i) { const f = A[r][i] / A[i][i]; for (let k = i; k < 9; k++) A[r][k] -= f * A[i][k]; }
    }
    fit = [0, 1, 2].map(c => A.map((row, i) => row[6 + c] / row[i]));
    const errs = use.map(miss), sorted = [...errs].sort((a, b) => a - b), limit = Math.max(4, sorted[Math.floor(sorted.length * 0.6)] * 2.2);
    const next = use.filter((_, i) => errs[i] <= limit);
    if (next.length < 500) break;
    use = next;
  }
  const odd = new Uint8Array(w * h); let count = 0;
  for (const p of spots) if (miss(p) > 9) { odd[p] = 1; count++; }
  if (count > spots.length * 0.4) return; // mirrored or patterned lens: leave it alone
  const wide = spread(odd, w, h, 4, 1);
  for (const p of spots) if (wide[p]) { const b = basis(p); for (let c = 0; c < 3; c++) raw[p * 4 + c] = value(b, c); }
}

// Reads one arm from a side-view photo. Returns null if the photo is not a side view.
export function prepareArm(source) {
  const sw = source.naturalWidth || source.width, sh = source.naturalHeight || source.height;
  const k = Math.min(1, 1400 / Math.max(sw, sh)), w = Math.round(sw * k), h = Math.round(sh * k);
  const c = makeCanvas(w, h), g = c.getContext('2d', { willReadFrequently: true });
  g.imageSmoothingQuality = 'high'; g.drawImage(source, 0, 0, w, h);
  let img = g.getImageData(0, 0, w, h);
  removeBackdrop(img.data, w, h);
  let solid = new Uint8Array(w * h);
  for (let p = 0; p < w * h; p++) solid[p] = img.data[p * 4 + 3] > 90 ? 1 : 0;
  const found = regions(solid, w, h); if (!found.list.length) return null;
  const size = r => (r.x1 - r.x0 + 1) * (r.y1 - r.y0 + 1), main = found.list.reduce((a, b) => size(b) > size(a) ? b : a);
  for (let p = 0; p < w * h; p++) solid[p] = found.label[p] === main.id ? 1 : 0;
  const len = main.x1 - main.x0 + 1; if (len < 150 || len < (main.y1 - main.y0) * 1.8) return null;

  // Thickness of the picture per column: the front is a tall block at one end, the arm is thin.
  const tall = x => { let n = 0; for (let y = main.y0; y <= main.y1; y++) n += solid[y * w + x]; return n; };
  const peak = (a, b) => { let m = 0; for (let x = Math.round(main.x0 + len * a); x < main.x0 + len * b; x++) m = Math.max(m, tall(x)); return m; };
  const left = peak(0, 0.15), right = peak(0.85, 1), midCols = [];
  for (let x = Math.round(main.x0 + len * 0.4); x < main.x0 + len * 0.7; x++) midCols.push(tall(x));
  midCols.sort((a, b) => a - b);
  const thin = midCols[midCols.length >> 1], front = Math.max(left, right);
  if (front < thin * 4 || Math.min(left, right) > front * 0.6) return null;
  const dir = right > left ? -1 : 1; // direction from the front toward the ear
  const edge = dir < 0 ? main.x1 : main.x0;

  // Follow the near arm from mid-length both ways, taking the upper branch where the far arm splits off.
  const runs = x => { const out = []; let s = -1; for (let y = main.y0; y <= main.y1 + 1; y++) { const on = y <= main.y1 && solid[y * w + x]; if (on && s < 0) s = y; if (!on && s >= 0) { out.push([s, y - 1]); s = -1; } } return out; };
  const start = Math.round(edge + dir * len * 0.45), first = runs(start).sort((a, b) => (b[1] - b[0]) - (a[1] - a[0]))[0];
  if (!first) return null;
  const path = new Map([[start, first]]);
  const walk = (d, stop) => { let prev = first; for (let x = start + d; x >= main.x0 && x <= main.x1; x += d) { const r = runs(x).find(r => r[1] >= prev[0] - 2 && r[0] <= prev[1] + 2); if (!r || stop(r)) break; path.set(x, r); prev = r; } };
  walk(dir, () => false);
  walk(-dir, r => r[1] - r[0] > Math.max(thin * 3.2, front * 0.16)); // stop where the front begins
  const xs = [...path.keys()], a0 = Math.min(...xs), a1 = Math.max(...xs), hingeX = dir < 0 ? a1 : a0;
  const y0 = Math.max(0, Math.min(...[...path.values()].map(r => r[0])) - 2), y1 = Math.min(h - 1, Math.max(...[...path.values()].map(r => r[1])) + 2);
  const aw = a1 - a0 + 1, ah = y1 - y0 + 1;
  if (aw < len * 0.5) return null;

  // Output runs left to right from hinge to tip.
  const out = makeCanvas(aw, ah), od = new ImageData(aw, ah);
  for (const [x, r] of path) for (let y = Math.max(y0, r[0] - 1); y <= Math.min(y1, r[1] + 1); y++) {
    const s = (y * w + x) * 4, d = ((y - y0) * aw + Math.abs(x - hingeX)) * 4;
    for (let i = 0; i < 4; i++) od.data[d + i] = img.data[s + i];
  }
  out.getContext('2d').putImageData(od, 0, 0);
  let hy = 0, hn = 0;
  for (let i = 0; i < Math.min(20, aw); i++) { const r = path.get(hingeX + dir * i); if (r) { hy += (r[0] + r[1]) / 2 - y0; hn++; } }
  // The front's height in this photo sets the scale, since the front view tells us its real height.
  let top = h, bottom = 0;
  for (let y = main.y0; y <= main.y1; y++) for (let x = Math.min(edge, hingeX); x <= Math.max(edge, hingeX); x++) if (solid[y * w + x]) { top = Math.min(top, y); bottom = Math.max(bottom, y); }
  return { image: out, length: aw / (bottom - top + 1), height: ah / (bottom - top + 1), hinge: hy / hn / ah };
}

export function prepareGlasses(source) {
  const sw = source.naturalWidth || source.width, sh = source.naturalHeight || source.height;
  if (!sw || !sh) throw new Error('This picture could not be read. Try a JPG or PNG.');
  const k = Math.min(1, MAX / Math.max(sw, sh));
  let w = Math.round(sw * k), h = Math.round(sh * k);
  const full = makeCanvas(w, h), fctx = full.getContext('2d', { willReadFrequently: true });
  fctx.imageSmoothingQuality = 'high';
  fctx.drawImage(source, 0, 0, w, h);
  let img = fctx.getImageData(0, 0, w, h);
  const photo = new Uint8ClampedArray(img.data), warnings = [];
  const backdrop = removeBackdrop(img.data, w, h);
  const FAINT = backdrop === 'cutout' ? 90 : 40; // opacity that counts as part of the glasses
  if (backdrop === 'busy') warnings.push('The background is busy, so the cutout may be rough. A plain white background works best.');

  // Keep the glasses, drop stray text, logos and specks. The glasses are the widest thing; parts of them sit at the same height.
  let solid = new Uint8Array(w * h);
  for (let p = 0; p < w * h; p++) solid[p] = img.data[p * 4 + 3] > FAINT ? 1 : 0;
  const found = regions(solid, w, h), size = r => (r.x1 - r.x0 + 1) * (r.y1 - r.y0 + 1);
  if (!found.list.length) throw new Error('No glasses found. The frame may be the same colour as the background.');
  const main = found.list.reduce((a, b) => size(b) > size(a) ? b : a);
  const keep = found.list.filter(r => r === main || (size(r) > size(main) * 0.02 && Math.min(r.y1, main.y1) - Math.max(r.y0, main.y0) > (r.y1 - r.y0) * 0.6));
  const keepIds = new Uint8Array(found.list.length + 1);
  for (const r of keep) keepIds[r.id] = 1;
  for (let p = 0; p < w * h; p++) solid[p] = keepIds[found.label[p]];
  let x0 = w, x1 = 0, y0 = h, y1 = 0;
  for (let p = 0; p < w * h; p++) if (solid[p] && img.data[p * 4 + 3] > 90) {
    const x = p % w, y = (p - x) / w;
    if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
  }
  const cw = x1 - x0 + 1, ch = y1 - y0 + 1;
  if (cw < 60 || ch < 15) throw new Error('The glasses are too small in this picture. Try a larger one.');
  const ratio = cw / ch;
  if (ratio < 1.5 || ratio > 5) warnings.push('This does not look like a straight front view. Use the photo that faces the glasses head-on.');
  const touch = spread(solid, w, h, 1, 1); // soft edge pixels stay only beside the glasses
  for (let p = 0; p < w * h; p++) if (!touch[p] || (found.label[p] && !solid[p])) img.data[p * 4 + 3] = 0;

  const px = new Uint8ClampedArray(cw * ch * 4), raw = new Uint8ClampedArray(cw * ch * 4);
  for (let y = 0; y < ch; y++) {
    const s = ((y + y0) * w + x0) * 4;
    px.set(img.data.subarray(s, s + cw * 4), y * cw * 4); raw.set(photo.subarray(s, s + cw * 4), y * cw * 4);
  }
  w = cw; h = ch;
  const n = w * h;

  // See-through areas show up as enclosed holes. Close tiny breaks in thin rims first.
  const open = new Uint8Array(n);
  solid = new Uint8Array(n);
  for (let p = 0; p < n; p++) solid[p] = px[p * 4 + 3] > FAINT ? 1 : 0;
  const sealed = spread(solid, w, h, 2, 1);
  for (let p = 0; p < n; p++) open[p] = sealed[p] ? 0 : 1;
  const gaps = regions(open, w, h), holes = gaps.list.filter(r => r.x0 > 0 && r.y0 > 0 && r.x1 < w - 1 && r.y1 < h - 1 && r.area > n * 0.003);
  const inside = (a, b) => a.x0 > b.x0 && a.x1 < b.x1 && a.y0 > b.y0 && a.y1 < b.y1;
  // A hole that wraps around a lens-sized hole is the body of a see-through frame, not a gap.
  const body = new Set(holes.filter(b => holes.some(a => a !== b && a.area > n * 0.05 && inside(a, b))).map(r => r.id));
  const role = new Uint8Array(gaps.list.length + 1); // 1 left lens, 2 right lens, 3 frame body
  for (const r of holes) {
    const mid = (r.x0 + r.x1) / 2 / w;
    role[r.id] = body.has(r.id) ? 3 : Math.abs(mid - 0.5) < 0.1 ? 0 : mid < 0.5 ? 1 : 2;
  }
  const bodyMask = new Uint8Array(n), clearSide = [0, 1].map(side => {
    const m = new Uint8Array(n);
    for (let p = 0; p < n; p++) if (role[gaps.label[p]] === side + 1) m[p] = 1;
    return { m, hull: hull(m, w, h, side) };
  });
  if (body.size) {
    for (let p = 0; p < n; p++) if (role[gaps.label[p]] === 3) bodyMask[p] = 1;
    const wide = spread(bodyMask, w, h, 3, 1);
    for (let p = 0; p < n; p++) if (wide[p] && !clearSide[0].hull.mask[p] && !clearSide[1].hull.mask[p] && px[p * 4 + 3] < 120) {
      for (let c = 0; c < 3; c++) px[p * 4 + c] = raw[p * 4 + c];
      px[p * 4 + 3] = 120;
    }
  }

  let kind = 'none', lenses = [];
  const tint = [0, 1].map(side => growLens(raw, solid, clearSide[side].m, w, h, side));
  const area = list => list.every(Boolean) ? list[0].area + list[1].area : 0;
  const clearHulls = clearSide.map(s => s.hull.area > n * 0.06 ? s.hull : null);
  if (area(clearHulls) && area(clearHulls) > area(tint)) { kind = 'clear'; lenses = clearHulls; }
  else {
    if (!area(tint)) {
      const guess = [0, 1].map(side => tint[side] || guessLens(solid, w, h, side));
      if (area(guess)) { lenses = guess; warnings.push('The lens edges are hard to see in this photo, so they were estimated.'); }
    } else lenses = tint;
    if (lenses.length) {
      // A pale, colourless lens is see-through, even if it is not quite the backdrop colour.
      let light = 0, count = 0;
      for (const l of lenses) for (let p = 0; p < n; p += 7) if (l.mask[p]) { light += Math.min(raw[p * 4], raw[p * 4 + 1], raw[p * 4 + 2]); count++; }
      kind = light / count > 205 ? 'clear' : 'tinted';
    }
  }
  const lensMask = new Uint8Array(n);
  for (const l of lenses) for (let p = 0; p < n; p++) if (l.mask[p]) lensMask[p] = 1;
  const lensY = lenses.length ? (lenses[0].y0 + lenses[0].y1 + lenses[1].y0 + lenses[1].y1) / 4 / h : 0.5;

  // Compare left and right: a 3/4 view is lopsided.
  let lop = 0, cols = 0;
  const top = x => { for (let y = 0; y < h; y++) if (solid[y * w + x]) return y; return h; };
  const bot = x => { for (let y = h - 1; y >= 0; y--) if (solid[y * w + x]) return y; return 0; };
  for (let x = 2; x < w / 2; x += 3) { lop += Math.abs(top(x) - top(w - 1 - x)) + Math.abs(bot(x) - bot(w - 1 - x)); cols += 2; }
  const widths = lenses.map(l => l.x1 - l.x0), uneven = lenses.length ? Math.min(...widths) / Math.max(...widths) < 0.86 : false;
  if ((lop / cols / h > 0.13 || uneven) && !warnings.some(m => m.includes('front view'))) warnings.push('The left and right sides look different, so this may be an angled photo. A straight front view fits best.');

  // Where the arms attach, and what colour they are.
  let hy = 0, hn = 0; const col = [0, 0, 0];
  const band = Math.max(3, Math.round(w * 0.03));
  for (let y = 0; y < h; y++) for (let x = 0; x < band; x++) for (const xx of [x, w - 1 - x]) {
    const i = (y * w + xx) * 4;
    if (px[i + 3] > 110) { hy += y; hn++; col[0] += px[i]; col[1] += px[i + 1]; col[2] += px[i + 2]; }
  }
  const armColor = hn ? col.map(v => Math.round(v / hn)) : [40, 40, 40];

  // Clear lenses: wipe what shows through the glass (the far arms), but only if it is a real shape, not a sliver of rim.
  const wipe = new Uint8Array(n);
  if (kind === 'tinted') wipe.set(lensMask);
  else if (kind === 'clear') {
    const extra = new Uint8Array(n);
    const holesWide = spread(clearSide[0].m.map((v, p) => v | clearSide[1].m[p]), w, h, 3, 1);
    for (let p = 0; p < n; p++) { if (holesWide[p] && !solid[p]) wipe[p] = 1; else if (lensMask[p] && !holesWide[p]) extra[p] = 1; }
    const parts = regions(extra, w, h), rim = new Uint8Array(parts.list.length + 1), big = new Uint8Array(n);
    const deep = spread(lensMask, w, h, 1, -1);
    for (let p = 0; p < n; p++) if (!deep[p]) rim[parts.label[p]] = 1;
    for (let p = 0; p < n; p++) { const id = parts.label[p]; if (id && (!rim[id] || parts.list[id - 1].area > n * 0.003)) big[p] = 1; }
    const all = spread(big, w, h, 3, 1);
    for (let p = 0; p < n; p++) if (all[p] && deep[p]) wipe[p] = 1;
  }

  // Folded arms hanging below the lenses would end up on the cheeks: below mid-lens, keep only what hugs a lens.
  if (lenses.length) {
    // Rim thickness: how far the picture reaches below the lens, at its thinnest of three spots, so a crossing arm doesn't count.
    const lastSeen = x => { for (let y = h - 1; y >= 0; y--) if (px[(y * w + x) * 4 + 3] > FAINT) return y; return 0; };
    const rims = lenses.map(l => Math.min(...[0.35, 0.5, 0.65].map(f => lastSeen(Math.round(l.x0 + (l.x1 - l.x0) * f)) - l.y1)));
    const rim = Math.min(Math.max(3, ...rims), h * 0.15), low = Math.max(...lenses.map(l => l.y1)), mid = lensY * h;
    if (h - 1 - low - rim > h * 0.06) {
      const near = spread(lensMask, w, h, Math.round(rim * 1.4) + 2, 1);
      for (let p = 0; p < n; p++) if (p / w > mid && !near[p]) { wipe[p] = 1; solid[p] = 0; }
    }
  }

  if (kind === 'tinted') for (const l of lenses) cleanLens(raw, l.mask, w, h);

  const frame = makeCanvas(w, h), lens = makeCanvas(w, h);
  const lensImg = new ImageData(w, h), frameImg = new ImageData(px, w, h);
  const under = lenses.length ? spread(lensMask, w, h, 2, 1) : lensMask; // tuck the lens slightly under the rim
  for (let p = 0; p < n; p++) {
    const i = p * 4;
    if (under[p] && (solid[p] || lensMask[p])) {
      for (let c = 0; c < 3; c++) lensImg.data[i + c] = kind === 'tinted' ? raw[i + c] : 255;
      lensImg.data[i + 3] = 255;
    }
    if (wipe[p]) px[i + 3] = 0;
  }
  frame.getContext('2d').putImageData(frameImg, 0, 0);
  lens.getContext('2d').putImageData(lensImg, 0, 0);

  // Blurred silhouette, used as the shadow the frame casts on the skin.
  const pad = Math.round(w * 0.05), shadow = makeCanvas(w + pad * 2, h + pad * 2), s = shadow.getContext('2d');
  s.filter = `blur(${Math.round(w * 0.012)}px)`;
  s.drawImage(frame, pad, pad);
  s.filter = 'none'; s.globalCompositeOperation = 'source-in';
  s.fillStyle = '#1a0d08'; s.fillRect(0, 0, shadow.width, shadow.height);

  return { frame, lens, shadow, pad: pad / w, ratio: w / h, kind, lensY, hingeY: hn ? hy / hn / h : 0.3, armColor, warnings };
}

// Four built-in frames, drawn here so the demo works before you add your own.
export function sampleFrames() {
  const draw = (fn) => { const c = makeCanvas(1000, 400), g = c.getContext('2d'); g.lineJoin = g.lineCap = 'round'; fn(g); return c; };
  const both = (g, fn) => { fn(g); g.save(); g.translate(1000, 0); g.scale(-1, 1); fn(g); g.restore(); };
  const line = (g, w, pts) => { g.lineWidth = w; g.beginPath(); g.moveTo(...pts[0]); for (const p of pts.slice(1)) p.length === 2 ? g.lineTo(...p) : p.length === 4 ? g.quadraticCurveTo(...p) : g.bezierCurveTo(...p); };
  const round = draw(g => {
    g.strokeStyle = '#17181b';
    both(g, g => { g.lineWidth = 26; g.beginPath(); g.ellipse(262, 205, 178, 168, 0, 0, 7); g.stroke(); line(g, 34, [[84, 150], [28, 138]]); g.stroke(); });
    line(g, 26, [[436, 180], [500, 128, 564, 180]]); g.stroke();
  });
  const tortoise = draw(g => {
    both(g, g => { line(g, 46, [[70, 62], [250, 34, 440, 66], [462, 200, 408, 322], [270, 392, 120, 330], [58, 210, 70, 62]]); g.closePath(); g.stroke(); line(g, 52, [[70, 84], [30, 78]]); g.stroke(); });
    line(g, 42, [[446, 128], [500, 92, 554, 128]]); g.stroke();
    g.globalCompositeOperation = 'source-in'; g.fillStyle = '#5b3018'; g.fillRect(0, 0, 1000, 400);
    g.globalCompositeOperation = 'source-atop';
    let r = 7; const rnd = () => (r = (r * 16807) % 2147483647) / 2147483647;
    for (let i = 0; i < 340; i++) { g.fillStyle = ['#2a140a', '#a8642a', '#c98a45', '#3a1c0d'][i % 4]; g.globalAlpha = 0.55; g.beginPath(); g.ellipse(rnd() * 1000, rnd() * 400, 8 + rnd() * 26, 5 + rnd() * 13, rnd() * 3, 0, 7); g.fill(); }
  });
  const aviator = draw(g => {
    both(g, g => {
      line(g, 13, [[86, 62], [250, 22, 434, 66], [470, 190, 372, 316], [250, 420, 138, 306], [62, 200, 86, 62]]); g.closePath();
      const t = g.createLinearGradient(0, 40, 0, 380); t.addColorStop(0, '#2f3a34'); t.addColorStop(1, '#66705f'); g.fillStyle = t; g.fill();
      g.strokeStyle = '#c39a4a'; g.stroke(); line(g, 18, [[84, 74], [26, 70]]); g.stroke();
    });
    g.strokeStyle = '#c39a4a'; line(g, 12, [[410, 52], [500, 36, 590, 52]]); g.stroke(); line(g, 12, [[446, 150], [500, 108, 554, 150]]); g.stroke();
  });
  const cat = draw(g => {
    g.strokeStyle = '#8f1f2d';
    both(g, g => { line(g, 38, [[40, 44], [220, 58, 430, 98], [468, 200, 398, 300], [270, 372, 150, 304], [70, 220, 40, 44]]); g.closePath(); g.stroke(); });
    line(g, 32, [[446, 160], [500, 122, 554, 160]]); g.stroke();
  });
  return [
    { name: 'Round black', image: round, width: 138 },
    { name: 'Square tortoise', image: tortoise, width: 142 },
    { name: 'Gold aviator', image: aviator, width: 140 },
    { name: 'Red cat-eye', image: cat, width: 140 },
  ];
}
