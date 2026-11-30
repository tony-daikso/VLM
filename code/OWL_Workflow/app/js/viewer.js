// NiiVue wrapper for the OWL workflow site. NiiVue 0.65.0 vendored in ../vendor/ (no CDN, works offline).
// Volumes: [0] CT (int16 HU), [1] organ units label (uint8), [2] optional attention heatmap (float32).
// Mesh and heat logic adapted from OWL_ITK/viewer/js/app.js.
import { Niivue, NVMesh, NVImage, SLICE_TYPE } from "../vendor/niivue-0.65.0.js";
import { labelBBoxes, buildUnitMesh, buildIsoMesh } from "./meshing.js?v=20261129-heat3d";

const V_CT = 0, V_LAB = 1;
let pan3DX = 0, pan3DY = 0;

function reset3DPan() {
  pan3DX = 0;
  pan3DY = 0;
}

export const nv = new Niivue({
  backColor: [0, 0, 0, 1],
  show3Dcrosshair: false,           // reference 3D tile has no crosshair
  isColorbar: false,
  showLegend: false,
  multiplanarShowRender: 1,          // ALWAYS -> four-panel incl. 3D
  multiplanarLayout: 2,              // GRID
  dragMode: 3,                       // right-drag pans, wheel zooms 2D
  crosshairColor: [0.176, 0.831, 0.749, 0.95],   // teal #2DD4BF, thin (reference UI)
  crosshairWidth: 1,
  crosshairWidthUnit: "mm",          // re-scaled after each draw so the 2D line stays ~1 px
  isOrientCube: false,
  isOrientationTextVisible: false,   // drawn as HTML overlays at tile edges instead
  fontColor: [0.62, 0.66, 0.72, 1],
  measureLineColor: [1, 0.84, 0.25, 1],
  measureTextColor: [1, 0.84, 0.25, 1],
  dragModePrimary: 8,                // crosshair; switched to 2 (measurement) by the ruler tool
  isRadiologicalConvention: true,    // patient right on screen left
  forceDevicePixelRatio: 0,
  colorbarHeight: 0.03,
  multiplanarEqualSize: true,
  dragAndDropEnabled: false,
  loadingText: "",
});
nv.setMeshThicknessOn2D(0);

export const VS = {
  lut: new Map(),            // id -> {rgb, name}
  labelOp: 0.35, labelShown: false, highlight: null,   // Set of unit ids or null
  heatOp: 0.65, heatThr: 0.15, att: null, attSeq: 0, attUrl: null, heatGeom: new Map(),
  win: [400, 40], bboxes: null, stats: null, bboxesFor: null, bodyBox: null, bodyBox2D: null, focus3D: null,
  mode3d: "mesh", meshWant: new Map(), geom: new Map(), syncing: false, layout: "quad",
  onLocation: null, onDraw: null,
  labelMode: "outline", labFull: null, labEdge: null, dims: null, ruler: false,
};

// ---------- labels ----------
export function parseLabelsTxt(txt) {      // ITK-SNAP labels.txt (fallback when labels.json is absent)
  const out = [];
  for (const line of txt.split(/\r?\n/)) {
    const m = line.match(/^\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+([\d.eE+-]+)\s+(\d+)\s+(\d+)\s+"(.*)"\s*$/);
    if (!m || m[1] === "0") continue;
    out.push({ id: +m[1], key: "", name_zh: m[8].replace(/\s*\(.*\)\s*$/, ""), color: [+m[2], +m[3], +m[4]] });
  }
  return out;
}
export function fallbackColor(i) {        // golden-angle hues
  const h = (i * 137.508) % 360, s = 0.65, l = 0.55;
  const f = (n) => { const k = (n + h / 30) % 12; return Math.round(255 * (l - s * Math.min(l, 1 - l) * Math.max(-1, Math.min(k - 3, 9 - k, 1)))); };
  return [f(0), f(8), f(4)];
}
export function setLabels(list) {
  VS.lut = new Map();
  for (const l of list || []) {
    const id = +l.id;
    if (!Number.isFinite(id) || id === 0) continue;
    const c = Array.isArray(l.color) && l.color.length >= 3 ? l.color.map((v) => (v <= 1 && l.color.every((x) => x <= 1) ? Math.round(v * 255) : +v)) : fallbackColor(id);
    VS.lut.set(id, { rgb: c.slice(0, 3), name: l.name_zh || l.name || l.key || String(id), key: l.key || "" });
  }
}
export const unitColor = (id) => VS.lut.get(id)?.rgb ?? fallbackColor(id);
export const unitName = (id) => VS.lut.get(id)?.name ?? `單元 ${id}`;

export function applyLabelLut() {
  const lab = nv.volumes[V_LAB];
  if (!lab) return;
  const ids = new Set(VS.lut.keys());
  if (VS.stats) for (const id of VS.stats.keys()) ids.add(id);
  ids.delete(0);
  const I = [0], R = [0], G = [0], B = [0], A = [0], labels = [""];
  for (const id of [...ids].sort((a, b) => a - b)) {
    const [r, g, b] = unitColor(id);
    const a = !VS.highlight || VS.highlight.has(id) ? 255 : 45;
    I.push(id); R.push(r); G.push(g); B.push(b); A.push(a); labels.push(unitName(id));
  }
  lab.setColormapLabel({ I, R, G, B, A, labels });
  lab.opacity = labelOpacity();
  nv.updateGLVolume();
}
// outline = 1-voxel 3D boundary of each unit (precomputed once per case); fill = whole label at VS.labelOp
const labelOpacity = () => (!VS.labelShown || VS.labelMode === "off" ? 0 : VS.labelMode === "outline" ? 0.95 : VS.labelOp);
function edgeVolume(img, [nx, ny, nz]) {
  const out = new img.constructor(img.length), sxy = nx * ny;
  for (let z = 0; z < nz; z++) for (let y = 0; y < ny; y++) {
    let p = z * sxy + y * nx;
    for (let x = 0; x < nx; x++, p++) {
      const v = img[p];
      if (!v) continue;
      if (x === 0 || x === nx - 1 || y === 0 || y === ny - 1 ||
          img[p - 1] !== v || img[p + 1] !== v || img[p - nx] !== v || img[p + nx] !== v ||
          (z > 0 && img[p - sxy] !== v) || (z < nz - 1 && img[p + sxy] !== v)) out[p] = v;
    }
  }
  return out;
}
export function setLabelMode(mode) {          // "outline" | "fill" | "off"
  VS.labelMode = mode;
  const lab = nv.volumes[V_LAB];
  if (!lab || !VS.labFull) return;
  const want = mode === "outline" ? VS.labEdge : VS.labFull;
  if (lab.img !== want) lab.img = want;
  lab.opacity = labelOpacity();
  nv.updateGLVolume();
}
// unit id under a mm position, from the full (non-outline) label volume
export function unitAtMM(mm) {
  const lab = nv.volumes[V_LAB];
  if (!lab || !VS.labFull || !mm) return 0;
  const f = nv.mm2frac(mm), [nx, ny, nz] = VS.dims;
  const v = [Math.round(f[0] * nx - 0.5), Math.round(f[1] * ny - 0.5), Math.round(f[2] * nz - 0.5)];
  if (v[0] < 0 || v[1] < 0 || v[2] < 0 || v[0] >= nx || v[1] >= ny || v[2] >= nz) return 0;
  return VS.labFull[(v[2] * ny + v[1]) * nx + v[0]] || 0;
}

export function setLabelOpacity(v) { VS.labelOp = v; if (nv.volumes[V_LAB]) { nv.volumes[V_LAB].opacity = labelOpacity(); nv.updateGLVolume(); } }
export function setHighlight(ids) { VS.highlight = ids && ids.length ? new Set(ids.map(Number)) : null; applyLabelLut(); }

export function fadeInLabels(ms = 900) {
  const lab = nv.volumes[V_LAB];
  VS.labelShown = true;
  if (!lab) return Promise.resolve();
  if (ms <= 0) { lab.opacity = labelOpacity(); nv.updateGLVolume(); return Promise.resolve(); }
  const t0 = performance.now();
  return new Promise((res) => {
    const tick = () => {
      if (nv.volumes[V_LAB] !== lab) return res();
      const k = Math.min(1, (performance.now() - t0) / ms);
      lab.opacity = labelOpacity() * k;
      nv.updateGLVolume();
      if (k < 1) setTimeout(tick, 70); else res();
    };
    tick();
  });
}

// ---------- case loading ----------
export async function loadCase(ctUrl, labUrl) {
  clearAttention(false);
  VS.labelShown = false; VS.highlight = null; VS.meshWant = new Map(); VS.focus3D = null;
  VS.bodyBox2D = null;
  VS.geom.clear();
  const vols = [{ url: ctUrl, name: "ct.nii.gz", colormap: "gray", cal_min: VS.win[1] - VS.win[0] / 2, cal_max: VS.win[1] + VS.win[0] / 2 }];
  if (labUrl) vols.push({ url: labUrl, name: "units_label.nii.gz", opacity: 0 });
  await nv.loadVolumes(vols);
  const ct = nv.volumes[V_CT];
  ct.colorbarVisible = false;
  ct.cal_min = VS.win[1] - VS.win[0] / 2; ct.cal_max = VS.win[1] + VS.win[0] / 2;
  const lab = nv.volumes[V_LAB];
  if (lab) {
    lab.colorbarVisible = false;
    const dims = [lab.hdr.dims[1], lab.hdr.dims[2], lab.hdr.dims[3]];
    VS.bboxes = labelBBoxes(lab.img, dims);
    VS.stats = labelStats(lab, dims);
    VS.bboxesFor = lab.id;
    VS.dims = dims; VS.labFull = lab.img; VS.labEdge = edgeVolume(lab.img, dims);
    if (VS.labelMode === "outline") lab.img = VS.labEdge;
    applyLabelLut();
  } else { VS.bboxes = VS.stats = null; VS.bboxesFor = null; VS.labFull = VS.labEdge = null; }
  VS.ctDims = ct.hdr.dims.slice(1, 4);
  try { nv.clearMeasurements(); } catch (e) { /* older API */ }
  VS.bodyBox = bodyBBox(ct);
  VS.bodyBox2D = VS.bodyBox && sliceSpaceBox(ct, VS.bodyBox);
  nv.updateGLVolume();
  resetView();
  refresh3D();
  return { dims: ct.hdr.dims.slice(1, 4), pix: ct.hdr.pixDims.slice(1, 4), nUnits: VS.stats ? VS.stats.size : 0 };
}

export function hasLabels() { return !!nv.volumes[V_LAB]; }

function vox2mm(A, x, y, z) { return [0, 1, 2].map((k) => A[k][0] * x + A[k][1] * y + A[k][2] * z + A[k][3]); }

// per-label voxel count + centroid (mm) + bbox (mm)
function labelStats(lab, dims) {
  const [nx, ny, nz] = dims, img = lab.img, A = lab.hdr.affine;
  const acc = new Map();
  let p = 0;
  for (let z = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++, p++) {
    const v = img[p];
    if (!v) continue;
    let a = acc.get(v);
    if (!a) { a = [0, 0, 0, 0]; acc.set(v, a); }
    a[0]++; a[1] += x; a[2] += y; a[3] += z;
  }
  const out = new Map();
  for (const [id, a] of acc) {
    const b = VS.bboxes.get(id);
    const c1 = vox2mm(A, b[0], b[1], b[2]), c2 = vox2mm(A, b[3], b[4], b[5]);
    out.set(id, {
      n: a[0], centroid: vox2mm(A, a[1] / a[0], a[2] / a[0], a[3] / a[0]),
      bbox: [[0, 1, 2].map((k) => Math.min(c1[k], c2[k])), [0, 1, 2].map((k) => Math.max(c1[k], c2[k]))],
    });
  }
  return out;
}
export const unitStats = (id) => VS.stats?.get(+id) || null;

function bodyBBox(vol) {                 // HU > -400, coarse stride
  const [nx, ny, nz] = [vol.hdr.dims[1], vol.hdr.dims[2], vol.hdr.dims[3]];
  const sl = vol.hdr.scl_slope || 1, it = vol.hdr.scl_inter || 0, img = vol.img;
  const st = Math.max(1, Math.ceil(Math.max(nx, ny) / 160));
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let z = 0; z < nz; z++) for (let y = 0; y < ny; y += st) for (let x = 0; x < nx; x += st) {
    if (img[(z * ny + y) * nx + x] * sl + it > -400) {
      if (x < lo[0]) lo[0] = x; if (y < lo[1]) lo[1] = y; if (z < lo[2]) lo[2] = z;
      if (x > hi[0]) hi[0] = x; if (y > hi[1]) hi[1] = y; if (z > hi[2]) hi[2] = z;
    }
  }
  if (!isFinite(lo[0])) return null;
  const A = vol.hdr.affine, mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];
  for (const cx of [lo[0], hi[0]]) for (const cy of [lo[1], hi[1]]) for (const cz of [lo[2], hi[2]]) {
    const v = vox2mm(A, cx, cy, cz);
    for (let k = 0; k < 3; k++) { mn[k] = Math.min(mn[k], v[k]); mx[k] = Math.max(mx[k], v[k]); }
  }
  return [mn, mx];
}

function sliceSpaceBox(volume, [lo, hi]) {
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  for (const x of [lo[0], hi[0]]) for (const y of [lo[1], hi[1]]) for (const z of [lo[2], hi[2]]) {
    const frac = volume.convertMM2Frac([x, y, z], true);
    const point = volume.convertFrac2MM(frac, nv.opts.isSliceMM);
    for (let axis = 0; axis < 3; axis++) {
      min[axis] = Math.min(min[axis], point[axis]);
      max[axis] = Math.max(max[axis], point[axis]);
    }
  }
  return [...min, ...max].every(Number.isFinite) ? [min, max] : null;
}

// Use the full tile and fit its two anatomical axes at the same pixels per mm.
// NiiVue uses these bounds for both rendering and screen-to-voxel navigation.
let sliceViewport = null;
for (const method of ["screenFieldOfViewExtendedMM", "screenFieldOfViewExtendedVox"]) {
  const getFieldOfView = nv[method].bind(nv);
  nv[method] = function (orientation) {
    const field = getFieldOfView(orientation);
    if (!sliceViewport) return field;
    const [lo, hi] = VS.bodyBox2D.map((point) => this.swizzleVec3MM(point, orientation));
    const [width, height] = sliceViewport;
    const margin = 1.025;
    const mmPerPixel = Math.max(
      Math.max(20, (hi[0] - lo[0]) * margin) / width,
      Math.max(20, (hi[1] - lo[1]) * margin) / height,
    );
    for (let axis = 0; axis < 2; axis++) {
      const center = (lo[axis] + hi[axis]) / 2;
      const span = sliceViewport[axis] * mmPerPixel;
      field.mnMM[axis] = center - span / 2;
      field.mxMM[axis] = center + span / 2;
      field.fovMM[axis] = span;
    }
    return field;
  };
}
const draw2D = nv.draw2D.bind(nv);
nv.draw2D = function (rect, orientation, sliceMM, imageSize) {
  if (!VS.bodyBox2D || orientation > SLICE_TYPE.SAGITTAL || !Number.isNaN(sliceMM)) {
    return draw2D(rect, orientation, sliceMM, imageSize);
  }
  const viewport = (rect[2] ? rect : [0, 0, this.canvas.width, this.canvas.height]).map(Math.round);
  if (viewport[2] < 1 || viewport[3] < 1) return draw2D(rect, orientation, sliceMM, imageSize);
  sliceViewport = viewport.slice(2);
  try {
    return draw2D(viewport, orientation, sliceMM);
  } finally {
    sliceViewport = null;
  }
};

// ---------- window ----------
export function setWindow(w, l) {
  VS.win = [w, l];
  const ct = nv.volumes[V_CT];
  if (!ct) return;
  ct.cal_min = l - w / 2; ct.cal_max = l + w / 2;
  nv.updateGLVolume();
}

// ---------- attention heatmap ----------
export function clearAttention(redraw = true) {
  VS.attSeq++;
  if (VS.att) {
    const v = VS.att; VS.att = null;
    if (nv.volumes.includes(v)) { try { nv.removeVolume(v); } catch (e) { /* ignore */ } }
  }
  if (redraw) nv.drawScene();
}

// returns {ok, max, peakMM} ; ok=false when the file cannot be loaded
export async function showAttention(url) {
  clearAttention(false);
  const seq = VS.attSeq;
  let img;
  try {
    img = await NVImage.loadFromUrl({ url, name: url.split("/").pop(), colormap: "hot", opacity: 0 });
  } catch (e) {
    return { ok: false, error: e.message || String(e) };
  }
  if (seq !== VS.attSeq) return { ok: false, stale: true };
  const sl = img.hdr.scl_slope || 1, it = img.hdr.scl_inter || 0;
  let mx = -Infinity, mi = 0;
  const d = img.img;
  for (let i = 0; i < d.length; i++) { const v = d[i]; if (v > mx) { mx = v; mi = i; } }
  const nx = img.hdr.dims[1], ny = img.hdr.dims[2];
  const x = mi % nx, y = Math.floor(mi / nx) % ny, z = Math.floor(mi / (nx * ny));
  nv.addVolume(img);
  VS.att = img; VS.attUrl = url;
  img.colorbarVisible = true;
  applyHeat(mx * sl + it);
  return { ok: true, max: mx * sl + it, peakMM: vox2mm(img.hdr.affine, x, y, z) };
}

export function applyHeat(maxV = null) {
  const v = VS.att;
  if (!v) return;
  const m = maxV ?? Math.max(Math.abs(v.global_max ?? 0), 1e-6);
  v._max = maxV ?? v._max ?? m;
  const top = Math.max(v._max, 1e-6);
  v.colormap = "hot";
  v.colormapType = 1;                 // ZERO_TO_MAX_TRANSPARENT_BELOW_MIN
  v.cal_min = Math.max(VS.heatThr * top, top * 1e-3);
  v.cal_max = top;
  v.opacity = VS.heatOp;
  nv.updateGLVolume();
  nv.drawScene();
}
export function setHeat({ op, thr } = {}) { if (op != null) VS.heatOp = op; if (thr != null) VS.heatThr = thr; applyHeat(); }
export const hasAttention = () => !!VS.att;

// 3D heat: nested iso-surfaces of the heat volume (outer = current threshold), drawn as meshes in the 3D tile.
// Levels are fractions of the heat maximum; inner shells are brighter/more opaque (hot colormap look).
const HEAT_SHELLS = [            // [position between threshold and max, rgb, relative opacity]
  [0.75, [255, 240, 120], 1.0],
  [0.4, [255, 140, 0], 0.7],
  [0, [235, 45, 25], 0.42],
];
function heatShellGeom(i) {
  const v = VS.att;
  if (!v || !VS.attUrl) return null;
  const thr = Math.min(0.97, Math.max(VS.heatThr, 1e-3));
  const lvl = Math.round((thr + (1 - thr) * HEAT_SHELLS[i][0]) * 1000) / 1000;
  const key = VS.attUrl + "|" + lvl;
  if (!VS.heatGeom.has(key)) {
    const sl = v.hdr.scl_slope || 1, it = v.hdr.scl_inter || 0;
    const raw = (lvl * Math.max(v._max, 1e-6) - it) / sl;
    let g = null;
    try { g = buildIsoMesh(v.img, [v.hdr.dims[1], v.hdr.dims[2], v.hdr.dims[3]], raw, v.hdr.affine, 4); } catch (e) { console.warn("heat mesh", e); }
    if (VS.heatGeom.size > 60) VS.heatGeom.delete(VS.heatGeom.keys().next().value);
    VS.heatGeom.set(key, g && g.tris.length ? { ...g, key } : null);
  }
  return VS.heatGeom.get(key);
}

// ---------- navigation ----------
export function moveCrosshairMM(mm) {
  nv.scene.crosshairPos = nv.mm2frac(mm);
  nv.createOnLocationChange();
  nv.drawScene();
}
// 2D slices show the whole body cross-section (reference behaviour: jumps move the crosshair, not the zoom)
function bodyView() { nv.setPan2Dxyzmm([0, 0, 0, 1]); }
export function resetView() {
  reset3DPan();
  VS.focus3D = null;
  nv.scene.volScaleMultiplier = 1;
  bodyView();
  if (VS.bodyBox2D) moveCrosshairMM(VS.bodyBox2D[0].map((v, k) => (v + VS.bodyBox2D[1][k]) / 2));
}
// jump to a point (hotspot) with a ±half mm box; focus 3D on bbox3D if given
export function focusPoint(mm, half = 45, bbox3D = null) {
  reset3DPan();
  moveCrosshairMM(mm);
  bodyView();
  VS.focus3D = bbox3D || [mm.map((v) => v - 2 * half), mm.map((v) => v + 2 * half)];
  nv.scene.volScaleMultiplier = 1;
  nv.drawScene();
}
export function focusUnit(id) {
  const s = unitStats(id);
  if (!s) return false;
  reset3DPan();
  moveCrosshairMM(s.centroid);
  bodyView();
  VS.focus3D = s.bbox;
  nv.scene.volScaleMultiplier = 1;
  nv.drawScene();
  return true;
}
// focus a group of units (organ): crosshair to the voxel-weighted centroid, zoom to the union bbox
export function focusUnits(ids) {
  const ss = (ids || []).map(unitStats).filter(Boolean);
  if (!ss.length) return false;
  reset3DPan();
  const n = ss.reduce((a, s) => a + s.n, 0);
  const c = [0, 1, 2].map((k) => ss.reduce((a, s) => a + s.centroid[k] * s.n, 0) / n);
  const bb = [[0, 1, 2].map((k) => Math.min(...ss.map((s) => s.bbox[0][k]))), [0, 1, 2].map((k) => Math.max(...ss.map((s) => s.bbox[1][k])))];
  moveCrosshairMM(c);
  bodyView();
  VS.focus3D = bb;
  nv.scene.volScaleMultiplier = 1;
  nv.drawScene();
  return true;
}
export function crosshairMM() { try { return nv.frac2mm(nv.scene.crosshairPos).slice(0, 3); } catch (e) { return null; } }
// slice index (1-based) of the axial plane through the crosshair, and number of axial slices
export function axialSlice() {
  const nz = VS.ctDims?.[2];
  if (!nz) return null;
  const z = Math.round(nv.scene.crosshairPos[2] * nz - 0.5);
  return { i: Math.max(1, Math.min(nz, z + 1)), n: nz };
}
// 3D camera presets (patient-facing anterior = azimuth 180)
const VIEWS3D = { front: [180, 15], back: [0, 15], right: [270, 10], left: [90, 10], top: [180, 89] };
export function setView3D(name) { const v = VIEWS3D[name]; if (v) { nv.setRenderAzimuthElevation(v[0], v[1]); } }
// ruler: primary drag measures; crosshair otherwise (ctrl/⌘-drag still moves the crosshair in NiiVue)
export function setRuler(on) { VS.ruler = !!on; nv.opts.dragModePrimary = on ? 2 : 8; }
export function clearMeasure() { try { nv.clearMeasurements(); } catch (e) { nv.document.completedMeasurements = []; nv.drawScene(); } }

export function zoomBy(f) {
  const p = nv.scene.pan2Dxyzmm, z0 = p[3], z = Math.max(0.3, Math.min(30, z0 * f));
  const mm = nv.frac2mm(nv.scene.crosshairPos);
  nv.scene.pan2Dxyzmm = [p[0] + (z0 - z) * mm[0], p[1] + (z0 - z) * mm[1], p[2] + (z0 - z) * mm[2], z];
  nv.scene.volScaleMultiplier = Math.max(0.3, Math.min(10, nv.scene.volScaleMultiplier * f));
  nv.drawScene();
}

// 3D camera frames the focus (unit / hotspot) or the body instead of the whole scan FOV
const _setPivot3D = nv.setPivot3D.bind(nv);
nv.setPivot3D = function () {
  _setPivot3D();
  const bb = VS.focus3D || VS.bodyBox;
  if (!bb) return;
  this.pivot3D = [0, 1, 2].map((k) => (bb[0][k] + bb[1][k]) / 2);
  const half = Math.hypot(...[0, 1, 2].map((k) => bb[1][k] - bb[0][k])) / 2;
  this.furthestFromPivot = Math.max(half * (VS.focus3D ? 1.15 : 0.9), 40);
};

// Move the rendered view in screen space while keeping its rotation pivot fixed.
const calculateMvpMatrix = nv.calculateMvpMatrix.bind(nv);
nv.calculateMvpMatrix = function (object, viewport, azimuth, elevation) {
  const matrices = calculateMvpMatrix(object, viewport, azimuth, elevation);
  if (!viewport?.[2] || !viewport[3] || (!pan3DX && !pan3DY)) return matrices;
  const bounds = this.canvas.getBoundingClientRect();
  if (!bounds.width || !bounds.height) return matrices;
  const x = 2 * pan3DX * this.canvas.width / (bounds.width * viewport[2]);
  const y = -2 * pan3DY * this.canvas.height / (bounds.height * viewport[3]);
  const [mvp] = matrices;
  for (let i = 0; i < 16; i += 4) {
    mvp[i] += x * mvp[i + 3];
    mvp[i + 1] += y * mvp[i + 3];
  }
  return matrices;
};

function install3DPan(canvas) {
  let drag = null;
  canvas.addEventListener("pointerdown", (e) => {
    if (e.button !== 2 || drag || !nv.volumes[V_CT]) return;
    const bounds = canvas.getBoundingClientRect();
    const x = (e.clientX - bounds.left) * canvas.width / bounds.width;
    const y = (e.clientY - bounds.top) * canvas.height / bounds.height;
    if (nv.inRenderTile(x, y) < 0) return;
    e.preventDefault();
    canvas.setPointerCapture(e.pointerId);
    drag = { id: e.pointerId, x: e.clientX, y: e.clientY };
  });
  canvas.addEventListener("pointermove", (e) => {
    if (drag?.id !== e.pointerId) return;
    if (!(e.buttons & 2)) {
      canvas.releasePointerCapture(e.pointerId);
      drag = null;
      return;
    }
    pan3DX += e.clientX - drag.x;
    pan3DY += e.clientY - drag.y;
    drag.x = e.clientX;
    drag.y = e.clientY;
    nv.drawScene();
  });
  const endDrag = (e) => {
    if (drag?.id === e.pointerId) drag = null;
  };
  canvas.addEventListener("pointerup", endDrag);
  canvas.addEventListener("pointercancel", endDrag);
  canvas.addEventListener("lostpointercapture", endDrag);
}

// ---------- layout / 3D ----------
export function setLayout(name) {
  VS.layout = name;
  const st = { quad: SLICE_TYPE.MULTIPLANAR, render: SLICE_TYPE.RENDER, axial: SLICE_TYPE.AXIAL, coronal: SLICE_TYPE.CORONAL, sagittal: SLICE_TYPE.SAGITTAL }[name] ?? SLICE_TYPE.MULTIPLANAR;
  nv.setMultiplanarLayout(2);
  if (name === "quad") {                 // reference layout: axial | coronal / sagittal | 3D, equal quadrants
    const e = 0.4999;
    nv.customLayout = [
      { sliceType: SLICE_TYPE.AXIAL, position: [0, 0, e, e] },
      { sliceType: SLICE_TYPE.CORONAL, position: [0.5, 0, e, e] },
      { sliceType: SLICE_TYPE.SAGITTAL, position: [0, 0.5, e, e] },
      { sliceType: SLICE_TYPE.RENDER, position: [0.5, 0.5, e, e] },
    ];
  } else nv.customLayout = null;
  nv.setSliceType(st);
}
export function set3DMode(m) { VS.mode3d = m; refresh3D(); }

// Meshes: NiiVue's unloadMesh() destroys an NVMesh, so only geometry is cached and NVMesh objects are rebuilt.
// syncMeshes() runs before every drawScene(), keeping nv.meshes == wanted set (pattern from OWL_ITK viewer).
export function setMeshUnits(want) {          // Map id -> opacity
  VS.meshWant = want || new Map();
  refresh3D();
}
function geomFor(id) {
  const lab = nv.volumes[V_LAB];
  if (!lab || VS.bboxesFor !== lab.id) return null;
  const k = lab.id + ":" + id;
  if (!VS.geom.has(k)) {
    const dims = [lab.hdr.dims[1], lab.hdr.dims[2], lab.hdr.dims[3]];
    const g = buildUnitMesh(VS.labFull || lab.img, dims, id, VS.bboxes.get(id), lab.hdr.affine);
    VS.geom.set(k, g && g.tris.length ? g : null);
  }
  return VS.geom.get(k);
}
function dropMesh(m) {
  const i = nv.meshes.indexOf(m);
  if (i >= 0) nv.meshes.splice(i, 1);
  try { if (m.pts) m.unloadMesh(nv.gl); } catch (e) { /* already freed */ }
}
function syncMeshes() {
  let gl = null;
  try { gl = nv.gl; } catch (e) { /* not attached */ }
  if (VS.syncing || !gl || gl.isContextLost()) return;
  VS.syncing = true;
  try {
    const lab = nv.volumes[V_LAB];
    const want = VS.mode3d === "mesh" && lab && VS.bboxesFor === lab.id ? VS.meshWant : new Map();
    // heat shells wanted (mesh mode only; volume mode renders the heat volume itself)
    const heatK = Math.min(1, VS.heatOp / 0.65);
    const heatWant = new Map();
    if (VS.att && VS.mode3d === "mesh" && heatK > 0.01) {
      HEAT_SHELLS.forEach((sh, i) => { const g = heatShellGeom(i); if (g) heatWant.set(i, { g, rgb: sh[1], op: Math.min(1, sh[2] * heatK) }); });
    }
    for (const m of [...nv.meshes]) {
      if (m.heatShell == null) continue;
      const w = heatWant.get(m.heatShell);
      if (!w || w.g.key !== m.heatKey || !m.pts || !m.tris) dropMesh(m);
      else if (Math.abs(m.opacity - w.op) > 1e-4) { m.opacity = w.op; m.updateMesh(nv.gl); }
    }
    for (const [i, w] of heatWant) {
      if (nv.meshes.some((m) => m.heatShell === i)) continue;
      const [r, gg, b] = w.rgb;
      const m = new NVMesh(Float32Array.from(w.g.pts), Uint32Array.from(w.g.tris), "熱圖", new Uint8Array([r, gg, b, 255]), w.op, true, nv.gl);
      m.heatShell = i; m.heatKey = w.g.key;
      nv.meshes.push(m);
    }
    // organs turn see-through while the heat is shown; the finding's contributing units stay a bit more solid
    const heatOn = heatWant.size > 0;
    const organOp = (id, op) => (heatOn ? Math.min(op, VS.highlight?.has(+id) ? 0.6 : 0.35) : op);
    for (const m of [...nv.meshes]) if (m.heatShell == null && (!want.has(m.unitId) || m.labId !== lab?.id || !m.pts || !m.tris)) dropMesh(m);
    const have = new Map(nv.meshes.filter((m) => m.heatShell == null).map((m) => [m.unitId, m]));
    for (const [id, op0] of want) {
      const op = organOp(id, op0);
      let m = have.get(id);
      if (!m) {
        const g = geomFor(id);
        if (!g) continue;
        const [r, gg, b] = unitColor(id);
        m = new NVMesh(Float32Array.from(g.pts), Uint32Array.from(g.tris), unitName(id), new Uint8Array([r, gg, b, 255]), op, true, nv.gl);
        m.unitId = id; m.labId = lab.id;
        nv.meshes.push(m);
      } else if (Math.abs(m.opacity - op) > 1e-4) {
        m.opacity = op; m.updateMesh(nv.gl);
      }
    }
    // draw order: translucent organs first (they write no depth), then heat shells outer -> inner, so the
    // heat is always seen through the organs ("x-ray" look) and the opaque core sits on top of its shells
    const ord = (m) => (m.heatShell == null ? -1 : 10 - m.heatShell);
    nv.meshes.sort((a, b) => ord(a) - ord(b));
  } catch (e) {
    console.warn("mesh sync", e);
  } finally { VS.syncing = false; }
}
const _drawScene = nv.drawScene.bind(nv);
nv.drawScene = function () { syncMeshes(); const r = _drawScene(); try { reportTiles(); } catch (e) { /* overlay only */ } return r; };

// tile rectangles (CSS px, relative to the canvas) for HTML overlays: [{kind, x, y, w, h}]
const KIND = { 0: "axial", 1: "coronal", 2: "sagittal", 4: "render" };
let _tileSig = "";
function reportTiles() {
  if (!VS.onDraw) return;
  const cv = nv.canvas; if (!cv) return;
  const sc = cv.width / Math.max(1, cv.clientWidth), W = cv.clientWidth, H = cv.clientHeight;
  const tiles = [];
  const quad = VS.layout === "quad";
  // keep the 2D crosshair ~1.2 canvas px wide regardless of zoom (width is in mm)
  const s2 = (nv.screenSlices || []).find((s) => s.axCorSag !== 4 && s.fovMM && s.fovMM[0] > 0);
  if (s2) {
    const want = 1.3 / (s2.leftTopWidthHeight[2] / s2.fovMM[0]);
    if (Math.abs(want - nv.opts.crosshairWidth) / want > 0.15) {
      nv.opts.crosshairWidth = want; nv.crosshairs3D = null;
      requestAnimationFrame(() => nv.drawScene());
    }
  }
  for (const s of nv.screenSlices || []) {
    const k = KIND[s.axCorSag]; if (!k || tiles.some((t) => t.kind === k)) continue;
    const [l, t, w, h] = s.leftTopWidthHeight.map((v) => v / sc);
    if (quad) {
      const qx = l + w / 2 < W / 2 ? 0 : 1, qy = t + h / 2 < H / 2 ? 0 : 1;
      tiles.push({ kind: k, x: qx * W / 2, y: qy * H / 2, w: W / 2, h: H / 2 });
    } else tiles.push({ kind: k, x: 0, y: 0, w: W, h: H });
  }
  const sig = JSON.stringify(tiles.map((t) => [t.kind, Math.round(t.x), Math.round(t.y), Math.round(t.w), Math.round(t.h)]));
  if (sig === _tileSig) return;
  _tileSig = sig;
  VS.onDraw(tiles);
}

export function refresh3D() {
  // mesh mode with nothing to show (no units yet / no label file) falls back to volume rendering
  if (VS.mode3d === "mesh" && VS.meshWant.size) nv.drawImage3D = () => {}; else delete nv.drawImage3D;
  nv.drawScene();
}

// ---------- init ----------
export async function initViewer(canvas) {
  await nv.attachToCanvas(canvas);
  install3DPan(canvas);
  nv.setRenderAzimuthElevation(180, 15);       // anterior view
  nv.opts.measureLineColor = [1, 0.84, 0.25, 1]; nv.opts.measureTextColor = [1, 0.84, 0.25, 1];
  nv.onLocationChange = (msg) => {
    if (!VS.onLocation) return;
    const vals = msg.values || [];
    const hu = vals[V_CT]?.value;
    const mm0 = msg.mm ? [...msg.mm].slice(0, 3) : null;
    const lab = VS.labFull ? unitAtMM(mm0) : Math.round(vals[V_LAB]?.value ?? 0);
    const ai = VS.att ? nv.volumes.indexOf(VS.att) : -1;
    const att = ai >= 0 ? vals[ai]?.value : null;
    VS.onLocation({ mm: msg.mm ? [...msg.mm].slice(0, 3) : null, hu, lab, labName: lab ? unitName(lab) : "", att });
  };
  window.nv = nv;
}
