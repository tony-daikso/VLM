// "器官內部" (organ-inside) computations, all in the browser.
// - dilated unit mask (3 mm label grid, +1 voxel 6-neighbour = ~3 mm) mapped onto the CT grid (ct_hr or 3 mm) by world coords
// - masked CT crop (outside = -1024) + optional masked CAM crop, written as in-memory NIfTI for a second NiiVue instance
// - high-density connected components (26-connectivity) inside the dilated mask
import { buildUnitMesh } from "./meshing.js";

const BONE_RE = /^(T\d+|L\d+|S\d|C\d+|rib|ribs|sacrum|hip|femur|lumbar|thoracic|vertebra|spine|sternum|clavic|scapula|humerus|skull)/i;
export const isBoneUnit = (key) => BONE_RE.test(String(key || ""));
export function defaultThreshold(key) {
  if (/kidney/i.test(key)) return 200;
  return 130;                     // gallbladder and other soft organs
}

function inv4(A) {                // inverse of a 4x4 affine (rows), last row 0 0 0 1
  const [a, b, c] = [A[0], A[1], A[2]];
  const m = [[a[0], a[1], a[2]], [b[0], b[1], b[2]], [c[0], c[1], c[2]]];
  const det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
  const r = [
    [(m[1][1] * m[2][2] - m[1][2] * m[2][1]) / det, (m[0][2] * m[2][1] - m[0][1] * m[2][2]) / det, (m[0][1] * m[1][2] - m[0][2] * m[1][1]) / det],
    [(m[1][2] * m[2][0] - m[1][0] * m[2][2]) / det, (m[0][0] * m[2][2] - m[0][2] * m[2][0]) / det, (m[0][2] * m[1][0] - m[0][0] * m[1][2]) / det],
    [(m[1][0] * m[2][1] - m[1][1] * m[2][0]) / det, (m[0][1] * m[2][0] - m[0][0] * m[2][1]) / det, (m[0][0] * m[1][1] - m[0][1] * m[1][0]) / det],
  ];
  const t = [a[3], b[3], c[3]];
  return [0, 1, 2].map((i) => [r[i][0], r[i][1], r[i][2], -(r[i][0] * t[0] + r[i][1] * t[1] + r[i][2] * t[2])]);
}
const apply = (A, x, y, z) => [A[0][0] * x + A[0][1] * y + A[0][2] * z + A[0][3], A[1][0] * x + A[1][1] * y + A[1][2] * z + A[1][3], A[2][0] * x + A[2][1] * y + A[2][2] * z + A[2][3]];
const dims3 = (v) => [v.hdr.dims[1], v.hdr.dims[2], v.hdr.dims[3]];
const scl = (v) => [v.hdr.scl_slope && isFinite(v.hdr.scl_slope) ? v.hdr.scl_slope : 1, isFinite(v.hdr.scl_inter) ? v.hdr.scl_inter || 0 : 0];

// Build the masked region once per (unit, CT, label).  Threshold-dependent parts are in findComponents().
export function buildRegion(ct, lab, unitId, labBBox, cam = null) {
  const [lx, ly, lz] = dims3(lab);
  const L = lab.img;
  // label crop with 2-voxel margin; codes: 0 out, 1 dilation ring, 2 organ edge, 3 organ interior
  const lo = [Math.max(0, labBBox[0] - 2), Math.max(0, labBBox[1] - 2), Math.max(0, labBBox[2] - 2)];
  const hi = [Math.min(lx - 1, labBBox[3] + 2), Math.min(ly - 1, labBBox[4] + 2), Math.min(lz - 1, labBBox[5] + 2)];
  const cd = [hi[0] - lo[0] + 1, hi[1] - lo[1] + 1, hi[2] - lo[2] + 1];
  const inU = (x, y, z) => x >= 0 && y >= 0 && z >= 0 && x < lx && y < ly && z < lz && L[(z * ly + y) * lx + x] === unitId;
  const code = new Uint8Array(cd[0] * cd[1] * cd[2]);
  const N6 = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
  for (let z = 0; z < cd[2]; z++) for (let y = 0; y < cd[1]; y++) for (let x = 0; x < cd[0]; x++) {
    const X = x + lo[0], Y = y + lo[1], Z = z + lo[2];
    let c = 0;
    if (inU(X, Y, Z)) c = N6.some(([a, b, d]) => !inU(X + a, Y + b, Z + d)) ? 2 : 3;
    else if (N6.some(([a, b, d]) => inU(X + a, Y + b, Z + d))) c = 1;
    code[(z * cd[1] + y) * cd[0] + x] = c;
  }
  // CT crop = CT voxels covering the label crop
  const [nx, ny, nz] = dims3(ct);
  const Ainv = inv4(ct.hdr.affine), Alab = lab.hdr.affine, AlabInv = inv4(Alab);
  const cmin = [Infinity, Infinity, Infinity], cmax = [-Infinity, -Infinity, -Infinity];
  for (const X of [lo[0] - 0.5, hi[0] + 0.5]) for (const Y of [lo[1] - 0.5, hi[1] + 0.5]) for (const Z of [lo[2] - 0.5, hi[2] + 0.5]) {
    const w = apply(Alab, X, Y, Z), v = apply(Ainv, ...w);
    for (let k = 0; k < 3; k++) { cmin[k] = Math.min(cmin[k], v[k]); cmax[k] = Math.max(cmax[k], v[k]); }
  }
  const c0 = [0, 1, 2].map((k) => Math.max(0, Math.floor(cmin[k])));
  const c1 = [0, 1, 2].map((k, i) => Math.min([nx, ny, nz][i] - 1, Math.ceil(cmax[k])));
  const od = [c1[0] - c0[0] + 1, c1[1] - c0[1] + 1, c1[2] - c0[2] + 1];
  const n = od[0] * od[1] * od[2];
  const hu = new Float32Array(n).fill(-1024);
  const rc = new Uint8Array(n);                 // region code per CT-crop voxel
  const camOut = cam ? new Float32Array(n) : null;
  const [sl, it] = scl(ct);
  const C = ct.img;
  // composite transform CT voxel -> label voxel
  const M = [0, 1, 2].map((i) => [0, 1, 2, 3].map((j) => {
    let s = 0;
    for (let k = 0; k < 3; k++) s += AlabInv[i][k] * ct.hdr.affine[k][j];
    return s + (j === 3 ? AlabInv[i][3] : 0);
  }));
  let camM = null, camD = null, camI = null;
  if (cam) { camD = dims3(cam); camI = cam.img; const Ci = inv4(cam.hdr.affine); camM = [0, 1, 2].map((i) => [0, 1, 2, 3].map((j) => { let s = 0; for (let k = 0; k < 3; k++) s += Ci[i][k] * ct.hdr.affine[k][j]; return s + (j === 3 ? Ci[i][3] : 0); })); }
  let p = 0;
  for (let z = 0; z < od[2]; z++) for (let y = 0; y < od[1]; y++) for (let x = 0; x < od[0]; x++, p++) {
    const X = x + c0[0], Y = y + c0[1], Z = z + c0[2];
    const lxv = Math.round(M[0][0] * X + M[0][1] * Y + M[0][2] * Z + M[0][3]) - lo[0];
    const lyv = Math.round(M[1][0] * X + M[1][1] * Y + M[1][2] * Z + M[1][3]) - lo[1];
    const lzv = Math.round(M[2][0] * X + M[2][1] * Y + M[2][2] * Z + M[2][3]) - lo[2];
    if (lxv < 0 || lyv < 0 || lzv < 0 || lxv >= cd[0] || lyv >= cd[1] || lzv >= cd[2]) continue;
    const c = code[(lzv * cd[1] + lyv) * cd[0] + lxv];
    if (!c) continue;
    rc[p] = c;
    hu[p] = C[(Z * ny + Y) * nx + X] * sl + it;
    if (cam) {
      const a = Math.round(camM[0][0] * X + camM[0][1] * Y + camM[0][2] * Z + camM[0][3]);
      const b = Math.round(camM[1][0] * X + camM[1][1] * Y + camM[1][2] * Z + camM[1][3]);
      const d = Math.round(camM[2][0] * X + camM[2][1] * Y + camM[2][2] * Z + camM[2][3]);
      if (a >= 0 && b >= 0 && d >= 0 && a < camD[0] && b < camD[1] && d < camD[2]) camOut[p] = camI[(d * camD[1] + b) * camD[0] + a];
    }
  }
  const A = ct.hdr.affine;
  const affine = [0, 1, 2].map((i) => [A[i][0], A[i][1], A[i][2], A[i][0] * c0[0] + A[i][1] * c0[1] + A[i][2] * c0[2] + A[i][3]]).concat([[0, 0, 0, 1]]);
  const vox = ct.hdr.pixDims.slice(1, 4).map(Math.abs);
  return { unitId, dims: od, affine, hu, rc, cam: camOut, voxMM3: vox[0] * vox[1] * vox[2], voxMM: vox };
}

// connected components (26-conn) of hu >= thr inside the dilated mask; drop < minVox voxels
export function findComponents(R, thr, minVox = 3) {
  const [dx, dy, dz] = R.dims, n = dx * dy * dz;
  const comp = new Int32Array(n);
  const out = [];
  const stack = new Int32Array(n);
  let next = 0;
  for (let s = 0; s < n; s++) {
    if (comp[s] || !R.rc[s] || R.hu[s] < thr) continue;
    next++;
    let sp = 0; stack[sp++] = s; comp[s] = next;
    const vox = [];
    while (sp) {
      const q = stack[--sp]; vox.push(q);
      const x = q % dx, y = ((q / dx) | 0) % dy, z = (q / (dx * dy)) | 0;
      for (let c = -1; c <= 1; c++) for (let b = -1; b <= 1; b++) for (let a = -1; a <= 1; a++) {
        const X = x + a, Y = y + b, Z = z + c;
        if (X < 0 || Y < 0 || Z < 0 || X >= dx || Y >= dy || Z >= dz) continue;
        const r = (Z * dy + Y) * dx + X;
        if (!comp[r] && R.rc[r] && R.hu[r] >= thr) { comp[r] = next; stack[sp++] = r; }
      }
    }
    if (vox.length < minVox) { for (const q of vox) comp[q] = -1; continue; }
    let mx = -Infinity, peak = vox[0], sum = 0, edge = 0, ring = 0;
    const cs = [0, 0, 0], lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (const q of vox) {
      const h = R.hu[q]; sum += h; if (h > mx) { mx = h; peak = q; }
      const x = q % dx, y = ((q / dx) | 0) % dy, z = (q / (dx * dy)) | 0;
      cs[0] += x; cs[1] += y; cs[2] += z;
      lo[0] = Math.min(lo[0], x); lo[1] = Math.min(lo[1], y); lo[2] = Math.min(lo[2], z);
      hi[0] = Math.max(hi[0], x); hi[1] = Math.max(hi[1], y); hi[2] = Math.max(hi[2], z);
      if (R.rc[q] <= 2) edge++; if (R.rc[q] === 1) ring++;
    }
    const toMM = (x, y, z) => { const A = R.affine; return [0, 1, 2].map((i) => A[i][0] * x + A[i][1] * y + A[i][2] * z + A[i][3]); };
    const nv = vox.length;
    const px = peak % dx, py = ((peak / dx) | 0) % dy, pz = (peak / (dx * dy)) | 0;
    const b0 = toMM(lo[0], lo[1], lo[2]), b1 = toMM(hi[0], hi[1], hi[2]);
    const bbox = [[0, 1, 2].map((k) => Math.min(b0[k], b1[k]) - R.voxMM[k] / 2), [0, 1, 2].map((k) => Math.max(b0[k], b1[k]) + R.voxMM[k] / 2)];
    const flags = [];
    if (mx > 1000) flags.push("可能為手術夾/金屬（HU>1000）");
    else {
      // thin shell along the organ boundary (low fill of its bounding box, elongated) -> wall calcification?
      const ext = [0, 1, 2].map((k) => (hi[k] - lo[k] + 1) * R.voxMM[k]);
      const fill = (nv * R.voxMM3) / (ext[0] * ext[1] * ext[2]);
      if (edge / nv >= 0.9 && ring / nv >= 0.3 && fill < 0.2 && Math.max(...ext) >= 8) flags.push("可能為管壁鈣化（沿邊界薄層）");
      else if (ring / nv >= 0.5) flags.push("位於 mask 外緣（TS mask 可能未涵蓋此結石）");
    }
    out.push({ label: next, n: nv, volMM3: nv * R.voxMM3, maxHU: mx, meanHU: sum / nv, edgeFrac: edge / nv,
               centroid: toMM(cs[0] / nv, cs[1] / nv, cs[2] / nv), peak: toMM(px, py, pz), bbox,
               voxBox: [lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]], flags });
  }
  out.sort((a, b) => b.volMM3 - a.volMM3);
  out.forEach((c, i) => { c.rank = i + 1; });
  return { comps: out, labels: comp };
}

export function componentMesh(R, labels, c) {
  return buildUnitMesh(labels, R.dims, c.label, c.voxBox, R.affine, 128, 2);
}

// minimal NIfTI-1 (float32) writer, sform = affine
export function niftiBuffer(data, dims, affine, descrip = "owl inside") {
  const hdr = new ArrayBuffer(352);
  const v = new DataView(hdr);
  v.setInt32(0, 348, true);
  const dim = [3, dims[0], dims[1], dims[2], 1, 1, 1, 1];
  dim.forEach((d, i) => v.setInt16(40 + 2 * i, d, true));
  v.setInt16(70, 16, true);                    // datatype float32
  v.setInt16(72, 32, true);                    // bitpix
  const pix = [1, ...[0, 1, 2].map((k) => Math.hypot(affine[0][k], affine[1][k], affine[2][k])), 1, 1, 1, 1];
  pix.forEach((d, i) => v.setFloat32(76 + 4 * i, d, true));
  v.setFloat32(108, 352, true);                // vox_offset
  v.setFloat32(112, 1, true);                  // scl_slope
  v.setUint8(123, 2);                          // xyzt_units = mm
  for (let i = 0; i < Math.min(descrip.length, 79); i++) v.setUint8(148 + i, descrip.charCodeAt(i) & 0x7f);
  v.setInt16(252, 0, true);                    // qform_code
  v.setInt16(254, 1, true);                    // sform_code
  for (let r = 0; r < 3; r++) for (let c = 0; c < 4; c++) v.setFloat32(280 + 16 * r + 4 * c, affine[r][c], true);
  [0x6e, 0x2b, 0x31, 0].forEach((ch, i) => v.setUint8(344 + i, ch));   // "n+1\0"
  const out = new Uint8Array(352 + data.byteLength);
  out.set(new Uint8Array(hdr), 0);
  out.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength), 352);
  return out.buffer;
}
