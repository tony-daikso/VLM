// Surface-nets mesh extraction from an integer label volume (NIfTI voxel order x fastest).
// Returns {pts: Float32Array (mm, xyz...), tris: Uint32Array} or null if label absent.

// one pass: bounding box (voxel indices) of every label value
export function labelBBoxes(img, dims) {
  const [nx, ny, nz] = dims;
  const boxes = new Map();
  let p = 0;
  for (let z = 0; z < nz; z++) {
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++, p++) {
        const v = img[p];
        if (!v) continue;
        let b = boxes.get(v);
        if (!b) { b = [x, y, z, x, y, z]; boxes.set(v, b); continue; }
        if (x < b[0]) b[0] = x; if (y < b[1]) b[1] = y; if (z < b[2]) b[2] = z;
        if (x > b[3]) b[3] = x; if (y > b[4]) b[4] = y; if (z > b[5]) b[5] = z;
      }
    }
  }
  return boxes;
}

// affine: 4x4 row-major nested array (NIfTI sform/qform, voxel -> RAS mm)
export function buildUnitMesh(img, dims, label, bbox, affine, maxGrid = 128, smoothIter = 6) {
  if (!bbox) return null;
  const [nx, ny] = dims;
  const span = Math.max(bbox[3] - bbox[0], bbox[4] - bbox[1], bbox[5] - bbox[2]) + 1;
  const s = Math.max(1, Math.ceil(span / maxGrid));
  // sample grid with 1-cell zero padding on each side
  const g = [0, 1, 2].map(a => Math.floor((bbox[a + 3] - bbox[a]) / s) + 1 + 2);
  const [gx, gy, gz] = g;
  const occ = new Uint8Array(gx * gy * gz);
  for (let k = 1; k < gz - 1; k++) {
    const z = bbox[2] + (k - 1) * s;
    for (let j = 1; j < gy - 1; j++) {
      const y = bbox[1] + (j - 1) * s;
      const row = (z * ny + y) * nx;
      for (let i = 1; i < gx - 1; i++) {
        const x = bbox[0] + (i - 1) * s;
        if (img[row + x] === label) occ[(k * gy + j) * gx + i] = 1;
      }
    }
  }
  const G = (i, j, k) => occ[(k * gy + j) * gx + i];
  // one vertex per cell (cell = cube with lower corner i,j,k) that straddles the surface
  const cx = gx - 1, cy = gy - 1, cz = gz - 1;
  const vIndex = new Int32Array(cx * cy * cz).fill(-1);
  const verts = [];
  for (let k = 0; k < cz; k++) for (let j = 0; j < cy; j++) for (let i = 0; i < cx; i++) {
    let mask = 0, n = 0;
    for (let c = 0; c < 8; c++) {
      if (G(i + (c & 1), j + ((c >> 1) & 1), k + ((c >> 2) & 1))) { mask |= 1 << c; n++; }
    }
    if (n === 0 || n === 8) continue;
    // average of crossing-edge midpoints
    let sx = 0, sy = 0, sz = 0, m = 0;
    const edges = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
    for (const [a, b] of edges) {
      if (((mask >> a) & 1) === ((mask >> b) & 1)) continue;
      sx += ((a & 1) + (b & 1)) / 2; sy += (((a >> 1) & 1) + ((b >> 1) & 1)) / 2; sz += (((a >> 2) & 1) + ((b >> 2) & 1)) / 2; m++;
    }
    vIndex[(k * cy + j) * cx + i] = verts.length / 3;
    verts.push(i + sx / m, j + sy / m, k + sz / m);
  }
  if (verts.length === 0) return null;
  const C = (i, j, k) => vIndex[(k * cy + j) * cx + i];
  const tris = [];
  const quad = (a, b, c, d, flip) => {
    if (a < 0 || b < 0 || c < 0 || d < 0) return;
    if (flip) tris.push(a, c, b, a, d, c); else tris.push(a, b, c, a, c, d);
  };
  // for each grid edge with a sign change, connect the 4 cells sharing it
  // padding planes (index 0 and g-1) are all zero, so sign changes only occur where the neighbouring cells exist
  for (let k = 0; k < gz; k++) for (let j = 0; j < gy; j++) for (let i = 0; i < gx; i++) {
    const v0 = G(i, j, k);
    if (i < gx - 1 && v0 !== G(i + 1, j, k)) // x-edge: cells vary in y,z
      quad(C(i, j - 1, k - 1), C(i, j, k - 1), C(i, j, k), C(i, j - 1, k), !v0);
    if (j < gy - 1 && v0 !== G(i, j + 1, k)) // y-edge: cells vary in z,x
      quad(C(i - 1, j, k - 1), C(i - 1, j, k), C(i, j, k), C(i, j, k - 1), !v0);
    if (k < gz - 1 && v0 !== G(i, j, k + 1)) // z-edge: cells vary in x,y
      quad(C(i - 1, j - 1, k), C(i, j - 1, k), C(i, j, k), C(i - 1, j, k), !v0);
  }
  // Laplacian smoothing (in grid units), lambda 0.5
  const nv = verts.length / 3;
  let P = Float32Array.from(verts);
  const nbrs = Array.from({ length: nv }, () => new Set());
  for (let t = 0; t < tris.length; t += 3) {
    const a = tris[t], b = tris[t + 1], c = tris[t + 2];
    nbrs[a].add(b); nbrs[a].add(c); nbrs[b].add(a); nbrs[b].add(c); nbrs[c].add(a); nbrs[c].add(b);
  }
  for (let it = 0; it < smoothIter; it++) {
    const Q = new Float32Array(P.length);
    const lam = it % 2 === 0 ? 0.5 : -0.53;          // Taubin: shrink-free smoothing
    for (let v = 0; v < nv; v++) {
      let ax = 0, ay = 0, az = 0;
      const N = nbrs[v];
      for (const u of N) { ax += P[3 * u]; ay += P[3 * u + 1]; az += P[3 * u + 2]; }
      const n = N.size || 1;
      Q[3 * v] = P[3 * v] + lam * (ax / n - P[3 * v]);
      Q[3 * v + 1] = P[3 * v + 1] + lam * (ay / n - P[3 * v + 1]);
      Q[3 * v + 2] = P[3 * v + 2] + lam * (az / n - P[3 * v + 2]);
    }
    P = Q;
  }
  // grid coords -> voxel -> mm.  grid point (i,j,k) <-> voxel bbox0 + (i-1)*s
  const A = affine;
  const pts = new Float32Array(P.length);
  for (let v = 0; v < nv; v++) {
    const x = bbox[0] + (P[3 * v] - 1) * s, y = bbox[1] + (P[3 * v + 1] - 1) * s, z = bbox[2] + (P[3 * v + 2] - 1) * s;
    pts[3 * v] = A[0][0] * x + A[0][1] * y + A[0][2] * z + A[0][3];
    pts[3 * v + 1] = A[1][0] * x + A[1][1] * y + A[1][2] * z + A[1][3];
    pts[3 * v + 2] = A[2][0] * x + A[2][1] * y + A[2][2] * z + A[2][3];
  }
  // a mirrored affine (det<0) flips triangle winding
  const det = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
  const T = Uint32Array.from(tris);
  if (det < 0) for (let t = 0; t < T.length; t += 3) { const b = T[t + 1]; T[t + 1] = T[t + 2]; T[t + 2] = b; }
  return { pts, tris: T };
}

// Scalar iso-surface (surface nets with linear edge interpolation) of a float volume, e.g. an attention heatmap.
// data: raw voxel values (x fastest); iso: threshold in the same raw units (must be > 0; outside the volume counts as 0).
// Returns {pts: Float32Array (mm), tris: Uint32Array} or null when nothing reaches iso.
export function buildIsoMesh(data, dims, iso, affine, smoothIter = 4) {
  const [nx, ny, nz] = dims;
  if (!(iso > 0)) return null;
  let x0 = nx, y0 = ny, z0 = nz, x1 = -1, y1 = -1, z1 = -1;
  for (let z = 0, p = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++, p++) {
    if (!(data[p] >= iso)) continue;
    if (x < x0) x0 = x; if (y < y0) y0 = y; if (z < z0) z0 = z;
    if (x > x1) x1 = x; if (y > y1) y1 = y; if (z > z1) z1 = z;
  }
  if (x1 < 0) return null;
  // grid point (i,j,k) <-> voxel (x0-1+i, y0-1+j, z0-1+k); one padding layer each side
  const gx = x1 - x0 + 3, gy = y1 - y0 + 3, gz = z1 - z0 + 3;
  const F = new Float32Array(gx * gy * gz);
  for (let k = 0; k < gz; k++) {
    const z = z0 - 1 + k; if (z < 0 || z >= nz) continue;
    for (let j = 0; j < gy; j++) {
      const y = y0 - 1 + j; if (y < 0 || y >= ny) continue;
      const row = (z * ny + y) * nx, o = (k * gy + j) * gx;
      for (let i = 0; i < gx; i++) {
        const x = x0 - 1 + i; if (x < 0 || x >= nx) continue;
        const v = data[row + x]; F[o + i] = Number.isFinite(v) ? v : 0;
      }
    }
  }
  const G = (i, j, k) => F[(k * gy + j) * gx + i];
  const cx = gx - 1, cy = gy - 1, cz = gz - 1;
  const vIndex = new Int32Array(cx * cy * cz).fill(-1);
  const verts = [];
  const edges = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
  const val = new Float32Array(8);
  for (let k = 0; k < cz; k++) for (let j = 0; j < cy; j++) for (let i = 0; i < cx; i++) {
    let mask = 0, n = 0;
    for (let c = 0; c < 8; c++) {
      const v = G(i + (c & 1), j + ((c >> 1) & 1), k + ((c >> 2) & 1)); val[c] = v;
      if (v >= iso) { mask |= 1 << c; n++; }
    }
    if (n === 0 || n === 8) continue;
    let sx = 0, sy = 0, sz = 0, m = 0;
    for (const [a, b] of edges) {
      if (((mask >> a) & 1) === ((mask >> b) & 1)) continue;
      const d = val[b] - val[a], t = Math.abs(d) > 1e-12 ? Math.min(1, Math.max(0, (iso - val[a]) / d)) : 0.5;
      sx += (a & 1) + t * ((b & 1) - (a & 1));
      sy += ((a >> 1) & 1) + t * (((b >> 1) & 1) - ((a >> 1) & 1));
      sz += ((a >> 2) & 1) + t * (((b >> 2) & 1) - ((a >> 2) & 1));
      m++;
    }
    vIndex[(k * cy + j) * cx + i] = verts.length / 3;
    verts.push(i + sx / m, j + sy / m, k + sz / m);
  }
  if (!verts.length) return null;
  const C = (i, j, k) => (i < 0 || j < 0 || k < 0 || i >= cx || j >= cy || k >= cz) ? -1 : vIndex[(k * cy + j) * cx + i];
  const tris = [];
  const quad = (a, b, c, d, flip) => {
    if (a < 0 || b < 0 || c < 0 || d < 0) return;
    if (flip) tris.push(a, c, b, a, d, c); else tris.push(a, b, c, a, c, d);
  };
  for (let k = 0; k < gz; k++) for (let j = 0; j < gy; j++) for (let i = 0; i < gx; i++) {
    const v0 = G(i, j, k) >= iso;
    if (i < gx - 1 && v0 !== (G(i + 1, j, k) >= iso)) quad(C(i, j - 1, k - 1), C(i, j, k - 1), C(i, j, k), C(i, j - 1, k), !v0);
    if (j < gy - 1 && v0 !== (G(i, j + 1, k) >= iso)) quad(C(i - 1, j, k - 1), C(i - 1, j, k), C(i, j, k), C(i, j, k - 1), !v0);
    if (k < gz - 1 && v0 !== (G(i, j, k + 1) >= iso)) quad(C(i - 1, j - 1, k), C(i, j - 1, k), C(i, j, k), C(i - 1, j, k), !v0);
  }
  if (!tris.length) return null;
  const nV = verts.length / 3;
  let P = Float32Array.from(verts);
  if (smoothIter > 0) {               // Taubin smoothing over a CSR neighbour list
    const deg = new Int32Array(nV + 1);
    for (let t = 0; t < tris.length; t += 3) { deg[tris[t]] += 2; deg[tris[t + 1]] += 2; deg[tris[t + 2]] += 2; }
    const start = new Int32Array(nV + 1);
    for (let v = 0; v < nV; v++) start[v + 1] = start[v] + deg[v];
    const nb = new Int32Array(start[nV]), fill = start.slice(0, nV);
    for (let t = 0; t < tris.length; t += 3) {
      const a = tris[t], b = tris[t + 1], c = tris[t + 2];
      nb[fill[a]++] = b; nb[fill[a]++] = c; nb[fill[b]++] = a; nb[fill[b]++] = c; nb[fill[c]++] = a; nb[fill[c]++] = b;
    }
    for (let it = 0; it < smoothIter; it++) {
      const Q = new Float32Array(P.length), lam = it % 2 === 0 ? 0.5 : -0.53;
      for (let v = 0; v < nV; v++) {
        const s = start[v], e = start[v + 1], n = e - s || 1;
        let ax = 0, ay = 0, az = 0;
        for (let q = s; q < e; q++) { const u = nb[q]; ax += P[3 * u]; ay += P[3 * u + 1]; az += P[3 * u + 2]; }
        Q[3 * v] = P[3 * v] + lam * (ax / n - P[3 * v]);
        Q[3 * v + 1] = P[3 * v + 1] + lam * (ay / n - P[3 * v + 1]);
        Q[3 * v + 2] = P[3 * v + 2] + lam * (az / n - P[3 * v + 2]);
      }
      P = Q;
    }
  }
  const A = affine, pts = new Float32Array(P.length);
  for (let v = 0; v < nV; v++) {
    const x = x0 - 1 + P[3 * v], y = y0 - 1 + P[3 * v + 1], z = z0 - 1 + P[3 * v + 2];
    pts[3 * v] = A[0][0] * x + A[0][1] * y + A[0][2] * z + A[0][3];
    pts[3 * v + 1] = A[1][0] * x + A[1][1] * y + A[1][2] * z + A[1][3];
    pts[3 * v + 2] = A[2][0] * x + A[2][1] * y + A[2][2] * z + A[2][3];
  }
  const det = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
  const T = Uint32Array.from(tris);
  if (det < 0) for (let t = 0; t < T.length; t += 3) { const b = T[t + 1]; T[t + 1] = T[t + 2]; T[t + 2] = b; }
  return { pts, tris: T };
}
