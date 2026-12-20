// Brick-sparse narrow-band MeshSDF cooker, CPU sampler, and convex-hull CSR vertex adjacency builder.
// Ported from steel-metal (MeshSDF.swift, PairGeometryUpload.swift).

export const SDF_BRICK_SIZE = 8;
export const SDF_COARSE_STRIDE = 2;
export const SDF_BRICK_SAMPLES = 512; // 8 * 8 * 8
export const SDF_EMPTY_BRICK = 0xffffffff;

function normalizeVertices(vertices) {
  if (vertices instanceof Float32Array || (Array.isArray(vertices) && typeof vertices[0] === 'number')) {
    const nv = Math.floor(vertices.length / 3);
    const out = new Float32Array(nv * 3);
    for (let i = 0; i < nv * 3; i++) out[i] = vertices[i];
    return out;
  }
  const nv = vertices.length;
  const out = new Float32Array(nv * 3);
  for (let i = 0; i < nv; i++) {
    const v = vertices[i];
    out[i * 3] = v[0];
    out[i * 3 + 1] = v[1];
    out[i * 3 + 2] = v[2];
  }
  return out;
}

function normalizeIndices(indices) {
  if (indices instanceof Uint32Array) return indices;
  if (indices instanceof Uint16Array || (Array.isArray(indices) && typeof indices[0] === 'number')) {
    const out = new Uint32Array(indices.length);
    for (let i = 0; i < indices.length; i++) out[i] = indices[i];
    return out;
  }
  const nt = indices.length;
  const out = new Uint32Array(nt * 3);
  for (let i = 0; i < nt; i++) {
    const t = indices[i];
    out[i * 3] = t[0];
    out[i * 3 + 1] = t[1];
    out[i * 3 + 2] = t[2];
  }
  return out;
}

function edgeKey(a, b) {
  return a < b ? a * 4294967296 + b : b * 4294967296 + a;
}

// Closest point on triangle (A, B, C) to point P, returning squared distance, closest point,
// and feature tag: 0 = vertex (local 0,1,2), 1 = edge (local 0:ab, 1:bc, 2:ca), 2 = face.
function closestOnTriangle(px, py, pz, ax, ay, az, bx, by, bz, cx, cy, cz, out) {
  const abx = bx - ax, aby = by - ay, abz = bz - az;
  const acx = cx - ax, acy = cy - ay, acz = cz - az;
  const apx = px - ax, apy = py - ay, apz = pz - az;
  const d1 = abx * apx + aby * apy + abz * apz;
  const d2 = acx * apx + acy * apy + acz * apz;
  if (d1 <= 0 && d2 <= 0) {
    const dx = px - ax, dy = py - ay, dz = pz - az;
    out.dist2 = dx * dx + dy * dy + dz * dz;
    out.qx = ax; out.qy = ay; out.qz = az;
    out.feat = 0; out.sub = 0;
    return;
  }
  const bpx = px - bx, bpy = py - by, bpz = pz - bz;
  const d3 = abx * bpx + aby * bpy + abz * bpz;
  const d4 = acx * bpx + acy * bpy + acz * bpz;
  if (d3 >= 0 && d4 <= d3) {
    const dx = px - bx, dy = py - by, dz = pz - bz;
    out.dist2 = dx * dx + dy * dy + dz * dz;
    out.qx = bx; out.qy = by; out.qz = bz;
    out.feat = 0; out.sub = 1;
    return;
  }
  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
    const v = d1 / (d1 - d3);
    const qx = ax + v * abx, qy = ay + v * aby, qz = az + v * abz;
    const dx = px - qx, dy = py - qy, dz = pz - qz;
    out.dist2 = dx * dx + dy * dy + dz * dz;
    out.qx = qx; out.qy = qy; out.qz = qz;
    out.feat = 1; out.sub = 0;
    return;
  }
  const cpx = px - cx, cpy = py - cy, cpz = pz - cz;
  const d5 = abx * cpx + aby * cpy + abz * cpz;
  const d6 = acx * cpx + acy * cpy + acz * cpz;
  if (d6 >= 0 && d5 <= d6) {
    const dx = px - cx, dy = py - cy, dz = pz - cz;
    out.dist2 = dx * dx + dy * dy + dz * dz;
    out.qx = cx; out.qy = cy; out.qz = cz;
    out.feat = 0; out.sub = 2;
    return;
  }
  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) {
    const w = d2 / (d2 - d6);
    const qx = ax + w * acx, qy = ay + w * acy, qz = az + w * acz;
    const dx = px - qx, dy = py - qy, dz = pz - qz;
    out.dist2 = dx * dx + dy * dy + dz * dz;
    out.qx = qx; out.qy = qy; out.qz = qz;
    out.feat = 1; out.sub = 2;
    return;
  }
  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
    const w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
    const qx = bx + w * (cx - bx), qy = by + w * (cy - by), qz = bz + w * (cz - bz);
    const dx = px - qx, dy = py - qy, dz = pz - qz;
    out.dist2 = dx * dx + dy * dy + dz * dz;
    out.qx = qx; out.qy = qy; out.qz = qz;
    out.feat = 1; out.sub = 1;
    return;
  }
  const denom = 1 / (va + vb + vc);
  const v = vb * denom, w = vc * denom;
  const qx = ax + abx * v + acx * w;
  const qy = ay + aby * v + acy * w;
  const qz = az + abz * v + acz * w;
  const dx = px - qx, dy = py - qy, dz = pz - qz;
  out.dist2 = dx * dx + dy * dy + dz * dz;
  out.qx = qx; out.qy = qy; out.qz = qz;
  out.feat = 2; out.sub = 0;
}

// Point-to-AABB squared distance.
function pointBoxDist2(px, py, pz, lx, ly, lz, hx, hy, hz) {
  const dx = px < lx ? lx - px : px > hx ? px - hx : 0;
  const dy = py < ly ? ly - py : py > hy ? py - hy : 0;
  const dz = pz < lz ? lz - pz : pz > hz ? pz - hz : 0;
  return dx * dx + dy * dy + dz * dz;
}

// AABB-to-AABB squared distance.
function boxBoxDist2(alx, aly, alz, ahx, ahy, ahz, blx, bly, blz, bhx, bhy, bhz) {
  const dx = ahx < blx ? blx - ahx : bhx < alx ? alx - bhx : 0;
  const dy = ahy < bly ? bly - ahy : bhy < aly ? aly - bhy : 0;
  const dz = ahz < blz ? blz - ahz : bhz < alz ? alz - bhz : 0;
  return dx * dx + dy * dy + dz * dz;
}

// Build a simple top-down AABB BVH over triangles with angle-weighted pseudonormals
// for exact signed distance queries and conservative brick-to-triangle culling.
function buildMeshBVH(verts, tris) {
  const nv = verts.length / 3;
  const nt = tris.length / 3;
  const faceNormals = new Float32Array(nt * 3);
  const vertPseudo = new Float32Array(nv * 3);
  const edgePseudo = new Map();
  const triMin = new Float32Array(nt * 3);
  const triMax = new Float32Array(nt * 3);
  const triCen = new Float32Array(nt * 3);

  for (let t = 0; t < nt; t++) {
    const i0 = tris[t * 3], i1 = tris[t * 3 + 1], i2 = tris[t * 3 + 2];
    const ax = verts[i0 * 3], ay = verts[i0 * 3 + 1], az = verts[i0 * 3 + 2];
    const bx = verts[i1 * 3], by = verts[i1 * 3 + 1], bz = verts[i1 * 3 + 2];
    const cx = verts[i2 * 3], cy = verts[i2 * 3 + 1], cz = verts[i2 * 3 + 2];

    const abx = bx - ax, aby = by - ay, abz = bz - az;
    const acx = cx - ax, acy = cy - ay, acz = cz - az;
    const bcx = cx - bx, bcy = cy - by, bcz = cz - bz;
    const nx = aby * acz - abz * acy;
    const ny = abz * acx - abx * acz;
    const nz = abx * acy - aby * acx;
    const nl = Math.hypot(nx, ny, nz) || 1;
    const unx = nx / nl, uny = ny / nl, unz = nz / nl;
    faceNormals[t * 3] = unx;
    faceNormals[t * 3 + 1] = uny;
    faceNormals[t * 3 + 2] = unz;

    const lab = Math.hypot(abx, aby, abz) || 1;
    const lac = Math.hypot(acx, acy, acz) || 1;
    const lbc = Math.hypot(bcx, bcy, bcz) || 1;
    const angA = Math.acos(Math.max(-1, Math.min(1, (abx * acx + aby * acy + abz * acz) / (lab * lac))));
    const angB = Math.acos(Math.max(-1, Math.min(1, (-abx * bcx - aby * bcy - abz * bcz) / (lab * lbc))));
    const angC = Math.acos(Math.max(-1, Math.min(1, (acx * bcx + acy * bcy + acz * bcz) / (lac * lbc))));

    vertPseudo[i0 * 3] += unx * angA; vertPseudo[i0 * 3 + 1] += uny * angA; vertPseudo[i0 * 3 + 2] += unz * angA;
    vertPseudo[i1 * 3] += unx * angB; vertPseudo[i1 * 3 + 1] += uny * angB; vertPseudo[i1 * 3 + 2] += unz * angB;
    vertPseudo[i2 * 3] += unx * angC; vertPseudo[i2 * 3 + 1] += uny * angC; vertPseudo[i2 * 3 + 2] += unz * angC;

    for (const [u, v] of [[i0, i1], [i1, i2], [i2, i0]]) {
      const k = edgeKey(u, v);
      let ep = edgePseudo.get(k);
      if (!ep) { ep = [0, 0, 0]; edgePseudo.set(k, ep); }
      ep[0] += unx; ep[1] += uny; ep[2] += unz;
    }

    triMin[t * 3] = Math.min(ax, bx, cx);
    triMin[t * 3 + 1] = Math.min(ay, by, cy);
    triMin[t * 3 + 2] = Math.min(az, bz, cz);
    triMax[t * 3] = Math.max(ax, bx, cx);
    triMax[t * 3 + 1] = Math.max(ay, by, cy);
    triMax[t * 3 + 2] = Math.max(az, bz, cz);
    triCen[t * 3] = (ax + bx + cx) / 3;
    triCen[t * 3 + 1] = (ay + by + cy) / 3;
    triCen[t * 3 + 2] = (az + bz + cz) / 3;
  }

  const order = new Uint32Array(nt);
  for (let i = 0; i < nt; i++) order[i] = i;

  const nodes = [];
  function build(start, count) {
    let lx = Infinity, ly = Infinity, lz = Infinity;
    let hx = -Infinity, hy = -Infinity, hz = -Infinity;
    for (let i = start; i < start + count; i++) {
      const t = order[i] * 3;
      if (triMin[t] < lx) lx = triMin[t];
      if (triMin[t + 1] < ly) ly = triMin[t + 1];
      if (triMin[t + 2] < lz) lz = triMin[t + 2];
      if (triMax[t] > hx) hx = triMax[t];
      if (triMax[t + 1] > hy) hy = triMax[t + 1];
      if (triMax[t + 2] > hz) hz = triMax[t + 2];
    }
    const idx = nodes.length;
    const node = { lx, ly, lz, hx, hy, hz, start, count, left: -1, right: -1 };
    nodes.push(node);
    if (count <= 4) return idx;

    const ex = hx - lx, ey = hy - ly, ez = hz - lz;
    const axis = ex >= ey && ex >= ez ? 0 : ey >= ez ? 1 : 2;
    const sub = order.subarray(start, start + count);
    sub.sort((a, b) => triCen[a * 3 + axis] - triCen[b * 3 + axis]);
    const mid = count >> 1;
    node.left = build(start, mid);
    node.right = build(start + mid, count - mid);
    return idx;
  }
  if (nt > 0) build(0, nt);

  const stack = new Int32Array(128);
  const tmp = { dist2: 0, qx: 0, qy: 0, qz: 0, feat: 0, sub: 0 };

  function signedDistance(px, py, pz) {
    if (nodes.length === 0) return 1e30;
    let bestD2 = Infinity;
    let bestQx = 0, bestQy = 0, bestQz = 0;
    let bestTri = 0, bestFeat = 2, bestSub = 0;

    let sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
      const n = nodes[stack[--sp]];
      if (pointBoxDist2(px, py, pz, n.lx, n.ly, n.lz, n.hx, n.hy, n.hz) > bestD2) continue;
      if (n.left < 0) {
        for (let i = n.start; i < n.start + n.count; i++) {
          const t = order[i];
          const i0 = tris[t * 3], i1 = tris[t * 3 + 1], i2 = tris[t * 3 + 2];
          closestOnTriangle(
            px, py, pz,
            verts[i0 * 3], verts[i0 * 3 + 1], verts[i0 * 3 + 2],
            verts[i1 * 3], verts[i1 * 3 + 1], verts[i1 * 3 + 2],
            verts[i2 * 3], verts[i2 * 3 + 1], verts[i2 * 3 + 2],
            tmp
          );
          if (tmp.dist2 < bestD2) {
            bestD2 = tmp.dist2;
            bestQx = tmp.qx; bestQy = tmp.qy; bestQz = tmp.qz;
            bestTri = t; bestFeat = tmp.feat; bestSub = tmp.sub;
          }
        }
      } else {
        const L = nodes[n.left], R = nodes[n.right];
        const dL = pointBoxDist2(px, py, pz, L.lx, L.ly, L.lz, L.hx, L.hy, L.hz);
        const dR = pointBoxDist2(px, py, pz, R.lx, R.ly, R.lz, R.hx, R.hy, R.hz);
        if (dL < dR) {
          if (dR <= bestD2) stack[sp++] = n.right;
          if (dL <= bestD2) stack[sp++] = n.left;
        } else {
          if (dL <= bestD2) stack[sp++] = n.left;
          if (dR <= bestD2) stack[sp++] = n.right;
        }
      }
    }

    let pnx, pny, pnz;
    const i0 = tris[bestTri * 3], i1 = tris[bestTri * 3 + 1], i2 = tris[bestTri * 3 + 2];
    if (bestFeat === 0) {
      const vi = bestSub === 0 ? i0 : bestSub === 1 ? i1 : i2;
      pnx = vertPseudo[vi * 3]; pny = vertPseudo[vi * 3 + 1]; pnz = vertPseudo[vi * 3 + 2];
    } else if (bestFeat === 1) {
      const k = bestSub === 0 ? edgeKey(i0, i1) : bestSub === 1 ? edgeKey(i1, i2) : edgeKey(i2, i0);
      const ep = edgePseudo.get(k);
      pnx = ep[0]; pny = ep[1]; pnz = ep[2];
    } else {
      pnx = faceNormals[bestTri * 3]; pny = faceNormals[bestTri * 3 + 1]; pnz = faceNormals[bestTri * 3 + 2];
    }
    const dot = (px - bestQx) * pnx + (py - bestQy) * pny + (pz - bestQz) * pnz;
    const dist = Math.sqrt(bestD2);
    return dot >= 0 ? dist : -dist;
  }

  function hasTriangleWithin(band, lx, ly, lz, hx, hy, hz) {
    if (nodes.length === 0) return false;
    const band2 = band * band;
    let sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
      const n = nodes[stack[--sp]];
      if (boxBoxDist2(lx, ly, lz, hx, hy, hz, n.lx, n.ly, n.lz, n.hx, n.hy, n.hz) > band2) continue;
      if (n.left < 0) {
        for (let i = n.start; i < n.start + n.count; i++) {
          const t = order[i] * 3;
          if (boxBoxDist2(lx, ly, lz, hx, hy, hz, triMin[t], triMin[t + 1], triMin[t + 2], triMax[t], triMax[t + 1], triMax[t + 2]) <= band2) {
            return true;
          }
        }
      } else {
        stack[sp++] = n.left;
        stack[sp++] = n.right;
      }
    }
    return false;
  }

  return { signedDistance, hasTriangleWithin };
}

/**
 * Cook a brick-sparse narrow-band MeshSDF (8x8x8 active bricks + dense 2x coarse fallback,
 * C0-continuous active/empty brick boundaries) matching steel-metal's MeshSDF.SparseGrid.
 *
 * @param {Float32Array | number[] | number[][]} vertices - Mesh vertices (flat 3*N or array of [x,y,z])
 * @param {Uint32Array | Uint16Array | number[] | number[][]} indices - Triangle indices (flat 3*T or array of [a,b,c])
 * @param {object} [opts]
 * @param {number} [opts.resolution=32] - Fine grid cells along the longest mesh axis
 * @param {number} [opts.padding=0.02] - Extra padding around mesh AABB in metres
 * @param {number} [opts.narrowBand] - Fine narrow-band half-width in metres (default 2 * voxelSize)
 * @param {number} [opts.interiorBand] - Interior narrow-band half-width (default narrowBand)
 * @param {number} [opts.dihedralAngleDeg=0.1] - Dihedral angle threshold in degrees (0 disables filtering)
 */
export function cookBrickSparseMeshSDF(vertices, indices, opts = {}) {
  const resolution = opts.resolution ?? 32;
  const padding = opts.padding ?? 0.02;
  if (!(resolution >= 4 && resolution <= 256)) {
    throw new Error(`Invalid SDF resolution: ${resolution}`);
  }
  const rawVerts = normalizeVertices(vertices);
  const rawIdx = normalizeIndices(indices);
  const rawNv = rawVerts.length / 3;
  const rawNt = rawIdx.length / 3;

  // Exact vertex welding (matches MeshSDF.swift)
  const uniqueMap = new Map();
  const uniqueVerts = [];
  const remap = new Uint32Array(rawNv);
  for (let i = 0; i < rawNv; i++) {
    const x = rawVerts[i * 3], y = rawVerts[i * 3 + 1], z = rawVerts[i * 3 + 2];
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
      throw new Error(`Non-finite vertex at index ${i}`);
    }
    const k = `${x},${y},${z}`;
    let id = uniqueMap.get(k);
    if (id === undefined) {
      id = uniqueVerts.length / 3;
      uniqueMap.set(k, id);
      uniqueVerts.push(x, y, z);
    }
    remap[i] = id;
  }

  // Filter degenerate triangles
  const usable = [];
  const usedSet = new Set();
  for (let t = 0; t < rawNt; t++) {
    const a = remap[rawIdx[t * 3]], b = remap[rawIdx[t * 3 + 1]], c = remap[rawIdx[t * 3 + 2]];
    const abx = uniqueVerts[b * 3] - uniqueVerts[a * 3];
    const aby = uniqueVerts[b * 3 + 1] - uniqueVerts[a * 3 + 1];
    const abz = uniqueVerts[b * 3 + 2] - uniqueVerts[a * 3 + 2];
    const acx = uniqueVerts[c * 3] - uniqueVerts[a * 3];
    const acy = uniqueVerts[c * 3 + 1] - uniqueVerts[a * 3 + 1];
    const acz = uniqueVerts[c * 3 + 2] - uniqueVerts[a * 3 + 2];
    const cx = aby * acz - abz * acy;
    const cy = abz * acx - abx * acz;
    const cz = abx * acy - aby * acx;
    if (cx * cx + cy * cy + cz * cz > 1e-24) {
      usable.push(a, b, c);
      usedSet.add(a); usedSet.add(b); usedSet.add(c);
    }
  }
  if (usable.length === 0) {
    throw new Error('Mesh has no usable non-degenerate triangles');
  }

  // Compact referenced vertices and compute centered AABB
  const compact = new Int32Array(uniqueVerts.length / 3).fill(-1);
  const refVerts = [];
  let lx = Infinity, ly = Infinity, lz = Infinity;
  let hx = -Infinity, hy = -Infinity, hz = -Infinity;
  for (let i = 0; i < compact.length; i++) {
    if (!usedSet.has(i)) continue;
    compact[i] = refVerts.length / 3;
    const x = uniqueVerts[i * 3], y = uniqueVerts[i * 3 + 1], z = uniqueVerts[i * 3 + 2];
    refVerts.push(x, y, z);
    if (x < lx) lx = x; if (y < ly) ly = y; if (z < lz) lz = z;
    if (x > hx) hx = x; if (y > hy) hy = y; if (z > hz) hz = z;
  }

  const size = [hx - lx, hy - ly, hz - lz];
  const center = [lx + 0.5 * size[0], ly + 0.5 * size[1], lz + 0.5 * size[2]];
  const maxSide = Math.max(size[0], size[1], size[2]);
  const voxelSize = maxSide / resolution;
  const border = Math.max(2 * voxelSize, padding);
  const half = [0.5 * size[0] + border, 0.5 * size[1] + border, 0.5 * size[2] + border];
  const dims = [
    Math.ceil((2 * half[0]) / voxelSize) + 1,
    Math.ceil((2 * half[1]) / voxelSize) + 1,
    Math.ceil((2 * half[2]) / voxelSize) + 1,
  ];
  const origin = [
    -0.5 * voxelSize * (dims[0] - 1),
    -0.5 * voxelSize * (dims[1] - 1),
    -0.5 * voxelSize * (dims[2] - 1),
  ];
  const cellSize = [voxelSize, voxelSize, voxelSize];
  const invVoxelSize = [1 / cellSize[0], 1 / cellSize[1], 1 / cellSize[2]];

  const nv = refVerts.length / 3;
  const centeredVerts = new Float32Array(nv * 3);
  for (let i = 0; i < nv; i++) {
    centeredVerts[i * 3] = refVerts[i * 3] - center[0];
    centeredVerts[i * 3 + 1] = refVerts[i * 3 + 1] - center[1];
    centeredVerts[i * 3 + 2] = refVerts[i * 3 + 2] - center[2];
  }
  const tris = new Uint32Array(usable.length);
  for (let i = 0; i < usable.length; i++) tris[i] = compact[usable[i]];

  const bvh = buildMeshBVH(centeredVerts, tris);

  // Brick-sparse narrow-band grid layout
  const brickDims = [
    Math.ceil(dims[0] / SDF_BRICK_SIZE),
    Math.ceil(dims[1] / SDF_BRICK_SIZE),
    Math.ceil(dims[2] / SDF_BRICK_SIZE),
  ];
  const coarsePerBrick = SDF_BRICK_SIZE / SDF_COARSE_STRIDE; // 4
  const coarseDims = [
    brickDims[0] * coarsePerBrick + 1,
    brickDims[1] * coarsePerBrick + 1,
    brickDims[2] * coarsePerBrick + 1,
  ];

  // Stage 1: Dense 2x coarse distance grid
  const coarseCell = [cellSize[0] * SDF_COARSE_STRIDE, cellSize[1] * SDF_COARSE_STRIDE, cellSize[2] * SDF_COARSE_STRIDE];
  const coarseCount = coarseDims[0] * coarseDims[1] * coarseDims[2];
  const coarseDistances = new Float32Array(coarseCount);
  const cStrideY = coarseDims[0];
  const cStrideZ = coarseDims[0] * coarseDims[1];
  for (let cz = 0; cz < coarseDims[2]; cz++) {
    const pz = origin[2] + coarseCell[2] * cz;
    for (let cy = 0; cy < coarseDims[1]; cy++) {
      const py = origin[1] + coarseCell[1] * cy;
      for (let cx = 0; cx < coarseDims[0]; cx++) {
        const px = origin[0] + coarseCell[0] * cx;
        coarseDistances[cx + cStrideY * cy + cStrideZ * cz] = bvh.signedDistance(px, py, pz);
      }
    }
  }

  // Stage 2: Select active 8x8x8 bricks within narrow band
  const narrowBand = opts.narrowBand ?? 2 * voxelSize;
  const interiorBand = opts.interiorBand ?? narrowBand;
  const totalBrickCount = brickDims[0] * brickDims[1] * brickDims[2];
  const brickTable = new Uint32Array(totalBrickCount).fill(SDF_EMPTY_BRICK);
  const activeBricks = [];
  const brickExtent = [cellSize[0] * SDF_BRICK_SIZE, cellSize[1] * SDF_BRICK_SIZE, cellSize[2] * SDF_BRICK_SIZE];
  const cellDiag = Math.hypot(cellSize[0], cellSize[1], cellSize[2]);
  const brickHalfDiag = 0.5 * Math.hypot(brickExtent[0], brickExtent[1], brickExtent[2]);
  const paddedBand = narrowBand + cellDiag;
  const exteriorThreshold = paddedBand + brickHalfDiag;
  const interiorReject = -(interiorBand + cellDiag + brickHalfDiag);
  const halfCoarsePerBrick = coarsePerBrick >> 1;

  for (let bz = 0; bz < brickDims[2]; bz++) {
    for (let by = 0; by < brickDims[1]; by++) {
      for (let bx = 0; bx < brickDims[0]; bx++) {
        const cx = coarsePerBrick * bx + halfCoarsePerBrick;
        const cy = coarsePerBrick * by + halfCoarsePerBrick;
        const cz = coarsePerBrick * bz + halfCoarsePerBrick;
        const dCenter = coarseDistances[cx + cStrideY * cy + cStrideZ * cz];
        if (dCenter > exteriorThreshold || dCenter < interiorReject) continue;
        const bloX = origin[0] + brickExtent[0] * bx;
        const bloY = origin[1] + brickExtent[1] * by;
        const bloZ = origin[2] + brickExtent[2] * bz;
        if (bvh.hasTriangleWithin(paddedBand, bloX, bloY, bloZ, bloX + brickExtent[0], bloY + brickExtent[1], bloZ + brickExtent[2])) {
          const flat = bx + brickDims[0] * (by + brickDims[1] * bz);
          brickTable[flat] = activeBricks.length;
          activeBricks.push([bx, by, bz]);
        }
      }
    }
  }

  // Stage 3: Cook active 8x8x8 bricks with C0-continuous active/empty boundaries
  function sampleCoarseNode(gx, gy, gz) {
    const cx = gx >> 1, cy = gy >> 1, cz = gz >> 1;
    const fx = (gx & 1) * 0.5, fy = (gy & 1) * 0.5, fz = (gz & 1) * 0.5;
    const base = cx + cStrideY * cy + cStrideZ * cz;
    const d000 = coarseDistances[base];
    const d100 = coarseDistances[base + 1];
    const d010 = coarseDistances[base + cStrideY];
    const d110 = coarseDistances[base + cStrideY + 1];
    const d001 = coarseDistances[base + cStrideZ];
    const d101 = coarseDistances[base + cStrideZ + 1];
    const d011 = coarseDistances[base + cStrideZ + cStrideY];
    const d111 = coarseDistances[base + cStrideZ + cStrideY + 1];
    const z0 = (d000 + (d100 - d000) * fx) * (1 - fy) + (d010 + (d110 - d010) * fx) * fy;
    const z1 = (d001 + (d101 - d001) * fx) * (1 - fy) + (d011 + (d111 - d011) * fx) * fy;
    return z0 + (z1 - z0) * fz;
  }

  const activeBrickCount = activeBricks.length;
  const brickDistances = new Float32Array(activeBrickCount * SDF_BRICK_SAMPLES);
  for (let bIdx = 0; bIdx < activeBrickCount; bIdx++) {
    const [bx, by, bz] = activeBricks[bIdx];
    const baseX = bx * SDF_BRICK_SIZE;
    const baseY = by * SDF_BRICK_SIZE;
    const baseZ = bz * SDF_BRICK_SIZE;
    const outBase = bIdx * SDF_BRICK_SAMPLES;
    for (let lz = 0; lz < SDF_BRICK_SIZE; lz++) {
      const z0 = (lz === 0 && bz > 0) ? bz - 1 : bz;
      for (let ly = 0; ly < SDF_BRICK_SIZE; ly++) {
        const y0 = (ly === 0 && by > 0) ? by - 1 : by;
        for (let lx = 0; lx < SDF_BRICK_SIZE; lx++) {
          const x0 = (lx === 0 && bx > 0) ? bx - 1 : bx;
          let touchesEmpty = false;
          for (let nz = z0; nz <= bz && !touchesEmpty; nz++) {
            for (let ny = y0; ny <= by && !touchesEmpty; ny++) {
              for (let nx = x0; nx <= bx && !touchesEmpty; nx++) {
                if (brickTable[nx + brickDims[0] * (ny + brickDims[1] * nz)] === SDF_EMPTY_BRICK) {
                  touchesEmpty = true;
                }
              }
            }
          }
          const gx = baseX + lx, gy = baseY + ly, gz = baseZ + lz;
          const val = touchesEmpty
            ? sampleCoarseNode(gx, gy, gz)
            : bvh.signedDistance(origin[0] + cellSize[0] * gx, origin[1] + cellSize[1] * gy, origin[2] + cellSize[2] * gz);
          brickDistances[outBase + lx + SDF_BRICK_SIZE * (ly + SDF_BRICK_SIZE * lz)] = val;
        }
      }
    }
  }

  // Extract unique feature edges with dihedral angle filtering (default 0.1 deg, matching
  // steel-metal MeshContactEdges.swift). Vertices are quantized to 1e-7 m for canonical IDs
  // so split-normal seams match cleanly and each geometric vertex is owned once (bit 0 = v0, bit 1 = v1).
  const dihedralAngleDeg = opts.dihedralAngleDeg ?? 0.1;
  const filterDihedral = dihedralAngleDeg > 0;
  const cosThreshold = filterDihedral ? Math.cos((dihedralAngleDeg * Math.PI) / 180) : 2;

  const canonMap = new Map();
  const canonical = new Uint32Array(nv);
  let canonCount = 0;
  for (let i = 0; i < nv; i++) {
    const qx = Math.round(centeredVerts[i * 3] * 1e7);
    const qy = Math.round(centeredVerts[i * 3 + 1] * 1e7);
    const qz = Math.round(centeredVerts[i * 3 + 2] * 1e7);
    const k = `${qx},${qy},${qz}`;
    let cid = canonMap.get(k);
    if (cid === undefined) {
      cid = canonCount++;
      canonMap.set(k, cid);
    }
    canonical[i] = cid;
  }

  const nt = tris.length / 3;
  const faceNormals = new Float64Array(nt * 3);
  const faceNorms = new Float64Array(nt);
  const slotA = new Uint32Array(nt * 3);
  const slotB = new Uint32Array(nt * 3);
  const edgeGroups = new Map();
  for (let t = 0; t < nt; t++) {
    const i0 = tris[t * 3], i1 = tris[t * 3 + 1], i2 = tris[t * 3 + 2];
    const ax = centeredVerts[i0 * 3], ay = centeredVerts[i0 * 3 + 1], az = centeredVerts[i0 * 3 + 2];
    const bx = centeredVerts[i1 * 3], by = centeredVerts[i1 * 3 + 1], bz = centeredVerts[i1 * 3 + 2];
    const cx = centeredVerts[i2 * 3], cy = centeredVerts[i2 * 3 + 1], cz = centeredVerts[i2 * 3 + 2];
    const abx = bx - ax, aby = by - ay, abz = bz - az;
    const acx = cx - ax, acy = cy - ay, acz = cz - az;
    const nx = aby * acz - abz * acy;
    const ny = abz * acx - abx * acz;
    const nz = abx * acy - aby * acx;
    faceNormals[t * 3] = nx;
    faceNormals[t * 3 + 1] = ny;
    faceNormals[t * 3 + 2] = nz;
    faceNorms[t] = Math.hypot(nx, ny, nz);

    const s0 = t * 3;
    slotA[s0] = i0; slotB[s0] = i1;
    slotA[s0 + 1] = i1; slotB[s0 + 1] = i2;
    slotA[s0 + 2] = i2; slotB[s0 + 2] = i0;
    for (let k = 0; k < 3; k++) {
      const slot = s0 + k;
      const ek = edgeKey(canonical[slotA[slot]], canonical[slotB[slot]]);
      let slots = edgeGroups.get(ek);
      if (!slots) {
        slots = [];
        edgeGroups.set(ek, slots);
      }
      slots.push(slot);
    }
  }

  const ownedVerts = new Set();
  const contactEdges = [];
  for (const slots of edgeGroups.values()) {
    if (filterDihedral && slots.length === 2) {
      const ta = Math.floor(slots[0] / 3);
      const tb = Math.floor(slots[1] / 3);
      const lenA = faceNorms[ta];
      const lenB = faceNorms[tb];
      if (lenA > 0 && lenB > 0) {
        const dot = faceNormals[ta * 3] * faceNormals[tb * 3]
          + faceNormals[ta * 3 + 1] * faceNormals[tb * 3 + 1]
          + faceNormals[ta * 3 + 2] * faceNormals[tb * 3 + 2];
        const cos = Math.max(-1, Math.min(1, dot / (lenA * lenB)));
        if (cos > cosThreshold) continue;
      }
    }
    const slot = slots[0];
    const u = slotA[slot], v = slotB[slot];
    const a = Math.min(u, v), b = Math.max(u, v);
    const ca = canonical[a], cb = canonical[b];
    let owned = 0;
    if (!ownedVerts.has(ca)) { ownedVerts.add(ca); owned |= 1; }
    if (!ownedVerts.has(cb)) { ownedVerts.add(cb); owned |= 2; }
    contactEdges.push({
      v0: [centeredVerts[a * 3], centeredVerts[a * 3 + 1], centeredVerts[a * 3 + 2]],
      v1: [centeredVerts[b * 3], centeredVerts[b * 3 + 1], centeredVerts[b * 3 + 2]],
      owned,
    });
  }

  // GPU-ready packed arrays for statF / statU upload
  const totalFloats = coarseDistances.length + brickDistances.length;
  const paddedFloats = Math.ceil(totalFloats / 4) * 4;
  const packedFloats = new Float32Array(paddedFloats);
  packedFloats.set(coarseDistances, 0);
  packedFloats.set(brickDistances, coarseDistances.length);

  const packedEdges = new Float32Array(contactEdges.length * 8);
  for (let i = 0; i < contactEdges.length; i++) {
    const e = contactEdges[i];
    packedEdges[i * 8 + 0] = e.v0[0];
    packedEdges[i * 8 + 1] = e.v0[1];
    packedEdges[i * 8 + 2] = e.v0[2];
    packedEdges[i * 8 + 3] = e.owned;
    packedEdges[i * 8 + 4] = e.v1[0];
    packedEdges[i * 8 + 5] = e.v1[1];
    packedEdges[i * 8 + 6] = e.v1[2];
    packedEdges[i * 8 + 7] = 0;
  }

  return {
    center,
    size,
    lower: [-0.5 * size[0], -0.5 * size[1], -0.5 * size[2]],
    upper: [0.5 * size[0], 0.5 * size[1], 0.5 * size[2]],
    origin,
    cellSize,
    invVoxelSize,
    voxelSize,
    dims,
    brickDims,
    coarseDims,
    coarseDistances,
    brickTable,
    brickDistances,
    activeBrickCount,
    totalBrickCount,
    contactEdges,
    edgeCount: contactEdges.length,
    vertices: centeredVerts,
    packedFloats,
    packedTable: brickTable,
    packedEdges,
  };
}

/**
 * Unpack a pre-cooked brick-sparse MeshSDF descriptor from scene.json + scene.bin
 * into the exact object layout expected by Sim and sampleBrickSparseSDF.
 *
 * @param {{ center: number[], size: number[], origin: number[], cell_size: number[], voxel_size: number, dims: number[], floats: { off: number, n: number }, table: { off: number, n: number }, edges: { off: number, n: number }, edge_count: number }} sc
 * @param {(r: { off: number, n: number }) => Float32Array} f32
 * @param {(r: { off: number, n: number }) => Uint32Array} u32
 */
export function loadPreCookedMeshSDF(sc, f32, u32) {
  const center = sc.center;
  const size = sc.size;
  const origin = sc.origin;
  const cellSize = Array.isArray(sc.cell_size) ? sc.cell_size : [sc.voxel_size, sc.voxel_size, sc.voxel_size];
  const voxelSize = sc.voxel_size ?? Math.max(cellSize[0], cellSize[1], cellSize[2]);
  const invVoxelSize = [1 / cellSize[0], 1 / cellSize[1], 1 / cellSize[2]];
  const dims = sc.dims;
  const brickDims = [
    Math.ceil(dims[0] / SDF_BRICK_SIZE),
    Math.ceil(dims[1] / SDF_BRICK_SIZE),
    Math.ceil(dims[2] / SDF_BRICK_SIZE),
  ];
  const coarsePerBrick = SDF_BRICK_SIZE / SDF_COARSE_STRIDE;
  const coarseDims = [
    brickDims[0] * coarsePerBrick + 1,
    brickDims[1] * coarsePerBrick + 1,
    brickDims[2] * coarsePerBrick + 1,
  ];
  const coarseCount = coarseDims[0] * coarseDims[1] * coarseDims[2];
  const packedFloats = f32(sc.floats);
  const packedTable = u32(sc.table);
  const packedEdges = f32(sc.edges);
  const edgeCount = sc.edge_count ?? Math.floor(packedEdges.length / 8);
  const activeBrickCount = Math.max(0, Math.floor((packedFloats.length - coarseCount) / SDF_BRICK_SAMPLES));
  const coarseDistances = packedFloats.subarray(0, coarseCount);
  const brickDistances = packedFloats.subarray(coarseCount, coarseCount + activeBrickCount * SDF_BRICK_SAMPLES);

  return {
    center,
    size,
    lower: [-0.5 * size[0], -0.5 * size[1], -0.5 * size[2]],
    upper: [0.5 * size[0], 0.5 * size[1], 0.5 * size[2]],
    origin,
    cellSize,
    invVoxelSize,
    voxelSize,
    dims,
    brickDims,
    coarseDims,
    coarseDistances,
    brickTable: packedTable,
    brickDistances,
    activeBrickCount,
    totalBrickCount: packedTable.length,
    packedFloats,
    packedTable,
    packedEdges,
    edgeCount,
    contactEdges: [],
  };
}

function trilinearSample(d000, d100, d010, d110, d001, d101, d011, d111, fx, fy, fz, invX, invY, invZ) {
  const z0y0 = d000 + fx * (d100 - d000);
  const z0y1 = d010 + fx * (d110 - d010);
  const z1y0 = d001 + fx * (d101 - d001);
  const z1y1 = d011 + fx * (d111 - d011);
  const z0 = z0y0 + fy * (z0y1 - z0y0);
  const z1 = z1y0 + fy * (z1y1 - z1y0);
  const dx = ((d100 - d000) + fy * ((d110 - d010) - (d100 - d000)))
    + fz * (((d101 - d001) + fy * ((d111 - d011) - (d101 - d001))) - ((d100 - d000) + fy * ((d110 - d010) - (d100 - d000))));
  const dy = (z0y1 - z0y0) + fz * ((z1y1 - z1y0) - (z0y1 - z0y0));
  const dz = z1 - z0;
  return {
    distance: z0 + fz * (z1 - z0),
    gradient: [dx * invX, dy * invY, dz * invZ],
  };
}

/**
 * Sample a cooked brick-sparse MeshSDF at point `p` (in the centered mesh frame).
 * Matches MeshSDF.sample(_ point) and sampleMeshSDFClamped in steel-metal.
 *
 * @param {ReturnType<typeof cookBrickSparseMeshSDF>} sdf
 * @param {[number, number, number]} p
 * @param {{ clamped?: boolean }} [opts]
 * @returns {{ distance: number, gradient: [number, number, number], insideGrid: boolean } | null}
 */
export function sampleBrickSparseSDF(sdf, p, opts = {}) {
  const clamped = opts.clamped ?? true;
  const { origin, cellSize, invVoxelSize, dims, brickDims, coarseDims, coarseDistances, brickTable, brickDistances } = sdf;
  const maxX = dims[0] - 1, maxY = dims[1] - 1, maxZ = dims[2] - 1;
  const upperX = origin[0] + maxX * cellSize[0];
  const upperY = origin[1] + maxY * cellSize[1];
  const upperZ = origin[2] + maxZ * cellSize[2];

  const insideGrid = p[0] >= origin[0] && p[0] <= upperX
    && p[1] >= origin[1] && p[1] <= upperY
    && p[2] >= origin[2] && p[2] <= upperZ;
  if (!insideGrid && !clamped) return null;

  const qx = Math.max(origin[0], Math.min(upperX, p[0]));
  const qy = Math.max(origin[1], Math.min(upperY, p[1]));
  const qz = Math.max(origin[2], Math.min(upperZ, p[2]));

  const gx = (qx - origin[0]) * invVoxelSize[0];
  const gy = (qy - origin[1]) * invVoxelSize[1];
  const gz = (qz - origin[2]) * invVoxelSize[2];

  const bx = Math.min(Math.floor(gx), dims[0] - 2);
  const by = Math.min(Math.floor(gy), dims[1] - 2);
  const bz = Math.min(Math.floor(gz), dims[2] - 2);

  const cStrideY = coarseDims[0];
  const cStrideZ = coarseDims[0] * coarseDims[1];

  function sampleCoarseVal(cpx, cpy, cpz) {
    const cbx = Math.min(Math.floor(cpx), coarseDims[0] - 2);
    const cby = Math.min(Math.floor(cpy), coarseDims[1] - 2);
    const cbz = Math.min(Math.floor(cpz), coarseDims[2] - 2);
    const cfx = cpx - cbx, cfy = cpy - cby, cfz = cpz - cbz;
    const ci = cbx + cStrideY * cby + cStrideZ * cbz;
    const z0y0 = coarseDistances[ci] + cfx * (coarseDistances[ci + 1] - coarseDistances[ci]);
    const z0y1 = coarseDistances[ci + cStrideY] + cfx * (coarseDistances[ci + cStrideY + 1] - coarseDistances[ci + cStrideY]);
    const z1y0 = coarseDistances[ci + cStrideZ] + cfx * (coarseDistances[ci + cStrideZ + 1] - coarseDistances[ci + cStrideZ]);
    const z1y1 = coarseDistances[ci + cStrideZ + cStrideY] + cfx * (coarseDistances[ci + cStrideZ + cStrideY + 1] - coarseDistances[ci + cStrideZ + cStrideY]);
    const z0 = z0y0 + cfy * (z0y1 - z0y0);
    const z1 = z1y0 + cfy * (z1y1 - z1y0);
    return z0 + cfz * (z1 - z0);
  }

  const bix = bx >> 3, biy = by >> 3, biz = bz >> 3;
  const brickId = brickTable[bix + brickDims[0] * (biy + brickDims[1] * biz)];
  let res;

  if (brickId !== SDF_EMPTY_BRICK) {
    const fx = gx - bx, fy = gy - by, fz = gz - bz;
    const lx = bx & 7, ly = by & 7, lz = bz & 7;
    if (lx < 7 && ly < 7 && lz < 7) {
      const i = brickId * SDF_BRICK_SAMPLES + lx + 8 * (ly + 8 * lz);
      res = trilinearSample(
        brickDistances[i], brickDistances[i + 1], brickDistances[i + 8], brickDistances[i + 9],
        brickDistances[i + 64], brickDistances[i + 65], brickDistances[i + 72], brickDistances[i + 73],
        fx, fy, fz, invVoxelSize[0], invVoxelSize[1], invVoxelSize[2]
      );
    } else {
      const fineCorner = (ix, iy, iz) => {
        const cbix = ix >> 3, cbiy = iy >> 3, cbiz = iz >> 3;
        const cid = brickTable[cbix + brickDims[0] * (cbiy + brickDims[1] * cbiz)];
        if (cid !== SDF_EMPTY_BRICK) {
          return brickDistances[cid * SDF_BRICK_SAMPLES + (ix & 7) + 8 * ((iy & 7) + 8 * (iz & 7))];
        }
        return sampleCoarseVal(ix * 0.5, iy * 0.5, iz * 0.5);
      };
      res = trilinearSample(
        fineCorner(bx, by, bz), fineCorner(bx + 1, by, bz),
        fineCorner(bx, by + 1, bz), fineCorner(bx + 1, by + 1, bz),
        fineCorner(bx, by, bz + 1), fineCorner(bx + 1, by, bz + 1),
        fineCorner(bx, by + 1, bz + 1), fineCorner(bx + 1, by + 1, bz + 1),
        fx, fy, fz, invVoxelSize[0], invVoxelSize[1], invVoxelSize[2]
      );
    }
  } else {
    const cpx = gx * 0.5, cpy = gy * 0.5, cpz = gz * 0.5;
    const cbx = Math.min(Math.floor(cpx), coarseDims[0] - 2);
    const cby = Math.min(Math.floor(cpy), coarseDims[1] - 2);
    const cbz = Math.min(Math.floor(cpz), coarseDims[2] - 2);
    const cfx = cpx - cbx, cfy = cpy - cby, cfz = cpz - cbz;
    const ci = cbx + cStrideY * cby + cStrideZ * cbz;
    res = trilinearSample(
      coarseDistances[ci], coarseDistances[ci + 1], coarseDistances[ci + cStrideY], coarseDistances[ci + cStrideY + 1],
      coarseDistances[ci + cStrideZ], coarseDistances[ci + cStrideZ + 1], coarseDistances[ci + cStrideZ + cStrideY], coarseDistances[ci + cStrideZ + cStrideY + 1],
      cfx, cfy, cfz, invVoxelSize[0] * 0.5, invVoxelSize[1] * 0.5, invVoxelSize[2] * 0.5
    );
  }

  if (!insideGrid) {
    const ox = p[0] - qx, oy = p[1] - qy, oz = p[2] - qz;
    const away = Math.hypot(ox, oy, oz);
    return {
      distance: res.distance + away,
      gradient: away > 0 ? [ox / away, oy / away, oz / away] : res.gradient,
      insideGrid: false,
    };
  }
  return { distance: res.distance, gradient: res.gradient, insideGrid: true };
}

/**
 * Build CSR vertex adjacency (`offsets`, `ranges`, `neighbors`) and extreme-corner `seed`
 * from a convex hull for O(1)-amortized vertex-graph hill-climbing in narrowphase.
 *
 * Accepts either:
 *  - `{ nv, nf, verts, face_start, face_verts }` (steel-webgpu packed hull arrays)
 *  - `{ vertices, faces }` (array of [x,y,z] vertices and array of vertex-index face loops)
 */
export function buildHullVertexAdjacency(hull) {
  let nv, getVert, adjSets;
  if (hull.faces) {
    const verts = normalizeVertices(hull.vertices);
    nv = verts.length / 3;
    getVert = (i) => [verts[i * 3], verts[i * 3 + 1], verts[i * 3 + 2]];
    adjSets = Array.from({ length: nv }, () => new Set());
    for (const face of hull.faces) {
      const n = face.length;
      for (let i = 0; i < n; i++) {
        const a = face[i], b = face[(i + 1) % n];
        if (a !== b) {
          adjSets[a].add(b);
          adjSets[b].add(a);
        }
      }
    }
  } else {
    nv = hull.nv;
    const verts = hull.verts;
    getVert = (i) => [verts[i * 3], verts[i * 3 + 1], verts[i * 3 + 2]];
    adjSets = Array.from({ length: nv }, () => new Set());
    const fs = hull.face_start;
    const fv = hull.face_verts;
    for (let f = 0; f < hull.nf; f++) {
      const start = fs[f], end = fs[f + 1], n = end - start;
      for (let i = 0; i < n; i++) {
        const a = fv[start + i], b = fv[start + ((i + 1) % n)];
        if (a !== b) {
          adjSets[a].add(b);
          adjSets[b].add(a);
        }
      }
    }
  }

  const offsets = new Uint32Array(nv + 1);
  const ranges = new Uint32Array(nv * 2);
  let total = 0;
  for (let v = 0; v < nv; v++) {
    offsets[v] = total;
    const deg = adjSets[v].size;
    ranges[v * 2] = total;
    ranges[v * 2 + 1] = deg;
    total += deg;
  }
  offsets[nv] = total;

  const neighbors = new Uint32Array(total);
  let write = 0;
  for (let v = 0; v < nv; v++) {
    const sorted = Array.from(adjSets[v]).sort((a, b) => a - b);
    for (let k = 0; k < sorted.length; k++) {
      neighbors[write++] = sorted[k];
    }
  }

  // Pick a guaranteed extreme corner (lexicographically max vertex with non-empty adjacency)
  // so hill-climbing never starts on an interior or isolated vertex (matches PairGeometryUpload.swift).
  let seed = 0;
  let hasSeed = false;
  let sx = -Infinity, sy = -Infinity, sz = -Infinity;
  for (let v = 0; v < nv; v++) {
    if (adjSets[v].size === 0) continue;
    const [x, y, z] = getVert(v);
    if (!hasSeed || x > sx || (x === sx && (y > sy || (y === sy && z > sz)))) {
      seed = v;
      sx = x; sy = y; sz = z;
      hasSeed = true;
    }
  }

  return { offsets, ranges, neighbors, seed, nv };
}
