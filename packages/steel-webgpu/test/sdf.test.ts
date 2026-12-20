import { describe, expect, test } from 'vite-plus/test';
import { SDF_BRICK_SIZE, SDF_EMPTY_BRICK, buildHullVertexAdjacency, cookBrickSparseMeshSDF, loadPreCookedMeshSDF, sampleBrickSparseSDF } from '../src/sdf.js';
import { broadWGSL, shapesWGSL } from '../src/wgsl/broad.js';
import { narrowWGSL, narrowSdfWGSL, narrowSdfFlushWGSL } from '../src/wgsl/narrow.js';

// Unit cube centered at origin: [-0.5, 0.5]^3 with outward CCW triangles.
function makeUnitCubeMesh() {
  const vertices = new Float32Array([
    -0.5,
    -0.5,
    -0.5, // 0
    0.5,
    -0.5,
    -0.5, // 1
    0.5,
    0.5,
    -0.5, // 2
    -0.5,
    0.5,
    -0.5, // 3
    -0.5,
    -0.5,
    0.5, // 4
    0.5,
    -0.5,
    0.5, // 5
    0.5,
    0.5,
    0.5, // 6
    -0.5,
    0.5,
    0.5, // 7
  ]);
  const indices = new Uint32Array([
    // -Z face (normal 0,0,-1)
    0, 2, 1, 0, 3, 2,
    // +Z face (normal 0,0,+1)
    4, 5, 6, 4, 6, 7,
    // -Y face (normal 0,-1,0)
    0, 1, 5, 0, 5, 4,
    // +Y face (normal 0,+1,0)
    3, 7, 6, 3, 6, 2,
    // -X face (normal -1,0,0)
    0, 4, 7, 0, 7, 3,
    // +X face (normal +1,0,0)
    1, 2, 6, 1, 6, 5,
  ]);
  return { vertices, indices };
}

// Subdivided icosphere of radius `r` centered at origin (outward CCW).
function makeIcosphereMesh(r = 0.5, subdivisions = 2) {
  const t = (1 + Math.sqrt(5)) / 2;
  const verts: number[][] = [
    [-1, t, 0],
    [1, t, 0],
    [-1, -t, 0],
    [1, -t, 0],
    [0, -1, t],
    [0, 1, t],
    [0, -1, -t],
    [0, 1, -t],
    [t, 0, -1],
    [t, 0, 1],
    [-t, 0, -1],
    [-t, 0, 1],
  ].map((v) => {
    const l = Math.hypot(v[0], v[1], v[2]);
    return [(v[0] / l) * r, (v[1] / l) * r, (v[2] / l) * r];
  });
  let tris: number[][] = [
    [0, 11, 5],
    [0, 5, 1],
    [0, 1, 7],
    [0, 7, 10],
    [0, 10, 11],
    [1, 5, 9],
    [5, 11, 4],
    [11, 10, 2],
    [10, 7, 6],
    [7, 1, 8],
    [3, 9, 4],
    [3, 4, 2],
    [3, 2, 6],
    [3, 6, 8],
    [3, 8, 9],
    [4, 9, 5],
    [2, 4, 11],
    [6, 2, 10],
    [8, 6, 7],
    [9, 8, 1],
  ];
  for (let s = 0; s < subdivisions; s++) {
    const cache = new Map<string, number>();
    const mid = (a: number, b: number) => {
      const k = a < b ? `${a}_${b}` : `${b}_${a}`;
      const hit = cache.get(k);
      if (hit !== undefined) return hit;
      const va = verts[a],
        vb = verts[b];
      const mx = (va[0] + vb[0]) * 0.5,
        my = (va[1] + vb[1]) * 0.5,
        mz = (va[2] + vb[2]) * 0.5;
      const l = Math.hypot(mx, my, mz);
      const idx = verts.length;
      verts.push([(mx / l) * r, (my / l) * r, (mz / l) * r]);
      cache.set(k, idx);
      return idx;
    };
    const next: number[][] = [];
    for (const [a, b, c] of tris) {
      const ab = mid(a, b),
        bc = mid(b, c),
        ca = mid(c, a);
      next.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]);
    }
    tris = next;
  }
  return { vertices: verts, indices: tris };
}

function baseC(extra: Record<string, number> = {}) {
  return {
    NS: 4,
    NB: 2,
    MAXP: 64,
    MAXC: 64,
    WH: 64,
    AH: 64,
    SF_BODY: 0,
    SF_SHAPE: 16,
    SF_HAABB: 48,
    SF_VERTS: 64,
    SF_FPLANE: 128,
    SU_HULL: 0,
    SU_FACE: 16,
    SU_FV: 64,
    SU_HEDGE: 128,
    SU_EDGE: 144,
    SU_FILTER: 256,
    P_BODY: 0,
    P_SHAPE: 4,
    P_AABB: 12,
    FRICTION_COMBINE: 0,
    RESTITUTION_COMBINE: 0,
    ANG_ART: 0,
    SG: 0,
    F_GAP_GATE: 1e30,
    F_FR_MUT: -1,
    F_FR_MUR: -1,
    ...extra,
  };
}

function checkBalancedWGSL(code: string) {
  let braces = 0,
    parens = 0,
    brackets = 0;
  for (const ch of code) {
    if (ch === '{') braces++;
    else if (ch === '}') braces--;
    else if (ch === '(') parens++;
    else if (ch === ')') parens--;
    else if (ch === '[') brackets++;
    else if (ch === ']') brackets--;
    expect(braces).toBeGreaterThanOrEqual(0);
    expect(parens).toBeGreaterThanOrEqual(0);
    expect(brackets).toBeGreaterThanOrEqual(0);
  }
  expect(braces).toBe(0);
  expect(parens).toBe(0);
  expect(brackets).toBe(0);
}

describe('cookBrickSparseMeshSDF & sampleBrickSparseSDF', () => {
  test('unit cube: interior negative, surface ~0, exterior positive, unit gradient, sparsity, C0 continuity', () => {
    const { vertices, indices } = makeUnitCubeMesh();
    const sdf = cookBrickSparseMeshSDF(vertices, indices, { resolution: 24, padding: 0.25 });

    // Brick sparsity: padding + deep interior should leave empty bricks
    expect(sdf.activeBrickCount).toBeGreaterThan(0);
    expect(sdf.activeBrickCount).toBeLessThan(sdf.totalBrickCount);

    // Interior center is -0.5
    const center = sampleBrickSparseSDF(sdf, [0, 0, 0])!;
    expect(center.insideGrid).toBe(true);
    expect(center.distance).toBeCloseTo(-0.5, 2);

    // Interior near +X face
    const inner = sampleBrickSparseSDF(sdf, [0.3, 0, 0])!;
    expect(inner.distance).toBeCloseTo(-0.2, 2);

    // On +X face surface
    const surf = sampleBrickSparseSDF(sdf, [0.5, 0, 0])!;
    expect(Math.abs(surf.distance)).toBeLessThan(sdf.voxelSize * 0.25);
    const gl = Math.hypot(surf.gradient[0], surf.gradient[1], surf.gradient[2]);
    expect(gl).toBeCloseTo(1.0, 1);
    expect(surf.gradient[0]).toBeGreaterThan(0.95);

    // Exterior inside grid
    const ext = sampleBrickSparseSDF(sdf, [0.65, 0, 0])!;
    expect(ext.insideGrid).toBe(true);
    expect(ext.distance).toBeCloseTo(0.15, 2);

    // Exterior outside grid (clamped extrapolation)
    const far = sampleBrickSparseSDF(sdf, [2.0, 0, 0])!;
    expect(far.insideGrid).toBe(false);
    expect(far.distance).toBeCloseTo(1.5, 1);
    expect(far.gradient[0]).toBeCloseTo(1.0, 4);

    // Unclamped outside returns null
    expect(sampleBrickSparseSDF(sdf, [2.0, 0, 0], { clamped: false })).toBeNull();

    // C0 continuity across active/empty brick faces
    const [bxN, byN, bzN] = sdf.brickDims;
    let checkedFaces = 0;
    const eps = sdf.voxelSize * 1e-4;
    for (let bz = 0; bz < bzN; bz++) {
      for (let by = 0; by < byN; by++) {
        for (let bx = 1; bx < bxN; bx++) {
          const left = sdf.brickTable[bx - 1 + bxN * (by + byN * bz)];
          const right = sdf.brickTable[bx + bxN * (by + byN * bz)];
          if ((left === SDF_EMPTY_BRICK) !== (right === SDF_EMPTY_BRICK)) {
            const x = sdf.origin[0] + bx * SDF_BRICK_SIZE * sdf.cellSize[0];
            const y = sdf.origin[1] + (by * SDF_BRICK_SIZE + 3.5) * sdf.cellSize[1];
            const z = sdf.origin[2] + (bz * SDF_BRICK_SIZE + 3.5) * sdf.cellSize[2];
            const dL = sampleBrickSparseSDF(sdf, [x - eps, y, z], { clamped: false });
            const dR = sampleBrickSparseSDF(sdf, [x + eps, y, z], { clamped: false });
            if (dL && dR) {
              expect(Math.abs(dL.distance - dR.distance)).toBeLessThan(1e-3);
              checkedFaces++;
            }
          }
        }
      }
    }
    expect(checkedFaces).toBeGreaterThan(0);

    // Packed GPU buffers
    expect(sdf.packedFloats.length % 4).toBe(0);
    expect(sdf.packedTable.length).toBe(sdf.totalBrickCount);
    expect(sdf.packedEdges.length).toBe(sdf.contactEdges.length * 8);
    expect(sdf.contactEdges.length).toBeGreaterThanOrEqual(12);
    // Every vertex owned by exactly one edge
    let totalOwned = 0;
    for (const e of sdf.contactEdges) {
      if (e.owned & 1) totalOwned++;
      if (e.owned & 2) totalOwned++;
    }
    expect(totalOwned).toBe(8);
  });

  test('icosphere: radial distance, unit normal gradient, and brick sparsity', () => {
    const r = 0.5;
    const { vertices, indices } = makeIcosphereMesh(r, 2);
    const sdf = cookBrickSparseMeshSDF(vertices, indices, { resolution: 24, padding: 0.25 });

    expect(sdf.activeBrickCount).toBeGreaterThan(0);
    expect(sdf.activeBrickCount).toBeLessThan(sdf.totalBrickCount);

    const center = sampleBrickSparseSDF(sdf, [0, 0, 0])!;
    expect(center.distance).toBeLessThan(-0.45);

    const dir = [1 / Math.sqrt(3), 1 / Math.sqrt(3), 1 / Math.sqrt(3)];
    const onSurf = sampleBrickSparseSDF(sdf, [dir[0] * r, dir[1] * r, dir[2] * r])!;
    expect(Math.abs(onSurf.distance)).toBeLessThan(sdf.voxelSize * 0.5);
    const gLen = Math.hypot(onSurf.gradient[0], onSurf.gradient[1], onSurf.gradient[2]);
    expect(gLen).toBeCloseTo(1.0, 1);
    const cos = (onSurf.gradient[0] * dir[0] + onSurf.gradient[1] * dir[1] + onSurf.gradient[2] * dir[2]) / gLen;
    expect(cos).toBeGreaterThan(0.95);

    const outPt = sampleBrickSparseSDF(sdf, [0.7, 0, 0])!;
    expect(outPt.distance).toBeCloseTo(0.2, 1);
  });
});

describe('buildHullVertexAdjacency', () => {
  test('box hull: degree 3 per vertex, symmetric adjacency, extreme-corner seed', () => {
    const vertices = [
      [-0.5, -0.5, -0.5],
      [0.5, -0.5, -0.5],
      [0.5, 0.5, -0.5],
      [-0.5, 0.5, -0.5],
      [-0.5, -0.5, 0.5],
      [0.5, -0.5, 0.5],
      [0.5, 0.5, 0.5],
      [-0.5, 0.5, 0.5],
    ];
    const faces = [
      [0, 3, 2, 1],
      [4, 5, 6, 7],
      [0, 1, 5, 4],
      [2, 3, 7, 6],
      [0, 4, 7, 3],
      [1, 2, 6, 5],
    ];

    const adj = buildHullVertexAdjacency({ vertices, faces });
    expect(adj.nv).toBe(8);
    expect(adj.offsets.length).toBe(9);
    expect(adj.ranges.length).toBe(16);
    expect(adj.neighbors.length).toBe(24);
    expect(adj.seed).toBe(6); // (0.5, 0.5, 0.5)

    for (let v = 0; v < 8; v++) {
      const start = adj.offsets[v];
      const end = adj.offsets[v + 1];
      expect(end - start).toBe(3);
      expect(adj.ranges[v * 2]).toBe(start);
      expect(adj.ranges[v * 2 + 1]).toBe(3);
      for (let k = start; k < end; k++) {
        const nb = adj.neighbors[k];
        const nbList = adj.neighbors.slice(adj.offsets[nb], adj.offsets[nb + 1]);
        expect(Array.from(nbList)).toContain(v);
      }
    }

    // Also test packed steel-webgpu hull format
    const flatVerts = new Float32Array(vertices.flat());
    const face_start = new Uint32Array([0, 4, 8, 12, 16, 20, 24]);
    const face_verts = new Uint32Array(faces.flat());
    const adjPacked = buildHullVertexAdjacency({ nv: 8, nf: 6, verts: flatVerts, face_start, face_verts });
    expect(Array.from(adjPacked.offsets)).toEqual(Array.from(adj.offsets));
    expect(Array.from(adjPacked.neighbors)).toEqual(Array.from(adj.neighbors));
    expect(adjPacked.seed).toBe(adj.seed);
  });
});

describe('WGSL shader generation', () => {
  test('narrowWGSL with HAS_SDF: 0 and HAS_HULL_ADJ: 0 has zero SDF/adj overhead and includes perf/bug fixes', () => {
    const code = narrowWGSL(baseC({ HAS_SDF: 0, HAS_HULL_ADJ: 0 }));
    checkBalancedWGSL(code);
    expect(code).toContain('@compute @workgroup_size(32)');
    expect(code).toContain('fn hull_on_plane(');
    expect(code).toContain('tangent_extent');
    expect(code).toContain('obb_sep');
    expect(code).toContain('fn flush_staged(');
    expect(code).not.toContain('fn sdf_sample(');
    expect(code).not.toContain('fn sdf_vs_sdf(');
    expect(code).not.toContain('fn support_hull_hillclimb(');
  });

  test('narrowWGSL with HAS_SDF: 1 and HAS_HULL_ADJ: 1 includes SDF and CSR hill-climbing paths', () => {
    const sdfCfg = baseC({
      HAS_SDF: 1,
      HAS_HULL_ADJ: 1,
      SU_VADJ_OFF: 300,
      SU_VADJ_NB: 400,
      SF_SDF_HDR: 200,
      SF_SDF_DATA: 212,
      SF_SDF_EDGES: 500,
      SU_SDF_HDR: 600,
      SU_SDF_TABLE: 616,
    });
    const code = narrowWGSL(sdfCfg);
    checkBalancedWGSL(code);
    expect(code).toContain('@compute @workgroup_size(64)');
    expect(code).toContain('const NLANE: u32 = 64u;');
    expect(code).toContain('fn sdf_sample_grid_val_m(');
    expect(code).toContain('fn sdf_safe_unit_dir(');
    expect(code).toContain('fn sdf_sample_clamped_val_m(');
    expect(code).toContain('fn sdf_grad_m(');
    expect(code).toContain('fn sdf_vs_sphere_capsule(');
    expect(code).toContain('fn sdf_vs_convex(');
    expect(code).toContain('fn sdf_vs_sdf(');
    expect(code).toContain('fn sdf_offer_tiered(');
    expect(code).toContain('fn support_hull_hillclimb(');
    expect(code).toContain('SU_VADJ_OFF');
    expect(code).toContain('SU_VADJ_NB');
    // sup_lane must stay barrier-free in 64-lane HAS_SDF mode so MPR stays WGSL-uniform.
    const supMatch = code.match(/fn sup_lane[\s\S]*?return bp;\n\}/);
    expect(supMatch).not.toBeNull();
    expect(supMatch![0]).not.toContain('workgroupBarrier');

    // Multi-workgroup MeshSDF-vs-MeshSDF narrowphase + flush pipelines.
    const sdfChunkCode = narrowSdfWGSL(sdfCfg);
    checkBalancedWGSL(sdfChunkCode);
    expect(sdfChunkCode).toContain('@compute @workgroup_size(128)');
    expect(sdfChunkCode).toContain('const SDF_CHUNKS: u32 = 64u;');
    expect(sdfChunkCode).toContain('fn sdf_sample_clamped_val_m(');
    expect(sdfChunkCode).toContain('SDF_SCORE_OFF');
    expect(sdfChunkCode).toContain('SDF_KEY_OFF');

    const sdfFlushCode = narrowSdfFlushWGSL(sdfCfg);
    checkBalancedWGSL(sdfFlushCode);
    expect(sdfFlushCode).toContain('@compute @workgroup_size(128)');
    expect(sdfFlushCode).toContain('bitcast<vec4f>(scratch[');
    expect(sdfFlushCode).not.toContain('fn sdf_eval_edge_part_m(');
    expect(sdfFlushCode).toContain('atomicStore(&counters[2], 0u)');

    // Dead-WGSL feature gating for pure MeshSDF scenes (no hulls, no primitives, no overflow fallback).
    const sdfOnlyCode = narrowWGSL(
      baseC({
        HAS_SDF: 1,
        HAS_HULLS: 0,
        HAS_PRIM: 0,
        SDF_NEED_FALLBACK: 0,
        SF_SDF_HDR: 200,
        SF_SDF_DATA: 212,
        SF_SDF_EDGES: 500,
        SU_SDF_HDR: 600,
        SU_SDF_TABLE: 616,
      }),
    );
    checkBalancedWGSL(sdfOnlyCode);
    expect(sdfOnlyCode).not.toContain('fn sdf_sample_grid_val_m(');
    expect(sdfOnlyCode).not.toContain('fn sdf_vs_sphere_capsule(');
    expect(sdfOnlyCode).not.toContain('fn sdf_vs_sdf(');
    expect(sdfOnlyCode).not.toContain('fn build_manifold(');
    expect(sdfOnlyCode).toContain('fn sdf_vs_convex(');
  });

  test('loadPreCookedMeshSDF unpacks serialized brick-sparse SDF identically to cookBrickSparseMeshSDF', () => {
    const { vertices, indices } = makeUnitCubeMesh();
    const cooked = cookBrickSparseMeshSDF(vertices, indices, { resolution: 16, padding: 0.25 });
    const unpacked = loadPreCookedMeshSDF(
      {
        center: cooked.center,
        size: cooked.size,
        origin: cooked.origin,
        cell_size: cooked.cellSize,
        voxel_size: cooked.voxelSize,
        dims: cooked.dims,
        floats: { off: 0, n: cooked.packedFloats.length },
        table: { off: 0, n: cooked.packedTable.length },
        edges: { off: 0, n: cooked.packedEdges.length },
        edge_count: cooked.contactEdges.length,
      },
      (r) => (r.n === cooked.packedFloats.length ? cooked.packedFloats : cooked.packedEdges),
      () => cooked.packedTable,
    );
    expect(unpacked.activeBrickCount).toBe(cooked.activeBrickCount);
    expect(unpacked.edgeCount).toBe(cooked.contactEdges.length);
    const s1 = sampleBrickSparseSDF(cooked, [0.5, 0.1, -0.2])!;
    const s2 = sampleBrickSparseSDF(unpacked, [0.5, 0.1, -0.2])!;
    expect(s2.distance).toBeCloseTo(s1.distance, 6);
    expect(s2.gradient[0]).toBeCloseTo(s1.gradient[0], 6);
  });

  test('broadWGSL and shapesWGSL support default and SWEEP_VEL + HAS_SDF modes', () => {
    const s0 = shapesWGSL(baseC());
    const b0 = broadWGSL(baseC());
    checkBalancedWGSL(s0);
    checkBalancedWGSL(b0);
    expect(s0).not.toContain('var<storage, read_write> vel:');
    expect(b0).not.toContain('var<storage, read_write> vel:');

    const s1 = shapesWGSL(baseC({ SWEEP_VEL: 1, HAS_SDF: 1, SF_SDF_HDR: 200 }));
    const b1 = broadWGSL(baseC({ SWEEP_VEL: 1 }));
    checkBalancedWGSL(s1);
    checkBalancedWGSL(b1);
    expect(s1).toContain('vel:');
    expect(s1).toContain('P.dt');
    expect(s1).toContain('SF_SDF_HDR');
    expect(b1).toContain('vel:');
    expect(b1).toContain('P.dt');
  });
});
