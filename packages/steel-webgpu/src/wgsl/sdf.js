// WGSL brick-sparse narrow-band MeshSDF sampling, gradient, and narrowphase contact generation.
// Ported from steel-metal (MeshContacts.metal: e22b909, 943a98f, 73f3c42, 857e2bc, 6c6619f)
// and Newton CUDA (sdf_contact.py: pre-cull AABB sphere, cooperative workgroup edge compaction,
// multi-workgroup lock-free tiered reduction).
// Gated behind C.HAS_SDF so scenes without SDF meshes incur zero shader overhead.

export const SDF_CHUNKS = 64;
export const SDF_SLOTS = 100; // 20 icosahedron normal bins * (4 spatial + 1 deepest)

// Maximum concurrent MeshSDF-vs-MeshSDF pairs handled by the multi-workgroup narrowSdf pipeline
// inside sched[S_SLOT .. S_SLOT + MAXC * 26). Excess pairs fall back seamlessly to inline sdf_vs_sdf.
export function sdfMaxPairs(C) {
  const maxc = C.MAXC ?? 8192;
  return Math.max(1, Math.min(32, Math.floor((maxc * 26) / (2 + SDF_SLOTS + SDF_CHUNKS * SDF_SLOTS))));
}

export function sdfLayoutConstsWGSL(C) {
  if (!C.HAS_SDF) return '';
  const maxPairs = sdfMaxPairs(C);
  const sSlotDef = C.S_SLOT === undefined ? 'const S_SLOT: u32 = 0u;\n' : '';
  return /* wgsl */ `
${sSlotDef}const SDF_NORMAL_BINS: u32 = 20u;
const SDF_SPATIAL_DIRS: u32 = 4u;
const SDF_SLOTS: u32 = ${SDF_SLOTS}u;  // 20 bins * (4 spatial + 1 deepest)
const SDF_BLOCK: u32 = 1024u;
const SDF_MAX_EMIT: u32 = 64u;
const SDF_CHUNKS: u32 = ${SDF_CHUNKS}u;
const SDF_MAX_PAIRS: u32 = ${maxPairs}u;
const SDF_PAIR_OFF: u32 = S_SLOT;
const SDF_SCORE_OFF: u32 = S_SLOT + SDF_MAX_PAIRS * 2u;
const SDF_KEY_OFF: u32 = S_SLOT + SDF_MAX_PAIRS * 2u + SDF_MAX_PAIRS * SDF_SLOTS;
`;
}

// Minimal MeshSDF header getters + icosahedron normals (used even by plane-only SDF narrowphase).
function sdfHeaderGettersWGSL() {
  return /* wgsl */ `
const SDF_EMPTY_BRICK: u32 = 0xffffffffu;

// 20 icosahedron face normals for normal-binned contact reduction.
const SDF_ICO = array<vec3f, 20>(
  vec3f( 0.57735027,  0.57735027,  0.57735027),
  vec3f(-0.57735027,  0.57735027,  0.57735027),
  vec3f( 0.57735027, -0.57735027,  0.57735027),
  vec3f(-0.57735027, -0.57735027,  0.57735027),
  vec3f( 0.57735027,  0.57735027, -0.57735027),
  vec3f(-0.57735027,  0.57735027, -0.57735027),
  vec3f( 0.57735027, -0.57735027, -0.57735027),
  vec3f(-0.57735027, -0.57735027, -0.57735027),
  vec3f( 0.0,         0.35682209,  0.93417236),
  vec3f( 0.0,        -0.35682209,  0.93417236),
  vec3f( 0.0,         0.35682209, -0.93417236),
  vec3f( 0.0,        -0.35682209, -0.93417236),
  vec3f( 0.35682209,  0.93417236,  0.0),
  vec3f(-0.35682209,  0.93417236,  0.0),
  vec3f( 0.35682209, -0.93417236,  0.0),
  vec3f(-0.35682209, -0.93417236,  0.0),
  vec3f( 0.93417236,  0.0,         0.35682209),
  vec3f(-0.93417236,  0.0,         0.35682209),
  vec3f( 0.93417236,  0.0,        -0.35682209),
  vec3f(-0.93417236,  0.0,        -0.35682209)
);

fn sdf_origin(id: u32) -> vec3f { return statF[SF_SDF_HDR + id * 3u].xyz; }
fn sdf_cell(id: u32) -> vec3f { return statF[SF_SDF_HDR + id * 3u + 1u].xyz; }
fn sdf_half_diag(id: u32) -> f32 { return statF[SF_SDF_HDR + id * 3u + 1u].w; }
fn sdf_half_ext(id: u32) -> vec3f { return statF[SF_SDF_HDR + id * 3u + 2u].xyz; }
fn sdf_dims(id: u32) -> vec3u {
  let o = SU_SDF_HDR + id * 8u;
  return vec3u(statU[o], statU[o + 1u], statU[o + 2u]);
}
fn sdf_coarse_off(id: u32) -> u32 { return statU[SU_SDF_HDR + id * 8u + 3u]; }
fn sdf_table_off(id: u32) -> u32 { return statU[SU_SDF_HDR + id * 8u + 4u]; }
fn sdf_edge_off(id: u32) -> u32 { return statU[SU_SDF_HDR + id * 8u + 5u]; }
fn sdf_edge_count(id: u32) -> u32 { return statU[SU_SDF_HDR + id * 8u + 6u]; }

fn sdf_ordered_score(val: f32) -> u32 {
  let bits = bitcast<u32>(val);
  return bits ^ select(0x80000000u, 0xffffffffu, (bits >> 31u) != 0u);
}
`;
}

// Core MeshSDF constants, preloaded metadata struct, fast distance-only brick-sparse sampling,
// centred finite-difference gradient, and Brent edge search.
// Shared by narrowWGSL (when SDF sampling is needed) and narrowSdfWGSL.
export function sdfCoreWGSL(C, includeEdgeSearch = true) {
  if (!C.HAS_SDF) return '';
  return (
    sdfLayoutConstsWGSL(C) +
    sdfHeaderGettersWGSL() +
    /* wgsl */ `
// ---------------------------------------------------------------------------
// Brick-sparse narrow-band MeshSDF (8x8x8 active bricks + dense 2x coarse fallback).
//
// Buffer layout (when C.HAS_SDF == 1):
//   statF[SF_SDF_HDR + id * 3u + 0u]: vec4f(origin.xyz, voxelSize)
//   statF[SF_SDF_HDR + id * 3u + 1u]: vec4f(cellSize.xyz, halfCellDiag)
//   statF[SF_SDF_HDR + id * 3u + 2u]: vec4f(halfExtent.xyz, 0.0)
//   statF[SF_SDF_DATA + (i >> 2u)][i & 3u]: packed float32 [coarseDistances | brickDistances]
//   statF[SF_SDF_EDGES + e * 2u + 0u]: vec4f(v0.xyz, f32(owned))  (bit 0: owns v0, bit 1: owns v1)
//   statF[SF_SDF_EDGES + e * 2u + 1u]: vec4f(v1.xyz, 0.0)
//   statU[SU_SDF_HDR + id * 8u + 0..2]: fine grid dims (nx, ny, nz)
//   statU[SU_SDF_HDR + id * 8u + 3u]: coarseFloatOff (scalar float offset into SF_SDF_DATA)
//   statU[SU_SDF_HDR + id * 8u + 4u]: tableOff (u32 offset into SU_SDF_TABLE)
//   statU[SU_SDF_HDR + id * 8u + 5u]: edgeOff (edge index offset into SF_SDF_EDGES)
//   statU[SU_SDF_HDR + id * 8u + 6u]: edgeCount
//   statU[SU_SDF_HDR + id * 8u + 7u]: reserved
//   statU[SU_SDF_TABLE + tableOff + flat]: 0xffffffffu (empty) or active brick index

struct SdfSample { dist: f32, grad: vec3f, valid: bool };
struct SdfMeta {
  origin: vec3f,
  inv_cell: vec3f,
  cell: vec3f,
  upper: vec3f,
  half_ext: vec3f,
  max_g: vec3f,
  half_diag: f32,
  dims: vec3u,
  brick_dims: vec3u,
  coarse_dims: vec3u,
  b_stride_z: u32,
  c_stride_z: u32,
  coarse_off: u32,
  table_off: u32,
  bricks_off: u32,
  edge_off: u32,
  edge_count: u32,
};
struct SdfEdgeRes { gap: f32, point: vec3f, endpoint: u32, ends: vec2f };
struct SdfContactPt { valid: bool, p: vec3f, n: vec3f, phi: f32 };

fn sdf_load_meta(id: u32) -> SdfMeta {
  let hf = SF_SDF_HDR + id * 3u;
  let hu = SU_SDF_HDR + id * 8u;
  let origin = statF[hf].xyz;
  let cell_v = statF[hf + 1u];
  let cell = cell_v.xyz;
  let half_diag = cell_v.w;
  let half_ext = statF[hf + 2u].xyz;
  let dims = vec3u(statU[hu], statU[hu + 1u], statU[hu + 2u]);
  let max_g = vec3f(dims - vec3u(1u));
  let upper = origin + max_g * cell;
  let inv_cell = vec3f(1.0) / cell;
  let brick_dims = (dims + vec3u(7u)) >> vec3u(3u);
  let coarse_dims = (brick_dims << vec3u(2u)) + vec3u(1u);
  let b_stride_z = brick_dims.x * brick_dims.y;
  let c_stride_z = coarse_dims.x * coarse_dims.y;
  let coarse_off = statU[hu + 3u];
  let table_off = SU_SDF_TABLE + statU[hu + 4u];
  let bricks_off = coarse_off + c_stride_z * coarse_dims.z;
  let edge_off = statU[hu + 5u];
  let edge_count = min(statU[hu + 6u], 0x03ffffffu);
  return SdfMeta(
    origin, inv_cell, cell, upper, half_ext, max_g, half_diag,
    dims, brick_dims, coarse_dims, b_stride_z, c_stride_z,
    coarse_off, table_off, bricks_off, edge_off, edge_count
  );
}

fn sdf_f32(idx: u32) -> f32 {
  let v = statF[SF_SDF_DATA + (idx >> 2u)];
  let lane = idx & 3u;
  if (lane == 0u) { return v.x; }
  if (lane == 1u) { return v.y; }
  if (lane == 2u) { return v.z; }
  return v.w;
}

fn sdf_pair_f32(idx: u32) -> vec2f {
  let base = SF_SDF_DATA + (idx >> 2u);
  let v0 = statF[base];
  let lane = idx & 3u;
  if (lane == 0u) { return v0.xy; }
  if (lane == 1u) { return v0.yz; }
  if (lane == 2u) { return v0.zw; }
  return vec2f(v0.w, statF[base + 1u].x);
}

fn sdf_sample_coarse_val_m(m: SdfMeta, cp: vec3f) -> f32 {
  let cb = min(vec3u(cp), m.coarse_dims - vec3u(2u));
  let cf = cp - vec3f(cb);
  let cy = m.coarse_dims.x;
  let cz = m.c_stride_z;
  let ci = m.coarse_off + cb.x + cy * cb.y + cz * cb.z;
  let p00 = sdf_pair_f32(ci);
  let p01 = sdf_pair_f32(ci + cy);
  let p10 = sdf_pair_f32(ci + cz);
  let p11 = sdf_pair_f32(ci + cz + cy);
  let mx = mix(vec4f(p00.x, p01.x, p10.x, p11.x), vec4f(p00.y, p01.y, p10.y, p11.y), cf.x);
  let my = mix(mx.xz, mx.yw, cf.y);
  return mix(my.x, my.y, cf.z);
}

// Fast distance-only trilinear sample on the brick-sparse narrow-band grid (no wasted analytic
// gradient; coalesced 4-vec4f loads for interior fine-brick cells).
fn sdf_sample_grid_val_m(m: SdfMeta, p: vec3f) -> f32 {
  let b = min(vec3u(p), m.dims - vec3u(2u));
  let bi = b >> vec3u(3u);
  let brick_flat = bi.x + m.brick_dims.x * bi.y + m.b_stride_z * bi.z;
  let brick_id = statU[m.table_off + brick_flat];
  if (brick_id != SDF_EMPTY_BRICK) {
    let f = p - vec3f(b);
    let l = b & vec3u(7u);
    if (l.x < 7u && l.y < 7u && l.z < 7u) {
      let i = m.bricks_off + (brick_id << 9u) + l.x + (l.y << 3u) + (l.z << 6u);
      let base = SF_SDF_DATA + (i >> 2u);
      let lane = i & 3u;
      let v00 = statF[base];
      let v01 = statF[base + 2u];
      let v10 = statF[base + 16u];
      let v11 = statF[base + 18u];
      var a = vec4f(v00.x, v01.x, v10.x, v11.x);
      var b4 = vec4f(v00.y, v01.y, v10.y, v11.y);
      if (lane == 1u) {
        a = vec4f(v00.y, v01.y, v10.y, v11.y);
        b4 = vec4f(v00.z, v01.z, v10.z, v11.z);
      } else if (lane == 2u) {
        a = vec4f(v00.z, v01.z, v10.z, v11.z);
        b4 = vec4f(v00.w, v01.w, v10.w, v11.w);
      } else if (lane == 3u) {
        a = vec4f(v00.w, v01.w, v10.w, v11.w);
        b4 = vec4f(statF[base + 1u].x, statF[base + 3u].x, statF[base + 17u].x, statF[base + 19u].x);
      }
      let mx = mix(a, b4, f.x);
      let my = mix(mx.xz, mx.yw, f.y);
      return mix(my.x, my.y, f.z);
    }
    var d: array<f32, 8>;
    for (var k = 0u; k < 8u; k++) {
      let g = b + vec3u(k & 1u, (k >> 1u) & 1u, k >> 2u);
      let cbi = g >> vec3u(3u);
      var cid = brick_id;
      if (any(cbi != bi)) {
        cid = statU[m.table_off + cbi.x + m.brick_dims.x * cbi.y + m.b_stride_z * cbi.z];
      }
      if (cid != SDF_EMPTY_BRICK) {
        let cl = g & vec3u(7u);
        d[k] = sdf_f32(m.bricks_off + (cid << 9u) + cl.x + (cl.y << 3u) + (cl.z << 6u));
      } else {
        d[k] = sdf_sample_coarse_val_m(m, vec3f(g) * 0.5);
      }
    }
    let mx = mix(vec4f(d[0], d[2], d[4], d[6]), vec4f(d[1], d[3], d[5], d[7]), f.x);
    let my = mix(mx.xz, mx.yw, f.y);
    return mix(my.x, my.y, f.z);
  }
  return sdf_sample_coarse_val_m(m, p * 0.5);
}

// Clamped distance-only SDF evaluation: outside the grid box, returns distance to box + boundary SDF.
// Clamps directly in grid space so float32 rounding at the upper face can never trigger an OOB miss.
fn sdf_sample_clamped_val_m(m: SdfMeta, point: vec3f) -> f32 {
  let clamped = clamp(point, m.origin, m.upper);
  let pg = clamp((clamped - m.origin) * m.inv_cell, vec3f(0.0), m.max_g);
  var d = sdf_sample_grid_val_m(m, pg);
  let outside = point - clamped;
  let away2 = dot(outside, outside);
  if (away2 > 0.0) { d += sqrt(away2); }
  return d;
}

// Contact gradient: centred finite difference with half-cell step inside the grid box,
// avoiding piecewise-constant trilinear derivatives across curved surfaces.
// Looped to keep a single sdf_sample_grid_val_m call site (avoids 12x shader-inlining blowup).
fn sdf_grad_m(m: SdfMeta, point: vec3f) -> vec3f {
  let clamped = clamp(point, m.origin, m.upper);
  let outside = point - clamped;
  let away2 = dot(outside, outside);
  if (away2 > 1e-24) { return outside * inverseSqrt(away2); }
  let pg0 = (point - m.origin) * m.inv_cell;
  let interior = all(pg0 >= vec3f(0.5)) && all(pg0 <= m.max_g - vec3f(0.5));
  let h = 0.5 * m.cell;
  var g = vec3f(0.0);
  for (var k = 0u; k < 3u; k++) {
    var dp = vec2f(0.0);
    for (var s = 0u; s < 2u; s++) {
      let sgn = select(-1.0, 1.0, s == 0u);
      var pg = pg0;
      var extra = 0.0;
      if (interior) {
        pg[k] += sgn * 0.5;
      } else {
        var q = point;
        q[k] += sgn * h[k];
        let qc = clamp(q, m.origin, m.upper);
        pg = clamp((qc - m.origin) * m.inv_cell, vec3f(0.0), m.max_g);
        let o = q - qc;
        let a2 = dot(o, o);
        if (a2 > 0.0) { extra = sqrt(a2); }
      }
      dp[s] = sdf_sample_grid_val_m(m, pg) + extra;
    }
    g[k] = (dp.x - dp.y) * m.inv_cell[k];
  }
  return g;
}

fn sdf_safe_unit_dir(dir: vec3f, fallback_pt: vec3f) -> vec3f {
  let dl = length(dir);
  if (dl > 1e-8 && dl < 1e15) { return dir / dl; }
  let fl = length(fallback_pt);
  if (fl > 1e-8 && fl < 1e15) { return fallback_pt / fl; }
  return vec3f(0.0, 0.0, 1.0);
}
${
  includeEdgeSearch
    ? `
// Brent's method along edge (v0, v1) in target SDF frame: symmetric golden pair + 3 Brent
// iterations + both endpoints (matches steel-metal MeshContacts.metal edge_search).
// Looped golden/endpoint pairs keep only 3 sdf_sample_clamped_val_m call sites.
fn sdf_edge_search_m(v0: vec3f, v1: vec3f, midpoint: f32, dst_m: SdfMeta, edge_prec: f32) -> SdfEdgeRes {
  let golden = 0.381966011;
  let edge = v1 - v0;
  let len2 = dot(edge, edge);
  let inv_len = select(1e12, inverseSqrt(len2), len2 > 0.0);
  let flr = 0.5 * min(edge_prec, dst_m.half_diag) * inv_len;
  var a = 0.0; var b = 1.0; var x = 0.5; var w = 0.5; var v = 0.5;
  var fx = midpoint; var fw = midpoint; var fv = midpoint;
  var d = 0.0; var e = 0.0;
  if (flr < 0.25) {
    let left = 0.5 - 0.5 * golden; let right = 0.5 + 0.5 * golden;
    var fg = vec2f(0.0);
    for (var side = 0u; side < 2u; side++) {
      fg[side] = sdf_sample_clamped_val_m(dst_m, v0 + edge * select(right, left, side == 0u));
    }
    let fl = fg.x; let fr = fg.y;
    if (fl < fx && fl <= fr) {
      b = 0.5; x = left; fx = fl; w = 0.5; fw = midpoint; v = right; fv = fr;
    } else if (fr < fx) {
      a = 0.5; x = right; fx = fr; w = 0.5; fw = midpoint; v = left; fv = fl;
    } else {
      a = left; b = right; w = left; fw = fl; v = right; fv = fr;
    }
  }
  let iters = select(5u, 3u, flr < 0.25);
  for (var it = 0u; it < iters; it++) {
    let m = 0.5 * (a + b);
    let tol = max(1e-2 * abs(x) + 1e-8, flr);
    let tol2 = 2.0 * tol;
    if (abs(x - m) <= tol2 - 0.5 * (b - a)) { break; }
    var parabolic = false;
    var trial = 0.0;
    if (abs(e) > tol) {
      let r = (x - w) * (fx - fv);
      var q = (x - v) * (fx - fw);
      var p = (x - v) * q - (x - w) * r;
      q = 2.0 * (q - r);
      if (q > 0.0) { p = -p; } else { q = -q; }
      if (abs(p) < 0.5 * abs(q * e)) {
        trial = p / q;
        let u = x + trial;
        parabolic = (u - a >= tol2) && (b - u >= tol2);
      }
    }
    if (parabolic) { e = d; d = trial; }
    else { e = select(b - x, a - x, x >= m); d = golden * e; }
    let u = select(select(x - tol, x + tol, d > 0.0), x + d, abs(d) >= tol);
    let fu = sdf_sample_clamped_val_m(dst_m, v0 + edge * u);
    if (fu <= fx) {
      if (u < x) { b = x; } else { a = x; }
      v = w; fv = fw; w = x; fw = fx; x = u; fx = fu;
    } else {
      if (u < x) { a = u; } else { b = u; }
      if (fu <= fw || w == x) { v = w; fv = fw; w = u; fw = fu; }
      else if (fu <= fv || v == x || v == w) { v = u; fv = fu; }
    }
  }
  var endpoint = 0u;
  var best_t = x; var best_f = fx;
  var ends = vec2f(0.0);
  for (var ep = 0u; ep < 2u; ep++) {
    let fe = sdf_sample_clamped_val_m(dst_m, select(v1, v0, ep == 0u));
    ends[ep] = fe;
    if (fe < best_f) { best_t = select(1.0, 0.0, ep == 0u); best_f = fe; endpoint = ep + 1u; }
  }
  return SdfEdgeRes(best_f, v0 + edge * best_t, endpoint, ends);
}
`
    : ''
}
`
  );
}

// Workgroup-local 100-slot tiered icosahedron contact reduction buffers & helpers.
// Parameterized by the workgroup stride constant name (e.g. 'NLANE' or 'SDF_WG').
export function sdfReductionBinsWGSL(wgConstName = 'NLANE') {
  return /* wgsl */ `
var<workgroup> sdf_bins: array<atomic<u32>, 100>;
var<workgroup> sdf_win_rank: array<u32, 100>;
var<workgroup> sdf_win_key: array<u32, 100>;
var<workgroup> wsdf_unif: u32;

fn sdf_unif_u32(lane: u32, v: u32) -> u32 {
  if (lane == 0u) { wsdf_unif = v; }
  return workgroupUniformLoad(&wsdf_unif);
}

fn sdf_reset_bins(lane: u32) {
  for (var i = lane; i < SDF_SLOTS; i += ${wgConstName}) {
    atomicStore(&sdf_bins[i], 0u);
    sdf_win_rank[i] = 0u;
    sdf_win_key[i] = 0xffffffffu;
  }
  workgroupBarrier();
}

// Deepest-slot tiering (steel-metal 73f3c42): inner candidates (gap < inner_cut) outrank
// outer speculative candidates in both spatial and deepest slots. Returns winning icosahedron bin.
fn sdf_offer_tiered_bin(point: vec3f, normal: vec3f, gap: f32, local_id: u32, inner: bool, ref_center: vec3f) -> u32 {
  var bin = 0u;
  var best = -1e30;
  for (var i = 0u; i < SDF_NORMAL_BINS; i++) {
    let c = dot(normal, SDF_ICO[i]);
    if (c > best) { best = c; bin = i; }
  }
  let base = bin * (SDF_SPATIAL_DIRS + 1u);
  let low = (SDF_BLOCK - 1u) - (local_id & (SDF_BLOCK - 1u));
  let tier = select(0u, 0x80000000u, inner);
  let pole = SDF_ICO[bin];
  let seed = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(pole.y) < 0.9);
  let u = normalize(seed - pole * dot(seed, pole));
  let v = cross(pole, u);
  let off = point - ref_center;
  let pos = vec2f(dot(off, u), dot(off, v));
  let s0 = pos.x; let s1 = -pos.x; let s2 = pos.y; let s3 = -pos.y;
  let sp0 = tier | ((sdf_ordered_score(s0) >> 11u) << 10u) | low;
  let sp1 = tier | ((sdf_ordered_score(s1) >> 11u) << 10u) | low;
  let sp2 = tier | ((sdf_ordered_score(s2) >> 11u) << 10u) | low;
  let sp3 = tier | ((sdf_ordered_score(s3) >> 11u) << 10u) | low;
  atomicMax(&sdf_bins[base + 0u], max(sp0, 1u));
  atomicMax(&sdf_bins[base + 1u], max(sp1, 1u));
  atomicMax(&sdf_bins[base + 2u], max(sp2, 1u));
  atomicMax(&sdf_bins[base + 3u], max(sp3, 1u));
  let nearest = tier | ((sdf_ordered_score(-gap) >> 11u) << 10u) | low;
  atomicMax(&sdf_bins[base + SDF_SPATIAL_DIRS], max(nearest, 1u));
  return bin;
}
fn sdf_offer_tiered(point: vec3f, normal: vec3f, gap: f32, local_id: u32, inner: bool, ref_center: vec3f) {
  _ = sdf_offer_tiered_bin(point, normal, gap, local_id, inner, ref_center);
}

fn sdf_flush_block(first_id: u32, lane: u32) {
  workgroupBarrier();
  for (var k = lane; k < SDF_SLOTS; k += ${wgConstName}) {
    let packed = atomicLoad(&sdf_bins[k]);
    atomicStore(&sdf_bins[k], 0u);
    if (packed == 0u) { continue; }
    let rank = packed >> 10u;
    let id = first_id + ((SDF_BLOCK - 1u) - (packed & (SDF_BLOCK - 1u)));
    if (rank > sdf_win_rank[k] || (rank == sdf_win_rank[k] && id < sdf_win_key[k])) {
      sdf_win_rank[k] = rank;
      sdf_win_key[k] = id;
    }
  }
  workgroupBarrier();
}
`;
}

// Inline MeshSDF narrowphase helpers included in narrowWGSL:
//   - sdf_vs_sphere_capsule (gated on HAS_PRIM)
//   - sdf_vs_convex (Plane OBB pre-cull + dot(lv, local_n); Convex hull branch gated on HAS_HULLS)
//   - sdf_vs_sdf (overflow fallback gated on SDF_NEED_FALLBACK when simultaneous SDF pairs > SDF_MAX_PAIRS)
export function sdfWGSL(C) {
  if (!C.HAS_SDF) return '';
  const hasHulls = (C.HAS_HULLS ?? 1) === 1;
  const hasPrim = (C.HAS_PRIM ?? 1) === 1;
  const needFallback = (C.SDF_NEED_FALLBACK ?? 1) === 1;
  const needSampling = hasHulls || hasPrim || needFallback;
  return (
    (needSampling ? sdfCoreWGSL(C, hasPrim || needFallback) : sdfLayoutConstsWGSL(C) + sdfHeaderGettersWGSL()) +
    sdfReductionBinsWGSL('NLANE') +
    (hasPrim
      ? /* wgsl */ `
// Mesh SDF vs Sphere or Capsule. flip == true when sphere/capsule is shape A and mesh is shape B.
fn sdf_vs_sphere_capsule(
  sa: u32, sb: u32, pa: vec3f, qa: vec4f, pb: vec3f, qb: vec4f,
  thresh: f32, flip: bool, lane: u32
) {
  if (lane != 0u) { return; }
  let ms = select(sa, sb, flip); let ps = select(sb, sa, flip);
  let mp = select(pa, pb, flip); let mq = select(qa, qb, flip);
  let pp = select(pb, pa, flip); let pq = select(qb, qa, flip);
  let sdf_id = u32(statF[SF_SHAPE + ms * 7u].y);
  let m = sdf_load_meta(sdf_id);
  let g = statF[SF_SHAPE + ps * 7u + 6u];
  let gt = u32(g.x);
  let rad = g.y;
  let half_h = select(0.0, g.z, gt == GT_CAPSULE);
  let rq = qmul(qconj(mq), pq);
  let rt = qinvrot(mq, pp - mp);
  let base = hash_u32(sa * 7919u + sb * 104729u);

  // Tight mesh AABB bounding-sphere pre-cull before any SDF sample.
  let cull_r = half_h + rad + max(thresh, 0.0) + 1e-6;
  let diff_box = rt - clamp(rt, -m.half_ext, m.half_ext);
  if (dot(diff_box, diff_box) > cull_r * cull_r) { return; }

  if (gt == GT_SPHERE || half_h < 1e-6) {
    let d = sdf_sample_clamped_val_m(m, rt);
    let phi = d - rad;
    if (phi > thresh) { return; }
    let gdir = sdf_safe_unit_dir(sdf_grad_m(m, rt), vec3f(0.0, 0.0, 1.0));
    let nw = qrot(mq, gdir);
    let cp = mp + qrot(mq, rt - gdir * (rad + 0.5 * phi));
    emit(sa, sb, cp, select(nw, -nw, flip), phi, hash_u32(base ^ 0x1337u));
    return;
  }

  // Capsule segment against SDF via Brent search + tied endpoints.
  let axis = qrot(rq, vec3f(0.0, 0.0, half_h));
  let e0 = rt - axis; let e1 = rt + axis;
  let mid = sdf_sample_clamped_val_m(m, rt);
  if (mid > half_h + rad + thresh) { return; }
  let prec = statF[SF_SHAPE + sa * 7u].w + statF[SF_SHAPE + sb * 7u].w;
  let res = sdf_edge_search_m(e0, e1, mid, m, prec);
  let tie = max(0.5 * min(prec, m.half_diag), 2e-5 * half_h);

  // Emit winning point + tied capsule endpoints with a single sdf_grad_m call site.
  for (var em = 0u; em < 3u; em++) {
    var pt = res.point;
    var gap = res.gap;
    var ep_tag = res.endpoint;
    var ok = false;
    if (em == 0u) {
      ok = (gap - rad <= thresh);
    } else {
      let ep = em;
      if (ep != res.endpoint) {
        let d_ep = select(res.ends.y, res.ends.x, ep == 1u);
        if (d_ep - rad <= thresh && d_ep <= res.gap + tie) {
          pt = select(e1, e0, ep == 1u);
          gap = d_ep;
          ep_tag = ep;
          ok = true;
        }
      }
    }
    if (!ok) { continue; }
    let gdir = sdf_safe_unit_dir(sdf_grad_m(m, pt), vec3f(0.0, 0.0, 1.0));
    let phi = gap - rad;
    let nw = qrot(mq, gdir);
    let cp = mp + qrot(mq, pt - gdir * (rad + 0.5 * phi));
    emit(sa, sb, cp, select(nw, -nw, flip), phi, hash_u32(base ^ (ep_tag * 977u + 19u)));
  }
}
`
      : '') +
    (needFallback
      ? /* wgsl */ `
fn sdf_eval_edge_part_m(
  src_edge_off: u32, dst_m: SdfMeta,
  rmat: mat3x3f, off: vec3f, dp: vec3f, dmat: mat3x3f,
  edge_idx: u32, part: u32, thresh: f32, prec: f32, side: u32
) -> SdfContactPt {
  let eo = SF_SDF_EDGES + (src_edge_off + edge_idx) * 2u;
  let r0 = statF[eo]; let r1 = statF[eo + 1u];
  let owned = u32(r0.w);
  if (part > 0u && (owned & part) == 0u) { return SdfContactPt(false, vec3f(0.0), vec3f(0.0, 0.0, 1.0), 1e30); }
  let v0 = off + rmat * r0.xyz;
  let v1 = off + rmat * r1.xyz;
  let mid_pt = off + rmat * (0.5 * (r0.xyz + r1.xyz));
  let mid = sdf_sample_clamped_val_m(dst_m, mid_pt);
  let half_len = 0.5 * length(v1 - v0);
  if (!(mid <= half_len + thresh)) { return SdfContactPt(false, vec3f(0.0), vec3f(0.0, 0.0, 1.0), 1e30); }
  let res = sdf_edge_search_m(v0, v1, mid, dst_m, prec);
  let tie = max(0.5 * min(prec, dst_m.half_diag), 2e-5 * half_len);

  var local = res.point;
  var gap = res.gap;
  if (part == 0u) {
    if (res.endpoint != 0u) { return SdfContactPt(false, vec3f(0.0), vec3f(0.0, 0.0, 1.0), 1e30); }
  } else {
    let ep_d = select(res.ends.y, res.ends.x, part == 1u);
    if (part != res.endpoint && !(ep_d <= res.gap + tie)) {
      return SdfContactPt(false, vec3f(0.0), vec3f(0.0, 0.0, 1.0), 1e30);
    }
    local = select(v1, v0, part == 1u);
    gap = ep_d;
  }
  if (!(gap <= thresh)) { return SdfContactPt(false, vec3f(0.0), vec3f(0.0, 0.0, 1.0), 1e30); }
  let dir = sdf_safe_unit_dir(sdf_grad_m(dst_m, local), local);
  let outward = dmat * dir;
  let wpt = dp + dmat * local;
  let cp = wpt - (0.5 * gap) * outward;
  let nab = select(-outward, outward, side == 1u);
  return SdfContactPt(true, cp, nab, gap);
}

// Inline single-workgroup MeshSDF-vs-MeshSDF fallback (only runs if simultaneous SDF-SDF
// pairs exceed SDF_MAX_PAIRS; normal pairs are dispatched across 64 workgroups in narrowSdf).
fn sdf_vs_sdf(sa: u32, sb: u32, pa: vec3f, qa: vec4f, pb: vec3f, qb: vec4f, thresh: f32, lane: u32) {
  let sdf_a = u32(statF[SF_SHAPE + sa * 7u].y);
  let sdf_b = u32(statF[SF_SHAPE + sb * 7u].y);
  let prec = statF[SF_SHAPE + sa * 7u].w + statF[SF_SHAPE + sb * 7u].w;
  let thresh_pos = max(thresh, 0.0) + 1e-6;
  sdf_reset_bins(lane);

  let edges_per_block = SDF_BLOCK / 4u;
  for (var side = 0u; side < 2u; side++) {
    let src_sdf = select(sdf_a, sdf_b, side == 1u);
    let dst_sdf = select(sdf_b, sdf_a, side == 1u);
    let sp = select(pa, pb, side == 1u); let sq = select(qa, qb, side == 1u);
    let dp = select(pb, pa, side == 1u); let dq = select(qb, qa, side == 1u);
    let dst_m = sdf_load_meta(dst_sdf);
    let ec = sdf_unif_u32(lane, min(sdf_edge_count(src_sdf), 0x03ffffffu));
    let edge_off = sdf_edge_off(src_sdf);
    let inner_cut = prec + min(dst_m.half_diag, max(thresh - prec, 0.0));
    let rmat = qmat(qmul(qconj(dq), sq));
    let off = qinvrot(dq, sp - dp);
    let dmat = qmat(dq);

    for (var first = 0u; first < ec; first += edges_per_block) {
      let end = min(ec, first + edges_per_block);
      for (var ei = first + lane; ei < end; ei += NLANE) {
        let eo = SF_SDF_EDGES + (edge_off + ei) * 2u;
        let r0 = statF[eo]; let r1 = statF[eo + 1u];
        let src_mid = 0.5 * (r0.xyz + r1.xyz);
        let half_len = 0.5 * length(r1.xyz - r0.xyz);
        let mid_pt = off + rmat * src_mid;
        let cull_r = half_len + thresh_pos;
        let diff_box = mid_pt - clamp(mid_pt, -dst_m.half_ext, dst_m.half_ext);
        if (dot(diff_box, diff_box) > cull_r * cull_r) { continue; }
        let mid = sdf_sample_clamped_val_m(dst_m, mid_pt);
        if (!(mid <= half_len + thresh)) { continue; }
        let owned = u32(r0.w);
        let v0 = off + rmat * r0.xyz;
        let v1 = off + rmat * r1.xyz;
        let res = sdf_edge_search_m(v0, v1, mid, dst_m, prec);
        let tie = max(0.5 * min(prec, dst_m.half_diag), 2e-5 * half_len);
        let local_base = (ei - first) << 2u;

        // Winner part
        if ((res.endpoint == 0u || (owned & res.endpoint) != 0u) && res.gap <= thresh) {
          let dir = sdf_safe_unit_dir(sdf_grad_m(dst_m, res.point), res.point);
          let outward = dmat * dir;
          let cp = dp + dmat * res.point - (0.5 * res.gap) * outward;
          let nab = select(-outward, outward, side == 1u);
          sdf_offer_tiered(cp, nab, res.gap, local_base | res.endpoint, res.gap < inner_cut, pa);
        }
        // Tied owned endpoints (857e2bc)
        for (var part = 1u; part <= 2u; part++) {
          if (part == res.endpoint || (owned & part) == 0u) { continue; }
          let ep_d = select(res.ends.y, res.ends.x, part == 1u);
          if (!(ep_d <= res.gap + tie) || !(ep_d <= thresh)) { continue; }
          let corner = select(v1, v0, part == 1u);
          let dir = sdf_safe_unit_dir(sdf_grad_m(dst_m, corner), corner);
          let outward = dmat * dir;
          let cp = dp + dmat * corner - (0.5 * ep_d) * outward;
          let nab = select(-outward, outward, side == 1u);
          sdf_offer_tiered(cp, nab, ep_d, local_base | part, ep_d < inner_cut, pa);
        }
      }
      sdf_flush_block((side << 28u) | (first << 2u), lane);
    }
  }

  if (lane == 0u) {
    let base_key = hash_u32(sa * 7919u + sb * 104729u);
    let ma = sdf_load_meta(sdf_a);
    let mb = sdf_load_meta(sdf_b);
    let rmat0 = qmat(qmul(qconj(qb), qa)); let off0 = qinvrot(qb, pa - pb); let dmat0 = qmat(qb);
    let rmat1 = qmat(qmul(qconj(qa), qb)); let off1 = qinvrot(qa, pb - pa); let dmat1 = qmat(qa);
    var emitted = 0u;
    var emitted_keys: array<u32, 64>;
    for (var emit_pass = 0u; emit_pass < 2u && emitted < SDF_MAX_EMIT; emit_pass++) {
      let d_start = select(0u, 4u, emit_pass == 0u);
      let d_end = select(4u, 5u, emit_pass == 0u);
      for (var bin = 0u; bin < SDF_NORMAL_BINS && emitted < SDF_MAX_EMIT; bin++) {
        for (var d = d_start; d < d_end && emitted < SDF_MAX_EMIT; d++) {
          let s = bin * 5u + d;
          let id = sdf_win_key[s];
          if (id == 0xffffffffu) { continue; }
          var dup = false;
          for (var e = 0u; e < emitted; e++) { if (emitted_keys[e] == id) { dup = true; break; } }
          if (dup) { continue; }
          let side = id >> 28u;
          let ei = (id >> 2u) & 0x03ffffffu;
          let part = id & 3u;
          if (part == 3u) { continue; }
          var c: SdfContactPt;
          if (side == 0u) {
            c = sdf_eval_edge_part_m(ma.edge_off, mb, rmat0, off0, pb, dmat0, ei, part, thresh, prec, 0u);
          } else {
            c = sdf_eval_edge_part_m(mb.edge_off, ma, rmat1, off1, pa, dmat1, ei, part, thresh, prec, 1u);
          }
          if (c.valid) {
            emit(sa, sb, c.p, c.n, c.phi, hash_u32(base_key ^ id));
            emitted_keys[emitted] = id;
            emitted++;
          }
        }
      }
    }
  }
}
`
      : '') +
    /* wgsl */ `
// Mesh SDF vs Plane, Box, Cylinder, or Convex Hull.
// flip == true when the other shape is A and the mesh is B.
fn sdf_vs_convex(
  sa: u32, sb: u32, pa: vec3f, qa: vec4f, pb: vec3f, qb: vec4f,
  thresh: f32, flip: bool, lane: u32
) {
  let ms = select(sa, sb, flip); let os = select(sb, sa, flip);
  let mp = select(pa, pb, flip); let mq = select(qa, qb, flip);
  let op = select(pb, pa, flip); let oq = select(qb, qa, flip);
  let sdf_id = u32(statF[SF_SHAPE + ms * 7u].y);
  let og = statF[SF_SHAPE + os * 7u + 6u];
  let ogt = u32(og.x);
  let prec = statF[SF_SHAPE + sa * 7u].w + statF[SF_SHAPE + sb * 7u].w;
  let voxel_r = sdf_half_diag(sdf_id);
  let inner_cut = prec + min(voxel_r, max(thresh - prec, 0.0));
  let base_key = hash_u32(sa * 7919u + sb * 104729u);

  // Mesh vs Plane: OBB-vs-plane early-out, then owned mesh edge vertices against plane.
  if (uniform_bool(lane, ogt == GT_PLANE)) {
    let pn = qrot(oq, vec3f(0.0, 0.0, 1.0));
    let local_n = qinvrot(mq, pn);
    let r_proj = dot(abs(local_n), sdf_half_ext(sdf_id));
    let d_cen = dot(mp - op, pn);
    if (uniform_bool(lane, d_cen - r_proj > thresh + 1e-6)) { return; }

    sdf_reset_bins(lane);
    let nab = select(-pn, pn, flip);
    let mmat = qmat(mq);
    let ec = sdf_unif_u32(lane, min(sdf_edge_count(sdf_id), 0x03ffffffu));
    let edge_off = sdf_edge_off(sdf_id);
    let edges_per_block = SDF_BLOCK / 2u;
    for (var first = 0u; first < ec; first += edges_per_block) {
      let end = min(ec, first + edges_per_block);
      for (var ei = first + lane; ei < end; ei += NLANE) {
        let eo = SF_SDF_EDGES + (edge_off + ei) * 2u;
        let r0 = statF[eo];
        let owned = u32(r0.w);
        if (owned == 0u) { continue; }
        if ((owned & 1u) != 0u) {
          let gap = d_cen + dot(r0.xyz, local_n);
          if (gap <= thresh) {
            let wp = mp + mmat * r0.xyz;
            let cp = wp - (0.5 * gap) * pn;
            sdf_offer_tiered(cp, nab, gap, (ei - first) << 1u, gap < inner_cut, mp);
          }
        }
        if ((owned & 2u) != 0u) {
          let r1 = statF[eo + 1u];
          let gap = d_cen + dot(r1.xyz, local_n);
          if (gap <= thresh) {
            let wp = mp + mmat * r1.xyz;
            let cp = wp - (0.5 * gap) * pn;
            sdf_offer_tiered(cp, nab, gap, ((ei - first) << 1u) | 1u, gap < inner_cut, mp);
          }
        }
      }
      sdf_flush_block(first << 1u, lane);
    }
    if (lane == 0u) {
      var emitted = 0u;
      var emitted_keys: array<u32, 64>;
      for (var emit_pass = 0u; emit_pass < 2u && emitted < SDF_MAX_EMIT; emit_pass++) {
        let d_start = select(0u, 4u, emit_pass == 0u);
        let d_end = select(4u, 5u, emit_pass == 0u);
        for (var bin = 0u; bin < SDF_NORMAL_BINS && emitted < SDF_MAX_EMIT; bin++) {
          for (var d = d_start; d < d_end && emitted < SDF_MAX_EMIT; d++) {
            let s = bin * 5u + d;
            let id = sdf_win_key[s];
            if (id == 0xffffffffu) { continue; }
            var dup = false;
            for (var e = 0u; e < emitted; e++) { if (emitted_keys[e] == id) { dup = true; break; } }
            if (dup) { continue; }
            let ei = id >> 1u; let ep = id & 1u;
            let eo = SF_SDF_EDGES + (edge_off + ei) * 2u;
            let lv = select(statF[eo + 1u].xyz, statF[eo].xyz, ep == 0u);
            let gap = d_cen + dot(lv, local_n);
            if (gap <= thresh) {
              let wp = mp + mmat * lv;
              emit(sa, sb, wp - (0.5 * gap) * pn, nab, gap, hash_u32(base_key ^ id));
              emitted_keys[emitted] = id;
              emitted++;
            }
          }
        }
      }
    }
    return;
  }
${
  hasHulls
    ? `
  // Mesh vs Convex (Box, Cylinder, Convex Hull):
  // OBB-vs-AABB early-out + per-vertex tight AABB pre-cull before any SDF sample.
  let m = sdf_load_meta(sdf_id);
  let oh = u32(statF[SF_SHAPE + os * 7u].y);
  let rmat = qmat(qmul(qconj(mq), oq));
  let off = qinvrot(mq, op - mp);
  let hc = statF[SF_HAABB + oh * 2u].xyz;
  let hh = statF[SF_HAABB + oh * 2u + 1u].xyz;
  let c_in_m = off + rmat * hc;
  let e_in_m = abs(rmat[0]) * hh.x + abs(rmat[1]) * hh.y + abs(rmat[2]) * hh.z;
  let thresh_pos = max(thresh, 0.0) + 1e-6;
  if (uniform_bool(lane, any(abs(c_in_m) > m.half_ext + e_in_m + vec3f(thresh_pos)))) { return; }

  sdf_reset_bins(lane);
  let nv = sdf_unif_u32(lane, hnv(oh));
  let mmat = qmat(mq);
  let omat = qmat(oq);
  let cull_r2 = thresh_pos * thresh_pos;

  // Pass 1: hull vertices tested against the mesh SDF.
  for (var first = 0u; first < nv; first += SDF_BLOCK) {
    let end = min(nv, first + SDF_BLOCK);
    for (var vi = first + lane; vi < end; vi += NLANE) {
      let lv = off + rmat * hv(oh, vi);
      let diff_box = lv - clamp(lv, -m.half_ext, m.half_ext);
      if (dot(diff_box, diff_box) > cull_r2) { continue; }
      let d = sdf_sample_clamped_val_m(m, lv);
      if (d > thresh) { continue; }
      let dir = sdf_safe_unit_dir(sdf_grad_m(m, lv), vec3f(0.0, 0.0, 1.0));
      let outward = mmat * dir;
      let cp = mp + mmat * lv - (0.5 * d) * outward;
      let nab = select(outward, -outward, flip);
      sdf_offer_tiered(cp, nab, d, vi - first, d < inner_cut, mp);
    }
    sdf_flush_block(first, lane);
  }

  // Pass 2: mesh owned edge endpoints tested against the hull's face planes
  // (catches a small SDF mesh resting on a large box/hull whose corners lie outside the SDF bounds).
  let rmatT = transpose(rmat);
  let fo = sdf_unif_u32(lane, hfo(oh));
  let nf = sdf_unif_u32(lane, hnf(oh));
  let hmin = hc - hh;
  let hmax = hc + hh;
  let ec = sdf_unif_u32(lane, min(sdf_edge_count(sdf_id), 0x03ffffffu));
  let edge_off = sdf_edge_off(sdf_id);
  let edges_per_block = SDF_BLOCK / 2u;
  for (var first = 0u; first < ec; first += edges_per_block) {
    let end = min(ec, first + edges_per_block);
    for (var ei = first + lane; ei < end; ei += NLANE) {
      let eo = SF_SDF_EDGES + (edge_off + ei) * 2u;
      let r0 = statF[eo];
      let owned = u32(r0.w);
      if (owned == 0u) { continue; }
      for (var ep = 0u; ep < 2u; ep++) {
        if ((owned & (1u << ep)) == 0u) { continue; }
        let lv = select(statF[eo + 1u].xyz, r0.xyz, ep == 0u);
        let ph = rmatT * (lv - off);
        let diff_h = ph - clamp(ph, hmin, hmax);
        if (dot(diff_h, diff_h) > cull_r2) { continue; }
        var max_d = -1e30;
        var best_n = vec3f(0.0, 0.0, 1.0);
        for (var fi = 0u; fi < nf; fi++) {
          let pl = fplane(fo + fi);
          let fd = dot(pl.xyz, ph) - pl.w;
          if (fd > max_d) { max_d = fd; best_n = pl.xyz; }
        }
        if (max_d > thresh) { continue; }
        let hull_out = omat * best_n;
        let wp = mp + mmat * lv;
        let cp = wp - (0.5 * max_d) * hull_out;
        let nab = select(-hull_out, hull_out, flip);
        sdf_offer_tiered(cp, nab, max_d, ((ei - first) << 1u) | ep, max_d < inner_cut, mp);
      }
    }
    sdf_flush_block(0x80000000u | (first << 1u), lane);
  }

  if (lane == 0u) {
    var emitted = 0u;
    var emitted_keys: array<u32, 64>;
    for (var emit_pass = 0u; emit_pass < 2u && emitted < SDF_MAX_EMIT; emit_pass++) {
      let d_start = select(0u, 4u, emit_pass == 0u);
      let d_end = select(4u, 5u, emit_pass == 0u);
      for (var bin = 0u; bin < SDF_NORMAL_BINS && emitted < SDF_MAX_EMIT; bin++) {
        for (var d = d_start; d < d_end && emitted < SDF_MAX_EMIT; d++) {
          let s = bin * 5u + d;
          let key_id = sdf_win_key[s];
          if (key_id == 0xffffffffu) { continue; }
          var dup = false;
          for (var e = 0u; e < emitted; e++) { if (emitted_keys[e] == key_id) { dup = true; break; } }
          if (dup) { continue; }
          if ((key_id & 0x80000000u) == 0u) {
            let vi = key_id;
            let lv = off + rmat * hv(oh, vi);
            let dist = sdf_sample_clamped_val_m(m, lv);
            if (dist > thresh) { continue; }
            let dir = sdf_safe_unit_dir(sdf_grad_m(m, lv), vec3f(0.0, 0.0, 1.0));
            let outward = mmat * dir;
            let cp = mp + mmat * lv - (0.5 * dist) * outward;
            let nab = select(outward, -outward, flip);
            emit(sa, sb, cp, nab, dist, hash_u32(base_key ^ (vi * 131u + 0x41u)));
          } else {
            let raw_id = key_id & 0x7fffffffu;
            let ei = raw_id >> 1u;
            let ep = raw_id & 1u;
            let eo = SF_SDF_EDGES + (edge_off + ei) * 2u;
            let lv = select(statF[eo + 1u].xyz, statF[eo].xyz, ep == 0u);
            let ph = rmatT * (lv - off);
            var max_d = -1e30;
            var best_n = vec3f(0.0, 0.0, 1.0);
            for (var fi = 0u; fi < nf; fi++) {
              let pl = fplane(fo + fi);
              let fd = dot(pl.xyz, ph) - pl.w;
              if (fd > max_d) { max_d = fd; best_n = pl.xyz; }
            }
            if (max_d > thresh) { continue; }
            let hull_out = omat * best_n;
            let wp = mp + mmat * lv;
            let cp = wp - (0.5 * max_d) * hull_out;
            let nab = select(-hull_out, hull_out, flip);
            emit(sa, sb, cp, nab, max_d, hash_u32(base_key ^ (raw_id * 137u + 0x93u)));
          }
          emitted_keys[emitted] = key_id;
          emitted++;
        }
      }
    }
  }`
    : ''
}
}
`
  );
}
