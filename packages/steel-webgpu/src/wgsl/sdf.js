// WGSL brick-sparse narrow-band MeshSDF sampling, gradient, and narrowphase contact generation.
// Ported from steel-metal (MeshContacts.metal: e22b909, 943a98f, 73f3c42, 857e2bc, 6c6619f).
// Gated behind C.HAS_SDF so scenes without SDF meshes incur zero shader overhead.

export function sdfWGSL(C) {
  if (!C.HAS_SDF) return '';
  return /* wgsl */ `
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

const SDF_EMPTY_BRICK: u32 = 0xffffffffu;
const SDF_NORMAL_BINS: u32 = 20u;
const SDF_SPATIAL_DIRS: u32 = 4u;
const SDF_SLOTS: u32 = 100u;  // 20 bins * (4 spatial + 1 deepest)
const SDF_BLOCK: u32 = 1024u;
const SDF_MAX_EMIT: u32 = 64u;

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

var<workgroup> sdf_bins: array<atomic<u32>, 100>;
var<workgroup> sdf_win_rank: array<u32, 100>;
var<workgroup> sdf_win_key: array<u32, 100>;

struct SdfSample { dist: f32, grad: vec3f, valid: bool };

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

fn sdf_f32(idx: u32) -> f32 {
  let v = statF[SF_SDF_DATA + (idx >> 2u)];
  let lane = idx & 3u;
  if (lane == 0u) { return v.x; }
  if (lane == 1u) { return v.y; }
  if (lane == 2u) { return v.z; }
  return v.w;
}

fn sdf_trilinear(
  d000: f32, d100: f32, d010: f32, d110: f32,
  d001: f32, d101: f32, d011: f32, d111: f32,
  f: vec3f, cell: vec3f
) -> SdfSample {
  let z0y0 = mix(d000, d100, f.x); let z0y1 = mix(d010, d110, f.x);
  let z1y0 = mix(d001, d101, f.x); let z1y1 = mix(d011, d111, f.x);
  let z0 = mix(z0y0, z0y1, f.y); let z1 = mix(z1y0, z1y1, f.y);
  let dist = mix(z0, z1, f.z);
  let gx = mix(mix(d100 - d000, d110 - d010, f.y), mix(d101 - d001, d111 - d011, f.y), f.z);
  let gy = mix(z0y1 - z0y0, z1y1 - z1y0, f.z);
  let gz = z1 - z0;
  return SdfSample(dist, vec3f(gx, gy, gz) / cell, true);
}

fn sdf_sample_coarse_val(cp: vec3f, coarse_dims: vec3u, coarse_off: u32) -> f32 {
  let cb = min(vec3u(cp), coarse_dims - vec3u(2u));
  let cf = cp - vec3f(cb);
  let cy = coarse_dims.x;
  let cz = cy * coarse_dims.y;
  let ci = coarse_off + cb.x + cy * cb.y + cz * cb.z;
  let z0y0 = mix(sdf_f32(ci), sdf_f32(ci + 1u), cf.x);
  let z0y1 = mix(sdf_f32(ci + cy), sdf_f32(ci + cy + 1u), cf.x);
  let z1y0 = mix(sdf_f32(ci + cz), sdf_f32(ci + cz + 1u), cf.x);
  let z1y1 = mix(sdf_f32(ci + cz + cy), sdf_f32(ci + cz + cy + 1u), cf.x);
  return mix(mix(z0y0, z0y1, cf.y), mix(z1y0, z1y1, cf.y), cf.z);
}

fn sdf_sample_fine_corner(
  g: vec3u, brick_dims: vec3u, coarse_dims: vec3u,
  coarse_off: u32, table_off: u32, bricks_off: u32
) -> f32 {
  let cbi = g >> vec3u(3u);
  let cid = statU[SU_SDF_TABLE + table_off + cbi.x + brick_dims.x * (cbi.y + brick_dims.y * cbi.z)];
  if (cid != SDF_EMPTY_BRICK) {
    let l = g & vec3u(7u);
    return sdf_f32(bricks_off + (cid << 9u) + l.x + (l.y << 3u) + (l.z << 6u));
  }
  return sdf_sample_coarse_val(vec3f(g) * 0.5, coarse_dims, coarse_off);
}

fn sdf_sample_grid(id: u32, p: vec3f, dims: vec3u, cell: vec3f) -> SdfSample {
  let brick_dims = (dims + vec3u(7u)) >> vec3u(3u);
  let coarse_dims = (brick_dims << vec3u(2u)) + vec3u(1u);
  let coarse_off = sdf_coarse_off(id);
  let table_off = sdf_table_off(id);
  let bricks_off = coarse_off + coarse_dims.x * coarse_dims.y * coarse_dims.z;

  let b = min(vec3u(p), dims - vec3u(2u));
  let bi = b >> vec3u(3u);
  let brick_flat = bi.x + brick_dims.x * (bi.y + brick_dims.y * bi.z);
  let brick_id = statU[SU_SDF_TABLE + table_off + brick_flat];
  if (brick_id != SDF_EMPTY_BRICK) {
    let f = p - vec3f(b);
    let l = b & vec3u(7u);
    if (l.x < 7u && l.y < 7u && l.z < 7u) {
      let i = bricks_off + (brick_id << 9u) + l.x + (l.y << 3u) + (l.z << 6u);
      return sdf_trilinear(
        sdf_f32(i), sdf_f32(i + 1u), sdf_f32(i + 8u), sdf_f32(i + 9u),
        sdf_f32(i + 64u), sdf_f32(i + 65u), sdf_f32(i + 72u), sdf_f32(i + 73u),
        f, cell
      );
    }
    var d: array<f32, 8>;
    for (var k = 0u; k < 8u; k++) {
      let g = b + vec3u(k & 1u, (k >> 1u) & 1u, k >> 2u);
      d[k] = sdf_sample_fine_corner(g, brick_dims, coarse_dims, coarse_off, table_off, bricks_off);
    }
    return sdf_trilinear(d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], f, cell);
  }

  let cp = p * 0.5;
  let cb = min(vec3u(cp), coarse_dims - vec3u(2u));
  let cf = cp - vec3f(cb);
  let cy = coarse_dims.x;
  let cz = cy * coarse_dims.y;
  let ci = coarse_off + cb.x + cy * cb.y + cz * cb.z;
  return sdf_trilinear(
    sdf_f32(ci), sdf_f32(ci + 1u), sdf_f32(ci + cy), sdf_f32(ci + cy + 1u),
    sdf_f32(ci + cz), sdf_f32(ci + cz + 1u), sdf_f32(ci + cz + cy), sdf_f32(ci + cz + cy + 1u),
    cf, cell * 2.0
  );
}

// Trilinear signed distance and analytic gradient on the brick-sparse narrow-band grid.
// Active 8x8x8 bricks use fine resolution; empty bricks fall back smoothly to the dense 2x coarse grid.
fn sdf_sample(id: u32, point: vec3f) -> SdfSample {
  let cell = sdf_cell(id);
  let p = (point - sdf_origin(id)) / cell;
  let dims = sdf_dims(id);
  if (any(p < vec3f(0.0)) || any(p > vec3f(dims - vec3u(1u)))) {
    return SdfSample(1e30, vec3f(0.0, 0.0, 1.0), false);
  }
  return sdf_sample_grid(id, p, dims, cell);
}

// Clamped SDF evaluation: outside the grid box, returns distance to box + boundary SDF value.
// Clamps directly in grid space so float32 rounding at the upper face can never trigger an OOB miss.
// Returns vec4f(outward_grad, signed_distance).
fn sdf_sample_clamped(id: u32, point: vec3f) -> vec4f {
  let lower = sdf_origin(id);
  let cell = sdf_cell(id);
  let dims = sdf_dims(id);
  let upper = lower + vec3f(dims - vec3u(1u)) * cell;
  let clamped = clamp(point, lower, upper);
  let pg = clamp((clamped - lower) / cell, vec3f(0.0), vec3f(dims - vec3u(1u)));
  let s = sdf_sample_grid(id, pg, dims, cell);
  let outside = point - clamped;
  let away = length(outside);
  var dir = s.grad;
  if (away > 1e-12) { dir = outside / away; }
  return vec4f(dir, s.dist + away);
}

// Contact gradient: centred finite difference with half-cell step inside the grid box,
// avoiding piecewise-constant trilinear derivatives across curved surfaces.
fn sdf_grad(id: u32, point: vec3f) -> vec3f {
  let lower = sdf_origin(id);
  let cell = sdf_cell(id);
  let upper = lower + vec3f(sdf_dims(id) - vec3u(1u)) * cell;
  let outside = point - clamp(point, lower, upper);
  let away = length(outside);
  if (away > 1e-12) { return outside / away; }
  let hx = 0.5 * cell.x; let hy = 0.5 * cell.y; let hz = 0.5 * cell.z;
  let gx = (sdf_sample_clamped(id, point + vec3f(hx, 0.0, 0.0)).w - sdf_sample_clamped(id, point - vec3f(hx, 0.0, 0.0)).w) / (2.0 * hx);
  let gy = (sdf_sample_clamped(id, point + vec3f(0.0, hy, 0.0)).w - sdf_sample_clamped(id, point - vec3f(0.0, hy, 0.0)).w) / (2.0 * hy);
  let gz = (sdf_sample_clamped(id, point + vec3f(0.0, 0.0, hz)).w - sdf_sample_clamped(id, point - vec3f(0.0, 0.0, hz)).w) / (2.0 * hz);
  return vec3f(gx, gy, gz);
}

fn sdf_safe_unit_dir(dir: vec3f, fallback_pt: vec3f) -> vec3f {
  let dl = length(dir);
  if (dl > 1e-8 && dl < 1e15) { return dir / dl; }
  let fl = length(fallback_pt);
  if (fl > 1e-8 && fl < 1e15) { return fallback_pt / fl; }
  return vec3f(0.0, 0.0, 1.0);
}

fn sdf_ordered_score(val: f32) -> u32 {
  let bits = bitcast<u32>(val);
  return bits ^ select(0x80000000u, 0xffffffffu, (bits >> 31u) != 0u);
}

var<workgroup> wsdf_unif: u32;
fn sdf_unif_u32(lane: u32, v: u32) -> u32 {
  if (lane == 0u) { wsdf_unif = v; }
  return workgroupUniformLoad(&wsdf_unif);
}

fn sdf_reset_bins(lane: u32) {
  for (var i = lane; i < SDF_SLOTS; i += NLANE) {
    atomicStore(&sdf_bins[i], 0u);
    sdf_win_rank[i] = 0u;
    sdf_win_key[i] = 0xffffffffu;
  }
  workgroupBarrier();
}

// Deepest-slot tiering (steel-metal 73f3c42): inner candidates (gap < inner_thresh) outrank
// outer speculative candidates in both spatial and deepest slots.
fn sdf_offer_tiered(point: vec3f, normal: vec3f, gap: f32, local_id: u32, inner: bool, ref_center: vec3f) {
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
}

fn sdf_flush_block(first_id: u32, lane: u32) {
  workgroupBarrier();
  for (var k = lane; k < SDF_SLOTS; k += NLANE) {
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

struct SdfEdgeRes { gap: f32, point: vec3f, endpoint: u32, ends: vec2f };

// Brent's method along edge (v0, v1) in target SDF frame: symmetric golden pair + 3 Brent
// iterations + both endpoints (matches steel-metal MeshContacts.metal edge_search).
fn sdf_edge_search(v0: vec3f, v1: vec3f, midpoint: f32, target_sdf: u32, edge_prec: f32) -> SdfEdgeRes {
  let golden = 0.381966011;
  let edge = v1 - v0;
  let len2 = dot(edge, edge);
  let inv_len = select(1e12, inverseSqrt(len2), len2 > 0.0);
  let voxel_r = sdf_half_diag(target_sdf);
  let flr = 0.5 * min(edge_prec, voxel_r) * inv_len;
  var a = 0.0; var b = 1.0; var x = 0.5; var w = 0.5; var v = 0.5;
  var fx = midpoint; var fw = midpoint; var fv = midpoint;
  var d = 0.0; var e = 0.0;
  if (flr < 0.25) {
    let left = 0.5 - 0.5 * golden; let right = 0.5 + 0.5 * golden;
    let fl = sdf_sample_clamped(target_sdf, v0 + edge * left).w;
    let fr = sdf_sample_clamped(target_sdf, v0 + edge * right).w;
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
    let fu = sdf_sample_clamped(target_sdf, v0 + edge * u).w;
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
  let f0 = sdf_sample_clamped(target_sdf, v0).w;
  if (f0 < best_f) { best_t = 0.0; best_f = f0; endpoint = 1u; }
  let f1 = sdf_sample_clamped(target_sdf, v1).w;
  if (f1 < best_f) { best_t = 1.0; best_f = f1; endpoint = 2u; }
  return SdfEdgeRes(best_f, v0 + edge * best_t, endpoint, vec2f(f0, f1));
}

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
  let g = statF[SF_SHAPE + ps * 7u + 6u];
  let gt = u32(g.x);
  let rad = g.y;
  let half_h = select(0.0, g.z, gt == GT_CAPSULE);
  let rq = qmul(qconj(mq), pq);
  let rt = qinvrot(mq, pp - mp);
  let base = hash_u32(sa * 7919u + sb * 104729u);

  if (gt == GT_SPHERE || half_h < 1e-6) {
    let s = sdf_sample_clamped(sdf_id, rt);
    let phi = s.w - rad;
    if (phi > thresh) { return; }
    let gdir = sdf_safe_unit_dir(sdf_grad(sdf_id, rt), vec3f(0.0, 0.0, 1.0));
    let nw = qrot(mq, gdir);
    let cp = mp + qrot(mq, rt - gdir * (rad + 0.5 * phi));
    emit(sa, sb, cp, select(nw, -nw, flip), phi, hash_u32(base ^ 0x1337u));
    return;
  }

  // Capsule segment against SDF via Brent search + tied endpoints.
  let axis = qrot(rq, vec3f(0.0, 0.0, half_h));
  let e0 = rt - axis; let e1 = rt + axis;
  let mid = sdf_sample_clamped(sdf_id, rt).w;
  if (mid > half_h + rad + thresh) { return; }
  let prec = statF[SF_SHAPE + sa * 7u].w + statF[SF_SHAPE + sb * 7u].w;
  let res = sdf_edge_search(e0, e1, mid, sdf_id, prec);
  let voxel_r = sdf_half_diag(sdf_id);
  let tie = max(0.5 * min(prec, voxel_r), 2e-5 * half_h);

  // Emit winning point
  if (res.gap - rad <= thresh) {
    let gdir = sdf_safe_unit_dir(sdf_grad(sdf_id, res.point), vec3f(0.0, 0.0, 1.0));
    let phi = res.gap - rad;
    let nw = qrot(mq, gdir);
    let cp = mp + qrot(mq, res.point - gdir * (rad + 0.5 * phi));
    emit(sa, sb, cp, select(nw, -nw, flip), phi, hash_u32(base ^ (res.endpoint * 977u + 19u)));
  }
  // Emit tied capsule endpoints so a horizontal capsule keeps both ends.
  for (var ep = 1u; ep <= 2u; ep++) {
    if (ep == res.endpoint) { continue; }
    let d_ep = select(res.ends.y, res.ends.x, ep == 1u);
    if (d_ep - rad > thresh || d_ep > res.gap + tie) { continue; }
    let pt = select(e1, e0, ep == 1u);
    let gdir = sdf_safe_unit_dir(sdf_grad(sdf_id, pt), vec3f(0.0, 0.0, 1.0));
    let phi = d_ep - rad;
    let nw = qrot(mq, gdir);
    let cp = mp + qrot(mq, pt - gdir * (rad + 0.5 * phi));
    emit(sa, sb, cp, select(nw, -nw, flip), phi, hash_u32(base ^ (ep * 977u + 19u)));
  }
}

struct SdfContactPt { valid: bool, p: vec3f, n: vec3f, phi: f32 };

fn sdf_eval_edge_part(
  src_sdf: u32, dst_sdf: u32,
  sp: vec3f, sq: vec4f, dp: vec3f, dq: vec4f,
  edge_idx: u32, part: u32, thresh: f32, prec: f32, side: u32
) -> SdfContactPt {
  let eo = SF_SDF_EDGES + (sdf_edge_off(src_sdf) + edge_idx) * 2u;
  let r0 = statF[eo]; let r1 = statF[eo + 1u];
  let owned = u32(r0.w);
  if (part > 0u && (owned & part) == 0u) { return SdfContactPt(false, vec3f(0.0), vec3f(0.0, 0.0, 1.0), 1e30); }
  let inv_dq = qconj(dq);
  let rot = qmul(inv_dq, sq);
  let off = qinvrot(dq, sp - dp);
  let v0 = off + qrot(rot, r0.xyz);
  let v1 = off + qrot(rot, r1.xyz);
  let mid_pt = 0.5 * (v0 + v1);
  let mid = sdf_sample_clamped(dst_sdf, mid_pt).w;
  let half_len = 0.5 * length(v1 - v0);
  if (!(mid <= half_len + thresh)) { return SdfContactPt(false, vec3f(0.0), vec3f(0.0, 0.0, 1.0), 1e30); }
  let res = sdf_edge_search(v0, v1, mid, dst_sdf, prec);
  let voxel_r = sdf_half_diag(dst_sdf);
  let tie = max(0.5 * min(prec, voxel_r), 2e-5 * half_len);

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
  let dir = sdf_safe_unit_dir(sdf_grad(dst_sdf, local), local);
  let outward = qrot(dq, dir);
  let wpt = dp + qrot(dq, local);
  let cp = wpt - (0.5 * gap) * outward;
  // Normal from A to B: when side == 0 (A's edge in B's SDF), outward points B->A, so normal A->B is -outward.
  let nab = select(-outward, outward, side == 1u);
  return SdfContactPt(true, cp, nab, gap);
}

// Mesh SDF vs Mesh SDF: feature edges of each mesh against the other's brick-sparse SDF,
// with Brent edge search, tied edge corners (857e2bc), and deepest-slot tiering (73f3c42).
fn sdf_vs_sdf(sa: u32, sb: u32, pa: vec3f, qa: vec4f, pb: vec3f, qb: vec4f, thresh: f32, lane: u32) {
  let sdf_a = u32(statF[SF_SHAPE + sa * 7u].y);
  let sdf_b = u32(statF[SF_SHAPE + sb * 7u].y);
  let prec = statF[SF_SHAPE + sa * 7u].w + statF[SF_SHAPE + sb * 7u].w;
  sdf_reset_bins(lane);

  let edges_per_block = SDF_BLOCK / 4u;
  for (var side = 0u; side < 2u; side++) {
    let src_sdf = select(sdf_a, sdf_b, side == 1u);
    let dst_sdf = select(sdf_b, sdf_a, side == 1u);
    let sp = select(pa, pb, side == 1u); let sq = select(qa, qb, side == 1u);
    let dp = select(pb, pa, side == 1u); let dq = select(qb, qa, side == 1u);
    let ec = sdf_unif_u32(lane, min(sdf_edge_count(src_sdf), 0x03ffffffu));
    let edge_off = sdf_edge_off(src_sdf);
    let voxel_r = sdf_half_diag(dst_sdf);
    let inner_cut = prec + min(voxel_r, max(thresh - prec, 0.0));
    let inv_dq = qconj(dq);
    let rot = qmul(inv_dq, sq);
    let off = qinvrot(dq, sp - dp);
    let dst_ext = sdf_half_ext(dst_sdf) + vec3f(thresh);

    for (var first = 0u; first < ec; first += edges_per_block) {
      let end = min(ec, first + edges_per_block);
      for (var ei = first + lane; ei < end; ei += NLANE) {
        let eo = SF_SDF_EDGES + (edge_off + ei) * 2u;
        let r0 = statF[eo]; let r1 = statF[eo + 1u];
        let owned = u32(r0.w);
        let v0 = off + qrot(rot, r0.xyz);
        let v1 = off + qrot(rot, r1.xyz);
        let emin = min(v0, v1);
        let emax = max(v0, v1);
        if (any(emax < -dst_ext) || any(emin > dst_ext)) { continue; }
        let mid = sdf_sample_clamped(dst_sdf, 0.5 * (v0 + v1)).w;
        let half_len = 0.5 * length(v1 - v0);
        if (!(mid <= half_len + thresh)) { continue; }
        let res = sdf_edge_search(v0, v1, mid, dst_sdf, prec);
        let tie = max(0.5 * min(prec, voxel_r), 2e-5 * half_len);
        let local_base = (ei - first) << 2u;

        // Winner part
        if ((res.endpoint == 0u || (owned & res.endpoint) != 0u) && res.gap <= thresh) {
          let dir = sdf_safe_unit_dir(sdf_grad(dst_sdf, res.point), res.point);
          let outward = qrot(dq, dir);
          let cp = dp + qrot(dq, res.point) - (0.5 * res.gap) * outward;
          let nab = select(-outward, outward, side == 1u);
          sdf_offer_tiered(cp, nab, res.gap, local_base | res.endpoint, res.gap < inner_cut, pa);
        }
        // Tied owned endpoints (857e2bc)
        for (var part = 1u; part <= 2u; part++) {
          if (part == res.endpoint || (owned & part) == 0u) { continue; }
          let ep_d = select(res.ends.y, res.ends.x, part == 1u);
          if (!(ep_d <= res.gap + tie) || !(ep_d <= thresh)) { continue; }
          let corner = select(v1, v0, part == 1u);
          let dir = sdf_safe_unit_dir(sdf_grad(dst_sdf, corner), corner);
          let outward = qrot(dq, dir);
          let cp = dp + qrot(dq, corner) - (0.5 * ep_d) * outward;
          let nab = select(-outward, outward, side == 1u);
          sdf_offer_tiered(cp, nab, ep_d, local_base | part, ep_d < inner_cut, pa);
        }
      }
      sdf_flush_block((side << 28u) | (first << 2u), lane);
    }
  }

  if (lane == 0u) {
    let base_key = hash_u32(sa * 7919u + sb * 104729u);
    var emitted = 0u;
    var emitted_keys: array<u32, 64>;
    // Pass 1: deepest slot (bin * 5 + 4) of each normal bin first so all 20 directions are represented.
    // Pass 2: spatial corners (bin * 5 + 0..3) up to SDF_MAX_EMIT.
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
          let src_sdf = select(sdf_a, sdf_b, side == 1u);
          let dst_sdf = select(sdf_b, sdf_a, side == 1u);
          let sp = select(pa, pb, side == 1u); let sq = select(qa, qb, side == 1u);
          let dp = select(pb, pa, side == 1u); let dq = select(qb, qa, side == 1u);
          let c = sdf_eval_edge_part(src_sdf, dst_sdf, sp, sq, dp, dq, ei, part, thresh, prec, side);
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

  // Mesh vs Plane: owned mesh edge vertices against plane.
  if (uniform_bool(lane, ogt == GT_PLANE)) {
    sdf_reset_bins(lane);
    let pn = qrot(oq, vec3f(0.0, 0.0, 1.0));
    let nab = select(-pn, pn, flip);
    let ec = sdf_unif_u32(lane, min(sdf_edge_count(sdf_id), 0x03ffffffu));
    let edges_per_block = SDF_BLOCK / 2u;
    for (var first = 0u; first < ec; first += edges_per_block) {
      let end = min(ec, first + edges_per_block);
      for (var ei = first + lane; ei < end; ei += NLANE) {
        let eo = SF_SDF_EDGES + (sdf_edge_off(sdf_id) + ei) * 2u;
        let r0 = statF[eo]; let r1 = statF[eo + 1u];
        let owned = u32(r0.w);
        for (var ep = 0u; ep < 2u; ep++) {
          if ((owned & (1u << ep)) == 0u) { continue; }
          let lv = select(r1.xyz, r0.xyz, ep == 0u);
          let wp = mp + qrot(mq, lv);
          let gap = dot(wp - op, pn);
          if (gap <= thresh) {
            let cp = wp - (0.5 * gap) * pn;
            sdf_offer_tiered(cp, nab, gap, ((ei - first) << 1u) | ep, gap < inner_cut, mp);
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
            let eo = SF_SDF_EDGES + (sdf_edge_off(sdf_id) + ei) * 2u;
            let lv = select(statF[eo + 1u].xyz, statF[eo].xyz, ep == 0u);
            let wp = mp + qrot(mq, lv);
            let gap = dot(wp - op, pn);
            if (gap <= thresh) {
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

  // Mesh vs Convex (Box, Cylinder, Convex Hull):
  // Evaluate convex hull vertices against the mesh SDF in parallel across lanes,
  // using tiered normal-binned reduction.
  sdf_reset_bins(lane);
  let oh = u32(statF[SF_SHAPE + os * 7u].y);
  let nv = sdf_unif_u32(lane, hnv(oh));
  let inv_mq = qconj(mq);
  let rot = qmul(inv_mq, oq);
  let off = qinvrot(mq, op - mp);

  for (var first = 0u; first < nv; first += SDF_BLOCK) {
    let end = min(nv, first + SDF_BLOCK);
    for (var vi = first + lane; vi < end; vi += NLANE) {
      let lv = off + qrot(rot, hv(oh, vi));
      let s = sdf_sample_clamped(sdf_id, lv);
      if (s.w > thresh) { continue; }
      let dir = sdf_safe_unit_dir(sdf_grad(sdf_id, lv), vec3f(0.0, 0.0, 1.0));
      let outward = qrot(mq, dir);
      let cp = mp + qrot(mq, lv) - (0.5 * s.w) * outward;
      let nab = select(outward, -outward, flip);
      sdf_offer_tiered(cp, nab, s.w, vi - first, s.w < inner_cut, mp);
    }
    sdf_flush_block(first, lane);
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
          let vi = sdf_win_key[s];
          if (vi == 0xffffffffu) { continue; }
          var dup = false;
          for (var e = 0u; e < emitted; e++) { if (emitted_keys[e] == vi) { dup = true; break; } }
          if (dup) { continue; }
          let lv = off + qrot(rot, hv(oh, vi));
          let sm = sdf_sample_clamped(sdf_id, lv);
          if (sm.w > thresh) { continue; }
          let dir = sdf_safe_unit_dir(sdf_grad(sdf_id, lv), vec3f(0.0, 0.0, 1.0));
          let outward = qrot(mq, dir);
          let cp = mp + qrot(mq, lv) - (0.5 * sm.w) * outward;
          let nab = select(outward, -outward, flip);
          emit(sa, sb, cp, nab, sm.w, hash_u32(base_key ^ (vi * 131u + 0x41u)));
          emitted_keys[emitted] = vi;
          emitted++;
        }
      }
    }
  }
}
`;
}
