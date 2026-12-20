// WGSL compute shaders for the Direct Supernodal Loop-Closure Solver & Closed-Loop Sleeping.
// Ported from steel-metal commits b72610b, 4de17c4, c5c4e21, 0d77c88, and 19991a6.

import { HEADER, BODY } from './common.js';
import { ART } from '../artwgsl.js';

export const CLOSURE_USES = ['statF', 'statU', 'poses', 'vel', 'sched', 'art'];

const CLOSURE_DEFAULTS = {
  NCLOS: 0,
  NCLOS_ROWS: 0,
  NCLOS_BLOCKS: 0,
  MAX_BLOCK_ROWS: 1,
  CLOS_SMALL_MAX: 8,
  CLOS_WARM: 0,
  F_CLOS_RANK_FLOOR: 1e-4,
  F_CLOS_CFM: 1e-6,
  F_CLOS_PIVOT_SHIFT: 1e-3,
  F_CLOS_PHI_MAX: 0.5,
  F_CLOS_ROW_REL_TOL: 1e-4,
  SF_CLOS: 0,
  SU_CLOS: 0,
  SU_CBLK: 0,
  SU_CORD: 0,
  A_CLOS_J: 0,
  A_CLOS_Y: 0,
  A_CLOS_RHS: 0,
  A_CLOS_LAM: 0,
  A_CLOS_VLAM: 0,
  A_CLOS_G: 0,
  A_CLOS_BASIS: 0,
  A_CLOS_WARM: 0,
  A_CLOS_SKIP: 0,
  A_CLOS_FACTORED: 0,
};

function mergeClosureC(C) {
  const out = { ...CLOSURE_DEFAULTS, ...C };
  if (out.MAX_BLOCK_ROWS < 1) out.MAX_BLOCK_ROWS = 1;
  if (out.CLOS_SMALL_MAX < 1) out.CLOS_SMALL_MAX = 1;
  return out;
}

// Reusable WGSL helper functions for closure row construction, sleep misalignment veto,
// Schur complement assembly, hybrid rank-floored Cholesky factorization, and warm-start transport.
export const CLOSURE_HELPERS = /* wgsl */ `
const CLOS_WG: u32 = 128u;
const CLOS_SPHERICAL: u32 = 0u;
const CLOS_REVOLUTE: u32 = 1u;
const CLOS_FIXED: u32 = 2u;
const CLOS_DISTANCE: u32 = 3u;
const CLOS_MIMIC: u32 = 4u;

const CLOS_G_STRIDE: u32 = MAX_BLOCK_ROWS * MAX_BLOCK_ROWS;
const CLOS_TRI_STRIDE: u32 = (MAX_BLOCK_ROWS * (MAX_BLOCK_ROWS + 1u)) / 2u;
const CLOS_SMALL_MAT: u32 = CLOS_SMALL_MAX * CLOS_SMALL_MAX;

var<workgroup> wClosUnif: u32;
fn clos_uniform_atomic_load(tid: u32, p: ptr<workgroup, atomic<u32>>) -> u32 {
  workgroupBarrier();
  if (tid == 0u) { wClosUnif = atomicLoad(p); }
  return workgroupUniformLoad(&wClosUnif);
}

fn clos_meta(c: u32) -> vec4f { return statF[SF_CLOS + c * 6u]; }
fn clos_rA(c: u32) -> vec4f { return statF[SF_CLOS + c * 6u + 1u]; }
fn clos_rB(c: u32) -> vec4f { return statF[SF_CLOS + c * 6u + 2u]; }
fn clos_axisA(c: u32) -> vec4f { return statF[SF_CLOS + c * 6u + 3u]; }
fn clos_axisB(c: u32) -> vec4f { return statF[SF_CLOS + c * 6u + 4u]; }
fn clos_target(c: u32) -> vec4f { return statF[SF_CLOS + c * 6u + 5u]; }

// [blockId, rowOffsetInBlock, rowCount, globalRowStart]
fn clos_info(c: u32) -> vec4u {
  let o = SU_CLOS + c * 4u;
  return vec4u(statU[o], statU[o + 1u], statU[o + 2u], statU[o + 3u]);
}

// [artId, closureStart, closureCount, rowStart, rowCount, dofStart, dofCount, useWorkgroupSRAM]
struct ClosBlock {
  art_id: u32,
  clos_start: u32,
  clos_count: u32,
  row_start: u32,
  row_count: u32,
  dof_start: u32,
  dof_count: u32,
  use_sram: u32,
};

fn cblk_info(blk: u32) -> ClosBlock {
  let o = SU_CBLK + blk * 8u;
  return ClosBlock(
    statU[o], statU[o + 1u], statU[o + 2u], statU[o + 3u],
    statU[o + 4u], statU[o + 5u], statU[o + 6u], statU[o + 7u],
  );
}

// Two-part redundant-row norm floor (steel-metal b72610b):
// zeroes float32 roundoff in planar/redundant directions regardless of orientation.
fn clos_row_norm_valid(norm_sq: f32, gmax: f32) -> bool {
  return norm_sq > 1e-8 && norm_sq > F_CLOS_ROW_REL_TOL * F_CLOS_ROW_REL_TOL * gmax;
}

// Finite error clamping (CONNECT_PHI_MAX = 0.5, passing non-finite through unchanged).
fn clos_clamp_phi(phi: f32) -> f32 {
  if (phi != phi) { return phi; }
  return clamp(phi, -F_CLOS_PHI_MAX, F_CLOS_PHI_MAX);
}

// Closed-loop sleeping P2 (0d77c88): an endpoint is at rest if it is the world,
// already asleep, or a stationary fixed/prescribed boundary with zero generalized velocity.
fn clos_endpoint_at_rest(art_id: i32, fixed_boundary: bool) -> bool {
  if (art_id < 0) { return true; }
  if (node_asleep(i32(NB) + art_id)) { return true; }
  if (!fixed_boundary) { return false; }
  let ai = art_info(u32(art_id));
  for (var d = ai.z; d < ai.z + ai.w; d++) {
    if (art[A_QD + d] != 0.0) { return false; }
  }
  return true;
}

// Closed-loop sleeping P1 (0d77c88): veto sleep when an active closure has nonzero target
// velocity, anchor gap > max(1e-4, F_SLEEP_LIN * dt), or orientation error > max(1e-3, F_SLEEP_ANG * dt).
fn clos_check_misaligned(c: u32) -> bool {
  let m = clos_meta(c);
  let rA4 = clos_rA(c);
  let rB4 = clos_rB(c);
  let axA4 = clos_axisA(c);
  let axB4 = clos_axisB(c);
  let tgt4 = clos_target(c);
  let flags = u32(tgt4.w);
  if ((flags & 3u) != 0u) { return false; } // disabled or broken

  if (tgt4.x != 0.0 || tgt4.y != 0.0 || tgt4.z != 0.0) { return true; }

  let kind = u32(rA4.w);
  if (kind == CLOS_MIMIC) { return false; }

  let pl = i32(m.x);
  let cl = i32(m.y);
  var pA = rA4.xyz;
  var qA = vec4f(0.0, 0.0, 0.0, 1.0);
  if (pl >= 0) {
    qA = link_rot(u32(pl));
    pA = ld3(lo(u32(pl)) + L_POS) + qrot(qA, rA4.xyz);
  }
  var pB = rB4.xyz;
  var qB = vec4f(0.0, 0.0, 0.0, 1.0);
  if (cl >= 0) {
    qB = link_rot(u32(cl));
    pB = ld3(lo(u32(cl)) + L_POS) + qrot(qB, rB4.xyz);
  }

  let pos_tol = max(1e-4, F_SLEEP_LIN * P.dt);
  let pos_tol_sq = pos_tol * pos_tol;
  let ang_tol = max(1e-3, F_SLEEP_ANG * P.dt);
  let ang_tol_sq = ang_tol * ang_tol;

  let dP = pB - pA;
  if (kind == CLOS_DISTANCE) {
    let err = abs(length(dP) - rB4.w);
    return err > pos_tol;
  }
  if (dot(dP, dP) > pos_tol_sq) { return true; }

  if (kind == CLOS_FIXED) {
    let qErr = qmul(qB, qconj(qmul(qA, axB4)));
    return 4.0 * dot(qErr.xyz, qErr.xyz) > ang_tol_sq;
  }
  if (kind == CLOS_REVOLUTE) {
    let axisA = qrot(qA, axA4.xyz);
    let axisB = qrot(qB, axB4.xyz);
    let cAxis = cross(axisA, axisB);
    return dot(axisA, axisB) < 0.0 || dot(cAxis, cAxis) > ang_tol_sq;
  }
  return false;
}

// Store normalized physical-coordinate warm-start load: E^T * diag(scale) * lambda / dt (19991a6).
fn clos_store_warm_load(c: u32, n: u32, g_row0: u32) {
  if (CLOS_WARM == 0u || P.dt <= 0.0) { return; }
  let inv_dt = 1.0 / P.dt;
  let bbase = A_CLOS_BASIS + c * 24u;
  let wbase = A_CLOS_WARM + c * 6u;
  var lin_load = vec3f(0.0);
  var ang_load = vec3f(0.0);
  for (var r = 0u; r < min(n, 3u); r++) {
    let bo = bbase + r * 4u;
    let dir = vec3f(art[bo], art[bo + 1u], art[bo + 2u]);
    let sc = art[bo + 3u];
    lin_load += dir * (art[A_CLOS_LAM + g_row0 + r] * sc * inv_dt);
  }
  for (var r = 3u; r < min(n, 6u); r++) {
    let bo = bbase + r * 4u;
    let dir = vec3f(art[bo], art[bo + 1u], art[bo + 2u]);
    let sc = art[bo + 3u];
    ang_load += dir * (art[A_CLOS_LAM + g_row0 + r] * sc * inv_dt);
  }
  art[wbase + 0u] = lin_load.x; art[wbase + 1u] = lin_load.y; art[wbase + 2u] = lin_load.z;
  art[wbase + 3u] = ang_load.x; art[wbase + 4u] = ang_load.y; art[wbase + 5u] = ang_load.z;
}

// Project stored physical-coordinate warm-start load into the current row basis (19991a6).
fn clos_seed_warm_load(c: u32, n: u32, g_row0: u32) {
  if (CLOS_WARM == 0u || P.warm_scale <= 0.0) { return; }
  let bbase = A_CLOS_BASIS + c * 24u;
  let wbase = A_CLOS_WARM + c * 6u;
  let lin_load = vec3f(art[wbase + 0u], art[wbase + 1u], art[wbase + 2u]) * (P.dt * P.warm_scale);
  let ang_load = vec3f(art[wbase + 3u], art[wbase + 4u], art[wbase + 5u]) * (P.dt * P.warm_scale);
  for (var r = 0u; r < min(n, 6u); r++) {
    let bo = bbase + r * 4u;
    let dir = vec3f(art[bo], art[bo + 1u], art[bo + 2u]);
    let sc = art[bo + 3u];
    let load = select(ang_load, lin_load, r < 3u);
    art[A_CLOS_LAM + g_row0 + r] = select(0.0, dot(dir, load) / sc, sc > 1e-12);
  }
}

// Build Jacobian J, response Y = M^-1 J^T, RHS, basis, and warm-start seed for closure c.
fn clos_build_one(c: u32) {
  let m = clos_meta(c);
  let rA4 = clos_rA(c);
  let rB4 = clos_rB(c);
  let axA4 = clos_axisA(c);
  let axB4 = clos_axisB(c);
  let tgt4 = clos_target(c);
  let ci = clos_info(c);
  let flags = u32(tgt4.w);

  let artA = i32(m.z);
  let artB = i32(m.w);
  let art_id = u32(select(artA, artB, artB >= 0));
  let ai = art_info(art_id);
  let n_rows = ci.z;
  let g_row0 = ci.w;

  // Closed-loop sleeping check (0d77c88): veto sleep on misalignment; skip rows if both endpoints at rest.
  if (SLEEP == 1u) {
    let misaligned = clos_check_misaligned(c);
    if (misaligned) {
      if (artA >= 0) {
        let na = NB + u32(artA);
        atomicOr(&sched[S_UFF + na], 2u);
        art[A_SLP + na * 4u] = 0.0;
        art[A_SLP + na * 4u + 1u] = 0.0;
      }
      if (artB >= 0) {
        let nb = NB + u32(artB);
        atomicOr(&sched[S_UFF + nb], 2u);
        art[A_SLP + nb * 4u] = 0.0;
        art[A_SLP + nb * 4u + 1u] = 0.0;
      }
    }
    let at_rest = !misaligned &&
                  clos_endpoint_at_rest(artA, (flags & 4u) != 0u) &&
                  clos_endpoint_at_rest(artB, (flags & 8u) != 0u);
    if (at_rest || (flags & 3u) != 0u) {
      art[A_CLOS_SKIP + c] = 1.0;
      art[A_CLOS_FACTORED + c] = 0.0;
      for (var r = 0u; r < n_rows; r++) {
        let gr = g_row0 + r;
        art[A_CLOS_RHS + gr] = 0.0;
        for (var k = 0u; k < ai.w; k++) {
          art[A_CLOS_J + gr * NDA + k] = 0.0;
          art[A_CLOS_Y + gr * NDA + k] = 0.0;
        }
      }
      return;
    }
  } else if ((flags & 3u) != 0u) {
    art[A_CLOS_SKIP + c] = 1.0;
    art[A_CLOS_FACTORED + c] = 0.0;
    return;
  }

  art[A_CLOS_SKIP + c] = 0.0;
  let kind = u32(rA4.w);
  let pl = i32(m.x);
  let cl = i32(m.y);
  let bbase = A_CLOS_BASIS + c * 24u;

  if (kind == CLOS_MIMIC) {
    // Mimic row: qd_follower - c1 * qd_leader = 0.
    var tau: array<f32, NDA>;
    var y: array<f32, NDA>;
    for (var k = 0u; k < NDA; k++) { tau[k] = 0.0; }
    let fd = u32(m.x);
    let ld = u32(m.y);
    let c0 = rB4.w;
    let c1 = axB4.w;
    if (fd < ai.w) { tau[fd] = 1.0; }
    if (ld < ai.w) { tau[ld] -= c1; }
    art_solve_gen(art_id, &tau, &y);
    let gr = g_row0;
    for (var k = 0u; k < ai.w; k++) {
      art[A_CLOS_J + gr * NDA + k] = tau[k];
      art[A_CLOS_Y + gr * NDA + k] = y[k];
    }
    let phi = clos_clamp_phi(art[A_Q + ai.z + fd] - c1 * art[A_Q + ai.z + ld] - c0);
    art[A_CLOS_RHS + gr] = P.beta * phi / P.dt;
    art[bbase + 0u] = 1.0; art[bbase + 1u] = 0.0; art[bbase + 2u] = 0.0; art[bbase + 3u] = 1.0;
    return;
  }

  // Root-relative world anchor positions (eliminates float32 world-offset cancellation, b72610b).
  let root_pos = ld3(lo(ai.x) + L_POS);
  var pA_rel = rA4.xyz - root_pos;
  var qA = vec4f(0.0, 0.0, 0.0, 1.0);
  if (pl >= 0) {
    qA = link_rot(u32(pl));
    pA_rel = (ld3(lo(u32(pl)) + L_POS) - root_pos) + qrot(qA, rA4.xyz);
  }
  var pB_rel = rB4.xyz - root_pos;
  var qB = vec4f(0.0, 0.0, 0.0, 1.0);
  if (cl >= 0) {
    qB = link_rot(u32(cl));
    pB_rel = (ld3(lo(u32(cl)) + L_POS) - root_pos) + qrot(qB, rB4.xyz);
  }
  let pm = root_pos + 0.5 * (pA_rel + pB_rel);
  let gap = pB_rel - pA_rel;

  if (kind == CLOS_DISTANCE) {
    let dist = length(gap);
    let dir = select(vec3f(1.0, 0.0, 0.0), gap / dist, dist > 1e-8);
    var Jd: array<f32, JDIM>;
    for (var k = 0u; k < JDIM; k++) { Jd[k] = 0.0; }
    if (cl >= 0) { add_gen_jac(u32(cl), pm, 1.0, dir, vec3f(0.0), vec3f(0.0), ai.z, &Jd); }
    if (pl >= 0) { add_gen_jac(u32(pl), pm, -1.0, dir, vec3f(0.0), vec3f(0.0), ai.z, &Jd); }
    var tau: array<f32, NDA>;
    var y: array<f32, NDA>;
    var nsq = 0.0;
    for (var k = 0u; k < ai.w; k++) { tau[k] = Jd[k]; nsq += tau[k] * tau[k]; }
    let valid = clos_row_norm_valid(nsq, nsq);
    let sc = select(0.0, 1.0 / sqrt(nsq), valid);
    for (var k = 0u; k < ai.w; k++) { tau[k] *= sc; }
    art_solve_gen(art_id, &tau, &y);
    let gr = g_row0;
    for (var k = 0u; k < ai.w; k++) {
      art[A_CLOS_J + gr * NDA + k] = tau[k];
      art[A_CLOS_Y + gr * NDA + k] = y[k];
    }
    let phi = clos_clamp_phi((dist - rB4.w) * sc);
    art[A_CLOS_RHS + gr] = P.beta * phi / P.dt - dot(dir, tgt4.xyz) * sc;
    art[bbase + 0u] = dir.x; art[bbase + 1u] = dir.y; art[bbase + 2u] = dir.z; art[bbase + 3u] = sc;
    return;
  }

  // Positional group (rows 0..2): spherical, revolute, fixed.
  let ex = vec3f(1.0, 0.0, 0.0);
  let ey = vec3f(0.0, 1.0, 0.0);
  let ez = vec3f(0.0, 0.0, 1.0);
  var Jp: array<f32, JDIM>;
  for (var k = 0u; k < JDIM; k++) { Jp[k] = 0.0; }
  if (cl >= 0) { add_gen_jac(u32(cl), pm, 1.0, ex, ey, ez, ai.z, &Jp); }
  if (pl >= 0) { add_gen_jac(u32(pl), pm, -1.0, ex, ey, ez, ai.z, &Jp); }

  var gmax_p = 0.0;
  var nsq_p: array<f32, 3>;
  for (var r = 0u; r < 3u; r++) {
    var s = 0.0;
    for (var k = 0u; k < ai.w; k++) {
      let v = Jp[r * NDA + k];
      s += v * v;
    }
    nsq_p[r] = s;
    gmax_p = max(gmax_p, s);
  }

  let dirs_p = array<vec3f, 3>(ex, ey, ez);
  let gap_arr = array<f32, 3>(gap.x, gap.y, gap.z);
  let tgt_arr = array<f32, 3>(tgt4.x, tgt4.y, tgt4.z);
  for (var r = 0u; r < 3u; r++) {
    let valid = clos_row_norm_valid(nsq_p[r], gmax_p);
    let sc = select(0.0, 1.0 / sqrt(nsq_p[r]), valid);
    var tau: array<f32, NDA>;
    var y: array<f32, NDA>;
    for (var k = 0u; k < NDA; k++) { tau[k] = 0.0; }
    for (var k = 0u; k < ai.w; k++) { tau[k] = Jp[r * NDA + k] * sc; }
    art_solve_gen(art_id, &tau, &y);
    let gr = g_row0 + r;
    for (var k = 0u; k < ai.w; k++) {
      art[A_CLOS_J + gr * NDA + k] = tau[k];
      art[A_CLOS_Y + gr * NDA + k] = y[k];
    }
    let phi = clos_clamp_phi(gap_arr[r] * sc);
    art[A_CLOS_RHS + gr] = P.beta * phi / P.dt - tgt_arr[r] * sc;
    let bo = bbase + r * 4u;
    art[bo + 0u] = dirs_p[r].x; art[bo + 1u] = dirs_p[r].y; art[bo + 2u] = dirs_p[r].z; art[bo + 3u] = sc;
  }

  // Angular group: revolute (2 rows: 3..4) or fixed/weld (3 rows: 3..5).
  if (kind == CLOS_REVOLUTE) {
    let ap = qrot(qA, axA4.xyz);
    let ac = qrot(qB, axB4.xyz);
    var e1 = cross(ap, vec3f(1.0, 0.0, 0.0));
    if (dot(e1, e1) < 1e-6) { e1 = cross(ap, vec3f(0.0, 1.0, 0.0)); }
    e1 = normalize(e1);
    let e2 = cross(ap, e1);
    var Ja: array<f32, JDIM>;
    for (var k = 0u; k < JDIM; k++) { Ja[k] = 0.0; }
    if (cl >= 0) { add_gen_ang(u32(cl), 1.0, e1, e2, ai.z, &Ja); }
    if (pl >= 0) { add_gen_ang(u32(pl), -1.0, e1, e2, ai.z, &Ja); }
    let err_vec = cross(ap, ac);
    let err_a = array<f32, 2>(dot(e1, err_vec), dot(e2, err_vec));
    let dirs_a = array<vec3f, 2>(e1, e2);
    var gmax_a = 0.0;
    var nsq_a: array<f32, 2>;
    for (var r = 0u; r < 2u; r++) {
      var s = 0.0;
      for (var k = 0u; k < ai.w; k++) { let v = Ja[r * NDA + k]; s += v * v; }
      nsq_a[r] = s;
      gmax_a = max(gmax_a, s);
    }
    for (var r = 0u; r < 2u; r++) {
      let valid = clos_row_norm_valid(nsq_a[r], gmax_a);
      let sc = select(0.0, 1.0 / sqrt(nsq_a[r]), valid);
      var tau: array<f32, NDA>;
      var y: array<f32, NDA>;
      for (var k = 0u; k < NDA; k++) { tau[k] = 0.0; }
      for (var k = 0u; k < ai.w; k++) { tau[k] = Ja[r * NDA + k] * sc; }
      art_solve_gen(art_id, &tau, &y);
      let gr = g_row0 + 3u + r;
      for (var k = 0u; k < ai.w; k++) {
        art[A_CLOS_J + gr * NDA + k] = tau[k];
        art[A_CLOS_Y + gr * NDA + k] = y[k];
      }
      let phi = clos_clamp_phi(err_a[r] * sc);
      art[A_CLOS_RHS + gr] = P.beta * phi / P.dt;
      let bo = bbase + (3u + r) * 4u;
      art[bo + 0u] = dirs_a[r].x; art[bo + 1u] = dirs_a[r].y; art[bo + 2u] = dirs_a[r].z; art[bo + 3u] = sc;
    }
  } else if (kind == CLOS_FIXED) {
    var Ja: array<f32, JDIM>;
    for (var k = 0u; k < JDIM; k++) { Ja[k] = 0.0; }
    if (cl >= 0) {
      add_gen_ang(u32(cl), 1.0, ex, ey, ai.z, &Ja);
      var l = cl;
      loop {
        if (l < 0) { break; }
        let ku = u32(l);
        for (var rr = 0u; rr < link_ndof(ku); rr++) {
          let idx = link_dof(ku) + rr - ai.z;
          Ja[2u * NDA + idx] += dot(ez, ldS(ku, rr).a);
        }
        l = link_parent(ku);
      }
    }
    if (pl >= 0) {
      add_gen_ang(u32(pl), -1.0, ex, ey, ai.z, &Ja);
      var l = pl;
      loop {
        if (l < 0) { break; }
        let ku = u32(l);
        for (var rr = 0u; rr < link_ndof(ku); rr++) {
          let idx = link_dof(ku) + rr - ai.z;
          Ja[2u * NDA + idx] -= dot(ez, ldS(ku, rr).a);
        }
        l = link_parent(ku);
      }
    }
    let qErr = qmul(qB, qconj(qmul(qA, axB4)));
    let sgn = select(-1.0, 1.0, qErr.w >= 0.0);
    let ang_err = 2.0 * sgn * qErr.xyz;
    let err_f = array<f32, 3>(ang_err.x, ang_err.y, ang_err.z);
    var gmax_f = 0.0;
    var nsq_f: array<f32, 3>;
    for (var r = 0u; r < 3u; r++) {
      var s = 0.0;
      for (var k = 0u; k < ai.w; k++) { let v = Ja[r * NDA + k]; s += v * v; }
      nsq_f[r] = s;
      gmax_f = max(gmax_f, s);
    }
    for (var r = 0u; r < 3u; r++) {
      let valid = clos_row_norm_valid(nsq_f[r], gmax_f);
      let sc = select(0.0, 1.0 / sqrt(nsq_f[r]), valid);
      var tau: array<f32, NDA>;
      var y: array<f32, NDA>;
      for (var k = 0u; k < NDA; k++) { tau[k] = 0.0; }
      for (var k = 0u; k < ai.w; k++) { tau[k] = Ja[r * NDA + k] * sc; }
      art_solve_gen(art_id, &tau, &y);
      let gr = g_row0 + 3u + r;
      for (var k = 0u; k < ai.w; k++) {
        art[A_CLOS_J + gr * NDA + k] = tau[k];
        art[A_CLOS_Y + gr * NDA + k] = y[k];
      }
      let phi = clos_clamp_phi(err_f[r] * sc);
      art[A_CLOS_RHS + gr] = P.beta * phi / P.dt;
      let bo = bbase + (3u + r) * 4u;
      art[bo + 0u] = dirs_p[r].x; art[bo + 1u] = dirs_p[r].y; art[bo + 2u] = dirs_p[r].z; art[bo + 3u] = sc;
    }
  }
  clos_seed_warm_load(c, n_rows, g_row0);
}

// Packed lower-triangle index for (a, b) with b <= a.
fn clos_tri(a: u32, b: u32) -> u32 {
  return ((a * (a + 1u)) >> 1u) + b;
}

// Map flat lower-triangle index idx in [0, n*(n+1)/2) to (a, b) with 0 <= b <= a (exact for n <= 4096).
fn clos_tri_coords(idx: u32) -> vec2u {
  var a = u32(floor(0.5 * max(sqrt(1.0 + 8.0 * f32(idx)) - 1.0, 0.0)));
  while ((((a + 1u) * (a + 2u)) >> 1u) <= idx) { a += 1u; }
  while (((a * (a + 1u)) >> 1u) > idx) { a -= 1u; }
  let b = idx - ((a * (a + 1u)) >> 1u);
  return vec2u(a, b);
}

// Assemble symmetrized Schur complement G = J M^-1 J^T + diag(compliance + CFM) for block blk.
// Iterates only the lower triangle (b <= a) to avoid 2x redundant work, mirroring off-diagonals.
fn clos_assemble_block_G(blk_id: u32, tid: u32, wg: u32) {
  let blk = cblk_info(blk_id);
  let n = blk.row_count;
  let ai = art_info(blk.art_id);
  let g_base = A_CLOS_G + blk_id * CLOS_G_STRIDE;
  let tri_total = (n * (n + 1u)) >> 1u;

  for (var idx = tid; idx < tri_total; idx += wg) {
    let ab = clos_tri_coords(idx);
    let a = ab.x;
    let b = ab.y;
    let ra = blk.row_start + a;
    let rb = blk.row_start + b;
    let ja_base = A_CLOS_J + ra * NDA;
    let ya_base = A_CLOS_Y + ra * NDA;
    if (a == b) {
      var s0 = 0.0;
      for (var k = 0u; k < ai.w; k++) {
        let ja = art[ja_base + k];
        if (ja != 0.0) {
          s0 += ja * art[ya_base + k];
        }
      }
      art[g_base + a * n + a] = s0 + F_CLOS_CFM;
    } else {
      let jb_base = A_CLOS_J + rb * NDA;
      let yb_base = A_CLOS_Y + rb * NDA;
      var s0 = 0.0;
      var s1 = 0.0;
      for (var k = 0u; k < ai.w; k++) {
        let ja = art[ja_base + k];
        if (ja != 0.0) {
          s0 += ja * art[yb_base + k];
        }
        let ya = art[ya_base + k];
        if (ya != 0.0) {
          s1 += art[jb_base + k] * ya;
        }
      }
      let val = 0.5 * (s0 + s1);
      art[g_base + a * n + b] = val;
      art[g_base + b * n + a] = val;
    }
  }
}

// Single-thread register-resident rank-floored Cholesky + triangular solve (n <= CLOS_SMALL_MAX).
// Matches steel-metal c5c4e21 (1e-4 relative pivot floor) and 4de17c4 (pivot-shift fallback).
fn clos_solve_block_small(blk_id: u32, vel_pass: bool) {
  let blk = cblk_info(blk_id);
  let n = blk.row_count;
  let ai = art_info(blk.art_id);
  let g_base = A_CLOS_G + blk_id * CLOS_G_STRIDE;

  var L: array<f32, CLOS_SMALL_MAT>;
  var rhs: array<f32, CLOS_SMALL_MAX>;
  var y: array<f32, CLOS_SMALL_MAX>;
  var lam: array<f32, CLOS_SMALL_MAX>;

  // Build residual rhs_a = -(J_a * qd_hat + b_a) (unbiased during velocity pass).
  for (var a = 0u; a < n; a++) {
    let ra = blk.row_start + a;
    var jv = 0.0;
    for (var k = 0u; k < ai.w; k++) {
      jv += art[A_CLOS_J + ra * NDA + k] * art[A_QDH + ai.z + k];
    }
    let bias = select(art[A_CLOS_RHS + ra], 0.0, vel_pass);
    rhs[a] = -(jv + bias);
    y[a] = 0.0;
    lam[a] = 0.0;
  }

  // Factor G = L L^T with rank floor max(F_CLOS_CFM, |G_aa| * F_CLOS_RANK_FLOOR, 1e-30).
  // Retry once with diagonal pivot shift if all pivots collapse while G has positive entries.
  var shift = 0.0;
  for (var attempt = 0u; attempt < 2u; attempt++) {
    var active_cnt = 0u;
    var any_pos = false;
    for (var a = 0u; a < n; a++) {
      let raw_diag = art[g_base + a * n + a];
      if (raw_diag > 0.0) { any_pos = true; }
      let diag_a = raw_diag + shift * abs(raw_diag);
      for (var b = 0u; b <= a; b++) {
        var sum = select(art[g_base + a * n + b], diag_a, a == b);
        for (var k = 0u; k < b; k++) {
          sum -= L[a * n + k] * L[b * n + k];
        }
        if (a == b) {
          let floor_val = max(max(F_CLOS_CFM, abs(diag_a) * F_CLOS_RANK_FLOOR), 1e-30);
          if (diag_a > 0.0 && sum > floor_val) {
            L[a * n + a] = sqrt(sum);
            active_cnt += 1u;
          } else {
            L[a * n + a] = -1.0;
          }
        } else if (L[b * n + b] < 0.0) {
          L[a * n + b] = 0.0;
        } else {
          L[a * n + b] = sum / L[b * n + b];
        }
      }
    }
    if (active_cnt > 0u || !any_pos || F_CLOS_PIVOT_SHIFT <= 0.0) { break; }
    shift = F_CLOS_PIVOT_SHIFT;
  }

  // Forward solve: L y = rhs
  for (var a = 0u; a < n; a++) {
    let diag = L[a * n + a];
    if (diag <= 0.0) { y[a] = 0.0; continue; }
    var sum = rhs[a];
    for (var k = 0u; k < a; k++) { sum -= L[a * n + k] * y[k]; }
    y[a] = sum / diag;
  }
  // Backward solve: L^T lam = y
  for (var ii = 0u; ii < n; ii++) {
    let a = n - 1u - ii;
    let diag = L[a * n + a];
    if (diag <= 0.0) { lam[a] = 0.0; continue; }
    var sum = y[a];
    for (var k = a + 1u; k < n; k++) { sum -= L[k * n + a] * lam[k]; }
    lam[a] = sum / diag;
  }

  // Apply impulse dv = Y * lam to qd_hat and record impulses (preserving position pass on vel_pass).
  for (var a = 0u; a < n; a++) {
    let ra = blk.row_start + a;
    let l = lam[a];
    if (vel_pass) {
      art[A_CLOS_VLAM + ra] = l;
    } else {
      art[A_CLOS_LAM + ra] = l;
    }
    if (l != 0.0) {
      for (var k = 0u; k < ai.w; k++) {
        art[A_QDH + ai.z + k] += art[A_CLOS_Y + ra * NDA + k] * l;
      }
    }
  }
  // Persist factored L for diagnostics / GS skip checks and store warm loads.
  for (var i = 0u; i < n * n; i++) { art[g_base + i] = L[i]; }
  for (var ci_idx = 0u; ci_idx < blk.clos_count; ci_idx++) {
    let c = statU[SU_CORD + blk.clos_start + ci_idx];
    let ci = clos_info(c);
    art[A_CLOS_FACTORED + c] = 1.0;
    if (!vel_pass) { clos_store_warm_load(c, ci.z, ci.w); }
  }
}
`;

// Workgroup-SRAM cooperative Cholesky solve for larger supernode blocks (n > CLOS_SMALL_MAX).
// For MAX_BLOCK_ROWS <= 120 (including Strandbeest's 24-closure 120-row block), packs the lower
// triangle into wClosL[n*(n+1)/2] (29,040 B at n=120; total workgroup storage 30,496 B raw /
// 30,544 B 16B-aligned < 32,768 B WebGPU limit) so Cholesky runs 100% in SRAM with ZERO
// storageBarrier()s during factorization. Only blocks with MAX_BLOCK_ROWS > 120 fall back to
// global-storage in-place Cholesky.
const CLOS_SRAM_MAX_ROWS = 120;

function closureSramSolverWGSL(cfg) {
  const useGlobalG = (cfg.MAX_BLOCK_ROWS ?? 1) > CLOS_SRAM_MAX_ROWS;
  if (!useGlobalG) {
    return /* wgsl */ `
var<workgroup> wClosL: array<f32, CLOS_TRI_STRIDE>;
var<workgroup> wClosDiag: array<f32, MAX_BLOCK_ROWS>;
var<workgroup> wClosRhs: array<f32, MAX_BLOCK_ROWS>;
var<workgroup> wClosLam: array<f32, MAX_BLOCK_ROWS>;
var<workgroup> wClosActive: atomic<u32>;
var<workgroup> wClosAnyPos: atomic<u32>;

fn clos_solve_block_sram(blk_id: u32, tid: u32, vel_pass: bool) {
  let blk = cblk_info(blk_id);
  let n = blk.row_count;
  let ai = art_info(blk.art_id);
  let g_base = A_CLOS_G + blk_id * CLOS_G_STRIDE;
  let tri_total = (n * (n + 1u)) >> 1u;

  // Stage lower triangle of G into packed workgroup SRAM (b <= a), save diagonal, and compute RHS.
  for (var idx = tid; idx < tri_total; idx += CLOS_WG) {
    let ab = clos_tri_coords(idx);
    let v = art[g_base + ab.x * n + ab.y];
    wClosL[idx] = v;
    if (ab.x == ab.y) { wClosDiag[ab.x] = v; }
  }
  for (var a = tid; a < n; a += CLOS_WG) {
    let ra = blk.row_start + a;
    let ja_base = A_CLOS_J + ra * NDA;
    var jv = 0.0;
    for (var k = 0u; k < ai.w; k++) {
      jv += art[ja_base + k] * art[A_QDH + ai.z + k];
    }
    let bias = select(art[A_CLOS_RHS + ra], 0.0, vel_pass);
    wClosRhs[a] = -(jv + bias);
    wClosLam[a] = 0.0;
  }

  // Rank-floored left-looking Cholesky 100% in packed workgroup SRAM (ZERO storageBarrier()s).
  var shift = 0.0;
  for (var attempt = 0u; attempt < 2u; attempt++) {
    if (attempt == 1u) {
      for (var idx = tid; idx < tri_total; idx += CLOS_WG) {
        let ab = clos_tri_coords(idx);
        wClosL[idx] = art[g_base + ab.x * n + ab.y];
      }
    }
    if (tid == 0u) {
      atomicStore(&wClosActive, 0u);
      atomicStore(&wClosAnyPos, 0u);
    }
    workgroupBarrier();

    for (var b = 0u; b < n; b++) {
      let b_row = (b * (b + 1u)) >> 1u;
      // Pivot diagonal (lane 0).
      if (tid == 0u) {
        let raw_diag = wClosDiag[b];
        if (raw_diag > 0.0) { atomicStore(&wClosAnyPos, 1u); }
        let diag_b = raw_diag + shift * abs(raw_diag);
        let floor_val = max(max(F_CLOS_CFM, abs(diag_b) * F_CLOS_RANK_FLOOR), 1e-30);
        if (diag_b > floor_val) {
          var sum = diag_b;
          for (var k = 0u; k < b; k++) {
            let v = wClosL[b_row + k];
            sum -= v * v;
          }
          if (sum > floor_val) {
            wClosL[b_row + b] = sqrt(sum);
            atomicAdd(&wClosActive, 1u);
          } else {
            wClosL[b_row + b] = -1.0;
          }
        } else {
          wClosL[b_row + b] = -1.0;
        }
      }
      workgroupBarrier();

      // Column b below diagonal in parallel across workgroup lanes.
      let piv = wClosL[b_row + b];
      if (piv < 0.0) {
        for (var a = b + 1u + tid; a < n; a += CLOS_WG) {
          wClosL[clos_tri(a, b)] = 0.0;
        }
      } else {
        let inv_piv = 1.0 / piv;
        for (var a = b + 1u + tid; a < n; a += CLOS_WG) {
          let a_row = (a * (a + 1u)) >> 1u;
          var sum = wClosL[a_row + b];
          for (var k = 0u; k < b; k++) {
            let lbk = wClosL[b_row + k];
            if (lbk != 0.0) {
              sum -= wClosL[a_row + k] * lbk;
            }
          }
          wClosL[a_row + b] = sum * inv_piv;
        }
      }
      workgroupBarrier();
    }

    let act = clos_uniform_atomic_load(tid, &wClosActive);
    let pos = clos_uniform_atomic_load(tid, &wClosAnyPos);
    if (act > 0u || pos == 0u || F_CLOS_PIVOT_SHIFT <= 0.0) { break; }
    shift = F_CLOS_PIVOT_SHIFT;
  }

  // Forward solve L y = rhs, then backward solve L^T lam = y (lane 0 sequential on packed SRAM).
  if (tid == 0u) {
    for (var a = 0u; a < n; a++) {
      let a_row = (a * (a + 1u)) >> 1u;
      let diag = wClosL[a_row + a];
      if (diag <= 0.0) { wClosLam[a] = 0.0; continue; }
      var sum = wClosRhs[a];
      for (var k = 0u; k < a; k++) {
        let yk = wClosLam[k];
        if (yk != 0.0) { sum -= wClosL[a_row + k] * yk; }
      }
      wClosLam[a] = sum / diag;
    }
    for (var ii = 0u; ii < n; ii++) {
      let a = n - 1u - ii;
      let diag = wClosL[clos_tri(a, a)];
      if (diag <= 0.0) { wClosLam[a] = 0.0; continue; }
      var sum = wClosLam[a];
      for (var k = a + 1u; k < n; k++) {
        let lk = wClosLam[k];
        if (lk != 0.0) { sum -= wClosL[clos_tri(k, a)] * lk; }
      }
      wClosLam[a] = sum / diag;
    }
  }
  workgroupBarrier();

  // Parallel velocity update: each lane accumulates its DOF share across active block rows.
  for (var k = tid; k < ai.w; k += CLOS_WG) {
    var dqd = 0.0;
    for (var a = 0u; a < n; a++) {
      let la = wClosLam[a];
      if (la != 0.0) {
        let ra = blk.row_start + a;
        dqd += art[A_CLOS_Y + ra * NDA + k] * la;
      }
    }
    art[A_QDH + ai.z + k] += dqd;
  }
  for (var a = tid; a < n; a += CLOS_WG) {
    let ra = blk.row_start + a;
    if (vel_pass) {
      art[A_CLOS_VLAM + ra] = wClosLam[a];
    } else {
      art[A_CLOS_LAM + ra] = wClosLam[a];
    }
  }
  // Write factored lower triangle back to art[g_base] (solve.js reads only lower triangle row >= col).
  for (var idx = tid; idx < tri_total; idx += CLOS_WG) {
    let ab = clos_tri_coords(idx);
    art[g_base + ab.x * n + ab.y] = wClosL[idx];
  }
  if (CLOS_WARM != 0u) {
    storageBarrier();
  }
  for (var ci_idx = tid; ci_idx < blk.clos_count; ci_idx += CLOS_WG) {
    let c = statU[SU_CORD + blk.clos_start + ci_idx];
    let ci = clos_info(c);
    art[A_CLOS_FACTORED + c] = 1.0;
    if (!vel_pass) { clos_store_warm_load(c, ci.z, ci.w); }
  }
}
`;
  }
  return /* wgsl */ `
var<workgroup> wClosDiag: array<f32, MAX_BLOCK_ROWS>;
var<workgroup> wClosRhs: array<f32, MAX_BLOCK_ROWS>;
var<workgroup> wClosLam: array<f32, MAX_BLOCK_ROWS>;
var<workgroup> wClosActive: atomic<u32>;
var<workgroup> wClosAnyPos: atomic<u32>;

fn clos_solve_block_sram(blk_id: u32, tid: u32, vel_pass: bool) {
  let blk = cblk_info(blk_id);
  let n = blk.row_count;
  let ai = art_info(blk.art_id);
  let g_base = A_CLOS_G + blk_id * CLOS_G_STRIDE;

  // Save original diagonal (upper triangle a < b stays untouched since G is symmetric) and compute RHS.
  for (var a = tid; a < n; a += CLOS_WG) {
    wClosDiag[a] = art[g_base + a * n + a];
    let ra = blk.row_start + a;
    let ja_base = A_CLOS_J + ra * NDA;
    var jv = 0.0;
    for (var k = 0u; k < ai.w; k++) {
      jv += art[ja_base + k] * art[A_QDH + ai.z + k];
    }
    let bias = select(art[A_CLOS_RHS + ra], 0.0, vel_pass);
    wClosRhs[a] = -(jv + bias);
    wClosLam[a] = 0.0;
  }
  storageBarrier();
  workgroupBarrier();

  // Rank-floored left-looking Cholesky in-place on lower triangle of art[g_base + ...] with pivot-shift fallback.
  var shift = 0.0;
  for (var attempt = 0u; attempt < 2u; attempt++) {
    if (attempt == 1u) {
      for (var a = tid; a < n; a += CLOS_WG) {
        art[g_base + a * n + a] = wClosDiag[a];
        for (var b = 0u; b < a; b++) {
          art[g_base + a * n + b] = art[g_base + b * n + a];
        }
      }
      storageBarrier();
    }
    if (tid == 0u) {
      atomicStore(&wClosActive, 0u);
      atomicStore(&wClosAnyPos, 0u);
    }
    workgroupBarrier();

    for (var b = 0u; b < n; b++) {
      if (tid == 0u) {
        let raw_diag = wClosDiag[b];
        if (raw_diag > 0.0) { atomicStore(&wClosAnyPos, 1u); }
        let diag_b = raw_diag + shift * abs(raw_diag);
        let floor_val = max(max(F_CLOS_CFM, abs(diag_b) * F_CLOS_RANK_FLOOR), 1e-30);
        if (diag_b > floor_val) {
          var sum = diag_b;
          for (var k = 0u; k < b; k++) {
            let v = art[g_base + b * n + k];
            sum -= v * v;
          }
          if (sum > floor_val) {
            art[g_base + b * n + b] = sqrt(sum);
            atomicAdd(&wClosActive, 1u);
          } else {
            art[g_base + b * n + b] = -1.0;
          }
        } else {
          art[g_base + b * n + b] = -1.0;
        }
      }
      storageBarrier();
      workgroupBarrier();

      let piv = art[g_base + b * n + b];
      if (piv < 0.0) {
        for (var a = b + 1u + tid; a < n; a += CLOS_WG) {
          art[g_base + a * n + b] = 0.0;
        }
      } else {
        let inv_piv = 1.0 / piv;
        for (var a = b + 1u + tid; a < n; a += CLOS_WG) {
          var sum = art[g_base + a * n + b];
          for (var k = 0u; k < b; k++) {
            let lbk = art[g_base + b * n + k];
            if (lbk != 0.0) {
              sum -= art[g_base + a * n + k] * lbk;
            }
          }
          art[g_base + a * n + b] = sum * inv_piv;
        }
      }
      storageBarrier();
      workgroupBarrier();
    }

    let act = clos_uniform_atomic_load(tid, &wClosActive);
    let pos = clos_uniform_atomic_load(tid, &wClosAnyPos);
    if (act > 0u || pos == 0u || F_CLOS_PIVOT_SHIFT <= 0.0) { break; }
    shift = F_CLOS_PIVOT_SHIFT;
  }

  // Forward solve L y = rhs, then backward solve L^T lam = y (lane 0).
  if (tid == 0u) {
    for (var a = 0u; a < n; a++) {
      let diag = art[g_base + a * n + a];
      if (diag <= 0.0) { wClosLam[a] = 0.0; continue; }
      var sum = wClosRhs[a];
      for (var k = 0u; k < a; k++) {
        let yk = wClosLam[k];
        if (yk != 0.0) { sum -= art[g_base + a * n + k] * yk; }
      }
      wClosLam[a] = sum / diag;
    }
    for (var ii = 0u; ii < n; ii++) {
      let a = n - 1u - ii;
      let diag = art[g_base + a * n + a];
      if (diag <= 0.0) { wClosLam[a] = 0.0; continue; }
      var sum = wClosLam[a];
      for (var k = a + 1u; k < n; k++) {
        let lk = wClosLam[k];
        if (lk != 0.0) { sum -= art[g_base + k * n + a] * lk; }
      }
      wClosLam[a] = sum / diag;
    }
  }
  workgroupBarrier();

  for (var k = tid; k < ai.w; k += CLOS_WG) {
    var dqd = 0.0;
    for (var a = 0u; a < n; a++) {
      let la = wClosLam[a];
      if (la != 0.0) {
        let ra = blk.row_start + a;
        dqd += art[A_CLOS_Y + ra * NDA + k] * la;
      }
    }
    art[A_QDH + ai.z + k] += dqd;
  }
  for (var a = tid; a < n; a += CLOS_WG) {
    let ra = blk.row_start + a;
    if (vel_pass) {
      art[A_CLOS_VLAM + ra] = wClosLam[a];
    } else {
      art[A_CLOS_LAM + ra] = wClosLam[a];
    }
  }
  storageBarrier();
  workgroupBarrier();
  for (var ci_idx = tid; ci_idx < blk.clos_count; ci_idx += CLOS_WG) {
    let c = statU[SU_CORD + blk.clos_start + ci_idx];
    let ci = clos_info(c);
    art[A_CLOS_FACTORED + c] = 1.0;
    if (!vel_pass) { clos_store_warm_load(c, ci.z, ci.w); }
  }
}
`;
}

// Standalone compute shader: parallel closure row construction, sleep misalignment veto,
// and Schur complement G = J M^-1 J^T assembly.
// Dispatch: workgroups = (max(NCLOS_BLOCKS, 1), 1, 1).
export function closureBuildWGSL(C) {
  const cfg = mergeClosureC(C);
  return (
    HEADER(cfg, CLOSURE_USES) +
    BODY +
    ART +
    CLOSURE_HELPERS +
    /* wgsl */ `
@compute @workgroup_size(CLOS_WG)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32) {
  let blk_id = wid.x;
  if (blk_id >= NCLOS_BLOCKS) { return; }
  let blk = cblk_info(blk_id);

  // Build rows for every closure in this supernode block in parallel.
  for (var i = tid; i < blk.clos_count; i += CLOS_WG) {
    let c = statU[SU_CORD + blk.clos_start + i];
    clos_build_one(c);
  }
  storageBarrier();
  workgroupBarrier();

  // Assemble G = J M^-1 J^T for this supernode block.
  clos_assemble_block_G(blk_id, tid, CLOS_WG);
}
`
  );
}

// Standalone compute shader: hybrid direct supernodal Cholesky factorization & impulse solve.
// Dispatch: workgroups = (max(NCLOS_BLOCKS, 1), 1, 1).
export function closureSolveWGSL(C) {
  const cfg = mergeClosureC(C);
  return (
    HEADER(cfg, CLOSURE_USES) +
    BODY +
    ART +
    CLOSURE_HELPERS +
    closureSramSolverWGSL(cfg) +
    /* wgsl */ `
var<workgroup> wBlockActive: atomic<u32>;

@compute @workgroup_size(CLOS_WG)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32) {
  let blk_id = wid.x;
  if (blk_id >= NCLOS_BLOCKS) { return; }
  let blk = cblk_info(blk_id);
  if (blk.row_count == 0u) { return; }

  // Early-return when all closures in this block are sleeping / disabled / fractured (0d77c88).
  if (tid == 0u) { atomicStore(&wBlockActive, 0u); }
  workgroupBarrier();
  for (var i = tid; i < blk.clos_count; i += CLOS_WG) {
    let c = statU[SU_CORD + blk.clos_start + i];
    if (art[A_CLOS_SKIP + c] < 0.5) { atomicStore(&wBlockActive, 1u); }
  }
  workgroupBarrier();
  if (clos_uniform_atomic_load(tid, &wBlockActive) == 0u) { return; }

  // P.pad1 == 1u signals the unbiased velocity pass (preserves position-pass impulses, 4de17c4).
  let vel_pass = P.pad1 == 1u;

  if (blk.use_sram == 0u && blk.row_count <= CLOS_SMALL_MAX) {
    if (tid == 0u) { clos_solve_block_small(blk_id, vel_pass); }
  } else {
    clos_solve_block_sram(blk_id, tid, vel_pass);
  }
}
`
  );
}

// Combined multi-entry WGSL module exposing both `build_closures` and `solve_closures`.
export function closureWGSL(C) {
  const cfg = mergeClosureC(C);
  return (
    HEADER(cfg, CLOSURE_USES) +
    BODY +
    ART +
    CLOSURE_HELPERS +
    closureSramSolverWGSL(cfg) +
    /* wgsl */ `
var<workgroup> wBlockActive: atomic<u32>;

@compute @workgroup_size(CLOS_WG)
fn build_closures(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32) {
  let blk_id = wid.x;
  if (blk_id >= NCLOS_BLOCKS) { return; }
  let blk = cblk_info(blk_id);

  for (var i = tid; i < blk.clos_count; i += CLOS_WG) {
    let c = statU[SU_CORD + blk.clos_start + i];
    clos_build_one(c);
  }
  storageBarrier();
  workgroupBarrier();

  clos_assemble_block_G(blk_id, tid, CLOS_WG);
}

@compute @workgroup_size(CLOS_WG)
fn solve_closures(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32) {
  let blk_id = wid.x;
  if (blk_id >= NCLOS_BLOCKS) { return; }
  let blk = cblk_info(blk_id);
  if (blk.row_count == 0u) { return; }

  if (tid == 0u) { atomicStore(&wBlockActive, 0u); }
  workgroupBarrier();
  for (var i = tid; i < blk.clos_count; i += CLOS_WG) {
    let c = statU[SU_CORD + blk.clos_start + i];
    if (art[A_CLOS_SKIP + c] < 0.5) { atomicStore(&wBlockActive, 1u); }
  }
  workgroupBarrier();
  if (clos_uniform_atomic_load(tid, &wBlockActive) == 0u) { return; }

  let vel_pass = P.pad1 == 1u;

  if (blk.use_sram == 0u && blk.row_count <= CLOS_SMALL_MAX) {
    if (tid == 0u) { clos_solve_block_small(blk_id, vel_pass); }
  } else {
    clos_solve_block_sram(blk_id, tid, vel_pass);
  }
}
`
  );
}
