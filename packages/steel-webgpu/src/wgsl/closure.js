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
const CLOS_PRISMATIC: u32 = 5u;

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
  if (kind == CLOS_PRISMATIC) {
    let ap = qrot(qA, axA4.xyz);
    let perp = dP - dot(dP, ap) * ap;
    if (dot(perp, perp) > pos_tol_sq) { return true; }
    let qErr = qmul(qB, qconj(qmul(qA, axB4)));
    return 4.0 * dot(qErr.xyz, qErr.xyz) > ang_tol_sq;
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
  let n_lin = select(3u, 2u, u32(clos_rA(c).w) == CLOS_PRISMATIC);
  for (var r = 0u; r < min(n, n_lin); r++) {
    let bo = bbase + r * 4u;
    let dir = vec3f(art[bo], art[bo + 1u], art[bo + 2u]);
    let sc = art[bo + 3u];
    lin_load += dir * (art[A_CLOS_LAM + g_row0 + r] * sc * inv_dt);
  }
  for (var r = n_lin; r < min(n, 6u); r++) {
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
  let n_lin = select(3u, 2u, u32(clos_rA(c).w) == CLOS_PRISMATIC);
  for (var r = 0u; r < min(n, 6u); r++) {
    let bo = bbase + r * 4u;
    let dir = vec3f(art[bo], art[bo + 1u], art[bo + 2u]);
    let sc = art[bo + 3u];
    let load = select(ang_load, lin_load, r < n_lin);
    art[A_CLOS_LAM + g_row0 + r] = select(0.0, dot(dir, load) / sc, sc > 1e-12);
  }
}

// Per-row diagonal CFM, adding angular impedance compliance for damped spherical closures.
fn clos_row_cfm(blk: ClosBlock, local_row: u32) -> f32 {
  for (var ci = 0u; ci < blk.clos_count; ci++) {
    let c = statU[SU_CORD + blk.clos_start + ci];
    let cinfo = clos_info(c);
    if (local_row >= cinfo.y && local_row < cinfo.y + cinfo.z) {
      let r_local = local_row - cinfo.y;
      let flags = u32(clos_target(c).w);
      if (u32(clos_rA(c).w) == CLOS_SPHERICAL && (flags & 16u) != 0u && r_local >= 3u) {
        let axB4 = clos_axisB(c);
        let imp = max(axB4.x + P.dt * axB4.y, 1e-12);
        let sc = art[A_CLOS_BASIS + c * 24u + r_local * 4u + 3u];
        return F_CLOS_CFM + (sc * sc) / imp;
      }
      break;
    }
  }
  return F_CLOS_CFM;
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

// Workgroup-SRAM cooperative build & Cholesky solve for supernode blocks.
// For MAX_BLOCK_ROWS <= 120 (including Strandbeest's 24-closure 120-row block):
// - closureBuild stages the primary articulation's ABA factors into workgroup SRAM (<= 64 links),
//   constructs sparse J rows using only the LCA symmetric-difference link paths, solves Y = M^-1 J^T
//   in parallel across ALL valid rows (skipping invalid/zero rows completely), and assembles G over
//   ONLY the valid lower triangle using compact sparse J lists (~21.8 KB workgroup SRAM).
// - closureSolve packs the candidate-compacted lower triangle into wClosL[n*(n+1)/2] (29,040 B at
//   n=120; total workgroup storage 31,464 B raw / 31,536 B 16B-aligned < 32,768 B WebGPU limit),
//   skipping all non-candidate rows before Cholesky and tracking compact live pivots during
//   factorization, triangular solves, and velocity updates.
const CLOS_SRAM_MAX_ROWS = 120;

function closureBuildSramWGSL(cfg) {
  const useBuildSram = (cfg.MAX_BLOCK_ROWS ?? 1) <= CLOS_SRAM_MAX_ROWS;
  if (useBuildSram) {
    return /* wgsl */ `
const CLOS_SP_MAX: u32 = 12u;
const CLOS_LC_MAX: u32 = 64u;

var<workgroup> wBldValid: array<u32, MAX_BLOCK_ROWS>;
var<workgroup> wBldValidList: array<u32, MAX_BLOCK_ROWS>;
var<workgroup> wBldValidCnt: u32;
var<workgroup> wBldRowArt: array<u32, MAX_BLOCK_ROWS>;
var<workgroup> wBldRowLA: array<i32, MAX_BLOCK_ROWS>;
var<workgroup> wBldRowLB: array<i32, MAX_BLOCK_ROWS>;
var<workgroup> wBldSpCnt: array<u32, MAX_BLOCK_ROWS>;
var<workgroup> wBldSpDof: array<u32, MAX_BLOCK_ROWS * CLOS_SP_MAX>;
var<workgroup> wBldSpVal: array<f32, MAX_BLOCK_ROWS * CLOS_SP_MAX>;
var<workgroup> wBldMinK: array<u32, MAX_BLOCK_ROWS>;
var<workgroup> wBldMaxK: array<u32, MAX_BLOCK_ROWS>;

var<workgroup> wLcPar: array<i32, CLOS_LC_MAX>;
var<workgroup> wLcNdof: array<u32, CLOS_LC_MAX>;
var<workgroup> wLcD0: array<u32, CLOS_LC_MAX>;
var<workgroup> wLcHasChild: array<atomic<u32>, CLOS_LC_MAX>;
var<workgroup> wLcR: array<vec3f, CLOS_LC_MAX>;
var<workgroup> wLcSa: array<vec3f, CLOS_LC_MAX>;
var<workgroup> wLcSl: array<vec3f, CLOS_LC_MAX>;
var<workgroup> wLcUa: array<vec3f, CLOS_LC_MAX>;
var<workgroup> wLcUl: array<vec3f, CLOS_LC_MAX>;
var<workgroup> wLcDi: array<f32, CLOS_LC_MAX>;

fn clos_record_j(lr: u32, gr: u32, idx: u32, val: f32) {
  if (val == 0.0) { return; }
  art[A_CLOS_J + gr * NDA + idx] = val;
  let cnt = wBldSpCnt[lr];
  if (cnt < CLOS_SP_MAX) {
    wBldSpDof[lr * CLOS_SP_MAX + cnt] = idx;
    wBldSpVal[lr * CLOS_SP_MAX + cnt] = val;
  }
  wBldSpCnt[lr] = cnt + 1u;
  wBldMinK[lr] = min(wBldMinK[lr], idx);
  wBldMaxK[lr] = max(wBldMaxK[lr], idx);
}

// Stage 1: build normalized Jacobian J (sparse), RHS, basis, and warm-start seed for closure c.
// Does NOT run ABA (Stage 2 solves Y = M^-1 J^T in parallel across all valid rows).
fn clos_build_rows_one(c: u32) {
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
  let lr0 = ci.y;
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
        art[A_CLOS_RHS + g_row0 + r] = 0.0;
      }
      return;
    }
  } else if ((flags & 3u) != 0u) {
    art[A_CLOS_SKIP + c] = 1.0;
    art[A_CLOS_FACTORED + c] = 0.0;
    for (var r = 0u; r < n_rows; r++) {
      art[A_CLOS_RHS + g_row0 + r] = 0.0;
    }
    return;
  }

  art[A_CLOS_SKIP + c] = 0.0;
  let kind = u32(rA4.w);
  let pl = i32(m.x);
  let cl = i32(m.y);
  let bbase = A_CLOS_BASIS + c * 24u;

  if (kind == CLOS_MIMIC) {
    // Mimic row: qd_follower - c1 * qd_leader = 0.
    let fd = u32(m.x);
    let ld = u32(m.y);
    let c0 = rB4.w;
    let c1 = axB4.w;
    let gr = g_row0;
    if (fd < ai.w && ld < ai.w && fd == ld) {
      clos_record_j(lr0, gr, fd, 1.0 - c1);
    } else {
      if (fd < ai.w) { clos_record_j(lr0, gr, fd, 1.0); }
      if (ld < ai.w) { clos_record_j(lr0, gr, ld, -c1); }
    }
    if (wBldSpCnt[lr0] > 0u) {
      wBldValid[lr0] = 1u;
      wBldRowArt[lr0] = art_id;
      wBldRowLA[lr0] = select(-1, i32(dof_limit(ai.z + fd).w), fd < ai.w);
      wBldRowLB[lr0] = select(-1, i32(dof_limit(ai.z + ld).w), ld < ai.w);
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

  // Collect symmetric-difference links between pl and cl (common ancestors at/above LCA cancel out identically in J).
  var curA = pl;
  var curB = cl;
  var n_diff = 0u;
  var diff_l: array<u32, 2u * MAXPATH>;
  var diff_s: array<f32, 2u * MAXPATH>;
  loop {
    if (curA == curB || (curA < 0 && curB < 0)) { break; }
    if (curA > curB) {
      diff_l[n_diff] = u32(curA);
      diff_s[n_diff] = -1.0;
      n_diff += 1u;
      curA = link_parent(u32(curA));
    } else {
      diff_l[n_diff] = u32(curB);
      diff_s[n_diff] = 1.0;
      n_diff += 1u;
      curB = link_parent(u32(curB));
    }
  }

  if (kind == CLOS_DISTANCE) {
    let dist = length(gap);
    let dir = select(vec3f(1.0, 0.0, 0.0), gap / dist, dist > 1e-8);
    var nsq = 0.0;
    for (var ii = 0u; ii < n_diff; ii++) {
      let i = n_diff - 1u - ii;
      let k = diff_l[i];
      let sgn = diff_s[i];
      let dp = pm - ld3(lo(k) + L_COM);
      let nd = link_ndof(k);
      for (var rr = 0u; rr < nd; rr++) {
        let S = ldS(k, rr);
        let jv = sgn * dot(dir, S.l + cross(S.a, dp));
        nsq += jv * jv;
      }
    }
    let valid = clos_row_norm_valid(nsq, nsq);
    let sc = select(0.0, 1.0 / sqrt(nsq), valid);
    let gr = g_row0;
    if (valid) {
      for (var ii = 0u; ii < n_diff; ii++) {
        let i = n_diff - 1u - ii;
        let k = diff_l[i];
        let sgn = diff_s[i];
        let dp = pm - ld3(lo(k) + L_COM);
        let nd = link_ndof(k);
        let d0 = link_dof(k) - ai.z;
        for (var rr = 0u; rr < nd; rr++) {
          let S = ldS(k, rr);
          let jv = (sgn * dot(dir, S.l + cross(S.a, dp))) * sc;
          clos_record_j(lr0, gr, d0 + rr, jv);
        }
      }
      wBldValid[lr0] = 1u;
      wBldRowArt[lr0] = art_id;
      wBldRowLA[lr0] = pl;
      wBldRowLB[lr0] = cl;
    }
    let phi = clos_clamp_phi((dist - rB4.w) * sc);
    art[A_CLOS_RHS + gr] = P.beta * phi / P.dt - dot(dir, tgt4.xyz) * sc;
    art[bbase + 0u] = dir.x; art[bbase + 1u] = dir.y; art[bbase + 2u] = dir.z; art[bbase + 3u] = sc;
    return;
  }

  if (kind == CLOS_PRISMATIC) {
    // 2 linear rows perpendicular to slide axis + 3 angular rows locking orientation.
    let ap = qrot(qA, axA4.xyz);
    var e1 = cross(ap, vec3f(1.0, 0.0, 0.0));
    if (dot(e1, e1) < 1e-6) { e1 = cross(ap, vec3f(0.0, 1.0, 0.0)); }
    e1 = normalize(e1);
    let e2 = cross(ap, e1);
    var nsq_pr = vec2f(0.0);
    for (var ii = 0u; ii < n_diff; ii++) {
      let i = n_diff - 1u - ii;
      let k = diff_l[i];
      let dp = pm - ld3(lo(k) + L_COM);
      let nd = link_ndof(k);
      for (var rr = 0u; rr < nd; rr++) {
        let S = ldS(k, rr);
        let v = S.l + cross(S.a, dp);
        let p0 = dot(e1, v);
        let p1 = dot(e2, v);
        nsq_pr.x += p0 * p0;
        nsq_pr.y += p1 * p1;
      }
    }
    let gmax_pr = max(nsq_pr.x, nsq_pr.y);
    let val_pr = vec2<bool>(clos_row_norm_valid(nsq_pr.x, gmax_pr), clos_row_norm_valid(nsq_pr.y, gmax_pr));
    let sc_pr = vec2f(select(0.0, 1.0 / sqrt(nsq_pr.x), val_pr.x), select(0.0, 1.0 / sqrt(nsq_pr.y), val_pr.y));
    if (any(val_pr)) {
      for (var ii = 0u; ii < n_diff; ii++) {
        let i = n_diff - 1u - ii;
        let k = diff_l[i];
        let sgn = diff_s[i];
        let dp = pm - ld3(lo(k) + L_COM);
        let nd = link_ndof(k);
        let d0 = link_dof(k) - ai.z;
        for (var rr = 0u; rr < nd; rr++) {
          let S = ldS(k, rr);
          let v = sgn * (S.l + cross(S.a, dp));
          let idx = d0 + rr;
          if (val_pr.x) { clos_record_j(lr0 + 0u, g_row0 + 0u, idx, dot(e1, v) * sc_pr.x); }
          if (val_pr.y) { clos_record_j(lr0 + 1u, g_row0 + 1u, idx, dot(e2, v) * sc_pr.y); }
        }
      }
    }
    let dirs_pr = array<vec3f, 2>(e1, e2);
    let err_pr = vec2f(dot(e1, gap), dot(e2, gap));
    for (var r = 0u; r < 2u; r++) {
      let sc = sc_pr[r];
      if (val_pr[r]) {
        wBldValid[lr0 + r] = 1u;
        wBldRowArt[lr0 + r] = art_id;
        wBldRowLA[lr0 + r] = pl;
        wBldRowLB[lr0 + r] = cl;
      }
      let phi = clos_clamp_phi(err_pr[r] * sc);
      art[A_CLOS_RHS + g_row0 + r] = P.beta * phi / P.dt;
      let bo = bbase + r * 4u;
      art[bo + 0u] = dirs_pr[r].x; art[bo + 1u] = dirs_pr[r].y; art[bo + 2u] = dirs_pr[r].z; art[bo + 3u] = sc;
    }
    var nsq_f = vec3f(0.0);
    for (var ii = 0u; ii < n_diff; ii++) {
      let i = n_diff - 1u - ii;
      let k = diff_l[i];
      let nd = link_ndof(k);
      for (var rr = 0u; rr < nd; rr++) {
        let w = ldS(k, rr).a;
        nsq_f += w * w;
      }
    }
    let gmax_f = max(nsq_f.x, max(nsq_f.y, nsq_f.z));
    let val_f = vec3<bool>(
      clos_row_norm_valid(nsq_f.x, gmax_f),
      clos_row_norm_valid(nsq_f.y, gmax_f),
      clos_row_norm_valid(nsq_f.z, gmax_f),
    );
    let sc_f = vec3f(
      select(0.0, 1.0 / sqrt(nsq_f.x), val_f.x),
      select(0.0, 1.0 / sqrt(nsq_f.y), val_f.y),
      select(0.0, 1.0 / sqrt(nsq_f.z), val_f.z),
    );
    if (any(val_f)) {
      for (var ii = 0u; ii < n_diff; ii++) {
        let i = n_diff - 1u - ii;
        let k = diff_l[i];
        let sgn = diff_s[i];
        let nd = link_ndof(k);
        let d0 = link_dof(k) - ai.z;
        for (var rr = 0u; rr < nd; rr++) {
          let w = (sgn * ldS(k, rr).a) * sc_f;
          let idx = d0 + rr;
          if (val_f.x) { clos_record_j(lr0 + 2u, g_row0 + 2u, idx, w.x); }
          if (val_f.y) { clos_record_j(lr0 + 3u, g_row0 + 3u, idx, w.y); }
          if (val_f.z) { clos_record_j(lr0 + 4u, g_row0 + 4u, idx, w.z); }
        }
      }
    }
    let qErr = qmul(qB, qconj(qmul(qA, axB4)));
    let sgn = select(-1.0, 1.0, qErr.w >= 0.0);
    let ang_err = 2.0 * sgn * qErr.xyz;
    let dirs_a = array<vec3f, 3>(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0));
    for (var r = 0u; r < 3u; r++) {
      let sc = sc_f[r];
      if (val_f[r]) {
        wBldValid[lr0 + 2u + r] = 1u;
        wBldRowArt[lr0 + 2u + r] = art_id;
        wBldRowLA[lr0 + 2u + r] = pl;
        wBldRowLB[lr0 + 2u + r] = cl;
      }
      let phi = clos_clamp_phi(ang_err[r] * sc);
      art[A_CLOS_RHS + g_row0 + 2u + r] = P.beta * phi / P.dt;
      let bo = bbase + (2u + r) * 4u;
      art[bo + 0u] = dirs_a[r].x; art[bo + 1u] = dirs_a[r].y; art[bo + 2u] = dirs_a[r].z; art[bo + 3u] = sc;
    }
    clos_seed_warm_load(c, n_rows, g_row0);
    return;
  }

  // Positional group (rows 0..2): spherical, revolute, fixed.
  var nsq_p = vec3f(0.0);
  for (var ii = 0u; ii < n_diff; ii++) {
    let i = n_diff - 1u - ii;
    let k = diff_l[i];
    let dp = pm - ld3(lo(k) + L_COM);
    let nd = link_ndof(k);
    for (var rr = 0u; rr < nd; rr++) {
      let S = ldS(k, rr);
      let v = S.l + cross(S.a, dp);
      nsq_p += v * v;
    }
  }
  let gmax_p = max(nsq_p.x, max(nsq_p.y, nsq_p.z));
  let val_p = vec3<bool>(
    clos_row_norm_valid(nsq_p.x, gmax_p),
    clos_row_norm_valid(nsq_p.y, gmax_p),
    clos_row_norm_valid(nsq_p.z, gmax_p),
  );
  let sc_p = vec3f(
    select(0.0, 1.0 / sqrt(nsq_p.x), val_p.x),
    select(0.0, 1.0 / sqrt(nsq_p.y), val_p.y),
    select(0.0, 1.0 / sqrt(nsq_p.z), val_p.z),
  );
  if (any(val_p)) {
    for (var ii = 0u; ii < n_diff; ii++) {
      let i = n_diff - 1u - ii;
      let k = diff_l[i];
      let sgn = diff_s[i];
      let dp = pm - ld3(lo(k) + L_COM);
      let nd = link_ndof(k);
      let d0 = link_dof(k) - ai.z;
      for (var rr = 0u; rr < nd; rr++) {
        let S = ldS(k, rr);
        let v = (sgn * (S.l + cross(S.a, dp))) * sc_p;
        let idx = d0 + rr;
        if (val_p.x) { clos_record_j(lr0 + 0u, g_row0 + 0u, idx, v.x); }
        if (val_p.y) { clos_record_j(lr0 + 1u, g_row0 + 1u, idx, v.y); }
        if (val_p.z) { clos_record_j(lr0 + 2u, g_row0 + 2u, idx, v.z); }
      }
    }
  }
  let dirs_p = array<vec3f, 3>(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0));
  for (var r = 0u; r < 3u; r++) {
    let sc = sc_p[r];
    if (val_p[r]) {
      wBldValid[lr0 + r] = 1u;
      wBldRowArt[lr0 + r] = art_id;
      wBldRowLA[lr0 + r] = pl;
      wBldRowLB[lr0 + r] = cl;
    }
    let phi = clos_clamp_phi(gap[r] * sc);
    art[A_CLOS_RHS + g_row0 + r] = P.beta * phi / P.dt - tgt4[r] * sc;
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
    var nsq_a = vec2f(0.0);
    for (var ii = 0u; ii < n_diff; ii++) {
      let i = n_diff - 1u - ii;
      let k = diff_l[i];
      let nd = link_ndof(k);
      for (var rr = 0u; rr < nd; rr++) {
        let w = ldS(k, rr).a;
        let a0 = dot(e1, w);
        let a1 = dot(e2, w);
        nsq_a.x += a0 * a0;
        nsq_a.y += a1 * a1;
      }
    }
    let gmax_a = max(nsq_a.x, nsq_a.y);
    let val_a = vec2<bool>(
      clos_row_norm_valid(nsq_a.x, gmax_a),
      clos_row_norm_valid(nsq_a.y, gmax_a),
    );
    let sc_a = vec2f(
      select(0.0, 1.0 / sqrt(nsq_a.x), val_a.x),
      select(0.0, 1.0 / sqrt(nsq_a.y), val_a.y),
    );
    if (any(val_a)) {
      for (var ii = 0u; ii < n_diff; ii++) {
        let i = n_diff - 1u - ii;
        let k = diff_l[i];
        let sgn = diff_s[i];
        let nd = link_ndof(k);
        let d0 = link_dof(k) - ai.z;
        for (var rr = 0u; rr < nd; rr++) {
          let w = ldS(k, rr).a;
          let idx = d0 + rr;
          if (val_a.x) { clos_record_j(lr0 + 3u, g_row0 + 3u, idx, (sgn * dot(e1, w)) * sc_a.x); }
          if (val_a.y) { clos_record_j(lr0 + 4u, g_row0 + 4u, idx, (sgn * dot(e2, w)) * sc_a.y); }
        }
      }
    }
    let err_vec = cross(ap, ac);
    let err_a = vec2f(dot(e1, err_vec), dot(e2, err_vec));
    let dirs_a = array<vec3f, 2>(e1, e2);
    for (var r = 0u; r < 2u; r++) {
      let sc = sc_a[r];
      if (val_a[r]) {
        wBldValid[lr0 + 3u + r] = 1u;
        wBldRowArt[lr0 + 3u + r] = art_id;
        wBldRowLA[lr0 + 3u + r] = pl;
        wBldRowLB[lr0 + 3u + r] = cl;
      }
      let phi = clos_clamp_phi(err_a[r] * sc);
      art[A_CLOS_RHS + g_row0 + 3u + r] = P.beta * phi / P.dt;
      let bo = bbase + (3u + r) * 4u;
      art[bo + 0u] = dirs_a[r].x; art[bo + 1u] = dirs_a[r].y; art[bo + 2u] = dirs_a[r].z; art[bo + 3u] = sc;
    }
  } else if (kind == CLOS_FIXED || (kind == CLOS_SPHERICAL && (flags & 16u) != 0u)) {
    var nsq_f = vec3f(0.0);
    for (var ii = 0u; ii < n_diff; ii++) {
      let i = n_diff - 1u - ii;
      let k = diff_l[i];
      let nd = link_ndof(k);
      for (var rr = 0u; rr < nd; rr++) {
        let w = ldS(k, rr).a;
        nsq_f += w * w;
      }
    }
    let gmax_f = max(nsq_f.x, max(nsq_f.y, nsq_f.z));
    let val_f = vec3<bool>(
      clos_row_norm_valid(nsq_f.x, gmax_f),
      clos_row_norm_valid(nsq_f.y, gmax_f),
      clos_row_norm_valid(nsq_f.z, gmax_f),
    );
    let sc_f = vec3f(
      select(0.0, 1.0 / sqrt(nsq_f.x), val_f.x),
      select(0.0, 1.0 / sqrt(nsq_f.y), val_f.y),
      select(0.0, 1.0 / sqrt(nsq_f.z), val_f.z),
    );
    if (any(val_f)) {
      for (var ii = 0u; ii < n_diff; ii++) {
        let i = n_diff - 1u - ii;
        let k = diff_l[i];
        let sgn = diff_s[i];
        let nd = link_ndof(k);
        let d0 = link_dof(k) - ai.z;
        for (var rr = 0u; rr < nd; rr++) {
          let w = (sgn * ldS(k, rr).a) * sc_f;
          let idx = d0 + rr;
          if (val_f.x) { clos_record_j(lr0 + 3u, g_row0 + 3u, idx, w.x); }
          if (val_f.y) { clos_record_j(lr0 + 4u, g_row0 + 4u, idx, w.y); }
          if (val_f.z) { clos_record_j(lr0 + 5u, g_row0 + 5u, idx, w.z); }
        }
      }
    }
    var ang_err = vec3f(0.0);
    if (kind == CLOS_FIXED) {
      let qErr = qmul(qB, qconj(qmul(qA, axB4)));
      let sgn = select(-1.0, 1.0, qErr.w >= 0.0);
      ang_err = 2.0 * sgn * qErr.xyz;
    }
    for (var r = 0u; r < 3u; r++) {
      let sc = sc_f[r];
      if (val_f[r]) {
        wBldValid[lr0 + 3u + r] = 1u;
        wBldRowArt[lr0 + 3u + r] = art_id;
        wBldRowLA[lr0 + 3u + r] = pl;
        wBldRowLB[lr0 + 3u + r] = cl;
      }
      let phi = clos_clamp_phi(ang_err[r] * sc);
      art[A_CLOS_RHS + g_row0 + 3u + r] = P.beta * phi / P.dt;
      let bo = bbase + (3u + r) * 4u;
      art[bo + 0u] = dirs_p[r].x; art[bo + 1u] = dirs_p[r].y; art[bo + 2u] = dirs_p[r].z; art[bo + 3u] = sc;
    }
  }
  clos_seed_warm_load(c, n_rows, g_row0);
}

// Fast SRAM-cached two-path ABA solve for a single valid closure row gr.
// Walks ONLY {ancestors(lA)} U {ancestors(lB)} in the backward pass (<= 2*MAXPATH steps),
// then sweeps forward reading link factors from workgroup SRAM and skipping leaf dvs stores.
fn clos_solve_gen_fast(art_id: u32, gr: u32, lA: i32, lB: i32) {
  let ai = art_info(art_id);
  let j_base = A_CLOS_J + gr * NDA;
  let y_base = A_CLOS_Y + gr * NDA;

  // Collect strictly descending unique active links along {ancestors(lA)} U {ancestors(lB)}.
  var act_l: array<u32, 2u * MAXPATH>;
  var act_u: array<array<f32, 6>, 2u * MAXPATH>;
  var p: array<SV, MAXLP>;
  var n_act = 0u;

  var curA = lA;
  var curB = lB;
  loop {
    if (curA < 0 && curB < 0) { break; }
    var l_i: i32;
    var takeA = false;
    var takeB = false;
    if (curA == curB) { l_i = curA; takeA = true; takeB = true; }
    else if (curA > curB) { l_i = curA; takeA = true; }
    else { l_i = curB; takeB = true; }
    let l = u32(l_i);
    let k = l - ai.x;
    let par = wLcPar[k];
    act_l[n_act] = l;
    p[k] = sv0();
    n_act += 1u;
    if (takeA && takeB) { curA = par; curB = -1; }
    else if (takeA) { curA = par; }
    else { curB = par; }
  }

  for (var i = 0u; i < n_act; i++) {
    let l = act_l[i];
    let k = l - ai.x;
    let nd = wLcNdof[k];
    let d0 = wLcD0[k];
    var u: array<f32, 6>;
    if (nd == 1u) {
      let S0 = SV(wLcSa[k], wLcSl[k]);
      u[0] = art[j_base + d0] - sdot(S0, p[k]);
    } else {
      for (var r = 0u; r < nd; r++) {
        u[r] = art[j_base + d0 + r] - sdot(ldS(l, r), p[k]);
      }
    }
    act_u[i] = u;

    let par = wLcPar[k];
    if (par >= 0) {
      var pp = p[k];
      if (nd == 1u) {
        let U0 = SV(wLcUa[k], wLcUl[k]);
        pp = sadd(pp, sscale(U0, wLcDi[k] * u[0]));
      } else if (nd > 1u) {
        for (var r = 0u; r < nd; r++) {
          var du = 0.0;
          for (var c = 0u; c < nd; c++) { du += ldDI(l, r, c) * u[c]; }
          pp = sadd(pp, sscale(ldU(l, r), du));
        }
      }
      let pk = u32(par) - ai.x;
      p[pk] = sadd(p[pk], fshift(pp, wLcR[k]));
    }
  }

  var dvs: array<SV, MAXLP>;
  var moved: array<bool, MAXLP>;
  var act_ptr = i32(n_act) - 1;
  for (var k = 0u; k < ai.y; k++) {
    let l = ai.x + k;
    let par = wLcPar[k];
    let pk = select(0u, u32(par) - ai.x, par >= 0);
    let p_moved = par >= 0 && moved[pk];
    let is_act = act_ptr >= 0 && act_l[u32(act_ptr)] == l;
    let u_idx = u32(max(act_ptr, 0));
    if (is_act) { act_ptr -= 1; }
    let nd = wLcNdof[k];
    if ((!is_act || nd == 0u) && !p_moved) {
      moved[k] = false;
      continue;
    }
    let d0 = wLcD0[k];
    let has_ch = atomicLoad(&wLcHasChild[k]) != 0u;
    var dv = sv0();
    if (p_moved) { dv = mshift(dvs[pk], wLcR[k]); }
    if (nd == 1u) {
      let u0 = select(0.0, act_u[u_idx][0], is_act);
      let U0 = SV(wLcUa[k], wLcUl[k]);
      let dq0 = wLcDi[k] * (u0 - sdot(U0, dv));
      art[y_base + d0] = dq0;
      if (has_ch) {
        let S0 = SV(wLcSa[k], wLcSl[k]);
        dvs[k] = sadd(dv, sscale(S0, dq0));
      }
    } else if (nd > 1u) {
      var rhs_v: array<f32, 6>;
      for (var c = 0u; c < nd; c++) {
        let uc = select(0.0, act_u[u_idx][c], is_act);
        rhs_v[c] = uc - sdot(ldU(l, c), dv);
      }
      for (var r = 0u; r < nd; r++) {
        var sum = 0.0;
        for (var c = 0u; c < nd; c++) { sum += ldDI(l, r, c) * rhs_v[c]; }
        if (has_ch) { dv = sadd(dv, sscale(ldS(l, r), sum)); }
        art[y_base + d0 + r] = sum;
      }
      if (has_ch) { dvs[k] = dv; }
    } else if (has_ch) {
      dvs[k] = dv;
    }
    moved[k] = has_ch;
  }
}

fn clos_dot_jy_sparse(blk_row_start: u32, a: u32, rb: u32) -> f32 {
  let cnt = wBldSpCnt[a];
  let yb_base = A_CLOS_Y + rb * NDA;
  var s = 0.0;
  if (cnt <= CLOS_SP_MAX) {
    let sp_base = a * CLOS_SP_MAX;
    for (var i = 0u; i < cnt; i++) {
      s += wBldSpVal[sp_base + i] * art[yb_base + wBldSpDof[sp_base + i]];
    }
  } else {
    let ja_base = A_CLOS_J + (blk_row_start + a) * NDA;
    let k0 = wBldMinK[a];
    let k1 = wBldMaxK[a];
    for (var k = k0; k <= k1; k++) {
      let ja = art[ja_base + k];
      if (ja != 0.0) { s += ja * art[yb_base + k]; }
    }
  }
  return s;
}

// Assemble symmetrized Schur complement G = J M^-1 J^T + diag(CFM) over ONLY the valid rows
// using compact sparse J lists in workgroup SRAM.
fn clos_assemble_block_G(blk_id: u32, tid: u32, wg: u32) {
  let blk = cblk_info(blk_id);
  let n = blk.row_count;
  let g_base = A_CLOS_G + blk_id * CLOS_G_STRIDE;

  // Fast coalesced clear of G + CFM on invalid diagonals.
  let nn = n * n;
  for (var i = tid; i < nn; i += wg) {
    art[g_base + i] = 0.0;
  }
  storageBarrier();
  workgroupBarrier();
  for (var a = tid; a < n; a += wg) {
    if (wBldValid[a] == 0u) {
      art[g_base + a * n + a] = F_CLOS_CFM;
    }
  }

  let m_valid = wBldValidCnt;
  let valid_tri = (m_valid * (m_valid + 1u)) >> 1u;
  for (var idx = tid; idx < valid_tri; idx += wg) {
    let pq = clos_tri_coords(idx);
    let a = wBldValidList[pq.x];
    let b = wBldValidList[pq.y];
    let ra = blk.row_start + a;
    let rb = blk.row_start + b;
    if (a == b) {
      let s0 = clos_dot_jy_sparse(blk.row_start, a, ra);
      art[g_base + a * n + a] = s0 + clos_row_cfm(blk, a);
    } else {
      let s0 = clos_dot_jy_sparse(blk.row_start, a, rb);
      let s1 = clos_dot_jy_sparse(blk.row_start, b, ra);
      let val = 0.5 * (s0 + s1);
      art[g_base + a * n + b] = val;
      art[g_base + b * n + a] = val;
    }
  }
}

fn clos_build_block(blk_id: u32, tid: u32) {
  let blk = cblk_info(blk_id);
  let n = blk.row_count;
  if (n == 0u) { return; }
  let ai_blk = art_info(blk.art_id);

  // Stage 0: coalesced clear of block J & Y rows, reset metadata, and cache primary articulation links in SRAM.
  let jy_total = n * NDA;
  let j_off0 = A_CLOS_J + blk.row_start * NDA;
  let y_off0 = A_CLOS_Y + blk.row_start * NDA;
  for (var idx = tid; idx < jy_total; idx += CLOS_WG) {
    art[j_off0 + idx] = 0.0;
    art[y_off0 + idx] = 0.0;
  }
  for (var r = tid; r < n; r += CLOS_WG) {
    wBldValid[r] = 0u;
    wBldSpCnt[r] = 0u;
    wBldMinK[r] = ai_blk.w;
    wBldMaxK[r] = 0u;
    wBldRowArt[r] = blk.art_id;
    wBldRowLA[r] = -1;
    wBldRowLB[r] = -1;
  }
  let lc_ok = ai_blk.y <= CLOS_LC_MAX;
  if (lc_ok) {
    for (var k = tid; k < ai_blk.y; k += CLOS_WG) {
      atomicStore(&wLcHasChild[k], 0u);
    }
  }
  workgroupBarrier();
  if (lc_ok) {
    for (var k = tid; k < ai_blk.y; k += CLOS_WG) {
      let l = ai_blk.x + k;
      let par = link_parent(l);
      let nd = link_ndof(l);
      wLcPar[k] = par;
      wLcNdof[k] = nd;
      wLcD0[k] = link_dof(l) - ai_blk.z;
      if (par >= 0) {
        wLcR[k] = ld3(lo(l) + L_COM) - ld3(lo(u32(par)) + L_COM);
        atomicStore(&wLcHasChild[u32(par) - ai_blk.x], 1u);
      } else {
        wLcR[k] = vec3f(0.0);
      }
      if (nd == 1u) {
        let S0 = ldS(l, 0u);
        let U0 = ldU(l, 0u);
        wLcSa[k] = S0.a; wLcSl[k] = S0.l;
        wLcUa[k] = U0.a; wLcUl[k] = U0.l;
        wLcDi[k] = art[lo(l) + L_DI];
      }
    }
  }
  storageBarrier();
  workgroupBarrier();

  // Stage 1: build sparse normalized Jacobian J, RHS, and basis for each closure in parallel.
  for (var i = tid; i < blk.clos_count; i += CLOS_WG) {
    let c = statU[SU_CORD + blk.clos_start + i];
    clos_build_rows_one(c);
  }
  storageBarrier();
  workgroupBarrier();

  // Compact valid row indices into contiguous SIMD lanes before Stage 2 ABA solves.
  if (tid == 0u) {
    var vc = 0u;
    for (var r = 0u; r < n; r++) {
      if (wBldValid[r] != 0u) {
        wBldValidList[vc] = r;
        vc += 1u;
      }
    }
    wBldValidCnt = vc;
  }
  let m_valid = workgroupUniformLoad(&wBldValidCnt);

  // Stage 2: solve Y = M^-1 J^T in parallel across ALL valid rows (skipping invalid/zero rows completely).
  for (var p = tid; p < m_valid; p += CLOS_WG) {
    let lr = wBldValidList[p];
    let gr = blk.row_start + lr;
    let art_id = wBldRowArt[lr];
    let lA = wBldRowLA[lr];
    let lB = wBldRowLB[lr];
    let fast_ok = lc_ok && art_id == blk.art_id &&
                  (lA < 0 || (u32(lA) >= ai_blk.x && u32(lA) < ai_blk.x + ai_blk.y)) &&
                  (lB < 0 || (u32(lB) >= ai_blk.x && u32(lB) < ai_blk.x + ai_blk.y));
    if (fast_ok) {
      clos_solve_gen_fast(art_id, gr, lA, lB);
    } else {
      let ai = art_info(art_id);
      var tau: array<f32, NDA>;
      var y: array<f32, NDA>;
      for (var k = 0u; k < NDA; k++) { tau[k] = select(0.0, art[A_CLOS_J + gr * NDA + k], k < ai.w); }
      art_solve_gen(art_id, &tau, &y);
      for (var k = 0u; k < ai.w; k++) { art[A_CLOS_Y + gr * NDA + k] = y[k]; }
    }
  }
  storageBarrier();
  workgroupBarrier();

  // Stage 3: sparse Schur complement G = J M^-1 J^T assembly.
  clos_assemble_block_G(blk_id, tid, CLOS_WG);
}
`;
  }
  // Global fallback for blocks with MAX_BLOCK_ROWS > 120.
  return /* wgsl */ `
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
    let gr = g_row0;
    if (valid) {
      for (var k = 0u; k < ai.w; k++) { tau[k] *= sc; }
      art_solve_gen(art_id, &tau, &y);
      for (var k = 0u; k < ai.w; k++) { art[A_CLOS_J + gr * NDA + k] = tau[k]; art[A_CLOS_Y + gr * NDA + k] = y[k]; }
    } else {
      for (var k = 0u; k < ai.w; k++) { art[A_CLOS_J + gr * NDA + k] = 0.0; art[A_CLOS_Y + gr * NDA + k] = 0.0; }
    }
    let phi = clos_clamp_phi((dist - rB4.w) * sc);
    art[A_CLOS_RHS + gr] = P.beta * phi / P.dt - dot(dir, tgt4.xyz) * sc;
    art[bbase + 0u] = dir.x; art[bbase + 1u] = dir.y; art[bbase + 2u] = dir.z; art[bbase + 3u] = sc;
    return;
  }

  if (kind == CLOS_PRISMATIC) {
    let ap = qrot(qA, axA4.xyz);
    var e1 = cross(ap, vec3f(1.0, 0.0, 0.0));
    if (dot(e1, e1) < 1e-6) { e1 = cross(ap, vec3f(0.0, 1.0, 0.0)); }
    e1 = normalize(e1);
    let e2 = cross(ap, e1);
    var Jp: array<f32, JDIM>;
    for (var k = 0u; k < JDIM; k++) { Jp[k] = 0.0; }
    if (cl >= 0) { add_gen_jac(u32(cl), pm, 1.0, e1, e2, ap, ai.z, &Jp); }
    if (pl >= 0) { add_gen_jac(u32(pl), pm, -1.0, e1, e2, ap, ai.z, &Jp); }
    let err_pr = array<f32, 2>(dot(e1, gap), dot(e2, gap));
    let dirs_pr = array<vec3f, 2>(e1, e2);
    var gmax_pr = 0.0;
    var nsq_pr: array<f32, 2>;
    for (var r = 0u; r < 2u; r++) {
      var s = 0.0;
      for (var k = 0u; k < ai.w; k++) { let v = Jp[r * NDA + k]; s += v * v; }
      nsq_pr[r] = s;
      gmax_pr = max(gmax_pr, s);
    }
    for (var r = 0u; r < 2u; r++) {
      let valid = clos_row_norm_valid(nsq_pr[r], gmax_pr);
      let sc = select(0.0, 1.0 / sqrt(nsq_pr[r]), valid);
      let gr = g_row0 + r;
      if (valid) {
        var tau: array<f32, NDA>;
        var y: array<f32, NDA>;
        for (var k = 0u; k < NDA; k++) { tau[k] = select(0.0, Jp[r * NDA + k] * sc, k < ai.w); }
        art_solve_gen(art_id, &tau, &y);
        for (var k = 0u; k < ai.w; k++) { art[A_CLOS_J + gr * NDA + k] = tau[k]; art[A_CLOS_Y + gr * NDA + k] = y[k]; }
      } else {
        for (var k = 0u; k < ai.w; k++) { art[A_CLOS_J + gr * NDA + k] = 0.0; art[A_CLOS_Y + gr * NDA + k] = 0.0; }
      }
      let phi = clos_clamp_phi(err_pr[r] * sc);
      art[A_CLOS_RHS + gr] = P.beta * phi / P.dt;
      let bo = bbase + r * 4u;
      art[bo + 0u] = dirs_pr[r].x; art[bo + 1u] = dirs_pr[r].y; art[bo + 2u] = dirs_pr[r].z; art[bo + 3u] = sc;
    }
    let ex = vec3f(1.0, 0.0, 0.0);
    let ey = vec3f(0.0, 1.0, 0.0);
    let ez = vec3f(0.0, 0.0, 1.0);
    var Ja: array<f32, JDIM>;
    for (var k = 0u; k < JDIM; k++) { Ja[k] = 0.0; }
    if (cl >= 0) {
      add_gen_ang(u32(cl), 1.0, ex, ey, ai.z, &Ja);
      var l = cl;
      loop {
        if (l < 0) { break; }
        let ku = u32(l);
        for (var rr = 0u; rr < link_ndof(ku); rr++) { Ja[2u * NDA + link_dof(ku) + rr - ai.z] += dot(ez, ldS(ku, rr).a); }
        l = link_parent(ku);
      }
    }
    if (pl >= 0) {
      add_gen_ang(u32(pl), -1.0, ex, ey, ai.z, &Ja);
      var l = pl;
      loop {
        if (l < 0) { break; }
        let ku = u32(l);
        for (var rr = 0u; rr < link_ndof(ku); rr++) { Ja[2u * NDA + link_dof(ku) + rr - ai.z] -= dot(ez, ldS(ku, rr).a); }
        l = link_parent(ku);
      }
    }
    let qErr = qmul(qB, qconj(qmul(qA, axB4)));
    let sgn = select(-1.0, 1.0, qErr.w >= 0.0);
    let ang_err = 2.0 * sgn * qErr.xyz;
    let dirs_a = array<vec3f, 3>(ex, ey, ez);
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
      let gr = g_row0 + 2u + r;
      if (valid) {
        var tau: array<f32, NDA>;
        var y: array<f32, NDA>;
        for (var k = 0u; k < NDA; k++) { tau[k] = select(0.0, Ja[r * NDA + k] * sc, k < ai.w); }
        art_solve_gen(art_id, &tau, &y);
        for (var k = 0u; k < ai.w; k++) { art[A_CLOS_J + gr * NDA + k] = tau[k]; art[A_CLOS_Y + gr * NDA + k] = y[k]; }
      } else {
        for (var k = 0u; k < ai.w; k++) { art[A_CLOS_J + gr * NDA + k] = 0.0; art[A_CLOS_Y + gr * NDA + k] = 0.0; }
      }
      let phi = clos_clamp_phi(ang_err[r] * sc);
      art[A_CLOS_RHS + gr] = P.beta * phi / P.dt;
      let bo = bbase + (2u + r) * 4u;
      art[bo + 0u] = dirs_a[r].x; art[bo + 1u] = dirs_a[r].y; art[bo + 2u] = dirs_a[r].z; art[bo + 3u] = sc;
    }
    clos_seed_warm_load(c, n_rows, g_row0);
    return;
  }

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
    for (var k = 0u; k < ai.w; k++) { let v = Jp[r * NDA + k]; s += v * v; }
    nsq_p[r] = s;
    gmax_p = max(gmax_p, s);
  }
  let dirs_p = array<vec3f, 3>(ex, ey, ez);
  for (var r = 0u; r < 3u; r++) {
    let valid = clos_row_norm_valid(nsq_p[r], gmax_p);
    let sc = select(0.0, 1.0 / sqrt(nsq_p[r]), valid);
    let gr = g_row0 + r;
    if (valid) {
      var tau: array<f32, NDA>;
      var y: array<f32, NDA>;
      for (var k = 0u; k < NDA; k++) { tau[k] = select(0.0, Jp[r * NDA + k] * sc, k < ai.w); }
      art_solve_gen(art_id, &tau, &y);
      for (var k = 0u; k < ai.w; k++) { art[A_CLOS_J + gr * NDA + k] = tau[k]; art[A_CLOS_Y + gr * NDA + k] = y[k]; }
    } else {
      for (var k = 0u; k < ai.w; k++) { art[A_CLOS_J + gr * NDA + k] = 0.0; art[A_CLOS_Y + gr * NDA + k] = 0.0; }
    }
    let phi = clos_clamp_phi(gap[r] * sc);
    art[A_CLOS_RHS + gr] = P.beta * phi / P.dt - tgt4[r] * sc;
    let bo = bbase + r * 4u;
    art[bo + 0u] = dirs_p[r].x; art[bo + 1u] = dirs_p[r].y; art[bo + 2u] = dirs_p[r].z; art[bo + 3u] = sc;
  }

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
      let gr = g_row0 + 3u + r;
      if (valid) {
        var tau: array<f32, NDA>;
        var y: array<f32, NDA>;
        for (var k = 0u; k < NDA; k++) { tau[k] = select(0.0, Ja[r * NDA + k] * sc, k < ai.w); }
        art_solve_gen(art_id, &tau, &y);
        for (var k = 0u; k < ai.w; k++) { art[A_CLOS_J + gr * NDA + k] = tau[k]; art[A_CLOS_Y + gr * NDA + k] = y[k]; }
      } else {
        for (var k = 0u; k < ai.w; k++) { art[A_CLOS_J + gr * NDA + k] = 0.0; art[A_CLOS_Y + gr * NDA + k] = 0.0; }
      }
      let phi = clos_clamp_phi(err_a[r] * sc);
      art[A_CLOS_RHS + gr] = P.beta * phi / P.dt;
      let bo = bbase + (3u + r) * 4u;
      art[bo + 0u] = dirs_a[r].x; art[bo + 1u] = dirs_a[r].y; art[bo + 2u] = dirs_a[r].z; art[bo + 3u] = sc;
    }
  } else if (kind == CLOS_FIXED || (kind == CLOS_SPHERICAL && (flags & 16u) != 0u)) {
    var Ja: array<f32, JDIM>;
    for (var k = 0u; k < JDIM; k++) { Ja[k] = 0.0; }
    if (cl >= 0) {
      add_gen_ang(u32(cl), 1.0, ex, ey, ai.z, &Ja);
      var l = cl;
      loop {
        if (l < 0) { break; }
        let ku = u32(l);
        for (var rr = 0u; rr < link_ndof(ku); rr++) { Ja[2u * NDA + link_dof(ku) + rr - ai.z] += dot(ez, ldS(ku, rr).a); }
        l = link_parent(ku);
      }
    }
    if (pl >= 0) {
      add_gen_ang(u32(pl), -1.0, ex, ey, ai.z, &Ja);
      var l = pl;
      loop {
        if (l < 0) { break; }
        let ku = u32(l);
        for (var rr = 0u; rr < link_ndof(ku); rr++) { Ja[2u * NDA + link_dof(ku) + rr - ai.z] -= dot(ez, ldS(ku, rr).a); }
        l = link_parent(ku);
      }
    }
    var ang_err = vec3f(0.0);
    if (kind == CLOS_FIXED) {
      let qErr = qmul(qB, qconj(qmul(qA, axB4)));
      let sgn = select(-1.0, 1.0, qErr.w >= 0.0);
      ang_err = 2.0 * sgn * qErr.xyz;
    }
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
      let gr = g_row0 + 3u + r;
      if (valid) {
        var tau: array<f32, NDA>;
        var y: array<f32, NDA>;
        for (var k = 0u; k < NDA; k++) { tau[k] = select(0.0, Ja[r * NDA + k] * sc, k < ai.w); }
        art_solve_gen(art_id, &tau, &y);
        for (var k = 0u; k < ai.w; k++) { art[A_CLOS_J + gr * NDA + k] = tau[k]; art[A_CLOS_Y + gr * NDA + k] = y[k]; }
      } else {
        for (var k = 0u; k < ai.w; k++) { art[A_CLOS_J + gr * NDA + k] = 0.0; art[A_CLOS_Y + gr * NDA + k] = 0.0; }
      }
      let phi = clos_clamp_phi(ang_err[r] * sc);
      art[A_CLOS_RHS + gr] = P.beta * phi / P.dt;
      let bo = bbase + (3u + r) * 4u;
      art[bo + 0u] = dirs_p[r].x; art[bo + 1u] = dirs_p[r].y; art[bo + 2u] = dirs_p[r].z; art[bo + 3u] = sc;
    }
  }
  clos_seed_warm_load(c, n_rows, g_row0);
}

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
        if (ja != 0.0) { s0 = fma(ja, art[ya_base + k], s0); }
      }
      art[g_base + a * n + a] = s0 + clos_row_cfm(blk, a);
    } else {
      let jb_base = A_CLOS_J + rb * NDA;
      let yb_base = A_CLOS_Y + rb * NDA;
      var s0 = 0.0;
      var s1 = 0.0;
      for (var k = 0u; k < ai.w; k++) {
        let ja = art[ja_base + k];
        if (ja != 0.0) { s0 = fma(ja, art[yb_base + k], s0); }
        let ya = art[ya_base + k];
        if (ya != 0.0) { s1 = fma(art[jb_base + k], ya, s1); }
      }
      let val = 0.5 * (s0 + s1);
      art[g_base + a * n + b] = val;
      art[g_base + b * n + a] = val;
    }
  }
}

fn clos_build_block(blk_id: u32, tid: u32) {
  let blk = cblk_info(blk_id);
  for (var i = tid; i < blk.clos_count; i += CLOS_WG) {
    let c = statU[SU_CORD + blk.clos_start + i];
    clos_build_one(c);
  }
  storageBarrier();
  workgroupBarrier();
  clos_assemble_block_G(blk_id, tid, CLOS_WG);
}
`;
}

function closureSramSolverWGSL(cfg) {
  const useGlobalG = (cfg.MAX_BLOCK_ROWS ?? 1) > CLOS_SRAM_MAX_ROWS;
  if (!useGlobalG) {
    return /* wgsl */ `
var<workgroup> wClosL: array<f32, CLOS_TRI_STRIDE>;
var<workgroup> wClosDiag: array<f32, MAX_BLOCK_ROWS>;
var<workgroup> wClosCand: array<u32, MAX_BLOCK_ROWS>;
var<workgroup> wClosLive: array<u32, MAX_BLOCK_ROWS>;
var<workgroup> wClosInvD: array<f32, MAX_BLOCK_ROWS>;
var<workgroup> wClosLam: array<f32, MAX_BLOCK_ROWS>;
var<workgroup> wClosCandCnt: u32;
var<workgroup> wClosLiveCnt: u32;
var<workgroup> wClosAnyPos: u32;
var<workgroup> wClosPiv: f32;

fn clos_solve_block_sram(blk_id: u32, tid: u32, vel_pass: bool) {
  let blk = cblk_info(blk_id);
  let n = blk.row_count;
  let ai = art_info(blk.art_id);
  let g_base = A_CLOS_G + blk_id * CLOS_G_STRIDE;

  // Stage original diagonals into SRAM in parallel.
  for (var a = tid; a < n; a += CLOS_WG) {
    wClosDiag[a] = art[g_base + a * n + a];
  }
  workgroupBarrier();

  // Candidate-compacted right-looking rank-floored Cholesky 100% in packed workgroup SRAM.
  // Rank-1 Schur updates run across all CLOS_WG lanes with zero serial reduction chains and
  // identical subtraction order to left-looking Cholesky.
  var shift = 0.0;
  for (var attempt = 0u; attempt < 2u; attempt++) {
    if (tid == 0u) {
      var cc = 0u;
      var any_pos = 0u;
      for (var a = 0u; a < n; a++) {
        let raw_diag = wClosDiag[a];
        if (raw_diag > 0.0) { any_pos = 1u; }
        let diag_a = raw_diag + shift * abs(raw_diag);
        let floor_val = max(max(F_CLOS_CFM, abs(diag_a) * F_CLOS_RANK_FLOOR), 1e-30);
        if (diag_a > floor_val) {
          wClosCand[cc] = a;
          cc += 1u;
        }
      }
      wClosCandCnt = cc;
      wClosLiveCnt = 0u;
      wClosAnyPos = any_pos;
    }
    let cand_cnt = workgroupUniformLoad(&wClosCandCnt);

    if (cand_cnt > 0u) {
      let cand_tri = (cand_cnt * (cand_cnt + 1u)) >> 1u;
      for (var idx = tid; idx < cand_tri; idx += CLOS_WG) {
        let ab = clos_tri_coords(idx);
        let oa = wClosCand[ab.x];
        let ob = wClosCand[ab.y];
        var v = art[g_base + oa * n + ob];
        if (ab.x == ab.y && shift > 0.0) { v = v + shift * abs(v); }
        wClosL[idx] = v;
      }
      workgroupBarrier();

      for (var b = 0u; b < cand_cnt; b++) {
        let b_row = (b * (b + 1u)) >> 1u;
        if (tid == 0u) {
          let orig_b = wClosCand[b];
          let raw_diag = wClosDiag[orig_b];
          let diag_b = raw_diag + shift * abs(raw_diag);
          let floor_val = max(max(F_CLOS_CFM, abs(diag_b) * F_CLOS_RANK_FLOOR), 1e-30);
          let sum = wClosL[b_row + b];
          if (sum > floor_val) {
            let piv = sqrt(sum);
            let m_prev = wClosLiveCnt;
            wClosL[b_row + b] = piv;
            wClosLive[m_prev] = b;
            wClosInvD[m_prev] = piv;
            wClosLiveCnt = m_prev + 1u;
            wClosPiv = piv;
          } else {
            wClosL[b_row + b] = -1.0;
            wClosPiv = -1.0;
          }
        }
        let piv = workgroupUniformLoad(&wClosPiv);
        if (piv > 0.0) {
          let inv_piv = 1.0 / piv;
          let rem = cand_cnt - 1u - b;
          // Scale column b below diagonal and cache in wClosLam[0..rem-1] (unused during Cholesky).
          for (var i = tid; i < rem; i += CLOS_WG) {
            let a = b + 1u + i;
            let off = ((a * (a + 1u)) >> 1u) + b;
            let l_ab = wClosL[off] * inv_piv;
            wClosL[off] = l_ab;
            wClosLam[i] = l_ab;
          }
          workgroupBarrier();
          // Parallel rank-1 Schur update over the entire remaining lower triangle.
          let rem_tri = (rem * (rem + 1u)) >> 1u;
          for (var idx = tid; idx < rem_tri; idx += CLOS_WG) {
            let pq = clos_tri_coords(idx);
            let l_pb = wClosLam[pq.x];
            let l_qb = wClosLam[pq.y];
            if (l_pb != 0.0 && l_qb != 0.0) {
              let a = b + 1u + pq.x;
              let c = b + 1u + pq.y;
              wClosL[((a * (a + 1u)) >> 1u) + c] -= l_pb * l_qb;
            }
          }
          workgroupBarrier();
        }
      }
    }

    let act = workgroupUniformLoad(&wClosLiveCnt);
    let pos = workgroupUniformLoad(&wClosAnyPos);
    if (act > 0u || pos == 0u || F_CLOS_PIVOT_SHIFT <= 0.0) { break; }
    shift = F_CLOS_PIVOT_SHIFT;
  }

  let m_live = workgroupUniformLoad(&wClosLiveCnt);

  // Reuse wClosDiag as full-row lambda buffer (zeroed for dead rows) and compute RHS ONLY for live pivots.
  for (var a = tid; a < n; a += CLOS_WG) {
    wClosDiag[a] = 0.0;
  }
  for (var p = tid; p < m_live; p += CLOS_WG) {
    let a = wClosCand[wClosLive[p]];
    let ra = blk.row_start + a;
    let ja_base = A_CLOS_J + ra * NDA;
    var jv = 0.0;
    for (var k = 0u; k < ai.w; k++) {
      let jk = art[ja_base + k];
      if (jk != 0.0) { jv += jk * art[A_QDH + ai.z + k]; }
    }
    let bias = select(art[A_CLOS_RHS + ra], 0.0, vel_pass);
    wClosLam[p] = -(jv + bias);
  }
  workgroupBarrier();

  // Parallel column-oriented forward solve L y = rhs over ONLY the m_live pivots (exact subtraction order).
  for (var q = 0u; q < m_live; q++) {
    if (tid == 0u) {
      let yq = wClosLam[q] / wClosInvD[q];
      wClosLam[q] = yq;
      wClosPiv = yq;
    }
    let yq = workgroupUniformLoad(&wClosPiv);
    if (yq != 0.0) {
      let col_q = wClosLive[q];
      for (var p = q + 1u + tid; p < m_live; p += CLOS_WG) {
        let ic_p = wClosLive[p];
        wClosLam[p] -= wClosL[((ic_p * (ic_p + 1u)) >> 1u) + col_q] * yq;
      }
      workgroupBarrier();
    }
  }

  // Exact backward solve L^T lam = y over ONLY the m_live pivots (preserves exact summation order).
  if (tid == 0u) {
    var live_row: array<u32, MAX_BLOCK_ROWS>;
    var lam_loc: array<f32, MAX_BLOCK_ROWS>;
    for (var p = 0u; p < m_live; p++) {
      let ic = wClosLive[p];
      live_row[p] = (ic * (ic + 1u)) >> 1u;
      lam_loc[p] = wClosLam[p];
    }
    for (var ii = 0u; ii < m_live; ii++) {
      let p = m_live - 1u - ii;
      let ic_a = wClosLive[p];
      var sum = lam_loc[p];
      for (var q = p + 1u; q < m_live; q++) {
        let lq = lam_loc[q];
        if (lq != 0.0) { sum -= wClosL[live_row[q] + ic_a] * lq; }
      }
      let lp = sum / wClosInvD[p];
      lam_loc[p] = lp;
      wClosLam[p] = lp;
      wClosDiag[wClosCand[ic_a]] = lp;
    }
  }
  workgroupBarrier();

  // Parallel velocity update over ONLY the m_live independent rows.
  for (var k = tid; k < ai.w; k += CLOS_WG) {
    var dqd = 0.0;
    for (var p = 0u; p < m_live; p++) {
      let lp = wClosLam[p];
      if (lp != 0.0) {
        let ra = blk.row_start + wClosCand[wClosLive[p]];
        dqd += art[A_CLOS_Y + ra * NDA + k] * lp;
      }
    }
    art[A_QDH + ai.z + k] += dqd;
  }
  // Persist full-row lambdas and mark all diagonals -1.0 before writing the live lower triangle of L.
  for (var a = tid; a < n; a += CLOS_WG) {
    let ra = blk.row_start + a;
    if (vel_pass) {
      art[A_CLOS_VLAM + ra] = wClosDiag[a];
    } else {
      art[A_CLOS_LAM + ra] = wClosDiag[a];
    }
    art[g_base + a * n + a] = -1.0;
  }
  storageBarrier();
  workgroupBarrier();
  // Write ONLY the m_live x m_live live lower triangle back to art[g_base] (solve.js reads live diagonals > 0).
  let live_tri = (m_live * (m_live + 1u)) >> 1u;
  for (var idx = tid; idx < live_tri; idx += CLOS_WG) {
    let pq = clos_tri_coords(idx);
    let ic_a = wClosLive[pq.x];
    let ic_b = wClosLive[pq.y];
    let orig_a = wClosCand[ic_a];
    let orig_b = wClosCand[ic_b];
    art[g_base + orig_a * n + orig_b] = wClosL[clos_tri(ic_a, ic_b)];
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
var<workgroup> wClosLive: array<u32, MAX_BLOCK_ROWS>;
var<workgroup> wClosInvD: array<f32, MAX_BLOCK_ROWS>;
var<workgroup> wClosLiveCnt: u32;
var<workgroup> wClosAnyPos: u32;
var<workgroup> wClosPiv: f32;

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
      let jk = art[ja_base + k];
      if (jk != 0.0) { jv = fma(jk, art[A_QDH + ai.z + k], jv); }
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
      wClosLiveCnt = 0u;
      wClosAnyPos = 0u;
    }
    workgroupBarrier();

    for (var b = 0u; b < n; b++) {
      if (tid == 0u) {
        let raw_diag = wClosDiag[b];
        if (raw_diag > 0.0) { wClosAnyPos = 1u; }
        let diag_b = raw_diag + shift * abs(raw_diag);
        let floor_val = max(max(F_CLOS_CFM, abs(diag_b) * F_CLOS_RANK_FLOOR), 1e-30);
        if (diag_b > floor_val) {
          let m_prev = wClosLiveCnt;
          var sum = diag_b;
          for (var p = 0u; p < m_prev; p++) {
            let v = art[g_base + b * n + wClosLive[p]];
            sum = fma(-v, v, sum);
          }
          if (sum > floor_val) {
            let piv = sqrt(sum);
            let inv_p = 1.0 / piv;
            art[g_base + b * n + b] = piv;
            wClosLive[m_prev] = b;
            wClosInvD[m_prev] = inv_p;
            wClosLiveCnt = m_prev + 1u;
            wClosPiv = inv_p;
          } else {
            art[g_base + b * n + b] = -1.0;
            wClosPiv = -1.0;
          }
        } else {
          art[g_base + b * n + b] = -1.0;
          wClosPiv = -1.0;
        }
      }
      storageBarrier();
      workgroupBarrier();

      let inv_piv = wClosPiv;
      if (inv_piv > 0.0) {
        let m_prev = wClosLiveCnt - 1u;
        for (var a = b + 1u + tid; a < n; a += CLOS_WG) {
          var sum = art[g_base + a * n + b];
          for (var p = 0u; p < m_prev; p++) {
            let k = wClosLive[p];
            let lbk = art[g_base + b * n + k];
            if (lbk != 0.0) {
              sum = fma(-art[g_base + a * n + k], lbk, sum);
            }
          }
          art[g_base + a * n + b] = sum * inv_piv;
        }
        storageBarrier();
      }
      workgroupBarrier();
    }

    let act = workgroupUniformLoad(&wClosLiveCnt);
    let pos = workgroupUniformLoad(&wClosAnyPos);
    if (act > 0u || pos == 0u || F_CLOS_PIVOT_SHIFT <= 0.0) { break; }
    shift = F_CLOS_PIVOT_SHIFT;
  }

  let m_live = workgroupUniformLoad(&wClosLiveCnt);

  // Forward solve L y = rhs, then backward solve L^T lam = y over ONLY the m_live pivots (lane 0).
  if (tid == 0u) {
    for (var p = 0u; p < m_live; p++) {
      let a = wClosLive[p];
      var sum = wClosRhs[a];
      for (var q = 0u; q < p; q++) {
        let k = wClosLive[q];
        sum = fma(-art[g_base + a * n + k], wClosLam[k], sum);
      }
      wClosLam[a] = sum * wClosInvD[p];
    }
    for (var ii = 0u; ii < m_live; ii++) {
      let p = m_live - 1u - ii;
      let a = wClosLive[p];
      let la = wClosLam[a] * wClosInvD[p];
      wClosLam[a] = la;
      for (var q = 0u; q < p; q++) {
        let k = wClosLive[q];
        wClosLam[k] = fma(-art[g_base + a * n + k], la, wClosLam[k]);
      }
    }
  }
  workgroupBarrier();

  for (var k = tid; k < ai.w; k += CLOS_WG) {
    var dqd = 0.0;
    for (var p = 0u; p < m_live; p++) {
      let a = wClosLive[p];
      let la = wClosLam[a];
      if (la != 0.0) {
        let ra = blk.row_start + a;
        dqd = fma(art[A_CLOS_Y + ra * NDA + k], la, dqd);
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
    closureBuildSramWGSL(cfg) +
    /* wgsl */ `
@compute @workgroup_size(CLOS_WG)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32) {
  let blk_id = wid.x;
  if (blk_id >= NCLOS_BLOCKS) { return; }
  clos_build_block(blk_id, tid);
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
    closureBuildSramWGSL(cfg) +
    closureSramSolverWGSL(cfg) +
    /* wgsl */ `
var<workgroup> wBlockActive: atomic<u32>;

@compute @workgroup_size(CLOS_WG)
fn build_closures(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) tid: u32) {
  let blk_id = wid.x;
  if (blk_id >= NCLOS_BLOCKS) { return; }
  clos_build_block(blk_id, tid);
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
