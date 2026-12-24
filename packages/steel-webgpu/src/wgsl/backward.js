// WGSL compute kernels for Differentiability (Implicit Active-Set Adjoint / Backward Pass):
//   - tapeCaptureWGSL(C): records the active-set endpoint tape at the end of a forward
//     substep (body poses/twists, articulation q/qd/targets, active contacts with normal &
//     tangent frames, impulses, and sticking/sliding/bilateral classification).
//   - backwardAdjointWGSL(C): classifies active rows, assembles the equilibrated active-set
//     adjoint system (normal + sticking/sliding Coulomb friction + bilateral closure rows)
//     with a small diagonal floor for redundant constraints, solves for row multipliers z, and
//     pulls upstream cotangents back to initial velocities, joint forces, PD targets, and
//     body wrenches.
//
// Ported from steel-metal commits 2afa45a (PR #53), 282031a (PR #89), 6d9f689 (PR #90),
// and 15ddbeb.

import { ARTICULATED_ADJOINT } from './articulatedAdjoint.js';
import { ART } from '../artwgsl.js';
import { tapeBufferLayout } from '../backward.js';
import { HEADER, BODY } from './common.js';

const DEFAULT_TAPE_CONSTS = tapeBufferLayout().constants;

const FALLBACK_SCENE_CONSTS = {
  NB: 64,
  NA: 1,
  NL: 1,
  ND: 64,
  NDA: 12,
  JM: 6,
  MAXLP: 12,
  MAXPATH: 12,
  ROWS: 24,
  ANG_ART: 0,
  NS: 0,
  SF_BODY: 0,
  SF_SHAPE: 0,
  P_SHAPE: 0,
  SF_LINK: 0,
  SF_DOF: 0,
  SU_ART: 0,
  SU_LINK: 0,
  SU_ACON: 0,
  S_META: 0,
  S_USTART: 0,
  S_RUNIT: 0,
  S_UKEY: 0,
  A_Q: 0,
  A_QD: 64,
  A_QDH: 128,
  A_TGT: 192,
  A_TGTV: 256,
  A_BF: 320,
  A_JF: 384,
  A_DRV: 448,
  A_LIM: 512,
  A_VLG: 640,
  A_VSC: 704,
  A_FRIC: 768,
  A_LINK: 896,
  DRIVE_ROWS: 0,
  FUSE_VLIM: 1,
  F_CFM: 0,
  F_SPEC: 1,
  EXTRA: 0,
  PO: 0,
  PATCH: 0,
  VLIM_ON: 0,
  VLIM_FREE: 0,
  JFL: 0,
  DRIVE_SCALED: 0,
  HERTZ: 0,
  F_CONTACT_HERTZ: 0,
  F_CONTACT_DAMPING: 1,
  SAMPLE_SUBSTEPS: 1,
  VELITERS: 0,
  COMPL: 0,
  CO: 23,
  DIFF_TAPE: 0,
  DDIFF: 25,
  A_DENSE: 0,
  DPS: 49,
  MAXDENSE: 1,
  A_HINV: 0,
  A_JFL: 0,
  SF_MIMIC: 0,
  NLOOP: 0,
  NMIMIC: 0,
  DIRECT_CLOSURE: 0,
  JT_FIXED: 3,
  JT_DISTANCE: 5,
};

function mergeTapeConstants(C) {
  return { ...FALLBACK_SCENE_CONSTS, ...DEFAULT_TAPE_CONSTS, ...C };
}

const TAPE_BINDINGS = /* wgsl */ `
struct TapeControl {
  step_index: u32,
  row_count: u32,
  body_count: u32,
  dof_count: u32,
  dt: f32,
  reg: f32,
  flags: u32,
  pad: u32,
};

@group(2) @binding(0) var<storage, read_write> tapeF: array<f32>;
@group(2) @binding(1) var<storage, read_write> tapeU: array<u32>;
@group(2) @binding(2) var<storage, read_write> adjointF: array<f32>;
@group(2) @binding(3) var<uniform> tapeCtrl: TapeControl;
`;

const TAPE_HELPERS = /* wgsl */ `
const TAPE_CLASS_INACTIVE: u32 = 0u;
const TAPE_CLASS_NORMAL: u32 = 1u;
const TAPE_CLASS_STICKING: u32 = 2u;
const TAPE_CLASS_SLIDING: u32 = 3u;
const TAPE_CLASS_BILATERAL: u32 = 4u;

const TAPE_ROW_NORMAL: u32 = 0u;
const TAPE_ROW_T1: u32 = 1u;
const TAPE_ROW_T2: u32 = 2u;
const TAPE_ROW_CLOSURE: u32 = 3u;
const TAPE_ROW_DOF_LIM: u32 = 7u;
const TAPE_ROW_DOF_VLIM: u32 = 8u;
const TAPE_ROW_DOF_FRIC: u32 = 9u;
const TAPE_ROW_FREE_VLIM: u32 = 10u;
const TAPE_ROW_MIMIC: u32 = 11u;
const TAPE_ROW_LOOP_POS: u32 = 12u;
const TAPE_ROW_LOOP_ANG: u32 = 13u;
const TAPE_ROW_LOOP_SLIDE: u32 = 14u;  // across a slide axis carried by the parent
const TAPE_ROW_LOOP_HINGE: u32 = 15u;  // across a hinge axis carried by the parent

fn tape_step_fbase(step: u32) -> u32 {
  return min(step, TAPE_MAX_STEPS - 1u) * TAPE_STEP_FLOATS;
}

fn tape_step_ubase(step: u32) -> u32 {
  return min(step, TAPE_MAX_STEPS - 1u) * TAPE_STEP_UINTS;
}

fn tape_body_offset(step: u32, b: u32) -> u32 {
  return tape_step_fbase(step) + TAPE_OFF_BODIES + b * TAPE_BODY_FLOATS;
}

fn tape_dof_offset(step: u32, d: u32) -> u32 {
  return tape_step_fbase(step) + TAPE_OFF_DOFS + d * TAPE_DOF_FLOATS;
}

fn tape_row_foffset(step: u32, r: u32) -> u32 {
  return tape_step_fbase(step) + TAPE_OFF_ROWS + r * TAPE_ROW_FLOATS;
}

fn tape_row_uoffset(step: u32, r: u32) -> u32 {
  return tape_step_ubase(step) + TAPE_U_HDR + r * TAPE_U_ROW_STRIDE;
}

fn adj_row_offset(r: u32) -> u32 {
  return ADJ_OFF_ROWS + r * ADJ_ROW_STRIDE;
}
`;

// ---------------------------------------------------------------------------
// 1. Forward-Pass Endpoint Tape Capture WGSL (`tapeCaptureWGSL`)
// ---------------------------------------------------------------------------

export function tapeCaptureWGSL(C0 = {}) {
  const C = mergeTapeConstants(C0);

  return (
    HEADER(C, ['statF', 'poses', 'vel', 'sched', 'rows', 'art']) +
    BODY +
    TAPE_BINDINGS +
    TAPE_HELPERS +
    /* wgsl */ `
// Capture body poses (pos + quat), COM twists (lin + ang), and post-solve DOF flags
// (bit 0: row-drive saturation; bit 3: slipping load-dependent joint friction) at end of substep.
@compute @workgroup_size(64)
fn tape_capture_bodies(@builtin(global_invocation_id) gid: vec3u) {
  let idx = gid.x;
  let nBodies = min(tapeCtrl.body_count, min(NB, TAPE_MAX_BODIES));
  let nDofs = min(tapeCtrl.dof_count, min(ND, TAPE_MAX_DOFS));
  if (idx == 0u) {
    let ub = tape_step_ubase(tapeCtrl.step_index);
    tapeU[ub + 2u] = nBodies;
  }
  if (idx < nDofs) {
    var flags = 0u;
    if (DRIVE_ROWS == 1u) {
      let dr = statF[SF_DOF + idx * 5u];
      let mx = dr.w * tapeCtrl.dt;
      if ((dr.y > 0.0 || dr.z > 0.0) && dr.w > 0.0 && abs(art[A_DRV + idx]) >= mx * (1.0 - 1e-5)) {
        flags |= 1u;
      }
    }
    // Slipping load-dependent joint friction depends on transmitted free-motion force; sticking is exact.
    if (JFL == 1u) {
      let loadCoef = statF[SF_DOF + idx * 5u + 3u].w;
      if (loadCoef > 0.0) {
        let pv = statF[SF_DOF + idx * 5u + 2u];
        let fr = pv.y${C.A_BRAKE === undefined ? '' : ' + art[A_BRAKE + idx]'} + art[A_JFL + idx];
        let limFric = fr * tapeCtrl.dt;
        if (limFric > F_TAPE_ACTIVE_EPS && abs(art[A_FRIC + idx]) >= (1.0 - F_TAPE_SLIDE_EPS) * limFric) {
          flags |= 8u;
        }
      }
    }
    let di = tape_dof_offset(tapeCtrl.step_index, idx);
    tapeF[di + 7u] = f32(flags);
    tapeF[di + 8u] = art[A_QD + idx];
  }
  if (idx >= nBodies) { return; }
  let b = idx;

  let p = poses[b * 2u];
  let q = poses[b * 2u + 1u];
  var v = vel[b * 2u];
  var w = vel[b * 2u + 1u];
  if (body_kind(i32(b)) == 2u && body_link(i32(b)) >= 0) {
    let lv = A_LINK + 268u * u32(body_link(i32(b))) + 147u;
    w = vec4f(art[lv], art[lv+1u], art[lv+2u], 0.0);
    v = vec4f(art[lv+3u], art[lv+4u], art[lv+5u], 0.0);
  }

  let off = tape_body_offset(tapeCtrl.step_index, b);
  tapeF[off + 0u] = p.x;
  tapeF[off + 1u] = p.y;
  tapeF[off + 2u] = p.z;
  tapeF[off + 3u] = q.x;
  tapeF[off + 4u] = q.y;
  tapeF[off + 5u] = q.z;
  tapeF[off + 6u] = q.w;
  tapeF[off + 7u] = v.x;
  tapeF[off + 8u] = v.y;
  tapeF[off + 9u] = v.z;
  tapeF[off + 10u] = w.x;
  tapeF[off + 11u] = w.y;
  tapeF[off + 12u] = w.z;
  for (var j = 0u; j < 3u; j++) {
    tapeF[off + 14u + j] = art[A_BF + b * 8u + j];
    tapeF[off + 17u + j] = art[A_BF + b * 8u + 4u + j];
  }
  tapeF[off + 13u] = body_inv_mass(i32(b));
}

// Capture articulated generalized coordinates, velocities, PD targets, and gains (called right after prepare, before solve/integrate).
@compute @workgroup_size(64)
fn tape_capture_dofs(@builtin(global_invocation_id) gid: vec3u) {
  let d = gid.x;
  if (d < NB && d < TAPE_MAX_BODIES && body_kind(i32(d)) == 1u) {
    let bo = tape_body_offset(tapeCtrl.step_index,d);
    let q = poses[2u*d+1u];
    let w = vel[2u*d+1u];
    for (var j=0u; j<3u; j++) {
      tapeF[bo+20u+j] = q[j];
      tapeF[bo+24u+j] = w[j];
    }
    tapeF[bo+23u] = q.w;
  }
  let nDofs = min(tapeCtrl.dof_count, min(ND, TAPE_MAX_DOFS));
  if (d == 0u) {
    let ub = tape_step_ubase(tapeCtrl.step_index);
    tapeU[ub + 3u] = nDofs;
  }
  if (d >= nDofs) { return; }

  let off = tape_dof_offset(tapeCtrl.step_index, d);
  let dof0 = statF[SF_DOF + d * 5u];
  let linkIdx = u32(statF[SF_DOF + d * 5u + 1u].w);
  let jt = u32(statF[SF_LINK + linkIdx * 6u].x);
  let d0 = u32(statF[SF_LINK + linkIdx * 6u].z);
  let nd = u32(statF[SF_LINK + linkIdx * 6u + 1u].w);
  let qs = u32(statF[SF_LINK + linkIdx * 6u + 3u].w);
  let qIdx = select(d, qs + (d - d0), linkIdx < NL);
  tapeF[off + 0u] = art[A_Q + qIdx];
  tapeF[off + 1u] = art[A_QD + d];
  tapeF[off + 2u] = art[A_TGT + d];
  tapeF[off + 3u] = dof0.y;
  tapeF[off + 4u] = dof0.z;
  tapeF[off + 5u] = art[A_TGTV + d];
  // Preserve extra quaternion scalar coordinate qw for JT_BALL (type 2, nq=4, nd=3), JT_FREE (type 4, nq=7, nd=6), and JT_DISTANCE (type 5, nq=7, nd=6).
  tapeF[off + 6u] = select(0.0, art[A_Q + qs + nd], linkIdx < NL && d == d0 && (jt == 2u || jt == 4u || jt == 5u));
  tapeF[off + 7u] = 0.0;
  tapeF[off + 9u] = 1.0;
  if (VLIM_ON == 1u) { tapeF[off + 9u] = art[A_VSC + d]; }
}

// Arm that turns with body b at a contact, relative to its COM. A corner or flat face carries the contact point
// with it. A sphere or capsule carries only its center line: the contact slides over the surface as it turns.
fn contact_material_arm(b: i32, r: vec3f, n: vec3f, phi: f32) -> vec3f {
  if (b < 0) { return r; }
  for (var s = 0u; s < NS; s++) {
    let so = SF_SHAPE + s * 7u;
    if (i32(statF[so].x) != b) { continue; }
    let prim = statF[so + 3u];
    if (prim.x != 1.0 && prim.x != 2.0) { continue; }
    let sq = poses[P_SHAPE + s * 2u + 1u];
    let c = qrot(qmul(sq, qconj(statF[so + 2u])), statF[so + 1u].xyz - body_com_local(b));
    let axis = qrot(sq, vec3f(0.0, 0.0, 1.0));
    let h = select(0.0, prim.z, prim.x == 2.0);
    let center = c + clamp(dot(r - c, axis), -h, h) * axis;
    let d = r - center;
    let len = length(d);
    if (abs(len - prim.y) <= abs(phi) + 1e-3 * prim.y + 1e-5 && abs(dot(d, n)) >= 0.999 * len) { return center; }
  }
  return r;
}

fn tape_hertz_beta() -> f32 {
  if (HERTZ == 0u || F_CONTACT_HERTZ <= 0.0 || P.dt <= 0.0 || P.iterations == 0u) {
    return P.beta;
  }
  let pi = 3.141592653589793;
  let samples = f32(max(SAMPLE_SUBSTEPS, 1u));
  var lo = 0.0;
  var hi = min(min(pi, 4.0 * pi / samples), 2.0 * pi * F_CONTACT_HERTZ * P.dt);
  let damping = 2.0 * max(F_CONTACT_DAMPING, 0.0);
  let relax = f32(VELITERS);
  var x = hi;
  for (var it = 0u; it < 30u; it++) {
    let a = x * (damping + x);
    let w = a / (1.0 + a);
    let retained = pow(w, f32(P.iterations));
    if (x * x * retained <= a * (1.0 - retained) + relax) {
      if (it == 0u) { break; }
      lo = x;
    } else {
      hi = x;
    }
    x = 0.5 * (lo + hi);
  }
  let a = x * (damping + x);
  return select(0.0, x * x / a, a > 1e-12);
}

// Capture active contact rows (normal + 2 tangents) and classify sticking vs sliding.
@compute @workgroup_size(64)
fn tape_capture_rows(@builtin(global_invocation_id) gid: vec3u) {
  let c = gid.x;
  let activeContacts = atomicLoad(&sched[S_USTART + atomicLoad(&sched[S_META])]);
  let maxCap = min(tapeCtrl.row_count, TAPE_MAX_CONTACTS);
  let nContacts = min(activeContacts, maxCap);
  if (c == 0u) {
    let ub = tape_step_ubase(tapeCtrl.step_index);
    // Record the unclamped row count so backward_solve_adjoint detects pre-clamp contact overflow.
    tapeU[ub + 0u] = activeContacts * TAPE_CONTACT_STRIDE;
    tapeU[ub + 1u] = 0u;
  }
  if (c >= nContacts) { return; }

  let o = c * ROWS;
  let r0 = rows[o];
  let r1 = rows[o + 1u];
  let r2 = rows[o + 2u];
  let nDir = r0.xyz;
  let t1Dir = r1.xyz;
  let t2Dir = r2.xyz;
  let rA = rows[o + 3u].xyz;
  let rB = rows[o + 4u].xyz;
  let kInfo = rows[o + 5u];   // (k11/det, -k01/det, k00/det, wrow)
  let imp = rows[o + 6u];     // (lambdaN, lambdaT1, lambdaT2, phi)

  let diagN = select(1.0 / r0.w, 1.0, r0.w <= 1e-12);
  let invDetT = kInfo.x * kInfo.z - kInfo.y * kInfo.y;
  let diagT1 = select(kInfo.z / invDetT, diagN, invDetT <= 1e-12);
  let diagT2 = select(kInfo.x / invDetT, diagN, invDetT <= 1e-12);
  let biasN = r1.w;
  var fa = rA; var fb = rB;
  if (EXTRA == 1u) { fa = rows[o + PO].xyz; fb = rows[o + PO + 1u].xyz; }
  let gam = select(0.0, rows[o + CO].x, COMPL == 1u);
  let cslope = select(0.0, rows[o + CO].y, COMPL == 1u);
  var slope = select(select(P.beta, tape_hertz_beta(), HERTZ == 1u), F_SPEC, imp.w >= 0.0) / P.dt;
  if (cslope > 0.0) { slope = cslope; }
  else if (abs(imp.w) > 1e-9) { slope = biasN / imp.w; }
  let regN = gam + max(0.0, diagN * (1.0 / max(kInfo.w, 1e-7) - 1.0));

  let us = atomicLoad(&sched[S_RUNIT + c]);
  let key = atomicLoad(&sched[S_UKEY + us]);
  let bodyAPlus1 = key & 0xffffu;
  let bodyBPlus1 = key >> 16u;
  if (cslope == 0.0 && biasN <= -depen_cap(i32(bodyAPlus1)-1, i32(bodyBPlus1)-1)) { slope = 0.0; }

  let lambdaN = imp.x;
  let lambdaT1 = imp.y;
  let lambdaT2 = imp.z;
  let mu = max(r2.w, 0.0);
  let radius = mu * max(lambdaN, 0.0);
  let magT = length(vec2f(lambdaT1, lambdaT2));

  var nClass = TAPE_CLASS_INACTIVE;
  if (lambdaN > F_TAPE_ACTIVE_EPS) {
    nClass = TAPE_CLASS_NORMAL;
  }
  var tClass = TAPE_CLASS_INACTIVE;
  if (radius > F_TAPE_ACTIVE_EPS) {
    if (magT >= (1.0 - F_TAPE_SLIDE_EPS) * radius && magT > 1e-7) {
      tClass = TAPE_CLASS_SLIDING;
    } else {
      tClass = TAPE_CLASS_STICKING;
    }
  }

  let rBase = c * TAPE_CONTACT_STRIDE;

  // Normal row (rBase + 0)
  let fn0 = tape_row_foffset(tapeCtrl.step_index, rBase);
  tapeF[fn0 + 0u] = nDir.x;  tapeF[fn0 + 1u] = nDir.y;  tapeF[fn0 + 2u] = nDir.z;  tapeF[fn0 + 3u] = biasN;
  tapeF[fn0 + 4u] = rA.x;    tapeF[fn0 + 5u] = rA.y;    tapeF[fn0 + 6u] = rA.z;    tapeF[fn0 + 7u] = max(diagN, 1e-8);
  tapeF[fn0 + 8u] = rB.x;    tapeF[fn0 + 9u] = rB.y;    tapeF[fn0 + 10u] = rB.z;   tapeF[fn0 + 11u] = lambdaN;
  tapeF[fn0 + 12u] = mu;     tapeF[fn0 + 13u] = regN; tapeF[fn0 + 14u] = slope; tapeF[fn0 + 15u] = 0.0;
  let un0 = tape_row_uoffset(tapeCtrl.step_index, rBase);
  tapeU[un0 + 0u] = bodyAPlus1;
  tapeU[un0 + 1u] = bodyBPlus1;
  tapeU[un0 + 2u] = (TAPE_ROW_NORMAL & 0xffffu) | (nClass << 16u);
  tapeU[un0 + 3u] = rBase;

  // Tangent 1 row (rBase + 1)
  let fn1 = tape_row_foffset(tapeCtrl.step_index, rBase + 1u);
  tapeF[fn1 + 0u] = t1Dir.x; tapeF[fn1 + 1u] = t1Dir.y; tapeF[fn1 + 2u] = t1Dir.z; tapeF[fn1 + 3u] = 0.0;
  tapeF[fn1 + 4u] = fa.x;    tapeF[fn1 + 5u] = fa.y;    tapeF[fn1 + 6u] = fa.z;    tapeF[fn1 + 7u] = max(diagT1, 1e-8);
  tapeF[fn1 + 8u] = fb.x;    tapeF[fn1 + 9u] = fb.y;    tapeF[fn1 + 10u] = fb.z;   tapeF[fn1 + 11u] = lambdaT1;
  tapeF[fn1 + 12u] = mu;     tapeF[fn1 + 13u] = 0.0; tapeF[fn1 + 14u] = 0.0; tapeF[fn1 + 15u] = 0.0;
  let un1 = tape_row_uoffset(tapeCtrl.step_index, rBase + 1u);
  tapeU[un1 + 0u] = bodyAPlus1;
  tapeU[un1 + 1u] = bodyBPlus1;
  tapeU[un1 + 2u] = (TAPE_ROW_T1 & 0xffffu) | (tClass << 16u);
  tapeU[un1 + 3u] = rBase;

  // Tangent 2 row (rBase + 2)
  let fn2 = tape_row_foffset(tapeCtrl.step_index, rBase + 2u);
  tapeF[fn2 + 0u] = t2Dir.x; tapeF[fn2 + 1u] = t2Dir.y; tapeF[fn2 + 2u] = t2Dir.z; tapeF[fn2 + 3u] = 0.0;
  tapeF[fn2 + 4u] = fa.x;    tapeF[fn2 + 5u] = fa.y;    tapeF[fn2 + 6u] = fa.z;    tapeF[fn2 + 7u] = max(diagT2, 1e-8);
  tapeF[fn2 + 8u] = fb.x;    tapeF[fn2 + 9u] = fb.y;    tapeF[fn2 + 10u] = fb.z;   tapeF[fn2 + 11u] = lambdaT2;
  tapeF[fn2 + 12u] = mu;     tapeF[fn2 + 13u] = 0.0; tapeF[fn2 + 14u] = 0.0; tapeF[fn2 + 15u] = 0.0;
  let un2 = tape_row_uoffset(tapeCtrl.step_index, rBase + 2u);
  tapeU[un2 + 0u] = bodyAPlus1;
  tapeU[un2 + 1u] = bodyBPlus1;
  tapeU[un2 + 2u] = (TAPE_ROW_T2 & 0xffffu) | (tClass << 16u);
  tapeU[un2 + 3u] = rBase;

  let armA = contact_material_arm(i32(bodyAPlus1) - 1, rA, nDir, imp.w);
  let armB = contact_material_arm(i32(bodyBPlus1) - 1, rB, nDir, imp.w);
  for (var j = 0u; j < 3u; j++) {
    let fj = tape_row_foffset(tapeCtrl.step_index, rBase + j);
    // A separate friction anchor (fa, fb) moves with the body like a flat contact.
    let a = select(armA, armA + fa - rA, j > 0u);
    let b = select(armB, armB + fb - rB, j > 0u);
    tapeF[fj + 16u] = a.x; tapeF[fj + 17u] = a.y; tapeF[fj + 18u] = a.z;
    tapeF[fj + 19u] = b.x; tapeF[fj + 20u] = b.y; tapeF[fj + 21u] = b.z;
  }

  if (TAPE_CONTACT_STRIDE == 6u) {
    // Pure moment rows have no lever arm. Store the direction in the same
    // contact frame as the forward solve and flag the wrench as angular.
    let g = rows[o+19u];
    let ri = rows[o+20u];
    let la = rows[o+21u].xyz;
    let det = max(ri.x*ri.z-ri.y*ri.y,1e-20);
    let diag = vec3f(1.0/max(g.z,1e-20), ri.z/det, ri.x/det);
    let art = ANG_ART == 1u && ((bodyAPlus1!=0u && body_kind(i32(bodyAPlus1)-1)>=2u) ||
        (bodyBPlus1!=0u && body_kind(i32(bodyBPlus1)-1)>=2u));
    let joint = art && (g.x>0.0 || g.y>0.0);
    let spin = select(0.0,abs(la.x)/max(g.x,1e-16),g.x>0.0);
    let roll = select(0.0,length(la.yz)/max(g.y,1e-16),g.y>0.0);
    let norm5 = length(vec3f(magT/max(mu,1e-16),spin,roll));
    let threshold = (1.0-F_TAPE_SLIDE_EPS)*lambdaN;
    if(joint && mu>0.0 && nClass!=0u){
      let cls = select(TAPE_CLASS_STICKING,TAPE_CLASS_SLIDING,norm5>=threshold);
      tapeU[un1+2u] = TAPE_ROW_T1 | (cls<<16u);
      tapeU[un2+2u] = TAPE_ROW_T2 | (cls<<16u);
      tapeF[fn1+15u] = -1.0;
      tapeF[fn2+15u] = -1.0;
    }
    for(var j=0u;j<3u;j++){
      let fo=tape_row_foffset(tapeCtrl.step_index,rBase+3u+j);
      let uo=tape_row_uoffset(tapeCtrl.step_index,rBase+3u+j);
      let axis=rows[o+j].xyz;
      let coeff=select(g.y,g.x,j==0u);
      var cls=TAPE_CLASS_INACTIVE;
      if(coeff>0.0 && nClass!=0u){
        let mag=select(select(roll,spin,j==0u),norm5,joint);
        cls=select(TAPE_CLASS_STICKING,TAPE_CLASS_SLIDING,mag>=threshold);
      }
      for(var k=0u;k<TAPE_ROW_FLOATS;k++){tapeF[fo+k]=0.0;}
      tapeF[fo]=axis.x; tapeF[fo+1u]=axis.y; tapeF[fo+2u]=axis.z;
      tapeF[fo+7u]=max(diag[j],1e-8);
      tapeF[fo+11u]=la[j]; tapeF[fo+12u]=coeff;
      tapeF[fo+15u]=select(1.0,2.0,joint);
      tapeU[uo]=bodyAPlus1;tapeU[uo+1u]=bodyBPlus1;
      tapeU[uo+2u]=(4u+j)|(cls<<16u);
      tapeU[uo+3u]=rBase;
    }
  }
}

fn tape_put_extra_row(
  step: u32,
  rowIdx: u32,
  maxCapRows: u32,
  dir: vec3f,
  bias: f32,
  rA: vec3f,
  diag: f32,
  rB: vec3f,
  lambda: f32,
  mu: f32,
  reg: f32,
  slope: f32,
  rFlags: f32,
  armA: vec3f,
  armB: vec3f,
  bodyAPlus1: u32,
  bodyBPlus1: u32,
  rType: u32,
  rClass: u32,
  parentOrMeta: u32,
) {
  if (rowIdx >= maxCapRows) { return; }
  let fo = tape_row_foffset(step, rowIdx);
  tapeF[fo + 0u] = dir.x;  tapeF[fo + 1u] = dir.y;  tapeF[fo + 2u] = dir.z;  tapeF[fo + 3u] = bias;
  tapeF[fo + 4u] = rA.x;   tapeF[fo + 5u] = rA.y;   tapeF[fo + 6u] = rA.z;   tapeF[fo + 7u] = max(diag, 1e-8);
  tapeF[fo + 8u] = rB.x;   tapeF[fo + 9u] = rB.y;   tapeF[fo + 10u] = rB.z;  tapeF[fo + 11u] = lambda;
  tapeF[fo + 12u] = mu;    tapeF[fo + 13u] = reg;   tapeF[fo + 14u] = slope; tapeF[fo + 15u] = rFlags;
  tapeF[fo + 16u] = armA.x; tapeF[fo + 17u] = armA.y; tapeF[fo + 18u] = armA.z;
  tapeF[fo + 19u] = armB.x; tapeF[fo + 20u] = armB.y; tapeF[fo + 21u] = armB.z;
  let uo = tape_row_uoffset(step, rowIdx);
  tapeU[uo + 0u] = bodyAPlus1;
  tapeU[uo + 1u] = bodyBPlus1;
  tapeU[uo + 2u] = (rType & 0xffffu) | (rClass << 16u);
  tapeU[uo + 3u] = parentOrMeta;
}

// Append dense rows (same-articulation self-contacts, loop closures, mimic joints),
// active articulated DOF rows (velocity limits, joint limits, sticking joint friction),
// and active free-body velocity limits to the per-step row tape.
@compute @workgroup_size(1)
fn tape_capture_extra() {
  let step = tapeCtrl.step_index;
  let ub = tape_step_ubase(step);
  let maxCapRows = min(tapeCtrl.row_count, TAPE_MAX_CONTACTS) * TAPE_CONTACT_STRIDE;
  var cur = tapeU[ub + 0u];
  let hertzBeta = select(P.beta, tape_hertz_beta(), HERTZ == 1u);

  // 1. Dense rows (self-contacts, loop closures, mimic joints)
  let ndenseRaw = atomicLoad(&sched[S_META + 3u]);
  if (ndenseRaw > MAXDENSE) {
    cur += (ndenseRaw - MAXDENSE) * 3u;
  }
  let ndense = min(ndenseRaw, MAXDENSE);
  for (var i = 0u; i < ndense; i = i + 1u) {
    let o = A_DENSE + i * DPS;
    let nb = u32(round(art[o + 21u]));
    if (nb == 0u) {
      // Self-contact between links of the same articulation
      let lambdaN = art[o + 9u];
      if (lambdaN <= F_TAPE_ACTIVE_EPS) { continue; }
      let bodyAPlus1 = u32(round(art[o + DDIFF + 0u]));
      let bodyBPlus1 = u32(round(art[o + DDIFF + 1u]));
      let rA = vec3f(art[o + DDIFF + 2u], art[o + DDIFF + 3u], art[o + DDIFF + 4u]);
      let rB = vec3f(art[o + DDIFF + 5u], art[o + DDIFF + 6u], art[o + DDIFF + 7u]);
      let cslope = art[o + DDIFF + 8u];
      let t1Dir = vec3f(art[o + 12u], art[o + 13u], art[o + 14u]);
      let t2Dir = vec3f(art[o + 15u], art[o + 16u], art[o + 17u]);
      let nDir = vec3f(art[o + 18u], art[o + 19u], art[o + 20u]);
      let biasN = art[o + 4u];
      let effN = art[o + 5u];
      let diagN = select(1.0 / effN, 1.0, effN <= 1e-12);
      let invDetT = art[o + 6u] * art[o + 8u] - art[o + 7u] * art[o + 7u];
      let diagT1 = select(art[o + 8u] / invDetT, diagN, invDetT <= 1e-12);
      let diagT2 = select(art[o + 6u] / invDetT, diagN, invDetT <= 1e-12);
      let lambdaT1 = art[o + 10u];
      let lambdaT2 = art[o + 11u];
      let mu = max(art[o + 3u], 0.0);
      let phi = art[o + 22u];
      let gam = select(0.0, art[o + 23u], COMPL == 1u);
      let wrow = art[o + 24u];
      var slope = select(hertzBeta, F_SPEC, phi >= 0.0) / P.dt;
      if (cslope > 0.0) { slope = cslope; }
      else if (abs(phi) > 1e-9) { slope = biasN / phi; }
      if (cslope == 0.0 && biasN <= -depen_cap(i32(bodyAPlus1) - 1, i32(bodyBPlus1) - 1)) { slope = 0.0; }
      let regN = gam + max(0.0, diagN * (1.0 / max(wrow, 1e-7) - 1.0));
      let radius = mu * max(lambdaN, 0.0);
      let magT = length(vec2f(lambdaT1, lambdaT2));
      var tClass = TAPE_CLASS_INACTIVE;
      if (radius > F_TAPE_ACTIVE_EPS) {
        tClass = select(TAPE_CLASS_STICKING, TAPE_CLASS_SLIDING, magT >= (1.0 - F_TAPE_SLIDE_EPS) * radius && magT > 1e-7);
      }
      let armA = contact_material_arm(i32(bodyAPlus1) - 1, rA, nDir, phi);
      let armB = contact_material_arm(i32(bodyBPlus1) - 1, rB, nDir, phi);
      let rBase = cur;
      tape_put_extra_row(step, rBase, maxCapRows, nDir, biasN, rA, diagN, rB, lambdaN, mu, regN, slope, 0.0, armA, armB, bodyAPlus1, bodyBPlus1, TAPE_ROW_NORMAL, TAPE_CLASS_NORMAL, rBase);
      tape_put_extra_row(step, rBase + 1u, maxCapRows, t1Dir, 0.0, rA, diagT1, rB, lambdaT1, mu, 0.0, 0.0, 0.0, armA, armB, bodyAPlus1, bodyBPlus1, TAPE_ROW_T1, tClass, rBase);
      tape_put_extra_row(step, rBase + 2u, maxCapRows, t2Dir, 0.0, rA, diagT2, rB, lambdaT2, mu, 0.0, 0.0, 0.0, armA, armB, bodyAPlus1, bodyBPlus1, TAPE_ROW_T2, tClass, rBase);
      cur += 3u;
    } else if (nb >= 2u) {
      // Loop closure rows; prepare stores their kind in DDIFF + 8.
      let bodyAPlus1 = u32(round(art[o + DDIFF + 0u]));
      let bodyBPlus1 = u32(round(art[o + DDIFF + 1u]));
      let m0 = vec3f(art[o + DDIFF + 2u], art[o + DDIFF + 3u], art[o + DDIFF + 4u]);
      let m1 = vec3f(art[o + DDIFF + 5u], art[o + DDIFF + 6u], art[o + DDIFF + 7u]);
      let kind = u32(round(art[o + DDIFF + 8u]));
      let bias3 = vec3f(art[o + 4u], art[o + 22u], art[o + 23u]);
      let soft = art[o + 1u];
      let slope = select(P.beta / P.dt, 0.0, soft > 0.0);
      let angular = kind >= 2u;
      var gap = select(vec3f(0.0), bias3 * (P.dt / P.beta), P.beta > 1e-9);
      if (kind == 1u) { gap = vec3f(art[o + 18u], art[o + 19u], art[o + 20u]); }
      let rA = select(m0, vec3f(0.0), angular);
      let rB = select(m1, vec3f(0.0), angular);
      let armA = select(m0 - 0.5 * gap, vec3f(0.0), angular);
      let armB = select(m1 + 0.5 * gap, vec3f(0.0), angular);
      var rType = TAPE_ROW_LOOP_POS;
      if (kind == 1u) { rType = TAPE_ROW_LOOP_SLIDE; }
      if (kind == 2u) { rType = TAPE_ROW_LOOP_HINGE; }
      if (kind == 3u) { rType = TAPE_ROW_LOOP_ANG; }
      for (var r = 0u; r < nb; r = r + 1u) {
        var dir = vec3f(0.0); dir[r] = 1.0;
        if (kind == 1u) { let e = o + 12u + 3u * r; dir = vec3f(art[e], art[e + 1u], art[e + 2u]); }
        if (kind == 2u) { dir = select(m1, m0, r == 0u); }
        let eff = art[o + 5u + r];
        let diag = select(1.0 / eff - soft, 1.0, eff <= 1e-12);
        tape_put_extra_row(step, cur, maxCapRows, dir, bias3[r], rA, diag, rB, art[o + 9u + r], 0.0, soft, slope, select(0.0, 1.0, angular), armA, armB, bodyAPlus1, bodyBPlus1, rType, TAPE_CLASS_BILATERAL, cur);
        cur += 1u;
      }
    } else if (nb == 1u) {
      // Mimic joint bilateral row
      let mimicIdx = u32(round(art[o + DDIFF + 0u]));
      let eff = art[o + 5u];
      let diag = select(1.0 / eff, 1.0, eff <= 1e-12);
      tape_put_extra_row(step, cur, maxCapRows, vec3f(0.0), art[o + 4u], vec3f(0.0), diag, vec3f(0.0), art[o + 9u], 0.0, 0.0, P.beta / P.dt, 0.0, vec3f(0.0), vec3f(0.0), 0u, 0u, TAPE_ROW_MIMIC, TAPE_CLASS_BILATERAL, mimicIdx);
      cur += 1u;
    }
  }

  // 2. Articulated DOF constraint rows (priority: velocity limit > joint limit > sticking joint friction)
  let nDofs = min(tapeCtrl.dof_count, min(ND, TAPE_MAX_DOFS));
  for (var d = 0u; d < nDofs; d = d + 1u) {
    let diag = max(art[A_HINV + d], 1e-8);
    if (VLIM_ON == 1u && art[A_VLG + d] > 1.5) {
      tape_put_extra_row(step, cur, maxCapRows, vec3f(1.0, 0.0, 0.0), 0.0, vec3f(0.0), diag, vec3f(0.0), 0.0, 0.0, 0.0, 0.0, 0.0, vec3f(0.0), vec3f(0.0), 0u, 0u, TAPE_ROW_DOF_VLIM, TAPE_CLASS_BILATERAL, d);
      cur += 1u;
      continue;
    }
    let lim = statF[SF_DOF + d * 5u + 1u];
    let lam0 = art[A_LIM + 2u * d];
    let lam1 = art[A_LIM + 2u * d + 1u];
    let locked = lim.z > 0.5 && lim.y <= lim.x;
    if (locked || lam0 > F_TAPE_ACTIVE_EPS || lam1 > F_TAPE_ACTIVE_EPS) {
      var q0 = tapeF[tape_dof_offset(step, d) + 0u];
      // A distance joint limits the length of its three linear coordinates, along their direction.
      let radial = u32(statF[SF_LINK + u32(lim.w) * 6u].x) == JT_DISTANCE;
      var dir = vec3f(1.0, 0.0, 0.0);
      if (radial) {
        let p = vec3f(q0, tapeF[tape_dof_offset(step, d + 1u)], tapeF[tape_dof_offset(step, d + 2u)]);
        q0 = length(p);
        if (q0 > 1e-7) { dir = p / q0; }
      }
      var sg = 1.0;
      var gap = q0 - lim.x;
      var lam = lam0;
      var slope = 1.0 / P.dt;
      if (locked) {
        let negGap = -abs(gap);
        lam = lam0 - lam1;
        slope = select(select(P.beta / P.dt, 0.0, P.beta * negGap / P.dt <= -P.max_depen), 1.0 / P.dt, abs(gap) < 1e-9);
      } else if (lam0 >= lam1) {
        sg = 1.0; gap = q0 - lim.x; lam = lam0;
        slope = select(select(P.beta / P.dt, 0.0, P.beta * gap / P.dt <= -P.max_depen), 1.0 / P.dt, gap >= 0.0);
      } else {
        sg = -1.0; gap = lim.y - q0; lam = lam1;
        slope = select(select(P.beta / P.dt, 0.0, P.beta * gap / P.dt <= -P.max_depen), 1.0 / P.dt, gap >= 0.0);
      }
      tape_put_extra_row(step, cur, maxCapRows, sg * dir, 0.0, vec3f(sg * q0, 0.0, 0.0), diag, vec3f(0.0), lam, 0.0, 0.0, slope, 0.0, vec3f(0.0), vec3f(0.0), 0u, 0u, TAPE_ROW_DOF_LIM, TAPE_CLASS_BILATERAL, d);
      cur += 1u;
      continue;
    }
    let pv = statF[SF_DOF + d * 5u + 2u];
    var fr = pv.y${C.A_BRAKE === undefined ? '' : ' + art[A_BRAKE + d]'};
    if (JFL == 1u) { fr += art[A_JFL + d]; }
    let limFric = fr * tapeCtrl.dt;
    if (limFric > F_TAPE_ACTIVE_EPS && abs(art[A_FRIC + d]) < (1.0 - F_TAPE_SLIDE_EPS) * limFric) {
      tape_put_extra_row(step, cur, maxCapRows, vec3f(1.0, 0.0, 0.0), 0.0, vec3f(0.0), diag, vec3f(0.0), art[A_FRIC + d], 0.0, 0.0, 0.0, 0.0, vec3f(0.0), vec3f(0.0), 0u, 0u, TAPE_ROW_DOF_FRIC, TAPE_CLASS_BILATERAL, d);
      cur += 1u;
    }
  }

  // 3. Active free-body velocity limits
  if (VLIM_FREE == 1u) {
    let nBodies = min(tapeCtrl.body_count, min(NB, TAPE_MAX_BODIES));
    for (var b = 0u; b < nBodies; b = b + 1u) {
      if (body_kind(i32(b)) != 1u || (body_flags(i32(b)) & 1u) != 0u) { continue; }
      let g = A_VLG + ND + b * 6u;
      let invM = max(body_inv_mass(i32(b)), 1e-8);
      let q = poses[b * 2u + 1u];
      let R = qmat(q);
      let invI = R * body_inv_inertia(i32(b)) * transpose(R);
      for (var k = 0u; k < 6u; k = k + 1u) {
        if (art[g + k] <= 1.5) { continue; }
        let isAng = k >= 3u;
        var dir = vec3f(0.0); dir[k % 3u] = 1.0;
        let diag = select(invM, max(dot(dir, invI * dir), 1e-8), isAng);
        tape_put_extra_row(step, cur, maxCapRows, dir, 0.0, vec3f(0.0), diag, vec3f(0.0), 0.0, 0.0, 0.0, 0.0, select(0.0, 1.0, isAng), vec3f(0.0), vec3f(0.0), 0u, b + 1u, TAPE_ROW_FREE_VLIM, TAPE_CLASS_BILATERAL, k);
        cur += 1u;
      }
    }
  }

  tapeU[ub + 0u] = cur;
}
`
  );
}

// ---------------------------------------------------------------------------
// 2. Implicit Active-Set Adjoint Solve & Pullback WGSL (`backwardAdjointWGSL`)
// ---------------------------------------------------------------------------

export function backwardAdjointWGSL(C0 = {}) {
  // For implicit-drive scenes (DRIVE_ROWS == 0) keep DRIVE_ROWS: 0; for row-drive scenes
  // (DRIVE_ROWS == 1) compile art_factor with DRIVE_ROWS: 2 so it honors the forward row's
  // taped saturation flag (captured after solve in tapeF[off + 7u] and restored to art[A_DRV + d]).
  const merged = mergeTapeConstants(C0);
  const C = { ...merged, DRIVE_ROWS: merged.DRIVE_ROWS === 1 ? 2 : 0 };

  return (
    HEADER(C, ['statF', 'statU', 'art']) +
    BODY +
    ART +
    TAPE_BINDINGS +
    TAPE_HELPERS +
    /* wgsl */ `
// Compute Delassus coupling G[i, j] = J_i M^-1 J_j^T for two rigid-body tape rows.
fn tape_body_inv_inertia_world(step: u32, b: i32) -> mat3x3f {
  if (b < 0 || body_kind(b) != 1u) {
    return mat3x3f(vec3f(0.0), vec3f(0.0), vec3f(0.0));
  }
  let off = tape_body_offset(step, u32(b));
  let q = vec4f(tapeF[off + 20u], tapeF[off + 21u], tapeF[off + 22u], tapeF[off + 23u]);
  let R = qmat(q);
  return R * body_inv_inertia(b) * transpose(R);
}

fn tape_row_mobility(step: u32, rI: u32, rJ: u32) -> f32 {
  let ui = tape_row_uoffset(step, rI);
  let uj = tape_row_uoffset(step, rJ);
  let aI = i32(tapeU[ui + 0u]) - 1;
  let bI = i32(tapeU[ui + 1u]) - 1;
  let aJ = i32(tapeU[uj + 0u]) - 1;
  let bJ = i32(tapeU[uj + 1u]) - 1;
  var sum = 0.0;
  for (var d = 0u; d < ND; d++) {
    sum += adjointF[ADJ_OFF_J + rI * ND + d] * adjointF[ADJ_OFF_Y + rJ * ND + d];
  }
  if (aI != aJ && aI != bJ && bI != aJ && bI != bJ) { return sum; }

  let fi = tape_row_foffset(step, rI);
  let fj = tape_row_foffset(step, rJ);
  let dI = vec3f(tapeF[fi + 0u], tapeF[fi + 1u], tapeF[fi + 2u]);
  let rotI = tapeF[fi+15u]>0.5;
  let rAI = vec3f(tapeF[fi + 4u], tapeF[fi + 5u], tapeF[fi + 6u]);
  let rBI = vec3f(tapeF[fi + 8u], tapeF[fi + 9u], tapeF[fi + 10u]);
  let dJ = vec3f(tapeF[fj + 0u], tapeF[fj + 1u], tapeF[fj + 2u]);
  let rotJ = tapeF[fj+15u]>0.5;
  let rAJ = vec3f(tapeF[fj + 4u], tapeF[fj + 5u], tapeF[fj + 6u]);
  let rBJ = vec3f(tapeF[fj + 8u], tapeF[fj + 9u], tapeF[fj + 10u]);

  if (aI >= 0 && body_kind(aI) == 1u) {
    let invM = body_inv_mass(aI);
    let invI = tape_body_inv_inertia_world(step, aI);
    let tauI = select(cross(rAI, dI),dI,rotI);
    if (aI == aJ) {
      sum += select(invM * dot(dI, dJ),0.0,rotI||rotJ) + dot(tauI, invI * select(cross(rAJ, dJ),dJ,rotJ));
    }
    if (aI == bJ) {
      sum -= select(invM * dot(dI, dJ),0.0,rotI||rotJ) + dot(tauI, invI * select(cross(rBJ, dJ),dJ,rotJ));
    }
  }
  if (bI >= 0 && body_kind(bI) == 1u) {
    let invM = body_inv_mass(bI);
    let invI = tape_body_inv_inertia_world(step, bI);
    let tauI = select(cross(rBI, dI),dI,rotI);
    if (bI == aJ) {
      sum -= select(invM * dot(dI, dJ),0.0,rotI||rotJ) + dot(tauI, invI * select(cross(rAJ, dJ),dJ,rotJ));
    }
    if (bI == bJ) {
      sum += select(invM * dot(dI, dJ),0.0,rotI||rotJ) + dot(tauI, invI * select(cross(rBJ, dJ),dJ,rotJ));
    }
  }
  return sum;
}

// Compute endpoint row velocity u_i = J_i * v1 + bias_i + reg_i * lambda_i.
fn tape_row_speed(step: u32, r: u32) -> f32 {
  let uo = tape_row_uoffset(step, r);
  let a = i32(tapeU[uo + 0u]) - 1;
  let b = i32(tapeU[uo + 1u]) - 1;
  let fo = tape_row_foffset(step, r);
  let dir = vec3f(tapeF[fo + 0u], tapeF[fo + 1u], tapeF[fo + 2u]);
  let rA = vec3f(tapeF[fo + 4u], tapeF[fo + 5u], tapeF[fo + 6u]);
  let rB = vec3f(tapeF[fo + 8u], tapeF[fo + 9u], tapeF[fo + 10u]);
  var u = tapeF[fo + 3u] + tapeF[fo + 13u] * tapeF[fo + 11u];
  if (a >= 0) {
    let bo = tape_body_offset(step, u32(a));
    let vA = vec3f(tapeF[bo + 7u], tapeF[bo + 8u], tapeF[bo + 9u]);
    let wA = vec3f(tapeF[bo + 10u], tapeF[bo + 11u], tapeF[bo + 12u]);
    u -= dot(dir, select(vA + cross(wA, rA),wA,tapeF[fo+15u]>0.5));
  }
  if (b >= 0) {
    let bo = tape_body_offset(step, u32(b));
    let vB = vec3f(tapeF[bo + 7u], tapeF[bo + 8u], tapeF[bo + 9u]);
    let wB = vec3f(tapeF[bo + 10u], tapeF[bo + 11u], tapeF[bo + 12u]);
    u += dot(dir, select(vB + cross(wB, rB),wB,tapeF[fo+15u]>0.5));
  }
  return u;
}

// Step 1: Build per-row active-set projection coefficients (normal, sticking, sliding, bilateral).
@compute @workgroup_size(64)
fn backward_classify_rows(@builtin(global_invocation_id) gid: vec3u) {
  let r = gid.x;
  let step = tapeCtrl.step_index;
  let ub = tape_step_ubase(step);
  let nRows = min(tapeU[ub + 0u], TAPE_MAX_ROWS);
  if (r >= nRows) { return; }

  let uo = tape_row_uoffset(step, r);
  let packed = tapeU[uo + 2u];
  let rType = packed & 0xffffu;
  let rClass = packed >> 16u;
  let fo = tape_row_foffset(step, r);
  let diag = max(tapeF[fo + 7u], 1e-8);
  let reg = tapeF[fo + 13u];
  let ao = adj_row_offset(r);

  // Default: inactive row
  var pImp0 = 0.0;
  var pImp1 = 0.0;
  var pSpd0 = 0.0;
  var pSpd1 = 0.0;
  var pLoad = 0.0;
  var isActive = 0.0;
  let block = rClass==TAPE_CLASS_SLIDING && tapeF[fo+15u]!=0.0;
  if(TAPE_CONTACT_STRIDE==6u){
    for(var i=0u;i<10u;i++){adjointF[ao+12u+i]=0.0;}
  }

  if (rClass == TAPE_CLASS_NORMAL || rClass == TAPE_CLASS_BILATERAL || rClass == TAPE_CLASS_STICKING) {
    pImp0 = 1.0;
    pSpd0 = 1.0;
    isActive = 1.0;
  } else if (block) {
    // Differentiate the projection in coefficient-normalized coordinates.
    // The articulated ellipsoid couples both tangents, spin and rolling.
    // Free-body spin and rolling instead project onto separate balls.
    let parent=tapeU[uo+3u];
    let ell=tapeF[fo+15u]!=1.0;
    let first=select(select(4u,3u,r==parent+3u),1u,ell);
    let last=select(5u,3u,first==3u);
    let N=max(tapeF[tape_row_foffset(step,parent)+11u],1e-12);
    let mi=tapeF[fo+12u];
    var unit:array<f32,6>;
    var norm2=0.0;
    var power=0.0;
    for(var j=first;j<=last;j++){
      let fj=tape_row_foffset(step,parent+j);
      let mj=tapeF[fj+12u];
      if(mj<=0.0){continue;}
      unit[j]=tapeF[fj+11u]/mj;
      norm2+=unit[j]*unit[j];
      power-=tapeF[fj+11u]*tape_row_speed(step,parent+j);
    }
    let norm=max(sqrt(norm2),1e-16);
    let h=1.0/(diag*mi*mi);
    let alpha=N/(N+h*max(power,0.0)/norm);
    let u=unit[r-parent]/norm;
    // Balance the impulse residual against the velocity residual of
    // the sticking rows. Angular inverse inertia can be much larger than
    // inverse mass, particularly for thin, light objects.
    pLoad=diag*mi*u;
    pImp0=1.0-diag;
    for(var j=first;j<=last;j++){
      let mj=tapeF[tape_row_foffset(step,parent+j)+12u];
      if(mj<=0.0){continue;}
      let proj=diag*alpha*mi*(select(0.0,1.0,parent+j==r)-u*unit[j]/norm);
      adjointF[ao+11u+j]=proj/mj;
      adjointF[ao+16u+j]=proj*h*mj;
    }
    isActive=1.0;
  } else if (rClass == TAPE_CLASS_SLIDING && (rType == TAPE_ROW_T1 || rType == TAPE_ROW_T2)) {
    let sib = select(r - 1u, r + 1u, rType == TAPE_ROW_T1);
    let rT1 = select(sib, r, rType == TAPE_ROW_T1);
    let rT2 = rT1 + 1u;
    let parentRow = tapeU[uo + 3u];
    let lambdaN = max(tapeF[tape_row_foffset(step, parentRow) + 11u], 0.0);
    let mu = tapeF[fo + 12u];
    let radius = mu * lambdaN;
    let lx = tapeF[tape_row_foffset(step, rT1) + 11u];
    let ly = tapeF[tape_row_foffset(step, rT2) + 11u];
    let mag = max(length(vec2f(lx, ly)), 1e-12);
    let ux = lx / mag;
    let uy = ly / mag;
    let u1 = tape_row_speed(step, rT1);
    let u2 = tape_row_speed(step, rT2);
    let slideSpeed = max(0.0, -(ux * u1 + uy * u2));
    let h = 1.0 / diag;
    let denom = max(radius + h * slideSpeed + reg * radius, 1e-12);
    let alpha = radius / denom;

    let s00 = alpha * (1.0 - ux * ux);
    let s01 = alpha * (-ux * uy);
    let s11 = alpha * (1.0 - uy * uy);

    if (rType == TAPE_ROW_T1) {
      pImp0 = s00;
      pImp1 = s01;
      pSpd0 = h * s00;
      pSpd1 = h * s01;
      pLoad = mu * ux;
    } else {
      pImp0 = s11;
      pImp1 = s01;
      pSpd0 = h * s11;
      pSpd1 = h * s01;
      pLoad = mu * uy;
    }
    isActive = 1.0;
  }

  // Project upstream body velocity cotangents (ADJ_OFF_WRENCH) through Y_r = M^-1 J_r^T
  let aBody = i32(tapeU[uo + 0u]) - 1;
  let bBody = i32(tapeU[uo + 1u]) - 1;
  let rDir = vec3f(tapeF[fo + 0u], tapeF[fo + 1u], tapeF[fo + 2u]);
  let rA = vec3f(tapeF[fo + 4u], tapeF[fo + 5u], tapeF[fo + 6u]);
  let rB = vec3f(tapeF[fo + 8u], tapeF[fo + 9u], tapeF[fo + 10u]);
  var gLam = 0.0;
  for (var d = 0u; d < ND; d++) {
    gLam += adjointF[ADJ_OFF_Y + r * ND + d] * adjointF[ADJ_OFF_DQD + d];
  }
  if (aBody >= 0 && body_kind(aBody) == 1u) {
    let wo = ADJ_OFF_WRENCH + u32(aBody) * 6u;
    let vBar = vec3f(adjointF[wo], adjointF[wo + 1u], adjointF[wo + 2u]);
    let wBar = vec3f(adjointF[wo + 3u], adjointF[wo + 4u], adjointF[wo + 5u]);
    let invM = body_inv_mass(aBody);
    let invI = tape_body_inv_inertia_world(step, aBody);
    gLam -= select(invM * dot(rDir, vBar),0.0,tapeF[fo+15u]>0.5) + dot(invI * select(cross(rA, rDir),rDir,tapeF[fo+15u]>0.5), wBar);
  }
  if (bBody >= 0 && body_kind(bBody) == 1u) {
    let wo = ADJ_OFF_WRENCH + u32(bBody) * 6u;
    let vBar = vec3f(adjointF[wo], adjointF[wo + 1u], adjointF[wo + 2u]);
    let wBar = vec3f(adjointF[wo + 3u], adjointF[wo + 4u], adjointF[wo + 5u]);
    let invM = body_inv_mass(bBody);
    let invI = tape_body_inv_inertia_world(step, bBody);
    gLam += select(invM * dot(rDir, vBar),0.0,tapeF[fo+15u]>0.5) + dot(invI * select(cross(rB, rDir),rDir,tapeF[fo+15u]>0.5), wBar);
  }

  let scale = 1.0 / sqrt(max(diag + reg, 1e-12));
  adjointF[ao + 0u] = 0.0;        // z
  adjointF[ao + 1u] = 0.0;        // speedBar
  adjointF[ao + 2u] = gLam;       // gLambda (populated from upstream vel cotangents)
  adjointF[ao + 3u] = scale;      // equilibration scale
  adjointF[ao + 4u] = pImp0;
  adjointF[ao + 5u] = pImp1;
  adjointF[ao + 6u] = pSpd0;
  adjointF[ao + 7u] = pSpd1;
  adjointF[ao + 8u] = pLoad;
  adjointF[ao + 9u] = reg;
  adjointF[ao + 10u] = isActive;
  adjointF[ao + 11u] = select(0.0,1.0,block);
}

var<workgroup> wgActiveRows: array<u32, ADJ_MAX_ACTIVE>;
var<workgroup> wgRhs: array<f32, ADJ_MAX_ACTIVE>;
var<workgroup> wgSol: array<f32, ADJ_MAX_ACTIVE>;
var<workgroup> wgCount: u32;
var<workgroup> pivotRow: u32;
var<workgroup> pivotLine: array<f32, ADJ_MAX_ACTIVE>;
var<workgroup> pivotRhs: f32;

// Step 2: Assemble equilibrated active-set adjoint matrix A^T and solve A^T z = g_lambda
// with pivoting and a float32 diagonal floor.
@compute @workgroup_size(128)
fn backward_solve_adjoint(@builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let step = tapeCtrl.step_index;
  let ub = tape_step_ubase(step);
  let rawRows = tapeU[ub + 0u];
  let maxCapRows = min(tapeCtrl.row_count, TAPE_MAX_CONTACTS) * TAPE_CONTACT_STRIDE;
  let nRows = min(rawRows, maxCapRows);

  // Compact active row indices on thread 0 (single writer for all ADJ_OFF_OVERFLOW flags):
  //   ADJ_OFF_OVERFLOW + 0u: active rows > ADJ_MAX_ACTIVE
  //   ADJ_OFF_OVERFLOW + 1u: missing articulated link mapping
  //   ADJ_OFF_OVERFLOW + 2u: pre-clamp contact/extra tape overflow (rawRows > maxCapRows)
  //   ADJ_OFF_OVERFLOW + 5u: unsupported slipping load-dependent joint friction (JFL == 1)
  //   ADJ_OFF_OVERFLOW + 6u: unsupported contact patch friction (pooled load, anchored across steps)
  if (tid == 0u) {
    if (rawRows > maxCapRows) {
      adjointF[ADJ_OFF_OVERFLOW + 2u] = max(adjointF[ADJ_OFF_OVERFLOW + 2u], f32(rawRows / TAPE_CONTACT_STRIDE));
    }
    let nDofs = min(tapeU[ub + 3u], min(ND, TAPE_MAX_DOFS));
    for (var d = 0u; d < nDofs; d = d + 1u) {
      let dofFlags = u32(round(tapeF[tape_dof_offset(step, d) + 7u]));
      if ((dofFlags & 8u) != 0u) {
        adjointF[ADJ_OFF_OVERFLOW + 5u] = 1.0;
      }
    }
    var cnt = 0u;
    var totalAct = 0u;
    for (var r = 0u; r < nRows; r = r + 1u) {
      if (adjointF[adj_row_offset(r) + 10u] > 0.5) {
        let ui = tape_row_uoffset(step, r);
        let aBody = i32(tapeU[ui + 0u]) - 1;
        let bBody = i32(tapeU[ui + 1u]) - 1;
        if ((aBody >= 0 && body_kind(aBody) == 2u && body_link(aBody) < 0) || (bBody >= 0 && body_kind(bBody) == 2u && body_link(bBody) < 0)) {
          adjointF[ADJ_OFF_OVERFLOW + 1u] = 1.0;
        }
        if (PATCH == 1u && (tapeU[ui + 2u] & 0xffffu) != TAPE_ROW_NORMAL && (tapeU[ui + 2u] & 0xffffu) <= TAPE_ROW_T2) {
          adjointF[ADJ_OFF_OVERFLOW + 6u] = 1.0;
        }
        totalAct = totalAct + 1u;
        if (cnt < ADJ_MAX_ACTIVE) {
          wgActiveRows[cnt] = r;
          cnt = cnt + 1u;
        }
      }
    }
    wgCount = cnt;
    tapeU[ub + 1u] = totalAct;
    if (totalAct > ADJ_MAX_ACTIVE) {
      adjointF[ADJ_OFF_OVERFLOW] = max(adjointF[ADJ_OFF_OVERFLOW], f32(totalAct));
    }
  }
  storageBarrier();
  workgroupBarrier();

  let k = workgroupUniformLoad(&wgCount);
  if (k == 0u) { return; }

  // Assemble equilibrated A^T[b, a] = A[a, b] * scale[b] * scale[a] into adjointF[ADJ_OFF_MAT]
  let total = k * k;
  for (var idx = tid; idx < total; idx = idx + 128u) {
    let b = idx / k;
    let a = idx % k;
    let rowI = wgActiveRows[a];
    let rowJ = wgActiveRows[b];
    let aoi = adj_row_offset(rowI);
    let aoj = adj_row_offset(rowJ);

    let pImp0 = adjointF[aoi + 4u];
    let pImp1 = adjointF[aoi + 5u];
    let pSpd0 = adjointF[aoi + 6u];
    let pSpd1 = adjointF[aoi + 7u];
    let pLoad = adjointF[aoi + 8u];
    let regI = adjointF[aoi + 9u];

    let ui = tape_row_uoffset(step, rowI);
    let rType = tapeU[ui + 2u] & 0xffffu;
    let hasSib = (rType == TAPE_ROW_T1 || rType == TAPE_ROW_T2);
    let sibRow = select(rowI, select(rowI - 1u, rowI + 1u, rType == TAPE_ROW_T1), hasSib);
    let parentRow = tapeU[ui + 3u];

    var val = 0.0;
    if (rowI == rowJ) { val += 1.0 - pImp0; }
    if (hasSib && rowJ == sibRow) { val -= pImp1; }
    if (pSpd0 != 0.0) {
      let gij = tape_row_mobility(step, rowI, rowJ) + select(0.0, regI, rowI == rowJ);
      val += pSpd0 * gij;
    }
    if (pSpd1 != 0.0 && hasSib) {
      let gsj = tape_row_mobility(step, sibRow, rowJ) + select(0.0, adjointF[adj_row_offset(sibRow) + 9u], sibRow == rowJ);
      val += pSpd1 * gsj;
    }
    if(adjointF[aoi+11u]>0.5){
      for(var j=1u;j<6u;j++){
        if(rowJ==parentRow+j){val-=adjointF[aoi+11u+j];}
        let bSpeed=adjointF[aoi+16u+j];
        if(bSpeed!=0.0){val+=bSpeed*tape_row_mobility(step,parentRow+j,rowJ);}
      }
    }
    if (pLoad != 0.0 && rowJ == parentRow) {
      val -= pLoad;
    }

    let scaleI = adjointF[aoi + 3u];
    let scaleJ = adjointF[aoj + 3u];
    adjointF[ADJ_OFF_MAT + b * k + a] = val * scaleJ * scaleI;
  }

  if (tid < k) {
    let row = wgActiveRows[tid];
    let ao = adj_row_offset(row);
    wgRhs[tid] = adjointF[ao + 2u] * adjointF[ao + 3u];
    wgSol[tid] = 0.0;
  }
  storageBarrier();
  workgroupBarrier();

  // Pivoted Gauss-Jordan on the transposed, equilibrated contact system.
  // Each lane owns a whole row. Lift the diagonal at the precision floor for
  // redundant constraints (e.g. four contacts on a rigid support plane).
  let base = ADJ_OFF_MAT + tid*k;
  var rowOwner = 0u;
  var used = false;
  if (tid < k) {
    adjointF[base+tid] += 2e-6;
  }
  for (var col=0u; col<k; col++) {
    if (tid<k) { wgSol[tid] = select(abs(adjointF[base+col]),0.0,used); }
    workgroupBarrier();
    if (tid==0u) {
      var best = 0u;
      for (var j=1u; j<k; j++) { if (wgSol[j]>wgSol[best]) {best=j;} }
      pivotRow = best;
    }
    workgroupBarrier();
    if (tid==pivotRow) {
      rowOwner = col;
      used = true;
      let denom = adjointF[base+col];
      let inv = select(1.0,-1.0,denom<0.0)/max(abs(denom),1e-8);
      for (var j=col+1u; j<k; j++) {
        adjointF[base+j] *= inv;
        pivotLine[j] = adjointF[base+j];
      }
      wgRhs[tid] *= inv;
      pivotRhs = wgRhs[tid];
    }
    workgroupBarrier();
    if (tid<k && tid!=pivotRow) {
      let a = adjointF[base+col];
      for (var j=col+1u; j<k; j++) { adjointF[base+j] -= a*pivotLine[j]; }
      wgRhs[tid] -= a*pivotRhs;
    }
    workgroupBarrier();
  }
  if (tid<k) {
    let ao = adj_row_offset(wgActiveRows[rowOwner]);
    adjointF[ao] = wgRhs[tid] * adjointF[ao+3u];
  }
  storageBarrier();
  workgroupBarrier();

  // Compute speedBar = -(B^T z) for each active row
  if (tid < k) {
    let row = wgActiveRows[tid];
    let ao = adj_row_offset(row);
    let ui = tape_row_uoffset(step, row);
    let rType = tapeU[ui + 2u] & 0xffffu;
    var sb = -adjointF[ao + 6u] * adjointF[ao + 0u];
    if (rType == TAPE_ROW_T1 && row + 1u < nRows) {
      let aos = adj_row_offset(row + 1u);
      sb -= adjointF[aos + 7u] * adjointF[aos + 0u];
    } else if (rType == TAPE_ROW_T2 && row > 0u) {
      let aos = adj_row_offset(row - 1u);
      sb -= adjointF[aos + 7u] * adjointF[aos + 0u];
    }
    if(TAPE_CONTACT_STRIDE==6u && (rType==TAPE_ROW_T1 || rType==TAPE_ROW_T2 || (rType>=4u && rType<=6u))){
      let parent=tapeU[ui+3u];
      for(var j=1u;j<6u;j++){
        let aoj=adj_row_offset(parent+j);
        sb-=adjointF[aoj+16u+row-parent]*adjointF[aoj];
      }
    }
    adjointF[ao + 1u] = sb;
  }
  storageBarrier();
  workgroupBarrier();

  // Scatter solved speedBar cotangents back into body velocity cotangents (ADJ_OFF_WRENCH).
  if (tid == 0u) {
    for (var i = 0u; i < k; i = i + 1u) {
      let row = wgActiveRows[i];
      let ao = adj_row_offset(row);
      let sb = adjointF[ao + 1u];
      if (sb == 0.0) { continue; }
      for (var d = 0u; d < ND; d++) {
        adjointF[ADJ_OFF_DQD + d] += sb * adjointF[ADJ_OFF_J + row * ND + d];
      }
      let ui = tape_row_uoffset(step, row);
      let rType = tapeU[ui + 2u] & 0xffffu;
      let aBody = i32(tapeU[ui + 0u]) - 1;
      let bBody = i32(tapeU[ui + 1u]) - 1;
      let fi = tape_row_foffset(step, row);
      if ((rType == TAPE_ROW_DOF_LIM || rType == TAPE_ROW_MIMIC) && tapeF[fi + 14u] != 0.0) {
        let qScale = sb * tapeF[fi + 14u];
        for (var d = 0u; d < ND; d++) {
          adjointF[ADJ_OFF_DQ + d] += qScale * adjointF[ADJ_OFF_J + row * ND + d];
        }
      }
      let dir = vec3f(tapeF[fi + 0u], tapeF[fi + 1u], tapeF[fi + 2u]);
      let rA = vec3f(tapeF[fi + 4u], tapeF[fi + 5u], tapeF[fi + 6u]);
      let rB = vec3f(tapeF[fi + 8u], tapeF[fi + 9u], tapeF[fi + 10u]);
      if (aBody >= 0 && body_kind(aBody) == 1u) {
        let wo = ADJ_OFF_WRENCH + u32(aBody) * 6u;
        let df = select(-dir * sb,vec3f(0),tapeF[fi+15u]>0.5);
        gap_pull(u32(aBody), rA, df * tapeF[fi+14u]);
        let dtq = -select(cross(rA, dir),dir,tapeF[fi+15u]>0.5) * sb;
        adjointF[wo + 0u] += df.x; adjointF[wo + 1u] += df.y; adjointF[wo + 2u] += df.z;
        adjointF[wo + 3u] += dtq.x; adjointF[wo + 4u] += dtq.y; adjointF[wo + 5u] += dtq.z;
      }
      if (bBody >= 0 && body_kind(bBody) == 1u) {
        let wo = ADJ_OFF_WRENCH + u32(bBody) * 6u;
        let df = select(dir * sb,vec3f(0),tapeF[fi+15u]>0.5);
        gap_pull(u32(bBody), rB, df * tapeF[fi+14u]);
        let dtq = select(cross(rB, dir),dir,tapeF[fi+15u]>0.5) * sb;
        adjointF[wo + 0u] += df.x; adjointF[wo + 1u] += df.y; adjointF[wo + 2u] += df.z;
        adjointF[wo + 3u] += dtq.x; adjointF[wo + 4u] += dtq.y; adjointF[wo + 5u] += dtq.z;
      }
    }
  }
}

${ARTICULATED_ADJOINT}

@compute @workgroup_size(32)
fn backward_prepare_tree(@builtin(global_invocation_id) gid: vec3u) {
  let a = gid.x;
  if (a >= NA) { return; }
  let step = tapeCtrl.step_index;
  let ai = art_info(a);
  if (ai.w == 0u) { return; }
  // Restore this substep's full taped joint coordinates (including JT_BALL / JT_FREE quaternions),
  // velocities, targets, and (for row drives) post-solve saturation flags before factoring.
  for (var k = 0u; k < ai.y; k = k + 1u) {
    let l = ai.x + k;
    let jt = link_type(l);
    let n = link_ndof(l);
    let d0 = link_dof(l);
    let qs = link_qs(l);
    for (var r = 0u; r < n; r = r + 1u) {
      let d = d0 + r;
      let off = tape_dof_offset(step, d);
      let dofFlags = u32(round(tapeF[off + 7u]));
      art[A_Q + qs + r] = tapeF[off + 0u];
      art[A_QD + d] = tapeF[off + 1u];
      art[A_TGT + d] = tapeF[off + 2u];
      art[A_TGTV + d] = tapeF[off + 5u];
      art[A_DRV + d] = select(0.0, 1.0, (dofFlags & 1u) != 0u);
    }
    if (jt == JT_BALL || jt == JT_FREE || jt == JT_DISTANCE) {
      art[A_Q + qs + n] = tapeF[tape_dof_offset(step, d0) + 6u];
    }
  }

  // Factor the exact articulated effective mass H = M(q_step) + diag(arm + dt*(damp + effKd) + dt^2*effKp)
  art_fk(a);
  art_factor(a);
  integrate_pullback(ai, step);
}

@compute @workgroup_size(32)
fn backward_pullback_dofs(@builtin(global_invocation_id) gid: vec3u) {
  let a = gid.x;
  if (a >= NA) { return; }
  let step = tapeCtrl.step_index;
  let dt = tapeCtrl.dt;
  let ai = art_info(a);
  let nDof = ai.w;
  if (nDof == 0u) { return; }
  var rhs: array<f32, NDA>;
  var w: array<f32, NDA>;
  for (var i = 0u; i < NDA; i = i + 1u) { rhs[i] = 0.0; w[i] = 0.0; }
  for (var i = 0u; i < nDof; i = i + 1u) {
    let d = ai.z + i;
    let dq1 = adjointF[ADJ_OFF_DQ + d];
    rhs[i] = adjointF[ADJ_OFF_DQD + d];
  }

  // Exact symmetric effective-mass solve: w = H^-1 * dqd1
  art_solve_gen(a, &rhs, &w);

  for (var k = 0u; k < ai.y; k = k + 1u) {
    let l = ai.x + k;
    let n = link_ndof(l);
    let d0 = link_dof(l);
    let qs = link_qs(l);
    for (var r = 0u; r < n; r = r + 1u) {
      let d = d0 + r;
      let i = d - ai.z;
      let off = tape_dof_offset(step, d);
      let dr = dof_drive(d);
      let kp = tapeF[off + 3u];
      let kd = tapeF[off + 4u];
      let damp = dof_passive(d).x;

      // Determine whether this DOF's drive saturated at effortLimit during the forward substep.
      let dq1 = adjointF[ADJ_OFF_DQ + d];
      let dqd1 = rhs[i];
      let wi = w[i];
      adjointF[ADJ_OFF_SCRATCH + d] = wi;
      let hist = ADJ_OFF_HISTORY + 3u * step * ND;
      adjointF[hist + d] = dt * wi;
      let springKe = dof_spring(d).x;

      var dTgtQStep = dt * kp * wi;
      var dTgtQdStep = dt * kd * wi;
      var dqDrive = -dt * kp * wi;
      var dqdDrive = -(dt * kd + dt * dt * kp) * wi;

      if (DRIVE_ROWS == 2u) {
        if ((u32(round(tapeF[off + 7u])) & 1u) != 0u) {
          dTgtQStep = 0.0;
          dTgtQdStep = 0.0;
          dqDrive = 0.0;
          dqdDrive = 0.0;
        }
      } else if (DRIVE_SCALED == 1u && (dr.y > 0.0 || dr.z > 0.0) && dr.w > 0.0) {
        let q = art[A_Q + qs + r];
        let qd = art[A_QD + d];
        let err = art[A_TGT + d] - q;
        let tv = art[A_TGTV + d];
        let u0 = kp * (err - dt * qd) + kd * (tv - qd);
        if (abs(u0) > dr.w) {
          let driveK = dt * dt * kp + dt * kd;
          let scaledK = driveK * dr.w / abs(u0);
          let qd1 = tapeF[off + 8u];
          let du0Bar = wi * (qd1 - qd) * (scaledK / u0);
          dTgtQStep = kp * du0Bar;
          dTgtQdStep = kd * du0Bar;
          dqDrive = -kp * du0Bar;
          dqdDrive = -(dt * kp + kd) * du0Bar;
        }
      } else if ((dr.y > 0.0 || dr.z > 0.0) && dr.w > 0.0) {
        let m = max(sdot(ldS(l, r), ldU(l, r)) + dr.x + dt * damp, 1e-9);
        let q = art[A_Q + qs + r];
        let qd = art[A_QD + d];
        let err = art[A_TGT + d] - q;
        let tv = art[A_TGTV + d];
        let qdn = (m * qd + dt * (dr.y * err + dr.z * tv)) / (m + dt * dr.z + dt * dt * dr.y);
        let ti = dr.y * (err - dt * qdn) + dr.z * (tv - qdn);
        if (abs(ti) > dr.w) {
          dTgtQStep = 0.0;
          dTgtQdStep = 0.0;
          dqDrive = 0.0;
          dqdDrive = 0.0;
        }
      }

      adjointF[hist + ND + d] = dTgtQStep;
      adjointF[hist + 2u * ND + d] = dTgtQdStep;
      adjointF[ADJ_OFF_DQ + d] = dq1 + dqDrive - dt * springKe * wi;
      adjointF[ADJ_OFF_DQD + d] = dqd1 - dt * damp * wi + dqdDrive;
      adjointF[ADJ_OFF_DTAU + d] += dt * wi;
      adjointF[ADJ_OFF_DTGTQ + d] += dTgtQStep;
      adjointF[ADJ_OFF_DTGTQD + d] += dTgtQdStep;
    }
  }
}

// Prepare scales an over-speed articulation's scalar velocities by r = limit / |qd[m]|, m the most exceeded
// dof. It is the substep's first operation on velocity, so its pullback comes last. The tape holds the scaled
// velocities: qd[m] lands on its limit whatever its speed was, and the others shrink as it grows.
@compute @workgroup_size(32)
fn backward_rescale_velocity(@builtin(global_invocation_id) gid: vec3u) {
  let a = gid.x;
  if (VLIM_ON == 0u || a >= NA) { return; }
  let step = tapeCtrl.step_index;
  let ai = art_info(a);
  var ratio = 1.0;
  var top = -1.0;
  var m = 0u;
  for (var k = 0u; k < ai.w; k = k + 1u) {
    let d = ai.z + k;
    let off = tape_dof_offset(step, d);
    let vl = dof_passive(d).z;
    if (tapeF[off + 9u] >= 1.0) { continue; }
    ratio = tapeF[off + 9u];
    if (vl > 0.0 && abs(tapeF[off + 1u]) > top * vl) { top = abs(tapeF[off + 1u]) / vl; m = d; }
  }
  if (ratio >= 1.0) { return; }
  var others = 0.0;
  for (var k = 0u; k < ai.w; k = k + 1u) {
    let d = ai.z + k;
    let off = tape_dof_offset(step, d);
    if (tapeF[off + 9u] >= 1.0) { continue; }
    if (d != m) { others += adjointF[ADJ_OFF_DQD + d] * tapeF[off + 1u]; }
    adjointF[ADJ_OFF_DQD + d] *= ratio;
  }
  if (ratio > 0.0) { adjointF[ADJ_OFF_DQD + m] = -ratio * others / tapeF[tape_dof_offset(step, m) + 1u]; }
}
`
  );
}
