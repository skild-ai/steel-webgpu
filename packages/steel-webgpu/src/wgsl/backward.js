// WGSL compute kernels for Differentiability (Implicit Active-Set Adjoint / Backward Pass):
//   - tapeCaptureWGSL(C): records the active-set endpoint tape at the end of a forward
//     substep (body poses/twists, articulation q/qd/targets, active contacts with normal &
//     tangent frames, impulses, and sticking/sliding/bilateral classification).
//   - backwardAdjointWGSL(C): classifies active rows, assembles the equilibrated active-set
//     adjoint system (normal + sticking/sliding Coulomb friction + bilateral closure rows)
//     with damped Tikhonov fallback (commit 282031a), solves for row multipliers z, and
//     pulls upstream cotangents back to initial velocities, joint forces, PD targets, and
//     body wrenches.
//
// Ported from steel-metal commits 2afa45a (PR #53), 282031a (PR #89), 6d9f689 (PR #90),
// and 15ddbeb.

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
  SF_BODY: 0,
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
  A_FRIC: 768,
  A_LINK: 896,
  DRIVE_ROWS: 0,
  FUSE_VLIM: 1,
  VLIM_ON: 0,
  VLIM_FREE: 0,
  JFL: 0,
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
// (bit 0: row-drive saturation; bit 1: active/locked joint limit; bit 2: active/zero velocity limit;
// bit 3: unsupported joint friction row) at end of substep.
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
    let lim = statF[SF_DOF + idx * 5u + 1u];
    if (art[A_LIM + 2u * idx] > 0.0 || art[A_LIM + 2u * idx + 1u] > 0.0 || (lim.z > 0.5 && lim.y <= lim.x)) {
      flags |= 2u;
    }
    if (VLIM_ON == 1u) {
      let vlg = art[A_VLG + idx];
      if (vlg > 1.5 || vlg < -0.5) {
        flags |= 4u;
      }
    }
    // Reject any active joint friction row even at zero impulse (static friction deadzone at rest).
    let pv = statF[SF_DOF + idx * 5u + 2u];
    let loadCoef = statF[SF_DOF + idx * 5u + 3u].w;
    if (pv.y > 0.0 || (JFL == 1u && loadCoef > 0.0) || abs(art[A_FRIC + idx]) > 0.0${C.A_BRAKE === undefined ? '' : ' || art[A_BRAKE + idx] > 0.0'}) {
      flags |= 8u;
    }
    tapeF[tape_dof_offset(tapeCtrl.step_index, idx) + 7u] = f32(flags);
  }
  if (idx >= nBodies) { return; }
  let b = idx;

  let p = poses[b * 2u];
  let q = poses[b * 2u + 1u];
  let v = vel[b * 2u];
  let w = vel[b * 2u + 1u];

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
  var freeVlimHit = false;
  if (VLIM_FREE == 1u && body_kind(i32(b)) == 1u) {
    let g = A_VLG + ND + b * 6u;
    for (var k = 0u; k < 6u; k = k + 1u) {
      if (art[g + k] > 1.5) { freeVlimHit = true; }
    }
  }
  tapeF[off + 13u] = select(body_inv_mass(i32(b)), -1.0, freeVlimHit);
}

// Capture articulated generalized coordinates, velocities, PD targets, and gains (called right after prepare, before solve/integrate).
@compute @workgroup_size(64)
fn tape_capture_dofs(@builtin(global_invocation_id) gid: vec3u) {
  let d = gid.x;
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
  // Preserve extra quaternion scalar coordinate qw for JT_BALL (type 2, nq=4, nd=3) and JT_FREE (type 4, nq=7, nd=6).
  tapeF[off + 6u] = select(0.0, art[A_Q + qs + nd], linkIdx < NL && d == d0 && (jt == 2u || jt == 4u));
  tapeF[off + 7u] = 0.0;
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
    tapeU[ub + 0u] = activeContacts * 3u;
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

  let us = atomicLoad(&sched[S_RUNIT + c]);
  let key = atomicLoad(&sched[S_UKEY + us]);
  let bodyAPlus1 = key & 0xffffu;
  let bodyBPlus1 = key >> 16u;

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

  let rBase = c * 3u;

  // Normal row (rBase + 0)
  let fn0 = tape_row_foffset(tapeCtrl.step_index, rBase);
  tapeF[fn0 + 0u] = nDir.x;  tapeF[fn0 + 1u] = nDir.y;  tapeF[fn0 + 2u] = nDir.z;  tapeF[fn0 + 3u] = biasN;
  tapeF[fn0 + 4u] = rA.x;    tapeF[fn0 + 5u] = rA.y;    tapeF[fn0 + 6u] = rA.z;    tapeF[fn0 + 7u] = max(diagN, 1e-8);
  tapeF[fn0 + 8u] = rB.x;    tapeF[fn0 + 9u] = rB.y;    tapeF[fn0 + 10u] = rB.z;   tapeF[fn0 + 11u] = lambdaN;
  tapeF[fn0 + 12u] = mu;     tapeF[fn0 + 13u] = tapeCtrl.reg; tapeF[fn0 + 14u] = 0.0; tapeF[fn0 + 15u] = 0.0;
  let un0 = tape_row_uoffset(tapeCtrl.step_index, rBase);
  tapeU[un0 + 0u] = bodyAPlus1;
  tapeU[un0 + 1u] = bodyBPlus1;
  tapeU[un0 + 2u] = (TAPE_ROW_NORMAL & 0xffffu) | (nClass << 16u);
  tapeU[un0 + 3u] = rBase;

  // Tangent 1 row (rBase + 1)
  let fn1 = tape_row_foffset(tapeCtrl.step_index, rBase + 1u);
  tapeF[fn1 + 0u] = t1Dir.x; tapeF[fn1 + 1u] = t1Dir.y; tapeF[fn1 + 2u] = t1Dir.z; tapeF[fn1 + 3u] = 0.0;
  tapeF[fn1 + 4u] = rA.x;    tapeF[fn1 + 5u] = rA.y;    tapeF[fn1 + 6u] = rA.z;    tapeF[fn1 + 7u] = max(diagT1, 1e-8);
  tapeF[fn1 + 8u] = rB.x;    tapeF[fn1 + 9u] = rB.y;    tapeF[fn1 + 10u] = rB.z;   tapeF[fn1 + 11u] = lambdaT1;
  tapeF[fn1 + 12u] = mu;     tapeF[fn1 + 13u] = tapeCtrl.reg; tapeF[fn1 + 14u] = 0.0; tapeF[fn1 + 15u] = 0.0;
  let un1 = tape_row_uoffset(tapeCtrl.step_index, rBase + 1u);
  tapeU[un1 + 0u] = bodyAPlus1;
  tapeU[un1 + 1u] = bodyBPlus1;
  tapeU[un1 + 2u] = (TAPE_ROW_T1 & 0xffffu) | (tClass << 16u);
  tapeU[un1 + 3u] = rBase;

  // Tangent 2 row (rBase + 2)
  let fn2 = tape_row_foffset(tapeCtrl.step_index, rBase + 2u);
  tapeF[fn2 + 0u] = t2Dir.x; tapeF[fn2 + 1u] = t2Dir.y; tapeF[fn2 + 2u] = t2Dir.z; tapeF[fn2 + 3u] = 0.0;
  tapeF[fn2 + 4u] = rA.x;    tapeF[fn2 + 5u] = rA.y;    tapeF[fn2 + 6u] = rA.z;    tapeF[fn2 + 7u] = max(diagT2, 1e-8);
  tapeF[fn2 + 8u] = rB.x;    tapeF[fn2 + 9u] = rB.y;    tapeF[fn2 + 10u] = rB.z;   tapeF[fn2 + 11u] = lambdaT2;
  tapeF[fn2 + 12u] = mu;     tapeF[fn2 + 13u] = tapeCtrl.reg; tapeF[fn2 + 14u] = 0.0; tapeF[fn2 + 15u] = 0.0;
  let un2 = tape_row_uoffset(tapeCtrl.step_index, rBase + 2u);
  tapeU[un2 + 0u] = bodyAPlus1;
  tapeU[un2 + 1u] = bodyBPlus1;
  tapeU[un2 + 2u] = (TAPE_ROW_T2 & 0xffffu) | (tClass << 16u);
  tapeU[un2 + 3u] = rBase;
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
  let q = vec4f(tapeF[off + 3u], tapeF[off + 4u], tapeF[off + 5u], tapeF[off + 6u]);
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
  if (aI != aJ && aI != bJ && bI != aJ && bI != bJ) { return 0.0; }

  let fi = tape_row_foffset(step, rI);
  let fj = tape_row_foffset(step, rJ);
  let dI = vec3f(tapeF[fi + 0u], tapeF[fi + 1u], tapeF[fi + 2u]);
  let rAI = vec3f(tapeF[fi + 4u], tapeF[fi + 5u], tapeF[fi + 6u]);
  let rBI = vec3f(tapeF[fi + 8u], tapeF[fi + 9u], tapeF[fi + 10u]);
  let dJ = vec3f(tapeF[fj + 0u], tapeF[fj + 1u], tapeF[fj + 2u]);
  let rAJ = vec3f(tapeF[fj + 4u], tapeF[fj + 5u], tapeF[fj + 6u]);
  let rBJ = vec3f(tapeF[fj + 8u], tapeF[fj + 9u], tapeF[fj + 10u]);

  var sum = 0.0;
  if (aI >= 0 && body_kind(aI) == 1u) {
    let invM = body_inv_mass(aI);
    let invI = tape_body_inv_inertia_world(step, aI);
    let tauI = cross(rAI, dI);
    if (aI == aJ) {
      sum += invM * dot(dI, dJ) + dot(tauI, invI * cross(rAJ, dJ));
    }
    if (aI == bJ) {
      sum -= invM * dot(dI, dJ) + dot(tauI, invI * cross(rBJ, dJ));
    }
  }
  if (bI >= 0 && body_kind(bI) == 1u) {
    let invM = body_inv_mass(bI);
    let invI = tape_body_inv_inertia_world(step, bI);
    let tauI = cross(rBI, dI);
    if (bI == aJ) {
      sum -= invM * dot(dI, dJ) + dot(tauI, invI * cross(rAJ, dJ));
    }
    if (bI == bJ) {
      sum += invM * dot(dI, dJ) + dot(tauI, invI * cross(rBJ, dJ));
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
    u -= dot(dir, vA + cross(wA, rA));
  }
  if (b >= 0) {
    let bo = tape_body_offset(step, u32(b));
    let vB = vec3f(tapeF[bo + 7u], tapeF[bo + 8u], tapeF[bo + 9u]);
    let wB = vec3f(tapeF[bo + 10u], tapeF[bo + 11u], tapeF[bo + 12u]);
    u += dot(dir, vB + cross(wB, rB));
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

  if (rClass == TAPE_CLASS_NORMAL || rClass == TAPE_CLASS_BILATERAL || rClass == TAPE_CLASS_STICKING) {
    pImp0 = 1.0;
    pSpd0 = 1.0;
    isActive = 1.0;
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
  if (aBody >= 0 && body_kind(aBody) == 1u) {
    let wo = ADJ_OFF_WRENCH + u32(aBody) * 6u;
    let vBar = vec3f(adjointF[wo], adjointF[wo + 1u], adjointF[wo + 2u]);
    let wBar = vec3f(adjointF[wo + 3u], adjointF[wo + 4u], adjointF[wo + 5u]);
    let invM = body_inv_mass(aBody);
    let invI = tape_body_inv_inertia_world(step, aBody);
    gLam -= invM * dot(rDir, vBar) + dot(invI * cross(rA, rDir), wBar);
  }
  if (bBody >= 0 && body_kind(bBody) == 1u) {
    let wo = ADJ_OFF_WRENCH + u32(bBody) * 6u;
    let vBar = vec3f(adjointF[wo], adjointF[wo + 1u], adjointF[wo + 2u]);
    let wBar = vec3f(adjointF[wo + 3u], adjointF[wo + 4u], adjointF[wo + 5u]);
    let invM = body_inv_mass(bBody);
    let invI = tape_body_inv_inertia_world(step, bBody);
    gLam += invM * dot(rDir, vBar) + dot(invI * cross(rB, rDir), wBar);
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
  adjointF[ao + 11u] = 0.0;
}

var<workgroup> wgActiveRows: array<u32, ADJ_MAX_ACTIVE>;
var<workgroup> wgRhs: array<f32, ADJ_MAX_ACTIVE>;
var<workgroup> wgSol: array<f32, ADJ_MAX_ACTIVE>;
var<workgroup> wgCount: u32;

// Step 2: Assemble equilibrated active-set adjoint matrix A^T and solve A^T z = g_lambda
// with damped normal-equation regularization fallback (commit 282031a).
@compute @workgroup_size(64)
fn backward_solve_adjoint(@builtin(local_invocation_id) lid: vec3u) {
  let tid = lid.x;
  let step = tapeCtrl.step_index;
  let ub = tape_step_ubase(step);
  let rawRows = tapeU[ub + 0u];
  let maxCapRows = min(tapeCtrl.row_count, TAPE_MAX_CONTACTS) * 3u;
  let nRows = min(rawRows, maxCapRows);

  // Compact active row indices on thread 0 (single writer for all ADJ_OFF_OVERFLOW flags):
  //   ADJ_OFF_OVERFLOW + 0u: active rows > ADJ_MAX_ACTIVE
  //   ADJ_OFF_OVERFLOW + 1u: unsupported active contact on articulated link (body_kind == 2u)
  //   ADJ_OFF_OVERFLOW + 2u: pre-clamp contact tape overflow (rawRows > maxCapRows)
  //   ADJ_OFF_OVERFLOW + 3u: unsupported active/locked joint limit on articulated DOF
  //   ADJ_OFF_OVERFLOW + 4u: unsupported active velocity limit (joint or free-body)
  //   ADJ_OFF_OVERFLOW + 5u: unsupported joint friction row on articulated DOF
  if (tid == 0u) {
    if (rawRows > maxCapRows) {
      adjointF[ADJ_OFF_OVERFLOW + 2u] = max(adjointF[ADJ_OFF_OVERFLOW + 2u], f32(rawRows / 3u));
    }
    if (VLIM_FREE == 1u) {
      let nBodies = min(tapeU[ub + 2u], min(NB, TAPE_MAX_BODIES));
      for (var b = 0u; b < nBodies; b = b + 1u) {
        if (tapeF[tape_body_offset(step, b) + 13u] < -0.5) {
          adjointF[ADJ_OFF_OVERFLOW + 4u] = 1.0;
        }
      }
    }
    let nDofs = min(tapeU[ub + 3u], min(ND, TAPE_MAX_DOFS));
    for (var d = 0u; d < nDofs; d = d + 1u) {
      let dofFlags = u32(round(tapeF[tape_dof_offset(step, d) + 7u]));
      if ((dofFlags & 2u) != 0u) {
        adjointF[ADJ_OFF_OVERFLOW + 3u] = 1.0;
      }
      if ((dofFlags & 4u) != 0u) {
        adjointF[ADJ_OFF_OVERFLOW + 4u] = 1.0;
      }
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
        if ((aBody >= 0 && body_kind(aBody) == 2u) || (bBody >= 0 && body_kind(bBody) == 2u)) {
          adjointF[ADJ_OFF_OVERFLOW + 1u] = 1.0;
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

  // Assemble equilibrated A^T[b, a] = A[a, b] * scale[b] / scale[a] into adjointF[ADJ_OFF_MAT]
  let total = k * k;
  for (var idx = tid; idx < total; idx = idx + 64u) {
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
    if (pLoad != 0.0 && rowJ == parentRow) {
      val -= pLoad;
    }

    let scaleI = adjointF[aoi + 3u];
    let scaleJ = adjointF[aoj + 3u];
    adjointF[ADJ_OFF_MAT + b * k + a] = val * scaleJ / max(scaleI, 1e-12);
  }

  if (tid < k) {
    let row = wgActiveRows[tid];
    let ao = adj_row_offset(row);
    wgRhs[tid] = adjointF[ao + 2u] * adjointF[ao + 3u];
    wgSol[tid] = 0.0;
  }
  storageBarrier();
  workgroupBarrier();

  // Damped Gauss-Seidel / Kaczmarz solve on regularized normal equations (A^T)^T (A^T) z = (A^T)^T rhs
  // Thread 0 performs damped Cholesky / Gaussian elimination with partial pivoting for k <= ADJ_MAX_ACTIVE.
  if (tid == 0u) {
    let reg2 = F_TAPE_FALLBACK_REG * F_TAPE_FALLBACK_REG;
    for (var it = 0u; it < 64u; it = it + 1u) {
      for (var i = 0u; i < k; i = i + 1u) {
        var dotRow = 0.0;
        var normRowSq = reg2;
        for (var j = 0u; j < k; j = j + 1u) {
          let m = adjointF[ADJ_OFF_MAT + i * k + j];
          dotRow += m * wgSol[j];
          normRowSq += m * m;
        }
        let delta = (wgRhs[i] - dotRow) / normRowSq;
        for (var j = 0u; j < k; j = j + 1u) {
          wgSol[j] += delta * adjointF[ADJ_OFF_MAT + i * k + j];
        }
      }
    }
  }
  workgroupBarrier();

  if (tid < k) {
    let row = wgActiveRows[tid];
    let ao = adj_row_offset(row);
    let z = wgSol[tid] / max(adjointF[ao + 3u], 1e-12);
    adjointF[ao + 0u] = z;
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
      let ui = tape_row_uoffset(step, row);
      let aBody = i32(tapeU[ui + 0u]) - 1;
      let bBody = i32(tapeU[ui + 1u]) - 1;
      let fi = tape_row_foffset(step, row);
      let dir = vec3f(tapeF[fi + 0u], tapeF[fi + 1u], tapeF[fi + 2u]);
      let rA = vec3f(tapeF[fi + 4u], tapeF[fi + 5u], tapeF[fi + 6u]);
      let rB = vec3f(tapeF[fi + 8u], tapeF[fi + 9u], tapeF[fi + 10u]);
      if (aBody >= 0 && body_kind(aBody) == 1u) {
        let wo = ADJ_OFF_WRENCH + u32(aBody) * 6u;
        let df = -dir * sb;
        let dtq = -cross(rA, dir) * sb;
        adjointF[wo + 0u] += df.x; adjointF[wo + 1u] += df.y; adjointF[wo + 2u] += df.z;
        adjointF[wo + 3u] += dtq.x; adjointF[wo + 4u] += dtq.y; adjointF[wo + 5u] += dtq.z;
      }
      if (bBody >= 0 && body_kind(bBody) == 1u) {
        let wo = ADJ_OFF_WRENCH + u32(bBody) * 6u;
        let df = dir * sb;
        let dtq = cross(rB, dir) * sb;
        adjointF[wo + 0u] += df.x; adjointF[wo + 1u] += df.y; adjointF[wo + 2u] += df.z;
        adjointF[wo + 3u] += dtq.x; adjointF[wo + 4u] += dtq.y; adjointF[wo + 5u] += dtq.z;
      }
    }
  }
}

// Step 3: Pull back cotangents to initial velocities, joint forces (dtau), and PD targets
// using each recorded substep's exact effective mass and drive saturation branch.
@compute @workgroup_size(64)
fn backward_pullback_dofs(@builtin(global_invocation_id) gid: vec3u) {
  let a = gid.x;
  if (a >= NA) { return; }
  let step = tapeCtrl.step_index;
  let dt = tapeCtrl.dt;
  let ai = art_info(a);
  let nDof = ai.w;
  if (nDof == 0u) { return; }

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
    if (jt == JT_BALL || jt == JT_FREE) {
      art[A_Q + qs + n] = tapeF[tape_dof_offset(step, d0) + 6u];
    }
  }

  // Factor the exact articulated effective mass H = M(q_step) + diag(arm + dt*(damp + effKd) + dt^2*effKp)
  art_fk(a);
  art_factor(a);

  var rhs: array<f32, NDA>;
  var w: array<f32, NDA>;
  for (var i = 0u; i < NDA; i = i + 1u) { rhs[i] = 0.0; w[i] = 0.0; }
  for (var i = 0u; i < nDof; i = i + 1u) {
    let d = ai.z + i;
    let dq1 = adjointF[ADJ_OFF_DQ + d];
    rhs[i] = adjointF[ADJ_OFF_DQD + d] + dt * dq1;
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
      var effKp = kp;
      var effKd = kd;
      if (DRIVE_ROWS == 2u) {
        if ((u32(round(tapeF[off + 7u])) & 1u) != 0u) {
          effKp = 0.0;
          effKd = 0.0;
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
          effKp = 0.0;
          effKd = 0.0;
        }
      }

      let dq1 = adjointF[ADJ_OFF_DQ + d];
      let dqd1 = rhs[i];
      let wi = w[i];
      let springKe = dof_spring(d).x;

      adjointF[ADJ_OFF_DQ + d] = dq1 - dt * (effKp + springKe) * wi;
      adjointF[ADJ_OFF_DQD + d] = dqd1 - (dt * (damp + effKd) + dt * dt * effKp) * wi;
      adjointF[ADJ_OFF_DTAU + d] += dt * wi;
      adjointF[ADJ_OFF_DTGTQ + d] += dt * effKp * wi;
      adjointF[ADJ_OFF_DTGTQD + d] += dt * effKd * wi;
    }
  }
}
`
  );
}
