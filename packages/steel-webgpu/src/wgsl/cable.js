// WGSL compute shaders for Native Cables & O(N) Featherstone ABA RodTree Solver.
// Ported from steel-metal (`feat/native-cables`: RodMaterial.metal, RodTree.metal,
// and Colored/Articulation.metal `ff39aa7`).

import { HEADER } from './common.js';

const DEFAULT_ROD_CONSTS = {
  // Joint type enums (aligned with sim.js JT + JOINT_CABLE = 7)
  JT_PRISMATIC: 0,
  JT_REVOLUTE: 1,
  JT_BALL: 2,
  JT_FIXED: 3,
  JT_FREE: 4,
  JT_DISTANCE: 5,
  JT_D6: 6,
  JT_CABLE: 7,
  // Static buffer offsets (in vec4f for statF, u32 for statU)
  SF_BODY: 0,
  SF_CTRL: 0,
  CTRL_KIND: 0,
  RF_BODY: 0,
  RF_JOINT: 0,
  RF_ARM: 0,
  RF_ANCHOR: 0,
  RF_CLOS: 0,
  RU_ART: 8,
  RU_JOINT: 8,
  RU_BJ: 8,
  RU_SB: 8,
  RU_ANCHOR: 8,
  RU_CLOS: 8,
  RU_CHUNK_ART: 8,
  RU_CHUNK: 8,
  // Counts
  NB: 0,
  NA: 0,
  A_BF: 0,
  A_SLP: 0,
  ROD_NA: 0,
  ROD_NJ: 0,
  ROD_NB: 0,
  ROD_ND: 0,
  ROD_NC: 0,
  ROD_NCLOS: 0,
  ROD_NCHUNK: 0,
  ROD_CHUNK_ON: 0,
  ROD_CHUNK_LEVELS: 0,
  ROD_CHUNK_2LVL: 0,
  ROD_ALL_CHUNKED: 0,
  ROD_ALL_SPATIAL: 0,
  // Dynamic art[] float offsets for RodTree state & scratch
  A_ROD_Q: 0,
  A_ROD_QD: 0,
  A_ROD_VHAT: 0,
  A_ROD_TAU: 0,
  A_ROD_MMAT: 0,
  A_ROD_REC: 0,
  A_ROD_ACC: 0,
  A_ROD_TWIST: 0,
  A_ROD_DAHL: 0,
  A_ROD_SLP: 0,
  A_ROD_IMP: 0,
  A_ROD_EXTRA: 0,
  A_ROD_MAXJ: 0,
  A_ROD_TOUCH: 0,
  A_ROD_CLOS: 0,
  A_ROD_CLOS_K: 0,
  A_ROD_ANC_IMP: 0,
  A_ROD_RESP: 0,
  A_ROD_RESP_EXACT: 0,
  A_ROD_ACT: 0,
  A_ROD_WGT: 0,
  A_ROD_CHUNK: 0,
  // Poses buffer offset
  P_BODY: 0,
  // Warm-start table sizes
  WH: 4096,
  AH: 4096,
  // Feature flags & float parameters
  ROD_SLEEP_ON: 1,
  ROD_SLEEP_STEPS: 16,
  ROD_WARM_ON: 1,
  ROD_CLOS_ON: 0,
  F_ROD_LDAMP: 0.0,
  F_ROD_ADAMP: 0.0,
  F_ROD_MASS_LOAD: 0.0,
  F_ROD_SLEEP_LIN: 0.01,
  F_ROD_SLEEP_ANG: 0.05,
};

function mergeConsts(C) {
  const out = { ...DEFAULT_ROD_CONSTS };
  if (C && typeof C === 'object') {
    for (const [k, v] of Object.entries(C)) {
      if (v !== undefined && v !== null && !Number.isNaN(Number(v))) {
        out[k] = Number(v);
      }
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Exact Discrete Elastic Rod Material WGSL (mirrored from `RodMaterial.metal`)
// ---------------------------------------------------------------------------

export const ROD_MATERIAL_WGSL = /* wgsl */ `
struct RodAngularMeasure {
  alpha: vec3f,    // (bend_x, bend_y, twist)
  jw_row0: vec3f,  // d(bend_x) / d(phi)
  jw_row1: vec3f,  // d(bend_y) / d(phi)
  jw_row2: vec3f,  // d(twist)  / d(phi)
};

fn rod_angular_measure(q: vec4f) -> RodAngularMeasure {
  let t = qrot(q, vec3f(0.0, 0.0, 1.0));
  // 1 + t.z = 2 (w^2 + z^2): retains precision near a 180 deg fold.
  let denom = 2.0 * (q.w * q.w + q.z * q.z);
  let cr = vec3f(-t.y, t.x, 0.0);
  let c = length(cr);
  let d_cross0 = vec3f(t.z, 0.0, -t.x);
  let d_cross1 = vec3f(0.0, t.z, -t.y);

  var bend = vec3f(0.0);
  var d_bend0 = vec3f(0.0);
  var d_bend1 = vec3f(0.0);
  if (denom > 1.0e-12 && 2.0 * c <= 20.0 * denom) {
    let inv_denom = 1.0 / denom;
    bend = (2.0 * inv_denom) * cr;
    d_bend0 = (2.0 * inv_denom) * d_cross0 + (bend.x * inv_denom) * cr;
    d_bend1 = (2.0 * inv_denom) * d_cross1 + (bend.y * inv_denom) * cr;
  } else {
    let unit = select(vec3f(1.0, 0.0, 0.0), cr / max(c, 1.0e-12), c > 1.0e-12);
    bend = 20.0 * unit;
    let gain = 20.0 / max(c, 1.0e-3);
    let p00 = 1.0 - unit.x * unit.x;
    let p01 = -unit.x * unit.y;
    let p11 = 1.0 - unit.y * unit.y;
    d_bend0 = gain * (p00 * d_cross0 + p01 * d_cross1);
    d_bend1 = gain * (p01 * d_cross0 + p11 * d_cross1);
  }

  var twist = 0.0;
  var twist_row = vec3f(0.0, 0.0, 1.0);
  if (denom > 1.0e-12) {
    twist = atan2(2.0 * q.z * q.w, q.w * q.w - q.z * q.z);
    twist_row = vec3f(t.x / denom, t.y / denom, 1.0);
  } else {
    let normal = qrot(q, vec3f(1.0, 0.0, 0.0));
    twist = atan2(-normal.y, normal.x);
    twist_row = t;
  }

  return RodAngularMeasure(vec3f(bend.x, bend.y, twist), d_bend0, d_bend1, twist_row);
}

fn rod_angle_delta(a: vec3f, b: vec3f) -> vec3f {
  var d = a - b;
  d.z = atan2(sin(d.z), cos(d.z));
  return d;
}

fn rod_advance_dahl_stress(previous: f32, increment: f32, envelope: f32, decay: f32) -> f32 {
  var dir = 0.0;
  if (increment > 0.0) { dir = 1.0; }
  else if (increment < 0.0) { dir = -1.0; }
  let x = abs(increment) / decay;
  let frac = select(1.0 - exp(-x), x * (1.0 - 0.5 * x), x < 1.0e-3);
  return previous + (dir * envelope - previous) * frac;
}

fn rod_dahl_terms(prev_stress: f32, delta: f32, limit: f32, decay: f32, k: f32, rate: f32) -> vec2f {
  let bound = limit * k;
  if (bound <= 0.0 || decay <= 0.0) { return vec2f(0.0); }
  let stress = rod_advance_dahl_stress(prev_stress, delta, bound, decay);
  var loaded = abs(stress);
  if (rate > 0.0) { loaded = stress; }
  else if (rate < 0.0) { loaded = -stress; }
  return vec2f(stress, max(0.0, (bound - loaded) / decay));
}

fn rod_rotation_increment(w: vec3f, dt: f32) -> vec4f {
  let mag = length(w);
  if (mag * dt < 1.0e-4) {
    return normalize(vec4f(w * (0.5 * dt), 1.0));
  }
  let angle = mag * dt;
  let axis = w / mag;
  return vec4f(axis * sin(0.5 * angle), cos(0.5 * angle));
}

fn rod_rotation_displacement(q: vec4f, arm: vec3f) -> vec3f {
  let u = q.xyz;
  return 2.0 * cross(u, q.w * arm + cross(u, arm));
}
`;

// ---------------------------------------------------------------------------
// ColoredSolver JOINT_CABLE helpers (ported from `Colored/Articulation.metal` `ff39aa7`)
// ---------------------------------------------------------------------------

export const CABLE_COLORED_HELPERS = /* wgsl */ `
// JOINT_CABLE internal wrench, implicit stiffness block, and Dahl hysteresis
// helpers for ColoredSolver (matches steel-metal Colored/Articulation.metal).

struct ColoredCableEval {
  tau_lin: vec3f,
  tau_ang: vec3f,
  strain: vec3f,
  stress: vec3f,
  hd_lin: vec3f,
  hd_ang: vec3f,
  jw0: vec3f,
  jw1: vec3f,
  jw2: vec3f,
};

fn colored_cable_eval_3dof(
  qj: vec4f, q_rest: vec4f, w: vec3f,
  ke_ang: vec3f, kd_ang: vec3f, dt: f32,
  dahl_limit: f32, dahl_decay: f32, dahl_init: bool,
  prev_strain: vec3f, prev_stress: vec3f
) -> ColoredCableEval {
  let ang = rod_angular_measure(normalize(qj));
  let ref_m = rod_angular_measure(normalize(q_rest));
  let a0 = rod_angle_delta(ang.alpha, ref_m.alpha);
  let has_dahl = dahl_limit > 0.0 && dahl_decay > 0.0;
  let delta0 = select(vec3f(0.0), rod_angle_delta(a0, prev_strain), has_dahl && dahl_init);
  let rate = vec3f(dot(ang.jw_row0, w), dot(ang.jw_row1, w), dot(ang.jw_row2, w));

  var force_ang = vec3f(0.0);
  var hd_ang = vec3f(0.0);
  var new_stress = vec3f(0.0);

  let d0 = select(vec2f(0.0), rod_dahl_terms(prev_stress.x, delta0.x, dahl_limit, dahl_decay, ke_ang.x, rate.x), has_dahl && dahl_init);
  let deff0 = kd_ang.x + dt * (ke_ang.x + d0.y);
  force_ang.x = -(ke_ang.x * a0.x + d0.x + deff0 * rate.x);
  hd_ang.x = dt * deff0;
  new_stress.x = d0.x;

  let d1 = select(vec2f(0.0), rod_dahl_terms(prev_stress.y, delta0.y, dahl_limit, dahl_decay, ke_ang.y, rate.y), has_dahl && dahl_init);
  let deff1 = kd_ang.y + dt * (ke_ang.y + d1.y);
  force_ang.y = -(ke_ang.y * a0.y + d1.x + deff1 * rate.y);
  hd_ang.y = dt * deff1;
  new_stress.y = d1.x;

  let d2 = select(vec2f(0.0), rod_dahl_terms(prev_stress.z, delta0.z, dahl_limit, dahl_decay, ke_ang.z, rate.z), has_dahl && dahl_init);
  let deff2 = kd_ang.z + dt * (ke_ang.z + d2.y);
  force_ang.z = -(ke_ang.z * a0.z + d2.x + deff2 * rate.z);
  hd_ang.z = dt * deff2;
  new_stress.z = d2.x;

  let tau_ang = ang.jw_row0 * force_ang.x + ang.jw_row1 * force_ang.y + ang.jw_row2 * force_ang.z;
  return ColoredCableEval(
    vec3f(0.0), tau_ang, a0, new_stress, vec3f(0.0), hd_ang,
    ang.jw_row0, ang.jw_row1, ang.jw_row2
  );
}

fn colored_cable_eval_6dof(
  p: vec3f, qj: vec4f, q_rest: vec4f, v_com: vec3f, w: vec3f, lever: vec3f,
  ke_lin: vec3f, kd_lin: vec3f, ke_ang: vec3f, kd_ang: vec3f, dt: f32,
  dahl_limit: f32, dahl_decay: f32, dahl_init: bool,
  prev_strain: vec3f, prev_stress: vec3f
) -> ColoredCableEval {
  let base = colored_cable_eval_3dof(
    qj, q_rest, w, ke_ang, kd_ang, dt,
    dahl_limit, dahl_decay, dahl_init, prev_strain, prev_stress
  );
  let rate_lin = v_com + cross(lever, w);
  let deff_lin = kd_lin + dt * ke_lin;
  let force_lin = -(ke_lin * p + deff_lin * rate_lin);
  let hd_lin = dt * deff_lin;
  let tau_ang = cross(force_lin, lever) + base.tau_ang;
  return ColoredCableEval(
    force_lin, tau_ang, base.strain, base.stress, hd_lin, base.hd_ang,
    base.jw0, base.jw1, base.jw2
  );
}
`;

// ---------------------------------------------------------------------------
// Shared RodTree buffer accessors & 6x6 matrix helpers
// ---------------------------------------------------------------------------

const ROD_COMMON_WGSL = /* wgsl */ `
const ROD_CHAIN_REC_FLOATS: u32 = 148u; // B(36), W(36), S(36), Q(36), e(4)
const ROD_ABA_ACCUM_FLOATS: u32 = 48u;  // I(36), p(6), a(6)

struct RodXForm { p: vec3f, q: vec4f };

fn rod_xmul(a: RodXForm, b: RodXForm) -> RodXForm {
  return RodXForm(a.p + qrot(a.q, b.p), normalize(qmul(a.q, b.q)));
}

fn rod_xinv_point(xf: RodXForm, pt: vec3f) -> vec3f {
  return qinvrot(xf.q, pt - xf.p);
}

fn rod_art_jstart(a: u32) -> u32 { return statU[RU_ART + a * 4u + 0u]; }
fn rod_art_jend(a: u32)   -> u32 { return statU[RU_ART + a * 4u + 1u]; }
fn rod_art_dstart(a: u32) -> u32 { return statU[RU_ART + a * 4u + 2u]; }
fn rod_art_flags(a: u32)  -> u32 { return statU[RU_ART + a * 4u + 3u]; }

fn rod_j_type(j: u32)    -> u32 { return statU[RU_JOINT + j * 8u + 0u]; }
fn rod_j_pjoint(j: u32)  -> i32 { return i32(statU[RU_JOINT + j * 8u + 1u]) - 1; }
fn rod_j_pbody(j: u32)   -> i32 { return i32(statU[RU_JOINT + j * 8u + 2u]) - 1; }
fn rod_j_cbody(j: u32)   -> u32 { return statU[RU_JOINT + j * 8u + 3u]; }
fn rod_j_dstart(j: u32)  -> u32 { return statU[RU_JOINT + j * 8u + 4u]; }
fn rod_j_dcount(j: u32)  -> u32 { return statU[RU_JOINT + j * 8u + 5u]; }
fn rod_j_cstart(j: u32)  -> u32 { return statU[RU_JOINT + j * 8u + 6u]; }
fn rod_j_subend(j: u32)  -> u32 { return statU[RU_JOINT + j * 8u + 7u]; }

fn rod_b_inertia(b: u32) -> vec3f { return statF[RF_BODY + b * 2u].xyz; }
fn rod_b_mass(b: u32)    -> f32   { return statF[RF_BODY + b * 2u].w; }
fn rod_b_com(b: u32)     -> vec3f { return statF[RF_BODY + b * 2u + 1u].xyz; }
fn rod_b_radius(b: u32)  -> f32   { return statF[RF_BODY + b * 2u + 1u].w; }
fn rod_b_scene(b: u32)   -> u32   { return statU[RU_SB + b]; }
fn rod_b_gravity(csb: u32) -> vec3f {
  let no_grav = (u32(statF[SF_BODY + csb * 8u + 7u].w) & 2u) != 0u;
  return select(P.gravity.xyz, vec3f(0.0), no_grav);
}
fn rod_b_force(csb: u32) -> vec3f {
  let o = A_BF + csb * 8u;
  return vec3f(art[o], art[o + 1u], art[o + 2u]);
}
fn rod_b_torque(csb: u32) -> vec3f {
  let o = A_BF + csb * 8u + 4u;
  return vec3f(art[o], art[o + 1u], art[o + 2u]);
}

fn rod_j_xp(j: u32)      -> RodXForm {
  let o = RF_JOINT + j * 10u;
  return RodXForm(statF[o].xyz, statF[o + 1u]);
}
fn rod_j_xc(j: u32)      -> RodXForm {
  let o = RF_JOINT + j * 10u;
  return RodXForm(statF[o + 2u].xyz, statF[o + 3u]);
}
fn rod_j_axis(j: u32)    -> vec3f { return statF[RF_JOINT + j * 10u + 4u].xyz; }
fn rod_j_dahl(j: u32)    -> vec2f { return vec2f(statF[RF_JOINT + j * 10u + 2u].w, statF[RF_JOINT + j * 10u + 4u].w); }
fn rod_j_kelin(j: u32)   -> vec3f { return statF[RF_JOINT + j * 10u + 5u].xyz; }
fn rod_j_kdlin(j: u32)   -> vec3f { return statF[RF_JOINT + j * 10u + 6u].xyz; }
fn rod_j_keang(j: u32)   -> vec3f { return statF[RF_JOINT + j * 10u + 7u].xyz; }
fn rod_j_kdang(j: u32)   -> vec3f { return statF[RF_JOINT + j * 10u + 8u].xyz; }
fn rod_j_restq(j: u32)   -> vec4f { return statF[RF_JOINT + j * 10u + 9u]; }
fn rod_armature(d: u32)  -> f32   { return statF[RF_ARM + (d >> 2u)][d & 3u]; }

fn rod_anchor_sb(a: u32)         -> u32   { return statU[RU_ANCHOR + a * 2u]; }
fn rod_anchor_flags(a: u32)      -> u32   { return statU[RU_ANCHOR + a * 2u + 1u]; }
fn rod_anchor_pos(a: u32)        -> vec3f { return statF[RF_ANCHOR + a * 2u].xyz; }
fn rod_anchor_twist_sign(a: u32) -> f32   { return statF[RF_ANCHOR + a * 2u].w; }
fn rod_anchor_quat(a: u32)       -> vec4f { return statF[RF_ANCHOR + a * 2u + 1u]; }

fn rod_twist_state_at(t: f32) -> vec2f {
  if (CTRL_KIND != 3u) { return vec2f(0.0, 0.0); }
  let c = statF[SF_CTRL]; // (total_angle, t_start, t_end, 0)
  let dur = max(c.z - c.y, 1e-6);
  let u = clamp((t - c.y) / dur, 0.0, 1.0);
  // Smoothstep 3u^2 - 2u^3 and analytic derivative 6u(1-u)/dur
  let angle = c.x * (u * u * (3.0 - 2.0 * u));
  let rate = select(0.0, c.x * (6.0 * u * (1.0 - u)) / dur, t >= c.y && t <= c.z);
  return vec2f(angle, rate);
}

fn rod_twist_state() -> vec2f {
  return rod_twist_state_at(P.phase + (f32(P.substep) + 0.5) * P.dt);
}

fn rod_root_xwpj(a: u32, j: u32, tw_angle: f32) -> RodXForm {
  let anchor_sb_p1 = rod_anchor_sb(a);
  if (anchor_sb_p1 > 0u) {
    let asb = anchor_sb_p1 - 1u;
    let a_q = poses[P_BODY + asb * 2u + 1u];
    let a_com = statF[SF_BODY + asb * 8u + 1u].xyz;
    let a_pos = poses[P_BODY + asb * 2u].xyz - qrot(a_q, a_com);
    let xp_anchor = RodXForm(rod_anchor_pos(a), rod_anchor_quat(a));
    return rod_xmul(RodXForm(a_pos, a_q), xp_anchor);
  }
  var xwpj = rod_j_xp(j);
  let t_sgn = rod_anchor_twist_sign(a);
  if (abs(t_sgn) > 0.0 && CTRL_KIND == 3u) {
    let ax = qrot(xwpj.q, vec3f(0.0, 0.0, 1.0));
    xwpj.q = normalize(qmul(qaxis(ax, t_sgn * tw_angle), xwpj.q));
  }
  return xwpj;
}

fn rod_shift_wrench_vec(f: array<f32, 6>, e: vec3f) -> array<f32, 6> {
  let cr = cross(e, vec3f(f[0], f[1], f[2]));
  return array<f32, 6>(f[0], f[1], f[2], f[3] + cr.x, f[4] + cr.y, f[5] + cr.z);
}

fn rod_shift_twist_vec(v: array<f32, 6>, e: vec3f) -> array<f32, 6> {
  let cr = cross(vec3f(v[3], v[4], v[5]), e);
  return array<f32, 6>(v[0] + cr.x, v[1] + cr.y, v[2] + cr.z, v[3], v[4], v[5]);
}
`;

// ---------------------------------------------------------------------------
// Kernel 1: O(N) ABA Forward Pass (FK + bias + cable material linearization)
// ---------------------------------------------------------------------------

/**
 * WGSL O(N) ABA Pass 1: forward kinematics, Coriolis/bias velocities & body
 * inertial bias wrenches, and elastic/damping/Dahl internal forces + implicit
 * material mass blocks M_mat for extensible (6-DOF) & inextensible (3-DOF)
 * JOINT_CABLE, plus revolute/prismatic joints.
 */
export function rodTreeForwardWGSL(C) {
  const MC = mergeConsts(C);
  return (
    HEADER(MC, ['statF', 'statU', 'poses', 'vel', 'art']) +
    ROD_MATERIAL_WGSL +
    ROD_COMMON_WGSL +
    /* wgsl */ `
fn rod_fwd_fk_art(a: u32) -> bool {
  let j_start = rod_art_jstart(a);
  let j_end = rod_art_jend(a);
  let anchor_sb_p1 = rod_anchor_sb(a);
  let can_sleep = (ROD_SLEEP_ON == 1u) && (anchor_sb_p1 == 0u) && (CTRL_KIND != 3u);

  // Skip sleeping cable articulations unless woken by an external impulse, drag, or contact
  if (can_sleep && art[A_ROD_SLP + a * 2u + 1u] > 0.5) {
    var woke = art[A_ROD_TOUCH + a] > 0.5;
    if (!woke && P.pick_target.w > 0.5) {
      let pb = i32(P.pick_local.w);
      if (pb >= 0 && u32(pb) < NB && u32(statF[SF_BODY + u32(pb) * 8u].y) == 4u && u32(statF[SF_BODY + u32(pb) * 8u].z) == a) {
        woke = true;
      }
    }
    if (!woke) {
      for (var j = j_start; j < j_end; j = j + 1u) {
        let child = rod_j_cbody(j);
        let csb = rod_b_scene(child);
        let f_ext = rod_b_force(csb);
        let t_ext = rod_b_torque(csb);
        if (dot(f_ext, f_ext) + dot(t_ext, t_ext) > 0.0) { woke = true; break; }
        let imp_c = A_ROD_IMP + child * 6u;
        var imp_sq = 0.0;
        for (var k = 0u; k < 6u; k = k + 1u) {
          let v = art[imp_c + k];
          imp_sq += v * v;
        }
        if (imp_sq > 1.0e-12) { woke = true; break; }
      }
    }
    if (!woke) { return false; }
    art[A_ROD_SLP + a * 2u] = 0.0;
    art[A_ROD_SLP + a * 2u + 1u] = 0.0;
    art[A_SLP + (NB + NA + a) * 4u] = 0.0;
    art[A_SLP + (NB + NA + a) * 4u + 1u] = 0.0;
  }

  let tw_state = rod_twist_state();
  let root_twist_sign = rod_anchor_twist_sign(a);
  let is_spatial = (rod_art_flags(a) & 32u) != 0u;

  // Register-forwarded parent state for linear chains (falls back to global loads on branches).
  var prev_child: i32 = -1;
  var prev_pos = vec3f(0.0);
  var prev_q = vec4f(0.0, 0.0, 0.0, 1.0);
  var prev_com_w = vec3f(0.0);
  var prev_v_lin = vec3f(0.0);
  var prev_v_ang = vec3f(0.0);
  var prev_a_lin = vec3f(0.0);
  var prev_a_ang = vec3f(0.0);

  for (var j = j_start; j < j_end; j = j + 1u) {
    let parent = rod_j_pbody(j);
    let child = rod_j_cbody(j);
    let t = rod_j_type(j);
    let ds = rod_j_dstart(j);
    let dc = rod_j_dcount(j);
    let cs = rod_j_cstart(j);

    // 1. Forward Kinematics: compute child body world pose & COM
    var xwpj: RodXForm;
    var p_com_w = vec3f(0.0);
    if (parent >= 0) {
      if (parent == prev_child) {
        xwpj = rod_xmul(RodXForm(prev_pos, prev_q), rod_j_xp(j));
        p_com_w = prev_com_w;
      } else {
        let pb = u32(parent);
        let psb = rod_b_scene(pb);
        p_com_w = poses[P_BODY + psb * 2u].xyz;
        let p_q = poses[P_BODY + psb * 2u + 1u];
        let p_pos = p_com_w - qrot(p_q, rod_b_com(pb));
        xwpj = rod_xmul(RodXForm(p_pos, p_q), rod_j_xp(j));
      }
    } else {
      xwpj = rod_root_xwpj(a, j, tw_state.x);
    }

    var mp = vec3f(0.0);
    var mq = vec4f(0.0, 0.0, 0.0, 1.0);
    if (t == JT_FREE || (t == JT_CABLE && dc == 6u)) {
      mp = vec3f(art[A_ROD_Q + cs], art[A_ROD_Q + cs + 1u], art[A_ROD_Q + cs + 2u]);
      mq = normalize(vec4f(art[A_ROD_Q + cs + 3u], art[A_ROD_Q + cs + 4u], art[A_ROD_Q + cs + 5u], art[A_ROD_Q + cs + 6u]));
    } else if (t == JT_BALL || (t == JT_CABLE && dc == 3u)) {
      mq = normalize(vec4f(art[A_ROD_Q + cs], art[A_ROD_Q + cs + 1u], art[A_ROD_Q + cs + 2u], art[A_ROD_Q + cs + 3u]));
    } else if (t == JT_REVOLUTE) {
      mq = qaxis(rod_j_axis(j), art[A_ROD_Q + cs]);
    } else if (t == JT_PRISMATIC) {
      mp = rod_j_axis(j) * art[A_ROD_Q + cs];
    }

    let xw_cj = rod_xmul(xwpj, RodXForm(mp, mq));
    let xc = rod_j_xc(j);
    let xc_inv_q = qconj(xc.q);
    let xc_inv_p = qrot(xc_inv_q, -xc.p);
    let x_child = rod_xmul(xw_cj, RodXForm(xc_inv_p, xc_inv_q));
    let com_local = rod_b_com(child);
    let com_world = x_child.p + qrot(x_child.q, com_local);

    let csb = rod_b_scene(child);
    poses[P_BODY + csb * 2u] = vec4f(com_world, 0.0);
    poses[P_BODY + csb * 2u + 1u] = x_child.q;

    // 2. Child-COM spatial twist & Coriolis/centripetal bias acceleration
    var v_par_lin = vec3f(0.0);
    var v_par_ang = vec3f(0.0);
    var e_off = vec3f(0.0);
    if (parent >= 0) {
      if (parent == prev_child) {
        v_par_lin = prev_v_lin;
        v_par_ang = prev_v_ang;
      } else {
        let tw_p = A_ROD_TWIST + u32(parent) * 6u;
        v_par_lin = vec3f(art[tw_p], art[tw_p + 1u], art[tw_p + 2u]);
        v_par_ang = vec3f(art[tw_p + 3u], art[tw_p + 4u], art[tw_p + 5u]);
      }
      e_off = com_world - p_com_w;
    } else if (anchor_sb_p1 > 0u) {
      let asb = anchor_sb_p1 - 1u;
      v_par_lin = vel[asb * 2u].xyz;
      v_par_ang = vel[asb * 2u + 1u].xyz;
      e_off = com_world - poses[P_BODY + asb * 2u].xyz;
    } else if (abs(root_twist_sign) > 0.0 && CTRL_KIND == 3u) {
      let ax = qrot(xwpj.q, vec3f(0.0, 0.0, 1.0));
      v_par_ang = ax * (root_twist_sign * tw_state.y);
      e_off = com_world - xwpj.p;
    }
    if (ROD_ALL_SPATIAL == 1u) {
      let rec_e = A_ROD_REC + j * ROD_CHAIN_REC_FLOATS + 144u;
      art[rec_e + 0u] = e_off.x; art[rec_e + 1u] = e_off.y; art[rec_e + 2u] = e_off.z; art[rec_e + 3u] = 0.0;
    }

    let rot_p = xwpj.q;
    let child_arm = qrot(x_child.q, com_local - xc.p);
    var vj_lin = vec3f(0.0);
    var vj_ang = vec3f(0.0);
    if (t == JT_FREE || (t == JT_CABLE && dc == 6u)) {
      vj_lin = qrot(rot_p, vec3f(art[A_ROD_QD + ds], art[A_ROD_QD + ds + 1u], art[A_ROD_QD + ds + 2u]));
      vj_ang = qrot(rot_p, vec3f(art[A_ROD_QD + ds + 3u], art[A_ROD_QD + ds + 4u], art[A_ROD_QD + ds + 5u]));
    } else if (t == JT_BALL || (t == JT_CABLE && dc == 3u)) {
      vj_ang = qrot(rot_p, vec3f(art[A_ROD_QD + ds], art[A_ROD_QD + ds + 1u], art[A_ROD_QD + ds + 2u]));
      vj_lin = cross(vj_ang, child_arm);
    } else if (t == JT_REVOLUTE) {
      let ax = qrot(rot_p, rod_j_axis(j));
      vj_ang = ax * art[A_ROD_QD + ds];
      vj_lin = cross(vj_ang, child_arm);
    } else if (t == JT_PRISMATIC) {
      let ax = qrot(rot_p, rod_j_axis(j));
      vj_lin = ax * art[A_ROD_QD + ds];
    }

    let v_com = v_par_lin + cross(v_par_ang, e_off) + vj_lin;
    let v_ang = v_par_ang + vj_ang;
    let tw_c = A_ROD_TWIST + child * 6u;
    art[tw_c + 0u] = v_com.x; art[tw_c + 1u] = v_com.y; art[tw_c + 2u] = v_com.z;
    art[tw_c + 3u] = v_ang.x; art[tw_c + 4u] = v_ang.y; art[tw_c + 5u] = v_ang.z;
    vel[csb * 2u] = vec4f(v_com, 0.0);
    vel[csb * 2u + 1u] = vec4f(v_ang, 0.0);

    var a_com = vec3f(0.0);
    var a_ang = vec3f(0.0);
    if (!is_spatial && !(t == JT_FREE && parent < 0)) {
      var a_par_lin = vec3f(0.0);
      var a_par_ang = vec3f(0.0);
      if (parent >= 0) {
        if (parent == prev_child) {
          a_par_lin = prev_a_lin;
          a_par_ang = prev_a_ang;
        } else {
          let p_acc = A_ROD_ACC + u32(parent) * ROD_ABA_ACCUM_FLOATS;
          a_par_lin = vec3f(art[p_acc + 42u], art[p_acc + 43u], art[p_acc + 44u]);
          a_par_ang = vec3f(art[p_acc + 45u], art[p_acc + 46u], art[p_acc + 47u]);
        }
      }
      let centrip = cross(v_par_ang, cross(v_par_ang, e_off));
      let coriolis = 2.0 * cross(v_par_ang, vj_lin);
      if (t == JT_CABLE && dc == 6u) {
        a_ang = a_par_ang + cross(v_ang, vj_ang);
        a_com = a_par_lin + cross(a_par_ang, e_off) + centrip + coriolis + cross(vj_lin, vj_ang);
      } else if (t == JT_PRISMATIC) {
        a_ang = a_par_ang;
        a_com = a_par_lin + cross(a_par_ang, e_off) + centrip + coriolis;
      } else {
        a_ang = a_par_ang + cross(v_par_ang, vj_ang);
        a_com = a_par_lin + cross(a_par_ang, e_off) + centrip + coriolis + cross(vj_ang, cross(vj_ang, child_arm));
      }
    }
    let acc_base = A_ROD_ACC + child * ROD_ABA_ACCUM_FLOATS;
    art[acc_base + 42u] = a_com.x; art[acc_base + 43u] = a_com.y; art[acc_base + 44u] = a_com.z;
    art[acc_base + 45u] = a_ang.x; art[acc_base + 46u] = a_ang.y; art[acc_base + 47u] = a_ang.z;

    prev_child = i32(child);
    prev_pos = x_child.p;
    prev_q = x_child.q;
    prev_com_w = com_world;
    prev_v_lin = v_com;
    prev_v_ang = v_ang;
    prev_a_lin = a_com;
    prev_a_ang = a_ang;
  }
  return true;
}

fn rod_fwd_prep_joint(j: u32) {
  let child = rod_j_cbody(j);
  let csb = rod_b_scene(child);
  let t = rod_j_type(j);
  let ds = rod_j_dstart(j);
  let dc = rod_j_dcount(j);
  let cs = rod_j_cstart(j);
  let dt = P.dt;
  let g_b = rod_b_gravity(csb);
  let f_ext = rod_b_force(csb);
  let t_ext = rod_b_torque(csb);

  let acc_base = A_ROD_ACC + child * ROD_ABA_ACCUM_FLOATS;
  let x_child_q = poses[P_BODY + csb * 2u + 1u];
  let tw_c = A_ROD_TWIST + child * 6u;
  let v_com = vec3f(art[tw_c + 0u], art[tw_c + 1u], art[tw_c + 2u]);
  let v_ang = vec3f(art[tw_c + 3u], art[tw_c + 4u], art[tw_c + 5u]);
  let a_com = vec3f(art[acc_base + 42u], art[acc_base + 43u], art[acc_base + 44u]);
  let a_ang = vec3f(art[acc_base + 45u], art[acc_base + 46u], art[acc_base + 47u]);

  // 3. Body inertial bias wrench at child COM -> acc[36..41]
  // When ROD_ALL_SPATIAL == 1, also pre-populate acc[0..35] with world self-inertia in parallel!
  let m = rod_b_mass(child);
  let prin = rod_b_inertia(child);
  let acc_base_i = acc_base;
  for (var k = 0u; k < 36u; k = k + 1u) {
    art[acc_base_i + k] = 0.0;
  }
  if (ROD_ALL_SPATIAL == 1u) {
    let m_s = m * (1.0 + dt * max(F_ROD_LDAMP, 0.0));
    let p_s = prin * (1.0 + dt * max(F_ROD_ADAMP, 0.0));
    let R_b = qmat(x_child_q);
    let Iw = mat3x3f(R_b[0] * p_s.x, R_b[1] * p_s.y, R_b[2] * p_s.z) * transpose(R_b);
    art[acc_base_i + 0u] = m_s;
    art[acc_base_i + 7u] = m_s;
    art[acc_base_i + 14u] = m_s;
    art[acc_base_i + 21u] = Iw[0].x; art[acc_base_i + 22u] = Iw[1].x; art[acc_base_i + 23u] = Iw[2].x;
    art[acc_base_i + 27u] = Iw[0].y; art[acc_base_i + 28u] = Iw[1].y; art[acc_base_i + 29u] = Iw[2].y;
    art[acc_base_i + 33u] = Iw[0].z; art[acc_base_i + 34u] = Iw[1].z; art[acc_base_i + 35u] = Iw[2].z;
  }
  let mom = qrot(x_child_q, prin * qinvrot(x_child_q, v_ang));
  let ia_ang = qrot(x_child_q, prin * qinvrot(x_child_q, a_ang));
  let force_b = m * (a_com - g_b) + (m * max(F_ROD_LDAMP, 0.0)) * v_com - f_ext;
  let torque_b = ia_ang + cross(v_ang, mom) + max(F_ROD_ADAMP, 0.0) * mom - t_ext;
  art[acc_base + 36u] = force_b.x; art[acc_base + 37u] = force_b.y; art[acc_base + 38u] = force_b.z;
  art[acc_base + 39u] = torque_b.x; art[acc_base + 40u] = torque_b.y; art[acc_base + 41u] = torque_b.z;

  // 4. Joint internal forces (tau) & implicit material mass block (M_mat) accumulated in registers
  let m_base = A_ROD_MMAT + j * 36u;
  if (t == JT_CABLE) {
    let q_rest = rod_j_restq(j);
    let dahl_p = rod_j_dahl(j);
    let has_dahl = dahl_p.x > 0.0 && dahl_p.y > 0.0;
    let dahl_off = A_ROD_DAHL + j * 8u;
    var dahl_init = false;
    var prev_strain = vec3f(0.0);
    var prev_stress = vec3f(0.0);
    if (has_dahl) {
      dahl_init = art[dahl_off + 3u] > 0.5;
      prev_strain = vec3f(art[dahl_off], art[dahl_off + 1u], art[dahl_off + 2u]);
      prev_stress = vec3f(art[dahl_off + 4u], art[dahl_off + 5u], art[dahl_off + 6u]);
    }
    let ke_ang = rod_j_keang(j);
    let kd_ang = rod_j_kdang(j);
    let rest_ident = q_rest.x == 0.0 && q_rest.y == 0.0 && q_rest.z == 0.0;
    var ref_alpha = vec3f(0.0);
    if (!rest_ident) {
      ref_alpha = rod_angular_measure(q_rest).alpha;
    }

    if (dc == 3u) {
      let mq = normalize(vec4f(art[A_ROD_Q + cs], art[A_ROD_Q + cs + 1u], art[A_ROD_Q + cs + 2u], art[A_ROD_Q + cs + 3u]));
      let ang = rod_angular_measure(mq);
      let a0 = rod_angle_delta(ang.alpha, ref_alpha);
      var delta0 = vec3f(0.0);
      if (has_dahl && dahl_init) { delta0 = rod_angle_delta(a0, prev_strain); }
      let w = vec3f(art[A_ROD_QD + ds], art[A_ROD_QD + ds + 1u], art[A_ROD_QD + ds + 2u]);
      let rate0 = vec3f(dot(ang.jw_row0, w), dot(ang.jw_row1, w), dot(ang.jw_row2, w));
      let jw_rows = array<vec3f, 3>(ang.jw_row0, ang.jw_row1, ang.jw_row2);
      var f0 = vec3f(0.0);
      var ns = vec3f(0.0);
      var m00 = 0.0; var m01 = 0.0; var m02 = 0.0;
      var m11 = 0.0; var m12 = 0.0; var m22 = 0.0;
      for (var i = 0u; i < 3u; i = i + 1u) {
        let k_i = ke_ang[i];
        var dahl = vec2f(0.0);
        if (has_dahl && dahl_init) {
          dahl = rod_dahl_terms(prev_stress[i], delta0[i], dahl_p.x, dahl_p.y, k_i, rate0[i]);
        }
        ns[i] = dahl.x;
        let d_eff = kd_ang[i] + dt * (k_i + dahl.y);
        f0[i] = -(k_i * a0[i] + dahl.x + d_eff * rate0[i]);
        let hd = dt * d_eff;
        let jr = jw_rows[i];
        let hx = hd * jr.x;
        let hy = hd * jr.y;
        m00 = fma(hx, jr.x, m00);
        m01 = fma(hx, jr.y, m01);
        m02 = fma(hx, jr.z, m02);
        m11 = fma(hy, jr.y, m11);
        m12 = fma(hy, jr.z, m12);
        m22 = fma(hd * jr.z, jr.z, m22);
      }
      art[m_base + 0u] = m00; art[m_base + 1u] = m01; art[m_base + 2u] = m02;
      art[m_base + 6u] = m01; art[m_base + 7u] = m11; art[m_base + 8u] = m12;
      art[m_base + 12u] = m02; art[m_base + 13u] = m12; art[m_base + 14u] = m22;
      let tau = ang.jw_row0 * f0.x + ang.jw_row1 * f0.y + ang.jw_row2 * f0.z;
      art[A_ROD_TAU + ds + 0u] = tau.x;
      art[A_ROD_TAU + ds + 1u] = tau.y;
      art[A_ROD_TAU + ds + 2u] = tau.z;
      if (has_dahl) {
        art[dahl_off + 0u] = a0.x; art[dahl_off + 1u] = a0.y; art[dahl_off + 2u] = a0.z; art[dahl_off + 3u] = 1.0;
        art[dahl_off + 4u] = ns.x; art[dahl_off + 5u] = ns.y; art[dahl_off + 6u] = ns.z; art[dahl_off + 7u] = 0.0;
      }
    } else if (dc == 6u) {
      let mp = vec3f(art[A_ROD_Q + cs], art[A_ROD_Q + cs + 1u], art[A_ROD_Q + cs + 2u]);
      let mq = normalize(vec4f(art[A_ROD_Q + cs + 3u], art[A_ROD_Q + cs + 4u], art[A_ROD_Q + cs + 5u], art[A_ROD_Q + cs + 6u]));
      let ang = rod_angular_measure(mq);
      let a0 = rod_angle_delta(ang.alpha, ref_alpha);
      var delta0 = vec3f(0.0);
      if (has_dahl && dahl_init) { delta0 = rod_angle_delta(a0, prev_strain); }
      let v_loc = vec3f(art[A_ROD_QD + ds], art[A_ROD_QD + ds + 1u], art[A_ROD_QD + ds + 2u]);
      let w_loc = vec3f(art[A_ROD_QD + ds + 3u], art[A_ROD_QD + ds + 4u], art[A_ROD_QD + ds + 5u]);
      let xc = rod_j_xc(j);
      let r_ac = rod_xinv_point(xc, rod_b_com(child));
      let lever = qrot(mq, r_ac);
      let rate_lin = v_loc + cross(lever, w_loc);
      let rate_ang = vec3f(dot(ang.jw_row0, w_loc), dot(ang.jw_row1, w_loc), dot(ang.jw_row2, w_loc));
      let ke_lin = rod_j_kelin(j);
      let kd_lin = rod_j_kdlin(j);
      let s_rows = array<vec3f, 3>(
        vec3f(0.0, -lever.z, lever.y),
        vec3f(lever.z, 0.0, -lever.x),
        vec3f(-lever.y, lever.x, 0.0)
      );
      var m_blk: array<f32, 36>;
      var f_lin = vec3f(0.0);
      for (var i = 0u; i < 3u; i = i + 1u) {
        let k_i = ke_lin[i];
        let d_eff = kd_lin[i] + dt * k_i;
        f_lin[i] = -(k_i * mp[i] + d_eff * rate_lin[i]);
        let hd = dt * d_eff;
        m_blk[i * 6u + i] += hd;
        let sr = s_rows[i];
        for (var cc = 0u; cc < 3u; cc = cc + 1u) {
          let v = hd * sr[cc];
          m_blk[i * 6u + (3u + cc)] += v;
          m_blk[(3u + cc) * 6u + i] += v;
        }
        for (var rr = 0u; rr < 3u; rr = rr + 1u) {
          for (var cc = 0u; cc < 3u; cc = cc + 1u) {
            m_blk[(3u + rr) * 6u + (3u + cc)] += hd * sr[rr] * sr[cc];
          }
        }
      }
      let jw_rows = array<vec3f, 3>(ang.jw_row0, ang.jw_row1, ang.jw_row2);
      var f_ang = vec3f(0.0);
      var ns = vec3f(0.0);
      for (var i = 0u; i < 3u; i = i + 1u) {
        let k_i = ke_ang[i];
        var dahl = vec2f(0.0);
        if (has_dahl && dahl_init) {
          dahl = rod_dahl_terms(prev_stress[i], delta0[i], dahl_p.x, dahl_p.y, k_i, rate_ang[i]);
        }
        ns[i] = dahl.x;
        let d_eff = kd_ang[i] + dt * (k_i + dahl.y);
        f_ang[i] = -(k_i * a0[i] + dahl.x + d_eff * rate_ang[i]);
        let hd = dt * d_eff;
        let jr = jw_rows[i];
        for (var rr = 0u; rr < 3u; rr = rr + 1u) {
          for (var cc = 0u; cc < 3u; cc = cc + 1u) {
            m_blk[(3u + rr) * 6u + (3u + cc)] += hd * jr[rr] * jr[cc];
          }
        }
      }
      let tau_ang = cross(f_lin, lever) + ang.jw_row0 * f_ang.x + ang.jw_row1 * f_ang.y + ang.jw_row2 * f_ang.z;
      if (ROD_ALL_SPATIAL == 1u) {
        // Pre-rotate K_loc + diag(arm) and tau into world frame in parallel across all joints!
        for (var k = 0u; k < 6u; k = k + 1u) {
          m_blk[k * 6u + k] += rod_armature(ds + k);
        }
        let parent = rod_j_pbody(j);
        var xwpj_q: vec4f;
        if (parent >= 0) {
          let psb = rod_b_scene(u32(parent));
          xwpj_q = normalize(qmul(poses[P_BODY + psb * 2u + 1u], rod_j_xp(j).q));
        } else {
          let a_idx = select(0u, min(u32(statF[SF_BODY + csb * 8u].z), max(ROD_NA, 1u) - 1u), ROD_NA > 1u);
          xwpj_q = rod_root_xwpj(a_idx, j, rod_twist_state().x).q;
        }
        let Rp = qmat(xwpj_q);
        let RpT = transpose(Rp);
        let M00 = mat3x3f(
          vec3f(m_blk[0], m_blk[6], m_blk[12]),
          vec3f(m_blk[1], m_blk[7], m_blk[13]),
          vec3f(m_blk[2], m_blk[8], m_blk[14]),
        );
        let M01 = mat3x3f(
          vec3f(m_blk[3], m_blk[9], m_blk[15]),
          vec3f(m_blk[4], m_blk[10], m_blk[16]),
          vec3f(m_blk[5], m_blk[11], m_blk[17]),
        );
        let M11 = mat3x3f(
          vec3f(m_blk[21], m_blk[27], m_blk[33]),
          vec3f(m_blk[22], m_blk[28], m_blk[34]),
          vec3f(m_blk[23], m_blk[29], m_blk[35]),
        );
        let W00 = Rp * M00 * RpT;
        let W01 = Rp * M01 * RpT;
        let W10 = transpose(W01);
        let W11 = Rp * M11 * RpT;
        for (var rr = 0u; rr < 3u; rr = rr + 1u) {
          art[m_base + rr * 6u + 0u] = W00[0][rr]; art[m_base + rr * 6u + 1u] = W00[1][rr]; art[m_base + rr * 6u + 2u] = W00[2][rr];
          art[m_base + rr * 6u + 3u] = W01[0][rr]; art[m_base + rr * 6u + 4u] = W01[1][rr]; art[m_base + rr * 6u + 5u] = W01[2][rr];
          art[m_base + (3u + rr) * 6u + 0u] = W10[0][rr]; art[m_base + (3u + rr) * 6u + 1u] = W10[1][rr]; art[m_base + (3u + rr) * 6u + 2u] = W10[2][rr];
          art[m_base + (3u + rr) * 6u + 3u] = W11[0][rr]; art[m_base + (3u + rr) * 6u + 4u] = W11[1][rr]; art[m_base + (3u + rr) * 6u + 5u] = W11[2][rr];
        }
        let f_w = Rp * f_lin;
        let t_w = Rp * tau_ang;
        art[A_ROD_TAU + ds + 0u] = f_w.x; art[A_ROD_TAU + ds + 1u] = f_w.y; art[A_ROD_TAU + ds + 2u] = f_w.z;
        art[A_ROD_TAU + ds + 3u] = t_w.x; art[A_ROD_TAU + ds + 4u] = t_w.y; art[A_ROD_TAU + ds + 5u] = t_w.z;
      } else {
        for (var k = 0u; k < 36u; k = k + 1u) { art[m_base + k] = m_blk[k]; }
        art[A_ROD_TAU + ds + 0u] = f_lin.x;
        art[A_ROD_TAU + ds + 1u] = f_lin.y;
        art[A_ROD_TAU + ds + 2u] = f_lin.z;
        art[A_ROD_TAU + ds + 3u] = tau_ang.x;
        art[A_ROD_TAU + ds + 4u] = tau_ang.y;
        art[A_ROD_TAU + ds + 5u] = tau_ang.z;
      }
      if (has_dahl) {
        art[dahl_off + 0u] = a0.x; art[dahl_off + 1u] = a0.y; art[dahl_off + 2u] = a0.z; art[dahl_off + 3u] = 1.0;
        art[dahl_off + 4u] = ns.x; art[dahl_off + 5u] = ns.y; art[dahl_off + 6u] = ns.z; art[dahl_off + 7u] = 0.0;
      }
    }
  } else if (dc == 1u) {
    let k_s = select(rod_j_keang(j).x, rod_j_kelin(j).x, t == JT_PRISMATIC);
    let c_d = select(rod_j_kdang(j).x, rod_j_kdlin(j).x, t == JT_PRISMATIC);
    let d_eff = c_d + dt * k_s;
    art[A_ROD_TAU + ds] = -(k_s * art[A_ROD_Q + cs] + d_eff * art[A_ROD_QD + ds]);
    art[m_base] = dt * d_eff;
  } else {
    for (var rr = 0u; rr < dc; rr = rr + 1u) {
      art[A_ROD_TAU + ds + rr] = 0.0;
      for (var cc = 0u; cc < dc; cc = cc + 1u) {
        art[m_base + rr * 6u + cc] = 0.0;
      }
      if (ROD_ALL_SPATIAL == 1u && dc == 6u) {
        art[m_base + rr * 6u + rr] = rod_armature(ds + rr);
      }
    }
  }
}

// Stage 1 (per-articulation FK + twist + Coriolis bias accel): dispatch ceil(ROD_NA / 64).
@compute @workgroup_size(64)
fn main_fk(@builtin(global_invocation_id) gid: vec3u) {
  let a = gid.x;
  if (a >= ROD_NA) { return; }
  let _awake = rod_fwd_fk_art(a);
}

// Stage 2 (parallel per-joint inertia bias wrench + SO(3) + Dahl + M_mat/tau): dispatch ceil(ROD_NJ / 64).
@compute @workgroup_size(64)
fn main_prep(@builtin(global_invocation_id) gid: vec3u) {
  let j = gid.x;
  if (j >= ROD_NJ) { return; }
  if (ROD_SLEEP_ON == 1u && CTRL_KIND != 3u) {
    let child = rod_j_cbody(j);
    let csb = rod_b_scene(child);
    var a = 0u;
    if (ROD_NA > 1u) {
      a = min(u32(statF[SF_BODY + csb * 8u].z), max(ROD_NA, 1u) - 1u);
    }
    if (rod_anchor_sb(a) == 0u && art[A_ROD_SLP + a * 2u + 1u] > 0.5) { return; }
  }
  rod_fwd_prep_joint(j);
}

// Backward-compatible single-stage entry point (dispatch ceil(ROD_NA / 64)).
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let a = gid.x;
  if (a >= ROD_NA) { return; }
  if (!rod_fwd_fk_art(a)) { return; }
  let j_start = rod_art_jstart(a);
  let j_end = rod_art_jend(a);
  for (var j = j_start; j < j_end; j = j + 1u) {
    rod_fwd_prep_joint(j);
  }
}
`
  );
}

// ---------------------------------------------------------------------------
// Kernel 2: O(N) ABA Backward & Forward Sweeps + Contact / Closure Propagation + Sleep
// ---------------------------------------------------------------------------

/**
 * WGSL O(N) ABA Pass 2 & Pass 3:
 * - Leaf-to-root articulated inertia I^A & bias p^A accumulation with
 *   cancellation-free reduced inertia (6-DOF orthogonal form & Joseph form).
 * - Root-to-leaf acceleration / unconstrained velocity vHat & twist update.
 * - Active-subtree pruning (`maxActiveJ`), contact impulse propagation with
 *   warm-starting (`warm`), compliant loop-closure rows (`ROD_CLOS_ON`),
 *   semi-implicit Rodrigues integration, and cable sleeping (`ROD_SLEEP_ON`).
 */
export function rodTreeBackwardABAWGSL(C) {
  const MC = mergeConsts(C);
  return (
    HEADER(MC, ['statF', 'statU', 'poses', 'vel', 'art', 'warm']) +
    ROD_MATERIAL_WGSL +
    ROD_COMMON_WGSL +
    /* wgsl */ `
fn rod_m6_mul(A: array<f32, 36>, B: array<f32, 36>) -> array<f32, 36> {
  var C: array<f32, 36>;
  for (var r = 0u; r < 6u; r = r + 1u) {
    for (var c = 0u; c < 6u; c = c + 1u) {
      var s = 0.0;
      for (var k = 0u; k < 6u; k = k + 1u) { s += A[r * 6u + k] * B[k * 6u + c]; }
      C[r * 6u + c] = s;
    }
  }
  return C;
}

fn rod_m6_mul_t(A: array<f32, 36>, B: array<f32, 36>) -> array<f32, 36> {
  var C: array<f32, 36>;
  for (var r = 0u; r < 6u; r = r + 1u) {
    for (var c = 0u; c < 6u; c = c + 1u) {
      var s = 0.0;
      for (var k = 0u; k < 6u; k = k + 1u) { s += A[r * 6u + k] * B[c * 6u + k]; }
      C[r * 6u + c] = s;
    }
  }
  return C;
}

fn rod_m6_mul_at(A: array<f32, 36>, B: array<f32, 36>) -> array<f32, 36> {
  var C: array<f32, 36>;
  for (var r = 0u; r < 6u; r = r + 1u) {
    for (var c = 0u; c < 6u; c = c + 1u) {
      var s = 0.0;
      for (var k = 0u; k < 6u; k = k + 1u) { s += A[k * 6u + r] * B[k * 6u + c]; }
      C[r * 6u + c] = s;
    }
  }
  return C;
}

fn rod_m6_vec(A: array<f32, 36>, x: array<f32, 6>) -> array<f32, 6> {
  var y: array<f32, 6>;
  for (var r = 0u; r < 6u; r = r + 1u) {
    var s = 0.0;
    for (var c = 0u; c < 6u; c = c + 1u) { s += A[r * 6u + c] * x[c]; }
    y[r] = s;
  }
  return y;
}

fn rod_m6_tvec(A: array<f32, 36>, x: array<f32, 6>) -> array<f32, 6> {
  var y: array<f32, 6>;
  for (var r = 0u; r < 6u; r = r + 1u) {
    var s = 0.0;
    for (var c = 0u; c < 6u; c = c + 1u) { s += A[c * 6u + r] * x[c]; }
    y[r] = s;
  }
  return y;
}

fn rod_m6_inv(M_in: array<f32, 36>) -> array<f32, 36> {
  var aug = M_in;
  var inv: array<f32, 36>;
  for (var i = 0u; i < 6u; i = i + 1u) { inv[i * 6u + i] = 1.0; }
  for (var col = 0u; col < 6u; col = col + 1u) {
    var piv = col;
    var best = abs(aug[col * 6u + col]);
    for (var r = col + 1u; r < 6u; r = r + 1u) {
      let v = abs(aug[r * 6u + col]);
      if (v > best) { best = v; piv = r; }
    }
    if (piv != col) {
      for (var c = 0u; c < 6u; c = c + 1u) {
        let t1 = aug[col * 6u + c]; aug[col * 6u + c] = aug[piv * 6u + c]; aug[piv * 6u + c] = t1;
        let t2 = inv[col * 6u + c]; inv[col * 6u + c] = inv[piv * 6u + c]; inv[piv * 6u + c] = t2;
      }
    }
    let diag = aug[col * 6u + col];
    let inv_d = select(0.0, 1.0 / diag, abs(diag) > 1.0e-18);
    for (var c = 0u; c < 6u; c = c + 1u) {
      aug[col * 6u + c] *= inv_d;
      inv[col * 6u + c] *= inv_d;
    }
    for (var r = 0u; r < 6u; r = r + 1u) {
      if (r == col) { continue; }
      let f = aug[r * 6u + col];
      for (var c = 0u; c < 6u; c = c + 1u) {
        aug[r * 6u + c] -= f * aug[col * 6u + c];
        inv[r * 6u + c] -= f * inv[col * 6u + c];
      }
    }
  }
  return inv;
}

fn rod_shift_wrench_mat(M: array<f32, 36>, e: vec3f) -> array<f32, 36> {
  var tmp: array<f32, 36>;
  for (var c = 0u; c < 6u; c = c + 1u) {
    let cr = cross(e, vec3f(M[0u * 6u + c], M[1u * 6u + c], M[2u * 6u + c]));
    tmp[0u * 6u + c] = M[0u * 6u + c];
    tmp[1u * 6u + c] = M[1u * 6u + c];
    tmp[2u * 6u + c] = M[2u * 6u + c];
    tmp[3u * 6u + c] = M[3u * 6u + c] + cr.x;
    tmp[4u * 6u + c] = M[4u * 6u + c] + cr.y;
    tmp[5u * 6u + c] = M[5u * 6u + c] + cr.z;
  }
  var out_m: array<f32, 36>;
  for (var r = 0u; r < 6u; r = r + 1u) {
    let cr = cross(e, vec3f(tmp[r * 6u + 0u], tmp[r * 6u + 1u], tmp[r * 6u + 2u]));
    out_m[r * 6u + 0u] = tmp[r * 6u + 0u];
    out_m[r * 6u + 1u] = tmp[r * 6u + 1u];
    out_m[r * 6u + 2u] = tmp[r * 6u + 2u];
    out_m[r * 6u + 3u] = tmp[r * 6u + 3u] + cr.x;
    out_m[r * 6u + 4u] = tmp[r * 6u + 4u] + cr.y;
    out_m[r * 6u + 5u] = tmp[r * 6u + 5u] + cr.z;
  }
  return out_m;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let a = gid.x;
  if (a >= ROD_NA) { return; }

  let j_start = rod_art_jstart(a);
  let j_end = rod_art_jend(a);
  let dt = P.dt;

  // Check for wake events BEFORE skipping a sleeping cable articulation.
  // Always restore the constrained FK pose and zero gravity-integrated velocity while asleep,
  // and subtract gravity * dt before testing/harvesting an actual impact impulse.
  if (ROD_SLEEP_ON == 1u && art[A_ROD_SLP + a * 2u + 1u] > 0.5) {
    var woke = art[A_ROD_TOUCH + a] > 0.5;
    var wake_max_j = j_start;
    for (var j = j_start; j < j_end; j = j + 1u) {
      let parent = rod_j_pbody(j);
      let child = rod_j_cbody(j);
      let csb = rod_b_scene(child);
      let t = rod_j_type(j);
      let dc = rod_j_dcount(j);
      let cs = rod_j_cstart(j);

      // Restore constrained FK pose so gravity in solve/integrate cannot drift a sleeping cable.
      var xwpj = rod_j_xp(j);
      if (parent >= 0) {
        let pb = u32(parent);
        let psb = rod_b_scene(pb);
        let p_com = poses[P_BODY + psb * 2u].xyz;
        let p_q = poses[P_BODY + psb * 2u + 1u];
        let p_pos = p_com - qrot(p_q, rod_b_com(pb));
        xwpj = rod_xmul(RodXForm(p_pos, p_q), xwpj);
      }
      var mp = vec3f(0.0);
      var mq = vec4f(0.0, 0.0, 0.0, 1.0);
      if (t == JT_FREE || (t == JT_CABLE && dc == 6u)) {
        mp = vec3f(art[A_ROD_Q + cs], art[A_ROD_Q + cs + 1u], art[A_ROD_Q + cs + 2u]);
        mq = normalize(vec4f(art[A_ROD_Q + cs + 3u], art[A_ROD_Q + cs + 4u], art[A_ROD_Q + cs + 5u], art[A_ROD_Q + cs + 6u]));
      } else if (t == JT_BALL || (t == JT_CABLE && dc == 3u)) {
        mq = normalize(vec4f(art[A_ROD_Q + cs], art[A_ROD_Q + cs + 1u], art[A_ROD_Q + cs + 2u], art[A_ROD_Q + cs + 3u]));
      } else if (t == JT_REVOLUTE) {
        mq = qaxis(rod_j_axis(j), art[A_ROD_Q + cs]);
      } else if (t == JT_PRISMATIC) {
        mp = rod_j_axis(j) * art[A_ROD_Q + cs];
      }
      let xw_cj = rod_xmul(xwpj, RodXForm(mp, mq));
      let xc = rod_j_xc(j);
      let xc_inv_q = qconj(xc.q);
      let xc_inv_p = qrot(xc_inv_q, -xc.p);
      let x_child = rod_xmul(xw_cj, RodXForm(xc_inv_p, xc_inv_q));
      let com_world = x_child.p + qrot(x_child.q, rod_b_com(child));
      poses[P_BODY + csb * 2u] = vec4f(com_world, 0.0);
      poses[P_BODY + csb * 2u + 1u] = x_child.q;

      let f_ext = rod_b_force(csb);
      let t_ext = rod_b_torque(csb);
      if (dot(f_ext, f_ext) + dot(t_ext, t_ext) > 0.0) {
        woke = true;
        wake_max_j = j;
      }
      let imp_c = A_ROD_IMP + child * 6u;
      var imp_sq = 0.0;
      for (var k = 0u; k < 6u; k = k + 1u) {
        let v = art[imp_c + k];
        imp_sq += v * v;
      }
      if (imp_sq > 1.0e-12) {
        woke = true;
        wake_max_j = j;
      }
      let m_raw = rod_b_mass(child);
      if (dc > 0u && m_raw > 0.0 && m_raw < 1.0e5) {
        let tw_c = A_ROD_TWIST + child * 6u;
        let v_pre_lin = vec3f(art[tw_c], art[tw_c + 1u], art[tw_c + 2u]);
        let v_pre_ang = vec3f(art[tw_c + 3u], art[tw_c + 4u], art[tw_c + 5u]);
        let v_post_lin = vel[csb * 2u].xyz;
        let v_post_ang = vel[csb * 2u + 1u].xyz;
        // Only treat non-zero post-solve velocities as potential impacts (rigid-asleep bodies stay 0),
        // and subtract per-body gravity * dt so free-body gravity integration alone never wakes a sleeping cable.
        if (dot(v_post_lin, v_post_lin) > 1.0e-12 || dot(v_post_ang, v_post_ang) > 1.0e-12) {
          let dv_lin = v_post_lin - (v_pre_lin + rod_b_gravity(csb) * dt);
          let dv_ang = v_post_ang - v_pre_ang;
          if (length(dv_lin) > F_ROD_SLEEP_LIN || length(dv_ang) > F_ROD_SLEEP_ANG) {
            let prin_raw = rod_b_inertia(child);
            let R_c = qmat(x_child.q);
            let Iw_c = mat3x3f(R_c[0] * prin_raw.x, R_c[1] * prin_raw.y, R_c[2] * prin_raw.z) * transpose(R_c);
            let imp_lin = dv_lin * m_raw;
            let imp_ang = Iw_c * dv_ang;
            art[imp_c + 0u] += imp_lin.x;
            art[imp_c + 1u] += imp_lin.y;
            art[imp_c + 2u] += imp_lin.z;
            art[imp_c + 3u] += imp_ang.x;
            art[imp_c + 4u] += imp_ang.y;
            art[imp_c + 5u] += imp_ang.z;
            woke = true;
            wake_max_j = j;
          }
        }
        // Reset velocity so gravity never accumulates across sleeping substeps.
        vel[csb * 2u] = vec4f(v_pre_lin, 0.0);
        vel[csb * 2u + 1u] = vec4f(v_pre_ang, 0.0);
      }
    }
    if (woke) {
      art[A_ROD_SLP + a * 2u] = 0.0;
      art[A_ROD_SLP + a * 2u + 1u] = 0.0;
      art[A_ROD_TOUCH + a] = 1.0;
      art[A_ROD_MAXJ + a] = f32(wake_max_j);
    }
    return;
  }

  let lin_scale = 1.0 + dt * max(F_ROD_LDAMP, 0.0);
  let ang_scale = 1.0 + dt * max(F_ROD_ADAMP, 0.0);

  // -------------------------------------------------------------------------
  // Pass 1.5: Restore exact pre-step FK poses from A_ROD_Q and harvest contact
  // velocity deltas from solve into spatial impulses A_ROD_IMP.
  // -------------------------------------------------------------------------
  var has_contact = false;
  var max_contact_j = j_start;
  for (var j = j_start; j < j_end; j = j + 1u) {
    let parent = rod_j_pbody(j);
    let child = rod_j_cbody(j);
    let csb = rod_b_scene(child);
    let t = rod_j_type(j);
    let dc = rod_j_dcount(j);
    let cs = rod_j_cstart(j);

    var xwpj = rod_j_xp(j);
    if (parent >= 0) {
      let pb = u32(parent);
      let psb = rod_b_scene(pb);
      let p_com = poses[P_BODY + psb * 2u].xyz;
      let p_q = poses[P_BODY + psb * 2u + 1u];
      let p_pos = p_com - qrot(p_q, rod_b_com(pb));
      xwpj = rod_xmul(RodXForm(p_pos, p_q), xwpj);
    }
    var mp = vec3f(0.0);
    var mq = vec4f(0.0, 0.0, 0.0, 1.0);
    if (t == JT_FREE || (t == JT_CABLE && dc == 6u)) {
      mp = vec3f(art[A_ROD_Q + cs], art[A_ROD_Q + cs + 1u], art[A_ROD_Q + cs + 2u]);
      mq = normalize(vec4f(art[A_ROD_Q + cs + 3u], art[A_ROD_Q + cs + 4u], art[A_ROD_Q + cs + 5u], art[A_ROD_Q + cs + 6u]));
    } else if (t == JT_BALL || (t == JT_CABLE && dc == 3u)) {
      mq = normalize(vec4f(art[A_ROD_Q + cs], art[A_ROD_Q + cs + 1u], art[A_ROD_Q + cs + 2u], art[A_ROD_Q + cs + 3u]));
    } else if (t == JT_REVOLUTE) {
      mq = qaxis(rod_j_axis(j), art[A_ROD_Q + cs]);
    } else if (t == JT_PRISMATIC) {
      mp = rod_j_axis(j) * art[A_ROD_Q + cs];
    }
    let xw_cj = rod_xmul(xwpj, RodXForm(mp, mq));
    let xc = rod_j_xc(j);
    let xc_inv_q = qconj(xc.q);
    let xc_inv_p = qrot(xc_inv_q, -xc.p);
    let x_child = rod_xmul(xw_cj, RodXForm(xc_inv_p, xc_inv_q));
    let com_world = x_child.p + qrot(x_child.q, rod_b_com(child));
    poses[P_BODY + csb * 2u] = vec4f(com_world, 0.0);
    poses[P_BODY + csb * 2u + 1u] = x_child.q;

    let m_raw = rod_b_mass(child);
    if (dc > 0u && m_raw > 0.0 && m_raw < 1.0e5) {
      let tw_c = A_ROD_TWIST + child * 6u;
      let v_pre_lin = vec3f(art[tw_c], art[tw_c + 1u], art[tw_c + 2u]);
      let v_pre_ang = vec3f(art[tw_c + 3u], art[tw_c + 4u], art[tw_c + 5u]);
      let v_post_lin = vel[csb * 2u].xyz;
      let v_post_ang = vel[csb * 2u + 1u].xyz;
      let dv_lin = v_post_lin - (v_pre_lin + rod_b_gravity(csb) * dt);
      let dv_ang = v_post_ang - v_pre_ang;
      if (dot(dv_lin, dv_lin) > 1.0e-10 || dot(dv_ang, dv_ang) > 1.0e-10) {
        let prin_raw = rod_b_inertia(child);
        let R_c = qmat(x_child.q);
        let Iw_c = mat3x3f(R_c[0] * prin_raw.x, R_c[1] * prin_raw.y, R_c[2] * prin_raw.z) * transpose(R_c);
        let imp_lin = dv_lin * m_raw;
        let imp_ang = Iw_c * dv_ang;
        let imp_c = A_ROD_IMP + child * 6u;
        art[imp_c + 0u] += imp_lin.x;
        art[imp_c + 1u] += imp_lin.y;
        art[imp_c + 2u] += imp_lin.z;
        art[imp_c + 3u] += imp_ang.x;
        art[imp_c + 4u] += imp_ang.y;
        art[imp_c + 5u] += imp_ang.z;
        has_contact = true;
        max_contact_j = j;
      }
    }
  }
  if (has_contact) {
    art[A_ROD_TOUCH + a] = 1.0;
    art[A_ROD_MAXJ + a] = f32(max_contact_j);
  }

  // -------------------------------------------------------------------------
  // Pass 2: Leaf-to-root O(N) ABA factorization
  // -------------------------------------------------------------------------
  for (var jj = j_end; jj > j_start; jj = jj - 1u) {
    let j = jj - 1u;
    let parent = rod_j_pbody(j);
    let child = rod_j_cbody(j);
    let csb = rod_b_scene(child);
    let t = rod_j_type(j);
    let ds = rod_j_dstart(j);
    let dc = rod_j_dcount(j);

    let com_c = poses[P_BODY + csb * 2u].xyz;
    let rot_b = poses[P_BODY + csb * 2u + 1u];
    var e_off = vec3f(0.0);
    if (parent >= 0) {
      let psb = rod_b_scene(u32(parent));
      e_off = com_c - poses[P_BODY + psb * 2u].xyz;
    }

    let rec_base = A_ROD_REC + j * ROD_CHAIN_REC_FLOATS;
    art[rec_base + 144u] = e_off.x;
    art[rec_base + 145u] = e_off.y;
    art[rec_base + 146u] = e_off.z;
    art[rec_base + 147u] = 0.0;

    // Load child body world inertia + accumulated child I_red
    let m = rod_b_mass(child) * lin_scale;
    let prin = rod_b_inertia(child) * ang_scale;
    let R = qmat(rot_b);
    let Iw = mat3x3f(R[0] * prin.x, R[1] * prin.y, R[2] * prin.z) * transpose(R);

    let acc_base = A_ROD_ACC + child * ROD_ABA_ACCUM_FLOATS;
    var Ia: array<f32, 36>;
    for (var k = 0u; k < 36u; k = k + 1u) { Ia[k] = art[acc_base + k]; }
    Ia[0u] += m; Ia[7u] += m; Ia[14u] += m;
    for (var r = 0u; r < 3u; r = r + 1u) {
      for (var c = 0u; c < 3u; c = c + 1u) {
        Ia[(3u + r) * 6u + (3u + c)] += Iw[c][r];
      }
    }
    var pa: array<f32, 6>;
    for (var k = 0u; k < 6u; k = k + 1u) { pa[k] = art[acc_base + 36u + k]; }

    if (dc == 0u) {
      // FIXED joint: B = T_f(e), W = S = Q = 0
      for (var k = 0u; k < 144u; k = k + 1u) { art[rec_base + k] = 0.0; }
      for (var i = 0u; i < 6u; i = i + 1u) { art[rec_base + i * 6u + i] = 1.0; }
      art[rec_base + 3u * 6u + 1u] = -e_off.z; art[rec_base + 3u * 6u + 2u] =  e_off.y;
      art[rec_base + 4u * 6u + 0u] =  e_off.z; art[rec_base + 4u * 6u + 2u] = -e_off.x;
      art[rec_base + 5u * 6u + 0u] = -e_off.y; art[rec_base + 5u * 6u + 1u] =  e_off.x;
      if (parent >= 0) {
        let sI = rod_shift_wrench_mat(Ia, e_off);
        let sP = rod_shift_wrench_vec(pa, e_off);
        let p_acc = A_ROD_ACC + u32(parent) * ROD_ABA_ACCUM_FLOATS;
        for (var k = 0u; k < 36u; k = k + 1u) { art[p_acc + k] += sI[k]; }
        for (var k = 0u; k < 6u; k = k + 1u) { art[p_acc + 36u + k] += sP[k]; }
      }
      continue;
    }

    // Build child-COM motion subspace S (6 x dc, zero-padded to 6x6)
    var xwpj = rod_j_xp(j);
    if (parent >= 0) {
      let pb = u32(parent);
      let psb = rod_b_scene(pb);
      let p_q = poses[P_BODY + psb * 2u + 1u];
      let p_pos = poses[P_BODY + psb * 2u].xyz - qrot(p_q, rod_b_com(pb));
      xwpj = rod_xmul(RodXForm(p_pos, p_q), xwpj);
    }
    let rot_p = xwpj.q;
    var S: array<f32, 36>;
    if (dc == 6u) {
      let Rp = qmat(rot_p);
      for (var c = 0u; c < 3u; c = c + 1u) {
        S[0u * 6u + c] = Rp[c].x; S[1u * 6u + c] = Rp[c].y; S[2u * 6u + c] = Rp[c].z;
        S[3u * 6u + (3u + c)] = Rp[c].x; S[4u * 6u + (3u + c)] = Rp[c].y; S[5u * 6u + (3u + c)] = Rp[c].z;
      }
    } else if (dc == 3u) {
      let xc = rod_j_xc(j);
      let child_arm = qrot(rot_b, rod_b_com(child) - xc.p);
      let Rp = qmat(rot_p);
      for (var c = 0u; c < 3u; c = c + 1u) {
        let lin = cross(Rp[c], child_arm);
        S[0u * 6u + c] = lin.x; S[1u * 6u + c] = lin.y; S[2u * 6u + c] = lin.z;
        S[3u * 6u + c] = Rp[c].x; S[4u * 6u + c] = Rp[c].y; S[5u * 6u + c] = Rp[c].z;
      }
    } else {
      let ax = qrot(rot_p, rod_j_axis(j));
      if (t == JT_PRISMATIC) {
        S[0u] = ax.x; S[6u] = ax.y; S[12u] = ax.z;
      } else {
        let xc = rod_j_xc(j);
        let child_arm = qrot(rot_b, rod_b_com(child) - xc.p);
        let lin = cross(ax, child_arm);
        S[0u] = lin.x; S[6u] = lin.y; S[12u] = lin.z;
        S[18u] = ax.x; S[24u] = ax.y; S[30u] = ax.z;
      }
    }

    let U = rod_m6_mul(Ia, S);
    let m_base = A_ROD_MMAT + j * 36u;
    var K: array<f32, 36>;
    for (var r = 0u; r < dc; r = r + 1u) {
      for (var c = 0u; c < dc; c = c + 1u) {
        let arm = select(0.0, rod_armature(ds + r), r == c);
        K[r * 6u + c] = art[m_base + r * 6u + c] + arm;
      }
    }

    let STU = rod_m6_mul_at(S, U);
    var D: array<f32, 36>;
    for (var r = 0u; r < 6u; r = r + 1u) {
      for (var c = 0u; c < 6u; c = c + 1u) {
        if (r < dc && c < dc) {
          var v = STU[r * 6u + c] + K[r * 6u + c];
          if (r == c) {
            v *= (1.0 + F_ROD_MASS_LOAD);
            K[r * 6u + c] = v - STU[r * 6u + c];
          }
          D[r * 6u + c] = v;
        } else {
          D[r * 6u + c] = select(0.0, 1.0, r == c);
        }
      }
    }

    var Dinv = rod_m6_inv(D);
    for (var r = 0u; r < 6u; r = r + 1u) {
      for (var c = 0u; c < 6u; c = c + 1u) {
        if (r >= dc || c >= dc) { Dinv[r * 6u + c] = 0.0; }
      }
    }

    let Wu = rod_m6_mul(U, Dinv);
    let W_pos = rod_m6_mul_t(Dinv, S);
    var W: array<f32, 36>;
    for (var k = 0u; k < 36u; k = k + 1u) { W[k] = -W_pos[k]; }

    let WuST = rod_m6_mul_t(Wu, S);
    var Pmat: array<f32, 36>;
    for (var r = 0u; r < 6u; r = r + 1u) {
      for (var c = 0u; c < 6u; c = c + 1u) {
        Pmat[r * 6u + c] = select(0.0, 1.0, r == c) - WuST[r * 6u + c];
      }
    }

    // B = T_f(e) * Pmat
    var Bmat: array<f32, 36>;
    for (var c = 0u; c < 6u; c = c + 1u) {
      let cr = cross(e_off, vec3f(Pmat[0u * 6u + c], Pmat[1u * 6u + c], Pmat[2u * 6u + c]));
      Bmat[0u * 6u + c] = Pmat[0u * 6u + c];
      Bmat[1u * 6u + c] = Pmat[1u * 6u + c];
      Bmat[2u * 6u + c] = Pmat[2u * 6u + c];
      Bmat[3u * 6u + c] = Pmat[3u * 6u + c] + cr.x;
      Bmat[4u * 6u + c] = Pmat[4u * 6u + c] + cr.y;
      Bmat[5u * 6u + c] = Pmat[5u * 6u + c] + cr.z;
    }

    // Q = -Wu^T * T_v(e)
    var Qmat: array<f32, 36>;
    for (var r = 0u; r < 6u; r = r + 1u) {
      let m0 = -Wu[0u * 6u + r];
      let m1 = -Wu[1u * 6u + r];
      let m2 = -Wu[2u * 6u + r];
      let cr = cross(e_off, vec3f(m0, m1, m2));
      Qmat[r * 6u + 0u] = m0;
      Qmat[r * 6u + 1u] = m1;
      Qmat[r * 6u + 2u] = m2;
      Qmat[r * 6u + 3u] = -Wu[3u * 6u + r] + cr.x;
      Qmat[r * 6u + 4u] = -Wu[4u * 6u + r] + cr.y;
      Qmat[r * 6u + 5u] = -Wu[5u * 6u + r] + cr.z;
    }

    // Store chain record CR[j] = (B, W, S, Q, e)
    for (var k = 0u; k < 36u; k = k + 1u) {
      art[rec_base + 0u + k] = Bmat[k];
      art[rec_base + 36u + k] = W[k];
      art[rec_base + 72u + k] = S[k];
      art[rec_base + 108u + k] = Qmat[k];
    }

    let st_pa = rod_m6_tvec(S, pa);
    var u_vec: array<f32, 6>;
    for (var k = 0u; k < dc; k = k + 1u) { u_vec[k] = art[A_ROD_TAU + ds + k] - st_pa[k]; }
    let d_inv_u = rod_m6_vec(Dinv, u_vec);
    for (var k = 0u; k < 6u; k = k + 1u) { art[acc_base + 42u + k] = d_inv_u[k]; }

    if (parent >= 0) {
      var Ired: array<f32, 36>;
      if (dc == 6u) {
        // Cancellation-free 6-DOF form: I_red = 0.5 * (Wu * K * S^T + transpose)
        Ired = rod_m6_mul_t(rod_m6_mul(Wu, K), S);
      } else {
        // Joseph form: I_red = P * Ia * P^T + Wu * K * Wu^T
        let t1 = rod_m6_mul_t(rod_m6_mul(Pmat, Ia), Pmat);
        let t2 = rod_m6_mul_t(rod_m6_mul(Wu, K), Wu);
        for (var k = 0u; k < 36u; k = k + 1u) { Ired[k] = t1[k] + t2[k]; }
      }
      // Symmetrize Ired
      for (var r = 0u; r < 6u; r = r + 1u) {
        for (var c = r + 1u; c < 6u; c = c + 1u) {
          let avg = 0.5 * (Ired[r * 6u + c] + Ired[c * 6u + r]);
          Ired[r * 6u + c] = avg;
          Ired[c * 6u + r] = avg;
        }
      }
      let sI = rod_shift_wrench_mat(Ired, e_off);
      let u_du = rod_m6_vec(U, d_inv_u);
      var p_pass: array<f32, 6>;
      for (var k = 0u; k < 6u; k = k + 1u) { p_pass[k] = pa[k] + u_du[k]; }
      let sP = rod_shift_wrench_vec(p_pass, e_off);
      let p_acc = A_ROD_ACC + u32(parent) * ROD_ABA_ACCUM_FLOATS;
      for (var k = 0u; k < 36u; k = k + 1u) { art[p_acc + k] += sI[k]; }
      for (var k = 0u; k < 6u; k = k + 1u) { art[p_acc + 36u + k] += sP[k]; }
    }
  }

  // -------------------------------------------------------------------------
  // Pass 3: Root-to-leaf acceleration / unconstrained velocity vHat & twists
  // -------------------------------------------------------------------------
  for (var j = j_start; j < j_end; j = j + 1u) {
    let parent = rod_j_pbody(j);
    let child = rod_j_cbody(j);
    let ds = rod_j_dstart(j);
    let dc = rod_j_dcount(j);
    let rec_base = A_ROD_REC + j * ROD_CHAIN_REC_FLOATS;
    let e_off = vec3f(art[rec_base + 144u], art[rec_base + 145u], art[rec_base + 146u]);

    var a_par: array<f32, 6>;
    if (parent >= 0) {
      let p_acc = A_ROD_ACC + u32(parent) * ROD_ABA_ACCUM_FLOATS;
      for (var k = 0u; k < 6u; k = k + 1u) { a_par[k] = art[p_acc + 36u + k]; }
    }
    let a_par_s = rod_shift_twist_vec(a_par, e_off);

    var S: array<f32, 36>;
    var Q: array<f32, 36>;
    for (var k = 0u; k < 36u; k = k + 1u) {
      S[k] = art[rec_base + 72u + k];
      Q[k] = art[rec_base + 108u + k];
    }
    let acc_base = A_ROD_ACC + child * ROD_ABA_ACCUM_FLOATS;
    let q_apar = rod_m6_vec(Q, a_par);
    var qdd: array<f32, 6>;
    for (var k = 0u; k < dc; k = k + 1u) {
      qdd[k] = art[acc_base + 42u + k] + q_apar[k];
    }
    let s_qdd = rod_m6_vec(S, qdd);
    for (var k = 0u; k < 6u; k = k + 1u) {
      art[acc_base + 36u + k] = a_par_s[k] + s_qdd[k];
    }

    var v_hat: array<f32, 6>;
    for (var k = 0u; k < dc; k = k + 1u) {
      let vh = art[A_ROD_QD + ds + k] + dt * qdd[k];
      v_hat[k] = vh;
      art[A_ROD_VHAT + ds + k] = vh;
    }
    var v_par: array<f32, 6>;
    if (parent >= 0) {
      let tw_p = A_ROD_TWIST + u32(parent) * 6u;
      for (var k = 0u; k < 6u; k = k + 1u) { v_par[k] = art[tw_p + k]; }
    }
    let v_par_s = rod_shift_twist_vec(v_par, e_off);
    let s_vh = rod_m6_vec(S, v_hat);
    let tw_c = A_ROD_TWIST + child * 6u;
    for (var k = 0u; k < 6u; k = k + 1u) { art[tw_c + k] = v_par_s[k] + s_vh[k]; }
  }

  // -------------------------------------------------------------------------
  // Pass 4: Active-subtree pruned O(N) contact & loop-closure impulse propagation
  // -------------------------------------------------------------------------
  let touched = art[A_ROD_TOUCH + a] > 0.5;
  if (touched || ROD_CLOS_ON == 1u) {
    // Active-subtree pruning: only sweep up to max_active_j <= j_end - 1
    let max_j_raw = u32(art[A_ROD_MAXJ + a]);
    let max_j = min(max_j_raw, j_end - 1u);

    // Warm-start scale hook (consumed from warm table when ROD_WARM_ON == 1u)
    let warm_scale = select(0.0, P.warm_scale, ROD_WARM_ON == 1u);
    if (warm_scale > 0.0) {
      let w_slot = (a * 10u) % (10u * WH);
      let _w_probe = atomicLoad(&warm[w_slot]);
      if (_w_probe == 0xFFFFFFFFu) {
        art[A_ROD_TOUCH + a] = 1.0;
      }
    }

    for (var j = j_start; j < j_end; j = j + 1u) {
      let child = rod_j_cbody(j);
      let ex = A_ROD_EXTRA + child * 12u;
      for (var k = 0u; k < 12u; k = k + 1u) { art[ex + k] = 0.0; }
    }

    // Leaf-to-root impulse accumulation: p_c = -imp_c + sum(B_k * p_k), w_c = W_c * p_c
    for (var jj = max_j + 1u; jj > j_start; jj = jj - 1u) {
      let j = jj - 1u;
      let parent = rod_j_pbody(j);
      let child = rod_j_cbody(j);
      let rec_base = A_ROD_REC + j * ROD_CHAIN_REC_FLOATS;
      let ex_c = A_ROD_EXTRA + child * 12u;
      let imp_c = A_ROD_IMP + child * 6u;

      var p_vec: array<f32, 6>;
      for (var k = 0u; k < 6u; k = k + 1u) {
        p_vec[k] = -art[imp_c + k] + art[ex_c + k];
        art[imp_c + k] = 0.0;
      }
      var W: array<f32, 36>;
      for (var k = 0u; k < 36u; k = k + 1u) { W[k] = art[rec_base + 36u + k]; }
      let w_vec = rod_m6_vec(W, p_vec);
      for (var k = 0u; k < 6u; k = k + 1u) { art[ex_c + 6u + k] = w_vec[k]; }

      if (parent >= 0) {
        var B: array<f32, 36>;
        for (var k = 0u; k < 36u; k = k + 1u) { B[k] = art[rec_base + k]; }
        let b_p = rod_m6_vec(B, p_vec);
        let ex_p = A_ROD_EXTRA + u32(parent) * 12u;
        for (var k = 0u; k < 6u; k = k + 1u) { art[ex_p + k] += b_p[k]; }
      }
    }

    // Root-to-leaf velocity delta propagation: sweep ALL joints j_start .. j_end - 1u
    // so downstream segments always receive ancestor velocity changes.
    for (var j = j_start; j < j_end; j = j + 1u) {
      let parent = rod_j_pbody(j);
      let child = rod_j_cbody(j);
      let ds = rod_j_dstart(j);
      let dc = rod_j_dcount(j);
      let rec_base = A_ROD_REC + j * ROD_CHAIN_REC_FLOATS;
      let e_off = vec3f(art[rec_base + 144u], art[rec_base + 145u], art[rec_base + 146u]);
      let ex_c = A_ROD_EXTRA + child * 12u;

      var d_par: array<f32, 6>;
      if (parent >= 0) {
        let ex_p = A_ROD_EXTRA + u32(parent) * 12u;
        for (var k = 0u; k < 6u; k = k + 1u) { d_par[k] = art[ex_p + k]; }
      }
      var B: array<f32, 36>;
      var S: array<f32, 36>;
      var Q: array<f32, 36>;
      for (var k = 0u; k < 36u; k = k + 1u) {
        B[k] = art[rec_base + k];
        S[k] = art[rec_base + 72u + k];
        Q[k] = art[rec_base + 108u + k];
      }
      var w_vec: array<f32, 6>;
      for (var k = 0u; k < 6u; k = k + 1u) { w_vec[k] = art[ex_c + 6u + k]; }

      let bt_d = rod_m6_tvec(B, d_par);
      let s_w = rod_m6_vec(S, w_vec);
      for (var k = 0u; k < 6u; k = k + 1u) { art[ex_c + k] = bt_d[k] + s_w[k]; }

      let q_d = rod_m6_vec(Q, d_par);
      var v_new: array<f32, 6>;
      for (var k = 0u; k < dc; k = k + 1u) {
        let vn = art[A_ROD_VHAT + ds + k] + q_d[k] + w_vec[k];
        v_new[k] = vn;
        art[A_ROD_VHAT + ds + k] = vn;
      }
      var v_par: array<f32, 6>;
      if (parent >= 0) {
        let tw_p = A_ROD_TWIST + u32(parent) * 6u;
        for (var k = 0u; k < 6u; k = k + 1u) { v_par[k] = art[tw_p + k]; }
      }
      let v_par_s = rod_shift_twist_vec(v_par, e_off);
      let s_vn = rod_m6_vec(S, v_new);
      let tw_c = A_ROD_TWIST + child * 6u;
      for (var k = 0u; k < 6u; k = k + 1u) { art[tw_c + k] = v_par_s[k] + s_vn[k]; }
    }
    art[A_ROD_TOUCH + a] = 0.0;
  }

  // -------------------------------------------------------------------------
  // Pass 5: Semi-implicit Rodrigues integration, pose sync & cable sleeping
  // -------------------------------------------------------------------------
  var max_lin = 0.0;
  var max_ang = 0.0;
  for (var j = j_start; j < j_end; j = j + 1u) {
    let parent = rod_j_pbody(j);
    let child = rod_j_cbody(j);
    let csb = rod_b_scene(child);
    let t = rod_j_type(j);
    let ds = rod_j_dstart(j);
    let dc = rod_j_dcount(j);
    let cs = rod_j_cstart(j);

    if (t == JT_CABLE && dc == 3u) {
      let w = vec3f(art[A_ROD_VHAT + ds], art[A_ROD_VHAT + ds + 1u], art[A_ROD_VHAT + ds + 2u]);
      let r = vec4f(art[A_ROD_Q + cs], art[A_ROD_Q + cs + 1u], art[A_ROD_Q + cs + 2u], art[A_ROD_Q + cs + 3u]);
      let r_new = normalize(qmul(rod_rotation_increment(w, dt), r));
      art[A_ROD_Q + cs + 0u] = r_new.x; art[A_ROD_Q + cs + 1u] = r_new.y;
      art[A_ROD_Q + cs + 2u] = r_new.z; art[A_ROD_Q + cs + 3u] = r_new.w;
      art[A_ROD_QD + ds + 0u] = w.x; art[A_ROD_QD + ds + 1u] = w.y; art[A_ROD_QD + ds + 2u] = w.z;
    } else if ((t == JT_CABLE && dc == 6u) || t == JT_FREE) {
      let v = vec3f(art[A_ROD_VHAT + ds], art[A_ROD_VHAT + ds + 1u], art[A_ROD_VHAT + ds + 2u]);
      let w = vec3f(art[A_ROD_VHAT + ds + 3u], art[A_ROD_VHAT + ds + 4u], art[A_ROD_VHAT + ds + 5u]);
      let p = vec3f(art[A_ROD_Q + cs], art[A_ROD_Q + cs + 1u], art[A_ROD_Q + cs + 2u]);
      let r = vec4f(art[A_ROD_Q + cs + 3u], art[A_ROD_Q + cs + 4u], art[A_ROD_Q + cs + 5u], art[A_ROD_Q + cs + 6u]);
      let xc = rod_j_xc(j);
      let r_ac = rod_xinv_point(xc, rod_b_com(child));
      let r_new = normalize(qmul(rod_rotation_increment(w, dt), r));
      let dpdt = v - cross(w, qrot(r, r_ac));
      let p_new = p + dpdt * dt;
      art[A_ROD_Q + cs + 0u] = p_new.x; art[A_ROD_Q + cs + 1u] = p_new.y; art[A_ROD_Q + cs + 2u] = p_new.z;
      art[A_ROD_Q + cs + 3u] = r_new.x; art[A_ROD_Q + cs + 4u] = r_new.y;
      art[A_ROD_Q + cs + 5u] = r_new.z; art[A_ROD_Q + cs + 6u] = r_new.w;
      for (var k = 0u; k < 6u; k = k + 1u) { art[A_ROD_QD + ds + k] = art[A_ROD_VHAT + ds + k]; }
    } else if (t == JT_BALL) {
      let w = vec3f(art[A_ROD_VHAT + ds], art[A_ROD_VHAT + ds + 1u], art[A_ROD_VHAT + ds + 2u]);
      let r = vec4f(art[A_ROD_Q + cs], art[A_ROD_Q + cs + 1u], art[A_ROD_Q + cs + 2u], art[A_ROD_Q + cs + 3u]);
      let r_new = normalize(qmul(rod_rotation_increment(w, dt), r));
      art[A_ROD_Q + cs + 0u] = r_new.x; art[A_ROD_Q + cs + 1u] = r_new.y;
      art[A_ROD_Q + cs + 2u] = r_new.z; art[A_ROD_Q + cs + 3u] = r_new.w;
      for (var k = 0u; k < 3u; k = k + 1u) { art[A_ROD_QD + ds + k] = art[A_ROD_VHAT + ds + k]; }
    } else if (dc == 1u) {
      let vh = art[A_ROD_VHAT + ds];
      art[A_ROD_Q + cs] += vh * dt;
      art[A_ROD_QD + ds] = vh;
    }

    // Sync world poses from newly integrated A_ROD_Q so frame-end poses match the cable state
    var xwpj_n = rod_j_xp(j);
    if (parent >= 0) {
      let pb = u32(parent);
      let psb = rod_b_scene(pb);
      let p_com = poses[P_BODY + psb * 2u].xyz;
      let p_q = poses[P_BODY + psb * 2u + 1u];
      let p_pos = p_com - qrot(p_q, rod_b_com(pb));
      xwpj_n = rod_xmul(RodXForm(p_pos, p_q), xwpj_n);
    }
    var mp_n = vec3f(0.0);
    var mq_n = vec4f(0.0, 0.0, 0.0, 1.0);
    if (t == JT_FREE || (t == JT_CABLE && dc == 6u)) {
      mp_n = vec3f(art[A_ROD_Q + cs], art[A_ROD_Q + cs + 1u], art[A_ROD_Q + cs + 2u]);
      mq_n = normalize(vec4f(art[A_ROD_Q + cs + 3u], art[A_ROD_Q + cs + 4u], art[A_ROD_Q + cs + 5u], art[A_ROD_Q + cs + 6u]));
    } else if (t == JT_BALL || (t == JT_CABLE && dc == 3u)) {
      mq_n = normalize(vec4f(art[A_ROD_Q + cs], art[A_ROD_Q + cs + 1u], art[A_ROD_Q + cs + 2u], art[A_ROD_Q + cs + 3u]));
    } else if (t == JT_REVOLUTE) {
      mq_n = qaxis(rod_j_axis(j), art[A_ROD_Q + cs]);
    } else if (t == JT_PRISMATIC) {
      mp_n = rod_j_axis(j) * art[A_ROD_Q + cs];
    }
    let xw_cj_n = rod_xmul(xwpj_n, RodXForm(mp_n, mq_n));
    let xc_n = rod_j_xc(j);
    let xc_inv_qn = qconj(xc_n.q);
    let xc_inv_pn = qrot(xc_inv_qn, -xc_n.p);
    let x_child_n = rod_xmul(xw_cj_n, RodXForm(xc_inv_pn, xc_inv_qn));
    let com_world_n = x_child_n.p + qrot(x_child_n.q, rod_b_com(child));
    poses[P_BODY + csb * 2u] = vec4f(com_world_n, 0.0);
    poses[P_BODY + csb * 2u + 1u] = x_child_n.q;

    let tw_c = A_ROD_TWIST + child * 6u;
    let v_lin = vec3f(art[tw_c], art[tw_c + 1u], art[tw_c + 2u]);
    let v_ang = vec3f(art[tw_c + 3u], art[tw_c + 4u], art[tw_c + 5u]);
    vel[csb * 2u] = vec4f(v_lin, 0.0);
    vel[csb * 2u + 1u] = vec4f(v_ang, 0.0);
    max_lin = max(max_lin, length(v_lin));
    max_ang = max(max_ang, length(v_ang));
  }

  if (ROD_SLEEP_ON == 1u) {
    let slp_off = A_ROD_SLP + a * 2u;
    if (max_lin < F_ROD_SLEEP_LIN && max_ang < F_ROD_SLEEP_ANG) {
      let steps = art[slp_off] + 1.0;
      art[slp_off] = steps;
      if (steps >= f32(ROD_SLEEP_STEPS)) {
        art[slp_off + 1u] = 1.0;
      }
    } else {
      art[slp_off] = 0.0;
      art[slp_off + 1u] = 0.0;
    }
  }
}
`
  );
}

// ---------------------------------------------------------------------------
// Kernel 2 (Fast 6-lane): O(N) ABA Factorization + Unconstrained vHat + Exact 6x6 R_b
// ---------------------------------------------------------------------------

/**
 * High-performance 6-lane parallel ABA factorization & exact 6x6 articulated
 * body response kernel (`@workgroup_size(60)` = 10 cables/WG x 6 lanes/cable).
 *
 * Eliminates all `array<f32, 36>` by-value locals (zero register spilling):
 * each lane `r in 0..5` holds one 6-float row in registers and exchanges rows
 * through shared workgroup scratch `wMat[360]` / `wVec[60]` under strictly
 * workgroup-uniform control flow.
 *
 * Computes:
 * - Pass 2 (leaf-to-root): chain records `CR[j] = (B, W, S, Q, e)` in `A_ROD_REC`,
 *   local joint compliance `S * D^-1 * S^T` in `A_ROD_RESP`, and `dInvU` in `A_ROD_ACC`.
 * - Pass 3 (root-to-leaf): unconstrained `vHat` (`A_ROD_VHAT`), body COM twists
 *   (`A_ROD_TWIST` and `vel[]`), and exact 6x6 body response
 *   `R_child = 0.5 * (M + M^T)` where `M = B^T * R_parent * B + S * D^-1 * S^T`
 *   in `A_ROD_RESP` for coupled contact Delassus assembly in `prepare.js`.
 */
// Zero-subgroup, zero-array-spill 6x6 block-3x3 algebra (works identically on Chrome, Safari, Firefox).
// Compact subset used by prepareResp (omits 6x6 Schur inverse and V6 matvecs).
export const ROD_M6_PREP_WGSL = /* wgsl */ `
struct RodM6 { a: mat3x3f, b: mat3x3f, c: mat3x3f, d: mat3x3f };

fn rm6_zero() -> RodM6 {
  let z = mat3x3f(vec3f(0.0), vec3f(0.0), vec3f(0.0));
  return RodM6(z, z, z, z);
}
fn rm6_load(off: u32) -> RodM6 {
  let a0 = vec3f(art[off], art[off + 1u], art[off + 2u]);
  let b0 = vec3f(art[off + 3u], art[off + 4u], art[off + 5u]);
  let a1 = vec3f(art[off + 6u], art[off + 7u], art[off + 8u]);
  let b1 = vec3f(art[off + 9u], art[off + 10u], art[off + 11u]);
  let a2 = vec3f(art[off + 12u], art[off + 13u], art[off + 14u]);
  let b2 = vec3f(art[off + 15u], art[off + 16u], art[off + 17u]);
  let c0 = vec3f(art[off + 18u], art[off + 19u], art[off + 20u]);
  let d0 = vec3f(art[off + 21u], art[off + 22u], art[off + 23u]);
  let c1 = vec3f(art[off + 24u], art[off + 25u], art[off + 26u]);
  let d1 = vec3f(art[off + 27u], art[off + 28u], art[off + 29u]);
  let c2 = vec3f(art[off + 30u], art[off + 31u], art[off + 32u]);
  let d2 = vec3f(art[off + 33u], art[off + 34u], art[off + 35u]);
  return RodM6(transpose(mat3x3f(a0, a1, a2)), transpose(mat3x3f(b0, b1, b2)),
               transpose(mat3x3f(c0, c1, c2)), transpose(mat3x3f(d0, d1, d2)));
}
fn rm6_store(off: u32, m: RodM6) {
  let at = transpose(m.a); let bt = transpose(m.b);
  let ct = transpose(m.c); let dt = transpose(m.d);
  art[off] = at[0].x; art[off + 1u] = at[0].y; art[off + 2u] = at[0].z;
  art[off + 3u] = bt[0].x; art[off + 4u] = bt[0].y; art[off + 5u] = bt[0].z;
  art[off + 6u] = at[1].x; art[off + 7u] = at[1].y; art[off + 8u] = at[1].z;
  art[off + 9u] = bt[1].x; art[off + 10u] = bt[1].y; art[off + 11u] = bt[1].z;
  art[off + 12u] = at[2].x; art[off + 13u] = at[2].y; art[off + 14u] = at[2].z;
  art[off + 15u] = bt[2].x; art[off + 16u] = bt[2].y; art[off + 17u] = bt[2].z;
  art[off + 18u] = ct[0].x; art[off + 19u] = ct[0].y; art[off + 20u] = ct[0].z;
  art[off + 21u] = dt[0].x; art[off + 22u] = dt[0].y; art[off + 23u] = dt[0].z;
  art[off + 24u] = ct[1].x; art[off + 25u] = ct[1].y; art[off + 26u] = ct[1].z;
  art[off + 27u] = dt[1].x; art[off + 28u] = dt[1].y; art[off + 29u] = dt[1].z;
  art[off + 30u] = ct[2].x; art[off + 31u] = ct[2].y; art[off + 32u] = ct[2].z;
  art[off + 33u] = dt[2].x; art[off + 34u] = dt[2].y; art[off + 35u] = dt[2].z;
}
fn rm6_add(x: RodM6, y: RodM6) -> RodM6 { return RodM6(x.a + y.a, x.b + y.b, x.c + y.c, x.d + y.d); }
fn rm6_neg(x: RodM6) -> RodM6 { return RodM6(x.a * -1.0, x.b * -1.0, x.c * -1.0, x.d * -1.0); }
fn rm6_scale(x: RodM6, s: f32) -> RodM6 { return RodM6(x.a * s, x.b * s, x.c * s, x.d * s); }
fn rm6_mul(x: RodM6, y: RodM6) -> RodM6 {
  return RodM6(
    x.a * y.a + x.b * y.c, x.a * y.b + x.b * y.d,
    x.c * y.a + x.d * y.c, x.c * y.b + x.d * y.d,
  );
}
fn rm6_transpose(m: RodM6) -> RodM6 { return RodM6(transpose(m.a), transpose(m.c), transpose(m.b), transpose(m.d)); }
fn rm6_sym(m: RodM6) -> RodM6 {
  return RodM6(
    0.5 * (m.a + transpose(m.a)), 0.5 * (m.b + transpose(m.c)),
    0.5 * (m.c + transpose(m.b)), 0.5 * (m.d + transpose(m.d)),
  );
}
fn rm6_conj_add(B: RodM6, R: RodM6, add: RodM6) -> RodM6 {
  return rm6_sym(rm6_add(rm6_mul(rm6_mul(rm6_transpose(B), R), B), add));
}
`;

export const ROD_M6_WGSL =
  ROD_M6_PREP_WGSL +
  /* wgsl */ `
struct RodV6 { l: vec3f, a: vec3f };

fn rv6_zero() -> RodV6 { return RodV6(vec3f(0.0), vec3f(0.0)); }
fn rv6_add(x: RodV6, y: RodV6) -> RodV6 { return RodV6(x.l + y.l, x.a + y.a); }
fn rv6_sub(x: RodV6, y: RodV6) -> RodV6 { return RodV6(x.l - y.l, x.a - y.a); }
fn rv6_shift_wrench(v: RodV6, e: vec3f) -> RodV6 { return RodV6(v.l, v.a + cross(e, v.l)); }
fn rv6_load(off: u32) -> RodV6 {
  return RodV6(vec3f(art[off], art[off + 1u], art[off + 2u]), vec3f(art[off + 3u], art[off + 4u], art[off + 5u]));
}
fn rv6_store(off: u32, v: RodV6) {
  art[off] = v.l.x; art[off + 1u] = v.l.y; art[off + 2u] = v.l.z;
  art[off + 3u] = v.a.x; art[off + 4u] = v.a.y; art[off + 5u] = v.a.z;
}

fn rm6_id() -> RodM6 {
  let I = mat3x3f(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0));
  let z = mat3x3f(vec3f(0.0), vec3f(0.0), vec3f(0.0));
  return RodM6(I, z, z, I);
}
fn rm6_skew(e: vec3f) -> mat3x3f {
  return mat3x3f(vec3f(0.0, e.z, -e.y), vec3f(-e.z, 0.0, e.x), vec3f(e.y, -e.x, 0.0));
}
fn rm6_shift_left(m: RodM6, e: vec3f) -> RodM6 {
  let E = rm6_skew(e);
  return RodM6(m.a, m.b, m.c + E * m.a, m.d + E * m.b);
}
fn rm6_shift_right(m: RodM6, e: vec3f) -> RodM6 {
  let E = rm6_skew(e);
  return RodM6(m.a, m.b - m.a * E, m.c, m.d - m.c * E);
}
fn rm6_inv3(m: mat3x3f) -> mat3x3f {
  let s = max(max(abs(m[0][0]), abs(m[1][1])), max(abs(m[2][2]), 1e-30));
  let inv_s = 1.0 / s;
  let ms = m * inv_s;
  let c0 = ms[0]; let c1 = ms[1]; let c2 = ms[2];
  let r0 = cross(c1, c2); let r1 = cross(c2, c0); let r2 = cross(c0, c1);
  let det = dot(c0, r0);
  let inv_d = select(0.0, inv_s / det, abs(det) > 1e-30);
  return transpose(mat3x3f(r0, r1, r2)) * inv_d;
}
fn rm6_inv_sym(m: RodM6) -> RodM6 {
  let ai = rm6_inv3(m.a);
  let t = ai * m.b;
  let s = m.d - transpose(m.b) * t;
  let si = rm6_inv3(s);
  let bd = (t * si) * -1.0;
  let aa = ai - bd * transpose(t);
  return RodM6(aa, bd, transpose(bd), si);
}
fn rm6_mul_v6(m: RodM6, v: RodV6) -> RodV6 {
  return RodV6(m.a * v.l + m.b * v.a, m.c * v.l + m.d * v.a);
}
fn rm6_load_mul_v6(off: u32, v: RodV6) -> RodV6 {
  let lx = v.l.x; let ly = v.l.y; let lz = v.l.z;
  let ax = v.a.x; let ay = v.a.y; let az = v.a.z;
  var o = off;
  let r0 = fma(art[o], lx, fma(art[o + 1u], ly, fma(art[o + 2u], lz, fma(art[o + 3u], ax, fma(art[o + 4u], ay, art[o + 5u] * az))))); o += 6u;
  let r1 = fma(art[o], lx, fma(art[o + 1u], ly, fma(art[o + 2u], lz, fma(art[o + 3u], ax, fma(art[o + 4u], ay, art[o + 5u] * az))))); o += 6u;
  let r2 = fma(art[o], lx, fma(art[o + 1u], ly, fma(art[o + 2u], lz, fma(art[o + 3u], ax, fma(art[o + 4u], ay, art[o + 5u] * az))))); o += 6u;
  let r3 = fma(art[o], lx, fma(art[o + 1u], ly, fma(art[o + 2u], lz, fma(art[o + 3u], ax, fma(art[o + 4u], ay, art[o + 5u] * az))))); o += 6u;
  let r4 = fma(art[o], lx, fma(art[o + 1u], ly, fma(art[o + 2u], lz, fma(art[o + 3u], ax, fma(art[o + 4u], ay, art[o + 5u] * az))))); o += 6u;
  let r5 = fma(art[o], lx, fma(art[o + 1u], ly, fma(art[o + 2u], lz, fma(art[o + 3u], ax, fma(art[o + 4u], ay, art[o + 5u] * az)))));
  return RodV6(vec3f(r0, r1, r2), vec3f(r3, r4, r5));
}
fn rm6_load_mulT_v6(off: u32, v: RodV6) -> RodV6 {
  var l = vec3f(0.0); var a = vec3f(0.0);
  var o = off;
  var s = v.l.x; l = fma(vec3f(art[o], art[o + 1u], art[o + 2u]), vec3f(s), l); a = fma(vec3f(art[o + 3u], art[o + 4u], art[o + 5u]), vec3f(s), a); o += 6u;
  s = v.l.y; l = fma(vec3f(art[o], art[o + 1u], art[o + 2u]), vec3f(s), l); a = fma(vec3f(art[o + 3u], art[o + 4u], art[o + 5u]), vec3f(s), a); o += 6u;
  s = v.l.z; l = fma(vec3f(art[o], art[o + 1u], art[o + 2u]), vec3f(s), l); a = fma(vec3f(art[o + 3u], art[o + 4u], art[o + 5u]), vec3f(s), a); o += 6u;
  s = v.a.x; l = fma(vec3f(art[o], art[o + 1u], art[o + 2u]), vec3f(s), l); a = fma(vec3f(art[o + 3u], art[o + 4u], art[o + 5u]), vec3f(s), a); o += 6u;
  s = v.a.y; l = fma(vec3f(art[o], art[o + 1u], art[o + 2u]), vec3f(s), l); a = fma(vec3f(art[o + 3u], art[o + 4u], art[o + 5u]), vec3f(s), a); o += 6u;
  s = v.a.z; l = fma(vec3f(art[o], art[o + 1u], art[o + 2u]), vec3f(s), l); a = fma(vec3f(art[o + 3u], art[o + 4u], art[o + 5u]), vec3f(s), a);
  return RodV6(l, a);
}
`;

export function rodTreeFactorWGSL(C) {
  const MC = mergeConsts(C);
  const allSpatial = (C?.ROD_ALL_SPATIAL ?? 0) === 1;
  if (allSpatial) {
    const chunkOn = (C?.ROD_CHUNK_ON ?? 0) === 1 && (C?.ROD_NCHUNK ?? 0) > 0;
    const allChunked = chunkOn && (C?.ROD_ALL_CHUNKED ?? 0) === 1;
    const nChunk = Math.max(C?.ROD_NCHUNK ?? 1, 1);
    return (
      HEADER(MC, ['statF', 'statU', 'poses', 'vel', 'art']) +
      ROD_COMMON_WGSL +
      ROD_M6_WGSL +
      /* wgsl */ `
// Stage 1: Zero-barrier, zero-subgroup 1-thread-per-cable O(N) ABA factorization (block 3x3 Schur).
@compute @workgroup_size(64)
fn main_bwd(@builtin(global_invocation_id) gid: vec3u) {
  let a = gid.x;
  if (a >= ROD_NA) { return; }
  let j_start = rod_art_jstart(a);
  let j_end = rod_art_jend(a);
  if (j_end <= j_start) { return; }
  let anchor_sb_p1 = rod_anchor_sb(a);
  let can_sleep = (ROD_SLEEP_ON == 1u) && (anchor_sb_p1 == 0u) && (CTRL_KIND != 3u);
  if (can_sleep && art[A_ROD_SLP + a * 2u + 1u] > 0.5) { return; }

  var carry_child: i32 = -1;
  var carry_I = rm6_zero();
  var carry_p = rv6_zero();
  for (var jj = j_end; jj > j_start; jj = jj - 1u) {
    let j = jj - 1u;
    let parent = rod_j_pbody(j);
    let child = rod_j_cbody(j);
    let ds = rod_j_dstart(j);
    let dc = rod_j_dcount(j);
    let sub_end = rod_j_subend(j);
    let acc_base = A_ROD_ACC + child * ROD_ABA_ACCUM_FLOATS;
    let rec_base = A_ROD_REC + j * ROD_CHAIN_REC_FLOATS;
    let e_off = vec3f(art[rec_base + 144u], art[rec_base + 145u], art[rec_base + 146u]);

    var Ia = rm6_load(acc_base);
    var pa = rv6_load(acc_base + 36u);
    if (carry_child == i32(child)) {
      Ia = rm6_add(Ia, carry_I);
      pa = rv6_add(pa, carry_p);
      carry_child = -1;
    }

    if (dc == 0u) {
      rm6_store(rec_base, rm6_shift_left(rm6_id(), e_off));
      rm6_store(rec_base + 36u, rm6_zero());
      rv6_store(acc_base + 42u, rv6_zero());
      if (parent < 0) { rv6_store(A_ROD_ANC_IMP + a * 48u + 6u, pa); rm6_store(A_ROD_ANC_IMP + a * 48u + 12u, Ia); }
      if (parent >= 0) {
        let Ish = rm6_shift_right(rm6_shift_left(Ia, e_off), e_off);
        let psh = rv6_shift_wrench(pa, e_off);
        let p_j = rod_j_pjoint(j);
        let sole_child = (p_j >= 0) && (j == u32(p_j) + 1u) && (sub_end == rod_j_subend(u32(p_j)));
        if (sole_child) {
          carry_child = parent; carry_I = Ish; carry_p = psh;
        } else {
          let p_acc = A_ROD_ACC + u32(parent) * ROD_ABA_ACCUM_FLOATS;
          rm6_store(p_acc, rm6_add(rm6_load(p_acc), Ish));
          rv6_store(p_acc + 36u, rv6_add(rv6_load(p_acc + 36u), psh));
        }
      }
      continue;
    }

    var Kw = rm6_load(A_ROD_MMAT + j * 36u);
    var Dw = rm6_add(Ia, Kw);
    if (F_ROD_MASS_LOAD != 0.0) {
      let la = vec3f(Dw.a[0][0], Dw.a[1][1], Dw.a[2][2]) * F_ROD_MASS_LOAD;
      let ld = vec3f(Dw.d[0][0], Dw.d[1][1], Dw.d[2][2]) * F_ROD_MASS_LOAD;
      Dw.a[0][0] += la.x; Dw.a[1][1] += la.y; Dw.a[2][2] += la.z;
      Dw.d[0][0] += ld.x; Dw.d[1][1] += ld.y; Dw.d[2][2] += ld.z;
      Kw.a[0][0] += la.x; Kw.a[1][1] += la.y; Kw.a[2][2] += la.z;
      Kw.d[0][0] += ld.x; Kw.d[1][1] += ld.y; Kw.d[2][2] += ld.z;
    }
    let Minv = rm6_inv_sym(Dw);
    rm6_store(rec_base + 36u, rm6_neg(Minv));
    let tau = rv6_load(A_ROD_TAU + ds);
    let s_du = rm6_mul_v6(Minv, rv6_sub(tau, pa));
    rv6_store(acc_base + 42u, s_du);
    let P = rm6_mul(Kw, Minv);
    rm6_store(rec_base, rm6_shift_left(P, e_off));

    if (parent >= 0) {
      let psh = rv6_shift_wrench(rv6_add(pa, rm6_mul_v6(Ia, s_du)), e_off);
      let Ired = rm6_sym(rm6_mul(P, Ia));
      let Ish = rm6_shift_right(rm6_shift_left(Ired, e_off), e_off);
      let p_j = rod_j_pjoint(j);
      let sole_child = (p_j >= 0) && (j == u32(p_j) + 1u) && (sub_end == rod_j_subend(u32(p_j)));
      if (sole_child) {
        carry_child = parent; carry_I = Ish; carry_p = psh;
      } else {
        let p_acc = A_ROD_ACC + u32(parent) * ROD_ABA_ACCUM_FLOATS;
        rm6_store(p_acc, rm6_add(rm6_load(p_acc), Ish));
        rv6_store(p_acc + 36u, rv6_add(rv6_load(p_acc + 36u), psh));
      }
    }
  }
}
${
  chunkOn
    ? /* wgsl */ `
// Stage 2: Parallel per-chunk product P0 = B_{j_lo} * ... * B_{j_hi} (36 floats/chunk, 0 barriers).
@compute @workgroup_size(64)
fn main_chunks(@builtin(global_invocation_id) gid: vec3u) {
  let cid = gid.x;
  if (cid >= ROD_NCHUNK) { return; }
  let co = RU_CHUNK + cid * 4u;
  let a = statU[co];
  let anchor_sb_p1 = rod_anchor_sb(a);
  let can_sleep = (ROD_SLEEP_ON == 1u) && (anchor_sb_p1 == 0u) && (CTRL_KIND != 3u);
  if (can_sleep && art[A_ROD_SLP + a * 2u + 1u] > 0.5) { return; }
  let j_lo = statU[co + 1u];
  let j_hi = statU[co + 2u];
  var acc = rm6_load(A_ROD_REC + j_lo * ROD_CHAIN_REC_FLOATS);
  for (var j = j_lo + 1u; j <= j_hi; j = j + 1u) {
    acc = rm6_mul(acc, rm6_load(A_ROD_REC + j * ROD_CHAIN_REC_FLOATS));
  }
  rm6_store(A_ROD_CHUNK + cid * 36u, acc);
}

var<workgroup> wFIn: array<f32, ${nChunk * 6}>;
var<workgroup> wFOut: array<f32, ${nChunk * 6}>;

fn wf_ld_in(cid: u32) -> RodV6 {
  let o = cid * 6u;
  return RodV6(vec3f(wFIn[o], wFIn[o + 1u], wFIn[o + 2u]), vec3f(wFIn[o + 3u], wFIn[o + 4u], wFIn[o + 5u]));
}
fn wf_st_in(cid: u32, v: RodV6) {
  let o = cid * 6u;
  wFIn[o] = v.l.x; wFIn[o + 1u] = v.l.y; wFIn[o + 2u] = v.l.z;
  wFIn[o + 3u] = v.a.x; wFIn[o + 4u] = v.a.y; wFIn[o + 5u] = v.a.z;
}
fn wf_ld_out(cid: u32) -> RodV6 {
  let o = cid * 6u;
  return RodV6(vec3f(wFOut[o], wFOut[o + 1u], wFOut[o + 2u]), vec3f(wFOut[o + 3u], wFOut[o + 4u], wFOut[o + 5u]));
}
fn wf_st_out(cid: u32, v: RodV6) {
  let o = cid * 6u;
  wFOut[o] = v.l.x; wFOut[o + 1u] = v.l.y; wFOut[o + 2u] = v.l.z;
  wFOut[o + 3u] = v.a.x; wFOut[o + 4u] = v.a.y; wFOut[o + 5u] = v.a.z;
}

// Stage 3: Zero-subgroup 1-thread-per-chunk forward pass (2 barriers total!).
@compute @workgroup_size(256)
fn main_fwd_chunks(@builtin(local_invocation_index) tid: u32) {
  let dt = P.dt;
  var is_act = false;
  var j_lo = 0u;
  var j_hi = 0u;
  var local_idx = 0u;
  var art_chunks = 0u;
  if (tid < ROD_NCHUNK) {
    let co = RU_CHUNK + tid * 4u;
    let a = statU[co];
    j_lo = statU[co + 1u];
    j_hi = statU[co + 2u];
    let cmeta = statU[co + 3u];
    local_idx = cmeta & 0xffffu;
    art_chunks = cmeta >> 16u;
    let anchor_sb_p1 = rod_anchor_sb(a);
    let can_sleep = (ROD_SLEEP_ON == 1u) && (anchor_sb_p1 == 0u) && (CTRL_KIND != 3u);
    is_act = !(can_sleep && art[A_ROD_SLP + a * 2u + 1u] > 0.5);
  }
  if (is_act && (local_idx + 1u < art_chunks)) {
    let is_first = (local_idx == 0u);
    var a_cur = rv6_zero();
    for (var j = j_lo; j <= j_hi; j = j + 1u) {
      let child = rod_j_cbody(j);
      let s_du = rv6_load(A_ROD_ACC + child * ROD_ABA_ACCUM_FLOATS + 42u);
      if (j > j_lo) {
        a_cur = rv6_add(rm6_load_mulT_v6(A_ROD_REC + j * ROD_CHAIN_REC_FLOATS, a_cur), s_du);
      } else {
        a_cur = s_du;
      }
      if (is_first) {
        let tw_c = A_ROD_TWIST + child * 6u;
        let v_old = rv6_load(tw_c);
        let v_new = RodV6(v_old.l + dt * a_cur.l, v_old.a + dt * a_cur.a);
        rv6_store(tw_c, v_new);
        let csb = rod_b_scene(child);
        vel[csb * 2u] = vec4f(v_new.l, 0.0);
        vel[csb * 2u + 1u] = vec4f(v_new.a, 0.0);
      }
    }
    wf_st_in(tid, a_cur);
  }
  workgroupBarrier();
  if (tid < ROD_NA) {
    let c0 = statU[RU_CHUNK_ART + tid * 2u];
    let cm = statU[RU_CHUNK_ART + tid * 2u + 1u];
    let anchor_sb_p1 = rod_anchor_sb(tid);
    let can_sleep = (ROD_SLEEP_ON == 1u) && (anchor_sb_p1 == 0u) && (CTRL_KIND != 3u);
    let awake = !(can_sleep && art[A_ROD_SLP + tid * 2u + 1u] > 0.5);
    if (awake && cm >= 2u) {
      var acc = wf_ld_in(c0);
      wf_st_out(c0 + 1u, acc);
      for (var k = 1u; k + 1u < cm; k = k + 1u) {
        acc = rv6_add(rm6_load_mulT_v6(A_ROD_CHUNK + (c0 + k) * 36u, acc), wf_ld_in(c0 + k));
        wf_st_out(c0 + k + 1u, acc);
      }
    }
  }
  workgroupBarrier();
  if (is_act && local_idx > 0u) {
    var a_cur = wf_ld_out(tid);
    for (var j = j_lo; j <= j_hi; j = j + 1u) {
      let child = rod_j_cbody(j);
      let s_du = rv6_load(A_ROD_ACC + child * ROD_ABA_ACCUM_FLOATS + 42u);
      a_cur = rv6_add(rm6_load_mulT_v6(A_ROD_REC + j * ROD_CHAIN_REC_FLOATS, a_cur), s_du);
      let tw_c = A_ROD_TWIST + child * 6u;
      let v_old = rv6_load(tw_c);
      let v_new = RodV6(v_old.l + dt * a_cur.l, v_old.a + dt * a_cur.a);
      rv6_store(tw_c, v_new);
      let csb = rod_b_scene(child);
      vel[csb * 2u] = vec4f(v_new.l, 0.0);
      vel[csb * 2u + 1u] = vec4f(v_new.a, 0.0);
    }
  }
${
  allChunked
    ? ''
    : `  for (var a = tid; a < ROD_NA; a += 256u) {
    if (statU[RU_CHUNK_ART + a * 2u + 1u] >= 2u) { continue; }
    let anchor_sb_p1 = rod_anchor_sb(a);
    let can_sleep = (ROD_SLEEP_ON == 1u) && (anchor_sb_p1 == 0u) && (CTRL_KIND != 3u);
    if (can_sleep && art[A_ROD_SLP + a * 2u + 1u] > 0.5) { continue; }
    let j_start = rod_art_jstart(a);
    let j_end = rod_art_jend(a);
    var prev_child: i32 = -1;
    var prev_a = rv6_zero();
    for (var j = j_start; j < j_end; j = j + 1u) {
      let parent = rod_j_pbody(j);
      let child = rod_j_cbody(j);
      let csb = rod_b_scene(child);
      let sub_end = rod_j_subend(j);
      let is_branch = (sub_end > j) && (rod_j_subend(j + 1u) < sub_end);
      var a_c = rv6_load(A_ROD_ACC + child * ROD_ABA_ACCUM_FLOATS + 42u);
      if (parent >= 0) {
        var a_par = prev_a;
        if (parent != prev_child) { a_par = rv6_load(A_ROD_ACC + u32(parent) * ROD_ABA_ACCUM_FLOATS + 36u); }
        a_c = rv6_add(a_c, rm6_load_mulT_v6(A_ROD_REC + j * ROD_CHAIN_REC_FLOATS, a_par));
      }
      prev_child = i32(child);
      prev_a = a_c;
      if (is_branch) { rv6_store(A_ROD_ACC + child * ROD_ABA_ACCUM_FLOATS + 36u, a_c); }
      let tw_c = A_ROD_TWIST + child * 6u;
      let v_old = rv6_load(tw_c);
      let v_new = RodV6(v_old.l + dt * a_c.l, v_old.a + dt * a_c.a);
      rv6_store(tw_c, v_new);
      vel[csb * 2u] = vec4f(v_new.l, 0.0);
      vel[csb * 2u + 1u] = vec4f(v_new.a, 0.0);
    }
  }`
}
}
`
    : /* wgsl */ `
// Stage 2: Unchunked forward pass (branched trees / short spatial cables, 0 barriers).
@compute @workgroup_size(64)
fn main_fwd(@builtin(global_invocation_id) gid: vec3u) {
  let a = gid.x;
  if (a >= ROD_NA) { return; }
  let anchor_sb_p1 = rod_anchor_sb(a);
  let can_sleep = (ROD_SLEEP_ON == 1u) && (anchor_sb_p1 == 0u) && (CTRL_KIND != 3u);
  if (can_sleep && art[A_ROD_SLP + a * 2u + 1u] > 0.5) { return; }
  let dt = P.dt;
  let j_start = rod_art_jstart(a);
  let j_end = rod_art_jend(a);
  var prev_child: i32 = -1;
  var prev_a = rv6_zero();
  for (var j = j_start; j < j_end; j = j + 1u) {
    let parent = rod_j_pbody(j);
    let child = rod_j_cbody(j);
    let csb = rod_b_scene(child);
    let sub_end = rod_j_subend(j);
    let is_branch = (sub_end > j) && (rod_j_subend(j + 1u) < sub_end);
    var a_c = rv6_load(A_ROD_ACC + child * ROD_ABA_ACCUM_FLOATS + 42u);
    if (parent >= 0) {
      var a_par = prev_a;
      if (parent != prev_child) { a_par = rv6_load(A_ROD_ACC + u32(parent) * ROD_ABA_ACCUM_FLOATS + 36u); }
      a_c = rv6_add(a_c, rm6_load_mulT_v6(A_ROD_REC + j * ROD_CHAIN_REC_FLOATS, a_par));
    }
    prev_child = i32(child);
    prev_a = a_c;
    if (is_branch) { rv6_store(A_ROD_ACC + child * ROD_ABA_ACCUM_FLOATS + 36u, a_c); }
    let tw_c = A_ROD_TWIST + child * 6u;
    let v_old = rv6_load(tw_c);
    let v_new = RodV6(v_old.l + dt * a_c.l, v_old.a + dt * a_c.a);
    rv6_store(tw_c, v_new);
    vel[csb * 2u] = vec4f(v_new.l, 0.0);
    vel[csb * 2u + 1u] = vec4f(v_new.a, 0.0);
  }
}
`
}`
    );
  }
  const useSg32 = Boolean(C?.SG32);
  if (useSg32) {
    const allSpatial = (C?.ROD_ALL_SPATIAL ?? 0) === 1;
    const hasDc6 = (C?.ROD_HAS_DC6 ?? 1) !== 0;
    const hasDc3 = (C?.ROD_HAS_DC3 ?? 1) !== 0;
    const hasDc1 = (C?.ROD_HAS_DC1 ?? 1) !== 0;
    return (
      'enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n' +
      HEADER(MC, ['statF', 'statU', 'poses', 'vel', 'art']) +
      ROD_COMMON_WGSL +
      /* wgsl */ `
// Pure-register 6-float row (lo = cols 0..2, hi = cols 3..5): zero array indexing, zero stack spills.
struct Row6 {
  lo: vec3f,
  hi: vec3f,
};

fn r6_zero() -> Row6 { return Row6(vec3f(0.0), vec3f(0.0)); }
fn r6_id(r: u32) -> Row6 {
  return Row6(
    vec3f(select(0.0, 1.0, r == 0u), select(0.0, 1.0, r == 1u), select(0.0, 1.0, r == 2u)),
    vec3f(select(0.0, 1.0, r == 3u), select(0.0, 1.0, r == 4u), select(0.0, 1.0, r == 5u)),
  );
}
fn r6_load(base: u32) -> Row6 {
  return Row6(
    vec3f(art[base + 0u], art[base + 1u], art[base + 2u]),
    vec3f(art[base + 3u], art[base + 4u], art[base + 5u]),
  );
}
fn r6_store(base: u32, m: Row6) {
  art[base + 0u] = m.lo.x; art[base + 1u] = m.lo.y; art[base + 2u] = m.lo.z;
  art[base + 3u] = m.hi.x; art[base + 4u] = m.hi.y; art[base + 5u] = m.hi.z;
}
fn r6_add(a: Row6, b: Row6) -> Row6 { return Row6(a.lo + b.lo, a.hi + b.hi); }
fn r6_sub(a: Row6, b: Row6) -> Row6 { return Row6(a.lo - b.lo, a.hi - b.hi); }
fn r6_neg(a: Row6) -> Row6 { return Row6(-a.lo, -a.hi); }

fn r6_get(m: Row6, idx: u32) -> f32 {
  let lv = select(select(m.lo.z, m.lo.y, idx == 1u), m.lo.x, idx == 0u);
  let hv = select(select(m.hi.z, m.hi.y, idx == 4u), m.hi.x, idx == 3u);
  return select(hv, lv, idx < 3u);
}

fn r6_matvec6(a: Row6, x_r: f32, bl: u32) -> f32 {
  let xlo = vec3f(subgroupShuffle(x_r, bl + 0u), subgroupShuffle(x_r, bl + 1u), subgroupShuffle(x_r, bl + 2u));
  let xhi = vec3f(subgroupShuffle(x_r, bl + 3u), subgroupShuffle(x_r, bl + 4u), subgroupShuffle(x_r, bl + 5u));
  return dot(a.lo, xlo) + dot(a.hi, xhi);
}

// Coalesced B^T * x across 6 adjacent lanes r = 0..5 (6 contiguous float loads per row k).
fn r6_matvec_T(base: u32, x_r: f32, r: u32, bl: u32) -> f32 {
  let x0 = subgroupShuffle(x_r, bl + 0u); let x1 = subgroupShuffle(x_r, bl + 1u);
  let x2 = subgroupShuffle(x_r, bl + 2u); let x3 = subgroupShuffle(x_r, bl + 3u);
  let x4 = subgroupShuffle(x_r, bl + 4u); let x5 = subgroupShuffle(x_r, bl + 5u);
  return fma(art[base + 0u + r], x0, fma(art[base + 6u + r], x1, fma(art[base + 12u + r], x2,
         fma(art[base + 18u + r], x3, fma(art[base + 24u + r], x4, art[base + 30u + r] * x5)))));
}

fn r6_matvec3(a: Row6, x_r: f32, bl: u32) -> f32 {
  let xlo = vec3f(subgroupShuffle(x_r, bl + 0u), subgroupShuffle(x_r, bl + 1u), subgroupShuffle(x_r, bl + 2u));
  return dot(a.lo, xlo);
}

fn r6_matmul6(a: Row6, b: Row6, bl: u32) -> Row6 {
  var lo = a.lo.x * subgroupShuffle(b.lo, bl + 0u);
  var hi = a.lo.x * subgroupShuffle(b.hi, bl + 0u);
  lo = fma(vec3f(a.lo.y), subgroupShuffle(b.lo, bl + 1u), lo);
  hi = fma(vec3f(a.lo.y), subgroupShuffle(b.hi, bl + 1u), hi);
  lo = fma(vec3f(a.lo.z), subgroupShuffle(b.lo, bl + 2u), lo);
  hi = fma(vec3f(a.lo.z), subgroupShuffle(b.hi, bl + 2u), hi);
  lo = fma(vec3f(a.hi.x), subgroupShuffle(b.lo, bl + 3u), lo);
  hi = fma(vec3f(a.hi.x), subgroupShuffle(b.hi, bl + 3u), hi);
  lo = fma(vec3f(a.hi.y), subgroupShuffle(b.lo, bl + 4u), lo);
  hi = fma(vec3f(a.hi.y), subgroupShuffle(b.hi, bl + 4u), hi);
  lo = fma(vec3f(a.hi.z), subgroupShuffle(b.lo, bl + 5u), lo);
  hi = fma(vec3f(a.hi.z), subgroupShuffle(b.hi, bl + 5u), hi);
  return Row6(lo, hi);
}

fn r6_matmul6x3(a: Row6, b: Row6, bl: u32) -> Row6 {
  var lo = a.lo.x * subgroupShuffle(b.lo, bl + 0u);
  lo = fma(vec3f(a.lo.y), subgroupShuffle(b.lo, bl + 1u), lo);
  lo = fma(vec3f(a.lo.z), subgroupShuffle(b.lo, bl + 2u), lo);
  lo = fma(vec3f(a.hi.x), subgroupShuffle(b.lo, bl + 3u), lo);
  lo = fma(vec3f(a.hi.y), subgroupShuffle(b.lo, bl + 4u), lo);
  lo = fma(vec3f(a.hi.z), subgroupShuffle(b.lo, bl + 5u), lo);
  return Row6(lo, vec3f(0.0));
}

fn r6_matmul3x3(a: Row6, b: Row6, bl: u32) -> Row6 {
  var lo = a.lo.x * subgroupShuffle(b.lo, bl + 0u);
  lo = fma(vec3f(a.lo.y), subgroupShuffle(b.lo, bl + 1u), lo);
  lo = fma(vec3f(a.lo.z), subgroupShuffle(b.lo, bl + 2u), lo);
  return Row6(lo, vec3f(0.0));
}

fn r6_matmul_T6(a: Row6, b: Row6, bl: u32) -> Row6 {
  let c0 = dot(a.lo, subgroupShuffle(b.lo, bl + 0u)) + dot(a.hi, subgroupShuffle(b.hi, bl + 0u));
  let c1 = dot(a.lo, subgroupShuffle(b.lo, bl + 1u)) + dot(a.hi, subgroupShuffle(b.hi, bl + 1u));
  let c2 = dot(a.lo, subgroupShuffle(b.lo, bl + 2u)) + dot(a.hi, subgroupShuffle(b.hi, bl + 2u));
  let c3 = dot(a.lo, subgroupShuffle(b.lo, bl + 3u)) + dot(a.hi, subgroupShuffle(b.hi, bl + 3u));
  let c4 = dot(a.lo, subgroupShuffle(b.lo, bl + 4u)) + dot(a.hi, subgroupShuffle(b.hi, bl + 4u));
  let c5 = dot(a.lo, subgroupShuffle(b.lo, bl + 5u)) + dot(a.hi, subgroupShuffle(b.hi, bl + 5u));
  return Row6(vec3f(c0, c1, c2), vec3f(c3, c4, c5));
}

fn r6_matmul_T3(a: Row6, b: Row6, bl: u32) -> Row6 {
  let c0 = dot(a.lo, subgroupShuffle(b.lo, bl + 0u));
  let c1 = dot(a.lo, subgroupShuffle(b.lo, bl + 1u));
  let c2 = dot(a.lo, subgroupShuffle(b.lo, bl + 2u));
  let c3 = dot(a.lo, subgroupShuffle(b.lo, bl + 3u));
  let c4 = dot(a.lo, subgroupShuffle(b.lo, bl + 4u));
  let c5 = dot(a.lo, subgroupShuffle(b.lo, bl + 5u));
  return Row6(vec3f(c0, c1, c2), vec3f(c3, c4, c5));
}

// 5-shuffle cyclic diagonal 6x6 transpose across 6 lanes (zero arrays, zero spills).
fn r6_transpose(a: Row6, r: u32, bl: u32) -> Row6 {
  let v0 = r6_get(a, r);
  let v1 = subgroupShuffle(r6_get(a, (r + 1u) % 6u), bl + (r + 5u) % 6u);
  let v2 = subgroupShuffle(r6_get(a, (r + 2u) % 6u), bl + (r + 4u) % 6u);
  let v3 = subgroupShuffle(r6_get(a, (r + 3u) % 6u), bl + (r + 3u) % 6u);
  let v4 = subgroupShuffle(r6_get(a, (r + 4u) % 6u), bl + (r + 2u) % 6u);
  let v5 = subgroupShuffle(r6_get(a, (r + 5u) % 6u), bl + (r + 1u) % 6u);
  let v = Row6(vec3f(v0, v1, v2), vec3f(v3, v4, v5));
  return Row6(
    vec3f(r6_get(v, r), r6_get(v, (r + 5u) % 6u), r6_get(v, (r + 4u) % 6u)),
    vec3f(r6_get(v, (r + 3u) % 6u), r6_get(v, (r + 2u) % 6u), r6_get(v, (r + 1u) % 6u)),
  );
}

fn r6_symmetrize(m: Row6, r: u32, bl: u32) -> Row6 {
  let mt = r6_transpose(m, r, bl);
  return Row6(0.5 * (m.lo + mt.lo), 0.5 * (m.hi + mt.hi));
}

fn r6_set(m: Row6, idx: u32, val: f32) -> Row6 {
  return Row6(
    vec3f(select(m.lo.x, val, idx == 0u), select(m.lo.y, val, idx == 1u), select(m.lo.z, val, idx == 2u)),
    vec3f(select(m.hi.x, val, idx == 3u), select(m.hi.y, val, idx == 4u), select(m.hi.z, val, idx == 5u)),
  );
}

// In-place 6-lane Gauss-Jordan inverse: 1 Row6 (6 floats instead of 12), 2 vec3f shuffles/pivot.
fn r6_gj_piv6(M: ptr<function, Row6>, a_p: f32, r: u32, p: u32, bl: u32) {
  let src = bl + p;
  let piv = subgroupShuffle(a_p, src);
  let inv_piv = select(0.0, 1.0 / piv, abs(piv) > 1.0e-20);
  var cur = r6_set(*M, p, select(0.0, 1.0, r == p));
  if (r == p) {
    cur = Row6(cur.lo * inv_piv, cur.hi * inv_piv);
  }
  let pLo = subgroupShuffle(cur.lo, src);
  let pHi = subgroupShuffle(cur.hi, src);
  if (r != p) {
    let nf = vec3f(-a_p);
    cur = Row6(fma(nf, pLo, cur.lo), fma(nf, pHi, cur.hi));
  }
  *M = cur;
}

fn r6_inv6(rowA_in: Row6, r: u32, bl: u32) -> Row6 {
  var M = rowA_in;
  r6_gj_piv6(&M, M.lo.x, r, 0u, bl);
  r6_gj_piv6(&M, M.lo.y, r, 1u, bl);
  r6_gj_piv6(&M, M.lo.z, r, 2u, bl);
  r6_gj_piv6(&M, M.hi.x, r, 3u, bl);
  r6_gj_piv6(&M, M.hi.y, r, 4u, bl);
  r6_gj_piv6(&M, M.hi.z, r, 5u, bl);
  return M;
}

fn rod_self_inertia(rot_b: vec4f, m: f32, prin: vec3f, id_r: Row6, r: u32, rr3: u32) -> Row6 {
  let R = qmat(rot_b);
  let Iw = mat3x3f(R[0] * prin.x, R[1] * prin.y, R[2] * prin.z) * transpose(R);
  return Row6(
    select(vec3f(0.0), id_r.lo * m, r < 3u),
    select(r6_mat3_row(Iw, rr3), vec3f(0.0), r < 3u),
  );
}

fn r6_gj_piv3(Alo: ptr<function, vec3f>, Ilo: ptr<function, vec3f>, a_p: f32, r: u32, p: u32, bl: u32) {
  let src = bl + p;
  let piv = subgroupShuffle(a_p, src);
  let inv_piv = select(0.0, 1.0 / piv, abs(piv) > 1.0e-20);
  if (r == p) {
    *Alo *= inv_piv;
    *Ilo *= inv_piv;
  }
  let pA = subgroupShuffle(*Alo, src);
  let pI = subgroupShuffle(*Ilo, src);
  if (r != p && r < 3u) {
    let nf = vec3f(-a_p);
    *Alo = fma(nf, pA, *Alo);
    *Ilo = fma(nf, pI, *Ilo);
  }
}

fn r6_inv3(rowA_in: Row6, r: u32, bl: u32) -> Row6 {
  var Alo = rowA_in.lo;
  var Ilo = select(
    vec3f(0.0),
    vec3f(select(0.0, 1.0, r == 0u), select(0.0, 1.0, r == 1u), select(0.0, 1.0, r == 2u)),
    r < 3u,
  );
  r6_gj_piv3(&Alo, &Ilo, Alo.x, r, 0u, bl);
  r6_gj_piv3(&Alo, &Ilo, Alo.y, r, 1u, bl);
  r6_gj_piv3(&Alo, &Ilo, Alo.z, r, 2u, bl);
  return Row6(Ilo, vec3f(0.0));
}

// Left wrench shift [[I, 0], [[e]_x, I]] * M using only 2 row shuffles (no cross loop).
fn r6_shift_wrench_left(m: Row6, e: vec3f, r: u32, bl: u32) -> Row6 {
  let ia = select(select(1u, 0u, r == 4u), 2u, r == 3u);
  let ib = select(select(0u, 2u, r == 4u), 1u, r == 3u);
  let ca = select(0.0, select(select(e.x, e.z, r == 4u), e.y, r == 3u), r >= 3u);
  let cb = select(0.0, select(select(-e.y, -e.x, r == 4u), -e.z, r == 3u), r >= 3u);
  let alo = subgroupShuffle(m.lo, bl + ia); let ahi = subgroupShuffle(m.hi, bl + ia);
  let blo = subgroupShuffle(m.lo, bl + ib); let bhi = subgroupShuffle(m.hi, bl + ib);
  return Row6(
    fma(vec3f(cb), blo, fma(vec3f(ca), alo, m.lo)),
    fma(vec3f(cb), bhi, fma(vec3f(ca), ahi, m.hi)),
  );
}

fn r6_shift_wrench_right(m: Row6, e: vec3f) -> Row6 {
  return Row6(m.lo, m.hi + cross(e, m.lo));
}

fn r6_shift_wrench_vec(v_r: f32, e: vec3f, r: u32, bl: u32) -> f32 {
  let ia = select(select(1u, 0u, r == 4u), 2u, r == 3u);
  let ib = select(select(0u, 2u, r == 4u), 1u, r == 3u);
  let ca = select(0.0, select(select(e.x, e.z, r == 4u), e.y, r == 3u), r >= 3u);
  let cb = select(0.0, select(select(-e.y, -e.x, r == 4u), -e.z, r == 3u), r >= 3u);
  return fma(cb, subgroupShuffle(v_r, bl + ib), fma(ca, subgroupShuffle(v_r, bl + ia), v_r));
}

fn r6_shift_twist_vec(v_r: f32, e: vec3f, r: u32, bl: u32) -> f32 {
  let ia = select(select(3u, 5u, r == 1u), 4u, r == 0u);
  let ib = select(select(4u, 3u, r == 1u), 5u, r == 0u);
  let ca = select(0.0, select(select(e.y, e.x, r == 1u), e.z, r == 0u), r < 3u);
  let cb = select(0.0, select(select(-e.x, -e.z, r == 1u), -e.y, r == 0u), r < 3u);
  return fma(cb, subgroupShuffle(v_r, bl + ib), fma(ca, subgroupShuffle(v_r, bl + ia), v_r));
}

fn r6_mat3_row(M: mat3x3f, rr: u32) -> vec3f {
  return select(
    select(vec3f(M[0].z, M[1].z, M[2].z), vec3f(M[0].y, M[1].y, M[2].y), rr == 1u),
    vec3f(M[0].x, M[1].x, M[2].x),
    rr == 0u,
  );
}

fn r6_mat3_col(M: mat3x3f, rr: u32) -> vec3f {
  return select(select(M[2], M[1], rr == 1u), M[0], rr == 0u);
}

// Stage 1: Pass 2 (Leaf-to-root zero-barrier, zero-spill Row6 O(N) ABA factorization).
// 2 subgroups x 5 cables/subgroup = 10 cables/WG (dispatch ceil(ROD_NA / 10)).
@compute @workgroup_size(64)
fn main_bwd(
  @builtin(local_invocation_index) lid: u32,
  @builtin(workgroup_id) wid: vec3u,
  @builtin(subgroup_invocation_id) sg_lane: u32
) {
  let sg_idx = subgroupBroadcastFirst(lid) >> 5u;
  let slot = sg_lane / 6u;
  let r = sg_lane - slot * 6u;
  let base_lane = slot * 6u;
  let a = wid.x * 10u + sg_idx * 5u + slot;

  var j_start = 0u;
  var j_end = 0u;
  var anchor_sb_p1 = 0u;
  var root_twist_sign = 0.0;
  var asleep = false;
  if (slot < 5u && a < ROD_NA) {
    j_start = rod_art_jstart(a);
    j_end = rod_art_jend(a);
    anchor_sb_p1 = rod_anchor_sb(a);
    root_twist_sign = rod_anchor_twist_sign(a);
    let can_sleep = (ROD_SLEEP_ON == 1u) && (anchor_sb_p1 == 0u) && (CTRL_KIND != 3u);
    asleep = can_sleep && (art[A_ROD_SLP + a * 2u + 1u] > 0.5);
  }
  let is_active = (slot < 5u) && (a < ROD_NA) && !asleep && (j_end > j_start);

  let dt = P.dt;
  let lin_scale = 1.0 + dt * max(F_ROD_LDAMP, 0.0);
  let ang_scale = 1.0 + dt * max(F_ROD_ADAMP, 0.0);
  let tw_state = rod_twist_state();
  let rr3 = select(r, r - 3u, r >= 3u);
  let id_r = r6_id(r);

  if (is_active) {
    var carry_child: i32 = -1;
    var carry_I = r6_zero();
    var carry_p = 0.0;

    for (var jj = j_end; jj > j_start; jj = jj - 1u) {
      let j = jj - 1u;
      let parent = rod_j_pbody(j);
      let child = rod_j_cbody(j);
      let ds = rod_j_dstart(j);
      let dc = rod_j_dcount(j);
      let sub_end = rod_j_subend(j);
      let rec_base = A_ROD_REC + j * ROD_CHAIN_REC_FLOATS;
      let acc_base = A_ROD_ACC + child * ROD_ABA_ACCUM_FLOATS;
${
  allSpatial
    ? /* wgsl */ `      // Ultra-lean world-frame 6-DOF spatial ABA: self_I, e_off, K_w, tau_w precomputed in main_prep!
      let e_off = vec3f(art[rec_base + 144u], art[rec_base + 145u], art[rec_base + 146u]);
      var rowIa = r6_load(acc_base + r * 6u);
      var pa = art[acc_base + 36u + r];
      if (carry_child == i32(child)) {
        rowIa = r6_add(rowIa, carry_I);
        pa += carry_p;
        carry_child = -1;
      }

      if (dc == 0u) {
        r6_store(rec_base + 0u + r * 6u, r6_shift_wrench_left(id_r, e_off, r, base_lane));
        r6_store(rec_base + 36u + r * 6u, r6_zero());
        art[acc_base + 42u + r] = 0.0;
        if (parent >= 0) {
          let rowShifted = r6_shift_wrench_right(r6_shift_wrench_left(rowIa, e_off, r, base_lane), e_off);
          let p_shifted = r6_shift_wrench_vec(pa, e_off, r, base_lane);
          let p_j = rod_j_pjoint(j);
          let sole_child = (p_j >= 0) && (j == u32(p_j) + 1u) && (sub_end == rod_j_subend(u32(p_j)));
          if (sole_child) {
            carry_child = parent;
            carry_I = rowShifted;
            carry_p = p_shifted;
          } else {
            let p_acc = A_ROD_ACC + u32(parent) * ROD_ABA_ACCUM_FLOATS;
            r6_store(p_acc + r * 6u, r6_add(r6_load(p_acc + r * 6u), rowShifted));
            art[p_acc + 36u + r] += p_shifted;
          }
        }
        continue;
      }

      let m_base = A_ROD_MMAT + j * 36u;
      var rowKw = r6_load(m_base + r * 6u);
      var rowDw = r6_add(rowIa, rowKw);
      if (F_ROD_MASS_LOAD != 0.0) {
        let load_add = r6_get(rowDw, r) * F_ROD_MASS_LOAD;
        rowDw = r6_add(rowDw, Row6(id_r.lo * load_add, id_r.hi * load_add));
        rowKw = r6_add(rowKw, Row6(id_r.lo * load_add, id_r.hi * load_add));
      }
      let rowMinv = r6_inv6(rowDw, r, base_lane);
      r6_store(rec_base + 36u + r * 6u, r6_neg(rowMinv));
      let s_du_r = r6_matvec6(rowMinv, art[A_ROD_TAU + ds + r] - pa, base_lane);
      art[acc_base + 42u + r] = s_du_r;
      let rowP = r6_matmul6(rowKw, rowMinv, base_lane);
      r6_store(rec_base + 0u + r * 6u, r6_shift_wrench_left(rowP, e_off, r, base_lane));

      if (parent >= 0) {
        let p_shifted_r = r6_shift_wrench_vec(pa + r6_matvec6(rowIa, s_du_r, base_lane), e_off, r, base_lane);
        let rowIredSym = r6_symmetrize(r6_matmul6(rowP, rowIa, base_lane), r, base_lane);
        let rowShiftedI = r6_shift_wrench_right(r6_shift_wrench_left(rowIredSym, e_off, r, base_lane), e_off);
        let p_j = rod_j_pjoint(j);
        let sole_child = (p_j >= 0) && (j == u32(p_j) + 1u) && (sub_end == rod_j_subend(u32(p_j)));
        if (sole_child) {
          carry_child = parent;
          carry_I = rowShiftedI;
          carry_p = p_shifted_r;
        } else {
          let p_acc = A_ROD_ACC + u32(parent) * ROD_ABA_ACCUM_FLOATS;
          r6_store(p_acc + r * 6u, r6_add(r6_load(p_acc + r * 6u), rowShiftedI));
          art[p_acc + 36u + r] += p_shifted_r;
        }
      }`
    : /* wgsl */ `      let csb = rod_b_scene(child);
      let t = rod_j_type(j);
      let com_c = poses[P_BODY + csb * 2u].xyz;
      let rot_b = poses[P_BODY + csb * 2u + 1u];
      var e_off = vec3f(0.0);
      if (parent >= 0) {
        let psb = rod_b_scene(u32(parent));
        e_off = com_c - poses[P_BODY + psb * 2u].xyz;
      } else if (anchor_sb_p1 > 0u) {
        let asb = anchor_sb_p1 - 1u;
        e_off = com_c - poses[P_BODY + asb * 2u].xyz;
      } else if (abs(root_twist_sign) > 0.0 && CTRL_KIND == 3u) {
        e_off = com_c - rod_j_xp(j).p;
      }

      if (r == 0u) {
        art[rec_base + 144u] = e_off.x;
        art[rec_base + 145u] = e_off.y;
        art[rec_base + 146u] = e_off.z;
        art[rec_base + 147u] = 0.0;
      }

      // Child body world inertia at COM + accumulated child I_red (register-forwarded on chains).
      let self_I = rod_self_inertia(rot_b, rod_b_mass(child) * lin_scale, rod_b_inertia(child) * ang_scale, id_r, r, rr3);
      var rowIa = self_I;
      var pa = art[acc_base + 36u + r];
      if (carry_child == i32(child)) {
        rowIa = r6_add(self_I, carry_I);
        pa += carry_p;
        carry_child = -1;
      } else if (sub_end != j) {
        rowIa = r6_add(self_I, r6_load(acc_base + r * 6u));
      }

      if (dc == 0u) {
        // An anchored root hands the whole cable's inertia and bias force to rod_s_anchor_solve.
        if (parent < 0) { art[A_ROD_ANC_IMP + a * 48u + 6u + r] = pa; r6_store(A_ROD_ANC_IMP + a * 48u + 12u + r * 6u, rowIa); }
        let rowB = r6_shift_wrench_left(id_r, e_off, r, base_lane);
        r6_store(rec_base + 0u + r * 6u, rowB);
        r6_store(rec_base + 36u + r * 6u, r6_zero());
        r6_store(rec_base + 72u + r * 6u, r6_zero());
        r6_store(rec_base + 108u + r * 6u, r6_zero());
        art[acc_base + 42u + r] = 0.0;
        if (parent >= 0) {
          let rowShifted = r6_shift_wrench_right(r6_shift_wrench_left(rowIa, e_off, r, base_lane), e_off);
          let p_shifted = r6_shift_wrench_vec(pa, e_off, r, base_lane);
          let p_j = rod_j_pjoint(j);
          let sole_child = (p_j >= 0) && (j == u32(p_j) + 1u) && (sub_end == rod_j_subend(u32(p_j)));
          if (sole_child) {
            carry_child = parent;
            carry_I = rowShifted;
            carry_p = p_shifted;
          } else {
            let p_acc = A_ROD_ACC + u32(parent) * ROD_ABA_ACCUM_FLOATS;
            r6_store(p_acc + r * 6u, r6_add(r6_load(p_acc + r * 6u), rowShifted));
            art[p_acc + 36u + r] += p_shifted;
          }
        }
        continue;
      }

      var xwpj_q: vec4f;
      if (parent >= 0) {
        let psb = rod_b_scene(u32(parent));
        xwpj_q = normalize(qmul(poses[P_BODY + psb * 2u + 1u], rod_j_xp(j).q));
      } else {
        xwpj_q = rod_root_xwpj(a, j, tw_state.x).q;
      }
      let Rp = qmat(xwpj_q);
      let m_base = A_ROD_MMAT + j * 36u;

${
  hasDc6
    ? /* wgsl */ `      if (dc == 6u) {
        // Fast orthogonal S = blockdiag(Rp, Rp) path + in-place 6x6 inverse + early S/W/B/Q stores.
        let rp_row = r6_mat3_row(Rp, rr3);
        let rp_col = r6_mat3_col(Rp, rr3);
        r6_store(rec_base + 72u + r * 6u, Row6(select(vec3f(0.0), rp_row, r < 3u), select(rp_row, vec3f(0.0), r < 3u)));
        let rowU = Row6(rowIa.lo * Rp, rowIa.hi * Rp);
        let half = select(0u, 3u, r >= 3u);
        let rowSTU = Row6(
          fma(vec3f(rp_col.z), subgroupShuffle(rowU.lo, base_lane + half + 2u),
              fma(vec3f(rp_col.y), subgroupShuffle(rowU.lo, base_lane + half + 1u),
                  rp_col.x * subgroupShuffle(rowU.lo, base_lane + half))),
          fma(vec3f(rp_col.z), subgroupShuffle(rowU.hi, base_lane + half + 2u),
              fma(vec3f(rp_col.y), subgroupShuffle(rowU.hi, base_lane + half + 1u),
                  rp_col.x * subgroupShuffle(rowU.hi, base_lane + half))),
        );
        let arm_r = rod_armature(ds + r);
        var rowK = r6_add(r6_load(m_base + r * 6u), Row6(id_r.lo * arm_r, id_r.hi * arm_r));
        var rowD = r6_add(rowSTU, rowK);
        if (F_ROD_MASS_LOAD != 0.0) {
          let load_add = r6_get(rowD, r) * F_ROD_MASS_LOAD;
          rowD = r6_add(rowD, Row6(id_r.lo * load_add, id_r.hi * load_add));
          rowK = r6_add(rowK, Row6(id_r.lo * load_add, id_r.hi * load_add));
        }
        let rowDinv = r6_inv6(rowD, r, base_lane);
        r6_store(rec_base + 36u + r * 6u, Row6(-(Rp * rowDinv.lo), -(Rp * rowDinv.hi)));

        let pa_h = vec3f(
          subgroupShuffle(pa, base_lane + half),
          subgroupShuffle(pa, base_lane + half + 1u),
          subgroupShuffle(pa, base_lane + half + 2u),
        );
        let u_r = art[A_ROD_TAU + ds + r] - dot(rp_col, pa_h);
        let d_inv_u_r = r6_matvec6(rowDinv, u_r, base_lane);
        art[acc_base + 42u + r] = d_inv_u_r;

        let rowWu = r6_matmul6(rowU, rowDinv, base_lane);
        let rowP = r6_sub(id_r, Row6(Rp * rowWu.lo, Rp * rowWu.hi));
        r6_store(rec_base + 0u + r * 6u, r6_shift_wrench_left(rowP, e_off, r, base_lane));
        r6_store(rec_base + 108u + r * 6u, r6_shift_wrench_right(r6_neg(r6_transpose(rowWu, r, base_lane)), e_off));

        if (parent >= 0) {
          let p_shifted_r = r6_shift_wrench_vec(pa + r6_matvec6(rowU, d_inv_u_r, base_lane), e_off, r, base_lane);
          let rowWuK = r6_matmul6(rowWu, rowK, base_lane);
          let rowIredSym = r6_symmetrize(Row6(Rp * rowWuK.lo, Rp * rowWuK.hi), r, base_lane);
          let rowShiftedI = r6_shift_wrench_right(r6_shift_wrench_left(rowIredSym, e_off, r, base_lane), e_off);

          let p_j = rod_j_pjoint(j);
          let sole_child = (p_j >= 0) && (j == u32(p_j) + 1u) && (sub_end == rod_j_subend(u32(p_j)));
          if (sole_child) {
            carry_child = parent;
            carry_I = rowShiftedI;
            carry_p = p_shifted_r;
          } else {
            let p_acc = A_ROD_ACC + u32(parent) * ROD_ABA_ACCUM_FLOATS;
            r6_store(p_acc + r * 6u, r6_add(r6_load(p_acc + r * 6u), rowShiftedI));
            art[p_acc + 36u + r] += p_shifted_r;
          }
        }
      }`
    : `      if (false) {}`
}${
        hasDc3
          ? /* wgsl */ ` else if (dc == 3u) {
        let xc = rod_j_xc(j);
        let child_arm = qrot(rot_b, rod_b_com(child) - xc.p);
        let c0 = cross(Rp[0], child_arm);
        let c1 = cross(Rp[1], child_arm);
        let c2 = cross(Rp[2], child_arm);
        let s_lin_row = r6_mat3_row(mat3x3f(c0, c1, c2), rr3);
        let s_ang_row = r6_mat3_row(Rp, rr3);
        let rowS = Row6(select(s_ang_row, s_lin_row, r < 3u), vec3f(0.0));

        var rowK = r6_zero();
        if (r < 3u) {
          let km = vec3f(art[m_base + r * 6u], art[m_base + r * 6u + 1u], art[m_base + r * 6u + 2u]);
          rowK = Row6(km + id_r.lo * rod_armature(ds + r), vec3f(0.0));
        }
        let rowU = r6_matmul6x3(rowIa, rowS, base_lane);
        let rowST = r6_transpose(rowS, r, base_lane);
        let rowSTU = r6_matmul6x3(rowST, rowU, base_lane);

        var rowD = Row6(select(vec3f(0.0), rowSTU.lo + rowK.lo, r < 3u), select(id_r.hi, vec3f(0.0), r < 3u));
        if (F_ROD_MASS_LOAD != 0.0 && r < 3u) {
          let load_add = r6_get(rowD, r) * F_ROD_MASS_LOAD;
          rowD.lo += id_r.lo * load_add;
          rowK.lo += id_r.lo * load_add;
        }
        let rowDinv = r6_inv3(rowD, r, base_lane);
        let rowWu = r6_matmul3x3(rowU, rowDinv, base_lane);
        let rowWpos = r6_matmul_T3(rowDinv, rowS, base_lane);
        let rowWuST = r6_matmul_T3(rowWu, rowS, base_lane);
        let rowP = r6_sub(id_r, rowWuST);
        let rowB = r6_shift_wrench_left(rowP, e_off, r, base_lane);
        let rowQ = r6_shift_wrench_right(r6_neg(r6_transpose(rowWu, r, base_lane)), e_off);

        r6_store(rec_base + 0u + r * 6u, rowB);
        r6_store(rec_base + 36u + r * 6u, r6_neg(rowWpos));
        r6_store(rec_base + 72u + r * 6u, rowS);
        r6_store(rec_base + 108u + r * 6u, rowQ);

        let st_pa = r6_matvec6(rowST, pa, base_lane);
        let u_r = select(0.0, art[A_ROD_TAU + ds + r] - st_pa, r < 3u);
        let d_inv_u_r = r6_matvec3(rowDinv, u_r, base_lane);
        art[acc_base + 42u + r] = d_inv_u_r;

        if (parent >= 0) {
          let u_du_r = r6_matvec3(rowU, d_inv_u_r, base_lane);
          let p_shifted_r = r6_shift_wrench_vec(pa + u_du_r, e_off, r, base_lane);
          let rowWuK = r6_matmul3x3(rowWu, rowK, base_lane);
          let rowPIa = r6_matmul6(rowP, rowIa, base_lane);
          let rowT1 = r6_matmul_T6(rowPIa, rowP, base_lane);
          let rowT2 = r6_matmul_T3(rowWuK, rowWu, base_lane);
          let rowIredSym = r6_symmetrize(r6_add(rowT1, rowT2), r, base_lane);
          let rowShiftedI = r6_shift_wrench_right(r6_shift_wrench_left(rowIredSym, e_off, r, base_lane), e_off);

          let p_j = rod_j_pjoint(j);
          let sole_child = (p_j >= 0) && (j == u32(p_j) + 1u) && (sub_end == rod_j_subend(u32(p_j)));
          if (sole_child) {
            carry_child = parent;
            carry_I = rowShiftedI;
            carry_p = p_shifted_r;
          } else {
            let p_acc = A_ROD_ACC + u32(parent) * ROD_ABA_ACCUM_FLOATS;
            r6_store(p_acc + r * 6u, r6_add(r6_load(p_acc + r * 6u), rowShiftedI));
            art[p_acc + 36u + r] += p_shifted_r;
          }
        }
      }`
          : ''
      }${
        hasDc1
          ? /* wgsl */ ` else {
        // 1-DOF revolute or prismatic joint (no matrix inversion needed: scalar 1/d0!).
        let ax = qrot(xwpj_q, rod_j_axis(j));
        var s_col = 0.0;
        if (t == JT_PRISMATIC) {
          s_col = select(0.0, select(select(ax.z, ax.y, r == 1u), ax.x, r == 0u), r < 3u);
        } else {
          let xc = rod_j_xc(j);
          let child_arm = qrot(rot_b, rod_b_com(child) - xc.p);
          let cr = cross(ax, child_arm);
          let v3 = select(ax, cr, r < 3u);
          s_col = select(select(v3.z, v3.y, rr3 == 1u), v3.x, rr3 == 0u);
        }
        let rowS = Row6(vec3f(s_col, 0.0, 0.0), vec3f(0.0));
        let u_col = r6_matvec6(rowIa, s_col, base_lane);
        let su = s_col * u_col;
        let stu0 = subgroupShuffle(su, base_lane + 0u) + subgroupShuffle(su, base_lane + 1u)
                 + subgroupShuffle(su, base_lane + 2u) + subgroupShuffle(su, base_lane + 3u)
                 + subgroupShuffle(su, base_lane + 4u) + subgroupShuffle(su, base_lane + 5u);
        var k0 = art[m_base] + rod_armature(ds);
        let d0 = (stu0 + k0) * (1.0 + F_ROD_MASS_LOAD);
        k0 = d0 - stu0;
        let dinv0 = select(0.0, 1.0 / d0, abs(d0) > 1.0e-20);
        let wu_col = u_col * dinv0;
        let s_vec_lo = vec3f(subgroupShuffle(s_col, base_lane + 0u), subgroupShuffle(s_col, base_lane + 1u), subgroupShuffle(s_col, base_lane + 2u));
        let s_vec_hi = vec3f(subgroupShuffle(s_col, base_lane + 3u), subgroupShuffle(s_col, base_lane + 4u), subgroupShuffle(s_col, base_lane + 5u));
        let rowWpos = Row6(select(vec3f(0.0), s_vec_lo * dinv0, r == 0u), select(vec3f(0.0), s_vec_hi * dinv0, r == 0u));
        let rowWuST = Row6(s_vec_lo * wu_col, s_vec_hi * wu_col);
        let rowP = r6_sub(id_r, rowWuST);
        let rowB = r6_shift_wrench_left(rowP, e_off, r, base_lane);
        let wu_vec_lo = vec3f(subgroupShuffle(wu_col, base_lane + 0u), subgroupShuffle(wu_col, base_lane + 1u), subgroupShuffle(wu_col, base_lane + 2u));
        let wu_vec_hi = vec3f(subgroupShuffle(wu_col, base_lane + 3u), subgroupShuffle(wu_col, base_lane + 4u), subgroupShuffle(wu_col, base_lane + 5u));
        let rowNegWuT = Row6(select(vec3f(0.0), -wu_vec_lo, r == 0u), select(vec3f(0.0), -wu_vec_hi, r == 0u));
        let rowQ = r6_shift_wrench_right(rowNegWuT, e_off);

        r6_store(rec_base + 0u + r * 6u, rowB);
        r6_store(rec_base + 36u + r * 6u, r6_neg(rowWpos));
        r6_store(rec_base + 72u + r * 6u, rowS);
        r6_store(rec_base + 108u + r * 6u, rowQ);

        let sp = s_col * pa;
        let st_pa0 = subgroupShuffle(sp, base_lane + 0u) + subgroupShuffle(sp, base_lane + 1u)
                   + subgroupShuffle(sp, base_lane + 2u) + subgroupShuffle(sp, base_lane + 3u)
                   + subgroupShuffle(sp, base_lane + 4u) + subgroupShuffle(sp, base_lane + 5u);
        let d_inv_u0 = dinv0 * (art[A_ROD_TAU + ds] - st_pa0);
        let d_inv_u_r = select(0.0, d_inv_u0, r == 0u);
        art[acc_base + 42u + r] = d_inv_u_r;

        if (parent >= 0) {
          let p_shifted_r = r6_shift_wrench_vec(pa + u_col * d_inv_u0, e_off, r, base_lane);
          let rowPIa = r6_matmul6(rowP, rowIa, base_lane);
          let rowT1 = r6_matmul_T6(rowPIa, rowP, base_lane);
          let wk = wu_col * k0;
          let rowT2 = Row6(wu_vec_lo * wk, wu_vec_hi * wk);
          let rowIredSym = r6_symmetrize(r6_add(rowT1, rowT2), r, base_lane);
          let rowShiftedI = r6_shift_wrench_right(r6_shift_wrench_left(rowIredSym, e_off, r, base_lane), e_off);

          let p_j = rod_j_pjoint(j);
          let sole_child = (p_j >= 0) && (j == u32(p_j) + 1u) && (sub_end == rod_j_subend(u32(p_j)));
          if (sole_child) {
            carry_child = parent;
            carry_I = rowShiftedI;
            carry_p = p_shifted_r;
          } else {
            let p_acc = A_ROD_ACC + u32(parent) * ROD_ABA_ACCUM_FLOATS;
            r6_store(p_acc + r * 6u, r6_add(r6_load(p_acc + r * 6u), rowShiftedI));
            art[p_acc + 36u + r] += p_shifted_r;
          }
        }
      }`
          : ''
      }`
}
    }
  }
}

// Stage 2: Pass 3 (Root-to-leaf zero-barrier unconstrained vHat & body COM twists).
@compute @workgroup_size(64)
fn main_fwd(
  @builtin(local_invocation_index) lid: u32,
  @builtin(workgroup_id) wid: vec3u,
  @builtin(subgroup_invocation_id) sg_lane: u32
) {
  let sg_idx = subgroupBroadcastFirst(lid) >> 5u;
  let slot = sg_lane / 6u;
  let r = sg_lane - slot * 6u;
  let base_lane = slot * 6u;
  let a = wid.x * 10u + sg_idx * 5u + slot;

  var j_start = 0u;
  var j_end = 0u;
  var anchor_sb_p1 = 0u;
  var root_twist_sign = 0.0;
  var asleep = false;
  if (slot < 5u && a < ROD_NA) {
    j_start = rod_art_jstart(a);
    j_end = rod_art_jend(a);
    anchor_sb_p1 = rod_anchor_sb(a);
    root_twist_sign = rod_anchor_twist_sign(a);
    let can_sleep = (ROD_SLEEP_ON == 1u) && (anchor_sb_p1 == 0u) && (CTRL_KIND != 3u);
    asleep = can_sleep && (art[A_ROD_SLP + a * 2u + 1u] > 0.5);
  }
  let is_active = (slot < 5u) && (a < ROD_NA) && !asleep && (j_end > j_start);
  let dt = P.dt;
  let tw_state = rod_twist_state();
  let rr3 = select(r, r - 3u, r >= 3u);

  if (is_active) {
    var prev_child: i32 = -1;
    var prev_a = 0.0;
${
  allSpatial
    ? /* wgsl */ `    // World-frame spatial Pass 3: a_child = B^T * a_parent + s_du, v_child = v_0 + dt * a_child!
    for (var j = j_start; j < j_end; j = j + 1u) {
      let parent = rod_j_pbody(j);
      let child = rod_j_cbody(j);
      let csb = rod_b_scene(child);
      let sub_end = rod_j_subend(j);
      let is_branch = (sub_end > j) && (rod_j_subend(j + 1u) < sub_end);
      let rec_base = A_ROD_REC + j * ROD_CHAIN_REC_FLOATS;
      var a_child_r = art[A_ROD_ACC + child * ROD_ABA_ACCUM_FLOATS + 42u + r];
      if (parent >= 0) {
        var a_par = prev_a;
        if (parent != prev_child) { a_par = art[A_ROD_ACC + u32(parent) * ROD_ABA_ACCUM_FLOATS + 36u + r]; }
        a_child_r += r6_matvec_T(rec_base, a_par, r, base_lane);
      }
      let v_child_r = art[A_ROD_TWIST + child * 6u + r] + dt * a_child_r;
      prev_child = i32(child);
      prev_a = a_child_r;
      if (is_branch) { art[A_ROD_ACC + child * ROD_ABA_ACCUM_FLOATS + 36u + r] = a_child_r; }
      art[A_ROD_TWIST + child * 6u + r] = v_child_r;
      let vc0 = subgroupShuffle(v_child_r, base_lane + 0u); let vc1 = subgroupShuffle(v_child_r, base_lane + 1u); let vc2 = subgroupShuffle(v_child_r, base_lane + 2u);
      let vc3 = subgroupShuffle(v_child_r, base_lane + 3u); let vc4 = subgroupShuffle(v_child_r, base_lane + 4u); let vc5 = subgroupShuffle(v_child_r, base_lane + 5u);
      if (r == 0u) {
        vel[csb * 2u] = vec4f(vc0, vc1, vc2, 0.0);
        vel[csb * 2u + 1u] = vec4f(vc3, vc4, vc5, 0.0);
      }
    }`
    : /* wgsl */ `    var prev_v = 0.0;

    for (var j = j_start; j < j_end; j = j + 1u) {
      let parent = rod_j_pbody(j);
      let child = rod_j_cbody(j);
      let csb = rod_b_scene(child);
      let ds = rod_j_dstart(j);
      let dc = rod_j_dcount(j);
      let sub_end = rod_j_subend(j);
      let is_branch = (sub_end > j) && (rod_j_subend(j + 1u) < sub_end);
      let rec_base = A_ROD_REC + j * ROD_CHAIN_REC_FLOATS;
      let e_off = vec3f(art[rec_base + 144u], art[rec_base + 145u], art[rec_base + 146u]);

      var a_par = 0.0;
      var v_par = 0.0;
      if (parent >= 0) {
        if (parent == prev_child) {
          a_par = prev_a;
          v_par = prev_v;
        } else {
          let pb = u32(parent);
          a_par = art[A_ROD_ACC + pb * ROD_ABA_ACCUM_FLOATS + 36u + r];
          v_par = art[A_ROD_TWIST + pb * 6u + r];
        }
      } else if (anchor_sb_p1 > 0u) {
        let asb = anchor_sb_p1 - 1u;
        let vv = select(vel[asb * 2u + 1u].xyz, vel[asb * 2u].xyz, r < 3u);
        v_par = select(select(vv.z, vv.y, rr3 == 1u), vv.x, rr3 == 0u);
      } else if (abs(root_twist_sign) > 0.0 && CTRL_KIND == 3u) {
        if (r >= 3u) {
          let ax = qrot(rod_j_xp(j).q, vec3f(0.0, 0.0, 1.0)) * (root_twist_sign * tw_state.y);
          v_par = select(select(ax.z, ax.y, rr3 == 1u), ax.x, rr3 == 0u);
        }
      }

      let a_par_s = r6_shift_twist_vec(a_par, e_off, r, base_lane);
      let v_par_s = r6_shift_twist_vec(v_par, e_off, r, base_lane);
      var a_child_r = a_par_s;
      var v_child_r = v_par_s;

      if (dc > 0u) {
        var q_apar_r = 0.0;
        if (parent >= 0) {
          let a0 = subgroupShuffle(a_par, base_lane + 0u);
          let a1 = subgroupShuffle(a_par, base_lane + 1u);
          let a2 = subgroupShuffle(a_par, base_lane + 2u);
          let a3 = subgroupShuffle(a_par, base_lane + 3u);
          let a4 = subgroupShuffle(a_par, base_lane + 4u);
          let a5 = subgroupShuffle(a_par, base_lane + 5u);
          if (r < dc) {
            let qo = rec_base + 108u + r * 6u;
            q_apar_r = fma(art[qo + 0u], a0, fma(art[qo + 1u], a1, fma(art[qo + 2u], a2,
                       fma(art[qo + 3u], a3, fma(art[qo + 4u], a4, art[qo + 5u] * a5)))));
          }
        }
        var qdd_r = 0.0;
        var v_hat_r = 0.0;
        if (r < dc) {
          qdd_r = art[A_ROD_ACC + child * ROD_ABA_ACCUM_FLOATS + 42u + r] + q_apar_r;
          v_hat_r = art[A_ROD_QD + ds + r] + dt * qdd_r;
          art[A_ROD_VHAT + ds + r] = v_hat_r;
        }
        if (dc == 6u) {
          // Block-diagonal S = blockdiag(Rp, Rp): only 3 elements & 3 shuffles per half!
          let half = select(0u, 3u, r >= 3u);
          let so = rec_base + 72u + r * 6u + half;
          let s3 = vec3f(art[so], art[so + 1u], art[so + 2u]);
          let q3 = vec3f(subgroupShuffle(qdd_r, base_lane + half), subgroupShuffle(qdd_r, base_lane + half + 1u), subgroupShuffle(qdd_r, base_lane + half + 2u));
          let v3 = vec3f(subgroupShuffle(v_hat_r, base_lane + half), subgroupShuffle(v_hat_r, base_lane + half + 1u), subgroupShuffle(v_hat_r, base_lane + half + 2u));
          a_child_r += dot(s3, q3);
          v_child_r += dot(s3, v3);
        } else if (dc == 3u) {
          let so = rec_base + 72u + r * 6u;
          let s3 = vec3f(art[so], art[so + 1u], art[so + 2u]);
          let q3 = vec3f(subgroupShuffle(qdd_r, base_lane + 0u), subgroupShuffle(qdd_r, base_lane + 1u), subgroupShuffle(qdd_r, base_lane + 2u));
          let v3 = vec3f(subgroupShuffle(v_hat_r, base_lane + 0u), subgroupShuffle(v_hat_r, base_lane + 1u), subgroupShuffle(v_hat_r, base_lane + 2u));
          a_child_r += dot(s3, q3);
          v_child_r += dot(s3, v3);
        } else {
          let s0 = art[rec_base + 72u + r * 6u];
          a_child_r += s0 * subgroupShuffle(qdd_r, base_lane);
          v_child_r += s0 * subgroupShuffle(v_hat_r, base_lane);
        }
      }

      prev_child = i32(child);
      prev_a = a_child_r;
      prev_v = v_child_r;
      if (is_branch) {
        art[A_ROD_ACC + child * ROD_ABA_ACCUM_FLOATS + 36u + r] = a_child_r;
      }
      art[A_ROD_TWIST + child * 6u + r] = v_child_r;

      let vc0 = subgroupShuffle(v_child_r, base_lane + 0u);
      let vc1 = subgroupShuffle(v_child_r, base_lane + 1u);
      let vc2 = subgroupShuffle(v_child_r, base_lane + 2u);
      let vc3 = subgroupShuffle(v_child_r, base_lane + 3u);
      let vc4 = subgroupShuffle(v_child_r, base_lane + 4u);
      let vc5 = subgroupShuffle(v_child_r, base_lane + 5u);
      if (r == 0u) {
        vel[csb * 2u] = vec4f(vc0, vc1, vc2, 0.0);
        vel[csb * 2u + 1u] = vec4f(vc3, vc4, vc5, 0.0);
      }
    }`
}
  }
}

${
  allSpatial && (C?.ROD_CHUNK_ON ?? 0) === 1
    ? /* wgsl */ `
var<workgroup> wFwdIn: array<f32, ${Math.max(C?.ROD_NCHUNK ?? 1, 1) * 6}>;
var<workgroup> wFwdOut: array<f32, ${Math.max(C?.ROD_NCHUNK ?? 1, 1) * 6}>;
var<workgroup> wFwdGrp: array<f32, 48>;

// Parallel 3-phase chunked Pass 3 for world-frame spatial cables (1 WG of 256 threads = 40 chunks).
@compute @workgroup_size(256)
fn main_fwd_chunks(
  @builtin(local_invocation_index) lid: u32,
  @builtin(subgroup_invocation_id) sg_lane: u32
) {
  let sg_idx = subgroupBroadcastFirst(lid) >> 5u;
  let slot = sg_lane / 6u;
  let s_cl = min(slot, 4u);
  let r = sg_lane - slot * 6u;
  let bl = slot * 6u;
  let cid = sg_idx * 5u + slot;
  let dt = P.dt;

  var is_act = false;
  var j_lo = 0u;
  var j_hi = 0u;
  var local_idx = 0u;
  var art_chunks = 0u;
  if (slot < 5u && cid < ROD_NCHUNK) {
    let co = RU_CHUNK + cid * 4u;
    let a = statU[co];
    j_lo = statU[co + 1u];
    j_hi = statU[co + 2u];
    let cmeta = statU[co + 3u];
    local_idx = cmeta & 0xffffu;
    art_chunks = cmeta >> 16u;
    let anchor_sb_p1 = rod_anchor_sb(a);
    let can_sleep = (ROD_SLEEP_ON == 1u) && (anchor_sb_p1 == 0u) && (CTRL_KIND != 3u);
    let asleep = can_sleep && (art[A_ROD_SLP + a * 2u + 1u] > 0.5);
    is_act = !asleep;
  }

  // Phase 1: chunk 0 computes exact v_new [j_lo..j_hi]; interior chunks 1..m-2 compute local a_end.
  var a_end = 0.0;
  if (is_act && (local_idx + 1u < art_chunks)) {
    let is_first = (local_idx == 0u);
    var a_cur = 0.0;
    for (var j = j_lo; j <= j_hi; j = j + 1u) {
      let child = rod_j_cbody(j);
      let s_du = art[A_ROD_ACC + child * ROD_ABA_ACCUM_FLOATS + 42u + r];
      if (j > j_lo) {
        a_cur = r6_matvec_T(A_ROD_REC + j * ROD_CHAIN_REC_FLOATS, a_cur, r, bl) + s_du;
      } else {
        a_cur = s_du;
      }
      if (is_first) {
        let v_new = art[A_ROD_TWIST + child * 6u + r] + dt * a_cur;
        art[A_ROD_TWIST + child * 6u + r] = v_new;
        let csb = rod_b_scene(child);
        let vc0 = subgroupShuffle(v_new, bl + 0u); let vc1 = subgroupShuffle(v_new, bl + 1u); let vc2 = subgroupShuffle(v_new, bl + 2u);
        let vc3 = subgroupShuffle(v_new, bl + 3u); let vc4 = subgroupShuffle(v_new, bl + 4u); let vc5 = subgroupShuffle(v_new, bl + 5u);
        if (r == 0u) {
          vel[csb * 2u] = vec4f(vc0, vc1, vc2, 0.0);
          vel[csb * 2u + 1u] = vec4f(vc3, vc4, vc5, 0.0);
        }
      }
    }
    a_end = a_cur;
  }

${
  (C?.ROD_CHUNK_2LVL ?? 0) === 1
    ? /* wgsl */ `  // Phase 2a: Intra-subgroup 5-chunk forward scan via subgroupShuffle (0 workgroupBarriers!).
  var x_fwd = a_end;
  let xf_m1 = subgroupShuffle(x_fwd, select(0u, s_cl - 1u, s_cl > 0u) * 6u + r);
  if (is_act && slot >= 1u && (local_idx + 1u < art_chunks)) {
    x_fwd += r6_matvec_T(A_ROD_CHUNK + cid * 180u + 0u, xf_m1, r, bl);
  }
  let xf_m2 = subgroupShuffle(x_fwd, select(0u, s_cl - 2u, s_cl >= 2u) * 6u + r);
  if (is_act && slot >= 2u && (local_idx + 1u < art_chunks)) {
    x_fwd += r6_matvec_T(A_ROD_CHUNK + (cid - 1u) * 180u + 36u, xf_m2, r, bl);
  }
  let xf_m4 = subgroupShuffle(x_fwd, r);
  if (is_act && slot == 4u && (local_idx + 1u < art_chunks)) {
    x_fwd += r6_matvec_T(A_ROD_CHUNK + (cid - 3u) * 180u + 72u, xf_m4, r, bl);
  }
  if (is_act && (local_idx + 1u < art_chunks)) {
    wFwdIn[cid * 6u + r] = x_fwd;
    if (slot == 4u) { wFwdGrp[sg_idx * 6u + r] = x_fwd; }
  }
  workgroupBarrier();

  // Phase 2b: Superchunk forward scan in 1 subgroup per cable (0 extra barriers!).
  for (var a_g = sg_idx; a_g < ROD_NA; a_g += 8u) {
    let m_g = statU[RU_CHUNK_ART + a_g * 2u + 1u];
    let anchor_g = rod_anchor_sb(a_g);
    let can_slp = (ROD_SLEEP_ON == 1u) && (anchor_g == 0u) && (CTRL_KIND != 3u);
    let slp_g = can_slp && (art[A_ROD_SLP + a_g * 2u + 1u] > 0.5);
    if (slp_g || m_g < 10u) { continue; }
    let c0_g = statU[RU_CHUNK_ART + a_g * 2u];
    let g_cnt = m_g / 5u;
    let sg0_g = c0_g / 5u;
    var gx = select(0.0, wFwdGrp[(sg0_g + s_cl) * 6u + r], slot < 5u && slot + 1u < g_cnt);
    let gx_m1 = subgroupShuffle(gx, select(0u, s_cl - 1u, s_cl > 0u) * 6u + r);
    if (slot < 5u && slot >= 1u && slot + 1u < g_cnt) {
      gx += r6_matvec_T(A_ROD_CHUNK + (c0_g + slot * 5u) * 180u + 72u, gx_m1, r, bl);
    }
    let gx_m2 = subgroupShuffle(gx, select(0u, s_cl - 2u, s_cl >= 2u) * 6u + r);
    if (slot < 5u && slot >= 2u && slot + 1u < g_cnt) {
      gx += r6_matvec_T(A_ROD_CHUNK + (c0_g + (slot - 1u) * 5u) * 180u + 144u, gx_m2, r, bl);
    }
    if (slot < 5u && slot + 1u < g_cnt) { wFwdOut[(sg0_g + slot + 1u) * 6u + r] = gx; }
  }
  workgroupBarrier();

  // Phase 3: parallel per-chunk finish for chunks 1..m-1 (fuses superchunk inflow!).
  if (is_act && local_idx > 0u) {
    var a_cur = wFwdOut[sg_idx * 6u + r];
    if (slot > 0u) {
      let g_in = a_cur;
      a_cur = wFwdIn[(cid - 1u) * 6u + r];
      if (local_idx >= 5u) {
        a_cur += r6_matvec_T(A_ROD_CHUNK + (cid - 1u) * 180u + 108u, g_in, r, bl);
      }
    }`
    : (() => {
        const levels = C?.ROD_CHUNK_LEVELS ?? 0;
        let code = `  if (is_act && (local_idx + 1u < art_chunks)) { wFwdIn[cid * 6u + r] = a_end; }\n  workgroupBarrier();\n`;
        code += `  var x_fwd = 0.0;\n  if (is_act && (local_idx + 1u < art_chunks)) { x_fwd = wFwdIn[cid * 6u + r]; }\n`;
        for (let s = 0; s < levels; s++) {
          const d = 1 << s;
          const src = s % 2 === 0 ? 'wFwdIn' : 'wFwdOut';
          const dst = s % 2 === 0 ? 'wFwdOut' : 'wFwdIn';
          code += `  if (is_act && local_idx >= ${d}u && (local_idx + 1u < art_chunks)) {\n`;
          code += `    let x_lhs = ${src}[(cid - ${d}u) * 6u + r];\n`;
          code += `    x_fwd += r6_matvec_T(A_ROD_CHUNK + (cid - ${d - 1}u) * 180u + ${s * 36}u, x_lhs, r, bl);\n`;
          code += `  }\n`;
          code += `  if (is_act && (local_idx + 1u < art_chunks)) { ${dst}[cid * 6u + r] = x_fwd; }\n`;
          code += `  workgroupBarrier();\n`;
        }
        code += `  // Phase 3: parallel per-chunk finish for chunks 1..m-1.\n  if (is_act && local_idx > 0u) {\n    var a_cur = ${levels % 2 === 0 ? 'wFwdIn' : 'wFwdOut'}[(cid - 1u) * 6u + r];`;
        return code;
      })()
}
    for (var j = j_lo; j <= j_hi; j = j + 1u) {
      let child = rod_j_cbody(j);
      let s_du = art[A_ROD_ACC + child * ROD_ABA_ACCUM_FLOATS + 42u + r];
      a_cur = r6_matvec_T(A_ROD_REC + j * ROD_CHAIN_REC_FLOATS, a_cur, r, bl) + s_du;
      let v_new = art[A_ROD_TWIST + child * 6u + r] + dt * a_cur;
      art[A_ROD_TWIST + child * 6u + r] = v_new;
      let csb = rod_b_scene(child);
      let vc0 = subgroupShuffle(v_new, bl + 0u); let vc1 = subgroupShuffle(v_new, bl + 1u); let vc2 = subgroupShuffle(v_new, bl + 2u);
      let vc3 = subgroupShuffle(v_new, bl + 3u); let vc4 = subgroupShuffle(v_new, bl + 4u); let vc5 = subgroupShuffle(v_new, bl + 5u);
      if (r == 0u) {
        vel[csb * 2u] = vec4f(vc0, vc1, vc2, 0.0);
        vel[csb * 2u + 1u] = vec4f(vc3, vc4, vc5, 0.0);
      }
    }
  }

  // Fallback for any non-chunked spatial articulations in the same scene (c_cnt < 2u).
  if (slot < 5u) {
    for (var a = sg_idx * 5u + slot; a < ROD_NA; a += 40u) {
      if (statU[RU_CHUNK_ART + a * 2u + 1u] >= 2u) { continue; }
      let anchor_sb_p1 = rod_anchor_sb(a);
      let can_sleep = (ROD_SLEEP_ON == 1u) && (anchor_sb_p1 == 0u) && (CTRL_KIND != 3u);
      if (can_sleep && art[A_ROD_SLP + a * 2u + 1u] > 0.5) { continue; }
      let j_start = rod_art_jstart(a);
      let j_end = rod_art_jend(a);
      var prev_child: i32 = -1;
      var prev_a = 0.0;
      for (var j = j_start; j < j_end; j = j + 1u) {
        let parent = rod_j_pbody(j);
        let child = rod_j_cbody(j);
        let csb = rod_b_scene(child);
        let sub_end = rod_j_subend(j);
        let is_branch = (sub_end > j) && (rod_j_subend(j + 1u) < sub_end);
        var a_child_r = art[A_ROD_ACC + child * ROD_ABA_ACCUM_FLOATS + 42u + r];
        if (parent >= 0) {
          var a_par = prev_a;
          if (parent != prev_child) { a_par = art[A_ROD_ACC + u32(parent) * ROD_ABA_ACCUM_FLOATS + 36u + r]; }
          a_child_r += r6_matvec_T(A_ROD_REC + j * ROD_CHAIN_REC_FLOATS, a_par, r, bl);
        }
        let v_child_r = art[A_ROD_TWIST + child * 6u + r] + dt * a_child_r;
        prev_child = i32(child);
        prev_a = a_child_r;
        if (is_branch) { art[A_ROD_ACC + child * ROD_ABA_ACCUM_FLOATS + 36u + r] = a_child_r; }
        art[A_ROD_TWIST + child * 6u + r] = v_child_r;
        let vc0 = subgroupShuffle(v_child_r, bl + 0u); let vc1 = subgroupShuffle(v_child_r, bl + 1u); let vc2 = subgroupShuffle(v_child_r, bl + 2u);
        let vc3 = subgroupShuffle(v_child_r, bl + 3u); let vc4 = subgroupShuffle(v_child_r, bl + 4u); let vc5 = subgroupShuffle(v_child_r, bl + 5u);
        if (r == 0u) {
          vel[csb * 2u] = vec4f(vc0, vc1, vc2, 0.0);
          vel[csb * 2u + 1u] = vec4f(vc3, vc4, vc5, 0.0);
        }
      }
    }
  }
}
`
    : ''
}

// Stage 2 (parallel per-chunk composed transfer matrices for 2-level 5x5 or 1-level Kogge-Stone scans).
// Dispatched as 1 workgroup of 256 threads (40 chunks) whenever ROD_CHUNK_ON == 1 && (ROD_CHUNK_LEVELS > 0 || ROD_CHUNK_2LVL == 1).
@compute @workgroup_size(256)
fn main_chunks(
  @builtin(local_invocation_index) lid: u32,
  @builtin(subgroup_invocation_id) sg_lane: u32
) {
  let sg_idx = subgroupBroadcastFirst(lid) >> 5u;
  let slot = sg_lane / 6u;
  let s_cl = min(slot, 4u);
  let r = sg_lane - slot * 6u;
  let bl = slot * 6u;
  let cid = sg_idx * 5u + slot;
  var is_awake = false;
  var is_act = false;
  var j_lo = 0u;
  var j_hi = 0u;
  var local_idx = 0u;
  var art_chunks = 0u;
  if (slot < 5u && cid < ROD_NCHUNK) {
    let co = RU_CHUNK + cid * 4u;
    let a = statU[co];
    j_lo = statU[co + 1u];
    j_hi = statU[co + 2u];
    let cmeta = statU[co + 3u];
    local_idx = cmeta & 0xffffu;
    art_chunks = cmeta >> 16u;
    let anchor_sb_p1 = rod_anchor_sb(a);
    let can_sleep = (ROD_SLEEP_ON == 1u) && (anchor_sb_p1 == 0u) && (CTRL_KIND != 3u);
    let asleep = can_sleep && (art[A_ROD_SLP + a * 2u + 1u] > 0.5);
    is_awake = !asleep;
    is_act = is_awake && (local_idx > 0u) && (local_idx + 1u < art_chunks);
  }
  var cur_P = r6_id(r);
  if (is_act) {
    cur_P = r6_load(A_ROD_REC + j_hi * ROD_CHAIN_REC_FLOATS + r * 6u);
    for (var jj = j_hi; jj > j_lo; jj = jj - 1u) {
      let j = jj - 1u;
      let B = r6_load(A_ROD_REC + j * ROD_CHAIN_REC_FLOATS + r * 6u);
      cur_P = r6_matmul6(B, cur_P, bl);
    }
    r6_store(A_ROD_CHUNK + cid * 180u + r * 6u, cur_P);
  }
${
  (C?.ROD_CHUNK_2LVL ?? 0) === 1
    ? /* wgsl */ `  // 2-level 5x5 subgroup-shuffle tables (zero intra-subgroup barriers!):
  // +0: P0 = C[slot], +36: P1 = C[slot]*C[slot+1], +72: BWD_SUF (slot 0 = G0), +108: FWD_PRE (slot 3 = P2), +144: G1 = G0[sg]*G0[sg+1].
  let p1 = r6_matmul6(cur_P, cur_P, min(s_cl + 1u, 4u) * 6u);
  if (is_act && slot < 4u) {
    r6_store(A_ROD_CHUNK + cid * 180u + 36u + r * 6u, p1);
  }
  var suf = Row6(select(cur_P.lo, p1.lo, slot < 4u), select(cur_P.hi, p1.hi, slot < 4u));
  let suf2 = r6_matmul6(suf, suf, min(s_cl + 2u, 4u) * 6u);
  suf = Row6(select(suf.lo, suf2.lo, slot < 3u), select(suf.hi, suf2.hi, slot < 3u));
  let suf4 = r6_matmul6(suf, cur_P, 4u * 6u);
  suf = Row6(select(suf.lo, suf4.lo, slot == 0u), select(suf.hi, suf4.hi, slot == 0u));
  if (is_awake && slot < 5u) {
    r6_store(A_ROD_CHUNK + cid * 180u + 72u + r * 6u, suf);
  }
  let p1_m1 = Row6(
    subgroupShuffle(p1.lo, select(0u, s_cl - 1u, s_cl > 0u) * 6u + r),
    subgroupShuffle(p1.hi, select(0u, s_cl - 1u, s_cl > 0u) * 6u + r),
  );
  var pre = Row6(select(cur_P.lo, p1_m1.lo, slot >= 1u), select(cur_P.hi, p1_m1.hi, slot >= 1u));
  let pre_m2 = Row6(
    subgroupShuffle(pre.lo, select(0u, s_cl - 2u, s_cl >= 2u) * 6u + r),
    subgroupShuffle(pre.hi, select(0u, s_cl - 2u, s_cl >= 2u) * 6u + r),
  );
  let pre2 = r6_matmul6(pre_m2, pre, bl);
  pre = Row6(select(pre.lo, pre2.lo, slot >= 2u), select(pre.hi, pre2.hi, slot >= 2u));
  let g0_shuf = Row6(subgroupShuffle(suf.lo, r), subgroupShuffle(suf.hi, r));
  pre = Row6(select(pre.lo, g0_shuf.lo, slot == 4u), select(pre.hi, g0_shuf.hi, slot == 4u));
  if (is_awake && slot < 5u) {
    r6_store(A_ROD_CHUNK + cid * 180u + 108u + r * 6u, pre);
  }
  storageBarrier();
  workgroupBarrier();
  let sg_local = local_idx / 5u;
  let g_cnt = art_chunks / 5u;
  if (is_awake && slot == 0u && sg_local >= 1u && sg_local + 2u < g_cnt) {
    let g_rhs = r6_load(A_ROD_CHUNK + (cid + 5u) * 180u + 72u + r * 6u);
    r6_store(A_ROD_CHUNK + cid * 180u + 144u + r * 6u, r6_matmul6(suf, g_rhs, bl));
  }`
    : /* wgsl */ `  for (var s = 1u; s < ROD_CHUNK_LEVELS; s = s + 1u) {
    storageBarrier();
    workgroupBarrier();
    let half = 1u << (s - 1u);
    if (is_act && (local_idx + (1u << s) < art_chunks)) {
      let rhs = r6_load(A_ROD_CHUNK + (cid + half) * 180u + (s - 1u) * 36u + r * 6u);
      cur_P = r6_matmul6(cur_P, rhs, bl);
      r6_store(A_ROD_CHUNK + cid * 180u + s * 36u + r * 6u, cur_P);
    }
  }`
}
}
`
    );
  }
  return (
    HEADER(MC, ['statF', 'statU', 'poses', 'vel', 'art']) +
    ROD_COMMON_WGSL +
    /* wgsl */ `
var<workgroup> wMat: array<f32, 360>;  // 10 slots * 36 floats: slot * 36u + row * 6u + col
var<workgroup> wVec: array<f32, 60>;   // 10 slots * 6 floats:  slot * 6u + r
var<workgroup> wMaxLenAtomic: atomic<u32>;
var<workgroup> wMaxLenVal: u32;

fn w_matvec(slot: u32, r: u32, rowA: array<f32, 6>, x_r: f32) -> f32 {
  let vb = slot * 6u;
  wVec[vb + r] = x_r;
  workgroupBarrier();
  var s = 0.0;
  for (var c = 0u; c < 6u; c = c + 1u) {
    s = fma(rowA[c], wVec[vb + c], s);
  }
  workgroupBarrier();
  return s;
}

fn w_matmul(slot: u32, r: u32, rowA: array<f32, 6>, rowB: array<f32, 6>) -> array<f32, 6> {
  let mb = slot * 36u;
  for (var c = 0u; c < 6u; c = c + 1u) { wMat[mb + r * 6u + c] = rowB[c]; }
  workgroupBarrier();
  var out: array<f32, 6>;
  for (var c = 0u; c < 6u; c = c + 1u) {
    var s = 0.0;
    for (var k = 0u; k < 6u; k = k + 1u) {
      s = fma(rowA[k], wMat[mb + k * 6u + c], s);
    }
    out[c] = s;
  }
  workgroupBarrier();
  return out;
}

fn w_matmul_T(slot: u32, r: u32, rowA: array<f32, 6>, rowB: array<f32, 6>) -> array<f32, 6> {
  let mb = slot * 36u;
  for (var c = 0u; c < 6u; c = c + 1u) { wMat[mb + r * 6u + c] = rowB[c]; }
  workgroupBarrier();
  var out: array<f32, 6>;
  for (var c = 0u; c < 6u; c = c + 1u) {
    var s = 0.0;
    for (var k = 0u; k < 6u; k = k + 1u) {
      s = fma(rowA[k], wMat[mb + c * 6u + k], s);
    }
    out[c] = s;
  }
  workgroupBarrier();
  return out;
}

fn w_transpose(slot: u32, r: u32, rowA: array<f32, 6>) -> array<f32, 6> {
  let mb = slot * 36u;
  for (var c = 0u; c < 6u; c = c + 1u) { wMat[mb + r * 6u + c] = rowA[c]; }
  workgroupBarrier();
  var out: array<f32, 6>;
  for (var c = 0u; c < 6u; c = c + 1u) { out[c] = wMat[mb + c * 6u + r]; }
  workgroupBarrier();
  return out;
}

fn w_symmetrize(slot: u32, r: u32, rowM: array<f32, 6>) -> array<f32, 6> {
  let rowMT = w_transpose(slot, r, rowM);
  var out: array<f32, 6>;
  for (var c = 0u; c < 6u; c = c + 1u) { out[c] = 0.5 * (rowM[c] + rowMT[c]); }
  return out;
}

fn w_inv6(slot: u32, r: u32, rowA_in: array<f32, 6>) -> array<f32, 6> {
  let mb = slot * 36u;
  var rowA = rowA_in;
  var rowInv: array<f32, 6>;
  for (var c = 0u; c < 6u; c = c + 1u) {
    rowInv[c] = select(0.0, 1.0, c == r);
  }
  for (var p = 0u; p < 6u; p = p + 1u) {
    if (r == p) {
      let piv = rowA[p];
      let inv_piv = select(0.0, 1.0 / piv, abs(piv) > 1.0e-20);
      for (var c = 0u; c < 6u; c = c + 1u) {
        rowA[c] *= inv_piv;
        rowInv[c] *= inv_piv;
        wMat[mb + c] = rowA[c];
        wMat[mb + 6u + c] = rowInv[c];
      }
    }
    workgroupBarrier();
    if (r != p) {
      let f = rowA[p];
      for (var c = 0u; c < 6u; c = c + 1u) {
        rowA[c] = fma(-f, wMat[mb + c], rowA[c]);
        rowInv[c] = fma(-f, wMat[mb + 6u + c], rowInv[c]);
      }
    }
    workgroupBarrier();
  }
  return rowInv;
}

fn w_shift_wrench_left(slot: u32, r: u32, rowM: array<f32, 6>, e: vec3f) -> array<f32, 6> {
  let mb = slot * 36u;
  if (r < 3u) {
    for (var c = 0u; c < 6u; c = c + 1u) { wMat[mb + r * 6u + c] = rowM[c]; }
  }
  workgroupBarrier();
  var out = rowM;
  if (r >= 3u) {
    for (var c = 0u; c < 6u; c = c + 1u) {
      let top = vec3f(wMat[mb + 0u * 6u + c], wMat[mb + 1u * 6u + c], wMat[mb + 2u * 6u + c]);
      let cr = cross(e, top);
      out[c] = rowM[c] + cr[r - 3u];
    }
  }
  workgroupBarrier();
  return out;
}

fn w_shift_wrench_right(rowM: array<f32, 6>, e: vec3f) -> array<f32, 6> {
  let m = vec3f(rowM[0], rowM[1], rowM[2]);
  let cr = cross(e, m); // m^T * (-[e]_x) = (e x m)^T
  return array<f32, 6>(rowM[0], rowM[1], rowM[2], rowM[3] + cr.x, rowM[4] + cr.y, rowM[5] + cr.z);
}

fn w_shift_wrench_vec(slot: u32, r: u32, v_r: f32, e: vec3f) -> f32 {
  let vb = slot * 6u;
  wVec[vb + r] = v_r;
  workgroupBarrier();
  var out = v_r;
  if (r >= 3u) {
    let top = vec3f(wVec[vb + 0u], wVec[vb + 1u], wVec[vb + 2u]);
    let cr = cross(e, top);
    out = v_r + cr[r - 3u];
  }
  workgroupBarrier();
  return out;
}

fn w_shift_twist_vec(slot: u32, r: u32, v_r: f32, e: vec3f) -> f32 {
  let vb = slot * 6u;
  wVec[vb + r] = v_r;
  workgroupBarrier();
  var out = v_r;
  if (r < 3u) {
    let ang = vec3f(wVec[vb + 3u], wVec[vb + 4u], wVec[vb + 5u]);
    let cr = cross(ang, e);
    out = v_r + cr[r];
  }
  workgroupBarrier();
  return out;
}

@compute @workgroup_size(60)
fn main(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3u) {
  let slot = lid / 6u;
  let r = lid % 6u;
  let a = wid.x * 10u + slot;

  var j_start = 0u;
  var j_end = 0u;
  var anchor_sb_p1 = 0u;
  var root_twist_sign = 0.0;
  var asleep = false;
  if (a < ROD_NA) {
    j_start = rod_art_jstart(a);
    j_end = rod_art_jend(a);
    anchor_sb_p1 = rod_anchor_sb(a);
    root_twist_sign = rod_anchor_twist_sign(a);
    let can_sleep = (ROD_SLEEP_ON == 1u) && (anchor_sb_p1 == 0u) && (CTRL_KIND != 3u);
    asleep = can_sleep && (art[A_ROD_SLP + a * 2u + 1u] > 0.5);
  }
  let is_active = (a < ROD_NA) && !asleep && (j_end > j_start);
  let j_len = select(0u, j_end - j_start, is_active);

  if (lid == 0u) { atomicStore(&wMaxLenAtomic, 0u); }
  workgroupBarrier();
  if (is_active && r == 0u) { atomicMax(&wMaxLenAtomic, j_len); }
  workgroupBarrier();
  if (lid == 0u) { wMaxLenVal = atomicLoad(&wMaxLenAtomic); }
  let max_len = workgroupUniformLoad(&wMaxLenVal);

  let dt = P.dt;
  let lin_scale = 1.0 + dt * max(F_ROD_LDAMP, 0.0);
  let ang_scale = 1.0 + dt * max(F_ROD_ADAMP, 0.0);
  let tw_state = rod_twist_state();

  // -------------------------------------------------------------------------
  // Pass 2: Leaf-to-root 6-lane O(N) ABA factorization
  // -------------------------------------------------------------------------
  for (var step = 0u; step < max_len; step = step + 1u) {
    let valid = is_active && (step < j_len);
    var j = 0u;
    var parent = -1;
    var child = 0u;
    var csb = 0u;
    var t = 0u;
    var ds = 0u;
    var dc = 0u;
    var e_off = vec3f(0.0);
    var rowIa: array<f32, 6>;
    var pa = 0.0;
    var rowS: array<f32, 6>;
    var rowK: array<f32, 6>;

    if (valid) {
      j = j_end - 1u - step;
      parent = rod_j_pbody(j);
      child = rod_j_cbody(j);
      csb = rod_b_scene(child);
      t = rod_j_type(j);
      ds = rod_j_dstart(j);
      dc = rod_j_dcount(j);

      let com_c = poses[P_BODY + csb * 2u].xyz;
      let rot_b = poses[P_BODY + csb * 2u + 1u];
      if (parent >= 0) {
        let psb = rod_b_scene(u32(parent));
        e_off = com_c - poses[P_BODY + psb * 2u].xyz;
      } else if (anchor_sb_p1 > 0u) {
        let asb = anchor_sb_p1 - 1u;
        e_off = com_c - poses[P_BODY + asb * 2u].xyz;
      } else if (abs(root_twist_sign) > 0.0 && CTRL_KIND == 3u) {
        e_off = com_c - rod_j_xp(j).p;
      }

      if (r == 0u) {
        let rec_base = A_ROD_REC + j * ROD_CHAIN_REC_FLOATS;
        art[rec_base + 144u] = e_off.x;
        art[rec_base + 145u] = e_off.y;
        art[rec_base + 146u] = e_off.z;
        art[rec_base + 147u] = 0.0;
      }

      // Child body world inertia at COM + accumulated child I_red
      let m = rod_b_mass(child) * lin_scale;
      let prin = rod_b_inertia(child) * ang_scale;
      let R = qmat(rot_b);
      let Iw = mat3x3f(R[0] * prin.x, R[1] * prin.y, R[2] * prin.z) * transpose(R);
      let acc_base = A_ROD_ACC + child * ROD_ABA_ACCUM_FLOATS;
      for (var c = 0u; c < 6u; c = c + 1u) {
        var self_i = 0.0;
        if (r < 3u && c == r) { self_i = m; }
        else if (r >= 3u && c >= 3u) { self_i = Iw[c - 3u][r - 3u]; }
        rowIa[c] = self_i + art[acc_base + r * 6u + c];
      }
      pa = art[acc_base + 36u + r];

      if (dc > 0u) {
        var xwpj: RodXForm;
        if (parent >= 0) {
          let pb = u32(parent);
          let psb = rod_b_scene(pb);
          let p_q = poses[P_BODY + psb * 2u + 1u];
          let p_pos = poses[P_BODY + psb * 2u].xyz - qrot(p_q, rod_b_com(pb));
          xwpj = rod_xmul(RodXForm(p_pos, p_q), rod_j_xp(j));
        } else {
          xwpj = rod_root_xwpj(a, j, tw_state.x);
        }
        let rot_p = xwpj.q;
        if (dc == 6u) {
          let Rp = qmat(rot_p);
          if (r < 3u) {
            rowS[0] = Rp[0][r]; rowS[1] = Rp[1][r]; rowS[2] = Rp[2][r];
          } else {
            let rr = r - 3u;
            rowS[3] = Rp[0][rr]; rowS[4] = Rp[1][rr]; rowS[5] = Rp[2][rr];
          }
        } else if (dc == 3u) {
          let xc = rod_j_xc(j);
          let child_arm = qrot(rot_b, rod_b_com(child) - xc.p);
          let Rp = qmat(rot_p);
          for (var c = 0u; c < 3u; c = c + 1u) {
            if (r < 3u) {
              rowS[c] = cross(Rp[c], child_arm)[r];
            } else {
              rowS[c] = Rp[c][r - 3u];
            }
          }
        } else {
          let ax = qrot(rot_p, rod_j_axis(j));
          if (t == JT_PRISMATIC) {
            if (r < 3u) { rowS[0] = ax[r]; }
          } else {
            let xc = rod_j_xc(j);
            let child_arm = qrot(rot_b, rod_b_com(child) - xc.p);
            if (r < 3u) { rowS[0] = cross(ax, child_arm)[r]; }
            else { rowS[0] = ax[r - 3u]; }
          }
        }

        let m_base = A_ROD_MMAT + j * 36u;
        if (r < dc) {
          for (var c = 0u; c < dc; c = c + 1u) {
            let arm = select(0.0, rod_armature(ds + r), r == c);
            rowK[c] = art[m_base + r * 6u + c] + arm;
          }
        }
      }
    }

    if (valid && dc == 0u && parent < 0) {
      let anc = A_ROD_ANC_IMP + a * 48u;
      art[anc + 6u + r] = pa;
      for (var c = 0u; c < 6u; c = c + 1u) { art[anc + 12u + r * 6u + c] = rowIa[c]; }
    }

    let rowU = w_matmul(slot, r, rowIa, rowS);
    let rowST = w_transpose(slot, r, rowS);
    let rowSTU = w_matmul(slot, r, rowST, rowU);

    var rowD: array<f32, 6>;
    for (var c = 0u; c < 6u; c = c + 1u) {
      if (r < dc && c < dc) {
        var v = rowSTU[c] + rowK[c];
        if (r == c) {
          v *= (1.0 + F_ROD_MASS_LOAD);
          rowK[c] = v - rowSTU[c];
        }
        rowD[c] = v;
      } else {
        rowD[c] = select(0.0, 1.0, r == c);
      }
    }

    var rowDinv = w_inv6(slot, r, rowD);
    for (var c = 0u; c < 6u; c = c + 1u) {
      if (r >= dc || c >= dc) { rowDinv[c] = 0.0; }
    }

    let rowWu = w_matmul(slot, r, rowU, rowDinv);
    let rowWpos = w_matmul_T(slot, r, rowDinv, rowS);
    if (valid) {
      let rec_base = A_ROD_REC + j * ROD_CHAIN_REC_FLOATS;
      for (var c = 0u; c < 6u; c = c + 1u) {
        art[rec_base + 36u + r * 6u + c] = -rowWpos[c];
        art[rec_base + 72u + r * 6u + c] = rowS[c];
      }
    }

    let rowWuST = w_matmul_T(slot, r, rowWu, rowS);
    var rowP: array<f32, 6>;
    for (var c = 0u; c < 6u; c = c + 1u) { rowP[c] = select(0.0, 1.0, c == r) - rowWuST[c]; }
    let rowB = w_shift_wrench_left(slot, r, rowP, e_off);

    var rowNegWuT = w_transpose(slot, r, rowWu);
    for (var c = 0u; c < 6u; c = c + 1u) { rowNegWuT[c] = -rowNegWuT[c]; }
    let rowQ = w_shift_wrench_right(rowNegWuT, e_off);

    if (valid) {
      let rec_base = A_ROD_REC + j * ROD_CHAIN_REC_FLOATS;
      for (var c = 0u; c < 6u; c = c + 1u) {
        art[rec_base + 0u + r * 6u + c] = rowB[c];
        art[rec_base + 108u + r * 6u + c] = rowQ[c];
      }
    }

    let st_pa = w_matvec(slot, r, rowST, pa);
    var tau_r = 0.0;
    if (valid && r < dc) { tau_r = art[A_ROD_TAU + ds + r]; }
    let u_r = select(0.0, tau_r - st_pa, valid && r < dc);
    let d_inv_u_r = w_matvec(slot, r, rowDinv, u_r);
    if (valid) {
      art[A_ROD_ACC + child * ROD_ABA_ACCUM_FLOATS + 42u + r] = d_inv_u_r;
    }

    let u_du_r = w_matvec(slot, r, rowU, d_inv_u_r);
    let p_shifted_r = w_shift_wrench_vec(slot, r, pa + u_du_r, e_off);

    let rowPIa = w_matmul(slot, r, rowP, rowIa);
    let rowT1 = w_matmul_T(slot, r, rowPIa, rowP);
    let rowWuK = w_matmul(slot, r, rowWu, rowK);
    var rowRight2: array<f32, 6>;
    for (var c = 0u; c < 6u; c = c + 1u) { rowRight2[c] = select(rowWu[c], rowS[c], dc == 6u); }
    let rowT2 = w_matmul_T(slot, r, rowWuK, rowRight2);
    var rowIred: array<f32, 6>;
    for (var c = 0u; c < 6u; c = c + 1u) { rowIred[c] = select(rowT1[c] + rowT2[c], rowT2[c], dc == 6u); }
    let rowIredSym = w_symmetrize(slot, r, rowIred);
    let rowTmpI = w_shift_wrench_left(slot, r, rowIredSym, e_off);
    let rowShiftedI = w_shift_wrench_right(rowTmpI, e_off);

    if (valid && parent >= 0) {
      let p_acc = A_ROD_ACC + u32(parent) * ROD_ABA_ACCUM_FLOATS;
      for (var c = 0u; c < 6u; c = c + 1u) { art[p_acc + r * 6u + c] += rowShiftedI[c]; }
      art[p_acc + 36u + r] += p_shifted_r;
    }
  }

  storageBarrier();
  workgroupBarrier();

  // -------------------------------------------------------------------------
  // Pass 3: Root-to-leaf unconstrained vHat & twists/vel
  // -------------------------------------------------------------------------
  for (var step = 0u; step < max_len; step = step + 1u) {
    let valid = is_active && (step < j_len);
    var j = 0u;
    var parent = -1;
    var child = 0u;
    var csb = 0u;
    var ds = 0u;
    var dc = 0u;
    var e_off = vec3f(0.0);
    var a_par = 0.0;
    var d_inv_u_r = 0.0;
    var v_par = 0.0;
    var rowS: array<f32, 6>;
    var rowQ: array<f32, 6>;

    if (valid) {
      j = j_start + step;
      parent = rod_j_pbody(j);
      child = rod_j_cbody(j);
      csb = rod_b_scene(child);
      ds = rod_j_dstart(j);
      dc = rod_j_dcount(j);
      let rec_base = A_ROD_REC + j * ROD_CHAIN_REC_FLOATS;
      e_off = vec3f(art[rec_base + 144u], art[rec_base + 145u], art[rec_base + 146u]);
      for (var c = 0u; c < 6u; c = c + 1u) {
        rowS[c] = art[rec_base + 72u + r * 6u + c];
        rowQ[c] = art[rec_base + 108u + r * 6u + c];
      }
      if (parent >= 0) {
        let pb = u32(parent);
        a_par = art[A_ROD_ACC + pb * ROD_ABA_ACCUM_FLOATS + 36u + r];
        v_par = art[A_ROD_TWIST + pb * 6u + r];
      } else if (anchor_sb_p1 > 0u) {
        let asb = anchor_sb_p1 - 1u;
        if (r < 3u) { v_par = vel[asb * 2u][r]; }
        else { v_par = vel[asb * 2u + 1u][r - 3u]; }
      } else if (abs(root_twist_sign) > 0.0 && CTRL_KIND == 3u) {
        if (r >= 3u) {
          let ax = qrot(rod_j_xp(j).q, vec3f(0.0, 0.0, 1.0));
          v_par = ax[r - 3u] * (root_twist_sign * tw_state.y);
        }
      }
      d_inv_u_r = art[A_ROD_ACC + child * ROD_ABA_ACCUM_FLOATS + 42u + r];
    }

    let a_par_s = w_shift_twist_vec(slot, r, a_par, e_off);
    let q_apar_r = w_matvec(slot, r, rowQ, a_par);
    let qdd_r = select(0.0, d_inv_u_r + q_apar_r, valid && r < dc);
    let s_qdd_r = w_matvec(slot, r, rowS, qdd_r);
    let a_child_r = a_par_s + s_qdd_r;

    var v_hat_r = 0.0;
    if (valid && r < dc) {
      v_hat_r = art[A_ROD_QD + ds + r] + dt * qdd_r;
      art[A_ROD_VHAT + ds + r] = v_hat_r;
    }
    let v_par_s = w_shift_twist_vec(slot, r, v_par, e_off);
    let s_vh_r = w_matvec(slot, r, rowS, v_hat_r);
    let v_child_r = v_par_s + s_vh_r;

    if (valid) {
      art[A_ROD_ACC + child * ROD_ABA_ACCUM_FLOATS + 36u + r] = a_child_r;
      art[A_ROD_TWIST + child * 6u + r] = v_child_r;
    }

    // Publish unconstrained COM twist to vel[] for prepare/solve.
    wVec[slot * 6u + r] = v_child_r;
    workgroupBarrier();
    if (valid && r == 0u) {
      let vb = slot * 6u;
      vel[csb * 2u] = vec4f(wVec[vb + 0u], wVec[vb + 1u], wVec[vb + 2u], 0.0);
      vel[csb * 2u + 1u] = vec4f(wVec[vb + 3u], wVec[vb + 4u], wVec[vb + 5u], 0.0);
    }
    workgroupBarrier();
  }
}
`
  );
}

// ---------------------------------------------------------------------------
// Kernel 3 (Hook): Coupled Cable ABA Propagation + 6-DOF World Clamps inside solve.js
// ---------------------------------------------------------------------------

/**
 * WGSL snippet injected into `solve.js` when `HAS_CABLES == 1` (no `@compute`).
 * Defines `fn solve_cables(tid: u32, it: u32)` with `rod_s_*`-prefixed helpers
 * (zero symbol collisions with `solve.js` and zero `array<f32, 36>` locals).
 */
export function rodTreeSolveHooksWGSL(C) {
  const hasClosures = (C?.ROD_NCLOS ?? 0) > 0;
  const useSg32 = Boolean(C?.SG && C?.SG32);
  const allSpatial = (C?.ROD_ALL_SPATIAL ?? 0) === 1;
  const fallbackConsts = {
    RF_JOINT: 0,
    RF_ANCHOR: 0,
    RF_CLOS: 0,
    RU_ART: 8,
    RU_JOINT: 8,
    RU_SB: 8,
    RU_ANCHOR: 8,
    RU_CLOS: 8,
    RU_CHUNK_ART: 8,
    RU_CHUNK: 8,
    ROD_NA: 0,
    ROD_NCLOS: 0,
    ROD_NCHUNK: 0,
    ROD_CHUNK_ON: 0,
    ROD_CHUNK_LEVELS: 0,
    ROD_CHUNK_2LVL: 0,
    ROD_ALL_CHUNKED: 0,
    ROD_ALL_SPATIAL: 0,
    ROD_SLEEP_ON: 0,
    A_ROD_VHAT: 0,
    A_ROD_REC: 0,
    A_ROD_ACC: 0,
    A_ROD_TWIST: 0,
    A_ROD_SLP: 0,
    A_ROD_IMP: 0,
    A_ROD_EXTRA: 0,
    A_ROD_CLOS: 0,
    A_ROD_CLOS_K: 0,
    A_ROD_ANC_IMP: 0,
    A_ROD_RESP: 0,
    A_ROD_CHUNK: 0,
  };
  let defs = '';
  for (const [k, v] of Object.entries(fallbackConsts)) {
    if (C?.[k] === undefined) {
      defs += `const ${k}: u32 = ${v}u;\n`;
    }
  }
  const reactionWGSL = C?.ROD_REACTION
    ? /* wgsl */ `
// Two-way coupling between cable clamps / dynamic rod_anchors and the moving bodies that carry them.
// Response of the anchor's COM twist to a wrench at its COM. Fixed and kinematic anchors do not respond.
fn rod_s_anchor_response(b: i32, f: vec3f, t: vec3f) -> array<vec3f, 2> {
  if (body_kind(b) == 1u) {
    let R = qmat(poses[P_BODY + u32(b) * 2u + 1u]);
    return array<vec3f, 2>(f * body_inv_mass(b), R * (body_inv_inertia(b) * (transpose(R) * t)));
  }
  var o = array<vec3f, 2>(vec3f(0.0), vec3f(0.0));
${
  (C.NA ?? 0) > 0
    ? `  if (body_kind(b) == 2u) {
    let w = lo(u32(body_link(b))) + L_W;
    for (var r = 0u; r < 6u; r++) {
      let k = w + r * 6u;
      o[r / 3u][r % 3u] = dot(ld3(k), f) + dot(ld3(k + 3u), t);
    }
  }`
    : ''
}
  return o;
}
// Solve 6x6 SPD system M * x = b (Gauss-Jordan in registers).
fn rod_s_solve6_mat(M_in: array<f32, 36>, rhs_in: array<f32, 6>) -> array<f32, 6> {
  var A = M_in;
  var b = rhs_in;
  for (var p = 0u; p < 6u; p++) {
    let diag = A[p * 6u + p];
    if (abs(diag) <= 1.0e-18) { b[p] = 0.0; continue; }
    let inv = 1.0 / diag;
    for (var c = p; c < 6u; c++) { A[p * 6u + c] *= inv; }
    b[p] *= inv;
    for (var r = 0u; r < 6u; r++) {
      if (r == p) { continue; }
      let f = A[r * 6u + p];
      if (f == 0.0) { continue; }
      for (var c = p; c < 6u; c++) { A[r * 6u + c] -= f * A[p * 6u + c]; }
      b[r] -= f * b[p];
    }
  }
  return b;
}
// Coupled two-way solve for a dynamic rod_anchor on cable articulation a:
//   K = K_cable + n * J W J^T,  K * j = d_root + K_cable * j_hold,
//   d_actual = d_root - n * (J W J^T) * j.
// j_hold is the impulse that holds the cable at its predicted motion: p_root from this sweep, plus the
// articulated bias force of the substep, which the factor pass stores and the first solve consumes.
// Stores reaction impulse j in A_ROD_ANC_IMP + a * 48u for rod_s_react() to scatter -j onto anchor.
fn rod_s_anchor_solve(a: u32, anchor: i32, root_e: vec3f, d_root: array<f32, 6>, p_root: array<f32, 6>) -> array<f32, 6> {
  let kind = body_kind(anchor);
  if (kind != 1u && kind != 2u) { return d_root; }
  var n = 0.0;
  for (var i = 0u; i < ROD_NCLOS; i++) { n += select(0.0, 1.0, statU[RU_CLOS + 4u * i + 3u] == u32(anchor + 1)); }
  for (var i = 0u; i < ROD_NA; i++) { n += select(0.0, 1.0, statU[RU_ANCHOR + 2u * i] == u32(anchor + 1)); }
  n = max(n, 1.0);
  // A_ROD_ANC_IMP per cable: 6 reaction impulse, 6 bias force, 36 articulated inertia of the root.
  // The inertia has its own slot because prepare reuses A_ROD_ACC as contact scratch.
  let ao = A_ROD_ANC_IMP + a * 48u;
  // Invert the root inertia -> K_cable (6x6) via Gauss-Jordan.
  let ib = ao + 12u;
  var I_mat: array<f32, 36>;
  var K_cab: array<f32, 36>;
  for (var r = 0u; r < 6u; r++) {
    for (var c = 0u; c < 6u; c++) {
      I_mat[r * 6u + c] = art[ib + r * 6u + c] + select(0.0, 1.0e-12, r == c);
      K_cab[r * 6u + c] = select(0.0, 1.0, r == c);
    }
  }
  for (var p = 0u; p < 6u; p++) {
    let diag = I_mat[p * 6u + p];
    if (abs(diag) <= 1.0e-18) { continue; }
    let inv = 1.0 / diag;
    for (var c = 0u; c < 6u; c++) { I_mat[p * 6u + c] *= inv; K_cab[p * 6u + c] *= inv; }
    for (var r = 0u; r < 6u; r++) {
      if (r == p) { continue; }
      let f = I_mat[r * 6u + p];
      if (f == 0.0) { continue; }
      for (var c = 0u; c < 6u; c++) { I_mat[r * 6u + c] -= f * I_mat[p * 6u + c]; K_cab[r * 6u + c] -= f * K_cab[p * 6u + c]; }
    }
  }
  // Anchor response W_a = J W J^T at root_child COM (shifted by root_e = com_root - com_anchor).
  var W_a: array<f32, 36>;
  var K_mat: array<f32, 36>;
  for (var e = 0u; e < 6u; e++) {
    var f = vec3f(0.0); var t = vec3f(0.0);
    if (e < 3u) { f[e] = 1.0; } else { t[e - 3u] = 1.0; }
    let v = rod_s_anchor_response(anchor, f, t + cross(root_e, f));
    let l = v[0] + cross(v[1], root_e);
    for (var i = 0u; i < 3u; i++) {
      W_a[i * 6u + e] = l[i];
      W_a[(i + 3u) * 6u + e] = v[1][i];
      K_mat[i * 6u + e] = K_cab[i * 6u + e] + n * l[i] + select(0.0, 1.0e-6, i == e);
      K_mat[(i + 3u) * 6u + e] = K_cab[(i + 3u) * 6u + e] + n * v[1][i] + select(0.0, 1.0e-6, (i + 3u) == e);
    }
  }
  var j_hold: array<f32, 6>;
  for (var r = 0u; r < 6u; r++) { j_hold[r] = p_root[r] + P.dt * art[ao + 6u + r]; art[ao + 6u + r] = 0.0; }
  var rhs: array<f32, 6>;
  for (var r = 0u; r < 6u; r++) {
    var kv = 0.0;
    for (var c = 0u; c < 6u; c++) { kv += K_cab[r * 6u + c] * j_hold[c]; }
    rhs[r] = d_root[r] + kv;
  }
  let j_imp = rod_s_solve6_mat(K_mat, rhs);
  for (var r = 0u; r < 6u; r++) { art[ao + r] = j_imp[r]; }
  var d_act: array<f32, 6>;
  for (var r = 0u; r < 6u; r++) {
    var wj = 0.0;
    for (var c = 0u; c < 6u; c++) { wj += W_a[r * 6u + c] * j_imp[c]; }
    d_act[r] = d_root[r] - n * wj;
  }
  return d_act;
}
// Equal and opposite impulses on the anchors, gathered by one lane because clamps/anchors may share an anchor.
// Each clamp and each root anchor owns one slot. Links accumulate into imp and update with their articulation.
fn rod_s_react() {
  for (var c = 0u; c < ROD_NCLOS; c++) {
    let cu = RU_CLOS + 4u * c;
    let anchor = i32(statU[cu + 3u]) - 1;
    if (anchor < 0) { continue; }
    let kind = body_kind(anchor);
    if (kind != 1u && kind != 2u) { continue; }
    let o = A_ROD_CLOS + 16u * c;
    let f = -ld3(o);
    let b = statU[RU_SB + statU[cu + 1u]];
    let t = cross(poses[P_BODY + 2u * b].xyz - poses[P_BODY + 2u * u32(anchor)].xyz, f) - ld3(o + 3u);
    let k = 2u * u32(anchor);
    if (kind == 2u) {
      imp[k] += vec4f(f, 0.0);
      imp[k + 1u] += vec4f(t, 0.0);
    } else {
      let dv = rod_s_anchor_response(anchor, f, t);
      tw[k] += vec4f(dv[0], 0.0);
      tw[k + 1u] += vec4f(dv[1], 0.0);
    }
    st3(o, vec3f(0.0)); st3(o + 3u, vec3f(0.0));
  }
  for (var a = 0u; a < ROD_NA; a++) {
    let anchor = i32(statU[RU_ANCHOR + 2u * a]) - 1;
    if (anchor < 0) { continue; }
    let kind = body_kind(anchor);
    if (kind != 1u && kind != 2u) { continue; }
    let o = A_ROD_ANC_IMP + 48u * a;
    let f = -ld3(o);
    let tr = -ld3(o + 3u);
    if (all(f == vec3f(0.0)) && all(tr == vec3f(0.0))) { continue; }
    let j_start = statU[RU_ART + a * 4u];
    let root_rec = A_ROD_REC + j_start * 148u;
    let root_e = vec3f(art[root_rec + 144u], art[root_rec + 145u], art[root_rec + 146u]);
    let t = cross(root_e, f) + tr;
    let k = 2u * u32(anchor);
    if (kind == 2u) {
      imp[k] += vec4f(f, 0.0);
      imp[k + 1u] += vec4f(t, 0.0);
    } else {
      let dv = rod_s_anchor_response(anchor, f, t);
      tw[k] += vec4f(dv[0], 0.0);
      tw[k + 1u] += vec4f(dv[1], 0.0);
    }
    st3(o, vec3f(0.0)); st3(o + 3u, vec3f(0.0));
  }
}
`
    : '';
  const clampSolverWGSL =
    reactionWGSL +
    (hasClosures
      ? /* wgsl */ `
var<workgroup> wCabClampL: array<f32, ${Math.max(C?.ROD_NCLOS ?? 1, 1) * 21}>;

fn rod_s_solve6_from_resp(c_idx: u32, resp_base: u32, reg: f32, rhs: array<f32, 6>) -> array<f32, 6> {
  // Cached 21-float Cholesky solve of SPD (R_b + reg * I) * x = rhs (factored once per substep!).
  let lb = c_idx * 21u;
  if (wCabClampL[lb] == 0.0) {
    for (var i = 0u; i < 6u; i = i + 1u) {
      let row_i = lb + i * (i + 1u) / 2u;
      for (var j = 0u; j <= i; j = j + 1u) {
        let row_j = lb + j * (j + 1u) / 2u;
        var s = art[resp_base + i * 6u + j];
        if (i == j) { s += reg; }
        for (var k = 0u; k < j; k = k + 1u) {
          s -= wCabClampL[row_i + k] * wCabClampL[row_j + k];
        }
        if (i == j) {
          wCabClampL[row_i + j] = sqrt(max(s, 1.0e-18));
        } else {
          wCabClampL[row_i + j] = s / wCabClampL[row_j + j];
        }
      }
    }
  }
  var y: array<f32, 6>;
  for (var i = 0u; i < 6u; i = i + 1u) {
    let row_i = lb + i * (i + 1u) / 2u;
    var s = rhs[i];
    for (var k = 0u; k < i; k = k + 1u) { s -= wCabClampL[row_i + k] * y[k]; }
    y[i] = s / wCabClampL[row_i + i];
  }
  var x: array<f32, 6>;
  for (var ii = 6u; ii > 0u; ii = ii - 1u) {
    let i = ii - 1u;
    var s = y[i];
    for (var k = i + 1u; k < 6u; k = k + 1u) {
      let row_k = lb + k * (k + 1u) / 2u;
      s -= wCabClampL[row_k + i] * x[k];
    }
    x[i] = s / wCabClampL[lb + i * (i + 1u) / 2u + i];
  }
  return x;
}

fn rod_s_solve3_from_resp(c_idx: u32, resp_base: u32, reg: f32, rhs: vec3f) -> vec3f {
  // Cached 6-float 3x3 Cholesky solve of SPD (R_lin + reg * I) * x = rhs (for 3-DOF swivel clamps).
  let lb = c_idx * 21u;
  if (wCabClampL[lb] == 0.0) {
    let l00 = sqrt(max(art[resp_base + 0u] + reg, 1.0e-18));
    let l10 = art[resp_base + 6u] / l00;
    let l11 = sqrt(max(art[resp_base + 7u] + reg - l10 * l10, 1.0e-18));
    let l20 = art[resp_base + 12u] / l00;
    let l21 = (art[resp_base + 13u] - l20 * l10) / l11;
    let l22 = sqrt(max(art[resp_base + 14u] + reg - l20 * l20 - l21 * l21, 1.0e-18));
    wCabClampL[lb + 0u] = l00;
    wCabClampL[lb + 1u] = l10;
    wCabClampL[lb + 2u] = l11;
    wCabClampL[lb + 3u] = l20;
    wCabClampL[lb + 4u] = l21;
    wCabClampL[lb + 5u] = l22;
  }
  let l00 = wCabClampL[lb + 0u];
  let l10 = wCabClampL[lb + 1u];
  let l11 = wCabClampL[lb + 2u];
  let l20 = wCabClampL[lb + 3u];
  let l21 = wCabClampL[lb + 4u];
  let l22 = wCabClampL[lb + 5u];
  let y0 = rhs.x / l00;
  let y1 = (rhs.y - l10 * y0) / l11;
  let y2 = (rhs.z - l20 * y0 - l21 * y1) / l22;
  let x2 = y2 / l22;
  let x1 = (y1 - l21 * x2) / l11;
  let x0 = (y0 - l10 * x1 - l20 * x2) / l00;
  return vec3f(x0, x1, x2);
}

// Clamp matrix: the cable's response plus the anchor's at the clamp point. Clamps/anchors that share an anchor are
// solved in parallel, so each sees the anchor's response times their number (mass splitting).
${
  C.ROD_REACTION
    ? `
fn rod_s_clamp_matrix(c: u32, resp_base: u32, anchor: i32, r: vec3f) -> u32 {
  let m = A_ROD_CLOS_K + c * 36u;
  if (wCabClampL[c * 21u] != 0.0) { return m; }
  var n = 0.0;
  for (var i = 0u; i < ROD_NCLOS; i++) { n += select(0.0, 1.0, statU[RU_CLOS + 4u * i + 3u] == u32(anchor + 1)); }
  for (var i = 0u; i < ROD_NA; i++) { n += select(0.0, 1.0, statU[RU_ANCHOR + 2u * i] == u32(anchor + 1)); }
  for (var e = 0u; e < 6u; e++) {
    var f = vec3f(0.0); var t = vec3f(0.0);
    if (e < 3u) { f[e] = 1.0; } else { t[e - 3u] = 1.0; }
    let v = rod_s_anchor_response(anchor, f, t + cross(r, f));
    let l = v[0] + cross(v[1], r);
    for (var i = 0u; i < 3u; i++) {
      art[m + i * 6u + e] = art[resp_base + i * 6u + e] + n * l[i];
      art[m + (i + 3u) * 6u + e] = art[resp_base + (i + 3u) * 6u + e] + n * v[1][i];
    }
  }
  return m;
}
`
    : ''
}
fn rod_s_apply_world_clamps(a: u32, tw_state: vec2f) -> bool {
  var hit = false;
  for (var c = 0u; c < ROD_NCLOS; c = c + 1u) {
    let cu = RU_CLOS + c * 4u;
    let ckind = statU[cu + 2u];
    if (statU[cu] != a || (ckind != 0u && ckind != 2u)) { continue; }
    let b = statU[cu + 1u];
    let csb = statU[RU_SB + b];
    let cf = RF_CLOS + c * 3u;
    let tp4 = statF[cf];
    var tp = tp4.xyz;
    let comp = tp4.w;
    var tq = statF[cf + 1u];
    let ax4 = statF[cf + 2u];
    let t_ax = ax4.xyz;
    let t_sgn = ax4.w;
    let anchor_p1 = statU[cu + 3u];
    var v_tgt = vec3f(0.0);
    var w_tgt = vec3f(0.0);
    if (anchor_p1 > 0u) {
      let asb = anchor_p1 - 1u;
      let a_com_w = poses[P_BODY + asb * 2u].xyz;
      let a_q = poses[P_BODY + asb * 2u + 1u];
      let a_com = statF[SF_BODY + asb * 8u + 1u].xyz;
      let a_origin = a_com_w - qrot(a_q, a_com);
      tp = a_origin + qrot(a_q, tp4.xyz);
      tq = normalize(qmul(a_q, tq));
      let a_v = tw[asb * 2u].xyz;
      let a_w = tw[asb * 2u + 1u].xyz;
      v_tgt = a_v + cross(a_w, tp - a_com_w);
      w_tgt = a_w;
    } else if (abs(t_sgn) > 0.0 && CTRL_KIND == 3u) {
      tq = normalize(qmul(qaxis(t_ax, t_sgn * tw_state.x), tq));
      w_tgt = t_ax * (t_sgn * tw_state.y);
    }
    let cur_p = poses[P_BODY + csb * 2u].xyz;
    let cur_q = poses[P_BODY + csb * 2u + 1u];
    let ep = tp - cur_p;
    let inv_dt = 1.0 / max(P.dt, 1.0e-6);
    var ep_rate = ep * inv_dt;
    let ep_len = length(ep_rate);
    if (ep_len > 40.0) { ep_rate *= 40.0 / ep_len; }
    let dv = (v_tgt + P.beta * ep_rate) - tw[csb * 2u].xyz;
    let reg = comp / (P.dt * P.dt) + 1.0e-6;
${
  C.ROD_REACTION
    ? `    var resp = A_ROD_RESP + b * 36u;
    if (anchor_p1 > 0u) {
      resp = rod_s_clamp_matrix(c, resp, i32(anchor_p1) - 1, tp - poses[P_BODY + (anchor_p1 - 1u) * 2u].xyz);
    }`
    : '    let resp = A_ROD_RESP + b * 36u;'
}
    if (ckind == 2u) {
      let d_imp3 = rod_s_solve3_from_resp(c, resp, reg, dv);
      imp[csb * 2u] += vec4f(d_imp3, 0.0);
${C.ROD_REACTION ? '      st3(A_ROD_CLOS + 16u * c, d_imp3);' : ''}
    } else {
      var dq = qmul(tq, qconj(cur_q));
      if (dq.w < 0.0) { dq = -dq; }
      let er = 2.0 * dq.xyz;
      var er_rate = er * inv_dt;
      let er_len = length(er_rate);
      if (er_len > 40.0) { er_rate *= 40.0 / er_len; }
      let dw = (w_tgt + P.beta * er_rate) - tw[csb * 2u + 1u].xyz;
      let d_imp = rod_s_solve6_from_resp(
        c,
        resp,
        reg,
        array<f32, 6>(dv.x, dv.y, dv.z, dw.x, dw.y, dw.z)
      );
      imp[csb * 2u] += vec4f(d_imp[0], d_imp[1], d_imp[2], 0.0);
      imp[csb * 2u + 1u] += vec4f(d_imp[3], d_imp[4], d_imp[5], 0.0);
${C.ROD_REACTION ? '      st3(A_ROD_CLOS + 16u * c, vec3f(d_imp[0], d_imp[1], d_imp[2])); st3(A_ROD_CLOS + 16u * c + 3u, vec3f(d_imp[3], d_imp[4], d_imp[5]));' : ''}
    }
    hit = true;
  }
  return hit;
}
`
      : '');

  if (allSpatial) {
    const useChunk = (C?.ROD_CHUNK_ON ?? 0) === 1 && (C?.ROD_NCHUNK ?? 0) > 0;
    const allChunked = useChunk && (C?.ROD_ALL_CHUNKED ?? 0) === 1;
    const nChunk = Math.max(C?.ROD_NCHUNK ?? 1, 1);
    const nArt = Math.max(C?.ROD_NA ?? 1, 1);
    return (
      defs +
      /* wgsl */ `
struct RodSV6 { l: vec3f, a: vec3f };
fn rsv_zero() -> RodSV6 { return RodSV6(vec3f(0.0), vec3f(0.0)); }
fn rsv_add(x: RodSV6, y: RodSV6) -> RodSV6 { return RodSV6(x.l + y.l, x.a + y.a); }
fn rsv_ld(off: u32) -> RodSV6 {
  return RodSV6(vec3f(art[off], art[off + 1u], art[off + 2u]), vec3f(art[off + 3u], art[off + 4u], art[off + 5u]));
}
fn rsv_st(off: u32, v: RodSV6) {
  art[off] = v.l.x; art[off + 1u] = v.l.y; art[off + 2u] = v.l.z;
  art[off + 3u] = v.a.x; art[off + 4u] = v.a.y; art[off + 5u] = v.a.z;
}
fn rsv_mul(off: u32, v: RodSV6) -> RodSV6 {
  let lx = v.l.x; let ly = v.l.y; let lz = v.l.z;
  let ax = v.a.x; let ay = v.a.y; let az = v.a.z;
  var o = off;
  let r0 = fma(art[o], lx, fma(art[o + 1u], ly, fma(art[o + 2u], lz, fma(art[o + 3u], ax, fma(art[o + 4u], ay, art[o + 5u] * az))))); o += 6u;
  let r1 = fma(art[o], lx, fma(art[o + 1u], ly, fma(art[o + 2u], lz, fma(art[o + 3u], ax, fma(art[o + 4u], ay, art[o + 5u] * az))))); o += 6u;
  let r2 = fma(art[o], lx, fma(art[o + 1u], ly, fma(art[o + 2u], lz, fma(art[o + 3u], ax, fma(art[o + 4u], ay, art[o + 5u] * az))))); o += 6u;
  let r3 = fma(art[o], lx, fma(art[o + 1u], ly, fma(art[o + 2u], lz, fma(art[o + 3u], ax, fma(art[o + 4u], ay, art[o + 5u] * az))))); o += 6u;
  let r4 = fma(art[o], lx, fma(art[o + 1u], ly, fma(art[o + 2u], lz, fma(art[o + 3u], ax, fma(art[o + 4u], ay, art[o + 5u] * az))))); o += 6u;
  let r5 = fma(art[o], lx, fma(art[o + 1u], ly, fma(art[o + 2u], lz, fma(art[o + 3u], ax, fma(art[o + 4u], ay, art[o + 5u] * az)))));
  return RodSV6(vec3f(r0, r1, r2), vec3f(r3, r4, r5));
}
fn rsv_mulT(off: u32, v: RodSV6) -> RodSV6 {
  var l = vec3f(0.0); var a = vec3f(0.0);
  var o = off;
  var s = v.l.x; l = fma(vec3f(art[o], art[o + 1u], art[o + 2u]), vec3f(s), l); a = fma(vec3f(art[o + 3u], art[o + 4u], art[o + 5u]), vec3f(s), a); o += 6u;
  s = v.l.y; l = fma(vec3f(art[o], art[o + 1u], art[o + 2u]), vec3f(s), l); a = fma(vec3f(art[o + 3u], art[o + 4u], art[o + 5u]), vec3f(s), a); o += 6u;
  s = v.l.z; l = fma(vec3f(art[o], art[o + 1u], art[o + 2u]), vec3f(s), l); a = fma(vec3f(art[o + 3u], art[o + 4u], art[o + 5u]), vec3f(s), a); o += 6u;
  s = v.a.x; l = fma(vec3f(art[o], art[o + 1u], art[o + 2u]), vec3f(s), l); a = fma(vec3f(art[o + 3u], art[o + 4u], art[o + 5u]), vec3f(s), a); o += 6u;
  s = v.a.y; l = fma(vec3f(art[o], art[o + 1u], art[o + 2u]), vec3f(s), l); a = fma(vec3f(art[o + 3u], art[o + 4u], art[o + 5u]), vec3f(s), a); o += 6u;
  s = v.a.z; l = fma(vec3f(art[o], art[o + 1u], art[o + 2u]), vec3f(s), l); a = fma(vec3f(art[o + 3u], art[o + 4u], art[o + 5u]), vec3f(s), a);
  return RodSV6(l, a);
}
fn rsv_load_clear_imp(csb: u32, child: u32, it: u32) -> RodSV6 {
  var f_i = imp[csb * 2u].xyz;
  var t_i = imp[csb * 2u + 1u].xyz;
  imp[csb * 2u] = vec4f(0.0);
  imp[csb * 2u + 1u] = vec4f(0.0);
  if (it == 0u) {
    let ic = A_ROD_IMP + child * 6u;
    let el = vec3f(art[ic], art[ic + 1u], art[ic + 2u]);
    let ea = vec3f(art[ic + 3u], art[ic + 4u], art[ic + 5u]);
    if (any(el != vec3f(0.0)) || any(ea != vec3f(0.0))) {
      f_i += el; t_i += ea;
      art[ic] = 0.0; art[ic + 1u] = 0.0; art[ic + 2u] = 0.0;
      art[ic + 3u] = 0.0; art[ic + 4u] = 0.0; art[ic + 5u] = 0.0;
    }
  }
  return RodSV6(f_i, t_i);
}
fn rod_s_twist_state() -> vec2f {
  if (CTRL_KIND != 3u) { return vec2f(0.0, 0.0); }
  let c = statF[SF_CTRL];
  let t = P.phase + (f32(P.substep) + 0.5) * P.dt;
  let dur = max(c.z - c.y, 1e-6);
  let u = clamp((t - c.y) / dur, 0.0, 1.0);
  let angle = c.x * (u * u * (3.0 - 2.0 * u));
  let rate = select(0.0, c.x * (6.0 * u * (1.0 - u)) / dur, t >= c.y && t <= c.z);
  return vec2f(angle, rate);
}
${clampSolverWGSL}${
        useChunk
          ? /* wgsl */ `
var<workgroup> wCabIn: array<f32, ${nChunk * 6}>;
var<workgroup> wCabOut: array<f32, ${nChunk * 6}>;
var<workgroup> wCabTouch: array<atomic<u32>, ${nArt}>;
var<workgroup> wCabDroot: array<f32, ${nArt * 6}>;
var<workgroup> wCabHasAnc: array<u32, ${nArt}>;

fn wcab_ld_in(cid: u32) -> RodSV6 {
  let o = cid * 6u;
  return RodSV6(vec3f(wCabIn[o], wCabIn[o + 1u], wCabIn[o + 2u]), vec3f(wCabIn[o + 3u], wCabIn[o + 4u], wCabIn[o + 5u]));
}
fn wcab_st_in(cid: u32, v: RodSV6) {
  let o = cid * 6u;
  wCabIn[o] = v.l.x; wCabIn[o + 1u] = v.l.y; wCabIn[o + 2u] = v.l.z;
  wCabIn[o + 3u] = v.a.x; wCabIn[o + 4u] = v.a.y; wCabIn[o + 5u] = v.a.z;
}
fn wcab_ld_out(cid: u32) -> RodSV6 {
  let o = cid * 6u;
  return RodSV6(vec3f(wCabOut[o], wCabOut[o + 1u], wCabOut[o + 2u]), vec3f(wCabOut[o + 3u], wCabOut[o + 4u], wCabOut[o + 5u]));
}
fn wcab_st_out(cid: u32, v: RodSV6) {
  let o = cid * 6u;
  wCabOut[o] = v.l.x; wCabOut[o + 1u] = v.l.y; wCabOut[o + 2u] = v.l.z;
  wCabOut[o + 3u] = v.a.x; wCabOut[o + 4u] = v.a.y; wCabOut[o + 5u] = v.a.z;
}

// Zero-subgroup 1-thread-per-chunk O(N/m) cable ABA propagation (5 barriers total, identical on Chrome & Safari).
fn solve_cables_chunks(tid: u32, it: u32, tw_state: vec2f) {
  if (tid < ROD_NA) {
    atomicStore(&wCabTouch[tid], 0u);
    wCabHasAnc[tid] = 0u;
${hasClosures ? '    if (rod_s_apply_world_clamps(tid, tw_state)) { atomicStore(&wCabTouch[tid], 1u); }\n' : ''}  }
${hasClosures ? '  storageBarrier();\n' : ''}  workgroupBarrier();

  let has_chunk = tid < ROD_NCHUNK;
  var a = 0u;
  var j_lo = 0u;
  var j_hi = 0u;
  var local_idx = 0u;
  var art_chunks = 0u;
  if (has_chunk) {
    let co = RU_CHUNK + tid * 4u;
    a = statU[co];
    j_lo = statU[co + 1u];
    j_hi = statU[co + 2u];
    let cmeta = statU[co + 3u];
    local_idx = cmeta & 0xffffu;
    art_chunks = cmeta >> 16u;

    var local_touched = false;
    if (atomicLoad(&wCabTouch[a]) == 0u) {
      for (var j = j_lo; j <= j_hi; j = j + 1u) {
        let child = statU[RU_JOINT + j * 8u + 3u];
        let csb = statU[RU_SB + child];
        if (any(imp[csb * 2u].xyz != vec3f(0.0)) || any(imp[csb * 2u + 1u].xyz != vec3f(0.0))) {
          local_touched = true;
          break;
        } else if (it == 0u) {
          let ic = A_ROD_IMP + child * 6u;
          let sq = art[ic] * art[ic] + art[ic + 1u] * art[ic + 1u] + art[ic + 2u] * art[ic + 2u]
                 + art[ic + 3u] * art[ic + 3u] + art[ic + 4u] * art[ic + 4u] + art[ic + 5u] * art[ic + 5u];
          if (sq > 1.0e-20) { local_touched = true; break; }
        }
      }
    }
    if (local_idx == 0u) {
      let anchor_sb_p1 = statU[RU_ANCHOR + a * 2u];
      if (anchor_sb_p1 > 0u && statU[RU_JOINT + j_lo * 8u + 5u] == 0u) {
        let asb = anchor_sb_p1 - 1u;
        let root_child = statU[RU_JOINT + j_lo * 8u + 3u];
        let root_rec = A_ROD_REC + j_lo * 148u;
        let root_e = vec3f(art[root_rec + 144u], art[root_rec + 145u], art[root_rec + 146u]);
        let aw = tw[asb * 2u + 1u].xyz;
        let vl = tw[asb * 2u].xyz + cross(aw, root_e);
        let tw_r = rsv_ld(A_ROD_TWIST + root_child * 6u);
        let dl = vl - tw_r.l;
        let da = aw - tw_r.a;
        wCabDroot[a * 6u] = dl.x; wCabDroot[a * 6u + 1u] = dl.y; wCabDroot[a * 6u + 2u] = dl.z;
        wCabDroot[a * 6u + 3u] = da.x; wCabDroot[a * 6u + 4u] = da.y; wCabDroot[a * 6u + 5u] = da.z;
        wCabHasAnc[a] = 1u;
        if (dot(dl, dl) + dot(da, da) > 1.0e-12${C?.ROD_REACTION ? ' || (it == 0u && (body_kind(i32(asb)) == 1u || body_kind(i32(asb)) == 2u))' : ''}) { local_touched = true; }
      }
    }
    if (local_touched) { atomicOr(&wCabTouch[a], 1u); }
  }
  workgroupBarrier();

  // Phase 1: Parallel per-chunk backward local sweep.
  let touched = has_chunk && (atomicLoad(&wCabTouch[a]) != 0u);
  if (touched) {
    if (local_idx == 0u && ROD_SLEEP_ON == 1u && art[A_ROD_SLP + a * 2u + 1u] > 0.5) {
      art[A_ROD_SLP + a * 2u] = 0.0;
      art[A_ROD_SLP + a * 2u + 1u] = 0.0;
      art[A_SLP + (NB + NA + a) * 4u] = 0.0;
      art[A_SLP + (NB + NA + a) * 4u + 1u] = 0.0;
    }
    if (local_idx == 0u) {
      for (var j = j_lo; j <= j_hi; j = j + 1u) {
        let child = statU[RU_JOINT + j * 8u + 3u];
        let csb = statU[RU_SB + child];
        let imp_v = rsv_load_clear_imp(csb, child, it);
        rsv_st(A_ROD_EXTRA + child * 12u, RodSV6(-imp_v.l, -imp_v.a));
      }
    } else {
      let is_last = (local_idx + 1u == art_chunks);
      var p_in = rsv_zero();
      for (var jj = j_hi + 1u; jj > j_lo; jj = jj - 1u) {
        let j = jj - 1u;
        let child = statU[RU_JOINT + j * 8u + 3u];
        let dc = statU[RU_JOINT + j * 8u + 5u];
        let csb = statU[RU_SB + child];
        let rec_base = A_ROD_REC + j * 148u;
        let ex_c = A_ROD_EXTRA + child * 12u;
        let imp_v = rsv_load_clear_imp(csb, child, it);
        let f_v = RodSV6(-imp_v.l, -imp_v.a);
        if (!is_last) { rsv_st(ex_c, f_v); }
        let p_v = rsv_add(f_v, p_in);
        if (is_last && dc > 0u) {
          rsv_st(ex_c + 6u, rsv_mul(rec_base + 36u, p_v));
        }
        p_in = rsv_mul(rec_base, p_v);
      }
      wcab_st_in(tid, p_in);
    }
  }
  workgroupBarrier();

  // Phase 2: 1-thread-per-cable backward boundary scan across m chunks (m ~ 6..13).
  if (tid < ROD_NA && atomicLoad(&wCabTouch[tid]) != 0u) {
    let c0 = statU[RU_CHUNK_ART + tid * 2u];
    let cm = statU[RU_CHUNK_ART + tid * 2u + 1u];
    if (cm >= 2u) {
      var acc = wcab_ld_in(c0 + cm - 1u);
      wcab_st_out(c0 + cm - 2u, acc);
      for (var k = cm - 2u; k > 0u; k = k - 1u) {
        acc = rsv_add(rsv_mul(A_ROD_CHUNK + (c0 + k) * 36u, acc), wcab_ld_in(c0 + k));
        wcab_st_out(c0 + k - 1u, acc);
      }
    }
  }
  workgroupBarrier();

  // Phase 3 (backward finish) + Phase 4 (forward local sweep) fused with 0 intermediate barrier.
  if (touched && (local_idx + 1u < art_chunks)) {
    var p_in = wcab_ld_out(tid);
    var p_root = rsv_zero();
    for (var jj = j_hi + 1u; jj > j_lo; jj = jj - 1u) {
      let j = jj - 1u;
      let child = statU[RU_JOINT + j * 8u + 3u];
      let dc = statU[RU_JOINT + j * 8u + 5u];
      let rec_base = A_ROD_REC + j * 148u;
      let ex_c = A_ROD_EXTRA + child * 12u;
      let p_v = rsv_add(rsv_ld(ex_c), p_in);
      if (dc > 0u) {
        rsv_st(ex_c + 6u, rsv_mul(rec_base + 36u, p_v));
      }
      if (j > j_lo) { p_in = rsv_mul(rec_base, p_v); } else { p_root = p_v; }
    }

    let is_first = (local_idx == 0u);
    let has_anc = is_first && (wCabHasAnc[a] != 0u);
    var d_cur = rsv_zero();
    for (var j = j_lo; j <= j_hi; j = j + 1u) {
      let child = statU[RU_JOINT + j * 8u + 3u];
      let dc = statU[RU_JOINT + j * 8u + 5u];
      let rec_base = A_ROD_REC + j * 148u;
      let ex_c = A_ROD_EXTRA + child * 12u;
      if (is_first && j == j_lo && has_anc) {
        d_cur = RodSV6(
          vec3f(wCabDroot[a * 6u], wCabDroot[a * 6u + 1u], wCabDroot[a * 6u + 2u]),
          vec3f(wCabDroot[a * 6u + 3u], wCabDroot[a * 6u + 4u], wCabDroot[a * 6u + 5u]),
        );
${
  C?.ROD_REACTION
    ? `        let anchor = i32(statU[RU_ANCHOR + a * 2u]) - 1;
        if (anchor >= 0) {
          let root_e = vec3f(art[rec_base + 144u], art[rec_base + 145u], art[rec_base + 146u]);
          let j_h = array<f32, 6>(p_root.l.x, p_root.l.y, p_root.l.z, p_root.a.x, p_root.a.y, p_root.a.z);
          let d_a = rod_s_anchor_solve(a, anchor, root_e, array<f32, 6>(d_cur.l.x, d_cur.l.y, d_cur.l.z, d_cur.a.x, d_cur.a.y, d_cur.a.z), j_h);
          d_cur = RodSV6(vec3f(d_a[0], d_a[1], d_a[2]), vec3f(d_a[3], d_a[4], d_a[5]));
        }`
    : ''
}
      } else {
        var w_v = rsv_zero();
        if (dc > 0u) { w_v = rsv_ld(ex_c + 6u); }
        if (j > j_lo) {
          d_cur = rsv_add(rsv_mulT(rec_base, d_cur), w_v);
        } else {
          d_cur = w_v;
        }
      }
      if (is_first) {
        let tw_c = A_ROD_TWIST + child * 6u;
        let v_new = rsv_add(rsv_ld(tw_c), d_cur);
        rsv_st(tw_c, v_new);
        let csb = statU[RU_SB + child];
        tw[csb * 2u] = vec4f(v_new.l, 0.0);
        tw[csb * 2u + 1u] = vec4f(v_new.a, 0.0);
      }
    }
    wcab_st_in(tid, d_cur);
  }
  workgroupBarrier();

  // Phase 5: 1-thread-per-cable forward boundary scan across m chunks.
  if (tid < ROD_NA && atomicLoad(&wCabTouch[tid]) != 0u) {
    let c0 = statU[RU_CHUNK_ART + tid * 2u];
    let cm = statU[RU_CHUNK_ART + tid * 2u + 1u];
    if (cm >= 2u) {
      var acc = wcab_ld_in(c0);
      wcab_st_out(c0 + 1u, acc);
      for (var k = 1u; k + 1u < cm; k = k + 1u) {
        acc = rsv_add(rsv_mulT(A_ROD_CHUNK + (c0 + k) * 36u, acc), wcab_ld_in(c0 + k));
        wcab_st_out(c0 + k + 1u, acc);
      }
    }
  }
  workgroupBarrier();

  // Phase 6: Parallel per-chunk forward finish for chunks 1 .. art_chunks - 1.
  if (touched && local_idx > 0u) {
    var d_cur = wcab_ld_out(tid);
    for (var j = j_lo; j <= j_hi; j = j + 1u) {
      let child = statU[RU_JOINT + j * 8u + 3u];
      let dc = statU[RU_JOINT + j * 8u + 5u];
      let rec_base = A_ROD_REC + j * 148u;
      let ex_c = A_ROD_EXTRA + child * 12u;
      var w_v = rsv_zero();
      if (dc > 0u) { w_v = rsv_ld(ex_c + 6u); }
      d_cur = rsv_add(rsv_mulT(rec_base, d_cur), w_v);
      let tw_c = A_ROD_TWIST + child * 6u;
      let v_new = rsv_add(rsv_ld(tw_c), d_cur);
      rsv_st(tw_c, v_new);
      let csb = statU[RU_SB + child];
      tw[csb * 2u] = vec4f(v_new.l, 0.0);
      tw[csb * 2u + 1u] = vec4f(v_new.a, 0.0);
    }
  }
}
`
          : ''
      }
fn solve_cables(tid: u32, it: u32) {
  let tw_state = rod_s_twist_state();
${useChunk ? '  solve_cables_chunks(tid, it, tw_state);\n' : ''}${
        allChunked
          ? ''
          : `  for (var a = tid; a < ROD_NA; a += WG) {
${useChunk ? '    if (statU[RU_CHUNK_ART + a * 2u + 1u] >= 2u) { continue; }\n' : ''}    let j_start = statU[RU_ART + a * 4u];
    let j_end = statU[RU_ART + a * 4u + 1u];
    if (j_end <= j_start) { continue; }
    var touched = false;
    var max_j = j_start;
    for (var j = j_start; j < j_end; j = j + 1u) {
      let child = statU[RU_JOINT + j * 8u + 3u];
      let csb = statU[RU_SB + child];
      if (any(imp[csb * 2u].xyz != vec3f(0.0)) || any(imp[csb * 2u + 1u].xyz != vec3f(0.0))) {
        touched = true; max_j = j;
      } else if (it == 0u) {
        let ic = A_ROD_IMP + child * 6u;
        let sq = art[ic] * art[ic] + art[ic + 1u] * art[ic + 1u] + art[ic + 2u] * art[ic + 2u]
               + art[ic + 3u] * art[ic + 3u] + art[ic + 4u] * art[ic + 4u] + art[ic + 5u] * art[ic + 5u];
        if (sq > 1.0e-20) { touched = true; max_j = j; }
      }
    }
    var has_anc = false;
    var d_root = rsv_zero();
    let anchor_sb_p1 = statU[RU_ANCHOR + a * 2u];
    if (anchor_sb_p1 > 0u && statU[RU_JOINT + j_start * 8u + 5u] == 0u) {
      let asb = anchor_sb_p1 - 1u;
      let root_child = statU[RU_JOINT + j_start * 8u + 3u];
      let root_rec = A_ROD_REC + j_start * 148u;
      let root_e = vec3f(art[root_rec + 144u], art[root_rec + 145u], art[root_rec + 146u]);
      let aw = tw[asb * 2u + 1u].xyz;
      let vl = tw[asb * 2u].xyz + cross(aw, root_e);
      let tw_r = rsv_ld(A_ROD_TWIST + root_child * 6u);
      d_root = RodSV6(vl - tw_r.l, aw - tw_r.a);
      has_anc = true;
      if (dot(d_root.l, d_root.l) + dot(d_root.a, d_root.a) > 1.0e-12${C?.ROD_REACTION ? ' || (it == 0u && (body_kind(i32(asb)) == 1u || body_kind(i32(asb)) == 2u))' : ''}) { touched = true; }
    }
${hasClosures ? '    if (rod_s_apply_world_clamps(a, tw_state)) { touched = true; max_j = j_end - 1u; }\n' : ''}    if (!touched) { continue; }
    if (ROD_SLEEP_ON == 1u && art[A_ROD_SLP + a * 2u + 1u] > 0.5) {
      art[A_ROD_SLP + a * 2u] = 0.0;
      art[A_ROD_SLP + a * 2u + 1u] = 0.0;
      art[A_SLP + (NB + NA + a) * 4u] = 0.0;
      art[A_SLP + (NB + NA + a) * 4u + 1u] = 0.0;
    }
    for (var j = j_start; j <= max_j; j = j + 1u) {
      let child = statU[RU_JOINT + j * 8u + 3u];
      rsv_st(A_ROD_EXTRA + child * 12u, rsv_zero());
    }
    var carry_for: i32 = -1;
    var carry_p = rsv_zero();
    var p_root = rsv_zero();
    for (var jj = max_j + 1u; jj > j_start; jj = jj - 1u) {
      let j = jj - 1u;
      let parent = i32(statU[RU_JOINT + j * 8u + 2u]) - 1;
      let child = statU[RU_JOINT + j * 8u + 3u];
      let dc = statU[RU_JOINT + j * 8u + 5u];
      let csb = statU[RU_SB + child];
      let rec_base = A_ROD_REC + j * 148u;
      let ex_c = A_ROD_EXTRA + child * 12u;
      let imp_v = rsv_load_clear_imp(csb, child, it);
      var p_v = RodSV6(-imp_v.l, -imp_v.a);
      if (carry_for == i32(child)) { p_v = rsv_add(p_v, carry_p); carry_for = -1; }
      p_v = rsv_add(p_v, rsv_ld(ex_c));
      if (dc > 0u) { rsv_st(ex_c + 6u, rsv_mul(rec_base + 36u, p_v)); }
      if (parent >= 0) {
        let p_up = rsv_mul(rec_base, p_v);
        let p_j = i32(statU[RU_JOINT + j * 8u + 1u]) - 1;
        let sub_end = statU[RU_JOINT + j * 8u + 7u];
        let sole = (p_j >= 0) && (j == u32(p_j) + 1u) && (sub_end == statU[RU_JOINT + u32(p_j) * 8u + 7u]);
        if (sole) { carry_for = parent; carry_p = p_up; }
        else { let ep = A_ROD_EXTRA + u32(parent) * 12u; rsv_st(ep, rsv_add(rsv_ld(ep), p_up)); }
      } else {
        p_root = p_v;
      }
    }
${
  C?.ROD_REACTION
    ? `    if (has_anc && anchor_sb_p1 > 0u) {
      let root_rec = A_ROD_REC + j_start * 148u;
      let root_e = vec3f(art[root_rec + 144u], art[root_rec + 145u], art[root_rec + 146u]);
      let j_h = array<f32, 6>(p_root.l.x, p_root.l.y, p_root.l.z, p_root.a.x, p_root.a.y, p_root.a.z);
      let d_a = rod_s_anchor_solve(a, i32(anchor_sb_p1) - 1, root_e, array<f32, 6>(d_root.l.x, d_root.l.y, d_root.l.z, d_root.a.x, d_root.a.y, d_root.a.z), j_h);
      d_root = RodSV6(vec3f(d_a[0], d_a[1], d_a[2]), vec3f(d_a[3], d_a[4], d_a[5]));
    }`
    : ''
}
    var prev_child: i32 = -1;
    var prev_d = rsv_zero();
    for (var j = j_start; j < j_end; j = j + 1u) {
      let parent = i32(statU[RU_JOINT + j * 8u + 2u]) - 1;
      let child = statU[RU_JOINT + j * 8u + 3u];
      let csb = statU[RU_SB + child];
      let dc = statU[RU_JOINT + j * 8u + 5u];
      let sub_end = statU[RU_JOINT + j * 8u + 7u];
      let is_branch = (sub_end > j) && (statU[RU_JOINT + (j + 1u) * 8u + 7u] < sub_end);
      let rec_base = A_ROD_REC + j * 148u;
      let ex_c = A_ROD_EXTRA + child * 12u;
      var d_c = rsv_zero();
      if (parent < 0 && has_anc) {
        d_c = d_root;
      } else {
        var w_v = rsv_zero();
        if (dc > 0u && j <= max_j) { w_v = rsv_ld(ex_c + 6u); }
        if (parent >= 0) {
          var d_par = prev_d;
          if (parent != prev_child) { d_par = rsv_ld(A_ROD_ACC + u32(parent) * 48u + 36u); }
          d_c = rsv_add(rsv_mulT(rec_base, d_par), w_v);
        } else {
          d_c = w_v;
        }
      }
      prev_child = i32(child);
      prev_d = d_c;
      if (is_branch) { rsv_st(A_ROD_ACC + child * 48u + 36u, d_c); }
      let tw_c = A_ROD_TWIST + child * 6u;
      let v_new = rsv_add(rsv_ld(tw_c), d_c);
      rsv_st(tw_c, v_new);
      tw[csb * 2u] = vec4f(v_new.l, 0.0);
      tw[csb * 2u + 1u] = vec4f(v_new.a, 0.0);
    }
  }`
      }
}
`
    );
  }

  const useChunkScan = useSg32 && (C?.ROD_CHUNK_ON ?? 0) === 1 && (C?.ROD_NCHUNK ?? 0) > 0;
  if (useSg32) {
    const chunkDeclWGSL = useChunkScan
      ? /* wgsl */ `
var<workgroup> wCabIn: array<f32, ${(C.ROD_NCHUNK ?? 1) * 6}>;
var<workgroup> wCabOut: array<f32, ${(C.ROD_NCHUNK ?? 1) * 6}>;
var<workgroup> wCabGrp: array<f32, 48>;
var<workgroup> wCabTouch: array<atomic<u32>, ${Math.max(C.ROD_NA ?? 1, 1)}>;
var<workgroup> wCabDroot: array<f32, ${Math.max(C.ROD_NA ?? 1, 1) * 6}>;
var<workgroup> wCabHasAnc: array<u32, ${Math.max(C.ROD_NA ?? 1, 1)}>;
`
      : '';
    const chunkHelpersWGSL = /* wgsl */ `
fn rod_s_matvec(base: u32, v_r: f32, r: u32, bl: u32) -> f32 {
  let v0 = subgroupShuffle(v_r, bl + 0u); let v1 = subgroupShuffle(v_r, bl + 1u);
  let v2 = subgroupShuffle(v_r, bl + 2u); let v3 = subgroupShuffle(v_r, bl + 3u);
  let v4 = subgroupShuffle(v_r, bl + 4u); let v5 = subgroupShuffle(v_r, bl + 5u);
  let co = base + r * 6u;
  return fma(art[co + 0u], v0, fma(art[co + 1u], v1, fma(art[co + 2u], v2,
         fma(art[co + 3u], v3, fma(art[co + 4u], v4, art[co + 5u] * v5)))));
}

fn rod_s_matvec_BT(base: u32, d_r: f32, r: u32, bl: u32) -> f32 {
  let d0 = subgroupShuffle(d_r, bl + 0u); let d1 = subgroupShuffle(d_r, bl + 1u);
  let d2 = subgroupShuffle(d_r, bl + 2u); let d3 = subgroupShuffle(d_r, bl + 3u);
  let d4 = subgroupShuffle(d_r, bl + 4u); let d5 = subgroupShuffle(d_r, bl + 5u);
  return fma(art[base + 0u + r], d0, fma(art[base + 6u + r], d1, fma(art[base + 12u + r], d2,
         fma(art[base + 18u + r], d3, fma(art[base + 24u + r], d4, art[base + 30u + r] * d5)))));
}

fn rod_s_shift_twist(v_r: f32, e: vec3f, r: u32, bl: u32) -> f32 {
  let ia = select(select(3u, 5u, r == 1u), 4u, r == 0u);
  let ib = select(select(4u, 3u, r == 1u), 5u, r == 0u);
  let ca = select(0.0, select(select(e.y, e.x, r == 1u), e.z, r == 0u), r < 3u);
  let cb = select(0.0, select(select(-e.x, -e.z, r == 1u), -e.y, r == 0u), r < 3u);
  return fma(cb, subgroupShuffle(v_r, bl + ib), fma(ca, subgroupShuffle(v_r, bl + ia), v_r));
}

fn rod_s_apply_S(rec_base: u32, dc: u32, dq_r: f32, r: u32, bl: u32) -> f32 {
  if (dc == 6u) {
    let half = select(0u, 3u, r >= 3u);
    let so = rec_base + 72u + r * 6u + half;
    let q0 = subgroupShuffle(dq_r, bl + half + 0u);
    let q1 = subgroupShuffle(dq_r, bl + half + 1u);
    let q2 = subgroupShuffle(dq_r, bl + half + 2u);
    return fma(art[so + 0u], q0, fma(art[so + 1u], q1, art[so + 2u] * q2));
  } else if (dc == 3u) {
    let so = rec_base + 72u + r * 6u;
    let q0 = subgroupShuffle(dq_r, bl + 0u);
    let q1 = subgroupShuffle(dq_r, bl + 1u);
    let q2 = subgroupShuffle(dq_r, bl + 2u);
    return fma(art[so + 0u], q0, fma(art[so + 1u], q1, art[so + 2u] * q2));
  } else if (dc == 1u) {
    return art[rec_base + 72u + r * 6u] * subgroupShuffle(dq_r, bl);
  }
  return 0.0;
}

fn rod_s_load_clear_imp(csb: u32, child: u32, it: u32, r: u32, bl: u32) -> f32 {
  var f_i = vec3f(0.0);
  var t_i = vec3f(0.0);
  if (r == 0u) {
    f_i = imp[csb * 2u].xyz;
    t_i = imp[csb * 2u + 1u].xyz;
    imp[csb * 2u] = vec4f(0.0);
    imp[csb * 2u + 1u] = vec4f(0.0);
  }
  let sf0 = subgroupShuffle(f_i.x, bl);
  let sf1 = subgroupShuffle(f_i.y, bl);
  let sf2 = subgroupShuffle(f_i.z, bl);
  let st0 = subgroupShuffle(t_i.x, bl);
  let st1 = subgroupShuffle(t_i.y, bl);
  let st2 = subgroupShuffle(t_i.z, bl);
  let lv = select(select(sf2, sf1, r == 1u), sf0, r == 0u);
  let hv = select(select(st2, st1, r == 4u), st0, r == 3u);
  var imp_r = select(hv, lv, r < 3u);
  if (it == 0u) {
    let imp_c = A_ROD_IMP + child * 6u;
    let ext_v = art[imp_c + r];
    if (ext_v != 0.0) {
      imp_r += ext_v;
      art[imp_c + r] = 0.0;
    }
  }
  return imp_r;
}
`;
    const chunkSolveWGSL = useChunkScan
      ? /* wgsl */ `
fn solve_cables_chunks(tid: u32, it: u32, tw_state: vec2f) {
  if (tid < ROD_NA) {
    atomicStore(&wCabTouch[tid], 0u);
    wCabHasAnc[tid] = 0u;
  }
  workgroupBarrier();

  let sg_idx = tid >> 5u;
  let sg_lane = tid & 31u;
  let slot = sg_lane / 6u;
  let r = sg_lane - slot * 6u;
  let bl = slot * 6u;
  let slot_mask = 0x3Fu << bl;
  let cid = sg_idx * 5u + slot;
  let has_chunk = (slot < 5u) && (cid < ROD_NCHUNK);

  var a = 0u;
  var j_lo = 0u;
  var j_hi = 0u;
  var local_idx = 0u;
  var art_chunks = 0u;
  if (has_chunk) {
    let co = RU_CHUNK + cid * 4u;
    a = statU[co];
    j_lo = statU[co + 1u];
    j_hi = statU[co + 2u];
    let cmeta = statU[co + 3u];
    local_idx = cmeta & 0xffffu;
    art_chunks = cmeta >> 16u;

    // Parallel per-chunk touch check (only 4-10 joints per chunk).
    var local_touched = false;
    for (var j = j_lo + r; j <= j_hi; j += 6u) {
      let child = statU[RU_JOINT + j * 8u + 3u];
      let csb = statU[RU_SB + child];
      if (any(imp[csb * 2u].xyz != vec3f(0.0)) || any(imp[csb * 2u + 1u].xyz != vec3f(0.0))) {
        local_touched = true;
      } else if (it == 0u) {
        let imp_c = A_ROD_IMP + child * 6u;
        let sq = art[imp_c] * art[imp_c] + art[imp_c + 1u] * art[imp_c + 1u] + art[imp_c + 2u] * art[imp_c + 2u]
               + art[imp_c + 3u] * art[imp_c + 3u] + art[imp_c + 4u] * art[imp_c + 4u] + art[imp_c + 5u] * art[imp_c + 5u];
        if (sq > 1.0e-20) { local_touched = true; }
      }
    }
    if ((subgroupBallot(local_touched).x & slot_mask) != 0u && r == 0u) {
      atomicOr(&wCabTouch[a], 1u);
    }

    if (local_idx == 0u) {
      let anchor_sb_p1 = statU[RU_ANCHOR + a * 2u];
      if (anchor_sb_p1 > 0u) {
        let root_dc = statU[RU_JOINT + j_lo * 8u + 5u];
        if (root_dc == 0u) {
          let asb = anchor_sb_p1 - 1u;
          let root_child = statU[RU_JOINT + j_lo * 8u + 3u];
          let root_rec = A_ROD_REC + j_lo * 148u;
          let root_e = vec3f(art[root_rec + 144u], art[root_rec + 145u], art[root_rec + 146u]);
          let aw_root = tw[asb * 2u + 1u].xyz;
          let vr_lin_root = tw[asb * 2u].xyz + cross(aw_root, root_e);
          let rr3 = select(r, r - 3u, r >= 3u);
          let vv = select(aw_root, vr_lin_root, r < 3u);
          let v_want = select(select(vv.z, vv.y, rr3 == 1u), vv.x, rr3 == 0u);
          let d_root_r = v_want - art[A_ROD_TWIST + root_child * 6u + r];
          wCabDroot[a * 6u + r] = d_root_r;
          if (r == 0u) { wCabHasAnc[a] = 1u; }
          let d2 = d_root_r * d_root_r;
          let dr_sq = subgroupShuffle(d2, bl + 0u) + subgroupShuffle(d2, bl + 1u)
                    + subgroupShuffle(d2, bl + 2u) + subgroupShuffle(d2, bl + 3u)
                    + subgroupShuffle(d2, bl + 4u) + subgroupShuffle(d2, bl + 5u);
          if (dr_sq > 1.0e-12 && r == 0u) {
            atomicOr(&wCabTouch[a], 1u);
          }
        }
      }
${
  hasClosures
    ? `      if (r == 0u && rod_s_apply_world_clamps(a, tw_state)) {
        atomicOr(&wCabTouch[a], 1u);
      }
`
    : ''
}    }
  }
  workgroupBarrier();

  // Phase 1: Parallel per-chunk backward local sweep (chunk 0 only reads/clears imp; last chunk also writes exact w_k).
  let s_cl = min(slot, 4u);
  let touched = has_chunk && (atomicLoad(&wCabTouch[a]) != 0u);
  var y_loc = 0.0;
  if (touched) {
    if (local_idx == 0u && r == 0u && ROD_SLEEP_ON == 1u && art[A_ROD_SLP + a * 2u + 1u] > 0.5) {
      art[A_ROD_SLP + a * 2u] = 0.0;
      art[A_ROD_SLP + a * 2u + 1u] = 0.0;
      art[A_SLP + (NB + NA + a) * 4u] = 0.0;
      art[A_SLP + (NB + NA + a) * 4u + 1u] = 0.0;
    }
    if (local_idx == 0u) {
      for (var j = j_lo; j <= j_hi; j = j + 1u) {
        let child = statU[RU_JOINT + j * 8u + 3u];
        let csb = statU[RU_SB + child];
        let imp_r = rod_s_load_clear_imp(csb, child, it, r, bl);
        art[A_ROD_EXTRA + child * 12u + r] = -imp_r;
      }
    } else {
      let is_last = (local_idx + 1u == art_chunks);
      var p_in = 0.0;
      for (var jj = j_hi + 1u; jj > j_lo; jj = jj - 1u) {
        let j = jj - 1u;
        let child = statU[RU_JOINT + j * 8u + 3u];
        let dc = statU[RU_JOINT + j * 8u + 5u];
        let csb = statU[RU_SB + child];
        let rec_base = A_ROD_REC + j * 148u;
        let ex_c = A_ROD_EXTRA + child * 12u;
        let f_r = -rod_s_load_clear_imp(csb, child, it, r, bl);
        if (!is_last) { art[ex_c + r] = f_r; }
        let p_r = f_r + p_in;
        let p0 = subgroupShuffle(p_r, bl + 0u);
        let p1 = subgroupShuffle(p_r, bl + 1u);
        let p2 = subgroupShuffle(p_r, bl + 2u);
        let p3 = subgroupShuffle(p_r, bl + 3u);
        let p4 = subgroupShuffle(p_r, bl + 4u);
        let p5 = subgroupShuffle(p_r, bl + 5u);
        if (is_last && r < dc) {
          let wo = rec_base + 36u + r * 6u;
          art[ex_c + 6u + r] = fma(art[wo + 0u], p0, fma(art[wo + 1u], p1, fma(art[wo + 2u], p2,
                               fma(art[wo + 3u], p3, fma(art[wo + 4u], p4, art[wo + 5u] * p5)))));
        }
        let bo = rec_base + r * 6u;
        p_in = fma(art[bo + 0u], p0, fma(art[bo + 1u], p1, fma(art[bo + 2u], p2,
               fma(art[bo + 3u], p3, fma(art[bo + 4u], p4, art[bo + 5u] * p5)))));
      }
      y_loc = p_in;
    }
  }

${
  (C?.ROD_CHUNK_2LVL ?? 0) === 1
    ? /* wgsl */ `  // Phase 2a: Intra-subgroup 5-chunk backward scan via subgroupShuffle (0 workgroupBarriers!).
  var y_scan = y_loc;
  let y_p1 = subgroupShuffle(y_scan, min(s_cl + 1u, 4u) * 6u + r);
  if (touched && local_idx > 0u && slot < 4u && local_idx + 1u < art_chunks) {
    y_scan += rod_s_matvec(A_ROD_CHUNK + cid * 180u + 0u, y_p1, r, bl);
  }
  let y_p2 = subgroupShuffle(y_scan, min(s_cl + 2u, 4u) * 6u + r);
  if (touched && local_idx > 0u && slot < 3u && local_idx + 2u < art_chunks) {
    y_scan += rod_s_matvec(A_ROD_CHUNK + cid * 180u + 36u, y_p2, r, bl);
  }
  let y_p4 = subgroupShuffle(y_scan, 4u * 6u + r);
  if (touched && local_idx > 0u && slot == 0u && local_idx + 4u < art_chunks) {
    y_scan += rod_s_matvec(A_ROD_CHUNK + (cid + 3u) * 180u + 108u, y_p4, r, bl);
  }
  if (touched && local_idx > 0u) {
    wCabIn[cid * 6u + r] = y_scan;
    if (slot == 0u) { wCabGrp[sg_idx * 6u + r] = y_scan; }
  }
  workgroupBarrier();

  // Phase 2b: Superchunk backward scan in 1 subgroup per cable (0 extra barriers!).
  for (var a_g = sg_idx; a_g < ROD_NA; a_g += 8u) {
    if (atomicLoad(&wCabTouch[a_g]) == 0u) { continue; }
    let m_g = statU[RU_CHUNK_ART + a_g * 2u + 1u];
    if (m_g < 10u) { continue; }
    let c0_g = statU[RU_CHUNK_ART + a_g * 2u];
    let g_cnt = m_g / 5u;
    let sg0_g = c0_g / 5u;
    var gy = select(0.0, wCabGrp[(sg0_g + s_cl) * 6u + r], slot < 5u && slot > 0u && slot < g_cnt);
    let gy_p1 = subgroupShuffle(gy, min(s_cl + 1u, 4u) * 6u + r);
    if (slot < 5u && slot > 0u && slot + 1u < g_cnt) {
      gy += rod_s_matvec(A_ROD_CHUNK + (c0_g + slot * 5u) * 180u + 72u, gy_p1, r, bl);
    }
    let gy_p2 = subgroupShuffle(gy, min(s_cl + 2u, 4u) * 6u + r);
    if (slot < 5u && slot > 0u && slot + 2u < g_cnt) {
      gy += rod_s_matvec(A_ROD_CHUNK + (c0_g + slot * 5u) * 180u + 144u, gy_p2, r, bl);
    }
    if (slot < 5u && slot > 0u && slot < g_cnt) { wCabOut[(sg0_g + slot - 1u) * 6u + r] = gy; }
  }
  workgroupBarrier();

  // Phase 3 (backward finish, fusing superchunk inflow!) + Phase 4 (forward local sweep) with 0 intermediate barrier!
  var d_end = 0.0;
  if (touched && (local_idx + 1u < art_chunks)) {
    var p_in = wCabOut[sg_idx * 6u + r];
    if (slot < 4u) {
      let g_in = p_in;
      p_in = wCabIn[(cid + 1u) * 6u + r];
      if ((local_idx / 5u) + 1u < (art_chunks / 5u)) {
        p_in += rod_s_matvec(A_ROD_CHUNK + (cid + 1u) * 180u + 72u, g_in, r, bl);
      }
    }`
    : (() => {
        const levels = C?.ROD_CHUNK_LEVELS ?? 0;
        let code = `  if (touched && local_idx > 0u) { wCabIn[cid * 6u + r] = y_loc; }\n  workgroupBarrier();\n`;
        code += `  var y_scan = 0.0;\n  if (touched && local_idx > 0u) { y_scan = wCabIn[cid * 6u + r]; }\n`;
        for (let s = 0; s < levels; s++) {
          const d = 1 << s;
          const src = s % 2 === 0 ? 'wCabIn' : 'wCabOut';
          const dst = s % 2 === 0 ? 'wCabOut' : 'wCabIn';
          code += `  if (touched && local_idx > 0u && local_idx + ${d}u < art_chunks) {\n`;
          code += `    let y_rhs = ${src}[(cid + ${d}u) * 6u + r];\n`;
          code += `    y_scan += rod_s_matvec(A_ROD_CHUNK + cid * 180u + ${s * 36}u, y_rhs, r, bl);\n`;
          code += `  }\n`;
          code += `  if (touched && local_idx > 0u) { ${dst}[cid * 6u + r] = y_scan; }\n`;
          code += `  workgroupBarrier();\n`;
        }
        code += `  // Phase 3 (backward finish) + Phase 4 (forward local sweep) fused with zero intermediate barrier!\n  var d_end = 0.0;\n  if (touched && (local_idx + 1u < art_chunks)) {\n    var p_in = ${levels % 2 === 0 ? 'wCabIn' : 'wCabOut'}[(cid + 1u) * 6u + r];`;
        return code;
      })()
}
    for (var jj = j_hi + 1u; jj > j_lo; jj = jj - 1u) {
      let j = jj - 1u;
      let child = statU[RU_JOINT + j * 8u + 3u];
      let dc = statU[RU_JOINT + j * 8u + 5u];
      let rec_base = A_ROD_REC + j * 148u;
      let ex_c = A_ROD_EXTRA + child * 12u;
      let p_r = art[ex_c + r] + p_in;
      let p0 = subgroupShuffle(p_r, bl + 0u);
      let p1 = subgroupShuffle(p_r, bl + 1u);
      let p2 = subgroupShuffle(p_r, bl + 2u);
      let p3 = subgroupShuffle(p_r, bl + 3u);
      let p4 = subgroupShuffle(p_r, bl + 4u);
      let p5 = subgroupShuffle(p_r, bl + 5u);
      if (r < dc) {
        let wo = rec_base + 36u + r * 6u;
        art[ex_c + 6u + r] = fma(art[wo + 0u], p0, fma(art[wo + 1u], p1, fma(art[wo + 2u], p2,
                             fma(art[wo + 3u], p3, fma(art[wo + 4u], p4, art[wo + 5u] * p5)))));
      }
      if (j > j_lo) {
        let bo = rec_base + r * 6u;
        p_in = fma(art[bo + 0u], p0, fma(art[bo + 1u], p1, fma(art[bo + 2u], p2,
               fma(art[bo + 3u], p3, fma(art[bo + 4u], p4, art[bo + 5u] * p5)))));
      }
    }

    // Phase 4: forward local twist-delta sweep (chunk 0 already has exact d_0 and finishes here!).
    let is_first = (local_idx == 0u);
    let has_anc = is_first && (wCabHasAnc[a] != 0u);
    var d_cur = 0.0;
    for (var j = j_lo; j <= j_hi; j = j + 1u) {
      let child = statU[RU_JOINT + j * 8u + 3u];
      let ds = statU[RU_JOINT + j * 8u + 4u];
      let dc = statU[RU_JOINT + j * 8u + 5u];
      let rec_base = A_ROD_REC + j * 148u;
      let ex_c = A_ROD_EXTRA + child * 12u;
      if (is_first && j == j_lo && has_anc) {
        d_cur = wCabDroot[a * 6u + r];
      } else {
${
  allSpatial
    ? `        let w_r = select(0.0, art[ex_c + 6u + r], dc > 0u);
        if (j > j_lo) {
          d_cur = rod_s_matvec_BT(rec_base, d_cur, r, bl) + w_r;
        } else {
          d_cur = w_r;
        }`
    : `        var d_par_s = 0.0;
        var q_d_r = 0.0;
        if (j > j_lo) {
          let e_off = vec3f(art[rec_base + 144u], art[rec_base + 145u], art[rec_base + 146u]);
          d_par_s = rod_s_shift_twist(d_cur, e_off, r, bl);
          let d0 = subgroupShuffle(d_cur, bl + 0u); let d1 = subgroupShuffle(d_cur, bl + 1u); let d2 = subgroupShuffle(d_cur, bl + 2u);
          let d3 = subgroupShuffle(d_cur, bl + 3u); let d4 = subgroupShuffle(d_cur, bl + 4u); let d5 = subgroupShuffle(d_cur, bl + 5u);
          if (r < dc) {
            let qo = rec_base + 108u + r * 6u;
            q_d_r = fma(art[qo + 0u], d0, fma(art[qo + 1u], d1, fma(art[qo + 2u], d2,
                    fma(art[qo + 3u], d3, fma(art[qo + 4u], d4, art[qo + 5u] * d5)))));
          }
        }
        var dq_r = 0.0;
        if (r < dc) {
          dq_r = q_d_r + art[ex_c + 6u + r];
          if (is_first) { art[A_ROD_VHAT + ds + r] += dq_r; }
        }
        d_cur = d_par_s + rod_s_apply_S(rec_base, dc, dq_r, r, bl);`
}
      }
      if (is_first) {
        let tw_c = A_ROD_TWIST + child * 6u;
        let v_new = art[tw_c + r] + d_cur;
        art[tw_c + r] = v_new;
        let csb = statU[RU_SB + child];
        let vc0 = subgroupShuffle(v_new, bl + 0u); let vc1 = subgroupShuffle(v_new, bl + 1u); let vc2 = subgroupShuffle(v_new, bl + 2u);
        let vc3 = subgroupShuffle(v_new, bl + 3u); let vc4 = subgroupShuffle(v_new, bl + 4u); let vc5 = subgroupShuffle(v_new, bl + 5u);
        if (r == 0u) {
          tw[csb * 2u] = vec4f(vc0, vc1, vc2, 0.0);
          tw[csb * 2u + 1u] = vec4f(vc3, vc4, vc5, 0.0);
        }
      }
    }
    d_end = d_cur;
  }

${
  (C?.ROD_CHUNK_2LVL ?? 0) === 1
    ? /* wgsl */ `  // Phase 5a: Intra-subgroup 5-chunk forward scan via subgroupShuffle (0 workgroupBarriers!).
  var x_scan = d_end;
  let x_m1 = subgroupShuffle(x_scan, select(0u, s_cl - 1u, s_cl > 0u) * 6u + r);
  if (touched && slot >= 1u && (local_idx + 1u < art_chunks)) {
    x_scan += rod_s_matvec_BT(A_ROD_CHUNK + cid * 180u + 0u, x_m1, r, bl);
  }
  let x_m2 = subgroupShuffle(x_scan, select(0u, s_cl - 2u, s_cl >= 2u) * 6u + r);
  if (touched && slot >= 2u && (local_idx + 1u < art_chunks)) {
    x_scan += rod_s_matvec_BT(A_ROD_CHUNK + (cid - 1u) * 180u + 36u, x_m2, r, bl);
  }
  let x_m4 = subgroupShuffle(x_scan, r);
  if (touched && slot == 4u && (local_idx + 1u < art_chunks)) {
    x_scan += rod_s_matvec_BT(A_ROD_CHUNK + (cid - 3u) * 180u + 72u, x_m4, r, bl);
  }
  if (touched && (local_idx + 1u < art_chunks)) {
    wCabIn[cid * 6u + r] = x_scan;
    if (slot == 4u) { wCabGrp[sg_idx * 6u + r] = x_scan; }
  }
  workgroupBarrier();

  // Phase 5b: Superchunk forward scan in 1 subgroup per cable (0 extra barriers!).
  for (var a_g = sg_idx; a_g < ROD_NA; a_g += 8u) {
    if (atomicLoad(&wCabTouch[a_g]) == 0u) { continue; }
    let m_g = statU[RU_CHUNK_ART + a_g * 2u + 1u];
    if (m_g < 10u) { continue; }
    let c0_g = statU[RU_CHUNK_ART + a_g * 2u];
    let g_cnt = m_g / 5u;
    let sg0_g = c0_g / 5u;
    var gx = select(0.0, wCabGrp[(sg0_g + s_cl) * 6u + r], slot < 5u && slot + 1u < g_cnt);
    let gx_m1 = subgroupShuffle(gx, select(0u, s_cl - 1u, s_cl > 0u) * 6u + r);
    if (slot < 5u && slot >= 1u && slot + 1u < g_cnt) {
      gx += rod_s_matvec_BT(A_ROD_CHUNK + (c0_g + slot * 5u) * 180u + 72u, gx_m1, r, bl);
    }
    let gx_m2 = subgroupShuffle(gx, select(0u, s_cl - 2u, s_cl >= 2u) * 6u + r);
    if (slot < 5u && slot >= 2u && slot + 1u < g_cnt) {
      gx += rod_s_matvec_BT(A_ROD_CHUNK + (c0_g + (slot - 1u) * 5u) * 180u + 144u, gx_m2, r, bl);
    }
    if (slot < 5u && slot + 1u < g_cnt) { wCabOut[(sg0_g + slot + 1u) * 6u + r] = gx; }
  }
  workgroupBarrier();

  // Phase 6: Parallel per-chunk forward finish for chunks 1 .. art_chunks - 1 (fuses superchunk inflow!).
  if (touched && local_idx > 0u) {
    var d_cur = wCabOut[sg_idx * 6u + r];
    if (slot > 0u) {
      let g_in = d_cur;
      d_cur = wCabIn[(cid - 1u) * 6u + r];
      if (local_idx >= 5u) {
        d_cur += rod_s_matvec_BT(A_ROD_CHUNK + (cid - 1u) * 180u + 108u, g_in, r, bl);
      }
    }`
    : (() => {
        const levels = C?.ROD_CHUNK_LEVELS ?? 0;
        let code = `  if (touched && (local_idx + 1u < art_chunks)) { wCabIn[cid * 6u + r] = d_end; }\n  workgroupBarrier();\n`;
        code += `  var x_scan = 0.0;\n  if (touched && (local_idx + 1u < art_chunks)) { x_scan = wCabIn[cid * 6u + r]; }\n`;
        for (let s = 0; s < levels; s++) {
          const d = 1 << s;
          const src = s % 2 === 0 ? 'wCabIn' : 'wCabOut';
          const dst = s % 2 === 0 ? 'wCabOut' : 'wCabIn';
          code += `  if (touched && local_idx >= ${d}u && (local_idx + 1u < art_chunks)) {\n`;
          code += `    let x_lhs = ${src}[(cid - ${d}u) * 6u + r];\n`;
          code += `    x_scan += rod_s_matvec_BT(A_ROD_CHUNK + (cid - ${d - 1}u) * 180u + ${s * 36}u, x_lhs, r, bl);\n`;
          code += `  }\n`;
          code += `  if (touched && (local_idx + 1u < art_chunks)) { ${dst}[cid * 6u + r] = x_scan; }\n`;
          code += `  workgroupBarrier();\n`;
        }
        code += `  // Phase 6: Parallel per-chunk forward finish for chunks 1 .. art_chunks - 1.\n  if (touched && local_idx > 0u) {\n    var d_cur = ${levels % 2 === 0 ? 'wCabIn' : 'wCabOut'}[(cid - 1u) * 6u + r];`;
        return code;
      })()
}
    for (var j = j_lo; j <= j_hi; j = j + 1u) {
      let child = statU[RU_JOINT + j * 8u + 3u];
      let ds = statU[RU_JOINT + j * 8u + 4u];
      let dc = statU[RU_JOINT + j * 8u + 5u];
      let rec_base = A_ROD_REC + j * 148u;
      let ex_c = A_ROD_EXTRA + child * 12u;
${
  allSpatial
    ? `      let w_r = select(0.0, art[ex_c + 6u + r], dc > 0u);
      d_cur = rod_s_matvec_BT(rec_base, d_cur, r, bl) + w_r;`
    : `      let e_off = vec3f(art[rec_base + 144u], art[rec_base + 145u], art[rec_base + 146u]);
      let d_par_s = rod_s_shift_twist(d_cur, e_off, r, bl);
      var q_d_r = 0.0;
      let d0 = subgroupShuffle(d_cur, bl + 0u); let d1 = subgroupShuffle(d_cur, bl + 1u); let d2 = subgroupShuffle(d_cur, bl + 2u);
      let d3 = subgroupShuffle(d_cur, bl + 3u); let d4 = subgroupShuffle(d_cur, bl + 4u); let d5 = subgroupShuffle(d_cur, bl + 5u);
      if (r < dc) {
        let qo = rec_base + 108u + r * 6u;
        q_d_r = fma(art[qo + 0u], d0, fma(art[qo + 1u], d1, fma(art[qo + 2u], d2,
                fma(art[qo + 3u], d3, fma(art[qo + 4u], d4, art[qo + 5u] * d5)))));
      }
      var dq_r = 0.0;
      if (r < dc) {
        dq_r = q_d_r + art[ex_c + 6u + r];
        art[A_ROD_VHAT + ds + r] += dq_r;
      }
      d_cur = d_par_s + rod_s_apply_S(rec_base, dc, dq_r, r, bl);`
}
      let tw_c = A_ROD_TWIST + child * 6u;
      let v_new = art[tw_c + r] + d_cur;
      art[tw_c + r] = v_new;
      let csb = statU[RU_SB + child];
      let vc0 = subgroupShuffle(v_new, bl + 0u); let vc1 = subgroupShuffle(v_new, bl + 1u); let vc2 = subgroupShuffle(v_new, bl + 2u);
      let vc3 = subgroupShuffle(v_new, bl + 3u); let vc4 = subgroupShuffle(v_new, bl + 4u); let vc5 = subgroupShuffle(v_new, bl + 5u);
      if (r == 0u) {
        tw[csb * 2u] = vec4f(vc0, vc1, vc2, 0.0);
        tw[csb * 2u + 1u] = vec4f(vc3, vc4, vc5, 0.0);
      }
    }
  }
}
`
      : '';
    return (
      defs +
      chunkDeclWGSL +
      /* wgsl */ `
fn rod_s_twist_state() -> vec2f {
  if (CTRL_KIND != 3u) { return vec2f(0.0, 0.0); }
  let c = statF[SF_CTRL];
  let t = P.phase + (f32(P.substep) + 0.5) * P.dt;
  let dur = max(c.z - c.y, 1e-6);
  let u = clamp((t - c.y) / dur, 0.0, 1.0);
  let angle = c.x * (u * u * (3.0 - 2.0 * u));
  let rate = select(0.0, c.x * (6.0 * u * (1.0 - u)) / dur, t >= c.y && t <= c.z);
  return vec2f(angle, rate);
}
${clampSolverWGSL}${chunkHelpersWGSL}${chunkSolveWGSL}
// 6-lane subgroup-parallel O(N) cable ABA impulse propagation (parallel chunked scan for long chains +
// zero-barrier tree fallback for branched/short cables).
fn solve_cables(tid: u32, it: u32) {
  let tw_state = rod_s_twist_state();
${useChunkScan ? '  solve_cables_chunks(tid, it, tw_state);\n' : ''}  let sg_idx = tid >> 5u;
  let sg_lane = tid & 31u;
  let slot = sg_lane / 6u;
  if (slot >= 5u) { return; }
  let r = sg_lane - slot * 6u;
  let base_lane = slot * 6u;
  let slot_mask = 0x3Fu << base_lane;

  for (var a = sg_idx * 5u + slot; a < ROD_NA; a += 40u) {
${useChunkScan ? '    if (statU[RU_CHUNK_ART + a * 2u + 1u] >= 2u) { continue; }\n' : ''}    let j_start = statU[RU_ART + a * 4u];
    let j_end = statU[RU_ART + a * 4u + 1u];
    if (j_end <= j_start) { continue; }
    let anchor_sb_p1 = statU[RU_ANCHOR + a * 2u];
    let root_twist_sign = statF[RF_ANCHOR + a * 2u].w;

    // 1. Stride-6 parallel scan of workgroup-SRAM imp[] (and global A_ROD_IMP on it == 0 only).
    var local_touched = false;
    var local_max_j = j_start;
    for (var j = j_start + r; j < j_end; j += 6u) {
      let child = statU[RU_JOINT + j * 8u + 3u];
      let csb = statU[RU_SB + child];
      if (any(imp[csb * 2u].xyz != vec3f(0.0)) || any(imp[csb * 2u + 1u].xyz != vec3f(0.0))) {
        local_touched = true;
        local_max_j = j;
      } else if (it == 0u) {
        let imp_c = A_ROD_IMP + child * 6u;
        var imp_sq = 0.0;
        for (var k = 0u; k < 6u; k = k + 1u) {
          let v = art[imp_c + k];
          imp_sq += v * v;
        }
        if (imp_sq > 1.0e-20) {
          local_touched = true;
          local_max_j = j;
        }
      }
    }
    var touched = (subgroupBallot(local_touched).x & slot_mask) != 0u;
    var max_j = select(j_start, local_max_j, local_touched);
    max_j = max(max_j, subgroupShuffle(max_j, base_lane + ((r + 3u) % 6u)));
    max_j = max(max_j, subgroupShuffle(max_j, base_lane + ((r + 1u) % 6u)));
    max_j = max(max_j, subgroupShuffle(max_j, base_lane + ((r + 2u) % 6u)));

    // 2. Track anchor body velocity changes on fixed-root anchored cables (exact ABA base coupling).
    var d_root_r = 0.0;
    var v_root_want_r = 0.0;
    var has_anchor_root = false;
    var vr_lin_root = vec3f(0.0);
    var aw_root = vec3f(0.0);
    if (anchor_sb_p1 > 0u) {
      let asb = anchor_sb_p1 - 1u;
      let root_child = statU[RU_JOINT + j_start * 8u + 3u];
      let root_dc = statU[RU_JOINT + j_start * 8u + 5u];
      let root_rec = A_ROD_REC + j_start * 148u;
      let root_e = vec3f(art[root_rec + 144u], art[root_rec + 145u], art[root_rec + 146u]);
      let av = tw[asb * 2u].xyz;
      aw_root = tw[asb * 2u + 1u].xyz;
      vr_lin_root = av + cross(aw_root, root_e);
      if (r < 3u) { v_root_want_r = vr_lin_root[r]; } else { v_root_want_r = aw_root[r - 3u]; }
      if (root_dc == 0u) {
        has_anchor_root = true;
        let tw_r = A_ROD_TWIST + root_child * 6u;
        d_root_r = v_root_want_r - art[tw_r + r];
        let d2 = d_root_r * d_root_r;
        let dr_sq = subgroupShuffle(d2, base_lane + 0u) + subgroupShuffle(d2, base_lane + 1u)
                  + subgroupShuffle(d2, base_lane + 2u) + subgroupShuffle(d2, base_lane + 3u)
                  + subgroupShuffle(d2, base_lane + 4u) + subgroupShuffle(d2, base_lane + 5u);
        if (dr_sq > 1.0e-12${C?.ROD_REACTION ? ' || (it == 0u && (body_kind(i32(asb)) == 1u || body_kind(i32(asb)) == 2u))' : ''}) {
          touched = true;
        }
      }
    }
${
  hasClosures
    ? `    var clamp_hit = 0u;
    if (r == 0u && rod_s_apply_world_clamps(a, tw_state)) { clamp_hit = 1u; }
    if (subgroupShuffle(clamp_hit, base_lane) != 0u) {
      touched = true;
      max_j = j_end - 1u;
    }
`
    : ''
}    if (!touched) { continue; }

    // Wake sleeping cable immediately on any contact/clamp/anchor disturbance.
    if (r == 0u && ROD_SLEEP_ON == 1u && art[A_ROD_SLP + a * 2u + 1u] > 0.5) {
      art[A_ROD_SLP + a * 2u] = 0.0;
      art[A_ROD_SLP + a * 2u + 1u] = 0.0;
      art[A_SLP + (NB + NA + a) * 4u] = 0.0;
      art[A_SLP + (NB + NA + a) * 4u + 1u] = 0.0;
    }

    // 3. Leaf-to-root impulse accumulation (pruned safely above max_j; register-forwarded on chains).
    var carry_for: i32 = -1;
    var carry_p = 0.0;
    var p_root_r = 0.0;
    for (var jj = max_j + 1u; jj > j_start; jj = jj - 1u) {
      let j = jj - 1u;
      let parent = i32(statU[RU_JOINT + j * 8u + 2u]) - 1;
      let child = statU[RU_JOINT + j * 8u + 3u];
      let dc = statU[RU_JOINT + j * 8u + 5u];
      let csb = statU[RU_SB + child];
      let rec_base = A_ROD_REC + j * 148u;
      let ex_c = A_ROD_EXTRA + child * 12u;

      // Lane 0 loads & clears imp[csb] (single owner -> zero races across lanes, zero barriers).
      var f_i = vec3f(0.0);
      var t_i = vec3f(0.0);
      if (r == 0u) {
        f_i = imp[csb * 2u].xyz;
        t_i = imp[csb * 2u + 1u].xyz;
        imp[csb * 2u] = vec4f(0.0);
        imp[csb * 2u + 1u] = vec4f(0.0);
      }
      let sf0 = subgroupShuffle(f_i.x, base_lane);
      let sf1 = subgroupShuffle(f_i.y, base_lane);
      let sf2 = subgroupShuffle(f_i.z, base_lane);
      let st0 = subgroupShuffle(t_i.x, base_lane);
      let st1 = subgroupShuffle(t_i.y, base_lane);
      let st2 = subgroupShuffle(t_i.z, base_lane);
      var imp_r = 0.0;
      if (r == 0u) { imp_r = sf0; }
      else if (r == 1u) { imp_r = sf1; }
      else if (r == 2u) { imp_r = sf2; }
      else if (r == 3u) { imp_r = st0; }
      else if (r == 4u) { imp_r = st1; }
      else { imp_r = st2; }

      if (it == 0u) {
        let imp_c = A_ROD_IMP + child * 6u;
        let ext_v = art[imp_c + r];
        if (ext_v != 0.0) {
          imp_r += ext_v;
          art[imp_c + r] = 0.0;
        }
      }

      var p_extra = 0.0;
      if (carry_for == i32(child)) {
        p_extra = carry_p;
        carry_for = -1;
        carry_p = 0.0;
      } else {
        p_extra = art[ex_c + r];
        if (p_extra != 0.0) { art[ex_c + r] = 0.0; }
      }
      let p_r = -imp_r + p_extra;
      if (parent < 0) { p_root_r = p_r; }

      if (dc > 0u || parent >= 0) {
        let p0 = subgroupShuffle(p_r, base_lane + 0u);
        let p1 = subgroupShuffle(p_r, base_lane + 1u);
        let p2 = subgroupShuffle(p_r, base_lane + 2u);
        let p3 = subgroupShuffle(p_r, base_lane + 3u);
        let p4 = subgroupShuffle(p_r, base_lane + 4u);
        let p5 = subgroupShuffle(p_r, base_lane + 5u);

        if (r < dc) {
          let wo = rec_base + 36u + r * 6u;
          let w_r = fma(art[wo + 0u], p0, fma(art[wo + 1u], p1, fma(art[wo + 2u], p2,
                    fma(art[wo + 3u], p3, fma(art[wo + 4u], p4, art[wo + 5u] * p5)))));
          art[ex_c + 6u + r] = w_r;
        }
        if (parent >= 0) {
          let bo = rec_base + r * 6u;
          let bp_r = fma(art[bo + 0u], p0, fma(art[bo + 1u], p1, fma(art[bo + 2u], p2,
                     fma(art[bo + 3u], p3, fma(art[bo + 4u], p4, art[bo + 5u] * p5)))));
          let p_j = i32(statU[RU_JOINT + j * 8u + 1u]) - 1;
          let sub_end = statU[RU_JOINT + j * 8u + 7u];
          let sole_child = (p_j >= 0) && (j == u32(p_j) + 1u) && (sub_end == statU[RU_JOINT + u32(p_j) * 8u + 7u]);
          if (sole_child) {
            carry_for = parent;
            carry_p = bp_r;
          } else {
            art[A_ROD_EXTRA + u32(parent) * 12u + r] += bp_r;
          }
        }
      }
    }
${
  C?.ROD_REACTION
    ? `    if (has_anchor_root && anchor_sb_p1 > 0u) {
      let pr0 = subgroupShuffle(p_root_r, base_lane + 0u); let pr1 = subgroupShuffle(p_root_r, base_lane + 1u);
      let pr2 = subgroupShuffle(p_root_r, base_lane + 2u); let pr3 = subgroupShuffle(p_root_r, base_lane + 3u);
      let pr4 = subgroupShuffle(p_root_r, base_lane + 4u); let pr5 = subgroupShuffle(p_root_r, base_lane + 5u);
      let dr0 = subgroupShuffle(d_root_r, base_lane + 0u); let dr1 = subgroupShuffle(d_root_r, base_lane + 1u);
      let dr2 = subgroupShuffle(d_root_r, base_lane + 2u); let dr3 = subgroupShuffle(d_root_r, base_lane + 3u);
      let dr4 = subgroupShuffle(d_root_r, base_lane + 4u); let dr5 = subgroupShuffle(d_root_r, base_lane + 5u);
      var d_act_arr: array<f32, 6>;
      if (r == 0u) {
        let root_rec = A_ROD_REC + j_start * 148u;
        let root_e = vec3f(art[root_rec + 144u], art[root_rec + 145u], art[root_rec + 146u]);
        let j_h = array<f32, 6>(pr0, pr1, pr2, pr3, pr4, pr5);
        d_act_arr = rod_s_anchor_solve(a, i32(anchor_sb_p1) - 1, root_e, array<f32, 6>(dr0, dr1, dr2, dr3, dr4, dr5), j_h);
      }
      let da0 = subgroupShuffle(d_act_arr[0], base_lane); let da1 = subgroupShuffle(d_act_arr[1], base_lane);
      let da2 = subgroupShuffle(d_act_arr[2], base_lane); let da3 = subgroupShuffle(d_act_arr[3], base_lane);
      let da4 = subgroupShuffle(d_act_arr[4], base_lane); let da5 = subgroupShuffle(d_act_arr[5], base_lane);
      if (r == 0u) { d_root_r = da0; } else if (r == 1u) { d_root_r = da1; } else if (r == 2u) { d_root_r = da2; }
      else if (r == 3u) { d_root_r = da3; } else if (r == 4u) { d_root_r = da4; } else { d_root_r = da5; }
    }`
    : ''
}

    // 4. Root-to-leaf velocity delta propagation: ALL joints j_start .. j_end - 1u.
${
  allSpatial
    ? /* wgsl */ `    var prev_child: i32 = -1;
    var prev_d = 0.0;
    for (var j = j_start; j < j_end; j = j + 1u) {
      let parent = i32(statU[RU_JOINT + j * 8u + 2u]) - 1;
      let child = statU[RU_JOINT + j * 8u + 3u];
      let csb = statU[RU_SB + child];
      let dc = statU[RU_JOINT + j * 8u + 5u];
      let sub_end = statU[RU_JOINT + j * 8u + 7u];
      let is_branch = (sub_end > j) && (statU[RU_JOINT + (j + 1u) * 8u + 7u] < sub_end);
      let rec_base = A_ROD_REC + j * 148u;
      let ex_c = A_ROD_EXTRA + child * 12u;
      let tw_c = A_ROD_TWIST + child * 6u;

      var d_child = 0.0;
      if (parent < 0 && has_anchor_root) {
        d_child = d_root_r;
      } else {
        var d_bt = 0.0;
        if (parent >= 0) {
          var d_par = prev_d;
          if (parent != prev_child) { d_par = art[A_ROD_ACC + u32(parent) * 48u + 36u + r]; }
          d_bt = rod_s_matvec_BT(rec_base, d_par, r, base_lane);
        }
        var w_r = 0.0;
        if (dc > 0u && j <= max_j) { w_r = art[ex_c + 6u + r]; }
        d_child = d_bt + w_r;
      }

      let v_child = art[tw_c + r] + d_child;
      prev_child = i32(child);
      prev_d = d_child;
      if (is_branch) { art[A_ROD_ACC + child * 48u + 36u + r] = d_child; }
      art[tw_c + r] = v_child;

      let vc0 = subgroupShuffle(v_child, base_lane + 0u);
      let vc1 = subgroupShuffle(v_child, base_lane + 1u);
      let vc2 = subgroupShuffle(v_child, base_lane + 2u);
      let vc3 = subgroupShuffle(v_child, base_lane + 3u);
      let vc4 = subgroupShuffle(v_child, base_lane + 4u);
      let vc5 = subgroupShuffle(v_child, base_lane + 5u);
      if (r == 0u) {
        tw[csb * 2u] = vec4f(vc0, vc1, vc2, 0.0);
        tw[csb * 2u + 1u] = vec4f(vc3, vc4, vc5, 0.0);
      }
    }`
    : /* wgsl */ `    // Uses exact identity B^T * d_par + S * w = T_v(e) * d_par + S * (Q * d_par + w)
    // to eliminate B reads completely and read S[r, 0..dc-1] only ONCE!
    var prev_child: i32 = -1;
    var prev_d = 0.0;
    var prev_v = 0.0;
    for (var j = j_start; j < j_end; j = j + 1u) {
      let parent = i32(statU[RU_JOINT + j * 8u + 2u]) - 1;
      let child = statU[RU_JOINT + j * 8u + 3u];
      let csb = statU[RU_SB + child];
      let ds = statU[RU_JOINT + j * 8u + 4u];
      let dc = statU[RU_JOINT + j * 8u + 5u];
      let sub_end = statU[RU_JOINT + j * 8u + 7u];
      let is_branch = (sub_end > j) && (statU[RU_JOINT + (j + 1u) * 8u + 7u] < sub_end);
      let rec_base = A_ROD_REC + j * 148u;
      let e_off = vec3f(art[rec_base + 144u], art[rec_base + 145u], art[rec_base + 146u]);
      let ex_c = A_ROD_EXTRA + child * 12u;
      let tw_c = A_ROD_TWIST + child * 6u;

      if (parent < 0 && has_anchor_root) {
        prev_child = i32(child);
        prev_d = d_root_r;
        // d_root_r, not the anchor's own twist: the solve above may have moved both ends.
        let v_root_r = art[tw_c + r] + d_root_r;
        prev_v = v_root_r;
        if (is_branch) { art[A_ROD_ACC + child * 48u + 36u + r] = d_root_r; }
        art[tw_c + r] = v_root_r;
        let vr0 = subgroupShuffle(v_root_r, base_lane + 0u); let vr1 = subgroupShuffle(v_root_r, base_lane + 1u);
        let vr2 = subgroupShuffle(v_root_r, base_lane + 2u); let vr3 = subgroupShuffle(v_root_r, base_lane + 3u);
        let vr4 = subgroupShuffle(v_root_r, base_lane + 4u); let vr5 = subgroupShuffle(v_root_r, base_lane + 5u);
        if (r == 0u) {
          tw[csb * 2u] = vec4f(vr0, vr1, vr2, 0.0);
          tw[csb * 2u + 1u] = vec4f(vr3, vr4, vr5, 0.0);
        }
        continue;
      }

      var d_par = 0.0;
      var v_par = 0.0;
      if (parent >= 0) {
        if (parent == prev_child) {
          d_par = prev_d;
          v_par = prev_v;
        } else {
          let pb = u32(parent);
          d_par = art[A_ROD_ACC + pb * 48u + 36u + r];
          v_par = art[A_ROD_TWIST + pb * 6u + r];
        }
      } else if (anchor_sb_p1 > 0u) {
        let asb = anchor_sb_p1 - 1u;
        if (r < 3u) { v_par = tw[asb * 2u][r]; } else { v_par = tw[asb * 2u + 1u][r - 3u]; }
      } else if (abs(root_twist_sign) > 0.0 && CTRL_KIND == 3u) {
        if (r >= 3u) {
          let r_q = statF[RF_JOINT + j * 10u + 1u];
          let ax = qrot(r_q, vec3f(0.0, 0.0, 1.0)) * (root_twist_sign * tw_state.y);
          v_par = ax[r - 3u];
        }
      }

      var d_par_s = d_par;
      var q_d_r = 0.0;
      if (parent >= 0) {
        let d0 = subgroupShuffle(d_par, base_lane + 0u);
        let d1 = subgroupShuffle(d_par, base_lane + 1u);
        let d2 = subgroupShuffle(d_par, base_lane + 2u);
        let d3 = subgroupShuffle(d_par, base_lane + 3u);
        let d4 = subgroupShuffle(d_par, base_lane + 4u);
        let d5 = subgroupShuffle(d_par, base_lane + 5u);
        if (r < 3u) {
          d_par_s = d_par + cross(vec3f(d3, d4, d5), e_off)[r];
        }
        if (r < dc) {
          let qo = rec_base + 108u + r * 6u;
          q_d_r = fma(art[qo + 0u], d0, fma(art[qo + 1u], d1, fma(art[qo + 2u], d2,
                  fma(art[qo + 3u], d3, fma(art[qo + 4u], d4, art[qo + 5u] * d5)))));
        }
      }

      let vp3 = subgroupShuffle(v_par, base_lane + 3u);
      let vp4 = subgroupShuffle(v_par, base_lane + 4u);
      let vp5 = subgroupShuffle(v_par, base_lane + 5u);
      var v_par_s = v_par;
      if (r < 3u) {
        v_par_s = v_par + cross(vec3f(vp3, vp4, vp5), e_off)[r];
      }

      var dq_r = 0.0;
      var v_new_r = 0.0;
      if (r < dc) {
        var w_r = 0.0;
        if (j <= max_j) { w_r = art[ex_c + 6u + r]; }
        dq_r = q_d_r + w_r;
        v_new_r = art[A_ROD_VHAT + ds + r] + dq_r;
        art[A_ROD_VHAT + ds + r] = v_new_r;
      }

      var s_dq = 0.0;
      var s_vn = 0.0;
      if (dc == 3u) {
        let dq0 = subgroupShuffle(dq_r, base_lane + 0u);
        let dq1 = subgroupShuffle(dq_r, base_lane + 1u);
        let dq2 = subgroupShuffle(dq_r, base_lane + 2u);
        let vn0 = subgroupShuffle(v_new_r, base_lane + 0u);
        let vn1 = subgroupShuffle(v_new_r, base_lane + 1u);
        let vn2 = subgroupShuffle(v_new_r, base_lane + 2u);
        let so = rec_base + 72u + r * 6u;
        let s0 = art[so + 0u]; let s1 = art[so + 1u]; let s2 = art[so + 2u];
        s_dq = fma(s0, dq0, fma(s1, dq1, s2 * dq2));
        s_vn = fma(s0, vn0, fma(s1, vn1, s2 * vn2));
      } else if (dc == 6u) {
        let dq0 = subgroupShuffle(dq_r, base_lane + 0u);
        let dq1 = subgroupShuffle(dq_r, base_lane + 1u);
        let dq2 = subgroupShuffle(dq_r, base_lane + 2u);
        let dq3 = subgroupShuffle(dq_r, base_lane + 3u);
        let dq4 = subgroupShuffle(dq_r, base_lane + 4u);
        let dq5 = subgroupShuffle(dq_r, base_lane + 5u);
        let vn0 = subgroupShuffle(v_new_r, base_lane + 0u);
        let vn1 = subgroupShuffle(v_new_r, base_lane + 1u);
        let vn2 = subgroupShuffle(v_new_r, base_lane + 2u);
        let vn3 = subgroupShuffle(v_new_r, base_lane + 3u);
        let vn4 = subgroupShuffle(v_new_r, base_lane + 4u);
        let vn5 = subgroupShuffle(v_new_r, base_lane + 5u);
        let so = rec_base + 72u + r * 6u;
        let s0 = art[so + 0u]; let s1 = art[so + 1u]; let s2 = art[so + 2u];
        let s3 = art[so + 3u]; let s4 = art[so + 4u]; let s5 = art[so + 5u];
        s_dq = fma(s0, dq0, fma(s1, dq1, fma(s2, dq2, fma(s3, dq3, fma(s4, dq4, s5 * dq5)))));
        s_vn = fma(s0, vn0, fma(s1, vn1, fma(s2, vn2, fma(s3, vn3, fma(s4, vn4, s5 * vn5)))));
      } else if (dc == 1u) {
        let dq0 = subgroupShuffle(dq_r, base_lane + 0u);
        let vn0 = subgroupShuffle(v_new_r, base_lane + 0u);
        let s0 = art[rec_base + 72u + r * 6u];
        s_dq = s0 * dq0;
        s_vn = s0 * vn0;
      }

      let d_child = d_par_s + s_dq;
      let v_child = v_par_s + s_vn;
      prev_child = i32(child);
      prev_d = d_child;
      prev_v = v_child;
      if (is_branch) { art[A_ROD_ACC + child * 48u + 36u + r] = d_child; }
      art[tw_c + r] = v_child;

      let vc0 = subgroupShuffle(v_child, base_lane + 0u);
      let vc1 = subgroupShuffle(v_child, base_lane + 1u);
      let vc2 = subgroupShuffle(v_child, base_lane + 2u);
      let vc3 = subgroupShuffle(v_child, base_lane + 3u);
      let vc4 = subgroupShuffle(v_child, base_lane + 4u);
      let vc5 = subgroupShuffle(v_child, base_lane + 5u);
      if (r == 0u) {
        tw[csb * 2u] = vec4f(vc0, vc1, vc2, 0.0);
        tw[csb * 2u + 1u] = vec4f(vc3, vc4, vc5, 0.0);
      }
    }`
}
  }
}
`
    );
  }

  // Non-SG32 fallback: 6-lane cooperative O(N) cable propagation (10 cables/batch, 576 B SRAM).
  return (
    defs +
    /* wgsl */ `
var<workgroup> wCabV: array<f32, 60>;
var<workgroup> wCabV2: array<f32, 60>;
var<workgroup> wCabMeta: array<u32, 20>; // 0..9: bwd_len, 10..19: fwd_len
var<workgroup> wCabMax: vec2u;           // x: max_bwd, y: max_fwd

fn rod_s_twist_state() -> vec2f {
  if (CTRL_KIND != 3u) { return vec2f(0.0, 0.0); }
  let c = statF[SF_CTRL];
  let t = P.phase + (f32(P.substep) + 0.5) * P.dt;
  let dur = max(c.z - c.y, 1e-6);
  let u = clamp((t - c.y) / dur, 0.0, 1.0);
  let angle = c.x * (u * u * (3.0 - 2.0 * u));
  let rate = select(0.0, c.x * (6.0 * u * (1.0 - u)) / dur, t >= c.y && t <= c.z);
  return vec2f(angle, rate);
}
${clampSolverWGSL}
fn solve_cables(tid: u32, it: u32) {
  let active60 = tid < 60u;
  let slot = tid / 6u;
  let r = tid % 6u;
  let vb = slot * 6u;
  let tw_state = rod_s_twist_state();

  for (var a_base = 0u; a_base < ROD_NA; a_base += 10u) {
    let a = a_base + slot;
    var j_start = 0u;
    var j_end = 0u;
    var anchor_sb_p1 = 0u;
    var root_twist_sign = 0.0;
    if (active60 && a < ROD_NA) {
      j_start = statU[RU_ART + a * 4u];
      j_end = statU[RU_ART + a * 4u + 1u];
      anchor_sb_p1 = statU[RU_ANCHOR + a * 2u];
      root_twist_sign = statF[RF_ANCHOR + a * 2u].w;
    }

    if (active60 && r == 0u) {
      var bwd_len = 0u;
      var fwd_len = 0u;
      if (a < ROD_NA && j_end > j_start) {
        var touched = false;
        var max_j = j_start;
        for (var j = j_start; j < j_end; j = j + 1u) {
          let child = statU[RU_JOINT + j * 8u + 3u];
          let csb = statU[RU_SB + child];
          if (any(imp[csb * 2u].xyz != vec3f(0.0)) || any(imp[csb * 2u + 1u].xyz != vec3f(0.0))) {
            touched = true;
            max_j = j;
          } else if (it == 0u) {
            let imp_c = A_ROD_IMP + child * 6u;
            var imp_sq = 0.0;
            for (var k = 0u; k < 6u; k = k + 1u) {
              let v = art[imp_c + k];
              imp_sq += v * v;
            }
            if (imp_sq > 1.0e-20) {
              touched = true;
              max_j = j;
            }
          }
        }
        if (anchor_sb_p1 > 0u) {
          let asb = anchor_sb_p1 - 1u;
          let root_child = statU[RU_JOINT + j_start * 8u + 3u];
          let root_dc = statU[RU_JOINT + j_start * 8u + 5u];
          if (root_dc == 0u) {
            let root_rec = A_ROD_REC + j_start * 148u;
            let root_e = vec3f(art[root_rec + 144u], art[root_rec + 145u], art[root_rec + 146u]);
            let av = tw[asb * 2u].xyz;
            let aw = tw[asb * 2u + 1u].xyz;
            let vr_lin = av + cross(aw, root_e);
            let tw_r = A_ROD_TWIST + root_child * 6u;
            let dl = vr_lin - vec3f(art[tw_r], art[tw_r + 1u], art[tw_r + 2u]);
            let da = aw - vec3f(art[tw_r + 3u], art[tw_r + 4u], art[tw_r + 5u]);
            if (dot(dl, dl) + dot(da, da) > 1.0e-12${C?.ROD_REACTION ? ' || (it == 0u && (body_kind(i32(asb)) == 1u || body_kind(i32(asb)) == 2u))' : ''}) {
              touched = true;
            }
          }
        }
${
  hasClosures
    ? `        if (rod_s_apply_world_clamps(a, tw_state)) {
          touched = true;
          max_j = j_end - 1u;
        }
`
    : ''
}        if (touched) {
          if (ROD_SLEEP_ON == 1u && art[A_ROD_SLP + a * 2u + 1u] > 0.5) {
            art[A_ROD_SLP + a * 2u] = 0.0;
            art[A_ROD_SLP + a * 2u + 1u] = 0.0;
            art[A_SLP + (NB + NA + a) * 4u] = 0.0;
            art[A_SLP + (NB + NA + a) * 4u + 1u] = 0.0;
          }
          bwd_len = max_j - j_start + 1u;
          fwd_len = j_end - j_start;
        }
      }
      wCabMeta[slot] = bwd_len;
      wCabMeta[10u + slot] = fwd_len;
    }
    workgroupBarrier();
    if (tid == 0u) {
      var mb = 0u;
      var mf = 0u;
      for (var s = 0u; s < 10u; s = s + 1u) {
        mb = max(mb, wCabMeta[s]);
        mf = max(mf, wCabMeta[10u + s]);
      }
      wCabMax = vec2u(mb, mf);
    }
    let max_lens = workgroupUniformLoad(&wCabMax);
    let max_bwd = max_lens.x;
    let max_fwd = max_lens.y;
    if (max_fwd == 0u) { continue; }

    var bwd_len = 0u;
    var fwd_len = 0u;
    if (active60) {
      bwd_len = wCabMeta[slot];
      fwd_len = wCabMeta[10u + slot];
    }
    let is_touched = active60 && (fwd_len > 0u);
    let max_j = select(j_start, j_start + bwd_len - 1u, bwd_len > 0u);

    var d_root_r = 0.0;
    var v_root_want_r = 0.0;
    var has_anchor_root = false;
    var vr_lin_root = vec3f(0.0);
    var aw_root = vec3f(0.0);
    if (is_touched && anchor_sb_p1 > 0u) {
      let asb = anchor_sb_p1 - 1u;
      let root_child = statU[RU_JOINT + j_start * 8u + 3u];
      let root_dc = statU[RU_JOINT + j_start * 8u + 5u];
      if (root_dc == 0u) {
        has_anchor_root = true;
        let root_rec = A_ROD_REC + j_start * 148u;
        let root_e = vec3f(art[root_rec + 144u], art[root_rec + 145u], art[root_rec + 146u]);
        let av = tw[asb * 2u].xyz;
        aw_root = tw[asb * 2u + 1u].xyz;
        vr_lin_root = av + cross(aw_root, root_e);
        if (r < 3u) { v_root_want_r = vr_lin_root[r]; } else { v_root_want_r = aw_root[r - 3u]; }
        d_root_r = v_root_want_r - art[A_ROD_TWIST + root_child * 6u + r];
      }
    }

    // Backward pass (6 lanes per cable).
    var carry_for: i32 = -1;
    var carry_p = 0.0;
    var p_root_r = 0.0;
    for (var step = 0u; step < max_bwd; step = step + 1u) {
      let valid = is_touched && (step < bwd_len);
      var j = 0u;
      var parent = -1;
      var child = 0u;
      var dc = 0u;
      var csb = 0u;
      if (valid) {
        j = max_j - step;
        parent = i32(statU[RU_JOINT + j * 8u + 2u]) - 1;
        child = statU[RU_JOINT + j * 8u + 3u];
        dc = statU[RU_JOINT + j * 8u + 5u];
        csb = statU[RU_SB + child];
        let ex_c = A_ROD_EXTRA + child * 12u;
        var imp_r = 0.0;
        if (r < 3u) { imp_r = imp[csb * 2u][r]; } else { imp_r = imp[csb * 2u + 1u][r - 3u]; }
        if (it == 0u) {
          let imp_c = A_ROD_IMP + child * 6u;
          let ext_v = art[imp_c + r];
          if (ext_v != 0.0) {
            imp_r += ext_v;
            art[imp_c + r] = 0.0;
          }
        }
        var p_extra = 0.0;
        if (carry_for == i32(child)) {
          p_extra = carry_p;
          carry_for = -1;
          carry_p = 0.0;
        } else {
          p_extra = art[ex_c + r];
          if (p_extra != 0.0) { art[ex_c + r] = 0.0; }
        }
        wCabV[vb + r] = -imp_r + p_extra;
        if (parent < 0) { p_root_r = -imp_r + p_extra; }
      }
      workgroupBarrier();
      if (valid) {
        if (r == 0u) {
          imp[csb * 2u] = vec4f(0.0);
          imp[csb * 2u + 1u] = vec4f(0.0);
        }
        let rec_base = A_ROD_REC + j * 148u;
        let ex_c = A_ROD_EXTRA + child * 12u;
        let p0 = wCabV[vb + 0u]; let p1 = wCabV[vb + 1u]; let p2 = wCabV[vb + 2u];
        let p3 = wCabV[vb + 3u]; let p4 = wCabV[vb + 4u]; let p5 = wCabV[vb + 5u];
        if (r < dc) {
          let wo = rec_base + 36u + r * 6u;
          art[ex_c + 6u + r] = fma(art[wo + 0u], p0, fma(art[wo + 1u], p1, fma(art[wo + 2u], p2,
                               fma(art[wo + 3u], p3, fma(art[wo + 4u], p4, art[wo + 5u] * p5)))));
        }
        if (parent >= 0) {
          let bo = rec_base + r * 6u;
          let bp_r = fma(art[bo + 0u], p0, fma(art[bo + 1u], p1, fma(art[bo + 2u], p2,
                     fma(art[bo + 3u], p3, fma(art[bo + 4u], p4, art[bo + 5u] * p5)))));
          let p_j = i32(statU[RU_JOINT + j * 8u + 1u]) - 1;
          let sub_end = statU[RU_JOINT + j * 8u + 7u];
          let sole_child = (p_j >= 0) && (j == u32(p_j) + 1u) && (sub_end == statU[RU_JOINT + u32(p_j) * 8u + 7u]);
          if (sole_child) {
            carry_for = parent;
            carry_p = bp_r;
          } else {
            art[A_ROD_EXTRA + u32(parent) * 12u + r] += bp_r;
          }
        }
      }
      workgroupBarrier();
    }
${
  C?.ROD_REACTION
    ? `    // The six lanes trade d_root and p_root through wCabV. Barriers stay outside the branches: every lane reaches them.
    let couple = is_touched && has_anchor_root && anchor_sb_p1 > 0u;
    var dr_arr: array<f32, 6>;
    if (couple) { wCabV[vb + r] = d_root_r; }
    workgroupBarrier();
    if (couple) { for (var k = 0u; k < 6u; k++) { dr_arr[k] = wCabV[vb + k]; } }
    workgroupBarrier();
    if (couple) { wCabV[vb + r] = p_root_r; }
    workgroupBarrier();
    if (couple && r == 0u) {
      let root_rec = A_ROD_REC + j_start * 148u;
      let root_e = vec3f(art[root_rec + 144u], art[root_rec + 145u], art[root_rec + 146u]);
      let j_h = array<f32, 6>(wCabV[vb], wCabV[vb + 1u], wCabV[vb + 2u], wCabV[vb + 3u], wCabV[vb + 4u], wCabV[vb + 5u]);
      let d_act = rod_s_anchor_solve(a, i32(anchor_sb_p1) - 1, root_e, dr_arr, j_h);
      for (var k = 0u; k < 6u; k++) { wCabV[vb + k] = d_act[k]; }
    }
    workgroupBarrier();
    if (couple) { d_root_r = wCabV[vb + r]; }
    workgroupBarrier();`
    : ''
}

    // Forward pass (6 lanes per cable; zero B reads, single S[0..dc-1] read).
    var prev_child: i32 = -1;
    var prev_d = 0.0;
    var prev_v = 0.0;
    for (var step = 0u; step < max_fwd; step = step + 1u) {
      let valid = is_touched && (step < fwd_len);
      var j = 0u;
      var parent = -1;
      var child = 0u;
      var csb = 0u;
      var ds = 0u;
      var dc = 0u;
      var is_branch = false;
      var is_anchor_step = false;
      var e_off = vec3f(0.0);
      var d_par = 0.0;
      var v_par = 0.0;

      if (valid) {
        j = j_start + step;
        parent = i32(statU[RU_JOINT + j * 8u + 2u]) - 1;
        child = statU[RU_JOINT + j * 8u + 3u];
        csb = statU[RU_SB + child];
        ds = statU[RU_JOINT + j * 8u + 4u];
        dc = statU[RU_JOINT + j * 8u + 5u];
        let sub_end = statU[RU_JOINT + j * 8u + 7u];
        is_branch = (sub_end > j) && (statU[RU_JOINT + (j + 1u) * 8u + 7u] < sub_end);
        let rec_base = A_ROD_REC + j * 148u;
        e_off = vec3f(art[rec_base + 144u], art[rec_base + 145u], art[rec_base + 146u]);
        is_anchor_step = (parent < 0) && has_anchor_root;
        if (!is_anchor_step) {
          if (parent >= 0) {
            if (parent == prev_child) {
              d_par = prev_d;
              v_par = prev_v;
            } else {
              let pb = u32(parent);
              d_par = art[A_ROD_ACC + pb * 48u + 36u + r];
              v_par = art[A_ROD_TWIST + pb * 6u + r];
            }
          } else if (anchor_sb_p1 > 0u) {
            let asb = anchor_sb_p1 - 1u;
            if (r < 3u) { v_par = tw[asb * 2u][r]; } else { v_par = tw[asb * 2u + 1u][r - 3u]; }
          } else if (abs(root_twist_sign) > 0.0 && CTRL_KIND == 3u) {
            if (r >= 3u) {
              let r_q = statF[RF_JOINT + j * 10u + 1u];
              let ax = qrot(r_q, vec3f(0.0, 0.0, 1.0)) * (root_twist_sign * tw_state.y);
              v_par = ax[r - 3u];
            }
          }
          wCabV[vb + r] = d_par;
          wCabV2[vb + r] = v_par;
        }
      }
      workgroupBarrier();

      var d_par_s = d_par;
      var v_par_s = v_par;
      var dq_r = 0.0;
      var v_new_r = 0.0;
      if (valid && !is_anchor_step) {
        let rec_base = A_ROD_REC + j * 148u;
        let ex_c = A_ROD_EXTRA + child * 12u;
        var q_d_r = 0.0;
        if (parent >= 0) {
          let d0 = wCabV[vb + 0u]; let d1 = wCabV[vb + 1u]; let d2 = wCabV[vb + 2u];
          let d3 = wCabV[vb + 3u]; let d4 = wCabV[vb + 4u]; let d5 = wCabV[vb + 5u];
          if (r < 3u) { d_par_s = d_par + cross(vec3f(d3, d4, d5), e_off)[r]; }
          if (r < dc) {
            let qo = rec_base + 108u + r * 6u;
            q_d_r = fma(art[qo + 0u], d0, fma(art[qo + 1u], d1, fma(art[qo + 2u], d2,
                    fma(art[qo + 3u], d3, fma(art[qo + 4u], d4, art[qo + 5u] * d5)))));
          }
        }
        if (r < 3u) {
          let vp = vec3f(wCabV2[vb + 3u], wCabV2[vb + 4u], wCabV2[vb + 5u]);
          v_par_s = v_par + cross(vp, e_off)[r];
        }
        if (r < dc) {
          var w_r = 0.0;
          if (j <= max_j) { w_r = art[ex_c + 6u + r]; }
          dq_r = q_d_r + w_r;
          v_new_r = art[A_ROD_VHAT + ds + r] + dq_r;
          art[A_ROD_VHAT + ds + r] = v_new_r;
        }
      }
      workgroupBarrier();
      if (valid && !is_anchor_step) {
        wCabV[vb + r] = dq_r;
        wCabV2[vb + r] = v_new_r;
      }
      workgroupBarrier();

      var v_child = 0.0;
      if (valid) {
        let tw_c = A_ROD_TWIST + child * 6u;
        if (is_anchor_step) {
          prev_child = i32(child);
          prev_d = d_root_r;
          v_child = art[tw_c + r] + d_root_r;
          prev_v = v_child;
          if (is_branch) { art[A_ROD_ACC + child * 48u + 36u + r] = d_root_r; }
          art[tw_c + r] = v_child;
        } else {
          let so = A_ROD_REC + j * 148u + 72u + r * 6u;
          var s_dq = 0.0;
          var s_vn = 0.0;
          for (var c = 0u; c < dc; c = c + 1u) {
            let s_rc = art[so + c];
            s_dq = fma(s_rc, wCabV[vb + c], s_dq);
            s_vn = fma(s_rc, wCabV2[vb + c], s_vn);
          }
          let d_child = d_par_s + s_dq;
          v_child = v_par_s + s_vn;
          prev_child = i32(child);
          prev_d = d_child;
          prev_v = v_child;
          if (is_branch) { art[A_ROD_ACC + child * 48u + 36u + r] = d_child; }
          art[tw_c + r] = v_child;
        }
      }
      workgroupBarrier();
      if (valid) { wCabV[vb + r] = v_child; }
      workgroupBarrier();
      if (valid && r == 0u) {
        tw[csb * 2u] = vec4f(wCabV[vb + 0u], wCabV[vb + 1u], wCabV[vb + 2u], 0.0);
        tw[csb * 2u + 1u] = vec4f(wCabV[vb + 3u], wCabV[vb + 4u], wCabV[vb + 5u], 0.0);
      }
      workgroupBarrier();
    }
  }
}
`
  );
}

// ---------------------------------------------------------------------------
// Kernel 4: Pass 5 Semi-Implicit Rodrigues Integration, Pose Sync & Cable Sleep
// ---------------------------------------------------------------------------

/**
 * WGSL Pass 5: integrates `A_ROD_Q` from final post-solve `A_ROD_VHAT` using
 * exact Rodrigues rotation increments, updates `A_ROD_QD`, synchronizes exact
 * world `poses[]` & `vel[]` (respecting moving `anchor_body` and counter-twist
 * `CTRL_KIND == 3u`), and updates cable sleep state (`A_ROD_SLP`).
 */
export function rodTreeIntegrateWGSL(C) {
  const MC = mergeConsts(C);
  return (
    HEADER(MC, ['statF', 'statU', 'poses', 'vel', 'art']) +
    ROD_MATERIAL_WGSL +
    ROD_COMMON_WGSL +
    /* wgsl */ `
fn rod_rot_disp(q: vec4f, arm: vec3f) -> vec3f {
  // (R(q) - I) * arm without cancellation for small rotations (Newton rod.py:_rotation_displacement).
  return 2.0 * cross(q.xyz, q.w * arm + cross(q.xyz, arm));
}

fn rod_int_joint(j: u32) {
  let parent = rod_j_pbody(j);
  let child = rod_j_cbody(j);
  let csb = rod_b_scene(child);
  let t = rod_j_type(j);
  let ds = rod_j_dstart(j);
  let dc = rod_j_dcount(j);
  let cs = rod_j_cstart(j);
  let dt = P.dt;

  if (t == JT_CABLE && dc == 3u) {
    let w = vec3f(art[A_ROD_VHAT + ds], art[A_ROD_VHAT + ds + 1u], art[A_ROD_VHAT + ds + 2u]);
    let r = vec4f(art[A_ROD_Q + cs], art[A_ROD_Q + cs + 1u], art[A_ROD_Q + cs + 2u], art[A_ROD_Q + cs + 3u]);
    let r_new = normalize(qmul(rod_rotation_increment(w, dt), r));
    art[A_ROD_Q + cs + 0u] = r_new.x; art[A_ROD_Q + cs + 1u] = r_new.y;
    art[A_ROD_Q + cs + 2u] = r_new.z; art[A_ROD_Q + cs + 3u] = r_new.w;
    art[A_ROD_QD + ds + 0u] = w.x; art[A_ROD_QD + ds + 1u] = w.y; art[A_ROD_QD + ds + 2u] = w.z;
  } else if (t == JT_CABLE && dc == 6u && parent >= 0) {
    // Exact relative-twist integration (Newton rod.py:_integrate_relative_twists):
    // advances parent and child COMs by their exact world twists (dt * v, exp(w * dt)), then
    // reconstructs (x1, r1) and (linear, angular) in the rotated parent frame with zero chain drift.
    let pb = u32(parent);
    let psb = rod_b_scene(pb);
    let xp = rod_j_xp(j);
    let xc = rod_j_xc(j);
    let q_par = poses[P_BODY + psb * 2u + 1u];
    let frame = normalize(qmul(q_par, xp.q));
    let tw_p = A_ROD_TWIST + pb * 6u;
    let tw_c = A_ROD_TWIST + child * 6u;
    let vp = qinvrot(frame, vec3f(art[tw_p], art[tw_p + 1u], art[tw_p + 2u]));
    let wp_par = qinvrot(frame, vec3f(art[tw_p + 3u], art[tw_p + 4u], art[tw_p + 5u]));
    let vc = qinvrot(frame, vec3f(art[tw_c], art[tw_c + 1u], art[tw_c + 2u]));
    let wc = qinvrot(frame, vec3f(art[tw_c + 3u], art[tw_c + 4u], art[tw_c + 5u]));
    let parent_arm = rod_xinv_point(xp, rod_b_com(pb));
    let dp = rod_rotation_increment(wp_par, dt);
    let parent_shift = dt * vp - rod_rot_disp(dp, parent_arm);
    let dc_q = rod_rotation_increment(wc, dt);
    let x = vec3f(art[A_ROD_Q + cs], art[A_ROD_Q + cs + 1u], art[A_ROD_Q + cs + 2u]);
    let r = vec4f(art[A_ROD_Q + cs + 3u], art[A_ROD_Q + cs + 4u], art[A_ROD_Q + cs + 5u], art[A_ROD_Q + cs + 6u]);
    let child_arm = rod_xinv_point(xc, rod_b_com(child));
    let child_shift = dt * vc - rod_rot_disp(dc_q, qrot(r, child_arm));
    let x1 = qinvrot(dp, x + (child_shift - parent_shift));
    let r1 = normalize(qmul(qmul(qconj(dp), dc_q), r));
    let separation = x1 + qrot(r1, child_arm) - parent_arm;
    let linear = qinvrot(dp, vc - vp) - cross(qinvrot(dp, wp_par), separation);
    let angular = qinvrot(dp, wc - wp_par);
    art[A_ROD_Q + cs + 0u] = x1.x; art[A_ROD_Q + cs + 1u] = x1.y; art[A_ROD_Q + cs + 2u] = x1.z;
    art[A_ROD_Q + cs + 3u] = r1.x; art[A_ROD_Q + cs + 4u] = r1.y;
    art[A_ROD_Q + cs + 5u] = r1.z; art[A_ROD_Q + cs + 6u] = r1.w;
    art[A_ROD_QD + ds + 0u] = linear.x; art[A_ROD_QD + ds + 1u] = linear.y; art[A_ROD_QD + ds + 2u] = linear.z;
    art[A_ROD_QD + ds + 3u] = angular.x; art[A_ROD_QD + ds + 4u] = angular.y; art[A_ROD_QD + ds + 5u] = angular.z;
  } else if ((t == JT_CABLE && dc == 6u) || t == JT_FREE) {
    var v: vec3f;
    var w: vec3f;
    if (ROD_ALL_SPATIAL == 1u) {
      let tw_c = A_ROD_TWIST + child * 6u;
      var v_w = vec3f(art[tw_c], art[tw_c + 1u], art[tw_c + 2u]);
      var w_w = vec3f(art[tw_c + 3u], art[tw_c + 4u], art[tw_c + 5u]);
      let a_idx = select(0u, min(u32(statF[SF_BODY + csb * 8u].z), max(ROD_NA, 1u) - 1u), ROD_NA > 1u);
      let tw_st = rod_twist_state();
      let xwpj = rod_root_xwpj(a_idx, j, tw_st.x);
      let rts = rod_anchor_twist_sign(a_idx);
      if (abs(rts) > 0.0 && CTRL_KIND == 3u) {
        let ax = qrot(xwpj.q, vec3f(0.0, 0.0, 1.0));
        let w_par = ax * (rts * tw_st.y);
        let e_off = poses[P_BODY + csb * 2u].xyz - xwpj.p;
        v_w -= cross(w_par, e_off);
        w_w -= w_par;
      }
      v = qinvrot(xwpj.q, v_w);
      w = qinvrot(xwpj.q, w_w);
    } else {
      v = vec3f(art[A_ROD_VHAT + ds], art[A_ROD_VHAT + ds + 1u], art[A_ROD_VHAT + ds + 2u]);
      w = vec3f(art[A_ROD_VHAT + ds + 3u], art[A_ROD_VHAT + ds + 4u], art[A_ROD_VHAT + ds + 5u]);
    }
    let p = vec3f(art[A_ROD_Q + cs], art[A_ROD_Q + cs + 1u], art[A_ROD_Q + cs + 2u]);
    let r = vec4f(art[A_ROD_Q + cs + 3u], art[A_ROD_Q + cs + 4u], art[A_ROD_Q + cs + 5u], art[A_ROD_Q + cs + 6u]);
    let xc = rod_j_xc(j);
    let r_ac = rod_xinv_point(xc, rod_b_com(child));
    let r_new = normalize(qmul(rod_rotation_increment(w, dt), r));
    let p_new = p + qrot(r, r_ac) + v * dt - qrot(r_new, r_ac);
    art[A_ROD_Q + cs + 0u] = p_new.x; art[A_ROD_Q + cs + 1u] = p_new.y; art[A_ROD_Q + cs + 2u] = p_new.z;
    art[A_ROD_Q + cs + 3u] = r_new.x; art[A_ROD_Q + cs + 4u] = r_new.y;
    art[A_ROD_Q + cs + 5u] = r_new.z; art[A_ROD_Q + cs + 6u] = r_new.w;
    art[A_ROD_QD + ds + 0u] = v.x; art[A_ROD_QD + ds + 1u] = v.y; art[A_ROD_QD + ds + 2u] = v.z;
    art[A_ROD_QD + ds + 3u] = w.x; art[A_ROD_QD + ds + 4u] = w.y; art[A_ROD_QD + ds + 5u] = w.z;
  } else if (t == JT_BALL) {
    let w = vec3f(art[A_ROD_VHAT + ds], art[A_ROD_VHAT + ds + 1u], art[A_ROD_VHAT + ds + 2u]);
    let r = vec4f(art[A_ROD_Q + cs], art[A_ROD_Q + cs + 1u], art[A_ROD_Q + cs + 2u], art[A_ROD_Q + cs + 3u]);
    let r_new = normalize(qmul(rod_rotation_increment(w, dt), r));
    art[A_ROD_Q + cs + 0u] = r_new.x; art[A_ROD_Q + cs + 1u] = r_new.y;
    art[A_ROD_Q + cs + 2u] = r_new.z; art[A_ROD_Q + cs + 3u] = r_new.w;
    for (var k = 0u; k < 3u; k = k + 1u) { art[A_ROD_QD + ds + k] = art[A_ROD_VHAT + ds + k]; }
  } else if (dc == 1u) {
    let vh = art[A_ROD_VHAT + ds];
    art[A_ROD_Q + cs] += vh * dt;
    art[A_ROD_QD + ds] = vh;
  }

  // Publish final body COM twist to vel[] in parallel across all joints.
  let tw_c = A_ROD_TWIST + child * 6u;
  vel[csb * 2u] = vec4f(art[tw_c], art[tw_c + 1u], art[tw_c + 2u], 0.0);
  vel[csb * 2u + 1u] = vec4f(art[tw_c + 3u], art[tw_c + 4u], art[tw_c + 5u], 0.0);
}

fn rod_fk_post_art(a: u32) {
  let j_start = rod_art_jstart(a);
  let j_end = rod_art_jend(a);
  let anchor_sb_p1 = rod_anchor_sb(a);
  let can_sleep = (ROD_SLEEP_ON == 1u) && (anchor_sb_p1 == 0u) && (CTRL_KIND != 3u);

  if (can_sleep && art[A_ROD_SLP + a * 2u + 1u] > 0.5) {
    return;
  }

  let dt = P.dt;
  let tw_end = rod_twist_state_at(P.phase + (f32(P.substep) + 1.5) * dt);

  var prev_child: i32 = -1;
  var prev_pos = vec3f(0.0);
  var prev_q = vec4f(0.0, 0.0, 0.0, 1.0);
  var max_lin_sq = 0.0;
  var max_ang_sq = 0.0;

  for (var j = j_start; j < j_end; j = j + 1u) {
    let parent = rod_j_pbody(j);
    let child = rod_j_cbody(j);
    let csb = rod_b_scene(child);
    let t = rod_j_type(j);
    let dc = rod_j_dcount(j);
    let cs = rod_j_cstart(j);

    // Sync world poses from newly integrated A_ROD_Q (register-forwarded on linear chains).
    var xwpj_n: RodXForm;
    if (parent >= 0) {
      if (parent == prev_child) {
        xwpj_n = rod_xmul(RodXForm(prev_pos, prev_q), rod_j_xp(j));
      } else {
        let pb = u32(parent);
        let psb = rod_b_scene(pb);
        let p_com = poses[P_BODY + psb * 2u].xyz;
        let p_q = poses[P_BODY + psb * 2u + 1u];
        let p_pos = p_com - qrot(p_q, rod_b_com(pb));
        xwpj_n = rod_xmul(RodXForm(p_pos, p_q), rod_j_xp(j));
      }
    } else {
      xwpj_n = rod_root_xwpj(a, j, tw_end.x);
    }

    var mp_n = vec3f(0.0);
    var mq_n = vec4f(0.0, 0.0, 0.0, 1.0);
    if (t == JT_FREE || (t == JT_CABLE && dc == 6u)) {
      mp_n = vec3f(art[A_ROD_Q + cs], art[A_ROD_Q + cs + 1u], art[A_ROD_Q + cs + 2u]);
      mq_n = normalize(vec4f(art[A_ROD_Q + cs + 3u], art[A_ROD_Q + cs + 4u], art[A_ROD_Q + cs + 5u], art[A_ROD_Q + cs + 6u]));
    } else if (t == JT_BALL || (t == JT_CABLE && dc == 3u)) {
      mq_n = normalize(vec4f(art[A_ROD_Q + cs], art[A_ROD_Q + cs + 1u], art[A_ROD_Q + cs + 2u], art[A_ROD_Q + cs + 3u]));
    } else if (t == JT_REVOLUTE) {
      mq_n = qaxis(rod_j_axis(j), art[A_ROD_Q + cs]);
    } else if (t == JT_PRISMATIC) {
      mp_n = rod_j_axis(j) * art[A_ROD_Q + cs];
    }
    let xw_cj_n = rod_xmul(xwpj_n, RodXForm(mp_n, mq_n));
    let xc_n = rod_j_xc(j);
    let xc_inv_qn = qconj(xc_n.q);
    let xc_inv_pn = qrot(xc_inv_qn, -xc_n.p);
    let x_child_n = rod_xmul(xw_cj_n, RodXForm(xc_inv_pn, xc_inv_qn));
    let com_world_n = x_child_n.p + qrot(x_child_n.q, rod_b_com(child));
    poses[P_BODY + csb * 2u] = vec4f(com_world_n, 0.0);
    poses[P_BODY + csb * 2u + 1u] = x_child_n.q;

    prev_child = i32(child);
    prev_pos = x_child_n.p;
    prev_q = x_child_n.q;

    if (can_sleep) {
      let tw_c = A_ROD_TWIST + child * 6u;
      let v_lin = vec3f(art[tw_c], art[tw_c + 1u], art[tw_c + 2u]);
      let v_ang = vec3f(art[tw_c + 3u], art[tw_c + 4u], art[tw_c + 5u]);
      max_lin_sq = max(max_lin_sq, dot(v_lin, v_lin));
      max_ang_sq = max(max_ang_sq, dot(v_ang, v_ang));
    }
  }

  if (can_sleep) {
    let slp_off = A_ROD_SLP + a * 2u;
    let lin_ok = F_ROD_SLEEP_LIN > 0.0 && max_lin_sq < F_ROD_SLEEP_LIN * F_ROD_SLEEP_LIN;
    let ang_ok = F_ROD_SLEEP_ANG > 0.0 && max_ang_sq < F_ROD_SLEEP_ANG * F_ROD_SLEEP_ANG;
    // Record post-solve quietness for sleep_islands in prepare.js (which owns island sleep state A_ROD_SLP[a*2+1]).
    art[slp_off] = select(0.0, 1.0, lin_ok && ang_ok);
  }
}

// Stage 1 (parallel per-joint Rodrigues integration + vel[] publish): dispatch ceil(ROD_NJ / 64).
@compute @workgroup_size(64)
fn main_int(@builtin(global_invocation_id) gid: vec3u) {
  let j = gid.x;
  if (j >= ROD_NJ) { return; }
  if (ROD_SLEEP_ON == 1u && CTRL_KIND != 3u) {
    let child = rod_j_cbody(j);
    let csb = rod_b_scene(child);
    var a = 0u;
    if (ROD_NA > 1u) {
      a = min(u32(statF[SF_BODY + csb * 8u].z), max(ROD_NA, 1u) - 1u);
    }
    if (rod_anchor_sb(a) == 0u && art[A_ROD_SLP + a * 2u + 1u] > 0.5) { return; }
  }
  rod_int_joint(j);
}

// Stage 2 (per-articulation post-integration FK pose sync + sleep): dispatch ceil(ROD_NA / 64).
@compute @workgroup_size(64)
fn main_fk_post(@builtin(global_invocation_id) gid: vec3u) {
  let a = gid.x;
  if (a >= ROD_NA) { return; }
  rod_fk_post_art(a);
}

// Backward-compatible single-stage entry point (dispatch ceil(ROD_NA / 64)).
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let a = gid.x;
  if (a >= ROD_NA) { return; }
  let j_start = rod_art_jstart(a);
  let j_end = rod_art_jend(a);
  let anchor_sb_p1 = rod_anchor_sb(a);
  let can_sleep = (ROD_SLEEP_ON == 1u) && (anchor_sb_p1 == 0u) && (CTRL_KIND != 3u);
  if (can_sleep && art[A_ROD_SLP + a * 2u + 1u] > 0.5) { return; }
  for (var j = j_start; j < j_end; j = j + 1u) {
    rod_int_joint(j);
  }
  rod_fk_post_art(a);
}
`
  );
}
