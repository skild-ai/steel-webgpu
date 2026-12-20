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
  // Counts
  ROD_NA: 0,
  ROD_NJ: 0,
  ROD_NB: 0,
  ROD_ND: 0,
  ROD_NC: 0,
  ROD_NCLOS: 0,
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
  A_ROD_RESP: 0,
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
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let a = gid.x;
  if (a >= ROD_NA) { return; }

  let j_start = rod_art_jstart(a);
  let j_end = rod_art_jend(a);
  let anchor_sb_p1 = rod_anchor_sb(a);
  let can_sleep = (ROD_SLEEP_ON == 1u) && (anchor_sb_p1 == 0u) && (CTRL_KIND != 3u);

  // Skip sleeping cable articulations unless woken by an external impulse (A_ROD_TOUCH / A_ROD_IMP)
  if (can_sleep && art[A_ROD_SLP + a * 2u + 1u] > 0.5) {
    var woke = art[A_ROD_TOUCH + a] > 0.5;
    if (!woke) {
      for (var j = j_start; j < j_end; j = j + 1u) {
        let child = rod_j_cbody(j);
        let imp_c = A_ROD_IMP + child * 6u;
        var imp_sq = 0.0;
        for (var k = 0u; k < 6u; k = k + 1u) {
          let v = art[imp_c + k];
          imp_sq += v * v;
        }
        if (imp_sq > 1.0e-12) { woke = true; break; }
      }
    }
    if (!woke) { return; }
    art[A_ROD_SLP + a * 2u] = 0.0;
    art[A_ROD_SLP + a * 2u + 1u] = 0.0;
  }

  let dt = P.dt;
  let gravity = P.gravity.xyz;
  let tw_state = rod_twist_state();
  let root_twist_sign = rod_anchor_twist_sign(a);

  // Scratch for per-body bias acceleration (stored temporarily in acc[42..47])
  for (var j = j_start; j < j_end; j = j + 1u) {
    let parent = rod_j_pbody(j);
    let child = rod_j_cbody(j);
    let t = rod_j_type(j);
    let ds = rod_j_dstart(j);
    let dc = rod_j_dcount(j);
    let cs = rod_j_cstart(j);

    // Zero ABA accumulator for child body
    let acc_base = A_ROD_ACC + child * ROD_ABA_ACCUM_FLOATS;
    for (var k = 0u; k < ROD_ABA_ACCUM_FLOATS; k = k + 1u) {
      art[acc_base + k] = 0.0;
    }

    // 1. Forward Kinematics: compute child body world pose & COM
    var xwpj: RodXForm;
    if (parent >= 0) {
      let pb = u32(parent);
      let psb = rod_b_scene(pb);
      let p_com = poses[P_BODY + psb * 2u].xyz;
      let p_q = poses[P_BODY + psb * 2u + 1u];
      let p_pos = p_com - qrot(p_q, rod_b_com(pb));
      xwpj = rod_xmul(RodXForm(p_pos, p_q), rod_j_xp(j));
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
      let pb = u32(parent);
      let psb = rod_b_scene(pb);
      let tw_p = A_ROD_TWIST + pb * 6u;
      v_par_lin = vec3f(art[tw_p], art[tw_p + 1u], art[tw_p + 2u]);
      v_par_ang = vec3f(art[tw_p + 3u], art[tw_p + 4u], art[tw_p + 5u]);
      e_off = com_world - poses[P_BODY + psb * 2u].xyz;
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
    if (!(t == JT_FREE && parent < 0)) {
      var a_par_lin = vec3f(0.0);
      var a_par_ang = vec3f(0.0);
      if (parent >= 0) {
        let p_acc = A_ROD_ACC + u32(parent) * ROD_ABA_ACCUM_FLOATS;
        a_par_lin = vec3f(art[p_acc + 42u], art[p_acc + 43u], art[p_acc + 44u]);
        a_par_ang = vec3f(art[p_acc + 45u], art[p_acc + 46u], art[p_acc + 47u]);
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
    art[acc_base + 42u] = a_com.x; art[acc_base + 43u] = a_com.y; art[acc_base + 44u] = a_com.z;
    art[acc_base + 45u] = a_ang.x; art[acc_base + 46u] = a_ang.y; art[acc_base + 47u] = a_ang.z;

    // 3. Body inertial bias wrench at child COM -> acc[36..41]
    let m = rod_b_mass(child);
    let prin = rod_b_inertia(child);
    let mom = qrot(x_child.q, prin * qinvrot(x_child.q, v_ang));
    let ia_ang = qrot(x_child.q, prin * qinvrot(x_child.q, a_ang));
    let force_b = m * (a_com - gravity) + (m * max(F_ROD_LDAMP, 0.0)) * v_com;
    let torque_b = ia_ang + cross(v_ang, mom) + max(F_ROD_ADAMP, 0.0) * mom;
    art[acc_base + 36u] = force_b.x; art[acc_base + 37u] = force_b.y; art[acc_base + 38u] = force_b.z;
    art[acc_base + 39u] = torque_b.x; art[acc_base + 40u] = torque_b.y; art[acc_base + 41u] = torque_b.z;

    // 4. Joint internal forces (tau) & implicit material mass block (M_mat)
    let m_base = A_ROD_MMAT + j * 36u;
    for (var k = 0u; k < 36u; k = k + 1u) { art[m_base + k] = 0.0; }
    for (var k = 0u; k < dc; k = k + 1u) { art[A_ROD_TAU + ds + k] = 0.0; }

    if (t == JT_CABLE) {
      let q_rest = rod_j_restq(j);
      let dahl_p = rod_j_dahl(j);
      let has_dahl = dahl_p.x > 0.0 && dahl_p.y > 0.0;
      let dahl_off = A_ROD_DAHL + j * 8u;
      let dahl_init = art[dahl_off + 3u] > 0.5;
      let prev_strain = vec3f(art[dahl_off], art[dahl_off + 1u], art[dahl_off + 2u]);
      let prev_stress = vec3f(art[dahl_off + 4u], art[dahl_off + 5u], art[dahl_off + 6u]);
      let ke_ang = rod_j_keang(j);
      let kd_ang = rod_j_kdang(j);

      if (dc == 3u) {
        let ang = rod_angular_measure(mq);
        let ref_m = rod_angular_measure(q_rest);
        let a0 = rod_angle_delta(ang.alpha, ref_m.alpha);
        let delta0 = select(vec3f(0.0), rod_angle_delta(a0, prev_strain), has_dahl && dahl_init);
        let w = vec3f(art[A_ROD_QD + ds], art[A_ROD_QD + ds + 1u], art[A_ROD_QD + ds + 2u]);
        let rate0 = vec3f(dot(ang.jw_row0, w), dot(ang.jw_row1, w), dot(ang.jw_row2, w));
        let jw_rows = array<vec3f, 3>(ang.jw_row0, ang.jw_row1, ang.jw_row2);
        var f0 = vec3f(0.0);
        var ns = vec3f(0.0);
        for (var i = 0u; i < 3u; i = i + 1u) {
          let k_i = ke_ang[i];
          let dahl = select(vec2f(0.0), rod_dahl_terms(prev_stress[i], delta0[i], dahl_p.x, dahl_p.y, k_i, rate0[i]), has_dahl && dahl_init);
          ns[i] = dahl.x;
          let d_eff = kd_ang[i] + dt * (k_i + dahl.y);
          f0[i] = -(k_i * a0[i] + dahl.x + d_eff * rate0[i]);
          let hd = dt * d_eff;
          let jr = jw_rows[i];
          for (var rr = 0u; rr < 3u; rr = rr + 1u) {
            for (var cc = 0u; cc < 3u; cc = cc + 1u) {
              art[m_base + rr * 6u + cc] += hd * jr[rr] * jr[cc];
            }
          }
        }
        let tau = ang.jw_row0 * f0.x + ang.jw_row1 * f0.y + ang.jw_row2 * f0.z;
        art[A_ROD_TAU + ds + 0u] = tau.x;
        art[A_ROD_TAU + ds + 1u] = tau.y;
        art[A_ROD_TAU + ds + 2u] = tau.z;
        if (has_dahl) {
          art[dahl_off + 0u] = a0.x; art[dahl_off + 1u] = a0.y; art[dahl_off + 2u] = a0.z; art[dahl_off + 3u] = 1.0;
          art[dahl_off + 4u] = ns.x; art[dahl_off + 5u] = ns.y; art[dahl_off + 6u] = ns.z; art[dahl_off + 7u] = 0.0;
        }
      } else if (dc == 6u) {
        let ang = rod_angular_measure(mq);
        let ref_m = rod_angular_measure(q_rest);
        let a0 = rod_angle_delta(ang.alpha, ref_m.alpha);
        let delta0 = select(vec3f(0.0), rod_angle_delta(a0, prev_strain), has_dahl && dahl_init);
        let v_loc = vec3f(art[A_ROD_QD + ds], art[A_ROD_QD + ds + 1u], art[A_ROD_QD + ds + 2u]);
        let w_loc = vec3f(art[A_ROD_QD + ds + 3u], art[A_ROD_QD + ds + 4u], art[A_ROD_QD + ds + 5u]);
        let r_ac = rod_xinv_point(xc, com_local);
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
        var f_lin = vec3f(0.0);
        for (var i = 0u; i < 3u; i = i + 1u) {
          let k_i = ke_lin[i];
          let d_eff = kd_lin[i] + dt * k_i;
          f_lin[i] = -(k_i * mp[i] + d_eff * rate_lin[i]);
          let hd = dt * d_eff;
          art[m_base + i * 6u + i] += hd;
          let sr = s_rows[i];
          for (var cc = 0u; cc < 3u; cc = cc + 1u) {
            let v = hd * sr[cc];
            art[m_base + i * 6u + (3u + cc)] += v;
            art[m_base + (3u + cc) * 6u + i] += v;
          }
          for (var rr = 0u; rr < 3u; rr = rr + 1u) {
            for (var cc = 0u; cc < 3u; cc = cc + 1u) {
              art[m_base + (3u + rr) * 6u + (3u + cc)] += hd * sr[rr] * sr[cc];
            }
          }
        }
        let jw_rows = array<vec3f, 3>(ang.jw_row0, ang.jw_row1, ang.jw_row2);
        var f_ang = vec3f(0.0);
        var ns = vec3f(0.0);
        for (var i = 0u; i < 3u; i = i + 1u) {
          let k_i = ke_ang[i];
          let dahl = select(vec2f(0.0), rod_dahl_terms(prev_stress[i], delta0[i], dahl_p.x, dahl_p.y, k_i, rate_ang[i]), has_dahl && dahl_init);
          ns[i] = dahl.x;
          let d_eff = kd_ang[i] + dt * (k_i + dahl.y);
          f_ang[i] = -(k_i * a0[i] + dahl.x + d_eff * rate_ang[i]);
          let hd = dt * d_eff;
          let jr = jw_rows[i];
          for (var rr = 0u; rr < 3u; rr = rr + 1u) {
            for (var cc = 0u; cc < 3u; cc = cc + 1u) {
              art[m_base + (3u + rr) * 6u + (3u + cc)] += hd * jr[rr] * jr[cc];
            }
          }
        }
        let tau_ang = cross(f_lin, lever) + ang.jw_row0 * f_ang.x + ang.jw_row1 * f_ang.y + ang.jw_row2 * f_ang.z;
        art[A_ROD_TAU + ds + 0u] = f_lin.x;
        art[A_ROD_TAU + ds + 1u] = f_lin.y;
        art[A_ROD_TAU + ds + 2u] = f_lin.z;
        art[A_ROD_TAU + ds + 3u] = tau_ang.x;
        art[A_ROD_TAU + ds + 4u] = tau_ang.y;
        art[A_ROD_TAU + ds + 5u] = tau_ang.z;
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
    }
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
  let gravity = P.gravity.xyz;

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
        // and subtract gravity * dt so free-body gravity integration alone never wakes a sleeping cable.
        if (dot(v_post_lin, v_post_lin) > 1.0e-12 || dot(v_post_ang, v_post_ang) > 1.0e-12) {
          let dv_lin = v_post_lin - (v_pre_lin + gravity * dt);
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
      let dv_lin = v_post_lin - (v_pre_lin + gravity * dt);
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
export function rodTreeFactorWGSL(C) {
  const MC = mergeConsts(C);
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

fn w_matmul_AT(slot: u32, r: u32, rowA: array<f32, 6>, rowB: array<f32, 6>) -> array<f32, 6> {
  let rowAT = w_transpose(slot, r, rowA);
  return w_matmul(slot, r, rowAT, rowB);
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
  // Pass 2: Leaf-to-root 6-lane O(N) ABA factorization + S * D^-1 * S^T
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

    // All 60 lanes execute matrix ops unconditionally (strictly workgroup-uniform barriers).
    // When dc == 0 (JT_FIXED or inactive lane), rowS = 0 => D = I, Dinv = 0, Wu = W = Q = 0,
    // P = I, B = T_f(e), S*Dinv*S^T = 0, and Joseph form Ired = Ia automatically!
    let rowU = w_matmul(slot, r, rowIa, rowS);
    let rowSTU = w_matmul_AT(slot, r, rowS, rowU);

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

    let rowST = w_transpose(slot, r, rowS);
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

    // Cancellation-free reduced articulated inertia:
    // dc == 6: 0.5 * (Wu * K * S^T + transpose); dc < 6: Joseph form P*Ia*P^T + Wu*K*Wu^T.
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
  // Pass 3: Root-to-leaf unconstrained vHat, twists/vel & exact 6x6 R_b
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
  const fallbackConsts = {
    RF_JOINT: 0,
    RF_ANCHOR: 0,
    RF_CLOS: 0,
    RU_ART: 8,
    RU_JOINT: 8,
    RU_SB: 8,
    RU_ANCHOR: 8,
    RU_CLOS: 8,
    ROD_NA: 0,
    ROD_NCLOS: 0,
    ROD_SLEEP_ON: 0,
    A_ROD_VHAT: 0,
    A_ROD_REC: 0,
    A_ROD_TWIST: 0,
    A_ROD_SLP: 0,
    A_ROD_IMP: 0,
    A_ROD_EXTRA: 0,
    A_ROD_RESP: 0,
  };
  let defs = '';
  for (const [k, v] of Object.entries(fallbackConsts)) {
    if (C?.[k] === undefined) {
      defs += `const ${k}: u32 = ${v}u;\n`;
    }
  }
  const clampSolverWGSL = hasClosures
    ? /* wgsl */ `
fn rod_s_solve6_from_resp(resp_base: u32, reg: f32, rhs: array<f32, 6>) -> array<f32, 6> {
  // Compact 21-float Cholesky solve of SPD (R_b + reg * I) * x = rhs.
  var L: array<f32, 21>;
  for (var i = 0u; i < 6u; i = i + 1u) {
    let row_i = i * (i + 1u) / 2u;
    for (var j = 0u; j <= i; j = j + 1u) {
      let row_j = j * (j + 1u) / 2u;
      var s = art[resp_base + i * 6u + j];
      if (i == j) { s += reg; }
      for (var k = 0u; k < j; k = k + 1u) {
        s -= L[row_i + k] * L[row_j + k];
      }
      if (i == j) {
        L[row_i + j] = sqrt(max(s, 1.0e-18));
      } else {
        L[row_i + j] = s / L[row_j + j];
      }
    }
  }
  var y: array<f32, 6>;
  for (var i = 0u; i < 6u; i = i + 1u) {
    let row_i = i * (i + 1u) / 2u;
    var s = rhs[i];
    for (var k = 0u; k < i; k = k + 1u) { s -= L[row_i + k] * y[k]; }
    y[i] = s / L[row_i + i];
  }
  var x: array<f32, 6>;
  for (var ii = 6u; ii > 0u; ii = ii - 1u) {
    let i = ii - 1u;
    var s = y[i];
    for (var k = i + 1u; k < 6u; k = k + 1u) {
      let row_k = k * (k + 1u) / 2u;
      s -= L[row_k + i] * x[k];
    }
    x[i] = s / L[i * (i + 1u) / 2u + i];
  }
  return x;
}
`
    : '';

  const clampBlockWGSL = hasClosures
    ? /* wgsl */ `
    for (var c = 0u; c < ROD_NCLOS; c = c + 1u) {
      let cu = RU_CLOS + c * 4u;
      if (statU[cu] != a || statU[cu + 2u] != 0u) { continue; }
      let b = statU[cu + 1u];
      let csb = statU[RU_SB + b];
      let cf = RF_CLOS + c * 3u;
      let tp4 = statF[cf];
      let tp = tp4.xyz;
      let comp = tp4.w;
      var tq = statF[cf + 1u];
      let ax4 = statF[cf + 2u];
      let t_ax = ax4.xyz;
      let t_sgn = ax4.w;
      var w_tgt = vec3f(0.0);
      if (abs(t_sgn) > 0.0 && CTRL_KIND == 3u) {
        tq = normalize(qmul(qaxis(t_ax, t_sgn * tw_state.x), tq));
        w_tgt = t_ax * (t_sgn * tw_state.y);
      }
      let cur_p = poses[P_BODY + csb * 2u].xyz;
      let cur_q = poses[P_BODY + csb * 2u + 1u];
      let ep = tp - cur_p;
      var dq = qmul(tq, qconj(cur_q));
      if (dq.w < 0.0) { dq = -dq; }
      let er = 2.0 * dq.xyz;
      let inv_dt = 1.0 / max(P.dt, 1.0e-6);
      var ep_rate = ep * inv_dt;
      let ep_len = length(ep_rate);
      if (ep_len > 20.0) { ep_rate *= 20.0 / ep_len; }
      var er_rate = er * inv_dt;
      let er_len = length(er_rate);
      if (er_len > 40.0) { er_rate *= 40.0 / er_len; }
      let dv = P.beta * ep_rate - tw[csb * 2u].xyz;
      let dw = (w_tgt + P.beta * er_rate) - tw[csb * 2u + 1u].xyz;
      let reg = comp / (P.dt * P.dt) + 1.0e-6;
      let d_imp = rod_s_solve6_from_resp(
        A_ROD_RESP + b * 36u,
        reg,
        array<f32, 6>(dv.x, dv.y, dv.z, dw.x, dw.y, dw.z)
      );
      let imp_b = A_ROD_IMP + b * 6u;
      for (var k = 0u; k < 6u; k = k + 1u) { art[imp_b + k] += d_imp[k]; }
      touched = true;
      max_j = j_end - 1u;
    }
`
    : '';

  return (
    defs +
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

fn rod_s_shift_twist(v: array<f32, 6>, e: vec3f) -> array<f32, 6> {
  let cr = cross(vec3f(v[3], v[4], v[5]), e);
  return array<f32, 6>(v[0] + cr.x, v[1] + cr.y, v[2] + cr.z, v[3], v[4], v[5]);
}

fn rod_s_mv(base: u32, x: array<f32, 6>) -> array<f32, 6> {
  var y: array<f32, 6>;
  for (var r = 0u; r < 6u; r = r + 1u) {
    let ro = base + r * 6u;
    y[r] = fma(art[ro + 0u], x[0],
           fma(art[ro + 1u], x[1],
           fma(art[ro + 2u], x[2],
           fma(art[ro + 3u], x[3],
           fma(art[ro + 4u], x[4], art[ro + 5u] * x[5])))));
  }
  return y;
}

fn rod_s_mtv(base: u32, x: array<f32, 6>) -> array<f32, 6> {
  var y: array<f32, 6>;
  for (var r = 0u; r < 6u; r = r + 1u) {
    y[r] = fma(art[base + 0u * 6u + r], x[0],
           fma(art[base + 1u * 6u + r], x[1],
           fma(art[base + 2u * 6u + r], x[2],
           fma(art[base + 3u * 6u + r], x[3],
           fma(art[base + 4u * 6u + r], x[4], art[base + 5u * 6u + r] * x[5])))));
  }
  return y;
}
${clampSolverWGSL}
fn solve_cables(tid: u32, it: u32) {
  let _it = it;
  let tw_state = rod_s_twist_state();
  for (var a = tid; a < ROD_NA; a += WG) {
    let j_start = statU[RU_ART + a * 4u];
    let j_end = statU[RU_ART + a * 4u + 1u];
    if (j_end <= j_start) { continue; }
    let anchor_sb_p1 = statU[RU_ANCHOR + a * 2u];
    let root_twist_sign = statF[RF_ANCHOR + a * 2u].w;

    var touched = false;
    var max_j = j_start;
    for (var j = j_start; j < j_end; j = j + 1u) {
      let child = statU[RU_JOINT + j * 8u + 3u];
      let csb = statU[RU_SB + child];
      let f_imp = imp[csb * 2u].xyz;
      let t_imp = imp[csb * 2u + 1u].xyz;
      let imp_c = A_ROD_IMP + child * 6u;
      if (any(f_imp != vec3f(0.0)) || any(t_imp != vec3f(0.0))) {
        art[imp_c + 0u] += f_imp.x;
        art[imp_c + 1u] += f_imp.y;
        art[imp_c + 2u] += f_imp.z;
        art[imp_c + 3u] += t_imp.x;
        art[imp_c + 4u] += t_imp.y;
        art[imp_c + 5u] += t_imp.z;
        imp[csb * 2u] = vec4f(0.0);
        imp[csb * 2u + 1u] = vec4f(0.0);
        touched = true;
        max_j = j;
      } else {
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

    // Track anchor body velocity changes on fixed-root anchored cables (exact ABA base coupling).
    var d_root: array<f32, 6>;
    var v_root_want: array<f32, 6>;
    var has_anchor_root = false;
    if (anchor_sb_p1 > 0u) {
      let asb = anchor_sb_p1 - 1u;
      let root_child = statU[RU_JOINT + j_start * 8u + 3u];
      let root_dc = statU[RU_JOINT + j_start * 8u + 5u];
      let root_rec = A_ROD_REC + j_start * 148u;
      let root_e = vec3f(art[root_rec + 144u], art[root_rec + 145u], art[root_rec + 146u]);
      let av = tw[asb * 2u].xyz;
      let aw = tw[asb * 2u + 1u].xyz;
      v_root_want = rod_s_shift_twist(array<f32, 6>(av.x, av.y, av.z, aw.x, aw.y, aw.z), root_e);
      if (root_dc == 0u) {
        has_anchor_root = true;
        let tw_r = A_ROD_TWIST + root_child * 6u;
        var dr_sq = 0.0;
        for (var k = 0u; k < 6u; k = k + 1u) {
          let d = v_root_want[k] - art[tw_r + k];
          d_root[k] = d;
          dr_sq += d * d;
        }
        if (dr_sq > 1.0e-12) {
          touched = true;
        }
      }
    }
${clampBlockWGSL}
    if (!touched) { continue; }

    // Wake sleeping cable immediately on any contact/clamp/anchor disturbance.
    if (ROD_SLEEP_ON == 1u && art[A_ROD_SLP + a * 2u + 1u] > 0.5) {
      art[A_ROD_SLP + a * 2u] = 0.0;
      art[A_ROD_SLP + a * 2u + 1u] = 0.0;
    }

    for (var j = j_start; j < j_end; j = j + 1u) {
      let child = statU[RU_JOINT + j * 8u + 3u];
      let ex = A_ROD_EXTRA + child * 12u;
      for (var k = 0u; k < 12u; k = k + 1u) { art[ex + k] = 0.0; }
    }

    // Leaf-to-root impulse accumulation (pruned safely above max_j).
    for (var jj = max_j + 1u; jj > j_start; jj = jj - 1u) {
      let j = jj - 1u;
      let parent = i32(statU[RU_JOINT + j * 8u + 2u]) - 1;
      let child = statU[RU_JOINT + j * 8u + 3u];
      let rec_base = A_ROD_REC + j * 148u;
      let ex_c = A_ROD_EXTRA + child * 12u;
      let imp_c = A_ROD_IMP + child * 6u;

      var p_vec: array<f32, 6>;
      for (var k = 0u; k < 6u; k = k + 1u) {
        p_vec[k] = -art[imp_c + k] + art[ex_c + k];
        art[imp_c + k] = 0.0;
      }
      let w_vec = rod_s_mv(rec_base + 36u, p_vec);
      for (var k = 0u; k < 6u; k = k + 1u) { art[ex_c + 6u + k] = w_vec[k]; }

      if (parent >= 0) {
        let b_p = rod_s_mv(rec_base, p_vec);
        let ex_p = A_ROD_EXTRA + u32(parent) * 12u;
        for (var k = 0u; k < 6u; k = k + 1u) { art[ex_p + k] += b_p[k]; }
      }
    }

    // Root-to-leaf velocity delta propagation: ALL joints j_start .. j_end - 1u (NEVER stop at max_j!).
    for (var j = j_start; j < j_end; j = j + 1u) {
      let parent = i32(statU[RU_JOINT + j * 8u + 2u]) - 1;
      let child = statU[RU_JOINT + j * 8u + 3u];
      let csb = statU[RU_SB + child];
      let ds = statU[RU_JOINT + j * 8u + 4u];
      let dc = statU[RU_JOINT + j * 8u + 5u];
      let rec_base = A_ROD_REC + j * 148u;
      let e_off = vec3f(art[rec_base + 144u], art[rec_base + 145u], art[rec_base + 146u]);
      let ex_c = A_ROD_EXTRA + child * 12u;
      let tw_c = A_ROD_TWIST + child * 6u;

      if (parent < 0 && has_anchor_root) {
        for (var k = 0u; k < 6u; k = k + 1u) {
          art[ex_c + k] = d_root[k];
          art[tw_c + k] = v_root_want[k];
        }
        tw[csb * 2u] = vec4f(v_root_want[0], v_root_want[1], v_root_want[2], 0.0);
        tw[csb * 2u + 1u] = vec4f(v_root_want[3], v_root_want[4], v_root_want[5], 0.0);
        continue;
      }

      var d_par: array<f32, 6>;
      if (parent >= 0) {
        let ex_p = A_ROD_EXTRA + u32(parent) * 12u;
        for (var k = 0u; k < 6u; k = k + 1u) { d_par[k] = art[ex_p + k]; }
      }
      var w_vec: array<f32, 6>;
      for (var k = 0u; k < 6u; k = k + 1u) { w_vec[k] = art[ex_c + 6u + k]; }

      let bt_d = rod_s_mtv(rec_base, d_par);
      let s_w = rod_s_mv(rec_base + 72u, w_vec);
      for (var k = 0u; k < 6u; k = k + 1u) { art[ex_c + k] = bt_d[k] + s_w[k]; }

      let q_d = rod_s_mv(rec_base + 108u, d_par);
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
      } else if (anchor_sb_p1 > 0u) {
        let asb = anchor_sb_p1 - 1u;
        let av = tw[asb * 2u].xyz;
        let aw = tw[asb * 2u + 1u].xyz;
        v_par = array<f32, 6>(av.x, av.y, av.z, aw.x, aw.y, aw.z);
      } else if (abs(root_twist_sign) > 0.0 && CTRL_KIND == 3u) {
        let r_q = statF[RF_JOINT + j * 10u + 1u];
        let ax = qrot(r_q, vec3f(0.0, 0.0, 1.0)) * (root_twist_sign * tw_state.y);
        v_par = array<f32, 6>(0.0, 0.0, 0.0, ax.x, ax.y, ax.z);
      }
      let v_par_s = rod_s_shift_twist(v_par, e_off);
      let s_vn = rod_s_mv(rec_base + 72u, v_new);
      for (var k = 0u; k < 6u; k = k + 1u) { art[tw_c + k] = v_par_s[k] + s_vn[k]; }
      tw[csb * 2u] = vec4f(art[tw_c + 0u], art[tw_c + 1u], art[tw_c + 2u], 0.0);
      tw[csb * 2u + 1u] = vec4f(art[tw_c + 3u], art[tw_c + 4u], art[tw_c + 5u], 0.0);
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
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let a = gid.x;
  if (a >= ROD_NA) { return; }

  let j_start = rod_art_jstart(a);
  let j_end = rod_art_jend(a);
  let anchor_sb_p1 = rod_anchor_sb(a);
  let can_sleep = (ROD_SLEEP_ON == 1u) && (anchor_sb_p1 == 0u) && (CTRL_KIND != 3u);

  if (can_sleep && art[A_ROD_SLP + a * 2u + 1u] > 0.5) {
    return;
  }

  let dt = P.dt;
  let tw_end = rod_twist_state_at(P.phase + (f32(P.substep) + 1.5) * dt);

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

    // Sync world poses from newly integrated A_ROD_Q (respecting anchor_body and root twist)
    var xwpj_n: RodXForm;
    if (parent >= 0) {
      let pb = u32(parent);
      let psb = rod_b_scene(pb);
      let p_com = poses[P_BODY + psb * 2u].xyz;
      let p_q = poses[P_BODY + psb * 2u + 1u];
      let p_pos = p_com - qrot(p_q, rod_b_com(pb));
      xwpj_n = rod_xmul(RodXForm(p_pos, p_q), rod_j_xp(j));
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

    let tw_c = A_ROD_TWIST + child * 6u;
    let v_lin = vec3f(art[tw_c], art[tw_c + 1u], art[tw_c + 2u]);
    let v_ang = vec3f(art[tw_c + 3u], art[tw_c + 4u], art[tw_c + 5u]);
    vel[csb * 2u] = vec4f(v_lin, 0.0);
    vel[csb * 2u + 1u] = vec4f(v_ang, 0.0);
    max_lin = max(max_lin, length(v_lin));
    max_ang = max(max_ang, length(v_ang));
  }

  if (can_sleep) {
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
