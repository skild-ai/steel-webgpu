import { ART_MIN, ART_ACCESS, ART_PREPARE_PRE, ART_PREPARE_RESP, ART_PREPARE_DENSE, artPrepareWGSL } from '../artwgsl.js';
import { ROD_M6_PREP_WGSL } from './cable.js';
import { HEADER, BODY } from './common.js';

// Dense rows of the loop closures. SF_LOOP kinds: 0 ball, 1 revolute, 2 fixed, 3 prismatic, 4 damped ball.
// A ball takes one dense slot, every other kind two (linear, then angular). The tape reads the row
// kind from DDIFF + 8: 0 anchor, 1 across a slide axis, 2 across a hinge axis, 3 full orientation.
const loopRowsWGSL = (hasDiffTape) => {
  const tapeMeta = (slot, a, b, kind) =>
    hasDiffTape
      ? `      {
        let ld = A_DENSE + ${slot} * DPS;
        art[ld + DDIFF + 0u] = select(0.0, f32(link_body(u32(pl)) + 1), pl >= 0);
        art[ld + DDIFF + 1u] = f32(link_body(cl) + 1);
        st3(ld + DDIFF + 2u, ${a});
        st3(ld + DDIFF + 5u, ${b});
        art[ld + DDIFF + 8u] = ${kind};
      }
`
      : '';
  const rA = 'select(vec3f(0.0), pm - ld3(lo(u32(pl)) + L_COM), pl >= 0)';
  const rB = 'pm - ld3(lo(cl) + L_COM)';
  return `  for (var i = tid; i < NLOOP; i += WG) {
    let L0 = statF[SF_LOOP + i * 5u];
    let pl = i32(L0.x); let cl = u32(L0.y); let art_id = u32(L0.z);
    let lkind = u32(L0.w + 0.5);
    let two_slots = lkind != 0u;
    var slot = ndc;
    for (var k = 0u; k < i; k++) { slot += select(1u, 2u, statF[SF_LOOP + k * 5u].w > 0.5); }
    if (slot + select(0u, 1u, two_slots) >= MAXDENSE) { continue; }
    var pa = statF[SF_LOOP + i * 5u + 1u].xyz;
    var rp = vec4f(0.0, 0.0, 0.0, 1.0);
    if (pl >= 0) { rp = link_rot(u32(pl)); pa = ld3(lo(u32(pl)) + L_POS) + qrot(rp, pa); }
    let rc = link_rot(cl);
    let pc = ld3(lo(cl) + L_POS) + qrot(rc, statF[SF_LOOP + i * 5u + 2u].xyz);
    let pm = 0.5 * (pa + pc);
    let ai = art_info(art_id);
    var J: array<f32, JDIM>;
    for (var k = 0u; k < JDIM; k++) { J[k] = 0.0; }
    let ex = vec3f(1.0, 0.0, 0.0); let ey = vec3f(0.0, 1.0, 0.0); let ez = vec3f(0.0, 0.0, 1.0);
    // Two directions across the hinge or slide axis, which moves with the parent.
    let ap = qrot(rp, statF[SF_LOOP + i * 5u + 3u].xyz);
    var e1 = cross(ap, ex);
    if (dot(e1, e1) < 1e-6) { e1 = cross(ap, ey); }
    if (lkind == 1u || lkind == 3u) { e1 = normalize(e1); }
    let e2 = cross(ap, e1);
    if (lkind == 3u) {
      add_gen_jac(cl, pm, 1.0, e1, e2, ap, ai.z, &J);
      if (pl >= 0) { add_gen_jac(u32(pl), pm, -1.0, e1, e2, ap, ai.z, &J); }
      let dP = pc - pa;
      put_bilateral(A_DENSE + slot * DPS, art_id, &J, 2u, P.beta * vec3f(dot(e1, dP), dot(e2, dP), 0.0) / P.dt);
${tapeMeta('slot', rA, rB, '1.0')}${
    hasDiffTape
      ? `      { let ld = A_DENSE + slot * DPS; st3(ld + 12u, e1); st3(ld + 15u, e2); st3(ld + 18u, dP); }
`
      : ''
  }    } else {
      add_gen_jac(cl, pm, 1.0, ex, ey, ez, ai.z, &J);
      if (pl >= 0) { add_gen_jac(u32(pl), pm, -1.0, ex, ey, ez, ai.z, &J); }
      put_bilateral(A_DENSE + slot * DPS, art_id, &J, 3u, P.beta * (pc - pa) / P.dt);
${tapeMeta('slot', rA, rB, '0.0')}    }
    if (!two_slots) { continue; }
    let oa = A_DENSE + (slot + 1u) * DPS;
    var Ja: array<f32, JDIM>;
    for (var k = 0u; k < JDIM; k++) { Ja[k] = 0.0; }
    if (lkind == 1u) {
      let ac = qrot(rc, statF[SF_LOOP + i * 5u + 4u].xyz);
      add_gen_ang(cl, 1.0, e1, e2, ai.z, &Ja);
      if (pl >= 0) { add_gen_ang(u32(pl), -1.0, e1, e2, ai.z, &Ja); }
      let err = cross(ap, ac);
      put_bilateral(oa, art_id, &Ja, 2u, P.beta * vec3f(dot(e1, err), dot(e2, err), 0.0) / P.dt);
${tapeMeta('(slot + 1u)', 'e1', 'e2', '2.0')}      continue;
    }
    add_gen_ang(cl, 1.0, ex, ey, ai.z, &Ja);
    var l = i32(cl);
    loop {
      if (l < 0) { break; }
      let ku = u32(l);
      for (var rr = 0u; rr < link_ndof(ku); rr++) { Ja[2u * NDA + link_dof(ku) + rr - ai.z] += dot(ez, ldS(ku, rr).a); }
      l = link_parent(ku);
    }
    if (pl >= 0) {
      add_gen_ang(u32(pl), -1.0, ex, ey, ai.z, &Ja);
      var lp = pl;
      loop {
        if (lp < 0) { break; }
        let ku = u32(lp);
        for (var rr = 0u; rr < link_ndof(ku); rr++) { Ja[2u * NDA + link_dof(ku) + rr - ai.z] -= dot(ez, ldS(ku, rr).a); }
        lp = link_parent(ku);
      }
    }
    if (lkind == 4u) {
      // Relative inertia and damping: an impulse -(I + dt D) w_rel, i.e. rows with compliance 1 / (I + dt D).
      let soft = 1.0 / max(statF[SF_LOOP + i * 5u + 1u].w + P.dt * statF[SF_LOOP + i * 5u + 2u].w, 1e-12);
      put_bilateral(oa, art_id, &Ja, 3u, vec3f(0.0));
      art[oa + 1u] = soft;
      for (var r = 0u; r < 3u; r++) { let eff = art[oa + 5u + r]; art[oa + 5u + r] = eff / (1.0 + soft * eff); }
    } else {
      var qErr = qmul(rc, qconj(qmul(rp, statF[SF_LOOP + i * 5u + 4u])));
      if (qErr.w < 0.0) { qErr = -qErr; }
      put_bilateral(oa, art_id, &Ja, 3u, P.beta * (2.0 * qErr.xyz) / P.dt);
    }
${tapeMeta('(slot + 1u)', 'vec3f(0.0)', 'vec3f(0.0)', '3.0')}  }
`;
};

function defaultsWGSL(C, defs) {
  let s = '';
  for (const [k, v] of Object.entries(defs)) {
    if (C[k] === undefined) {
      s += k.startsWith('F_') ? `const ${k}: f32 = ${Number(v).toExponential()};\n` : `const ${k}: u32 = ${v}u;\n`;
    }
  }
  return s;
}

const PREPARE_DEFAULTS = {
  HERTZ: 0,
  F_CONTACT_HERTZ: 0,
  F_CONTACT_DAMPING: 1,
  DRIVE_SCALED: 0,
  DIFF_TAPE: 0,
  DDIFF: 25,
  SAMPLE_SUBSTEPS: 1,
  SLEEP_MOTION: 0,
  F_SLEEP_MOTION: 0.005,
  A_SLP_POSE: 0,
  SPARSE_TORS: 0,
  DIRECT_CLOSURE: 0,
  NCLOS: 0,
  SF_CLOS: 0,
  MAXTORS: 1,
  A_TORS: 0,
  S_UTORS: 0,
  S_TMEM: 0,
  S_UH_EXT: 0,
  S_WH_EXT: 0,
  S_WH_LIST: 0,
  S_AH_EXT: 0,
  S_AH_LIST: 0,
  S_PACT_CNT: 0,
  S_PACT_LIST: 0,
  S_LINKHIT: 0,
  HAS_CABLES: 0,
  ROD_NA: 0,
  ROD_NB: 0,
  ROD_NCLOS: 0,
  RU_ART: 0,
  RU_JOINT: 0,
  RU_BJ: 0,
  RU_SB: 0,
  RU_ANCHOR: 0,
  RU_CLOS: 0,
  RU_CHUNK_ART: 0,
  RU_CHUNK: 0,
  ROD_NCHUNK: 0,
  ROD_CHUNK_ON: 0,
  ROD_CHUNK_LEVELS: 0,
  ROD_CHUNK_2LVL: 0,
  ROD_ALL_CHUNKED: 0,
  ROD_ALL_SPATIAL: 0,
  ROD_SPLIT_SAME: 1,
  ROD_SLEEP_ON: 0,
  CTRL_KIND: 0,
  A_BF: 0,
  A_ROD_QD: 0,
  A_ROD_VHAT: 0,
  A_ROD_TWIST: 0,
  A_ROD_SLP: 0,
  A_ROD_REC: 0,
  A_ROD_ACC: 0,
  A_ROD_TOUCH: 0,
  A_ROD_RESP: 0,
  A_ROD_RESP_EXACT: 0,
  A_ROD_ACT: 0,
  A_ROD_WGT: 0,
  A_ROD_CHUNK: 0,
  JT_FIXED: 3,
  JT_DISTANCE: 5,
};

// A link that carries a cable clamp needs its response even without contacts.
function markClampAnchors(C, slot) {
  if (!C.ROD_REACTION) return '';
  return `  for (var c = tid; c < ROD_NCLOS; c += WG) {
    let anchor = statU[RU_CLOS + c * 4u + 3u];
    if (anchor > 0u && body_kind(i32(anchor) - 1) == 2u) { atomicMax(&${slot}, 1u); }
  }
  for (var a = tid; a < ROD_NA; a += WG) {
    let anchor = statU[RU_ANCHOR + a * 2u];
    if (anchor > 0u && body_kind(i32(anchor) - 1) == 2u) { atomicMax(&${slot}, 1u); }
  }
`;
}

function prepareFlags(C) {
  const hasArt = (C.NA ?? 1) > 0;
  const hasDirectClos = (C.DIRECT_CLOSURE ?? 0) === 1 && (C.NCLOS ?? 0) > 0;
  const hasLoops = hasArt && (C.DIRECT_CLOSURE ?? 0) === 0 && (C.NLOOP ?? 0) > 0;
  const hasMimics = hasArt && (C.NMIMIC ?? 0) > 0;
  const hasDense = hasArt && ((C.MAXLP ?? 2) > 1 || hasLoops || hasMimics);
  const hasSleep = (C.SLEEP ?? 0) === 1;
  const sleepMotion = hasSleep && (C.SLEEP_MOTION ?? 0) === 1;
  const hasPatch = (C.PATCH ?? 1) === 1;
  const hasExtra = (C.EXTRA ?? 1) === 1;
  const hasTors = (C.TORS ?? 0) === 1;
  const sparseTors = hasTors && (C.SPARSE_TORS ?? 0) === 1;
  const hasAng = (C.ANG ?? 0) === 1;
  const hasAngArt = hasAng && (C.ANG_ART ?? 0) === 1;
  const hasFmode = (C.FMODE ?? 0) > 0;
  const hasCompl = (C.COMPL ?? 0) === 1;
  const hasVlim = hasArt && (C.VLIM_ON ?? 0) === 1;
  const hasVlimFree = (C.VLIM_FREE ?? 0) === 1;
  const hasLongestFirst = (C.LONGEST_FIRST ?? 0) === 1;
  const hasCables = (C.HAS_CABLES ?? 0) === 1;
  const hasRest = (C.REST ?? 1) === 1;
  const hertzOn = (C.HERTZ ?? 0) === 1;
  const hasPrepAmort = (C.PREP_AMORT ?? 0) === 1;
  const hasDiffTape = (C.DIFF_TAPE ?? 0) === 1;
  const ctrlKind = C.CTRL_KIND ?? 0;
  return {
    hasArt,
    hasDirectClos,
    hasLoops,
    hasMimics,
    hasDense,
    hasSleep,
    sleepMotion,
    stationaryDrives: C.A_SLP_TGT !== undefined,
    brakeHistory: C.A_SLP_BRAKE !== undefined,
    hasPatch,
    hasExtra,
    hasTors,
    sparseTors,
    hasAng,
    hasAngArt,
    hasFmode,
    hasCompl,
    hasVlim,
    hasVlimFree,
    hasLongestFirst,
    hasCables,
    hasRest,
    hertzOn,
    hasPrepAmort,
    hasDiffTape,
    ctrlKind,
  };
}

function prepareJumpRopeCtrlWGSL(f) {
  if (f.ctrlKind !== 4) return '';
  return /* wgsl */ `
fn ctrl_f(i: u32) -> f32 {
  return statF[SF_CTRL + (i >> 2u)][i & 3u];
}

fn ctrl_wrap_angle(a: f32) -> f32 {
  return atan2(sin(a), cos(a));
}

fn ctrl_jump_rope_step() {
  let omega = ctrl_f(0u);
  let ramp = max(ctrl_f(1u), 1.0e-6);
  let phase_off = ctrl_f(2u);
  let act_scale = ctrl_f(3u);
  let ref_pos = vec3f(ctrl_f(4u), ctrl_f(5u), ctrl_f(6u));
  let ref_yaw = ctrl_f(7u);
  let duck_fq = u32(ctrl_f(8u));
  let duck_fqd = u32(ctrl_f(9u));
  let n_grip = u32(ctrl_f(11u));
  let H = min(u32(ctrl_f(13u)), 64u);
  let jump_on = ctrl_f(14u) > 0.5;

  let t = max(P.phase + 0.5 * P.frame_dt, 0.0);
  let u = clamp(t / ramp, 0.0, 1.0);
  let s = u * u * (3.0 - 2.0 * u);
  let integral = select(t - 0.5 * ramp, ramp * (u * u * u - 0.5 * u * u * u * u), t <= ramp);
  let theta = phase_off + omega * integral;
  let theta_dot = omega * s;

  let c1 = cos(theta); let s1 = sin(theta);
  let c2 = cos(2.0 * theta); let s2 = sin(2.0 * theta);
  let c3 = cos(3.0 * theta); let s3 = sin(3.0 * theta);
  let c4 = cos(4.0 * theta); let s4 = sin(4.0 * theta);

  // 1. Dual Franka circular swings (14 DOFs, 4-harmonic Fourier with analytic velocity feedforward).
  for (var k = 0u; k < 14u; k++) {
    let dof = u32(ctrl_f(16u + k));
    let b = 30u + k * 9u;
    let a0 = ctrl_f(b + 0u);
    let fc1 = ctrl_f(b + 1u); let fs1 = ctrl_f(b + 2u);
    let fc2 = ctrl_f(b + 3u); let fs2 = ctrl_f(b + 4u);
    let fc3 = ctrl_f(b + 5u); let fs3 = ctrl_f(b + 6u);
    let fc4 = ctrl_f(b + 7u); let fs4 = ctrl_f(b + 8u);
    art[A_TGT + dof] = a0 + fc1 * c1 + fs1 * s1 + fc2 * c2 + fs2 * s2 + fc3 * c3 + fs3 * s3 + fc4 * c4 + fs4 * s4;
    art[A_TGTV + dof] = theta_dot * (
      1.0 * (-fc1 * s1 + fs1 * c1) +
      2.0 * (-fc2 * s2 + fs2 * c2) +
      3.0 * (-fc3 * s3 + fs3 * c3) +
      4.0 * (-fc4 * s4 + fs4 * c4)
    );
  }

  // 2. Closed Franka grippers.
  for (var g = 0u; g < n_grip; g++) {
    let dof = u32(ctrl_f(156u + g));
    art[A_TGT + dof] = ctrl_f(160u + g);
    art[A_TGTV + dof] = 0.0;
  }

  // 3. Roboduck closed-loop jump-rope policy.
  if (!jump_on) {
    for (var k = 0u; k < 14u; k++) {
      let dof = u32(ctrl_f(178u + k));
      art[A_TGT + dof] = ctrl_f(192u + k);
      art[A_TGTV + dof] = 0.0;
    }
    return;
  }

  let jb0 = ctrl_f(234u); let jb1 = ctrl_f(235u); let jb2 = max(ctrl_f(236u), 0.05);
  let jb3 = max(ctrl_f(237u), 0.05); let jb4 = ctrl_f(238u); let jb5 = max(ctrl_f(239u), 0.05);
  let dc = ctrl_wrap_angle(theta - (jb0 + jb1)) / jb2;
  let dl = ctrl_wrap_angle(theta - jb0) / jb3;
  let dt_a = ctrl_wrap_angle(theta - (jb0 + jb4)) / jb5;
  let g_crouch = s * exp(-0.5 * dc * dc);
  let g_launch = s * exp(-0.5 * dl * dl);
  let g_tuck = s * exp(-0.5 * dt_a * dt_a);

  let d_hip = ctrl_f(240u) * g_crouch + ctrl_f(243u) * g_launch + ctrl_f(246u) * g_tuck;
  let d_knee = ctrl_f(241u) * g_crouch + ctrl_f(244u) * g_launch + ctrl_f(247u) * g_tuck;
  let d_ankle = ctrl_f(242u) * g_crouch + ctrl_f(245u) * g_launch + ctrl_f(248u) * g_tuck;
  let head_track = ctrl_f(249u) * s * s1;

  let p = vec3f(art[A_Q + duck_fq], art[A_Q + duck_fq + 1u], art[A_Q + duck_fq + 2u]);
  let q_raw = vec4f(art[A_Q + duck_fq + 3u], art[A_Q + duck_fq + 4u], art[A_Q + duck_fq + 5u], art[A_Q + duck_fq + 6u]);
  let quat = q_raw / max(length(q_raw), 1.0e-8);
  let q_inv = qconj(quat);
  let hy = 0.5 * ref_yaw;
  let ref_q_inv = vec4f(0.0, 0.0, -sin(hy), cos(hy));

  let pos_rel = qrot(ref_q_inv, p - ref_pos);
  let g_body = qrot(q_inv, vec3f(0.0, 0.0, -1.0));
  let fwd_rel = qrot(qmul(ref_q_inv, quat), vec3f(1.0, 0.0, 0.0));
  let v_w = vec3f(art[A_QD + duck_fqd], art[A_QD + duck_fqd + 1u], art[A_QD + duck_fqd + 2u]);
  let w_w = vec3f(art[A_QD + duck_fqd + 3u], art[A_QD + duck_fqd + 4u], art[A_QD + duck_fqd + 5u]);
  let v_body = qrot(q_inv, v_w);
  let w_body = qrot(q_inv, w_w);

  let lhr = art[A_Q + u32(ctrl_f(164u + 1u))] - ctrl_f(192u + 1u);
  let lhp = art[A_Q + u32(ctrl_f(164u + 2u))] - ctrl_f(192u + 2u);
  let lk  = art[A_Q + u32(ctrl_f(164u + 3u))] - ctrl_f(192u + 3u);
  let la  = art[A_Q + u32(ctrl_f(164u + 4u))] - ctrl_f(192u + 4u);
  let rhr = art[A_Q + u32(ctrl_f(164u + 10u))] - ctrl_f(192u + 10u);
  let rhp = art[A_Q + u32(ctrl_f(164u + 11u))] - ctrl_f(192u + 11u);
  let rk  = art[A_Q + u32(ctrl_f(164u + 12u))] - ctrl_f(192u + 12u);
  let ra  = art[A_Q + u32(ctrl_f(164u + 13u))] - ctrl_f(192u + 13u);

  var obs: array<f32, 24>;
  obs[0] = pos_rel.x * 2.0;  obs[1] = pos_rel.y * 2.0;  obs[2] = pos_rel.z * 3.0;
  obs[3] = g_body.x;         obs[4] = g_body.y;         obs[5] = g_body.z + 1.0;
  obs[6] = fwd_rel.y;
  obs[7] = v_body.x * 0.5;   obs[8] = v_body.y * 0.5;   obs[9] = v_body.z * 0.5;
  obs[10] = w_body.x * 0.25; obs[11] = w_body.y * 0.25; obs[12] = w_body.z * 0.25;
  obs[13] = s1; obs[14] = c1; obs[15] = s2; obs[16] = c2; obs[17] = s;
  obs[18] = 0.5 * (lhp - rhp);
  obs[19] = 0.5 * (lk + rk);
  obs[20] = 0.5 * (la + ra);
  obs[21] = 0.5 * (lhr - rhr);
  obs[22] = 0.5 * (lhp + rhp);
  obs[23] = 0.5 * (lk - rk);

  let w1_off = 250u;
  let b1_off = w1_off + H * 24u;
  let w2_off = b1_off + H;
  let b2_off = w2_off + 14u * H;

  var hid: array<f32, 64>;
  for (var j = 0u; j < H; j++) {
    var acc = ctrl_f(b1_off + j);
    let row = w1_off + j * 24u;
    for (var i = 0u; i < 24u; i++) {
      acc += ctrl_f(row + i) * obs[i];
    }
    hid[j] = tanh(acc);
  }

  for (var k = 0u; k < 14u; k++) {
    var acc = ctrl_f(b2_off + k);
    let row = w2_off + k * H;
    for (var j = 0u; j < H; j++) {
      acc += ctrl_f(row + j) * hid[j];
    }
    let delta = act_scale * tanh(acc);
    var base_off = 0.0;
    if (k == 2u) { base_off = d_hip; }
    else if (k == 3u) { base_off = d_knee; }
    else if (k == 4u) { base_off = d_ankle; }
    else if (k == 5u) { base_off = head_track; }
    else if (k == 6u) { base_off = -0.7 * head_track; }
    else if (k == 11u) { base_off = -d_hip; }
    else if (k == 12u) { base_off = d_knee; }
    else if (k == 13u) { base_off = d_ankle; }
    let dof = u32(ctrl_f(178u + k));
    let raw = ctrl_f(192u + k) + base_off + delta;
    art[A_TGT + dof] = clamp(raw, ctrl_f(206u + k), ctrl_f(220u + k));
    art[A_TGTV + dof] = 0.0;
  }
}
`;
}

function prepareRodSplitWGSL(C, useSchedHit = false) {
  if (!C.HAS_CABLES) return '';
  const hitAt = (idx) => (useSchedHit ? `sched[S_LINKHIT + ${idx}]` : `wlinkhit[${idx}]`);
  if ((C.ROD_ALL_SPATIAL ?? 0) === 1) {
    return (
      ROD_M6_PREP_WGSL +
      /* wgsl */ `
// Zero-subgroup, zero-spill RodM6 1-thread-per-chunk split response builder (2 barriers after weight pass).
fn rod_build_split_response(tid: u32) {
  for (var cl = tid; cl < ROD_NCLOS; cl += WG) {
    let cb = statU[RU_CLOS + cl * 4u + 1u];
    atomicOr(&${hitAt('statU[RU_SB + cb]')}, 2u);
  }
  ${useSchedHit ? 'storageBarrier(); ' : ''}workgroupBarrier();
  for (var a = tid; a < ROD_NA; a += WG) {
    let j_start = statU[RU_ART + a * 4u];
    let j_end = statU[RU_ART + a * 4u + 1u];
    var top_act = 0.0;
    var top_pen = 0.0;
    for (var j = j_start; j < j_end; j++) {
      let child = statU[RU_JOINT + j * 8u + 3u];
      art[A_ROD_ACC + child * 48u] = 0.0;
      art[A_ROD_ACC + child * 48u + 1u] = 0.0;
      let hit = atomicLoad(&${hitAt('statU[RU_SB + child]')});
      if (hit != 0u) {
        top_act = max(top_act, art[A_ROD_ACT + child]);
        top_pen = max(top_pen, f32(hit >> 2u) * 1.0e-6);
      }
    }
    var any_hit = false;
    for (var jj = j_end; jj > j_start; jj--) {
      let j = jj - 1u;
      let parent = i32(statU[RU_JOINT + j * 8u + 2u]) - 1;
      let child = statU[RU_JOINT + j * 8u + 3u];
      let hit = atomicLoad(&${hitAt('statU[RU_SB + child]')});
      var w_b = 1.0;
      if (hit != 0u) {
        let act_f = select(0.0, select(art[A_ROD_ACT + child], top_act, (hit & 2u) != 0u) / top_act, top_act > 0.0);
        let pen_m = f32(hit >> 2u) * 1.0e-6;
        let pen_f = select(0.0, pen_m / max(top_pen, 0.002), pen_m > 0.0);
        let urgency = select(max(act_f, pen_f), 1.0, (hit & 2u) != 0u);
        w_b = 1.0 + round(15.0 * clamp(urgency, 0.0, 1.0));
      }
      art[A_ROD_WGT + child] = w_b;
      let share = select(0.0, w_b, hit != 0u) + art[A_ROD_ACC + child * 48u];
      art[A_ROD_ACC + child * 48u + 1u] = share;
      if (share > 0.5) { any_hit = true; }
      if (parent >= 0) {
        art[A_ROD_ACC + u32(parent) * 48u] += share;
      }
    }
    art[A_ROD_TOUCH + a] = select(0.0, 1.0, any_hit);
  }
  storageBarrier(); workgroupBarrier();

  let need_exact = (HERTZ == 1u) || (ROD_SPLIT_SAME == 0u);
${
  C.ROD_CHUNK_ON
    ? /* wgsl */ `
  var ch_act = false;
  var ch_lo = 0u;
  var ch_hi = 0u;
  var ch_idx = 0u;
  var ch_cnt = 0u;
  if (tid < ROD_NCHUNK) {
    let co = RU_CHUNK + tid * 4u;
    let a = statU[co];
    if (art[A_ROD_TOUCH + a] > 0.5) {
      ch_act = true;
      ch_lo = statU[co + 1u];
      ch_hi = statU[co + 2u];
      let cmeta = statU[co + 3u];
      ch_idx = cmeta & 0xffffu;
      ch_cnt = cmeta >> 16u;
    }
  }
  // Phase 1: chunk 0 writes final responses [ch_lo..ch_hi]; interior chunks 1..cm-2 write local response at ch_hi.
  if (ch_act && (ch_idx + 1u < ch_cnt)) {
    var Rs = rm6_zero();
    var Re = rm6_zero();
    for (var j = ch_lo; j <= ch_hi; j++) {
      let child = statU[RU_JOINT + j * 8u + 3u];
      let dc = statU[RU_JOINT + j * 8u + 5u];
      let rec_base = A_ROD_REC + j * 148u;
      var SW = rm6_zero();
      if (dc > 0u) { SW = rm6_load(rec_base + 36u); }
      let wgt = max(art[A_ROD_ACC + child * 48u + 1u], 1.0);
      if (j > ch_lo) {
        let B = rm6_load(rec_base);
        Rs = rm6_conj_add(B, Rs, rm6_scale(SW, -wgt));
        if (need_exact) { Re = rm6_conj_add(B, Re, rm6_neg(SW)); }
      } else {
        Rs = rm6_sym(rm6_scale(SW, -wgt));
        if (need_exact) { Re = rm6_sym(rm6_neg(SW)); }
      }
      if (ch_idx == 0u || j == ch_hi) {
        rm6_store(A_ROD_RESP + child * 36u, Rs);
        if (need_exact) { rm6_store(A_ROD_RESP_EXACT + child * 36u, Re); }
      }
    }
  }
  storageBarrier(); workgroupBarrier();

  // Phase 2: 1 thread per touched chunked cable propagates boundary responses across chunks 1..cm-2.
  for (var a = tid; a < ROD_NA; a += WG) {
    if (art[A_ROD_TOUCH + a] <= 0.5) { continue; }
    let c0 = statU[RU_CHUNK_ART + a * 2u];
    let cm = statU[RU_CHUNK_ART + a * 2u + 1u];
    if (cm < 3u) { continue; }
    let prev_b = statU[RU_JOINT + statU[RU_CHUNK + c0 * 4u + 2u] * 8u + 3u];
    var R_prev = rm6_load(A_ROD_RESP + prev_b * 36u);
    var Re_prev = rm6_zero();
    if (need_exact) { Re_prev = rm6_load(A_ROD_RESP_EXACT + prev_b * 36u); }
    for (var k = 1u; k + 1u < cm; k++) {
      let ck = c0 + k;
      let end_b = statU[RU_JOINT + statU[RU_CHUNK + ck * 4u + 2u] * 8u + 3u];
      let P0 = rm6_load(A_ROD_CHUNK + ck * 36u);
      R_prev = rm6_conj_add(P0, R_prev, rm6_load(A_ROD_RESP + end_b * 36u));
      rm6_store(A_ROD_RESP + end_b * 36u, R_prev);
      if (need_exact) {
        Re_prev = rm6_conj_add(P0, Re_prev, rm6_load(A_ROD_RESP_EXACT + end_b * 36u));
        rm6_store(A_ROD_RESP_EXACT + end_b * 36u, Re_prev);
      }
    }
  }
  storageBarrier(); workgroupBarrier();

  // Phase 3: parallel per-chunk finish for chunks 1..cm-1 (interior chunks stop at ch_hi - 1).
  if (ch_act && ch_idx > 0u) {
    let j_end_p3 = select(ch_hi, ch_hi + 1u, ch_idx + 1u == ch_cnt);
    let prev_ch = statU[RU_JOINT + (ch_lo - 1u) * 8u + 3u];
    var prev_Rs = rm6_load(A_ROD_RESP + prev_ch * 36u);
    var prev_Re = rm6_zero();
    if (need_exact) { prev_Re = rm6_load(A_ROD_RESP_EXACT + prev_ch * 36u); }
    for (var j = ch_lo; j < j_end_p3; j++) {
      let child = statU[RU_JOINT + j * 8u + 3u];
      let dc = statU[RU_JOINT + j * 8u + 5u];
      let rec_base = A_ROD_REC + j * 148u;
      let B = rm6_load(rec_base);
      var SW = rm6_zero();
      if (dc > 0u) { SW = rm6_load(rec_base + 36u); }
      let wgt = max(art[A_ROD_ACC + child * 48u + 1u], 1.0);
      prev_Rs = rm6_conj_add(B, prev_Rs, rm6_scale(SW, -wgt));
      rm6_store(A_ROD_RESP + child * 36u, prev_Rs);
      if (need_exact) {
        prev_Re = rm6_conj_add(B, prev_Re, rm6_neg(SW));
        rm6_store(A_ROD_RESP_EXACT + child * 36u, prev_Re);
      }
    }
  }
`
    : ''
}${
        (C.ROD_CHUNK_ON ?? 0) === 1 && (C.ROD_ALL_CHUNKED ?? 0) === 1
          ? ''
          : /* wgsl */ `
  for (var a = tid; a < ROD_NA; a += WG) {
    if (art[A_ROD_TOUCH + a] <= 0.5) { continue; }
${C.ROD_CHUNK_ON ? '    if (statU[RU_CHUNK_ART + a * 2u + 1u] >= 2u) { continue; }\n' : ''}    let j_start = statU[RU_ART + a * 4u];
    let j_end = statU[RU_ART + a * 4u + 1u];
    var prev_child: i32 = -1;
    var prev_Rs = rm6_zero();
    var prev_Re = rm6_zero();
    for (var j = j_start; j < j_end; j++) {
      let parent = i32(statU[RU_JOINT + j * 8u + 2u]) - 1;
      let child = statU[RU_JOINT + j * 8u + 3u];
      let dc = statU[RU_JOINT + j * 8u + 5u];
      let rec_base = A_ROD_REC + j * 148u;
      var SW = rm6_zero();
      if (dc > 0u) { SW = rm6_load(rec_base + 36u); }
      let wgt = max(art[A_ROD_ACC + child * 48u + 1u], 1.0);
      var Rs = rm6_sym(rm6_scale(SW, -wgt));
      var Re = rm6_sym(rm6_neg(SW));
      if (parent >= 0) {
        let B = rm6_load(rec_base);
        var Rp = prev_Rs;
        if (parent != prev_child) { Rp = rm6_load(A_ROD_RESP + u32(parent) * 36u); }
        Rs = rm6_conj_add(B, Rp, rm6_scale(SW, -wgt));
        if (need_exact) {
          var Rep = prev_Re;
          if (parent != prev_child) { Rep = rm6_load(A_ROD_RESP_EXACT + u32(parent) * 36u); }
          Re = rm6_conj_add(B, Rep, rm6_neg(SW));
        }
      }
      prev_Rs = Rs;
      rm6_store(A_ROD_RESP + child * 36u, prev_Rs);
      if (need_exact) {
        prev_Re = Re;
        rm6_store(A_ROD_RESP_EXACT + child * 36u, prev_Re);
      }
      prev_child = i32(child);
    }
  }
`
      }
  storageBarrier(); workgroupBarrier();
  for (var i = tid; i < ROD_NB * 36u; i += WG) {
    let w_b = art[A_ROD_WGT + i / 36u];
    if (w_b > 1.0) { art[A_ROD_RESP + i] /= w_b; }
  }
  storageBarrier(); workgroupBarrier();
}
`
    );
  }
  const hitBody = useSchedHit
    ? {
        or: 'atomicOr(&sched[S_LINKHIT + statU[RU_SB + cb]], 2u);',
        load: 'atomicLoad(&sched[S_LINKHIT + statU[RU_SB + child]])',
        bar: 'storageBarrier(); workgroupBarrier();',
      }
    : {
        or: 'atomicOr(&wlinkhit[statU[RU_SB + cb]], 2u);',
        load: 'atomicLoad(&wlinkhit[statU[RU_SB + child]])',
        bar: 'workgroupBarrier();',
      };
  if (C.SG32) {
    return /* wgsl */ `
struct RodPRow6 { lo: vec3f, hi: vec3f };
fn rod_p_r6_zero() -> RodPRow6 { return RodPRow6(vec3f(0.0), vec3f(0.0)); }
fn rod_p_r6_load(base: u32) -> RodPRow6 {
  return RodPRow6(
    vec3f(art[base + 0u], art[base + 1u], art[base + 2u]),
    vec3f(art[base + 3u], art[base + 4u], art[base + 5u]),
  );
}
fn rod_p_r6_store(base: u32, m: RodPRow6) {
  art[base + 0u] = m.lo.x; art[base + 1u] = m.lo.y; art[base + 2u] = m.lo.z;
  art[base + 3u] = m.hi.x; art[base + 4u] = m.hi.y; art[base + 5u] = m.hi.z;
}
fn rod_p_r6_get(m: RodPRow6, idx: u32) -> f32 {
  let lv = select(select(m.lo.z, m.lo.y, idx == 1u), m.lo.x, idx == 0u);
  let hv = select(select(m.hi.z, m.hi.y, idx == 4u), m.hi.x, idx == 3u);
  return select(hv, lv, idx < 3u);
}
fn rod_p_r6_matmul(a: RodPRow6, b: RodPRow6, bl: u32) -> RodPRow6 {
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
  return RodPRow6(lo, hi);
}
fn rod_p_r6_transpose(a: RodPRow6, r: u32, bl: u32) -> RodPRow6 {
  let v0 = rod_p_r6_get(a, r);
  let v1 = subgroupShuffle(rod_p_r6_get(a, (r + 1u) % 6u), bl + (r + 5u) % 6u);
  let v2 = subgroupShuffle(rod_p_r6_get(a, (r + 2u) % 6u), bl + (r + 4u) % 6u);
  let v3 = subgroupShuffle(rod_p_r6_get(a, (r + 3u) % 6u), bl + (r + 3u) % 6u);
  let v4 = subgroupShuffle(rod_p_r6_get(a, (r + 4u) % 6u), bl + (r + 2u) % 6u);
  let v5 = subgroupShuffle(rod_p_r6_get(a, (r + 5u) % 6u), bl + (r + 1u) % 6u);
  let v = RodPRow6(vec3f(v0, v1, v2), vec3f(v3, v4, v5));
  return RodPRow6(
    vec3f(rod_p_r6_get(v, r), rod_p_r6_get(v, (r + 5u) % 6u), rod_p_r6_get(v, (r + 4u) % 6u)),
    vec3f(rod_p_r6_get(v, (r + 3u) % 6u), rod_p_r6_get(v, (r + 2u) % 6u), rod_p_r6_get(v, (r + 1u) % 6u)),
  );
}
fn rod_p_r6_sym(m: RodPRow6, r: u32, bl: u32) -> RodPRow6 {
  let mt = rod_p_r6_transpose(m, r, bl);
  return RodPRow6(0.5 * (m.lo + mt.lo), 0.5 * (m.hi + mt.hi));
}
fn rod_p_r6_sw(rec_base: u32, dc: u32, r: u32, bl: u32) -> RodPRow6 {
  if (dc == 0u) { return rod_p_r6_zero(); }
  let rowW = rod_p_r6_load(rec_base + 36u + r * 6u);
  if (dc == 6u) {
    let half = select(0u, 3u, r >= 3u);
    let so = rec_base + 72u + r * 6u + half;
    let s0 = art[so]; let s1 = art[so + 1u]; let s2 = art[so + 2u];
    let lo = fma(vec3f(s2), subgroupShuffle(rowW.lo, bl + half + 2u),
             fma(vec3f(s1), subgroupShuffle(rowW.lo, bl + half + 1u),
                 s0 * subgroupShuffle(rowW.lo, bl + half)));
    let hi = fma(vec3f(s2), subgroupShuffle(rowW.hi, bl + half + 2u),
             fma(vec3f(s1), subgroupShuffle(rowW.hi, bl + half + 1u),
                 s0 * subgroupShuffle(rowW.hi, bl + half)));
    return RodPRow6(lo, hi);
  }
  return rod_p_r6_matmul(rod_p_r6_load(rec_base + 72u + r * 6u), rowW, bl);
}

fn rod_build_split_response(tid: u32) {
  for (var cl = tid; cl < ROD_NCLOS; cl += WG) {
    let cb = statU[RU_CLOS + cl * 4u + 1u];
    ${hitBody.or}
  }
  ${hitBody.bar}
  for (var a = tid; a < ROD_NA; a += WG) {
    let j_start = statU[RU_ART + a * 4u];
    let j_end = statU[RU_ART + a * 4u + 1u];
    var top_act = 0.0;
    var top_pen = 0.0;
    for (var j = j_start; j < j_end; j++) {
      let child = statU[RU_JOINT + j * 8u + 3u];
      art[A_ROD_ACC + child * 48u] = 0.0;
      art[A_ROD_ACC + child * 48u + 1u] = 0.0;
      let hit = ${hitBody.load};
      if (hit != 0u) {
        top_act = max(top_act, art[A_ROD_ACT + child]);
        top_pen = max(top_pen, f32(hit >> 2u) * 1.0e-6);
      }
    }
    var any_hit = false;
    for (var jj = j_end; jj > j_start; jj--) {
      let j = jj - 1u;
      let parent = i32(statU[RU_JOINT + j * 8u + 2u]) - 1;
      let child = statU[RU_JOINT + j * 8u + 3u];
      let hit = ${hitBody.load};
      var w_b = 1.0;
      if (hit != 0u) {
        let act_f = select(0.0, select(art[A_ROD_ACT + child], top_act, (hit & 2u) != 0u) / top_act, top_act > 0.0);
        let pen_m = f32(hit >> 2u) * 1.0e-6;
        let pen_f = select(0.0, pen_m / max(top_pen, 0.002), pen_m > 0.0);
        let urgency = select(max(act_f, pen_f), 1.0, (hit & 2u) != 0u);
        w_b = 1.0 + round(15.0 * clamp(urgency, 0.0, 1.0));
      }
      art[A_ROD_WGT + child] = w_b;
      let share = select(0.0, w_b, hit != 0u) + art[A_ROD_ACC + child * 48u];
      art[A_ROD_ACC + child * 48u + 1u] = share;
      if (share > 0.5) { any_hit = true; }
      if (parent >= 0) {
        art[A_ROD_ACC + u32(parent) * 48u] += share;
      }
    }
    art[A_ROD_TOUCH + a] = select(0.0, 1.0, any_hit);
  }
  storageBarrier(); workgroupBarrier();

  let sg_idx = tid >> 5u;
  let sg_lane = tid & 31u;
  let slot = sg_lane / 6u;
  let r = sg_lane - slot * 6u;
  let bl = slot * 6u;
  let cables_per_wave = (WG >> 5u) * 5u;
  let need_exact = (HERTZ == 1u) || (ROD_SPLIT_SAME == 0u);
  if (slot < 5u) {
    for (var a = sg_idx * 5u + slot; a < ROD_NA; a += cables_per_wave) {
      if (art[A_ROD_TOUCH + a] <= 0.5) { continue; }
      let j_start = statU[RU_ART + a * 4u];
      let j_end = statU[RU_ART + a * 4u + 1u];
      var prev_child: i32 = -1;
      var prev_Rs = rod_p_r6_zero();
      var prev_Re = rod_p_r6_zero();
      for (var j = j_start; j < j_end; j++) {
        let parent = i32(statU[RU_JOINT + j * 8u + 2u]) - 1;
        let child = statU[RU_JOINT + j * 8u + 3u];
        let dc = statU[RU_JOINT + j * 8u + 5u];
        let rec_base = A_ROD_REC + j * 148u;
        let rowSW = rod_p_r6_sw(rec_base, dc, r, bl);
        let wgt = max(art[A_ROD_ACC + child * 48u + 1u], 1.0);
        var rowRs = RodPRow6(-wgt * rowSW.lo, -wgt * rowSW.hi);
        var rowRe = RodPRow6(-rowSW.lo, -rowSW.hi);
        if (parent >= 0) {
          let rowB = rod_p_r6_load(rec_base + r * 6u);
          let rowBT = rod_p_r6_transpose(rowB, r, bl);
          var rowRp = prev_Rs;
          if (parent != prev_child) { rowRp = rod_p_r6_load(A_ROD_RESP + u32(parent) * 36u + r * 6u); }
          let rowBtRpB = rod_p_r6_matmul(rod_p_r6_matmul(rowBT, rowRp, bl), rowB, bl);
          rowRs = RodPRow6(rowBtRpB.lo - wgt * rowSW.lo, rowBtRpB.hi - wgt * rowSW.hi);
          if (need_exact) {
            var rowRep = prev_Re;
            if (parent != prev_child) { rowRep = rod_p_r6_load(A_ROD_RESP_EXACT + u32(parent) * 36u + r * 6u); }
            let rowBtReB = rod_p_r6_matmul(rod_p_r6_matmul(rowBT, rowRep, bl), rowB, bl);
            rowRe = RodPRow6(rowBtReB.lo - rowSW.lo, rowBtReB.hi - rowSW.hi);
          }
        }
        let rowRsSym = rod_p_r6_sym(rowRs, r, bl);
        rod_p_r6_store(A_ROD_RESP + child * 36u + r * 6u, rowRsSym);
        prev_Rs = rowRsSym;
        if (need_exact) {
          let rowReSym = rod_p_r6_sym(rowRe, r, bl);
          rod_p_r6_store(A_ROD_RESP_EXACT + child * 36u + r * 6u, rowReSym);
          prev_Re = rowReSym;
        }
        prev_child = i32(child);
      }
    }
  }
  storageBarrier(); workgroupBarrier();
  for (var i = tid; i < ROD_NB * 36u; i += WG) {
    let w_b = art[A_ROD_WGT + i / 36u];
    if (w_b > 1.0) { art[A_ROD_RESP + i] /= w_b; }
  }
  storageBarrier(); workgroupBarrier();
}
`;
  }
  return /* wgsl */ `
var<workgroup> wRodMat: array<f32, 360>;
var<workgroup> wRodMaxAtomic: atomic<u32>;
var<workgroup> wRodMaxVal: u32;

fn rod_p_matmul(active60: bool, slot: u32, r: u32, rowA: array<f32, 6>, rowB: array<f32, 6>) -> array<f32, 6> {
  let mb = slot * 36u;
  if (active60) {
    for (var c = 0u; c < 6u; c++) { wRodMat[mb + r * 6u + c] = rowB[c]; }
  }
  workgroupBarrier();
  var out: array<f32, 6>;
  if (active60) {
    for (var c = 0u; c < 6u; c++) {
      var s = 0.0;
      for (var k = 0u; k < 6u; k++) { s = fma(rowA[k], wRodMat[mb + k * 6u + c], s); }
      out[c] = s;
    }
  }
  workgroupBarrier();
  return out;
}

fn rod_p_transpose(active60: bool, slot: u32, r: u32, rowA: array<f32, 6>) -> array<f32, 6> {
  let mb = slot * 36u;
  if (active60) {
    for (var c = 0u; c < 6u; c++) { wRodMat[mb + r * 6u + c] = rowA[c]; }
  }
  workgroupBarrier();
  var out: array<f32, 6>;
  if (active60) {
    for (var c = 0u; c < 6u; c++) { out[c] = wRodMat[mb + c * 6u + r]; }
  }
  workgroupBarrier();
  return out;
}

fn rod_p_matmul_AT(active60: bool, slot: u32, r: u32, rowA: array<f32, 6>, rowB: array<f32, 6>) -> array<f32, 6> {
  let rowAT = rod_p_transpose(active60, slot, r, rowA);
  return rod_p_matmul(active60, slot, r, rowAT, rowB);
}

fn rod_p_symmetrize(active60: bool, slot: u32, r: u32, rowM: array<f32, 6>) -> array<f32, 6> {
  let rowMT = rod_p_transpose(active60, slot, r, rowM);
  var out: array<f32, 6>;
  if (active60) {
    for (var c = 0u; c < 6u; c++) { out[c] = 0.5 * (rowM[c] + rowMT[c]); }
  }
  return out;
}

fn rod_build_split_response(tid: u32) {
  for (var cl = tid; cl < ROD_NCLOS; cl += WG) {
    let cb = statU[RU_CLOS + cl * 4u + 1u];
    ${hitBody.or}
  }
  ${hitBody.bar}
  for (var a = tid; a < ROD_NA; a += WG) {
    let j_start = statU[RU_ART + a * 4u];
    let j_end = statU[RU_ART + a * 4u + 1u];
    var top_act = 0.0;
    var top_pen = 0.0;
    for (var j = j_start; j < j_end; j++) {
      let child = statU[RU_JOINT + j * 8u + 3u];
      art[A_ROD_ACC + child * 48u] = 0.0;
      art[A_ROD_ACC + child * 48u + 1u] = 0.0;
      let hit = ${hitBody.load};
      if (hit != 0u) {
        top_act = max(top_act, art[A_ROD_ACT + child]);
        top_pen = max(top_pen, f32(hit >> 2u) * 1.0e-6);
      }
    }
    var any_hit = false;
    for (var jj = j_end; jj > j_start; jj--) {
      let j = jj - 1u;
      let parent = i32(statU[RU_JOINT + j * 8u + 2u]) - 1;
      let child = statU[RU_JOINT + j * 8u + 3u];
      let hit = ${hitBody.load};
      var w_b = 1.0;
      if (hit != 0u) {
        let act_f = select(0.0, select(art[A_ROD_ACT + child], top_act, (hit & 2u) != 0u) / top_act, top_act > 0.0);
        let pen_m = f32(hit >> 2u) * 1.0e-6;
        let pen_f = select(0.0, pen_m / max(top_pen, 0.002), pen_m > 0.0);
        let urgency = select(max(act_f, pen_f), 1.0, (hit & 2u) != 0u);
        w_b = 1.0 + round(15.0 * clamp(urgency, 0.0, 1.0));
      }
      art[A_ROD_WGT + child] = w_b;
      let share = select(0.0, w_b, hit != 0u) + art[A_ROD_ACC + child * 48u];
      art[A_ROD_ACC + child * 48u + 1u] = share;
      if (share > 0.5) { any_hit = true; }
      if (parent >= 0) {
        art[A_ROD_ACC + u32(parent) * 48u] += share;
      }
    }
    art[A_ROD_TOUCH + a] = select(0.0, 1.0, any_hit);
  }
  storageBarrier(); workgroupBarrier();
  let active60 = tid < 60u;
  let slot = tid / 6u;
  let r = tid % 6u;
  let need_exact = (HERTZ == 1u) || (ROD_SPLIT_SAME == 0u);
  for (var a_base = 0u; a_base < ROD_NA; a_base += 10u) {
    let a = a_base + slot;
    var j_start = 0u;
    var j_end = 0u;
    var is_act = false;
    if (active60 && a < ROD_NA && art[A_ROD_TOUCH + a] > 0.5) {
      j_start = statU[RU_ART + a * 4u];
      j_end = statU[RU_ART + a * 4u + 1u];
      is_act = j_end > j_start;
    }
    let j_len = select(0u, j_end - j_start, is_act);
    if (tid == 0u) { atomicStore(&wRodMaxAtomic, 0u); }
    workgroupBarrier();
    if (is_act && r == 0u) { atomicMax(&wRodMaxAtomic, j_len); }
    workgroupBarrier();
    if (tid == 0u) { wRodMaxVal = atomicLoad(&wRodMaxAtomic); }
    let max_len = workgroupUniformLoad(&wRodMaxVal);
    for (var step = 0u; step < max_len; step++) {
      let valid = is_act && (step < j_len);
      var parent = -1;
      var child = 0u;
      var rowB: array<f32, 6>;
      var rowW: array<f32, 6>;
      var rowS: array<f32, 6>;
      var rowRp: array<f32, 6>;
      var rowRep: array<f32, 6>;
      var wgt = 1.0;
      if (valid) {
        let j = j_start + step;
        parent = i32(statU[RU_JOINT + j * 8u + 2u]) - 1;
        child = statU[RU_JOINT + j * 8u + 3u];
        let rec_base = A_ROD_REC + j * 148u;
        for (var c = 0u; c < 6u; c++) {
          rowB[c] = art[rec_base + r * 6u + c];
          rowW[c] = art[rec_base + 36u + r * 6u + c];
          rowS[c] = art[rec_base + 72u + r * 6u + c];
        }
        if (parent >= 0) {
          let resp_p = A_ROD_RESP + u32(parent) * 36u;
          for (var c = 0u; c < 6u; c++) { rowRp[c] = art[resp_p + r * 6u + c]; }
          if (need_exact) {
            let ex_p = A_ROD_RESP_EXACT + u32(parent) * 36u;
            for (var c = 0u; c < 6u; c++) { rowRep[c] = art[ex_p + r * 6u + c]; }
          }
        }
        wgt = max(art[A_ROD_ACC + child * 48u + 1u], 1.0);
      }
      let rowSW = rod_p_matmul(active60, slot, r, rowS, rowW);
      let rowBtRp = rod_p_matmul_AT(active60, slot, r, rowB, rowRp);
      let rowBtRpB = rod_p_matmul(active60, slot, r, rowBtRp, rowB);
      var rowRs: array<f32, 6>;
      if (valid) {
        for (var c = 0u; c < 6u; c++) {
          rowRs[c] = select(0.0, rowBtRpB[c], parent >= 0) - wgt * rowSW[c];
        }
      }
      let rowRsSym = rod_p_symmetrize(active60, slot, r, rowRs);
      if (valid) {
        let resp_c = A_ROD_RESP + child * 36u;
        for (var c = 0u; c < 6u; c++) { art[resp_c + r * 6u + c] = rowRsSym[c]; }
      }
      if (need_exact) {
        let rowBtRe = rod_p_matmul_AT(active60, slot, r, rowB, rowRep);
        let rowBtReB = rod_p_matmul(active60, slot, r, rowBtRe, rowB);
        var rowRe: array<f32, 6>;
        if (valid) {
          for (var c = 0u; c < 6u; c++) {
            rowRe[c] = select(0.0, rowBtReB[c], parent >= 0) - rowSW[c];
          }
        }
        let rowReSym = rod_p_symmetrize(active60, slot, r, rowRe);
        if (valid) {
          let ex_c = A_ROD_RESP_EXACT + child * 36u;
          for (var c = 0u; c < 6u; c++) { art[ex_c + r * 6u + c] = rowReSym[c]; }
        }
      }
    }
  }
  storageBarrier(); workgroupBarrier();
  for (var i = tid; i < ROD_NB * 36u; i += WG) {
    let w_b = art[A_ROD_WGT + i / 36u];
    if (w_b > 1.0) { art[A_ROD_RESP + i] /= w_b; }
  }
  storageBarrier(); workgroupBarrier();
}
`;
}

function prepareBodyRespWGSL(f, C, includeUnsplit = true) {
  const { hasArt, hasCables } = f;
  return /* wgsl */ `
${
  hasCables
    ? `fn rod_mat6_vec(base: u32, v0: vec3f, v1: vec3f) -> array<vec3f, 2> {
  let x0 = v0.x; let x1 = v0.y; let x2 = v0.z; let x3 = v1.x; let x4 = v1.y; let x5 = v1.z;
  let o0 = fma(art[base + 0u], x0, fma(art[base + 1u], x1, fma(art[base + 2u], x2, fma(art[base + 3u], x3, fma(art[base + 4u], x4, art[base + 5u] * x5)))));
  let o1 = fma(art[base + 6u], x0, fma(art[base + 7u], x1, fma(art[base + 8u], x2, fma(art[base + 9u], x3, fma(art[base + 10u], x4, art[base + 11u] * x5)))));
  let o2 = fma(art[base + 12u], x0, fma(art[base + 13u], x1, fma(art[base + 14u], x2, fma(art[base + 15u], x3, fma(art[base + 16u], x4, art[base + 17u] * x5)))));
  let o3 = fma(art[base + 18u], x0, fma(art[base + 19u], x1, fma(art[base + 20u], x2, fma(art[base + 21u], x3, fma(art[base + 22u], x4, art[base + 23u] * x5)))));
  let o4 = fma(art[base + 24u], x0, fma(art[base + 25u], x1, fma(art[base + 26u], x2, fma(art[base + 27u], x3, fma(art[base + 28u], x4, art[base + 29u] * x5)))));
  let o5 = fma(art[base + 30u], x0, fma(art[base + 31u], x1, fma(art[base + 32u], x2, fma(art[base + 33u], x3, fma(art[base + 34u], x4, art[base + 35u] * x5)))));
  return array<vec3f, 2>(vec3f(o0, o1, o2), vec3f(o3, o4, o5));
}

fn rod_mat6_T_vec(base: u32, v0: vec3f, v1: vec3f) -> array<vec3f, 2> {
  let x0 = v0.x; let x1 = v0.y; let x2 = v0.z; let x3 = v1.x; let x4 = v1.y; let x5 = v1.z;
  let o0 = fma(art[base + 0u], x0, fma(art[base + 6u], x1, fma(art[base + 12u], x2, fma(art[base + 18u], x3, fma(art[base + 24u], x4, art[base + 30u] * x5)))));
  let o1 = fma(art[base + 1u], x0, fma(art[base + 7u], x1, fma(art[base + 13u], x2, fma(art[base + 19u], x3, fma(art[base + 25u], x4, art[base + 31u] * x5)))));
  let o2 = fma(art[base + 2u], x0, fma(art[base + 8u], x1, fma(art[base + 14u], x2, fma(art[base + 20u], x3, fma(art[base + 26u], x4, art[base + 32u] * x5)))));
  let o3 = fma(art[base + 3u], x0, fma(art[base + 9u], x1, fma(art[base + 15u], x2, fma(art[base + 21u], x3, fma(art[base + 27u], x4, art[base + 33u] * x5)))));
  let o4 = fma(art[base + 4u], x0, fma(art[base + 10u], x1, fma(art[base + 16u], x2, fma(art[base + 22u], x3, fma(art[base + 28u], x4, art[base + 34u] * x5)))));
  let o5 = fma(art[base + 5u], x0, fma(art[base + 11u], x1, fma(art[base + 17u], x2, fma(art[base + 23u], x3, fma(art[base + 29u], x4, art[base + 35u] * x5)))));
  return array<vec3f, 2>(vec3f(o0, o1, o2), vec3f(o3, o4, o5));
}

fn is_same_rod_chain(a: i32, b: i32) -> bool {
  if (a < 0 || b < 0 || a == b) { return false; }
  if (body_kind(a) != 4u || body_kind(b) != 4u) { return false; }
  let art_a = body_art(a);
  if (art_a != body_art(b)) { return false; }
  return (statU[RU_ART + u32(art_a) * 4u + 3u] & 16u) != 0u;
}

fn rod_refine_chain_pair(
  a: i32, b: i32, fa_l: vec3f, fa_a: vec3f, fb_l: vec3f, fb_a: vec3f, use_exact: bool
) -> array<array<vec3f, 2>, 2> {
  let rb_a = u32(body_link(a));
  let rb_b = u32(body_link(b));
  let ja = statU[RU_BJ + rb_a] - 1u;
  let jb = statU[RU_BJ + rb_b] - 1u;
  let swapped = ja > jb;
  let s_body = select(rb_a, rb_b, swapped);
  let d_body = select(rb_b, rb_a, swapped);
  let s_j = select(ja, jb, swapped);
  let d_j = select(jb, ja, swapped);
  let fs_l = select(fa_l, fb_l, swapped);
  let fs_a = select(fa_a, fb_a, swapped);
  let fd_l = select(fb_l, fa_l, swapped);
  let fd_a = select(fb_a, fa_a, swapped);
  var g = array<vec3f, 2>(fd_l, fd_a);
${
  C.ROD_CHUNK_ON
    ? `  let art_id = u32(body_art(a));
  let c0 = statU[RU_CHUNK_ART + art_id * 2u];
  let c_cnt = statU[RU_CHUNK_ART + art_id * 2u + 1u];
  if (c_cnt >= 2u) {
    var ci = c0 + c_cnt - 1u;
    while (ci > c0 && statU[RU_CHUNK + ci * 4u + 1u] > d_j) { ci = ci - 1u; }
    var k = d_j;
    while (k > s_j) {
      let j_lo = statU[RU_CHUNK + ci * 4u + 1u];
      let j_hi = statU[RU_CHUNK + ci * 4u + 2u];
      if (k == j_hi && j_lo > s_j) {
        g = rod_mat6_vec(A_ROD_CHUNK + ci * 36u, g[0], g[1]);
        k = j_lo - 1u;
        ci = ci - 1u;
      } else {
        g = rod_mat6_vec(A_ROD_REC + k * 148u, g[0], g[1]);
        if (k == j_lo && ci > c0) { ci = ci - 1u; }
        k = k - 1u;
      }
    }
  } else {
    for (var k = d_j; k > s_j; k = k - 1u) { g = rod_mat6_vec(A_ROD_REC + k * 148u, g[0], g[1]); }
  }`
    : `  for (var k = d_j; k > s_j; k = k - 1u) {
    g = rod_mat6_vec(A_ROD_REC + k * 148u, g[0], g[1]);
  }`
}
  let resp_base = select(A_ROD_RESP, A_ROD_RESP_EXACT, use_exact);
  var f_s = 1.0;
  var f_d = 1.0;
  if (!use_exact) {
    let w_s = max(art[A_ROD_WGT + s_body], 1.0);
    let w_d = max(art[A_ROD_WGT + d_body], 1.0);
    let w_row = min(w_s, w_d);
    f_s = w_s / w_row;
    f_d = w_d / w_row;
  }
  let rs_sum = rod_mat6_vec(resp_base + s_body * 36u, fs_l + g[0], fs_a + g[1]);
  let ds = array<vec3f, 2>(rs_sum[0] * f_s, rs_sum[1] * f_s);
  let rs_fs = rod_mat6_vec(resp_base + s_body * 36u, fs_l, fs_a);
  var h = array<vec3f, 2>(rs_fs[0] * f_s, rs_fs[1] * f_s);
${
  C.ROD_CHUNK_ON
    ? `  if (c_cnt >= 2u) {
    var ci = c0;
    let k0 = s_j + 1u;
    while (ci + 1u < c0 + c_cnt && statU[RU_CHUNK + ci * 4u + 2u] < k0) { ci = ci + 1u; }
    var k = k0;
    while (k <= d_j) {
      let j_lo = statU[RU_CHUNK + ci * 4u + 1u];
      let j_hi = statU[RU_CHUNK + ci * 4u + 2u];
      if (k == j_lo && j_hi <= d_j) {
        h = rod_mat6_T_vec(A_ROD_CHUNK + ci * 36u, h[0], h[1]);
        k = j_hi + 1u;
        if (ci + 1u < c0 + c_cnt) { ci = ci + 1u; }
      } else {
        h = rod_mat6_T_vec(A_ROD_REC + k * 148u, h[0], h[1]);
        if (k == j_hi && ci + 1u < c0 + c_cnt) { ci = ci + 1u; }
        k = k + 1u;
      }
    }
  } else {
    for (var k = s_j + 1u; k <= d_j; k = k + 1u) { h = rod_mat6_T_vec(A_ROD_REC + k * 148u, h[0], h[1]); }
  }`
    : `  for (var k = s_j + 1u; k <= d_j; k = k + 1u) {
    h = rod_mat6_T_vec(A_ROD_REC + k * 148u, h[0], h[1]);
  }`
}
  let rd_fd = rod_mat6_vec(resp_base + d_body * 36u, fd_l, fd_a);
  let dd = array<vec3f, 2>(h[0] + rd_fd[0] * f_d, h[1] + rd_fd[1] * f_d);
  if (swapped) { return array<array<vec3f, 2>, 2>(dd, ds); }
  return array<array<vec3f, 2>, 2>(ds, dd);
}
`
    : ''
}
fn body_response(b: i32, f: vec3f, t: vec3f) -> array<vec3f, 2> {
  if (b < 0) { return array<vec3f, 2>(vec3f(0.0), vec3f(0.0)); }
  if (body_kind(b) == 1u) {
    let q = poses[P_BODY + u32(b) * 2u + 1u];
    let R = qmat(q);
    return array<vec3f, 2>(f * body_inv_mass(b), R * (body_inv_inertia(b) * (transpose(R) * t)));
  }
${
  hasCables
    ? `  if (body_kind(b) == 4u) {
    return rod_mat6_vec(A_ROD_RESP + u32(body_link(b)) * 36u, f, t);
  }
`
    : ''
}${
    hasArt
      ? `  let wo = lo(u32(body_link(b))) + L_W;
  var o: array<f32, 6>;
  let x = array<f32, 6>(f.x, f.y, f.z, t.x, t.y, t.z);
  for (var r = 0u; r < 6u; r++) {
    var s = 0.0;
    for (var c = 0u; c < 6u; c++) { s += art[wo + r * 6u + c] * x[c]; }
    o[r] = s;
  }
  return array<vec3f, 2>(vec3f(o[0], o[1], o[2]), vec3f(o[3], o[4], o[5]));`
      : '  return array<vec3f, 2>(vec3f(0.0), vec3f(0.0));'
  }
}
${
  includeUnsplit
    ? `
fn body_response_unsplit(b: i32, f: vec3f, t: vec3f) -> array<vec3f, 2> {
  if (b < 0) { return array<vec3f, 2>(vec3f(0.0), vec3f(0.0)); }
${
  hasCables
    ? `  if (body_kind(b) == 4u) {
    return rod_mat6_vec(A_ROD_RESP_EXACT + u32(body_link(b)) * 36u, f, t);
  }
`
    : ''
}${
        hasArt
          ? `  if (body_kind(b) != 2u) { return body_response(b, f, t); }
  let wo = lo(u32(body_link(b))) + L_W2;
  let x = array<f32, 6>(f.x, f.y, f.z, t.x, t.y, t.z);
  var o: array<f32, 6>;
  for (var r = 0u; r < 6u; r++) {
    var s = 0.0;
    for (var c = 0u; c < 6u; c++) { s += art[wo + r * 6u + c] * x[c]; }
    o[r] = s;
  }
  return array<vec3f, 2>(vec3f(o[0], o[1], o[2]), vec3f(o[3], o[4], o[5]));`
          : '  return body_response(b, f, t);'
      }
}
`
    : ''
}`;
}

function prepareSleepWGSL(C, f) {
  const { hasArt, hasCables, hasDirectClos, hasSleep, sleepMotion } = f;
  if (!hasSleep) return '';
  return /* wgsl */ `
${
  f.stationaryDrives
    ? `// Whether every position drive has at most 1e-3 (rad or m) of travel left. A slow approach stays below the speed
// thresholds, so bound the travel by the drive's own oscillator, M a + c v + k x = 0. a is the mean acceleration
// over the quiet window, M the inertia the joint moves with the joints below it locked.
fn drives_settled(ai: vec4u, age: f32) -> bool {
  // One prepare covers a block of substeps, and the age is about to advance by all of them.
  let step = P.dt * f32(max(P.amort.y, 1u));
  let elapsed = max(age, step);
  let decide = age + step + 0.5 * P.dt >= F_SLEEP_TIME;
  var inertia: array<f32, NDA>;
  if (decide) {
    for (var i = 0u; i < ai.y; i++) {
      let b = link_body(ai.x + i);
      let R = qmat(link_rot(ai.x + i));
      let com = ld3(lo(ai.x + i) + L_COM);
      var up = i32(ai.x + i);
      while (up >= 0) {
        let l = u32(up);
        for (var j = 0u; j < link_ndof(l); j++) {
          let s = mshift(ldS(l, j), com - ld3(lo(l) + L_COM));
          let w = transpose(R) * s.a;
          inertia[link_dof(l) + j - ai.z] += body_mass(b) * dot(s.l, s.l) + dot(w, body_inertia(b) * w);
        }
        up = link_parent(l);
      }
    }
  }
  var settled = true;
  for (var d = ai.z; d < ai.z + ai.w; d++) {
    let dr = dof_drive(d);
    let v = art[A_QD + d];
    if (decide && dr.y > 0.0) {
      let k = dr.y + max(dof_spring(d).x, 0.0);
      let m = inertia[d - ai.z] + dr.x;
      let a = (v - art[A_SLP_QD + d]) / elapsed;
      let travel = abs(v) * (dr.z + max(dof_passive(d).x, 0.0)) / k + length(vec2f(m * a / k, v * sqrt(m / k)));
      // At its effort limit the drive pushes less than k x, which this bound assumes, so it may be far from its target.
      let l = u32(dof_limit(d).w);
      let q = art[A_Q + link_qs(l) + d - link_dof(l)];
      let limited = dr.w > 0.0 && abs(dr.y * (art[A_TGT + d] - q) - dr.z * v) >= dr.w;
      if (limited || !(travel <= 1e-3)) { settled = false; }
    }
    if (age == 0.0) { art[A_SLP_QD + d] = v; }
  }
  return settled;
}
`
    : ''
}fn uf_find(n: u32) -> u32 {
  var r = n;
  for (var k = 0u; k < NB + NA + ROD_NA; k++) {
    let p = atomicLoad(&sched[S_UF + r]);
    if (p == r) { break; }
    r = p;
  }
  return r;
}
var<workgroup> wufchg: atomic<u32>;
${
  sleepMotion
    ? `fn sleep_material_displacement_sq(startCom: vec3f, startRot: vec4f, endCom: vec3f, endRot: vec4f, inertia: mat3x3f, invMass: f32) -> f32 {
  let delta = endCom - startCom;
  let qa = vec4f(-startRot.xyz, startRot.w);
  let qv = qa.w * endRot.xyz + endRot.w * qa.xyz + cross(qa.xyz, endRot.xyz);
  let chord = 2.0 * qv;
  return dot(delta, delta) + invMass * dot(chord, inertia * chord);
}
fn sleep_first_order_displacement_sq(linVel: vec3f, localAngVel: vec3f, dt: f32, inertia: mat3x3f, invMass: f32) -> f32 {
  let delta = linVel * dt;
  let rot = localAngVel * dt;
  return dot(delta, delta) + invMass * dot(rot, inertia * rot);
}
fn sleep_displacement_quiet(dispSq: f32, thresholdSq: f32) -> bool {
  return dispSq >= 0.0 && dispSq < thresholdSq;
}
`
    : ''
}${
    hasDirectClos
      ? `
fn clos_check_misaligned_prep(c: u32) -> bool {
  let m = statF[SF_CLOS + c * 6u];
  let rA4 = statF[SF_CLOS + c * 6u + 1u];
  let rB4 = statF[SF_CLOS + c * 6u + 2u];
  let axA4 = statF[SF_CLOS + c * 6u + 3u];
  let axB4 = statF[SF_CLOS + c * 6u + 4u];
  let tgt4 = statF[SF_CLOS + c * 6u + 5u];
  let flags = u32(tgt4.w);
  if ((flags & 3u) != 0u) { return false; }
  if (tgt4.x != 0.0 || tgt4.y != 0.0 || tgt4.z != 0.0) { return true; }
  let kind = u32(rA4.w);
  if (kind == 4u) { return false; }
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
  if (kind == 3u) {
    return abs(length(dP) - rB4.w) > pos_tol;
  }
  if (kind == 5u) {
    let ap = qrot(qA, axA4.xyz);
    let perp = dP - dot(dP, ap) * ap;
    if (dot(perp, perp) > pos_tol_sq) { return true; }
    let qErr = qmul(qB, qconj(qmul(qA, axB4)));
    return 4.0 * dot(qErr.xyz, qErr.xyz) > ang_tol_sq;
  }
  if (dot(dP, dP) > pos_tol_sq) { return true; }
  if (kind == 2u) {
    let qErr = qmul(qB, qconj(qmul(qA, axB4)));
    return 4.0 * dot(qErr.xyz, qErr.xyz) > ang_tol_sq;
  }
  if (kind == 1u) {
    let axisA = qrot(qA, axA4.xyz);
    let axisB = qrot(qB, axB4.xyz);
    let cAxis = cross(axisA, axisB);
    return dot(axisA, axisB) < 0.0 || dot(cAxis, cAxis) > ang_tol_sq;
  }
  return false;
}
`
      : ''
  }
fn has_applied_wrench(b: u32) -> bool {
  let bf = A_BF + b * 8u;
  return any(ld3(bf) != vec3f(0.0)) || any(ld3(bf + 4u) != vec3f(0.0));
}
fn sleep_islands(tid: u32) {
  let NN = NB + NA + ROD_NA;
  for (var n = tid; n < NN; n += WG) { atomicStore(&sched[S_UF + n], n); atomicStore(&sched[S_UFF + n], 0u); }
  if (tid == 0u) { atomicStore(&sched[S_META + 5u], 0u); }
  storageBarrier(); workgroupBarrier();
  let nc = min(atomicLoad(&counters[1]), MAXC);
  for (var c = tid; c < nc; c += WG) {
    let m = contacts[c * 5u + 2u];
    let na = body_node(i32(m.x)); let nb = body_node(i32(m.y));
    if ((na < 0 || nb < 0) && max(na, nb) >= 0 && contacts[c * 5u].w <= 1e-5) {
      atomicOr(&sched[S_UFF + u32(max(na, nb))], 1u);
    }
  }
  loop {
    if (tid == 0u) { atomicStore(&wufchg, 0u); }
    storageBarrier(); workgroupBarrier();
    for (var c = tid; c < nc; c += WG) {
      let m = contacts[c * 5u + 2u];
      let na = body_node(i32(m.x)); let nb = body_node(i32(m.y));
      if (na < 0 || nb < 0) { continue; }
      let ra = uf_find(u32(na)); let rb = uf_find(u32(nb));
      if (ra != rb) { atomicMin(&sched[S_UF + max(ra, rb)], min(ra, rb)); atomicStore(&wufchg, 1u); }
    }
    storageBarrier(); workgroupBarrier();
    for (var n = tid; n < NN; n += WG) { atomicStore(&sched[S_UF + n], uf_find(n)); }
    storageBarrier();
    if (uniform_atomic_load(tid, &wufchg) == 0u) { break; }
  }
  for (var n = tid; n < NN; n += WG) {
    var moving = false; var fixed = false; var veto = false;
    if (n < NB) {
      if (body_kind(i32(n)) != 1u) { continue; }
      if (art[A_SLP + n * 4u + 1u] < 0.5) {
        let lin = vel[n * 2u].xyz;
        let ang = vel[n * 2u + 1u].xyz;
${
  sleepMotion
    ? `        let invMass = body_inv_mass(i32(n));
        if (invMass > 0.0) {
          let po = A_SLP_POSE + n * 8u;
          let comWorld = poses[P_BODY + n * 2u].xyz;
          let bodyRot = poses[P_BODY + n * 2u + 1u];
          let I = body_inertia(i32(n));
          var dispSq = 0.0;
          if (art[po + 3u] > 0.5) {
            let refCom = vec3f(art[po], art[po + 1u], art[po + 2u]);
            let refRot = vec4f(art[po + 4u], art[po + 5u], art[po + 6u], art[po + 7u]);
            dispSq = sleep_material_displacement_sq(refCom, refRot, comWorld, bodyRot, I, invMass);
          } else {
            dispSq = sleep_first_order_displacement_sq(lin, qinvrot(bodyRot, ang), P.dt, I, invMass);
          }
          let fin = dot(lin, lin) >= 0.0 && dot(ang, ang) >= 0.0;
          moving = !fin || !sleep_displacement_quiet(dispSq, F_SLEEP_MOTION * F_SLEEP_MOTION);
        } else {
          moving = length(lin) > F_SLEEP_LIN || length(ang) > F_SLEEP_ANG;
        }`
    : `        moving = length(lin) > F_SLEEP_LIN || length(ang) > F_SLEEP_ANG;`
}
      }
      veto = has_applied_wrench(n) || (P.pick_target.w > 0.5 && u32(P.pick_local.w) == n);
${
  hasArt
    ? `    } else if (n < NB + NA) {
      let ai = art_info(n - NB);
      fixed = link_type(ai.x) != JT_FREE && link_type(ai.x) != JT_DISTANCE;
      for (var k = 0u; k < ai.y; k++) {
        let l = ai.x + k;
        let v = ldsv(lo(l) + L_V);
        let b = u32(link_body(l));
        if (art[A_SLP + n * 4u + 1u] < 0.5) {
${
  sleepMotion
    ? `          let invMass = body_inv_mass(i32(b));
          if (invMass > 0.0) {
            let po = A_SLP_POSE + b * 8u;
            let comWorld = poses[P_BODY + b * 2u].xyz;
            let bodyRot = poses[P_BODY + b * 2u + 1u];
            let I = body_inertia(i32(b));
            var dispSq = 0.0;
            if (art[po + 3u] > 0.5) {
              let refCom = vec3f(art[po], art[po + 1u], art[po + 2u]);
              let refRot = vec4f(art[po + 4u], art[po + 5u], art[po + 6u], art[po + 7u]);
              dispSq = sleep_material_displacement_sq(refCom, refRot, comWorld, bodyRot, I, invMass);
            } else {
              dispSq = sleep_first_order_displacement_sq(v.l, qinvrot(bodyRot, v.a), P.dt, I, invMass);
            }
            let fin = dot(v.l, v.l) >= 0.0 && dot(v.a, v.a) >= 0.0;
            if (!fin || !sleep_displacement_quiet(dispSq, F_SLEEP_MOTION * F_SLEEP_MOTION)) { moving = true; }
          } else if (length(v.l) > F_SLEEP_LIN || length(v.a) > F_SLEEP_ANG) {
            moving = true;
          }`
    : `          if (length(v.l) > F_SLEEP_LIN || length(v.a) > F_SLEEP_ANG) { moving = true; }`
}
        }
        if (has_applied_wrench(b) || (P.pick_target.w > 0.5 && u32(P.pick_local.w) == b)) { veto = true; }
      }
${
  f.stationaryDrives
    ? `      // A settled drive with a held position target acts as a passive spring. A changed target,
      // a velocity target or a recorded path keeps it awake.
      for (var d = ai.z; d < ai.z + ai.w; d++) {
        let dr = dof_drive(d);
        let goal = art[A_TGT + d];
        if ((dr.y > 0.0 || dr.z > 0.0) && (P.driven > 0u || goal != art[A_SLP_TGT + d] || art[A_TGTV + d] != 0.0)) { veto = true; }
        art[A_SLP_TGT + d] = goal;
      }
      if (art[A_SLP + n * 4u + 1u] < 0.5 && !drives_settled(ai, art[A_SLP + n * 4u])) { veto = true; }`
    : '      for (var d = ai.z; d < ai.z + ai.w; d++) { let dr = dof_drive(d); if (dr.y > 0.0 || dr.z > 0.0) { veto = true; } }'
}
      for (var d = ai.z; d < ai.z + ai.w; d++) { if (art[A_JF + d] != 0.0) { veto = true; } }
${
  f.brakeHistory
    ? `      for (var d = ai.z; d < ai.z + ai.w; d++) {
        let brake = art[A_BRAKE + d];
        if (brake != art[A_SLP_BRAKE + d]) { veto = true; }
        art[A_SLP_BRAKE + d] = brake;
      }`
    : ''
}
      if (art_has_constraint(n - NB)) { veto = true; }
`
    : ''
}${
    hasCables
      ? `    } else {
      let a = n - NB - NA;
      let j_start = statU[RU_ART + a * 4u];
      let j_end = statU[RU_ART + a * 4u + 1u];
      let anchor_sb_p1 = statU[RU_ANCHOR + a * 2u];
      if (anchor_sb_p1 > 0u || CTRL_KIND == 3u || ROD_NCLOS > 0u || ROD_SLEEP_ON == 0u) {
        veto = true;
      } else if (j_start < j_end) {
        let root_p = i32(statU[RU_JOINT + j_start * 8u + 2u]) - 1;
        let root_t = statU[RU_JOINT + j_start * 8u];
        fixed = (root_p < 0) && (root_t != JT_FREE);
      }
      if (P.pick_target.w > 0.5) {
        let pb = i32(P.pick_local.w);
        if (pb >= 0 && u32(pb) < NB && body_kind(pb) == 4u && u32(body_art(pb)) == a) { veto = true; }
      }
      if (!veto) {
        for (var j = j_start; j < j_end; j++) {
          let b = statU[RU_SB + statU[RU_JOINT + j * 8u + 3u]];
          if (has_applied_wrench(b)) {
            veto = true;
            break;
          }
        }
      }
      if (!veto && art[A_SLP + n * 4u + 1u] < 0.5) {
        if (art[A_ROD_SLP + a * 2u] < 0.5) { moving = true; }
${
  sleepMotion
    ? `        if (!moving) {
          for (var j = j_start; j < j_end; j++) {
            let child = statU[RU_JOINT + j * 8u + 3u];
            let b = statU[RU_SB + child];
            let invMass = body_inv_mass(i32(b));
            if (invMass > 0.0) {
              let po = A_SLP_POSE + b * 8u;
              if (art[po + 3u] > 0.5) {
                let comWorld = poses[P_BODY + b * 2u].xyz;
                let bodyRot = poses[P_BODY + b * 2u + 1u];
                let I = body_inertia(i32(b));
                let refCom = vec3f(art[po], art[po + 1u], art[po + 2u]);
                let refRot = vec4f(art[po + 4u], art[po + 5u], art[po + 6u], art[po + 7u]);
                let dispSq = sleep_material_displacement_sq(refCom, refRot, comWorld, bodyRot, I, invMass);
                if (!sleep_displacement_quiet(dispSq, F_SLEEP_MOTION * F_SLEEP_MOTION)) { moving = true; break; }
              }
            }
          }
        }`
    : ''
}
      }
`
      : ''
  }    }
    let f = select(0u, 1u, fixed) | select(0u, 2u, moving || veto) | (atomicLoad(&sched[S_UFF + n]) & 1u);
    atomicOr(&sched[S_UFF + atomicLoad(&sched[S_UF + n])], f);
  }
${
  hasDirectClos
    ? `  for (var c = tid; c < NCLOS; c += WG) {
    if (clos_check_misaligned_prep(c)) {
      let m = statF[SF_CLOS + c * 6u];
      let artA = i32(m.z);
      let artB = i32(m.w);
      if (artA >= 0) { atomicOr(&sched[S_UFF + atomicLoad(&sched[S_UF + NB + u32(artA)])], 2u); }
      if (artB >= 0) { atomicOr(&sched[S_UFF + atomicLoad(&sched[S_UF + NB + u32(artB)])], 2u); }
    }
  }
`
    : ''
}${
    C.ROD_REACTION
      ? `  // Ropes with clamps never sleep, so neither may the bodies they pull on.
  for (var c = tid; c < ROD_NCLOS; c += WG) {
    let anchor = i32(statU[RU_CLOS + c * 4u + 3u]) - 1;
    if (anchor < 0) { continue; }
    let kind = body_kind(anchor);
    if (kind == 1u) { atomicOr(&sched[S_UFF + atomicLoad(&sched[S_UF + u32(anchor)])], 2u); }
    if (kind == 2u) { atomicOr(&sched[S_UFF + atomicLoad(&sched[S_UF + NB + u32(body_art(anchor))])], 2u); }
  }
  for (var a = tid; a < ROD_NA; a += WG) {
    let anchor = i32(statU[RU_ANCHOR + a * 2u]) - 1;
    if (anchor < 0) { continue; }
    let kind = body_kind(anchor);
    if (kind == 1u) { atomicOr(&sched[S_UFF + atomicLoad(&sched[S_UF + u32(anchor)])], 2u); }
    if (kind == 2u) { atomicOr(&sched[S_UFF + atomicLoad(&sched[S_UF + NB + u32(body_art(anchor))])], 2u); }
  }
`
      : ''
  }  storageBarrier(); workgroupBarrier();
  // Ages: reset in vetoed or unsupported islands; advance in quiet supported ones.
  for (var n = tid; n < NN; n += WG) {
    if (n < NB && body_kind(i32(n)) != 1u) { continue; }
    let r = atomicLoad(&sched[S_UF + n]);
    let f = atomicLoad(&sched[S_UFF + r]);
    var age = art[A_SLP + n * 4u];
    if ((f & 2u) != 0u || (f & 1u) == 0u) { age = 0.0; } else { age = min(age + P.dt * f32(max(P.amort.y, 1u)), F_SLEEP_TIME); }
    art[A_SLP + n * 4u] = age;
${
  sleepMotion
    ? `    if (n < NB) {
      let po = A_SLP_POSE + n * 8u;
      if (age == 0.0 || art[po + 3u] < 0.5) {
        let comWorld = poses[P_BODY + n * 2u].xyz;
        let bodyRot = poses[P_BODY + n * 2u + 1u];
        art[po] = comWorld.x; art[po + 1u] = comWorld.y; art[po + 2u] = comWorld.z; art[po + 3u] = 1.0;
        art[po + 4u] = bodyRot.x; art[po + 5u] = bodyRot.y; art[po + 6u] = bodyRot.z; art[po + 7u] = bodyRot.w;
      }
${
  hasArt
    ? `    } else if (n < NB + NA) {
      let ai = art_info(n - NB);
      for (var k = 0u; k < ai.y; k++) {
        let b = u32(link_body(ai.x + k));
        let po = A_SLP_POSE + b * 8u;
        if (age == 0.0 || art[po + 3u] < 0.5) {
          let comWorld = poses[P_BODY + b * 2u].xyz;
          let bodyRot = poses[P_BODY + b * 2u + 1u];
          art[po] = comWorld.x; art[po + 1u] = comWorld.y; art[po + 2u] = comWorld.z; art[po + 3u] = 1.0;
          art[po + 4u] = bodyRot.x; art[po + 5u] = bodyRot.y; art[po + 6u] = bodyRot.z; art[po + 7u] = bodyRot.w;
        }
      }
`
    : ''
}${
        hasCables
          ? `    } else {
      let a = n - NB - NA;
      let j_start = statU[RU_ART + a * 4u];
      let j_end = statU[RU_ART + a * 4u + 1u];
      for (var j = j_start; j < j_end; j++) {
        let b = statU[RU_SB + statU[RU_JOINT + j * 8u + 3u]];
        let po = A_SLP_POSE + b * 8u;
        if (age == 0.0 || art[po + 3u] < 0.5) {
          let comWorld = poses[P_BODY + b * 2u].xyz;
          let bodyRot = poses[P_BODY + b * 2u + 1u];
          art[po] = comWorld.x; art[po + 1u] = comWorld.y; art[po + 2u] = comWorld.z; art[po + 3u] = 1.0;
          art[po + 4u] = bodyRot.x; art[po + 5u] = bodyRot.y; art[po + 6u] = bodyRot.z; art[po + 7u] = bodyRot.w;
        }
      }
`
          : ''
      }    }`
    : ''
}
    if (age < F_SLEEP_TIME) { atomicOr(&sched[S_UFF + r], 4u); }
  }
  storageBarrier(); workgroupBarrier();
  for (var n = tid; n < NN; n += WG) {
    if (n < NB && body_kind(i32(n)) != 1u) { continue; }
    let was_s = art[A_SLP + n * 4u + 1u] > 0.5;
    let s = (atomicLoad(&sched[S_UFF + atomicLoad(&sched[S_UF + n])]) & 4u) == 0u;
    art[A_SLP + n * 4u + 1u] = select(0.0, 1.0, s);
    if (s) { atomicAdd(&sched[S_META + 5u], 1u); }
    if (s != was_s) { atomicStore(&sched[S_META + 8u], 1u); }
${
  hasCables
    ? `    if (n >= NB + NA) {
      let a = n - NB - NA;
      art[A_ROD_SLP + a * 2u + 1u] = select(0.0, 1.0, s);
      if (!s && was_s) {
        art[A_ROD_SLP + a * 2u] = 0.0;
      } else if (s && !was_s) {
        let j_start = statU[RU_ART + a * 4u];
        let j_end = statU[RU_ART + a * 4u + 1u];
        for (var j = j_start; j < j_end; j++) {
          let child = statU[RU_JOINT + j * 8u + 3u];
          let ds = statU[RU_JOINT + j * 8u + 4u];
          let dc = statU[RU_JOINT + j * 8u + 5u];
          let csb = statU[RU_SB + child];
          for (var k = 0u; k < dc; k++) {
            art[A_ROD_QD + ds + k] = 0.0;
            art[A_ROD_VHAT + ds + k] = 0.0;
          }
          for (var k = 0u; k < 6u; k++) { art[A_ROD_TWIST + child * 6u + k] = 0.0; }
          vel[csb * 2u] = vec4f(0.0);
          vel[csb * 2u + 1u] = vec4f(0.0);
        }
      }
    }
`
    : ''
}  }
}
`;
}

function prepareHertzWGSL(f) {
  return /* wgsl */ `
${
  f.hertzOn
    ? `fn contact_hertz_weights(hertz: f32, dt: f32, iterations: u32) -> vec2f {
  if (hertz <= 0.0 || dt <= 0.0 || iterations == 0u) {
    return vec2f(P.beta, 1.0);
  }
  let pi = 3.141592653589793;
  let samples = f32(max(SAMPLE_SUBSTEPS, 1u));
  var lo = 0.0;
  var hi = min(min(pi, 4.0 * pi / samples), 2.0 * pi * hertz * dt);
  let damping = 2.0 * max(F_CONTACT_DAMPING, 0.0);
  let relax = f32(VELITERS);
  var x = hi;
  for (var it = 0u; it < 30u; it++) {
    let a = x * (damping + x);
    let w = a / (1.0 + a);
    let retained = pow(w, f32(iterations));
    if (x * x * retained <= a * (1.0 - retained) + relax) {
      lo = x;
      if (lo == hi) { break; }
    } else {
      hi = x;
    }
    x = 0.5 * (lo + hi);
  }
  if (lo <= 0.0) { return vec2f(0.0, 0.0); }
  let a = lo * (damping + lo);
  return vec2f(lo / (damping + lo), a / (1.0 + a));
}
`
    : ''
}`;
}

function preparePatchHelpersWGSL(f) {
  const { hasTors, sparseTors, hasPatch, hasCables } = f;
  return /* wgsl */ `
${
  hasTors
    ? `
fn build_torsion(sp: u32) {
${sparseTors ? '  atomicStore(&sched[S_UTORS + sp], 0xffffffffu);\n' : ''}  let st = atomicLoad(&sched[S_USTART + sp]);
  let n = min(atomicLoad(&sched[S_USIZE + sp]), MAXC - min(st, MAXC));
  if (n == 0u) { return; }
  let pair = atomicLoad(&sched[S_UKEY + sp]);
  let a = i32(pair & 0xffffu) - 1; let b = i32(pair >> 16u) - 1;
  let L = st * ROWS;
  let art_u = (a >= 0 && body_kind(a) >= 2u) || (b >= 0 && body_kind(b) >= 2u);
  var seed = st;
  for (var i = st; i < st + n; i++) { if (rows[i * ROWS + 1u].w < rows[seed * ROWS + 1u].w) { seed = i; } }
  let ns = rows[seed * ROWS].xyz;
${
  sparseTors
    ? `  let kept = S_KEPT + atomicLoad(&sched[S_OSTART + sp]) - st;
  let ps = contacts[atomicLoad(&sched[kept + seed]) * 5u].xyz;
  var r = 0.0;
  for (var i = st; i < st + n; i++) {
    let o = i * ROWS;
    let ci = atomicLoad(&sched[kept + i]);
    let pi = contacts[ci * 5u].xyz;
    let member = art_u && rows[o + 6u].w <= 0.0 && dot(rows[o].xyz, ns) >= 0.995 && abs(dot(pi - ps, ns)) <= 0.002;
    if (member) { r = max(r, contacts[ci * 5u + 3u].w); }
    atomicStore(&sched[S_TMEM + i], select(0u, 1u, member));
  }
  let mu = rows[seed * ROWS + 2u].w;
  if (r <= 0.0 || mu <= 0.0) { return; }
  let ts = atomicAdd(&sched[S_META + 6u], 1u);
  if (ts >= MAXTORS) { return; }
  atomicStore(&sched[S_UTORS + sp], ts);
  let Ma = body_response(a, vec3f(0.0), -ns); let Mb = body_response(b, vec3f(0.0), ns);
  let k = dot(-ns, Ma[1]) + dot(ns, Mb[1]);
  let tb = A_TORS + ts * 20u;
  st3(tb, Ma[0]); art[tb + 3u] = mu;
  st3(tb + 4u, Ma[1]); art[tb + 7u] = select(0.0, 1.0 / (k + F_CFM), k > 1e-12);
  st3(tb + 8u, Mb[0]); art[tb + 11u] = 0.0;
  st3(tb + 12u, Mb[1]); art[tb + 15u] = r;
  st3(tb + 16u, ns); art[tb + 19u] = f32(atomicLoad(&sched[S_TMEM + st]));`
    : `  let ps = rows[seed * ROWS + TO + 4u].xyz;
  var r = 0.0;
  for (var i = st; i < st + n; i++) {
    let o = i * ROWS;
    let member = art_u && rows[o + 6u].w <= 0.0 && dot(rows[o].xyz, ns) >= 0.995 && abs(dot(rows[o + TO + 4u].xyz - ps, ns)) <= 0.002;
    if (member) { r = max(r, rows[o + TO + 3u].w); }
    rows[o + TO + 4u].w = select(0.0, 1.0, member);
  }
  let mu = rows[seed * ROWS + 2u].w;
  if (r <= 0.0 || mu <= 0.0) { rows[L + TO] = vec4f(0.0); return; }
  let Ma = body_response(a, vec3f(0.0), -ns); let Mb = body_response(b, vec3f(0.0), ns);
  let k = dot(-ns, Ma[1]) + dot(ns, Mb[1]);
  let lead = rows[L + TO + 4u].w;
  rows[L + TO] = vec4f(Ma[0], mu);
  rows[L + TO + 1u] = vec4f(Ma[1], select(0.0, 1.0 / (k + F_CFM), k > 1e-12));
  rows[L + TO + 2u] = vec4f(Mb[0], 0.0);
  rows[L + TO + 3u] = vec4f(Mb[1], r);
  rows[L + TO + 4u] = vec4f(ns, lead);`
}
}
`
    : ''
}${
    hasPatch
      ? `
fn sortable_float(f: f32) -> u32 {
  let bits = bitcast<u32>(f);
  return bits ^ select(0x80000000u, 0xffffffffu, (bits >> 31u) != 0u);
}
fn unsortable_float(u: u32) -> f32 {
  return bitcast<f32>(u ^ select(0xffffffffu, 0x80000000u, (u >> 31u) != 0u));
}
fn contact_shape_mu(c: u32) -> vec3f { return contacts[MAXC * 5u + c].xyz; }
fn patch_seed_key(i: u32) -> f32 {
  return select(rows[i * ROWS + 1u].w, rows[i * ROWS + 6u].w, COMPL == 1u);
}

fn finalize_patch_anchor(
  i: u32, k: u32, na: u32, a: i32, b: i32, pair: u32,
  ca: vec3f, cb: vec3f, qa: vec4f, r: f32, loc: vec3f, load: f32,
) {
  let o = i * ROWS;
  let nn = rows[o].xyz; let t1 = rows[o + 1u].xyz; let t2 = rows[o + 2u].xyz;
  let fra = loc - ca; let frb = loc - cb;
  var Ma: array<array<vec3f, 2>, 2>; var Mb: array<array<vec3f, 2>, 2>;
  let dirs = array<vec3f, 2>(t1, t2);
${hasCables ? '  let same_rod = is_same_rod_chain(a, b);\n' : ''}  for (var q = 0u; q < 2u; q++) {
${
  hasCables
    ? `    if (same_rod) {
      let pr = rod_refine_chain_pair(a, b, -dirs[q], -cross(fra, dirs[q]), dirs[q], cross(frb, dirs[q]), false);
      Ma[q] = pr[0]; Mb[q] = pr[1];
    } else {
      Ma[q] = body_response(a, -dirs[q], -cross(fra, dirs[q]));
      Mb[q] = body_response(b, dirs[q], cross(frb, dirs[q]));
    }`
    : `    Ma[q] = body_response(a, -dirs[q], -cross(fra, dirs[q]));
    Mb[q] = body_response(b, dirs[q], cross(frb, dirs[q]));`
}
    rows[o + 11u + q * 4u] = vec4f(Ma[q][0], 0.0); rows[o + 12u + q * 4u] = vec4f(Ma[q][1], 0.0);
    rows[o + 13u + q * 4u] = vec4f(Mb[q][0], 0.0); rows[o + 14u + q * 4u] = vec4f(Mb[q][1], 0.0);
  }
  var K: array<f32, 4>;
  for (var x = 0u; x < 2u; x++) {
    for (var y = 0u; y < 2u; y++) {
      let d = dirs[x];
      K[x * 2u + y] = dot(-d, Ma[y][0]) + dot(-cross(fra, d), Ma[y][1]) + dot(d, Mb[y][0]) + dot(cross(frb, d), Mb[y][1]);
    }
  }
  let ks = max(K[0] + K[3], 1e-30);
  let k00 = K[0] + 1e-6 * ks; let k01 = 0.5 * (K[1] + K[2]); let k11 = K[3] + 1e-6 * ks;
  let det = k00 * k11 - k01 * k01;
  rows[o + 5u] = vec4f(k11 / det, -k01 / det, k00 / det, rows[o + 5u].w);
  rows[o + 2u] = vec4f(t2, rows[o + 2u].w / f32(na));
  let rbase = AK + P.parity * AH;
  var e = vec3f(0.0);
  var imp = vec3f(0.0); var carried = false;
  var best = 4.0 * r * r;
  for (var kk = 0u; kk < 2u; kk++) {
    var h = anchor_hash(pair, kk) % AH;
    for (var probe = 0u; probe < 32u; probe++) {
      let key = atomicLoad(&warm[rbase + h]);
      if (key == 0u) { break; }
      let vo = AV + (P.parity * AH + h) * AVN;
      if (key == anchor_hash(pair, kk) && atomicLoad(&warm[vo]) == pair && atomicLoad(&warm[vo + 1u]) == kk) {
        let ll = vec3f(bitcast<f32>(atomicLoad(&warm[vo + 2u])), bitcast<f32>(atomicLoad(&warm[vo + 3u])), bitcast<f32>(atomicLoad(&warm[vo + 4u])));
        let el = vec3f(bitcast<f32>(atomicLoad(&warm[vo + 5u])), bitcast<f32>(atomicLoad(&warm[vo + 6u])), bitcast<f32>(atomicLoad(&warm[vo + 7u])));
        let prev = ca + qrot(qa, ll);
        let dl = prev - loc;
        if (dot(dl, dl) <= best && abs(dot(dl, nn)) <= 0.05 * r) {
          var ew = qrot(qa, el);
          let on = qrot(qa, vec3f(bitcast<f32>(atomicLoad(&warm[vo + 11u])), bitcast<f32>(atomicLoad(&warm[vo + 12u])), bitcast<f32>(atomicLoad(&warm[vo + 13u]))));
          let cs = dot(on, nn);
          if (cs > 0.0) { let ax = cross(on, nn); let ce = cross(ax, ew); ew += ce + cross(ax, ce) / (1.0 + cs); }
          ew -= nn * dot(nn, ew);
          if (dot(ew, ew) <= 0.01 * r * r) {
            e = ew; best = dot(dl, dl); carried = true;
            imp = qrot(qa, vec3f(bitcast<f32>(atomicLoad(&warm[vo + 8u])), bitcast<f32>(atomicLoad(&warm[vo + 9u])), bitcast<f32>(atomicLoad(&warm[vo + 10u]))));
          }
        }
        break;
      }
      h = (h + 1u) % AH;
    }
  }
  if (P.warm_scale > 0.0) {
    var lw = rows[o + 6u].yz;
    if (carried) { lw = vec2f(dot(imp, t1), dot(imp, t2)) * P.warm_scale; }
    let rad = max(rows[o + 2u].w * load, 0.0);
    if (length(lw) > rad) { lw *= rad / length(lw); }
    rows[o + 6u] = vec4f(rows[o + 6u].x, lw, rows[o + 6u].w);
  }
  rows[o + PO] = vec4f(fra, 2.0);
  rows[o + PO + 1u] = vec4f(frb, f32(k));
  rows[o + PO + 2u] = vec4f(e, 0.0);
  rows[o + PO + 3u] = vec4f(qinvrot(qa, fra), bitcast<f32>(pair));
}

fn build_patch(sp: u32) {
  let st = atomicLoad(&sched[S_USTART + sp]);
  let n = min(atomicLoad(&sched[S_USIZE + sp]), MAXC - min(st, MAXC));
  if (n == 0u) { return; }
  let pair = atomicLoad(&sched[S_UKEY + sp]);
  let a = i32(pair & 0xffffu) - 1; let b = i32(pair >> 16u) - 1;
  var ca = vec3f(0.0); var cb = vec3f(0.0); var qa = vec4f(0.0, 0.0, 0.0, 1.0);
  if (a >= 0) { ca = poses[P_BODY + u32(a) * 2u].xyz; qa = poses[P_BODY + u32(a) * 2u + 1u]; }
  if (b >= 0) { cb = poses[P_BODY + u32(b) * 2u].xyz; }
  let r = max(min(body_radius(a), body_radius(b)), 1e-4);
  var seed = st;
  var seed_v = patch_seed_key(st);
  for (var i = st + 1u; i < st + n; i++) {
    let v = patch_seed_key(i);
    if (v < seed_v) { seed_v = v; seed = i; }
  }
  let ns = rows[seed * ROWS].xyz;
  let kept = S_KEPT + atomicLoad(&sched[S_OSTART + sp]) - st;
  let mu_seed = contact_shape_mu(atomicLoad(&sched[kept + seed]));
  var first = seed;
  var mcnt = 0u;
  var load = 0.0;
  for (var i = st; i < st + n; i++) {
    let o = i * ROWS;
    let dseed = rows[o + PO + 2u].xyz - rows[seed * ROWS + PO + 2u].xyz;
    if (dot(rows[o].xyz, ns) < 0.995 || any(contact_shape_mu(atomicLoad(&sched[kept + i])) != mu_seed)
        || abs(dot(dseed, ns)) > 0.02 * r || length(dseed) > 2.0 * r) { continue; }
    rows[o + PO].w = 0.0;
    mcnt++;
    load += rows[o + 6u].x;
    let p = rows[o + PO + 2u].xyz; let pf = rows[first * ROWS + PO + 2u].xyz;
    if (p.x < pf.x || (p.x == pf.x && (p.y < pf.y || (p.y == pf.y && p.z < pf.z)))) { first = i; }
  }
  var second = first;
  if (mcnt > 1u) {
    let pf = rows[first * ROWS + PO + 2u].xyz;
    var far = 1e-8 * r * r;
    for (var i = st; i < st + n; i++) {
      if (rows[i * ROWS + PO].w != 0.0) { continue; }
      let d = rows[i * ROWS + PO + 2u].xyz - pf;
      if (dot(d, d) > far) { far = dot(d, d); second = i; }
    }
  }
  let na = select(1u, 2u, second != first);
  var loc0 = rows[first * ROWS + PO + 2u].xyz; var loc1 = rows[second * ROWS + PO + 2u].xyz;
  if (na == 2u) {
    let pf = rows[first * ROWS + PO + 2u].xyz;
    var t0 = cross(ns, vec3f(1.0, 0.0, 0.0));
    if (dot(t0, t0) < 1e-6) { t0 = cross(ns, vec3f(0.0, 1.0, 0.0)); }
    t0 = normalize(t0); let t1 = normalize(cross(ns, t0));
    var sx = 0.0; var sy = 0.0; var sxx = 0.0; var sxy = 0.0; var syy = 0.0; var cen = vec3f(0.0); var cnt = 0.0;
    for (var i = st; i < st + n; i++) {
      if (rows[i * ROWS + PO].w != 0.0) { continue; }
      let pc = rows[i * ROWS + PO + 2u].xyz; let d = pc - pf;
      let x = dot(d, t0); let y = dot(d, t1);
      sx += x; sy += y; sxx += x * x; sxy += x * y; syy += y * y; cen += pc; cnt += 1.0;
    }
    let xx = sxx - sx * sx / cnt; let xy = sxy - sx * sy / cnt; let yy = syy - sy * sy / cnt;
    let spread = sqrt((xx - yy) * (xx - yy) + 4.0 * xy * xy);
    if (spread > 1e-6 * (xx + yy)) {
      let big = 0.5 * (xx + yy + spread);
      var a2 = vec2f(xy, big - xx);
      if (xx >= yy) { a2 = vec2f(big - yy, xy); }
      a2 = normalize(a2);
      let ax = a2.x * t0 + a2.y * t1;
      var lo = 1e30; var hi = -1e30;
      for (var i = st; i < st + n; i++) {
        if (rows[i * ROWS + PO].w != 0.0) { continue; }
        let pr = dot(rows[i * ROWS + PO + 2u].xyz - pf, ax);
        if (pr < lo) { lo = pr; first = i; }
        if (pr > hi) { hi = pr; second = i; }
      }
      let centroid = cen / cnt;
      loc0 = centroid + dot(rows[first * ROWS + PO + 2u].xyz - centroid, ax) * ax;
      loc1 = centroid + dot(rows[second * ROWS + PO + 2u].xyz - centroid, ax) * ax;
      let across = normalize(cross(ns, ax));
      let tol = max(1e-5 * r, 0.05 * (hi - lo));
      var e0 = vec3f(0.0); var e1 = vec3f(0.0); var c0 = 0.0; var c1 = 0.0;
      for (var i = st; i < st + n; i++) {
        if (rows[i * ROWS + PO].w != 0.0) { continue; }
        let pc = rows[i * ROWS + PO + 2u].xyz; let pr = dot(pc - pf, ax);
        if (pr <= lo + tol) { e0 += pc; c0 += 1.0; }
        if (pr >= hi - tol) { e1 += pc; c1 += 1.0; }
      }
      e0 /= max(c0, 1.0); e1 /= max(c1, 1.0);
      loc0 += dot(e0 - centroid, across) * across + dot(e0 - centroid, ns) * ns;
      loc1 += dot(e1 - centroid, across) * across + dot(e1 - centroid, ns) * ns;
    }
  }
  for (var i = st; i < st + n; i++) {
    if (rows[i * ROWS + PO].w != 0.0) { continue; }
    if (i != first && !(na == 2u && i == second)) { rows[i * ROWS + 6u] = vec4f(rows[i * ROWS + 6u].x, 0.0, 0.0, rows[i * ROWS + 6u].w); }
  }
  for (var k = 0u; k < na; k++) {
    finalize_patch_anchor(select(first, second, k == 1u), k, na, a, b, pair, ca, cb, qa, r, select(loc0, loc1, k == 1u), load);
  }
}

var<workgroup> wpatch_unif: u32;
fn patch_unif(tid: u32, v: u32) -> u32 {
  if (tid == 0u) { wpatch_unif = v; }
  return workgroupUniformLoad(&wpatch_unif);
}

fn build_patch_cooperative(tid: u32, sp: u32) {
  let st = patch_unif(tid, atomicLoad(&sched[S_USTART + sp]));
  let n = patch_unif(tid, min(atomicLoad(&sched[S_USIZE + sp]), MAXC - min(st, MAXC)));
  if (n == 0u) { return; }
  let pair = atomicLoad(&sched[S_UKEY + sp]);
  let a = i32(pair & 0xffffu) - 1; let b = i32(pair >> 16u) - 1;
  var ca = vec3f(0.0); var cb = vec3f(0.0); var qa = vec4f(0.0, 0.0, 0.0, 1.0);
  if (a >= 0) { ca = poses[P_BODY + u32(a) * 2u].xyz; qa = poses[P_BODY + u32(a) * 2u + 1u]; }
  if (b >= 0) { cb = poses[P_BODY + u32(b) * 2u].xyz; }
  let r = max(min(body_radius(a), body_radius(b)), 1e-4);
  let kept = S_KEPT + atomicLoad(&sched[S_OSTART + sp]) - st;
  var best_v = 1e30; var best_i = st;
  for (var i = st + tid; i < st + n; i += WG) {
    let v = patch_seed_key(i);
    if (v < best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
  }
  wscan[tid] = sortable_float(best_v);
  wkey[tid] = best_i;
  workgroupBarrier();
  for (var off = WG / 2u; off > 0u; off >>= 1u) {
    if (tid < off) {
      let ov = wscan[tid + off]; let oi = wkey[tid + off];
      if (ov < wscan[tid] || (ov == wscan[tid] && oi < wkey[tid])) { wscan[tid] = ov; wkey[tid] = oi; }
    }
    workgroupBarrier();
  }
  if (tid == 0u) { wpatch_u[0] = wkey[0]; }
  workgroupBarrier();
  let seed = wpatch_u[0];
  let ns = rows[seed * ROWS].xyz;
  let ps = rows[seed * ROWS + PO + 2u].xyz;
  let mu_seed = contact_shape_mu(atomicLoad(&sched[kept + seed]));
  var loc_first = seed;
  var loc_pf = ps;
  var loc_cnt = 0u;
  var loc_load = 0.0;
  for (var i = st + tid; i < st + n; i += WG) {
    let o = i * ROWS;
    let p = rows[o + PO + 2u].xyz;
    let dseed = p - ps;
    if (dot(rows[o].xyz, ns) < 0.995 || any(contact_shape_mu(atomicLoad(&sched[kept + i])) != mu_seed)
        || abs(dot(dseed, ns)) > 0.02 * r || length(dseed) > 2.0 * r) { continue; }
    rows[o + PO].w = 0.0;
    loc_cnt++;
    loc_load += rows[o + 6u].x;
    if (p.x < loc_pf.x || (p.x == loc_pf.x && (p.y < loc_pf.y || (p.y == loc_pf.y && p.z < loc_pf.z)))) {
      loc_first = i; loc_pf = p;
    }
  }
  wkey[tid] = loc_first;
  wscan[tid] = loc_cnt;
  wcol[tid] = bitcast<u32>(loc_load);
  workgroupBarrier();
  for (var off = WG / 2u; off > 0u; off >>= 1u) {
    if (tid < off) {
      wscan[tid] += wscan[tid + off];
      wcol[tid] = bitcast<u32>(bitcast<f32>(wcol[tid]) + bitcast<f32>(wcol[tid + off]));
      let oi = wkey[tid + off];
      let op = rows[oi * ROWS + PO + 2u].xyz;
      let cp = rows[wkey[tid] * ROWS + PO + 2u].xyz;
      if (op.x < cp.x || (op.x == cp.x && (op.y < cp.y || (op.y == cp.y && op.z < cp.z)))) { wkey[tid] = oi; }
    }
    workgroupBarrier();
  }
  if (tid == 0u) {
    wpatch_u[1] = wkey[0];
    wpatch_u[2] = wscan[0];
    wpatch_f[0] = bitcast<f32>(wcol[0]);
  }
  workgroupBarrier();
  var first = patch_unif(tid, wpatch_u[1]);
  let mcnt = patch_unif(tid, wpatch_u[2]);
  let load = wpatch_f[0];
  let pf = rows[first * ROWS + PO + 2u].xyz;
  var second = first;
  if (mcnt > 1u) {
    var far = 1e-8 * r * r;
    var loc_sec = first;
    for (var i = st + tid; i < st + n; i += WG) {
      if (rows[i * ROWS + PO].w != 0.0) { continue; }
      let d = rows[i * ROWS + PO + 2u].xyz - pf;
      let dd = dot(d, d);
      if (dd > far || (dd == far && i < loc_sec)) { far = dd; loc_sec = i; }
    }
    wscan[tid] = sortable_float(far);
    wkey[tid] = loc_sec;
    workgroupBarrier();
    for (var off = WG / 2u; off > 0u; off >>= 1u) {
      if (tid < off) {
        let ov = wscan[tid + off]; let oi = wkey[tid + off];
        if (ov > wscan[tid] || (ov == wscan[tid] && oi < wkey[tid])) { wscan[tid] = ov; wkey[tid] = oi; }
      }
      workgroupBarrier();
    }
    if (tid == 0u) { wpatch_u[3] = wkey[0]; }
    workgroupBarrier();
    second = patch_unif(tid, wpatch_u[3]);
  }
  let na = patch_unif(tid, select(1u, 2u, second != first));
  var loc0 = rows[first * ROWS + PO + 2u].xyz; var loc1 = rows[second * ROWS + PO + 2u].xyz;
  if (na == 2u) {
    if (tid == 0u) {
      var t0 = cross(ns, vec3f(1.0, 0.0, 0.0));
      if (dot(t0, t0) < 1e-6) { t0 = cross(ns, vec3f(0.0, 1.0, 0.0)); }
      t0 = normalize(t0); let t1 = normalize(cross(ns, t0));
      var sx = 0.0; var sy = 0.0; var sxx = 0.0; var sxy = 0.0; var syy = 0.0; var cen = vec3f(0.0); var cnt = 0.0;
      for (var i = st; i < st + n; i++) {
        if (rows[i * ROWS + PO].w != 0.0) { continue; }
        let pc = rows[i * ROWS + PO + 2u].xyz; let d = pc - pf;
        let x = dot(d, t0); let y = dot(d, t1);
        sx += x; sy += y; sxx += x * x; sxy += x * y; syy += y * y; cen += pc; cnt += 1.0;
      }
      let xx = sxx - sx * sx / cnt; let xy = sxy - sx * sy / cnt; let yy = syy - sy * sy / cnt;
      let spread = sqrt((xx - yy) * (xx - yy) + 4.0 * xy * xy);
      if (spread > 1e-6 * (xx + yy)) {
        let big = 0.5 * (xx + yy + spread);
        var a2 = vec2f(xy, big - xx);
        if (xx >= yy) { a2 = vec2f(big - yy, xy); }
        a2 = normalize(a2);
        let ax = a2.x * t0 + a2.y * t1;
        var lo = 1e30; var hi = -1e30;
        for (var i = st; i < st + n; i++) {
          if (rows[i * ROWS + PO].w != 0.0) { continue; }
          let pr = dot(rows[i * ROWS + PO + 2u].xyz - pf, ax);
          if (pr < lo) { lo = pr; first = i; }
          if (pr > hi) { hi = pr; second = i; }
        }
        let centroid = cen / cnt;
        loc0 = centroid + dot(rows[first * ROWS + PO + 2u].xyz - centroid, ax) * ax;
        loc1 = centroid + dot(rows[second * ROWS + PO + 2u].xyz - centroid, ax) * ax;
        let across = normalize(cross(ns, ax));
        let tol = max(1e-5 * r, 0.05 * (hi - lo));
        var e0 = vec3f(0.0); var e1 = vec3f(0.0); var c0 = 0.0; var c1 = 0.0;
        for (var i = st; i < st + n; i++) {
          if (rows[i * ROWS + PO].w != 0.0) { continue; }
          let pc = rows[i * ROWS + PO + 2u].xyz; let pr = dot(pc - pf, ax);
          if (pr <= lo + tol) { e0 += pc; c0 += 1.0; }
          if (pr >= hi - tol) { e1 += pc; c1 += 1.0; }
        }
        e0 /= max(c0, 1.0); e1 /= max(c1, 1.0);
        loc0 += dot(e0 - centroid, across) * across + dot(e0 - centroid, ns) * ns;
        loc1 += dot(e1 - centroid, across) * across + dot(e1 - centroid, ns) * ns;
      }
      wpatch_u[1] = first; wpatch_u[3] = second;
      wpatch_f[1] = loc0.x; wpatch_f[2] = loc0.y; wpatch_f[3] = loc0.z;
      wpatch_f[4] = loc1.x; wpatch_f[5] = loc1.y; wpatch_f[6] = loc1.z;
    }
    workgroupBarrier();
    first = wpatch_u[1]; second = wpatch_u[3];
    loc0 = vec3f(wpatch_f[1], wpatch_f[2], wpatch_f[3]);
    loc1 = vec3f(wpatch_f[4], wpatch_f[5], wpatch_f[6]);
  }
  for (var i = st + tid; i < st + n; i += WG) {
    if (rows[i * ROWS + PO].w != 0.0) { continue; }
    if (i != first && !(na == 2u && i == second)) {
      rows[i * ROWS + 6u] = vec4f(rows[i * ROWS + 6u].x, 0.0, 0.0, rows[i * ROWS + 6u].w);
    }
  }
  storageBarrier(); workgroupBarrier();
  if (tid < na) {
    finalize_patch_anchor(select(first, second, tid == 1u), tid, na, a, b, pair, ca, cb, qa, r, select(loc0, loc1, tid == 1u), load);
  }
  storageBarrier(); workgroupBarrier();
}
`
      : ''
  }`;
}

// Contact islands for the solve (Sim option solveIslands): nodes (free bodies, articulations, cables) joined by the
// scheduled units, packed into BINS bins of similar cost. solveMain runs one workgroup per bin, so S_PORD is laid out by
// bin, then color, with a color table per bin. Static links and kinematic bodies never move in the solve and join nothing.
// `pinned` nodes share bin 0: cables, solved by one workgroup, with their anchors, and the articulations of the level-parallel path.
function buildBinsWGSL(C) {
  const closures = (C.DIRECT_CLOSURE ?? 0) === 1 && (C.NCLOS ?? 0) > 0;
  return /* wgsl */ `
const NN: u32 = NB + NA + ROD_NA;
fn island_node(b: i32) -> i32 {
  if (b < 0) { return -1; }
  let k = body_kind(b);
  if (k == 1u) { return select(b, -1, (body_flags(b) & 1u) != 0u); }
  if (k == 2u) { return i32(NB) + body_art(b); }
  if (k == 4u) { return i32(NB + NA) + body_art(b); }
  return -1;
}
fn island_root(n: u32) -> u32 {
  var r = n;
  for (var k = 0u; k < NN && wscan[r] != r; k++) { r = wscan[r]; }
  return r;
}
fn island_join(a: i32, b: i32) {
  if (a < 0 || b < 0) { return; }
  let ra = island_root(u32(a)); let rb = island_root(u32(b)); let r = min(ra, rb);
  wscan[ra] = r; wscan[rb] = r; wscan[u32(a)] = r; wscan[u32(b)] = r;
}
fn unit_nodes(us: u32) -> vec2i {
  let key = atomicLoad(&sched[S_UKEY + us]);
  return vec2i(island_node(i32(key & 0xffffu) - 1), island_node(i32(key >> 16u) - 1));
}
fn build_bins(tid: u32, nu: u32, total: u32) {
  for (var n = tid; n < NN; n += WG) { wscan[n] = n; wmask[n] = 0u; }
  // The serial part below reads workgroup memory only: a unit's nodes (+ 1) in wkey, its colors << 16 | rows in wcol.
  for (var us = tid; us < nu; us += WG) {
    let n = unit_nodes(us);
    wkey[us] = u32(n.x + 1) | (u32(n.y + 1) << 16u);
    wcol[us] = (atomicLoad(&sched[S_UTC + us]) << 16u) | min(atomicLoad(&sched[S_USIZE + us]), 0xffffu);
  }
  for (var i = tid; i < BINS * (NCOL + 2u); i += WG) { atomicStore(&sched[S_BCUR + i], 0u); }
  storageBarrier(); workgroupBarrier();
  if (tid == 0u) {
    for (var us = 0u; us < nu; us++) { island_join(i32(wkey[us] & 0xffffu) - 1, i32(wkey[us] >> 16u) - 1); }
    var pin = -1;
${
  C.HAS_CABLES
    ? `    pin = i32(NB + NA);
    // The bodies cables hang from or are clamped to: the cable solve reads their twist and pushes back on them.
    for (var a = 0u; a < ROD_NA; a++) {
      island_join(pin, i32(NB + NA + a));
      island_join(pin, island_node(i32(statU[RU_ANCHOR + a * 2u]) - 1));
    }
    for (var c = 0u; c < ROD_NCLOS; c++) { island_join(pin, island_node(i32(statU[RU_CLOS + c * 4u + 3u]) - 1)); }
`
    : ''
}${
    C.BIN_PIN_ARTS
      ? `    if (pin < 0) { pin = i32(NB); }
    for (var a = 0u; a < NA; a++) { island_join(pin, i32(NB + a)); }
`
      : ''
  }${
    closures
      ? `    for (var c = 0u; c < NCLOS; c++) {
      let m = statF[SF_CLOS + c * 6u];
      if (m.z >= 0.0 && m.w >= 0.0) { island_join(i32(NB) + i32(m.z), i32(NB) + i32(m.w)); }
    }
`
      : ''
  }    // Cost of an island: its colors, each a barrier and a row's latency, and its rows. wmask: colors << 16 | rows, then the bin.
    for (var us = 0u; us < nu; us++) {
      let n = max(wkey[us] & 0xffffu, wkey[us] >> 16u);
      if (n == 0u) { continue; }
      let r = island_root(n - 1u); let v = wmask[r]; let w = wcol[us];
      wmask[r] = (max(v >> 16u, w >> 16u) << 16u) | min((v & 0xffffu) + (w & 0xffffu), 0xffffu);
    }
    var load: array<u32, BINS>;
    var used: array<u32, BINS>;
    var most = 0u;
    used[0] = ${C.HAS_CABLES ? '2u' : '1u'};
    for (var n = 0u; n < NN; n++) {
      if (wscan[n] != n) { continue; }
      var cost = (wmask[n] >> 16u) * 16u + (wmask[n] & 0xffffu);
      if (n >= NB) { cost += 8u; }  // an articulation without contacts still has joint rows
      if (pin >= 0 && n == island_root(u32(pin))) { load[0] = cost; wmask[n] = 0u; continue; }
      wmask[n] = (cost << 4u) | 15u;
      most = max(most, cost);
    }
    // The overflow color is one serial list, so it keeps everything in one bin.
    let whole = atomicLoad(&sched[S_CSTART + NCOL]) < atomicLoad(&sched[S_CSTART + NCOL + 1u]);
    // The costly half first, each to the least loaded bin.
    for (var pass_ = 0u; pass_ < 2u; pass_++) {
      for (var n = 0u; n < NN; n++) {
        if (wscan[n] != n || (wmask[n] & 15u) != 15u) { continue; }
        let cost = wmask[n] >> 4u;
        if (pass_ == 0u && cost * 2u < most) { continue; }
        var best = 0u;
        if (cost > 0u && !whole) { for (var b = 1u; b < BINS; b++) { if (load[b] < load[best]) { best = b; } } }
        load[best] += cost; used[best] = max(used[best], 1u);
        wmask[n] = best;
      }
    }
    for (var b = 0u; b < BINS; b++) { atomicStore(&sched[S_BMETA + b * 2u], 0u); atomicStore(&sched[S_BMETA + b * 2u + 1u], used[b]); }
  }
  workgroupBarrier();
  for (var n = tid; n < NN; n += WG) { atomicStore(&sched[S_BNODE + n], wmask[island_root(n)]); }
  storageBarrier(); workgroupBarrier();
  for (var us = tid; us < nu; us += WG) {
    let n = unit_nodes(us); let m = max(n.x, n.y);
    atomicStore(&sched[S_BUNIT + us], select(0u, atomicLoad(&sched[S_BNODE + u32(max(m, 0))]), m >= 0));
  }
  storageBarrier(); workgroupBarrier();
  for (var row = tid; row < total; row += WG) {
    let b = atomicLoad(&sched[S_BUNIT + atomicLoad(&sched[S_RUNIT + row])]);
    atomicAdd(&sched[S_BCUR + b * (NCOL + 2u) + atomicLoad(&sched[S_PCOL + row])], 1u);
    atomicAdd(&sched[S_BCUR + b * (NCOL + 2u) + NCOL + 1u], 1u);
  }
  storageBarrier(); workgroupBarrier();
  if (tid < BINS) {
    var acc = 0u; var ncol = 0u;
    for (var b = 0u; b < tid; b++) { acc += atomicLoad(&sched[S_BCUR + b * (NCOL + 2u) + NCOL + 1u]); }
    let o = tid * (NCOL + 2u);
    // The solve reads the starts up to the last color in use, then the overflow color's (NCOL, NCOL + 1).
    let used_c = atomicLoad(&sched[S_META + 1u]);
    for (var c = 0u; c <= min(used_c, NCOL); c++) {
      let n = atomicLoad(&sched[S_BCUR + o + c]);
      atomicStore(&sched[S_BCSTART + o + c], acc);
      atomicStore(&sched[S_BCUR + o + c], acc);
      acc += n;
      if (n > 0u) { ncol = c + 1u; }
    }
    if (used_c < NCOL) { atomicStore(&sched[S_BCSTART + o + NCOL], acc); }
    atomicStore(&sched[S_BCSTART + o + NCOL + 1u], acc);
    atomicStore(&sched[S_BMETA + tid * 2u], ncol);
  }
  storageBarrier(); workgroupBarrier();
  if (atomicLoad(&sched[S_CSTART + NCOL]) == atomicLoad(&sched[S_CSTART + NCOL + 1u])) {
    for (var row = tid; row < total; row += WG) {
      let b = atomicLoad(&sched[S_BUNIT + atomicLoad(&sched[S_RUNIT + row])]);
      let slot = atomicAdd(&sched[S_BCUR + b * (NCOL + 2u) + atomicLoad(&sched[S_PCOL + row])], 1u);
      if (slot < MAXC) { atomicStore(&sched[S_PORD + slot], row); }
    }
  }
}
`;
}

function prepareSchedHelpersWGSL(f, C) {
  const { hasSleep } = f;
  return /* wgsl */ `
const WG: u32 = PWG;
var<workgroup> wkey: array<u32, MAXU>;
var<workgroup> wcol: array<u32, MAXU>;
var<workgroup> wmask: array<u32, NBP * NCOLW>;
var<workgroup> wscan: array<u32, WG>;
var<workgroup> wcount: array<atomic<u32>, NCOL + 2u>;
var<workgroup> watomic_copy: u32;
var<workgroup> wbuck: array<u32, NCOL + 1u>;
var<workgroup> whcnt: array<atomic<u32>, 64>;
var<workgroup> whoff: array<u32, 64>;
var<workgroup> wexact: u32;
var<workgroup> wsh: u32;
var<workgroup> wnu: u32;
var<workgroup> wnwalk: u32;
var<workgroup> wnc: u32;
var<workgroup> wsgsum: array<u32, 32>;
var<workgroup> wov: vec2u;

fn uniform_atomic_load(tid: u32, p: ptr<workgroup, atomic<u32>>) -> u32 {
  workgroupBarrier();
  if (tid == 0u) { watomic_copy = atomicLoad(p); }
  return workgroupUniformLoad(&watomic_copy);
}

fn first_free_color(a: i32, b: i32, exact: u32, idx: u32) -> u32 {
  for (var w = 0u; w < NCOLW; w++) {
    let base = w * 32u;
    if (base >= exact) { break; }
    var used = 0u;
    if (a >= 0) { used |= wmask[u32(a) * NCOLW + w]; }
    if (b >= 0) { used |= wmask[u32(b) * NCOLW + w]; }
    let rem = exact - base;
    if (rem < 32u) { used |= (0xffffffffu << rem); }
    if (used != 0xffffffffu) {
      let k = countTrailingZeros(~used);
      if (a >= 0) { wmask[u32(a) * NCOLW + w] |= 1u << k; }
      if (b >= 0) { wmask[u32(b) * NCOLW + w] |= 1u << k; }
      return base + k;
    }
  }
  if (exact < NCOL) { return exact + (idx % NBATCH); }
  return NCOL;
}

fn pair_heaviness(a: i32, b: i32) -> u32 {
  var comp = 0.0;
  if (a >= 0 && body_kind(a) != 3u && (body_flags(a) & 1u) == 0u) { comp += body_inv_mass(a); }
  if (b >= 0 && body_kind(b) != 3u && (body_flags(b) & 1u) == 0u) { comp += body_inv_mass(b); }
  if (comp <= 0.0) { return 63u; }
  return u32(clamp(32.0 - floor(2.0 * log2(comp)), 1.0, 62.0));
}
fn pair_bid(a: i32, b: i32, idx: u32) -> u32 {
  return (pair_heaviness(a, b) << 26u) | ((idx * 0x00f1bbcdu) & 0x03ffffffu);
}
fn contact_shape_pair(c: u32) -> vec2u {
  let c4 = contacts[c * 5u + 4u];
  return vec2u(u32(c4.z), u32(c4.w));
}

fn first_free_exact(a: i32, b: i32, exact: u32) -> u32 {
  for (var w = 0u; w < NCOLW; w++) {
    let base = w * 32u;
    if (base >= exact) { break; }
    var used = 0u;
    if (a >= 0) { used |= wmask[u32(a) * NCOLW + w]; }
    if (b >= 0) { used |= wmask[u32(b) * NCOLW + w]; }
    let rem = exact - base;
    if (rem < 32u) { used |= (0xffffffffu << rem); }
    if (used != 0xffffffffu) {
      let k = countTrailingZeros(~used);
      if (a >= 0) { wmask[u32(a) * NCOLW + w] |= 1u << k; }
      if (b >= 0) { wmask[u32(b) * NCOLW + w] |= 1u << k; }
      return base + k;
    }
  }
  return exact;
}

fn color_in_order(tid: u32, n: u32, exact: u32, base: u32) {
  if (exact >= NCOL) {
    workgroupBarrier();
    if (tid == 0u) {
      for (var i = 0u; i < n; i++) {
        let key = wkey[i];
        if (key != 0xffffffffu) { wcol[i] = first_free_color(i32(key & 0xffffu) - 1, i32(key >> 16u) - 1, exact, base + i); }
      }
    }
    workgroupBarrier();
    return;
  }
  for (var h = tid; h < 64u; h += WG) { atomicStore(&whcnt[h], 0u); }
  workgroupBarrier();
  for (var i = tid; i < n; i += WG) {
    let key = wkey[i];
    if (key == 0xffffffffu) { wcol[i] = 0u; continue; }
    let a = i32(key & 0xffffu) - 1; let b = i32(key >> 16u) - 1;
    let h = pair_heaviness(a, b);
    wcol[i] = h;
    atomicAdd(&whcnt[h], 1u);
    let c = atomicLoad(&sched[S_WALK + base + i]);
    let sp = select(vec2u(0u, 0u), contact_shape_pair(c), c < MAXC);
    rows[i] = vec4f(0.0, 0.0, bitcast<f32>(sp.x), bitcast<f32>(sp.y));
  }
  storageBarrier(); workgroupBarrier();
  if (tid == 0u) {
    var acc = 0u;
    var active_buckets = 0u;
    for (var hh = 0u; hh < 64u; hh++) {
      let h = 63u - hh;
      let cnt = atomicLoad(&whcnt[h]);
      whoff[h] = acc;
      acc += cnt;
      if (cnt > 0u) { active_buckets++; }
    }
    var batch_seq = 0u;
    if (active_buckets <= 1u) {
      var prev_sp = vec2u(0xffffffffu, 0xffffffffu);
      for (var i = 0u; i < n; i++) {
        let key = wkey[i];
        if (key == 0xffffffffu) { continue; }
        let a = i32(key & 0xffffu) - 1; let b = i32(key >> 16u) - 1;
        var col = first_free_exact(a, b, exact);
        if (col >= exact) {
          let r = rows[i];
          let sp = vec2u(bitcast<u32>(r.z), bitcast<u32>(r.w));
          if (any(sp != prev_sp)) { batch_seq++; prev_sp = sp; }
          col = exact + ((((batch_seq * 0x00f1bbcdu) & 0x03ffffffu) + i) % NBATCH);
        }
        wcol[i] = col;
      }
    } else {
      for (var i = 0u; i < n; i++) {
        if (wkey[i] == 0xffffffffu) { continue; }
        let h = wcol[i];
        let pos = whoff[h];
        whoff[h] = pos + 1u;
        rows[pos].x = bitcast<f32>(i);
      }
      var prev_h = 0xffffffffu;
      var prev_sp = vec2u(0xffffffffu, 0xffffffffu);
      for (var k = 0u; k < acc; k++) {
        let i = bitcast<u32>(rows[k].x);
        let h = wcol[i];
        if (h != prev_h) { prev_h = h; prev_sp = vec2u(0xffffffffu, 0xffffffffu); }
        let key = wkey[i];
        let a = i32(key & 0xffffu) - 1; let b = i32(key >> 16u) - 1;
        var col = first_free_exact(a, b, exact);
        if (col >= exact) {
          let r = rows[i];
          let sp = vec2u(bitcast<u32>(r.z), bitcast<u32>(r.w));
          if (any(sp != prev_sp)) { batch_seq++; prev_sp = sp; }
          col = exact + ((((batch_seq * 0x00f1bbcdu) & 0x03ffffffu) + i) % NBATCH);
        }
        wcol[i] = col;
      }
    }
  }
  workgroupBarrier();
}

${
  C.SG32
    ? `fn scan_sg(tid: u32) {
  let incl = subgroupInclusiveAdd(wscan[tid]);
  if (tid % 32u == 31u) { wsgsum[tid / 32u] = incl; }
  workgroupBarrier();
  if (tid < 32u) { let t = select(0u, wsgsum[tid], tid < WG / 32u); wsgsum[tid] = subgroupExclusiveAdd(t); }
  workgroupBarrier();
  wscan[tid] = incl + wsgsum[tid / 32u];
  workgroupBarrier();
}
fn scan(tid: u32) { scan_sg(tid); }
`
    : `fn scan(tid: u32) {
  for (var off = 1u; off < WG; off <<= 1u) {
    var v = 0u;
    if (tid >= off) { v = wscan[tid - off]; }
    workgroupBarrier();
    wscan[tid] += v;
    workgroupBarrier();
  }
}
`
}
const BP_BINS = array<vec3f, 20>(
  vec3f(-0.57095543, 0.75026579, 0.33333337), vec3f(-0.64404845, 0.17218052, 0.74535593),
  vec3f(-0.86918069, -0.36525859, 0.33333330), vec3f(-0.93522697, -0.11932883, -0.33333339),
  vec3f(-0.75091368, 0.57010308, -0.33333336), vec3f(0.36427171, 0.86959472, -0.33333337),
  vec3f(-0.17291149, 0.64385240, -0.74535609), vec3f(0.47113684, 0.47167205, 0.74535599),
  vec3f(0.11826704, 0.93536185, 0.33333335), vec3f(0.17291155, -0.64385245, 0.74535603),
  vec3f(0.0, 0.0, 1.0), vec3f(-0.11826707, -0.93536184, -0.33333335),
  vec3f(-0.36427169, -0.86959473, 0.33333337), vec3f(0.0, 0.0, -1.0),
  vec3f(-0.47113677, -0.47167196, -0.74535609), vec3f(0.93522695, 0.11932898, 0.33333339),
  vec3f(0.75091367, -0.57010306, 0.33333340), vec3f(0.57095545, -0.75026579, -0.33333334),
  vec3f(0.64404840, -0.17218051, -0.74535597), vec3f(0.86918063, 0.36525872, -0.33333332));
struct BPC { k: vec3u, pos: vec2f, gap: f32, pk: u32 };
fn fflip(f: f32) -> u32 { let i = bitcast<u32>(f); return i ^ (select(0u, 0xffffffffu, (i >> 31u) != 0u) | 0x80000000u); }
fn bp_contact(c: u32) -> BPC {
  let c0 = contacts[c * 5u]; let c1 = contacts[c * 5u + 1u]; let cm = contacts[c * 5u + 2u]; let c4 = contacts[c * 5u + 4u];
  let a = i32(cm.x); let b = i32(cm.y);
  let ga = u32(c4.z); let gb = u32(c4.w);
  let ng = select(c1.xyz, -c1.xyz, gb < ga);
  let rb = select(b, a, a >= 0);
  var org = vec3f(0.0);
  if (rb >= 0) { let q = poses[P_BODY + u32(rb) * 2u + 1u]; org = poses[P_BODY + u32(rb) * 2u].xyz - qrot(q, body_com_local(rb)); }
  var bin = 0u; var bd = -2.0;
  for (var i = 0u; i < 20u; i++) { let d = dot(ng, BP_BINS[i]); if (d > bd) { bd = d; bin = i; } }
  let fn_ = BP_BINS[bin];
  let rv = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(fn_.y) < 0.9);
  let u = normalize(rv - dot(rv, fn_) * fn_); let v = cross(fn_, u);
  let x = c0.xyz - org;
  let pos = vec2f(dot(x, u), dot(x, v));
  let cx = u32(i32(clamp(floor(pos.x / F_BP_CELL + 0.5), -31.0, 31.0)) + 31);
  let cy = u32(i32(clamp(floor(pos.y / F_BP_CELL + 0.5), -31.0, 31.0)) + 31);
  let qx = u32(i32(clamp(floor(pos.x * 2000.0), -32768.0, 32767.0)) + 32768);
  let qy = u32(i32(clamp(floor(pos.y * 2000.0), -8192.0, 8191.0)) + 8192);
  return BPC(vec3u(min(ga, gb), max(ga, gb), bin | (cx << 5u) | (cy << 11u)), pos, c0.w, (qx << 15u) | (qy << 1u) | 1u);
}
const BP_DIRS = array<vec2f, 6>(
  vec2f(1.0, 0.0), vec2f(0.5, 0.8660254037844386), vec2f(-0.5, 0.8660254037844386),
  vec2f(-1.0, 0.0), vec2f(-0.5, -0.8660254037844386), vec2f(0.5, -0.8660254037844386),
);
fn bp_value(g: BPC, q: u32) -> vec2u {
  if (q == 6u) { return vec2u(fflip(-g.gap), g.pk); }
  if (q > 6u && g.gap > 0.0) { return vec2u(0u); }
  return vec2u(fflip(dot(g.pos, BP_DIRS[select(q, q - 7u, q > 6u)])), g.pk);
}
fn unit_of(p: u32, nu: u32) -> u32 {
  var lo = 0u; var hi = nu;
  for (var it = 0u; it < 32u && hi - lo > 1u; it++) {
    let mid = (lo + hi) / 2u;
    if (atomicLoad(&sched[S_USTART + mid]) <= p) { lo = mid; } else { hi = mid; }
  }
  return lo;
}
// Hash table in S_RHT of the first contact p of each group (same unit and key), stored as ~p (0 = empty). Filled
// concurrently without compare-exchange (see WARM_TABLE in solve.js): the lower contact keeps a slot, and the
// invocation that displaces one of another group carries it on. After a barrier a whole group finds the same entry, or none.
fn same_group(p: u32, q: u32, nu: u32) -> bool {
  return atomicLoad(&sched[S_RK2 + p]) == atomicLoad(&sched[S_RK2 + q]) && atomicLoad(&sched[S_RK0 + p]) == atomicLoad(&sched[S_RK0 + q])
    && atomicLoad(&sched[S_RK1 + p]) == atomicLoad(&sched[S_RK1 + q]) && unit_of(p, nu) == unit_of(q, nu);
}
fn group_hash(p: u32, nu: u32) -> u32 {
  return (unit_of(p, nu) * 2654435761u) ^ (atomicLoad(&sched[S_RK0 + p]) * 2246822519u) ^ (atomicLoad(&sched[S_RK1 + p]) * 3266489917u) ^ (atomicLoad(&sched[S_RK2 + p]) * 668265263u);
}
fn group_insert(p: u32, nu: u32, mask: u32) {
  var v = ~p;
  var h = group_hash(p, nu) & mask;
  for (var probe = 0u; probe < 64u; probe++) {
    let old = atomicMax(&sched[S_RHT + h], v);
    if (old == 0u || same_group(~old, ~v, nu)) { return; }
    v = min(v, old);
    h = (h + 1u) & mask;
  }
}
// The group's first contact, or 0xffffffff if it found no slot.
fn group_find(p: u32, nu: u32, mask: u32) -> u32 {
  var h = group_hash(p, nu) & mask;
  for (var probe = 0u; probe < 64u; probe++) {
    let v = atomicLoad(&sched[S_RHT + h]);
    if (v == 0u) { break; }
    if (same_group(~v, p, nu)) { return ~v; }
    h = (h + 1u) & mask;
  }
  return 0xffffffffu;
}
const UNIT_HEAD: u32 = 1u;
fn contact_pair(c: u32) -> u32 {
  let m = contacts[c * 5u + 2u];
  return u32(i32(m.x) + 1) | (u32(i32(m.y) + 1) << 16u);
}
fn pair_asleep(a: i32, b: i32) -> bool {
  if (body_inactive(a) || body_inactive(b)) { return true; }
${
  hasSleep
    ? `  let na = body_node(a); let nb = body_node(b);
  return (na < 0 || node_asleep(na)) && (nb < 0 || node_asleep(nb));`
    : '  return false;'
}
}
fn sort_overflow_color(tid: u32, nc: u32, totp: u32) {
  if (tid == 0u) {
    let o0 = min(atomicLoad(&sched[S_CSTART + NCOL]), MAXC);
    wov = vec2u(o0, min(atomicLoad(&sched[S_CSTART + NCOL + 1u]), MAXC) - o0);
  }
  let ov = workgroupUniformLoad(&wov);
  let o0 = ov.x; let m = ov.y;
  if (m < 2u) { return; }
  if (m > MAXU) {
    if (tid == 0u) {
      var k = 0u;
      for (var c = 0u; c < nc; c++) {
        let row = atomicLoad(&sched[S_ROWOF + c]);
        if (row < totp && atomicLoad(&sched[S_PCOL + row]) == NCOL && k < m) { atomicStore(&sched[S_PORD + o0 + k], row); k++; }
      }
    }
    storageBarrier(); workgroupBarrier();
    return;
  }
  var n2 = 2u;
  for (var t = 0u; t < 12u && n2 < m; t++) { n2 <<= 1u; }
  for (var i = tid; i < n2; i += WG) {
    var v = 0xffffffffu;
    if (i < m) { let row = atomicLoad(&sched[S_PORD + o0 + i]); v = (atomicLoad(&sched[S_RCON + row]) << 13u) | row; }
    wkey[i] = v;
  }
  workgroupBarrier();
  for (var k = 2u; k <= n2; k <<= 1u) {
    for (var j = k >> 1u; j > 0u; j >>= 1u) {
      for (var t = tid; t < n2 / 2u; t += WG) {
        let i = 2u * j * (t / j) + t % j; let l = i + j;
        let a = wkey[i]; let b = wkey[l];
        if ((a > b) == ((i & k) == 0u)) { wkey[i] = b; wkey[l] = a; }
      }
      workgroupBarrier();
    }
  }
  for (var i = tid; i < m; i += WG) { atomicStore(&sched[S_PORD + o0 + i], wkey[i] & 0x1fffu); }
  storageBarrier(); workgroupBarrier();
}
`;
}

// Row scheduling and the inverse-inertia pass must agree, including for
// brakes on free-spinning shafts with no passive friction or limits.
function frictionRow(C) {
  return C.A_BRAKE === undefined ? 'dof_passive(d).y > 0.0' : 'dof_passive(d).y > 0.0 || art[A_BRAKE + d] > 0.0';
}

// Parallel-compiled split prepare stages (used when LONGEST_FIRST == 0):
//   1. preparePre: clears + sleep_islands + drives/controllers + art_fk/art_factor + VLIM_FREE
//   2. prepareSched: grouping + compaction + contact reduction + coloring + CSTART/PORD/overflow sort
//   3. prepareResp (if hasArt || hasCables): link_response/dof_hinv + rod_build_split_response
//   4. prepareRows: Phase 6 contact row build + Phase 7 dense rows
//   5. preparePatch (if hasPatch || hasTors): build_torsion + build_patch/build_patch_cooperative
export function prepareSplitStages(C) {
  const f = prepareFlags(C);
  const {
    hasArt,
    hasLoops,
    hasMimics,
    hasDense,
    hasSleep,
    hasPatch,
    hasExtra,
    hasTors,
    sparseTors,
    hasAng,
    hasAngArt,
    hasFmode,
    hasCompl,
    hasVlim,
    hasVlimFree,
    hasCables,
    hasRest,
    hertzOn,
    hasPrepAmort,
    hasDiffTape,
    ctrlKind,
  } = f;
  const defs = defaultsWGSL(C, PREPARE_DEFAULTS);
  const stages = [];

  // Stage 1: preparePre
  const preUses = ['statF', 'statU', 'poses', 'vel', 'counters', 'contacts', 'sched', 'warm', 'art'];
  const preCode =
    HEADER(C, preUses) +
    defs +
    BODY +
    (hasArt ? ART_PREPARE_PRE : ART_MIN) +
    /* wgsl */ `
const WG: u32 = PWG;
${
  hasSleep
    ? `var<workgroup> watomic_copy: u32;
fn uniform_atomic_load(tid: u32, p: ptr<workgroup, atomic<u32>>) -> u32 {
  workgroupBarrier();
  if (tid == 0u) { watomic_copy = atomicLoad(p); }
  return workgroupUniformLoad(&watomic_copy);
}
`
    : ''
}${prepareSleepWGSL(C, f)}${prepareJumpRopeCtrlWGSL(f)}
@compute @workgroup_size(PWG)
fn main(@builtin(local_invocation_index) tid: u32) {
  let reschedule = (P.amort.x == 0u) || ((P.amort.x & 1u) != 0u);
  if (reschedule) {
    let uh_ext = min(atomicLoad(&sched[S_UH_EXT]), UH);
    for (var i = tid; i < uh_ext; i += WG) { atomicStore(&sched[S_HKEY + i], 0u); atomicStore(&sched[S_HCNT + i], 0u); }
    for (var i = tid; i < NBP; i += WG) { atomicStore(&sched[S_LINKHIT + i], 0u); }
  }
  let write_gen = 1u - P.parity;
  let read_gen = P.parity;
  let wbase = write_gen * WH;
  let wh_cap = MAXC + MAXDENSE;
  let wh_write = atomicLoad(&sched[S_WH_EXT + write_gen]);
  if (wh_write <= wh_cap) {
    for (var i = tid; i < wh_write; i += WG) {
      let h = atomicLoad(&sched[S_WH_LIST + write_gen * wh_cap + i]);
      atomicStore(&warm[wbase + h], 0u);
    }
  } else {
    for (var i = tid; i < WH; i += WG) { atomicStore(&warm[wbase + i], 0u); }
  }
  let wh_prev = atomicLoad(&sched[S_WH_EXT + read_gen]);
  if (wh_prev <= wh_cap) {
    for (var i = tid; i < wh_prev; i += WG) {
      let h = atomicLoad(&sched[S_WH_LIST + read_gen * wh_cap + i]);
      atomicStore(&sched[S_WWIN + h], 0u);
    }
  } else {
    for (var i = tid; i < WH; i += WG) { atomicStore(&sched[S_WWIN + i], 0u); }
  }
${
  hasPatch
    ? `  let ah_cap = MAXU * 2u;
  let ah_write = atomicLoad(&sched[S_AH_EXT + write_gen]);
  if (ah_write <= ah_cap) {
    for (var i = tid; i < ah_write; i += WG) {
      let h = atomicLoad(&sched[S_AH_LIST + write_gen * ah_cap + i]);
      atomicStore(&warm[AK + write_gen * AH + h], 0u);
    }
  } else {
    for (var i = tid; i < AH; i += WG) { atomicStore(&warm[AK + write_gen * AH + i], 0u); }
  }
`
    : ''
}  if (tid == 0u) {
    atomicStore(&sched[S_META + 5u], 0u);
    atomicStore(&sched[S_META + 6u], 0u);
    atomicStore(&sched[S_META + 8u], 0u);
  }
${
  hasSleep
    ? `  storageBarrier(); workgroupBarrier();
  sleep_islands(tid);
`
    : ''
}  storageBarrier(); workgroupBarrier();
  if (tid == 0u) {
    atomicStore(&sched[S_WH_EXT + write_gen], 0u);
${hasPatch ? '    atomicStore(&sched[S_AH_EXT + write_gen], 0u);\n    atomicStore(&sched[S_PACT_CNT], 0u);\n' : ''}  }
  storageBarrier(); workgroupBarrier();
${
  hasArt
    ? `  if (tid < P.driven) {
    let ramp = (P.phase + (f32(P.substep) + 0.5) * P.dt) * 60.0 - 0.5;
    let frame = clamp(select(ramp, P.phase * 60.0, TGT_HELD == 1u), 0.0, f32(P.path_frames - 1u));
    let a = u32(frame);
    let b = min(a + 1u, P.path_frames - 1u);
    let pa = statF[SF_PATH + (a * P.driven + tid) / 4u][(a * P.driven + tid) % 4u];
    let pb = statF[SF_PATH + (b * P.driven + tid) / 4u][(b * P.driven + tid) % 4u];
    var value = mix(pa, pb, frame - f32(a));
    if (tid < P.integral_count) {
      if (P.substep == 0u) {
        let err = clamp(value - art[A_Q + tid], -0.08, 0.08);
        art[A_INT + tid] = clamp(art[A_INT + tid] + 3.0 * P.frame_dt * err, -0.12, 0.12);
      }
      value += art[A_INT + tid];
    }
    art[A_TGT + tid] = value;
  }
`
    : ''
}${
      ctrlKind === 1
        ? `  if (CTRL_KIND == 1u && tid == 0u) {
    let c = statF[SF_CTRL];
    art[A_TGTV + CTRL_B] = c.y * clamp(art[A_Q + CTRL_A] / c.x, 0.0, 1.0);
  }
`
        : ''
    }${
      ctrlKind === 2
        ? `  if (CTRL_KIND == 2u && tid == 0u) {
    let c = statF[SF_CTRL];
    let t = P.phase + (f32(P.substep) + 0.5) * P.dt;
    let ramp = max(c.y, 1e-6);
    let s = clamp(t / ramp, 0.0, 1.0);
    let v = c.x * s;
    let q_ref = select(0.5 * c.x * t * t / ramp, c.x * (t - 0.5 * ramp), t >= ramp);
    let q_cur = art[A_Q + CTRL_A];
    art[A_TGT + CTRL_B] = clamp(q_ref, q_cur - c.z, q_cur + c.z);
    art[A_TGTV + CTRL_B] = v;
  }
`
        : ''
    }${
      ctrlKind === 4
        ? `  if (CTRL_KIND == 4u && tid == 0u && P.substep == 0u) {
    ctrl_jump_rope_step();
  }
`
        : ''
    }${
      hasArt
        ? `  storageBarrier(); workgroupBarrier();
  if (tid < NA) {
${
  hasVlim
    ? `    {
      let ai = art_info(tid);
      var ratio = 1.0;
      for (var k = 0u; k < ai.w; k++) {
        let d = ai.z + k; let vl = dof_passive(d).z;
        if (vl < 0.0 || fused_dof(d)) { continue; }
        let s = abs(art[A_QD + d]);
        if (s > vl) { ratio = min(ratio, vl / s); }
      }
      if (ratio < 1.0) {
        for (var k = 0u; k < ai.w; k++) {
          let d = ai.z + k;
          if (scalar_dof(d) && !fused_dof(d)) { art[A_QD + d] *= ratio; }
        }
      }
      var any = false;
      for (var k = 0u; k < ai.w; k++) {
        let d = ai.z + k;
        let on = abs(art[A_QD + d]) >= F_VLIM_FRAC * dof_passive(d).z;
        let scaled = ratio < 1.0 && scalar_dof(d) && !fused_dof(d);
        art[A_VLG + d] = select(0.0, 1.0, on);  // the solve writes 2 when the limit binds
        art[A_VSC + d] = select(1.0, ratio, scaled);
        any = any || (on && dof_passive(d).z >= 0.0 && scalar_dof(d));
      }
      art[A_AVL + tid] = select(0.0, 1.0, any);
    }
`
    : ''
}    let ai = art_info(tid);
    var n = 0u;
    for (var k = 0u; k < ai.w; k++) {
      let d = ai.z + k; let lim = dof_limit(d);
      var on = false;
      if (lim.z > 0.5) {
        let l = u32(lim.w);
        if (link_type(l) == JT_DISTANCE) {
          let qs = link_qs(l);
          let p = vec3f(art[A_Q + qs], art[A_Q + qs + 1u], art[A_Q + qs + 2u]);
          let dist = length(p);
          let v = vec3f(art[A_QD + d], art[A_QD + d + 1u], art[A_QD + d + 2u]);
          let g = F_JL_GAP + F_JL_SPEED * P.dt${hasPrepAmort ? ' * f32(max(P.amort.y, 1u))' : ''} * length(v);
          on = (lim.x > -1e5 && dist <= lim.x + g) || (lim.y < 1e5 && dist >= lim.y - g);
        } else {
          let q = art[A_Q + link_qs(l) + d - link_dof(l)];
          let g = F_JL_GAP + F_JL_SPEED * P.dt${hasPrepAmort ? ' * f32(max(P.amort.y, 1u))' : ''} * abs(art[A_QD + d]);
          on = q <= lim.x + g || q >= lim.y - g;
        }
      }
      art[A_LG + d] = select(0.0, 1.0, on);
      let dr = dof_drive(d);
      let row = on || ${frictionRow(C)} || JFL == 1u || (DRIVE_ROWS == 1u && (dr.y > 0.0 || dr.z > 0.0));
      if (row && (scalar_dof(d) || (on && link_type(u32(lim.w)) == JT_DISTANCE))) { art[A_RL + ai.z + n] = f32(d); n++; }
    }
    art[A_RLN + tid] = f32(n);
    art_fk(tid); art_factor(tid);
  }
`
        : ''
    }${
      hasVlimFree
        ? `  for (var b = tid; b < NB; b += WG) {
    if (body_kind(i32(b)) != 1u) { continue; }
    let lim = body_limits(i32(b));
    let v = vel[b * 2u].xyz; let w = vel[b * 2u + 1u].xyz;
    for (var k = 0u; k < 3u; k++) {
      art[A_VLG + ND + b * 6u + k] = select(0.0, 1.0, abs(v[k]) >= F_VLIM_FRAC * lim.y);
      art[A_VLG + ND + b * 6u + 3u + k] = select(0.0, 1.0, abs(w[k]) >= F_VLIM_FRAC * lim.z);
    }
  }
`
        : ''
    }}
`;
  stages.push({ name: 'preparePre', code: preCode, uses: preUses, groups: 1 });

  // Stage 2: prepareSched (grouping + compaction + reduction + coloring + CSTART/PORD/overflow sort)
  const schedUses = hasSleep
    ? ['statF', 'statU', 'poses', 'counters', 'contacts', 'sched', 'rows', 'art']
    : ['statF', 'statU', 'poses', 'counters', 'contacts', 'sched', 'rows'];
  const schedCode =
    (C.SG ? 'enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n' : '') +
    HEADER(C, schedUses) +
    defs +
    BODY +
    (hasSleep ? ART_MIN : '') +
    prepareSchedHelpersWGSL(f, C) +
    ((C.BINS ?? 1) > 1 ? buildBinsWGSL(C) : '') +
    (hasSleep ? 'var<workgroup> wsleep_changed: u32;\n' : '') +
    /* wgsl */ `
@compute @workgroup_size(PWG)
fn main(@builtin(local_invocation_index) tid: u32) {
${hasSleep ? '  if (tid == 0u) { wsleep_changed = atomicLoad(&sched[S_META + 8u]); }\n' : ''}  let force_sched = (P.amort.x == 0u) || ((P.amort.x & 1u) != 0u);
  // Uniform across the workgroup: the return below must not make later workgroupUniformLoads non-uniform.
  let sleep_changed = ${hasSleep ? 'workgroupUniformLoad(&wsleep_changed) != 0u' : 'false'};
  if (!force_sched && !sleep_changed) { return; }
  if (!force_sched && sleep_changed) {
    let uh_ext = min(atomicLoad(&sched[S_UH_EXT]), UH);
    for (var i = tid; i < uh_ext; i += WG) { atomicStore(&sched[S_HKEY + i], 0u); atomicStore(&sched[S_HCNT + i], 0u); }
    for (var i = tid; i < NBP; i += WG) { atomicStore(&sched[S_LINKHIT + i], 0u); }
    storageBarrier(); workgroupBarrier();
  }
  for (var i = tid; i < NBP * NCOLW; i += WG) { wmask[i] = 0u; }
  for (var i = tid; i < NCOL + 2u; i += WG) { atomicStore(&wcount[i], 0u); }
  let nc = min(atomicLoad(&counters[1]), MAXC);
  let cch = (nc + WG - 1u) / WG;
  let c_lo = min(tid * cch, nc); let c_hi = min(c_lo + cch, nc);
  var heads = 0u; var dn = 0u;
  var prev = select(0xffffffffu, contact_pair(c_lo - 1u), c_lo > 0u && c_lo < c_hi);
  for (var c = c_lo; c < c_hi; c++) {
    let m = contacts[c * 5u + 2u];
    let a = i32(m.x); let b = i32(m.y);
    let pk = u32(a + 1) | (u32(b + 1) << 16u);
    var cls = 0xfffffffeu;
    if (!pair_asleep(a, b)) {
${
  hasDense
    ? `      if (same_art(a, b)) {
        cls = 0xffffffffu;
        let rows_on = ${hasSleep ? '!node_asleep(body_node(a))' : 'true'};
        if (rows_on) { dn++; }
        atomicStore(&sched[S_CLOCAL + c], select(0u, 1u, rows_on));
      } else {
        cls = select(0u, UNIT_HEAD, c == 0u || prev != pk);
        if (cls != 0u) { heads++; }
      }`
    : `      cls = select(0u, UNIT_HEAD, c == 0u || prev != pk);
      if (cls != 0u) { heads++; }`
}
    }
    atomicStore(&sched[S_CSLOT + c], cls);
    prev = pk;
  }
  wscan[tid] = heads | (dn << 16u);
  workgroupBarrier();
  scan(tid);
  var unit = (wscan[tid] & 0xffffu) - heads;
  let uh_active = min(wscan[WG - 1u] & 0xffffu, UH);
  if (tid == 0u) { atomicStore(&sched[S_UH_EXT], uh_active); }
${
  hasDense
    ? `  var dslot = (wscan[tid] >> 16u) - dn;
  if (tid == 0u) { atomicStore(&sched[S_META + 9u], wscan[WG - 1u] >> 16u); }
`
    : ''
}  var run0 = c_lo;
  if (c_lo < c_hi && atomicLoad(&sched[S_CSLOT + c_lo]) == 0u) {
    for (var k = 0u; k < MAXC && run0 > 0u && contact_pair(run0 - 1u) == contact_pair(c_lo); k++) { run0--; }
  }
  for (var c = c_lo; c < c_hi; c++) {
    let cls = atomicLoad(&sched[S_CSLOT + c]);
${
  hasDense
    ? `    if (cls == 0xffffffffu) {
      if (atomicLoad(&sched[S_CLOCAL + c]) != 0u) {
        atomicStore(&sched[S_CLOCAL + c], dslot + 1u);
        dslot++;
      }
      continue;
    }
`
    : ''
}    if (cls >= 0xfffffffeu) { continue; }
    let cmeta = contacts[c * 5u + 2u];
    let a = i32(cmeta.x); let b = i32(cmeta.y);
    if (cls == UNIT_HEAD) { unit++; run0 = c; }
    let h = unit - 1u;
    if (h >= UH) { atomicStore(&sched[S_CSLOT + c], 0xfffffffeu); continue; }
    if (c == run0) { atomicStore(&sched[S_HKEY + h], contact_pair(c)); }
    atomicAdd(&sched[S_HCNT + h], 1u);
    atomicStore(&sched[S_CSLOT + c], h);
    atomicStore(&sched[S_CLOCAL + c], c - run0);
    let pen_um = u32(clamp(-contacts[c * 5u].w * 1.0e6, 0.0, 1.0e7));
    let hit_val = (pen_um << 2u) | 1u;
    if (a >= 0 && (body_kind(a) == 2u || (HAS_CABLES == 1u && body_kind(a) == 4u))) { atomicMax(&sched[S_LINKHIT + u32(a)], hit_val); }
    if (b >= 0 && (body_kind(b) == 2u || (HAS_CABLES == 1u && body_kind(b) == 4u))) { atomicMax(&sched[S_LINKHIT + u32(b)], hit_val); }
  }
${markClampAnchors(C, 'sched[S_LINKHIT + anchor - 1u]')}  storageBarrier(); workgroupBarrier();
  let per = (uh_active + WG - 1u) / WG;
  var cnt = 0u; var csz = 0u;
  for (var k = 0u; k < per; k++) {
    let h = tid * per + k;
    if (h < uh_active && atomicLoad(&sched[S_HKEY + h]) != 0u) { cnt++; csz += atomicLoad(&sched[S_HCNT + h]); }
  }
  wscan[tid] = cnt | (csz << 16u);
  workgroupBarrier();
  scan(tid);
  var u = (wscan[tid] & 0xffffu) - cnt;
  var woff = (wscan[tid] >> 16u) - csz;
  for (var k = 0u; k < per; k++) {
    let h = tid * per + k;
    if (h >= uh_active) { continue; }
    let key = atomicLoad(&sched[S_HKEY + h]);
    if (key != 0u) {
      if (u < MAXU) {
        wkey[u] = key;
        atomicStore(&sched[S_USIZE_TMP + u], atomicLoad(&sched[S_HCNT + h]));
      }
      atomicStore(&sched[S_SLOT2U + h], u);
      atomicStore(&sched[S_UWOFF + h], woff);
      woff += atomicLoad(&sched[S_HCNT + h]);
      u++;
    }
  }
  if (tid == WG - 1u) { wnu = min(wscan[tid] & 0xffffu, MAXU); wnwalk = wscan[tid] >> 16u; }
  storageBarrier(); workgroupBarrier();
  for (var c = tid; c < nc; c += WG) {
    let h = atomicLoad(&sched[S_CSLOT + c]);
    if (h >= UH) { continue; }
    let u0 = atomicLoad(&sched[S_SLOT2U + h]);
    atomicStore(&sched[S_WALK + atomicLoad(&sched[S_UWOFF + h]) + atomicLoad(&sched[S_CLOCAL + c])], select(c, 0xffffffffu, u0 >= MAXU));
  }
  let nu = wnu;
  if (tid == 0u) { atomicStore(&sched[S_META + 0u], nu); atomicStore(&sched[S_META + 2u], nc); }
  for (var i = tid; i < nu; i += WG) {
    atomicStore(&sched[S_UKEY + i], wkey[i]);
    atomicStore(&sched[S_USIZE + i], atomicLoad(&sched[S_USIZE_TMP + i]));
    wcol[i] = i;
  }
  storageBarrier(); workgroupBarrier();
  let per2 = (MAXU + WG - 1u) / WG;
  var s2 = 0u;
  for (var k = 0u; k < per2; k++) { let i = tid * per2 + k; if (i < nu) { s2 += atomicLoad(&sched[S_USIZE + i]); } }
  wscan[tid] = s2;
  workgroupBarrier();
  scan(tid);
  var off = wscan[tid] - s2;
  for (var k = 0u; k < per2; k++) {
    let i = tid * per2 + k;
    if (i < nu) { atomicStore(&sched[S_USTART + i], off); off += atomicLoad(&sched[S_USIZE + i]); }
  }
  if (tid == 0u) { atomicStore(&sched[S_USTART + nu], wscan[WG - 1u]); }
  storageBarrier(); workgroupBarrier();
  for (var c = tid; c < nc; c += WG) {
    let slot = atomicLoad(&sched[S_CSLOT + c]);
    if (slot >= 0xfffffffeu) { continue; }
    let u0 = atomicLoad(&sched[S_SLOT2U + slot]);
    if (u0 >= MAXU) { continue; }
    atomicStore(&sched[S_CORDER + atomicLoad(&sched[S_USTART + wcol[u0]]) + atomicLoad(&sched[S_CLOCAL + c])], c);
  }
  storageBarrier(); workgroupBarrier();
  let nl = min(atomicLoad(&sched[S_USTART + nu]), MAXC);
  if (tid == 0u) { atomicStore(&wcount[0], 0u); }
  workgroupBarrier();
  for (var p = tid; p < nl; p += WG) {
    let g = bp_contact(atomicLoad(&sched[S_CORDER + p]));
    atomicStore(&sched[S_RK0 + p], g.k.x); atomicStore(&sched[S_RK1 + p], g.k.y); atomicStore(&sched[S_RK2 + p], g.k.z);
    rows[p] = vec4f(g.pos.x, g.pos.y, g.gap, bitcast<f32>(g.pk));
  }
  for (var sp = tid; sp < nu; sp += WG) {
    atomicStore(&sched[S_OSTART + sp], atomicLoad(&sched[S_USTART + sp]));
    if (atomicLoad(&sched[S_USIZE + sp]) > 32u) { atomicStore(&wcount[0], 1u); }
  }
  storageBarrier();
  let use_rht = uniform_atomic_load(tid, &wcount[0]) != 0u;
  let rh = select(0u, min(RH, 1u << (32u - countLeadingZeros(max(nl * 2u, 255u)))), use_rht && nl > 0u);
  if (use_rht) {
    for (var i = tid; i < rh; i += WG) { atomicStore(&sched[S_RHT + i], 0u); }
    storageBarrier(); workgroupBarrier();
    for (var p = tid; p < nl; p += WG) { group_insert(p, nu, rh - 1u); }
    storageBarrier(); workgroupBarrier();
  }
  for (var p = tid; p < nl; p += WG) {
    let u_id = unit_of(p, nu);
    let st = atomicLoad(&sched[S_USTART + u_id]);
    let k0 = atomicLoad(&sched[S_RK0 + p]); let k1 = atomicLoad(&sched[S_RK1 + p]); let k2 = atomicLoad(&sched[S_RK2 + p]);
    var lead = p;
    var found = false;
    if (use_rht) {
      let m = group_find(p, nu, rh - 1u);
      if (m != 0xffffffffu) { lead = m; found = true; }
    }
    if (!found) {
      for (var m = st; m < p; m++) {
        if (atomicLoad(&sched[S_RK2 + m]) == k2 && atomicLoad(&sched[S_RK0 + m]) == k0 && atomicLoad(&sched[S_RK1 + m]) == k1) { lead = m; break; }
      }
    }
    atomicStore(&sched[S_LEAD + p], lead);
    if (lead == p) {
      for (var q = 0u; q < 26u; q++) { atomicStore(&sched[S_SLOT + p * 26u + q], 0u); }
    }
  }
  storageBarrier(); workgroupBarrier();
  for (var p = tid; p < nl; p += WG) {
    let rp = rows[p];
    let g = BPC(vec3u(0u), rp.xy, rp.z, bitcast<u32>(rp.w));
    let sl = S_SLOT + atomicLoad(&sched[S_LEAD + p]) * 26u;
    let qmax = select(13u, 7u, rp.z > 0.0);
    for (var q = 0u; q < qmax; q++) { let v = bp_value(g, q); if (v.y != 0u) { atomicMax(&sched[sl + q * 2u], v.x); } }
  }
  storageBarrier(); workgroupBarrier();
  for (var p = tid; p < nl; p += WG) {
    let rp = rows[p];
    let g = BPC(vec3u(0u), rp.xy, rp.z, bitcast<u32>(rp.w));
    let sl = S_SLOT + atomicLoad(&sched[S_LEAD + p]) * 26u;
    let qmax = select(13u, 7u, rp.z > 0.0);
    for (var q = 0u; q < qmax; q++) { let v = bp_value(g, q); if (v.y != 0u && v.x == atomicLoad(&sched[sl + q * 2u])) { atomicMax(&sched[sl + q * 2u + 1u], v.y); } }
  }
  storageBarrier(); workgroupBarrier();
  for (var p = tid; p < nl; p += WG) {
    let rp = rows[p];
    let g = BPC(vec3u(0u), rp.xy, rp.z, bitcast<u32>(rp.w));
    let sl = S_SLOT + atomicLoad(&sched[S_LEAD + p]) * 26u;
    let qmax = select(13u, 7u, rp.z > 0.0);
    var win = false;
    for (var q = 0u; q < qmax; q++) {
      let v = bp_value(g, q);
      if (v.y != 0u && v.x == atomicLoad(&sched[sl + q * 2u]) && v.y == atomicLoad(&sched[sl + q * 2u + 1u])) { win = true; break; }
    }
    atomicStore(&sched[S_LEAD + p], select(0u, 1u, win || COMPL == 1u));
  }
  storageBarrier(); workgroupBarrier();
  for (var sp = tid; sp < nu; sp += WG) {
    let n = atomicLoad(&sched[S_USIZE + sp]);
    let st = atomicLoad(&sched[S_USTART + sp]);
    var kept = 0u;
    for (var j = 0u; j < n; j++) {
      if (st + j >= MAXC) { break; }
      if (atomicLoad(&sched[S_LEAD + st + j]) != 0u) { atomicStore(&sched[S_KEPT + st + kept], atomicLoad(&sched[S_CORDER + st + j])); kept++; }
    }
    atomicStore(&sched[S_USIZE + sp], kept);
  }
  storageBarrier(); workgroupBarrier();
  s2 = 0u;
  for (var k = 0u; k < per2; k++) { let i = tid * per2 + k; if (i < nu) { s2 += atomicLoad(&sched[S_USIZE + i]); } }
  wscan[tid] = s2;
  workgroupBarrier();
  scan(tid);
  off = wscan[tid] - s2;
  for (var k = 0u; k < per2; k++) {
    let i = tid * per2 + k;
    if (i < nu) { atomicStore(&sched[S_USTART + i], off); off += atomicLoad(&sched[S_USIZE + i]); }
  }
  if (tid == 0u) { atomicStore(&sched[S_USTART + nu], wscan[WG - 1u]); }
  storageBarrier(); workgroupBarrier();
  let total = min(atomicLoad(&sched[S_USTART + nu]), MAXC);
  for (var i = tid; i < NBP; i += WG) { atomicStore(&sched[S_SHLIST + i], 0u); }
  if (tid == 0u) { wexact = NCOL; wsh = 0u; atomicStore(&sched[S_META + 4u], NCOL); atomicStore(&sched[S_META + 7u], 0u); }
  for (var c = tid; c < nc; c += WG) { atomicStore(&sched[S_ROWOF + c], 0xffffffffu); }
  for (var i = tid; i < NBP * NCOLW; i += WG) { wmask[i] = 0u; }
  for (var i = tid; i < NCOL + 2u; i += WG) { atomicStore(&wcount[i], 0u); }
  for (var sp = tid; sp < nu; sp += WG) { atomicStore(&sched[S_UTC + sp], 0u); atomicStore(&sched[S_UTP + sp], 0u); }
  storageBarrier(); workgroupBarrier();
  for (var row = tid; row < total; row += WG) {
    let sp = unit_of(row, nu);
    let c = atomicLoad(&sched[S_KEPT + atomicLoad(&sched[S_OSTART + sp]) + row - atomicLoad(&sched[S_USTART + sp])]);
    atomicStore(&sched[S_RUNIT + row], sp);
    atomicStore(&sched[S_RCON + row], c);
    if (c < nc) { atomicStore(&sched[S_ROWOF + c], row); }
    let key = atomicLoad(&sched[S_UKEY + sp]);
    let a = i32(key & 0xffffu) - 1; let b = i32(key >> 16u) - 1;
    if (a >= 0) { atomicAdd(&sched[S_SHLIST + u32(a)], 1u); }
    if (b >= 0) { atomicAdd(&sched[S_SHLIST + u32(b)], 1u); }
  }
  storageBarrier(); workgroupBarrier();
  if (tid == 0u) {
    for (var k = 0u; k <= NCOL; k++) { wbuck[k] = 0u; }
    var largest = 0u; var carrying = 0u;
    for (var b = 0u; b < NB; b++) {
      let deg = min(atomicLoad(&sched[S_SHLIST + b]), NCOL);
      if (deg > 0u) { wbuck[deg] += 1u; carrying += 1u; largest = max(largest, deg); }
    }
    var exact = NCOL;
    if (largest > NBATCH && NCOL > NBATCH) {
      let limit = NCOL - NBATCH;
      let outliers = max(carrying / 50u, select(0u, 1u, largest > limit));
      var palette = min(largest, limit);
      var bodies_over = 0u;
      for (var k = NCOL; k >= 1u; k--) {
        if (bodies_over > outliers) { break; }
        if (k <= limit && k + NBATCH < largest) { palette = k; }
        bodies_over += wbuck[k];
      }
      if (palette < largest) { exact = max(palette, 1u); }
    }
    wexact = exact;
    atomicStore(&sched[S_META + 4u], exact);
    wnc = min(wnwalk, MAXC);
  }
  let exact_c = workgroupUniformLoad(&wexact);
  let ncu = workgroupUniformLoad(&wnc);
  for (var base = 0u; base < ncu; base += MAXU) {
    let n = min(MAXU, ncu - base);
    for (var i = tid; i < n; i += WG) {
      let wc = atomicLoad(&sched[S_WALK + base + i]);
      let row = select(0xffffffffu, atomicLoad(&sched[S_ROWOF + min(wc, MAXC - 1u)]), wc < MAXC);
      wkey[i] = select(0xffffffffu, atomicLoad(&sched[S_UKEY + atomicLoad(&sched[S_RUNIT + min(row, MAXC - 1u)])]), row < total);
    }
    color_in_order(tid, n, exact_c, base);
    for (var i = tid; i < n; i += WG) {
      if (wkey[i] == 0xffffffffu) { continue; }
      let c = atomicLoad(&sched[S_WALK + base + i]);
      let row = atomicLoad(&sched[S_ROWOF + c]);
      let col = wcol[i];
      atomicStore(&sched[S_PCOL + row], col);
      atomicAdd(&wcount[col], 1u);
      atomicMax(&sched[S_UTP + atomicLoad(&sched[S_RUNIT + row])], ((col + 1u) << 16u) | c);
    }
    workgroupBarrier();
  }
  storageBarrier(); workgroupBarrier();
  for (var sp = tid; sp < nu; sp += WG) {
    let packed = atomicLoad(&sched[S_UTP + sp]);
    atomicStore(&sched[S_UTC + sp], packed >> 16u);
    atomicStore(&sched[S_UTP + sp], select(0xffffffffu, atomicLoad(&sched[S_ROWOF + (packed & 0xffffu)]), packed != 0u));
  }
  if (exact_c < NCOL) {
    for (var i = tid; i < NBP * NBATCH; i += WG) { atomicStore(&sched[S_SHCNT + i], 0u); }
    storageBarrier(); workgroupBarrier();
    for (var row = tid; row < total; row += WG) {
      let col = atomicLoad(&sched[S_PCOL + row]);
      if (col >= exact_c && col < NCOL) {
        let bi = col - exact_c;
        let key = atomicLoad(&sched[S_UKEY + atomicLoad(&sched[S_RUNIT + row])]);
        let a = i32(key & 0xffffu) - 1; let b = i32(key >> 16u) - 1;
        if (a >= 0) { atomicAdd(&sched[S_SHCNT + u32(a) * NBATCH + bi], 1u); }
        if (b >= 0) { atomicAdd(&sched[S_SHCNT + u32(b) * NBATCH + bi], 1u); }
      }
    }
    storageBarrier(); workgroupBarrier();
    if (tid == 0u) {
      var nsh = 0u;
      for (var b = 0u; b < NB; b++) {
        var is_sh = false;
        for (var bi = 0u; bi < NBATCH; bi++) {
          if (atomicLoad(&sched[S_SHCNT + b * NBATCH + bi]) > 1u) { is_sh = true; break; }
        }
        if (is_sh) {
          atomicStore(&sched[S_SHLIST + nsh], b);
          for (var ff = 0u; ff < 12u; ff++) { atomicStore(&sched[S_SHACC + b * 12u + ff], 0u); }
          nsh += 1u;
        }
      }
      wsh = nsh;
      atomicStore(&sched[S_META + 7u], nsh);
    }
  }
  storageBarrier(); workgroupBarrier();
  if (tid == 0u) {
    var acc = 0u; var ncol = 0u;
    for (var c = 0u; c <= NCOL; c++) {
      let n = atomicLoad(&wcount[c]);
      atomicStore(&sched[S_CSTART + c], acc);
      atomicStore(&wcount[c], acc);
      acc += n;
      if (n > 0u) { ncol = c + 1u; }
    }
    atomicStore(&sched[S_CSTART + NCOL + 1u], acc);
    atomicStore(&sched[S_META + 1u], ncol);
  }
  storageBarrier(); workgroupBarrier();
  for (var row = tid; row < total; row += WG) {
    let slot = atomicAdd(&wcount[atomicLoad(&sched[S_PCOL + row])], 1u);
    if (slot < MAXC) { atomicStore(&sched[S_PORD + slot], row); }
  }
  storageBarrier(); workgroupBarrier();
  sort_overflow_color(tid, nc, total);
${(C.BINS ?? 1) > 1 ? '  build_bins(tid, nu, total);\n' : ''}}
`;
  stages.push({ name: 'prepareSched', code: schedCode, uses: schedUses, groups: 1 });

  // Stage 3: prepareResp (only when hasArt || hasCables)
  if (hasArt || hasCables) {
    const respUses = ['statF', 'statU', 'sched', 'art'];
    const respSg = C.SG && hasCables && (C.ROD_ALL_SPATIAL ?? 0) !== 1 && C.SG32;
    const respCode =
      (respSg ? 'enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n' : '') +
      HEADER(C, respUses) +
      defs +
      BODY +
      (hasArt ? ART_PREPARE_RESP : ART_MIN) +
      /* wgsl */ `
const WG: u32 = PWG;
${hasArt ? 'var<workgroup> wjsplit: array<atomic<u32>, NLP>;\n' : ''}${prepareRodSplitWGSL(C, true)}
@compute @workgroup_size(PWG)
fn main(@builtin(local_invocation_index) tid: u32) {
${
  hasArt
    ? `  for (var i = tid; i < NLP; i += WG) { atomicStore(&wjsplit[i], 0u); }
  workgroupBarrier();
  for (var l = tid; l < NL; l += WG) {
    if (atomicLoad(&sched[S_LINKHIT + u32(link_body(l))]) == 0u) { continue; }
    var j = i32(l);
    loop {
      if (j < 0) { break; }
      atomicAdd(&wjsplit[u32(j)], 1u);
      j = link_parent(u32(j));
    }
  }
  storageBarrier(); workgroupBarrier();
  for (var l = tid; l < NL; l += WG) {
    if (atomicLoad(&sched[S_LINKHIT + u32(link_body(l))]) == 0u) { continue; }
    var path: array<u32, MAXPATH>;
    let np = link_path(l, &path);
    var cnt: array<u32, MAXPATH>;
    for (var i = 0u; i < np; i++) { cnt[i] = atomicLoad(&wjsplit[path[i]]); }
    link_response(l, &cnt);
  }
  for (var d = tid; d < ND; d += WG) {
    let lim = dof_limit(d);
    let dr = dof_drive(d);
    if (lim.z > 0.5 || ${frictionRow(C)} || dof_passive(d).z >= 0.0 || statF[SF_DOF + d * 5u + 3u].w > 0.0 || (DRIVE_ROWS == 1u && (dr.y > 0.0 || dr.z > 0.0))) {
      let l = u32(lim.w);
      if (link_type(l) == JT_DISTANCE) {
        let qs = link_qs(l);
        let p = vec3f(art[A_Q + qs], art[A_Q + qs + 1u], art[A_Q + qs + 2u]);
        let dist = length(p);
        let dir = select(vec3f(1.0, 0.0, 0.0), p / dist, dist > 1e-7);
        art[A_HINV + d] = dof_dist_hinv(l, dir);
      } else {
        art[A_HINV + d] = dof_hinv(l, d - link_dof(l));
      }
    }
  }
`
    : ''
}${hasCables ? `${hasArt ? '  storageBarrier(); workgroupBarrier();\n' : ''}  rod_build_split_response(tid);\n` : ''}}
`;
    stages.push({ name: 'prepareResp', code: respCode, uses: respUses, groups: 1 });
  }

  // Stage 4: prepareRows (Phase 6 contact rows + Phase 7 dense rows)
  const rowsUses = ['statF', 'statU', 'poses', 'vel', 'contacts', 'sched', 'rows', 'warm', 'art'];
  const rowsCode =
    HEADER(C, rowsUses) +
    defs +
    BODY +
    (hasDense ? ART_PREPARE_DENSE : hasArt ? ART_ACCESS : ART_MIN) +
    /* wgsl */ `
const WG: u32 = PWG;
var<workgroup> whertz: vec2f;
${prepareBodyRespWGSL(f, C, true)}${prepareHertzWGSL(f)}${
      hasRest
        ? `
fn restitution_fires(e: f32, phi: f32, vn: f32) -> bool {
  if (e <= 0.0 || vn >= -F_REST_SPEED) { return false; }
  return phi <= 1e-6 || phi + P.dt * vn <= 1e-6;
}
fn pre_twist(b: i32) -> array<vec3f, 2> {
  if (b < 0) { return array<vec3f, 2>(vec3f(0.0), vec3f(0.0)); }
  if (body_kind(b) == 1u${hasCables ? ' || body_kind(b) == 4u' : ''}) { return array<vec3f, 2>(vel[u32(b) * 2u].xyz, vel[u32(b) * 2u + 1u].xyz); }
${
  hasArt
    ? `  if (body_kind(b) == 2u) {
    let o = lo(u32(body_link(b))) + L_V;
    return array<vec3f, 2>(ld3(o + 3u), ld3(o));
  }
`
    : ''
}  return array<vec3f, 2>(vec3f(0.0), vec3f(0.0));
}
`
        : ''
    }${
      hasLoops || hasMimics
        ? `
fn put_bilateral(o: u32, art_id: u32, J: ptr<function, array<f32, JDIM>>, nb: u32, rhs: vec3f) {
  let ai = art_info(art_id);
  for (var r = 0u; r < nb; r++) {
    var tau: array<f32, NDA>; var y: array<f32, NDA>;
    for (var k = 0u; k < NDA; k++) { tau[k] = select(0.0, (*J)[r * NDA + k], k < ai.w); y[k] = 0.0; }
    art_solve_gen(art_id, &tau, &y);
    var kk = 0.0;
    for (var k = 0u; k < ai.w; k++) {
      art[o + DHDR + r * NDA + k] = (*J)[r * NDA + k];
      art[o + DHDR + 3u * NDA + r * NDA + k] = y[k];
      kk += (*J)[r * NDA + k] * y[k];
    }
    art[o + 5u + r] = select(0.0, 1.0 / kk, kk > 1e-12);
  }
  art[o] = f32(art_id); art[o + 1u] = 0.0; art[o + 2u] = 0.0;
  art[o + 4u] = rhs.x; art[o + 22u] = rhs.y; art[o + 23u] = rhs.z;
  art[o + 9u] = 0.0; art[o + 10u] = 0.0; art[o + 11u] = 0.0;
  art[o + 21u] = f32(nb);
}
`
        : ''
    }
@compute @workgroup_size(PWG)
fn main(@builtin(local_invocation_index) tid: u32) {
  if (tid == 0u) {
    whertz = ${hertzOn ? 'contact_hertz_weights(F_CONTACT_HERTZ, P.dt, P.iterations)' : 'vec2f(P.beta, 1.0)'};
  }
  let hertz_w = workgroupUniformLoad(&whertz);
  let nu = atomicLoad(&sched[S_META + 0u]);
  let nc = atomicLoad(&sched[S_META + 2u]);
  let exact_c = atomicLoad(&sched[S_META + 4u]);
  let total = min(atomicLoad(&sched[S_USTART + nu]), MAXC);
  let rbase = P.parity * WH;
  for (var idx = tid; idx < total; idx += WG) {
    let sp = atomicLoad(&sched[S_RUNIT + idx]);
    let c = atomicLoad(&sched[S_RCON + idx]);
    let c0 = contacts[c * 5u]; let c1 = contacts[c * 5u + 1u]; let cmeta = contacts[c * 5u + 2u];
    let a = i32(cmeta.x); let b = i32(cmeta.y);
    let key = max(u32(cmeta.z) | (u32(cmeta.w) << 16u), 1u);
    let p = c0.xyz; let phi = c0.w;
    var n = c1.xyz;
    let nl = length(n);
    if (nl > 1e-6 && nl < 1e15) { n /= nl; } else { n = vec3f(0.0, 0.0, 1.0); }
    let mu = select(0.0, c1.w * F_FSCALE, phi <= F_FGAP);
    var t1 = cross(n, vec3f(1.0, 0.0, 0.0));
    if (dot(t1, t1) < 0.1) { t1 = cross(n, vec3f(0.0, 1.0, 0.0)); }
    t1 = normalize(t1);
    let t2 = cross(n, t1);
    var ca = vec3f(0.0); var cb = vec3f(0.0);
    if (a >= 0) { ca = poses[P_BODY + u32(a) * 2u].xyz; }
    if (b >= 0) { cb = poses[P_BODY + u32(b) * 2u].xyz; }
    let half = select(0.5 * phi, 0.0, SHARED == 1u);
    let ra = p - n * half - ca; let rb = p + n * half - cb;
    var fa = ra; var fb = rb;
    if (FSHARED == 1u) { fa = p - ca; fb = p - cb; }
    var ma_s = 1.0; var mb_s = 1.0;
    if (exact_c < NCOL) {
      let col_s = atomicLoad(&sched[S_PCOL + idx]);
      if (col_s >= exact_c && col_s < NCOL) {
        let bi_s = col_s - exact_c;
        if (a >= 0) { ma_s = f32(max(atomicLoad(&sched[S_SHCNT + u32(a) * NBATCH + bi_s]), 1u)); }
        if (b >= 0) { mb_s = f32(max(atomicLoad(&sched[S_SHCNT + u32(b) * NBATCH + bi_s]), 1u)); }
      }
    }
    let o = idx * ROWS;
    let dirs = array<vec3f, 3>(n, t1, t2);
${hasCables ? '    let same_rod = is_same_rod_chain(a, b);\n' : ''}    var Ma: array<array<vec3f, 2>, 3>; var Mb: array<array<vec3f, 2>, 3>;
    for (var r = 0u; r < 3u; r++) {
      let d = dirs[r];
      let aa = select(fa, ra, r == 0u); let ab = select(fb, rb, r == 0u);
${
  hasCables
    ? `      if (same_rod) {
        let ms = max(ma_s, mb_s);
        let pr = rod_refine_chain_pair(a, b, -d, -cross(aa, d), d, cross(ab, d), ROD_SPLIT_SAME == 0u);
        Ma[r] = array<vec3f, 2>(pr[0][0] * ms, pr[0][1] * ms);
        Mb[r] = array<vec3f, 2>(pr[1][0] * ms, pr[1][1] * ms);
      } else {
        let raw_a = body_response(a, -d, -cross(aa, d));
        let raw_b = body_response(b, d, cross(ab, d));
        Ma[r] = array<vec3f, 2>(raw_a[0] * ma_s, raw_a[1] * ma_s);
        Mb[r] = array<vec3f, 2>(raw_b[0] * mb_s, raw_b[1] * mb_s);
      }`
    : `      let raw_a = body_response(a, -d, -cross(aa, d));
      let raw_b = body_response(b, d, cross(ab, d));
      Ma[r] = array<vec3f, 2>(raw_a[0] * ma_s, raw_a[1] * ma_s);
      Mb[r] = array<vec3f, 2>(raw_b[0] * mb_s, raw_b[1] * mb_s);`
}
      rows[o + 7u + r * 4u] = vec4f(Ma[r][0], 0.0); rows[o + 8u + r * 4u] = vec4f(Ma[r][1], 0.0);
      rows[o + 9u + r * 4u] = vec4f(Mb[r][0], 0.0); rows[o + 10u + r * 4u] = vec4f(Mb[r][1], 0.0);
    }
    var K: array<f32, 9>;
    for (var r = 0u; r < 3u; r++) {
      for (var s = 0u; s < 3u; s++) {
        let d = dirs[r];
        let aa = select(fa, ra, r == 0u); let ab = select(fb, rb, r == 0u);
        K[r * 3u + s] = dot(-d, Ma[s][0]) + dot(-cross(aa, d), Ma[s][1]) + dot(d, Mb[s][0]) + dot(cross(ab, d), Mb[s][1]);
      }
    }
${hasExtra ? '    rows[o + PO] = vec4f(fa, 1.0); rows[o + PO + 1u] = vec4f(fb, 0.0); rows[o + PO + 2u] = vec4f(p, 0.0);\n' : ''}${hasTors && !sparseTors ? '    rows[o + TO + 3u] = vec4f(0.0, 0.0, 0.0, contacts[c * 5u + 3u].w); rows[o + TO + 4u] = vec4f(p, 0.0);\n' : ''}${
      hasFmode
        ? `    rows[o + FMO] = vec4f(K[0], 0.5 * (K[1] + K[3]), 0.5 * (K[2] + K[6]), 0.0);
    rows[o + FMO + 1u] = vec4f(K[4], 0.5 * (K[5] + K[7]), K[8], 0.0);
`
        : ''
    }    let kscale = max(K[0] + K[4] + K[8], 1e-30);
    var effn = 0.0;
    if (K[0] > 1e-6 * kscale && K[0] > 1e-12) { effn = 1.0 / (K[0] + F_CFM); }
    var k00 = K[4] + 1e-6 * kscale + F_CFM; let k01 = 0.5 * (K[5] + K[7]); var k11 = K[8] + 1e-6 * kscale + F_CFM;
    let det = k00 * k11 - k01 * k01;
    var rhs = 0.0;
    if (phi < 0.0) { rhs = max(hertz_w.x * phi / P.dt, -depen_cap(a, b)); } else { rhs = F_SPEC * phi / P.dt; }
    var bounce = false;
${
  hasRest
    ? `    let e = contacts[c * 5u + 3u].x;
    if (e > 0.0) {
      let ta0 = pre_twist(a); let tb0 = pre_twist(b);
      let vn0 = dot(n, (tb0[0] + cross(tb0[1], rb)) - (ta0[0] + cross(ta0[1], ra)));
      bounce = restitution_fires(e, phi, vn0);
      if (bounce) { rhs = e * vn0; }
    }
`
    : ''
}    var ln = 0.0; var lt = vec2f(0.0);
    if (P.warm_scale > 0.0) {
      var lf = vec3f(0.0);
      var h = key % WH;
      for (var probe = 0u; probe < 32u; probe++) {
        let k = atomicLoad(&warm[rbase + h]);
        if (k == 0u) { break; }
        if (k == key) {
          let vo = 2u * WH * 1u + (rbase + h) * 4u;
          ln = bitcast<f32>(atomicLoad(&warm[vo])) * P.warm_scale;
          lf = vec3f(bitcast<f32>(atomicLoad(&warm[vo + 1u])), bitcast<f32>(atomicLoad(&warm[vo + 2u])), bitcast<f32>(atomicLoad(&warm[vo + 3u]))) * P.warm_scale;
          break;
        }
        h = (h + 1u) % WH;
      }
      lt = vec2f(dot(lf, t1), dot(lf, t2));
      let lim = mu * ln;
      let lm = length(lt);
      if (lm > lim) { lt *= lim / max(lm, 1e-12); }
    }
    var effc = effn; var rhsc = rhs;
${
  hasCompl
    ? `    {
      let kc = contacts[c * 5u + 4u] / f32(max(atomicLoad(&sched[S_USIZE + sp]), 1u));
      var gam = 0.0;
      var cslope = 0.0;
      if (kc.x > 0.0) {
        let ce = select(0.0, kc.y, phi <= 0.0);
        let den = P.dt * kc.x + ce;
        gam = 1.0 / (P.dt * den);
        cslope = kc.x / den;
        rhsc = cslope * phi;
        if (effn > 0.0) { effc = 1.0 / (1.0 / effn + gam); }
      }
      rows[o + CO] = vec4f(gam, cslope, 0.0, 0.0);
    }
`
    : ''
}    rows[o + 0u] = vec4f(n, effc);
    rows[o + 1u] = vec4f(t1, rhsc);
    rows[o + 2u] = vec4f(t2, mu);
    rows[o + 3u] = vec4f(ra, f32(key & 0xffffu));
    rows[o + 4u] = vec4f(rb, f32(key >> 16u));
    var wrow = ${hasPrepAmort ? 'hertz_w.y' : 'select(1.0, hertz_w.y, phi <= 0.0)'};
    if (wrow < 1.0 && (${hasArt || hasCables ? `(a >= 0 && (${hasArt && hasCables ? 'body_kind(a) == 2u || body_kind(a) == 4u' : hasArt ? 'body_kind(a) == 2u' : 'body_kind(a) == 4u'})) || (b >= 0 && (${hasArt && hasCables ? 'body_kind(b) == 2u || body_kind(b) == 4u' : hasArt ? 'body_kind(b) == 2u' : 'body_kind(b) == 4u'})) || ` : ''}ma_s > 1.0 || mb_s > 1.0)) {
      var ua: array<vec3f, 2>; var ub: array<vec3f, 2>;
${
  hasCables
    ? `      if (same_rod) {
        let pru = rod_refine_chain_pair(a, b, -n, -cross(ra, n), n, cross(rb, n), true);
        ua = pru[0]; ub = pru[1];
      } else {
        ua = body_response_unsplit(a, -n, -cross(ra, n)); ub = body_response_unsplit(b, n, cross(rb, n));
      }`
    : `      ua = body_response_unsplit(a, -n, -cross(ra, n)); ub = body_response_unsplit(b, n, cross(rb, n));`
}
      let du = dot(-n, ua[0]) + dot(-cross(ra, n), ua[1]) + dot(n, ub[0]) + dot(cross(rb, n), ub[1]);
      if (du > 0.0 && K[0] != du) { wrow = wrow * K[0] / (wrow * K[0] + (1.0 - wrow) * du); }
    }
${
  hasPrepAmort
    ? `    // Frozen micro-steps move the gap and pick bias and weight again (solve.js).
    rows[o + 7u].w = ${hasRest ? 'contacts[c * 5u + 3u].x' : '0.0'}; rows[o + 8u].w = wrow; rows[o + 9u].w = hertz_w.x;
    wrow = select(1.0, wrow, phi <= 0.0);
`
    : ''
}    rows[o + 5u] = vec4f(k11 / det, -k01 / det, k00 / det, select(wrow, 1.0, bounce));
    rows[o + 6u] = vec4f(ln, lt, select(phi, 1e30, bounce));
${
  hasAng
    ? `    {
      let mat = contacts[c * 5u + 3u];
      var KA: array<f32, 9>;
      var MA: array<array<vec3f, 2>, 3>; var MB: array<array<vec3f, 2>, 3>;
      for (var r = 0u; r < 3u; r++) {
        let d = dirs[r];
${
  hasCables
    ? `        if (same_rod) {
          let ms = max(ma_s, mb_s);
          let pr = rod_refine_chain_pair(a, b, vec3f(0.0), -d, vec3f(0.0), d, false);
          MA[r] = array<vec3f, 2>(pr[0][0] * ms, pr[0][1] * ms);
          MB[r] = array<vec3f, 2>(pr[1][0] * ms, pr[1][1] * ms);
        } else {
          let raw_a = body_response(a, vec3f(0.0), -d);
          let raw_b = body_response(b, vec3f(0.0), d);
          MA[r] = array<vec3f, 2>(raw_a[0] * ma_s, raw_a[1] * ma_s);
          MB[r] = array<vec3f, 2>(raw_b[0] * mb_s, raw_b[1] * mb_s);
        }`
    : `        let raw_a = body_response(a, vec3f(0.0), -d);
        let raw_b = body_response(b, vec3f(0.0), d);
        MA[r] = array<vec3f, 2>(raw_a[0] * ma_s, raw_a[1] * ma_s);
        MB[r] = array<vec3f, 2>(raw_b[0] * mb_s, raw_b[1] * mb_s);`
}
        rows[o + 22u + r * 4u] = vec4f(MA[r][0], 0.0); rows[o + 23u + r * 4u] = vec4f(MA[r][1], 0.0);
        rows[o + 24u + r * 4u] = vec4f(MB[r][0], 0.0); rows[o + 25u + r * 4u] = vec4f(MB[r][1], 0.0);
      }
      for (var r = 0u; r < 3u; r++) {
        for (var s3 = 0u; s3 < 3u; s3++) { KA[r * 3u + s3] = dot(-dirs[r], MA[s3][1]) + dot(dirs[r], MB[s3][1]); }
      }
      let ks = max(KA[0], 1e-12);
      let r00 = KA[4] + 1e-9; let r01 = 0.5 * (KA[5] + KA[7]); let r11 = KA[8] + 1e-9;
      let rd = r00 * r11 - r01 * r01;
      rows[o + 19u] = vec4f(mat.y, mat.z, select(0.0, 1.0 / ks, KA[0] > 1e-12), 0.0);
      rows[o + 20u] = vec4f(r11 / rd, -r01 / rd, r00 / rd, 0.0);
      rows[o + 21u] = vec4f(0.0);
${
  hasAngArt
    ? `      {
        var JA: array<array<vec3f, 2>, 5>; var JB: array<array<vec3f, 2>, 5>;
        var RA: array<array<vec3f, 2>, 5>; var RB: array<array<vec3f, 2>, 5>;
        for (var q = 0u; q < 2u; q++) {
          let d = dirs[q + 1u];
          JA[q] = array<vec3f, 2>(-d, -cross(fa, d)); JB[q] = array<vec3f, 2>(d, cross(fb, d));
          RA[q] = Ma[q + 1u]; RB[q] = Mb[q + 1u];
        }
        for (var q = 0u; q < 3u; q++) {
          JA[q + 2u] = array<vec3f, 2>(vec3f(0.0), -dirs[q]); JB[q + 2u] = array<vec3f, 2>(vec3f(0.0), dirs[q]);
          RA[q + 2u] = MA[q]; RB[q + 2u] = MB[q];
        }
        var Hu: array<f32, 16>;
        var hi = 0u;
        for (var x = 0u; x < 5u; x++) {
          for (var y = x; y < 5u; y++) {
            Hu[hi] = dot(JA[x][0], RA[y][0]) + dot(JA[x][1], RA[y][1]) + dot(JB[x][0], RB[y][0]) + dot(JB[x][1], RB[y][1]);
            hi++;
          }
        }
        Hu[15] = 0.0;
        for (var q = 0u; q < 4u; q++) { rows[o + EO + q] = vec4f(Hu[q * 4u], Hu[q * 4u + 1u], Hu[q * 4u + 2u], Hu[q * 4u + 3u]); }
      }
`
    : ''
}    }
`
    : ''
}  }
${
  hasDense
    ? `  // Contact rows (S_META + 9) last until the next schedule; loop and mimic rows are added to them every prepare.
  let ndc = atomicLoad(&sched[S_META + 9u]);
  var nloop_rows = 0u;
${hasLoops ? '  for (var k = 0u; k < NLOOP; k++) { nloop_rows += select(1u, 2u, statF[SF_LOOP + k * 5u].w > 0.5); }\n' : ''}  workgroupBarrier();
  if (tid == 0u) { atomicStore(&sched[S_META + 3u], ndc + nloop_rows + NMIMIC); }
  for (var c = tid; c < nc; c += WG) {
    if (atomicLoad(&sched[S_CSLOT + c]) != 0xffffffffu) { continue; }
    let ds1 = atomicLoad(&sched[S_CLOCAL + c]);
    if (ds1 == 0u) { continue; }
    let slot = ds1 - 1u;
    if (slot >= MAXDENSE) { continue; }
    let c0 = contacts[c * 5u]; let c1 = contacts[c * 5u + 1u]; let cmeta = contacts[c * 5u + 2u];
    let a = i32(cmeta.x); let b = i32(cmeta.y);
    let key = max(u32(cmeta.z) | (u32(cmeta.w) << 16u), 1u);
    let p = c0.xyz; let phi = c0.w;
    var n = c1.xyz;
    let nl = length(n);
    if (nl > 1e-6 && nl < 1e15) { n /= nl; } else { n = vec3f(0.0, 0.0, 1.0); }
    let mu = select(0.0, c1.w * F_FSCALE, phi <= F_FGAP);
    var t1 = cross(n, vec3f(1.0, 0.0, 0.0));
    if (dot(t1, t1) < 0.1) { t1 = cross(n, vec3f(0.0, 1.0, 0.0)); }
    t1 = normalize(t1);
    let t2 = cross(n, t1);
    let art_id = u32(body_art(a));
    let ai = art_info(art_id);
    var J: array<f32, JDIM>;
    for (var k = 0u; k < JDIM; k++) { J[k] = 0.0; }
    add_gen_jac(u32(body_link(b)), p, 1.0, n, t1, t2, ai.z, &J);
    add_gen_jac(u32(body_link(a)), p, -1.0, n, t1, t2, ai.z, &J);
    let o = A_DENSE + slot * DPS;
    var K: array<f32, 9>;
    for (var r = 0u; r < 3u; r++) {
      var tau: array<f32, NDA>; var y: array<f32, NDA>;
      for (var k = 0u; k < NDA; k++) { tau[k] = select(0.0, J[r * NDA + k], k < ai.w); y[k] = 0.0; }
      art_solve_gen(art_id, &tau, &y);
      for (var k = 0u; k < ai.w; k++) {
        art[o + DHDR + r * NDA + k] = J[r * NDA + k];
        art[o + DHDR + 3u * NDA + r * NDA + k] = y[k];
      }
      for (var s2 = 0u; s2 < 3u; s2++) {
        var acc = 0.0;
        for (var k = 0u; k < ai.w; k++) { acc += J[s2 * NDA + k] * y[k]; }
        K[s2 * 3u + r] = acc;
      }
    }
    let kscale = max(K[0] + K[4] + K[8], 1e-30);
    var effn = 0.0;
    if (K[0] > 1e-6 * kscale && K[0] > 1e-12) { effn = 1.0 / (K[0] + F_CFM); }
    let k00 = K[4] + 1e-6 * kscale + F_CFM; let k01 = 0.5 * (K[5] + K[7]); let k11 = K[8] + 1e-6 * kscale + F_CFM;
    let det = k00 * k11 - k01 * k01;
    var rhs = 0.0;
    if (phi < 0.0) { rhs = max(hertz_w.x * phi / P.dt, -depen_cap(a, b)); } else { rhs = F_SPEC * phi / P.dt; }
    var bounce = false;
${
  hasRest
    ? `    let e = contacts[c * 5u + 3u].x;
    if (e > 0.0) {
      var vn0 = 0.0;
      for (var k = 0u; k < ai.w; k++) { vn0 += J[k] * art[A_QD + ai.z + k]; }
      bounce = restitution_fires(e, phi, vn0);
      if (bounce) { rhs = e * vn0; }
    }
`
    : ''
}    var gam = 0.0; var cslope = 0.0;
${
  hasCompl
    ? `    if (COMPL == 1u) {
      let kc = contacts[c * 5u + 4u];
      if (kc.x > 0.0) {
        let ce = select(0.0, kc.y, phi <= 0.0);
        let den = P.dt * kc.x + ce;
        gam = 1.0 / (P.dt * den);
        cslope = kc.x / den;
        rhs = cslope * phi;
        if (effn > 0.0) { effn = 1.0 / (1.0 / effn + gam); }
      }
    }
`
    : ''
}    var ln = 0.0; var lf = vec3f(0.0);
    var h = key % WH;
    for (var probe = 0u; probe < 32u; probe++) {
      let k = atomicLoad(&warm[rbase + h]);
      if (k == 0u) { break; }
      if (k == key) {
        let vo = 2u * WH + (rbase + h) * 4u;
        ln = bitcast<f32>(atomicLoad(&warm[vo])) * P.warm_scale;
        lf = vec3f(bitcast<f32>(atomicLoad(&warm[vo + 1u])), bitcast<f32>(atomicLoad(&warm[vo + 2u])), bitcast<f32>(atomicLoad(&warm[vo + 3u]))) * P.warm_scale;
        break;
      }
      h = (h + 1u) % WH;
    }
    var lt = vec2f(dot(lf, t1), dot(lf, t2));
    if (length(lt) > mu * ln) { lt *= mu * ln / max(length(lt), 1e-12); }
    art[o] = f32(art_id); art[o + 1u] = f32(key & 0xffffu); art[o + 2u] = f32(key >> 16u); art[o + 3u] = mu;
    art[o + 4u] = rhs; art[o + 5u] = effn;
    art[o + 6u] = k11 / det; art[o + 7u] = -k01 / det; art[o + 8u] = k00 / det;
    art[o + 9u] = ln; art[o + 10u] = lt.x; art[o + 11u] = lt.y;
    st3(o + 12u, t1); st3(o + 15u, t2); st3(o + 18u, n);
    art[o + 21u] = 0.0;
    art[o + 23u] = gam;
    art[o + 24u] = select(select(1.0, hertz_w.y, phi <= 0.0), 1.0, bounce);
    art[o + 22u] = select(phi, 1e30, bounce);
${
  hasPrepAmort
    ? `    art[o + 25u] = ${hasRest ? 'contacts[c * 5u + 3u].x' : '0.0'}; art[o + 26u] = hertz_w.y; art[o + 27u] = hertz_w.x; art[o + 28u] = depen_cap(a, b);
`
    : ''
}${
        hasDiffTape
          ? `    art[o + DDIFF + 0u] = f32(a + 1); art[o + DDIFF + 1u] = f32(b + 1);
    st3(o + DDIFF + 2u, p - ld3(lo(u32(body_link(a))) + L_COM));
    st3(o + DDIFF + 5u, p - ld3(lo(u32(body_link(b))) + L_COM));
    art[o + DDIFF + 8u] = cslope;
`
          : ''
      }  }
${hasLoops ? `${loopRowsWGSL(hasDiffTape)}` : ''}${
        hasMimics
          ? `  for (var i = tid; i < NMIMIC; i += WG) {
    let M0 = statF[SF_MIMIC + i * 2u]; let M1 = statF[SF_MIMIC + i * 2u + 1u];
    let slot = ndc + nloop_rows + i;
    if (slot >= MAXDENSE) { continue; }
    var J: array<f32, JDIM>;
    for (var k = 0u; k < JDIM; k++) { J[k] = 0.0; }
    J[u32(M0.y)] = 1.0; J[u32(M0.z)] -= M0.w;
    let phi = art[A_Q + u32(M1.x)] - M0.w * art[A_Q + u32(M1.y)] - M1.z;
    put_bilateral(A_DENSE + slot * DPS, u32(M0.x), &J, 1u, vec3f(P.beta * phi / P.dt, 0.0, 0.0));
${hasDiffTape ? '    art[A_DENSE + slot * DPS + DDIFF] = f32(i);\n' : ''}  }
`
          : ''
      }`
    : '  if (tid == 0u) { atomicStore(&sched[S_META + 3u], 0u); }\n'
}}
`;
  stages.push({ name: 'prepareRows', code: rowsCode, uses: rowsUses, groups: 1 });

  // Stage 5: preparePatch (only when hasPatch || hasTors)
  if (hasPatch || hasTors) {
    const patchUses = ['statF', 'statU', 'poses', 'contacts', 'sched', 'rows', 'warm', 'art'];
    const patchCode =
      HEADER(C, patchUses) +
      defs +
      BODY +
      (hasArt ? ART_ACCESS : ART_MIN) +
      /* wgsl */ `
const WG: u32 = PWG;
${
  hasPatch
    ? `var<workgroup> wscan: array<u32, WG>;
var<workgroup> wkey: array<u32, WG>;
var<workgroup> wcol: array<u32, WG>;
var<workgroup> watomic_copy: u32;
var<workgroup> wbig_cnt: atomic<u32>;
var<workgroup> wbig: array<u32, 64>;
var<workgroup> wpatch_u: array<u32, 8>;
var<workgroup> wpatch_f: array<f32, 16>;
fn uniform_atomic_load(tid: u32, p: ptr<workgroup, atomic<u32>>) -> u32 {
  workgroupBarrier();
  if (tid == 0u) { watomic_copy = atomicLoad(p); }
  return workgroupUniformLoad(&watomic_copy);
}
`
    : ''
}${prepareBodyRespWGSL(f, C, false)}${preparePatchHelpersWGSL(f)}
@compute @workgroup_size(PWG)
fn main(@builtin(local_invocation_index) tid: u32) {
  let nu = atomicLoad(&sched[S_META + 0u]);
  let exact_c = atomicLoad(&sched[S_META + 4u]);
  let nsh_c = atomicLoad(&sched[S_META + 7u]);
${
  hasTors
    ? `  for (var sp = tid; sp < nu; sp += WG) { build_torsion(sp); }
  storageBarrier(); workgroupBarrier();
`
    : ''
}${
        hasPatch
          ? `  if (tid == 0u) { atomicStore(&wbig_cnt, 0u); atomicStore(&sched[S_PACT_CNT], 0u); }
  storageBarrier(); workgroupBarrier();
  for (var sp = tid; sp < nu; sp += WG) {
    if (nsh_c > 0u && atomicLoad(&sched[S_UTC + sp]) > exact_c) { continue; }
    let n = min(atomicLoad(&sched[S_USIZE + sp]), MAXC - min(atomicLoad(&sched[S_USTART + sp]), MAXC));
    if (n == 0u) { continue; }
    if (n > 32u && WG <= MAXU) {
      let idx_big = atomicAdd(&wbig_cnt, 1u);
      if (idx_big < 64u) { wbig[idx_big] = sp; continue; }
    }
    let idx_p = atomicAdd(&sched[S_PACT_CNT], 1u);
    if (idx_p < MAXU) { atomicStore(&sched[S_PACT_LIST + idx_p], sp); }
  }
  storageBarrier(); workgroupBarrier();
  let npact = min(atomicLoad(&sched[S_PACT_CNT]), MAXU);
  for (var pi = tid; pi < npact; pi += WG) {
    build_patch(atomicLoad(&sched[S_PACT_LIST + pi]));
  }
  storageBarrier();
  let nbig = min(uniform_atomic_load(tid, &wbig_cnt), 64u);
  for (var bi = 0u; bi < nbig; bi++) {
    build_patch_cooperative(tid, wbig[bi]);
  }
`
          : ''
      }}
`;
    stages.push({ name: 'preparePatch', code: patchCode, uses: patchUses, groups: 1 });
  }

  return stages;
}

export function prepareWGSL(C) {
  const f = prepareFlags(C);
  const {
    hasArt,
    hasLoops,
    hasMimics,
    hasDense,
    hasSleep,
    hasPatch,
    hasExtra,
    hasTors,
    sparseTors,
    hasAng,
    hasAngArt,
    hasFmode,
    hasCompl,
    hasVlim,
    hasVlimFree,
    hasLongestFirst,
    hasCables,
    hasRest,
    hertzOn,
    hasDiffTape,
    ctrlKind,
  } = f;
  const defs = defaultsWGSL(C, PREPARE_DEFAULTS);
  return (
    (C.SG ? 'enable subgroups;\ndiagnostic(off, subgroup_uniformity);\n' : '') +
    HEADER(C, ['statF', 'statU', 'poses', 'vel', 'counters', 'contacts', 'sched', 'rows', 'warm', 'art']) +
    defs +
    BODY +
    (hasArt ? artPrepareWGSL(hasDense) : ART_MIN) +
    prepareSchedHelpersWGSL(f, C) +
    /* wgsl */ `
var<workgroup> wlinkhit: array<atomic<u32>, NBP>;
var<workgroup> whertz: vec2f;
${hasArt ? 'var<workgroup> wjsplit: array<atomic<u32>, NLP>;\n' : ''}${
      hasPatch
        ? `var<workgroup> wbig_cnt: atomic<u32>;
var<workgroup> wbig: array<u32, 64>;
var<workgroup> wpatch_u: array<u32, 8>;
var<workgroup> wpatch_f: array<f32, 16>;
`
        : ''
    }${prepareRodSplitWGSL(C, false)}${prepareBodyRespWGSL(f, C, true)}
fn contact_key(c: u32) -> u32 { let m = contacts[c * 5u + 2u]; return u32(m.z) | (u32(m.w) << 16u); }
${
  hasRest
    ? `fn restitution_fires(e: f32, phi: f32, vn: f32) -> bool {
  if (e <= 0.0 || vn >= -F_REST_SPEED) { return false; }
  return phi <= 1e-6 || phi + P.dt * vn <= 1e-6;
}
fn pre_twist(b: i32) -> array<vec3f, 2> {
  if (b < 0) { return array<vec3f, 2>(vec3f(0.0), vec3f(0.0)); }
  if (body_kind(b) == 1u${hasCables ? ' || body_kind(b) == 4u' : ''}) { return array<vec3f, 2>(vel[u32(b) * 2u].xyz, vel[u32(b) * 2u + 1u].xyz); }
${
  hasArt
    ? `  if (body_kind(b) == 2u) {
    let o = lo(u32(body_link(b))) + L_V;
    return array<vec3f, 2>(ld3(o + 3u), ld3(o));
  }
`
    : ''
}  return array<vec3f, 2>(vec3f(0.0), vec3f(0.0));
}
`
    : ''
}${
      hasLoops || hasMimics
        ? `fn put_bilateral(o: u32, art_id: u32, J: ptr<function, array<f32, JDIM>>, nb: u32, rhs: vec3f) {
  let ai = art_info(art_id);
  for (var r = 0u; r < nb; r++) {
    var tau: array<f32, NDA>; var y: array<f32, NDA>;
    for (var k = 0u; k < NDA; k++) { tau[k] = select(0.0, (*J)[r * NDA + k], k < ai.w); y[k] = 0.0; }
    art_solve_gen(art_id, &tau, &y);
    var kk = 0.0;
    for (var k = 0u; k < ai.w; k++) {
      art[o + DHDR + r * NDA + k] = (*J)[r * NDA + k];
      art[o + DHDR + 3u * NDA + r * NDA + k] = y[k];
      kk += (*J)[r * NDA + k] * y[k];
    }
    art[o + 5u + r] = select(0.0, 1.0 / kk, kk > 1e-12);
  }
  art[o] = f32(art_id); art[o + 1u] = 0.0; art[o + 2u] = 0.0;
  art[o + 4u] = rhs.x; art[o + 22u] = rhs.y; art[o + 23u] = rhs.z;
  art[o + 9u] = 0.0; art[o + 10u] = 0.0; art[o + 11u] = 0.0;
  art[o + 21u] = f32(nb);
}
`
        : ''
    }${prepareSleepWGSL(C, f)}${
      hasLongestFirst
        ? `fn row_count(row: u32) -> u32 {
  let o = row * ROWS;
  var n = 1u;
  let member = EXTRA == 1u && rows[o + PO].w == 0.0;
  if (rows[o + 2u].w > 0.0 && !member) { n += 2u; }
  if (ANG == 1u && (rows[o + 19u].x > 0.0 || rows[o + 19u].y > 0.0)) { n += 3u; }
  return min(n, 7u);
}
`
        : ''
    }${preparePatchHelpersWGSL(f)}${prepareHertzWGSL(f)}${prepareJumpRopeCtrlWGSL(f)}
@compute @workgroup_size(PWG)
fn main(@builtin(local_invocation_index) tid: u32) {
  // Phase 0: clear active unit-hash extent and touched warm/anchor slots; drive commands.
  let uh_ext = min(atomicLoad(&sched[S_UH_EXT]), UH);
  for (var i = tid; i < uh_ext; i += WG) { atomicStore(&sched[S_HKEY + i], 0u); atomicStore(&sched[S_HCNT + i], 0u); }
  let write_gen = 1u - P.parity;
  let read_gen = P.parity;
  let wbase = write_gen * WH;
  let wh_cap = MAXC + MAXDENSE;
  let wh_write = atomicLoad(&sched[S_WH_EXT + write_gen]);
  if (wh_write <= wh_cap) {
    for (var i = tid; i < wh_write; i += WG) {
      let h = atomicLoad(&sched[S_WH_LIST + write_gen * wh_cap + i]);
      atomicStore(&warm[wbase + h], 0u);
    }
  } else {
    for (var i = tid; i < WH; i += WG) { atomicStore(&warm[wbase + i], 0u); }
  }
  let wh_prev = atomicLoad(&sched[S_WH_EXT + read_gen]);
  if (wh_prev <= wh_cap) {
    for (var i = tid; i < wh_prev; i += WG) {
      let h = atomicLoad(&sched[S_WH_LIST + read_gen * wh_cap + i]);
      atomicStore(&sched[S_WWIN + h], 0u);
    }
  } else {
    for (var i = tid; i < WH; i += WG) { atomicStore(&sched[S_WWIN + i], 0u); }
  }
${
  hasPatch
    ? `  let ah_cap = MAXU * 2u;
  let ah_write = atomicLoad(&sched[S_AH_EXT + write_gen]);
  if (ah_write <= ah_cap) {
    for (var i = tid; i < ah_write; i += WG) {
      let h = atomicLoad(&sched[S_AH_LIST + write_gen * ah_cap + i]);
      atomicStore(&warm[AK + write_gen * AH + h], 0u);
    }
  } else {
    for (var i = tid; i < AH; i += WG) { atomicStore(&warm[AK + write_gen * AH + i], 0u); }
  }
`
    : ''
}  for (var i = tid; i < NBP; i += WG) { atomicStore(&wlinkhit[i], 0u); }
  for (var i = tid; i < NBP * NCOLW; i += WG) { wmask[i] = 0u; }
  for (var i = tid; i < NCOL + 2u; i += WG) { atomicStore(&wcount[i], 0u); }
  if (tid == 0u) {
    atomicStore(&sched[S_META + 3u], 0u);
    atomicStore(&sched[S_META + 5u], 0u);
    atomicStore(&sched[S_META + 6u], 0u);
    whertz = ${hertzOn ? 'contact_hertz_weights(F_CONTACT_HERTZ, P.dt, P.iterations)' : 'vec2f(P.beta, 1.0)'};
  }
  let hertz_w = workgroupUniformLoad(&whertz);
${hasSleep ? '  sleep_islands(tid);\n' : ''}  storageBarrier(); workgroupBarrier();
  if (tid == 0u) {
    atomicStore(&sched[S_WH_EXT + write_gen], 0u);
${hasPatch ? '    atomicStore(&sched[S_AH_EXT + write_gen], 0u);\n    atomicStore(&sched[S_PACT_CNT], 0u);\n' : ''}  }
  storageBarrier(); workgroupBarrier();
${
  hasArt
    ? `  // Baked targets (60 Hz samples), interpolated at every substep so the drives see a smooth path at any substep
  // count instead of a step per frame. Sampled at the substep's midpoint half a frame back, so each frame's
  // substeps average to that frame's sample: the timing of a target held per frame, as Newton applies it.
  // TGT_HELD scenes hold each frame's sample, for paths tuned against that (a ballistic throw).
  if (tid < P.driven) {
    let ramp = (P.phase + (f32(P.substep) + 0.5) * P.dt) * 60.0 - 0.5;
    let frame = clamp(select(ramp, P.phase * 60.0, TGT_HELD == 1u), 0.0, f32(P.path_frames - 1u));
    let a = u32(frame);
    let b = min(a + 1u, P.path_frames - 1u);
    let pa = statF[SF_PATH + (a * P.driven + tid) / 4u][(a * P.driven + tid) % 4u];
    let pb = statF[SF_PATH + (b * P.driven + tid) / 4u][(b * P.driven + tid) % 4u];
    var value = mix(pa, pb, frame - f32(a));
    if (tid < P.integral_count) {
      if (P.substep == 0u) {
        let err = clamp(value - art[A_Q + tid], -0.08, 0.08);
        art[A_INT + tid] = clamp(art[A_INT + tid] + 3.0 * P.frame_dt * err, -0.12, 0.12);
      }
      value += art[A_INT + tid];
    }
    art[A_TGT + tid] = value;
  }
`
    : ''
}${
      ctrlKind === 1
        ? `  // Demo controllers (update_control), every substep.
  if (CTRL_KIND == 1u && tid == 0u) {
    let c = statF[SF_CTRL];
    art[A_TGTV + CTRL_B] = c.y * clamp(art[A_Q + CTRL_A] / c.x, 0.0, 1.0);
  }
`
        : ''
    }${
      ctrlKind === 2
        ? `  if (CTRL_KIND == 2u && tid == 0u) {
    // Continuous ramped crank motor with anti-windup lead clamp (walkers_strandbeest.py crank_targets).
    let c = statF[SF_CTRL]; // (omega, ramp, lead, 0)
    let t = P.phase + (f32(P.substep) + 0.5) * P.dt;
    let ramp = max(c.y, 1e-6);
    let s = clamp(t / ramp, 0.0, 1.0);
    let v = c.x * s;
    let q_ref = select(0.5 * c.x * t * t / ramp, c.x * (t - 0.5 * ramp), t >= ramp);
    let q_cur = art[A_Q + CTRL_A];
    art[A_TGT + CTRL_B] = clamp(q_ref, q_cur - c.z, q_cur + c.z);
    art[A_TGTV + CTRL_B] = v;
  }
`
        : ''
    }${
      ctrlKind === 4
        ? `  if (CTRL_KIND == 4u && tid == 0u && P.substep == 0u) {
    ctrl_jump_rope_step();
  }
`
        : ''
    }${
      hasArt
        ? `  storageBarrier(); workgroupBarrier();
  for (var i = tid; i < NLP; i += WG) { atomicStore(&wjsplit[i], 0u); }
  if (tid < NA) {
${
  hasVlim
    ? `    // Pre-solve prescale (velocity limits): scale an articulation's scalar dof velocities so the
    // most exceeded limit is met (driven dofs are left to the fused clamp in drive-row mode).
    {
      let ai = art_info(tid);
      var ratio = 1.0;
      for (var k = 0u; k < ai.w; k++) {
        let d = ai.z + k; let vl = dof_passive(d).z;
        if (vl < 0.0 || fused_dof(d)) { continue; }
        let s = abs(art[A_QD + d]);
        if (s > vl) { ratio = min(ratio, vl / s); }
      }
      if (ratio < 1.0) {
        for (var k = 0u; k < ai.w; k++) {
          let d = ai.z + k;
          if (scalar_dof(d) && !fused_dof(d)) { art[A_QD + d] *= ratio; }
        }
      }
      // velocity_limit_activation_fraction: a dof's rows exist only near its limit this step.
      var any = false;
      for (var k = 0u; k < ai.w; k++) {
        let d = ai.z + k;
        let on = abs(art[A_QD + d]) >= F_VLIM_FRAC * dof_passive(d).z;
        let scaled = ratio < 1.0 && scalar_dof(d) && !fused_dof(d);
        art[A_VLG + d] = select(0.0, 1.0, on);  // the solve writes 2 when the limit binds
        art[A_VSC + d] = select(1.0, ratio, scaled);
        any = any || (on && dof_passive(d).z >= 0.0 && scalar_dof(d));
      }
      art[A_AVL + tid] = select(0.0, 1.0, any);
    }
`
    : ''
}    // joint_limit_activation_gap: a limit row exists only within gap (+ 2 dt |qd| when speed-aware) of
    // its bound; farther rows are speculative no-ops this step. The row sweeps visit only the dofs
    // listed here (an arm away from its limits sweeps just its gripper's).
    let ai = art_info(tid);
    var n = 0u;
    for (var k = 0u; k < ai.w; k++) {
      let d = ai.z + k; let lim = dof_limit(d);
      var on = false;
      if (lim.z > 0.5) {
        let l = u32(lim.w);
        if (link_type(l) == JT_DISTANCE) {
          let qs = link_qs(l);
          let p = vec3f(art[A_Q + qs], art[A_Q + qs + 1u], art[A_Q + qs + 2u]);
          let dist = length(p);
          let v = vec3f(art[A_QD + d], art[A_QD + d + 1u], art[A_QD + d + 2u]);
          let g = F_JL_GAP + F_JL_SPEED * P.dt * length(v);
          on = (lim.x > -1e5 && dist <= lim.x + g) || (lim.y < 1e5 && dist >= lim.y - g);
        } else {
          let q = art[A_Q + link_qs(l) + d - link_dof(l)];
          let g = F_JL_GAP + F_JL_SPEED * P.dt * abs(art[A_QD + d]);
          on = q <= lim.x + g || q >= lim.y - g;
        }
      }
      art[A_LG + d] = select(0.0, 1.0, on);
      let dr = dof_drive(d);
      let row = on || ${frictionRow(C)} || JFL == 1u || (DRIVE_ROWS == 1u && (dr.y > 0.0 || dr.z > 0.0));
      if (row && (scalar_dof(d) || (on && link_type(u32(lim.w)) == JT_DISTANCE))) { art[A_RL + ai.z + n] = f32(d); n++; }
    }
    art[A_RLN + tid] = f32(n);
    art_fk(tid); art_factor(tid);
  }
`
        : ''
    }${
      hasVlimFree
        ? `  for (var b = tid; b < NB; b += WG) {
    if (body_kind(i32(b)) != 1u) { continue; }
    let lim = body_limits(i32(b));
    let v = vel[b * 2u].xyz; let w = vel[b * 2u + 1u].xyz;
    for (var k = 0u; k < 3u; k++) {
      art[A_VLG + ND + b * 6u + k] = select(0.0, 1.0, abs(v[k]) >= F_VLIM_FRAC * lim.y);
      art[A_VLG + ND + b * 6u + 3u + k] = select(0.0, 1.0, abs(w[k]) >= F_VLIM_FRAC * lim.z);
    }
  }
`
        : ''
    }  // Phase 1: group contacts by body pair. csort leaves the contacts sorted by pair key, so a unit is a
  // run of one key and takes the run's rank as its slot: the grouping repeats run to run.
  let nc = min(atomicLoad(&counters[1]), MAXC);
  let cch = (nc + WG - 1u) / WG;
  let c_lo = min(tid * cch, nc); let c_hi = min(c_lo + cch, nc);
  // One scan counts both the units (low half) and the same-articulation dense rows (high half).
  // Each contact's class goes to S_CSLOT for the second pass: 0xfffffffe no rows (no awake node),
  // 0xffffffff a same-articulation contact (dense rows, phase 7, when S_CLOCAL is 1), else a unit contact
  // (UNIT_HEAD on the first of its run).
  var heads = 0u; var dn = 0u;
  var prev = select(0xffffffffu, contact_pair(c_lo - 1u), c_lo > 0u && c_lo < c_hi);
  for (var c = c_lo; c < c_hi; c++) {
    let m = contacts[c * 5u + 2u];
    let a = i32(m.x); let b = i32(m.y);
    let pk = u32(a + 1) | (u32(b + 1) << 16u);
    var cls = 0xfffffffeu;
    if (!pair_asleep(a, b)) {
${
  hasDense
    ? `      if (same_art(a, b)) {
        cls = 0xffffffffu;
        let rows = !node_asleep(body_node(a));
        if (rows) { dn++; }
        atomicStore(&sched[S_CLOCAL + c], select(0u, 1u, rows));
      } else {
        cls = select(0u, UNIT_HEAD, c == 0u || prev != pk);
        if (cls != 0u) { heads++; }
      }`
    : `      cls = select(0u, UNIT_HEAD, c == 0u || prev != pk);
      if (cls != 0u) { heads++; }`
}
    }
    atomicStore(&sched[S_CSLOT + c], cls);
    prev = pk;
  }
  wscan[tid] = heads | (dn << 16u);
  workgroupBarrier();
  scan(tid);
  var unit = (wscan[tid] & 0xffffu) - heads;
  let uh_active = min(wscan[WG - 1u] & 0xffffu, UH);
  if (tid == 0u) { atomicStore(&sched[S_UH_EXT], uh_active); }
  var dslot = (wscan[tid] >> 16u) - dn;
  let ndc = wscan[WG - 1u] >> 16u;
  let nruns = max(wscan[WG - 1u] & 0xffffu, 1u);
  var run0 = c_lo;
  if (c_lo < c_hi && atomicLoad(&sched[S_CSLOT + c_lo]) == 0u) {
    for (var k = 0u; k < MAXC && run0 > 0u && contact_pair(run0 - 1u) == contact_pair(c_lo); k++) { run0--; }
  }
  for (var c = c_lo; c < c_hi; c++) {
    let cls = atomicLoad(&sched[S_CSLOT + c]);
    if (cls >= 0xfffffffeu) { continue; }
    let cmeta = contacts[c * 5u + 2u];
    let a = i32(cmeta.x); let b = i32(cmeta.y);
    if (cls == UNIT_HEAD) { unit++; run0 = c; }
    let h = unit - 1u;
    if (h >= UH) { atomicStore(&sched[S_CSLOT + c], 0xfffffffeu); continue; }
    if (c == run0) { atomicStore(&sched[S_HKEY + h], contact_pair(c)); }
    atomicAdd(&sched[S_HCNT + h], 1u);
    atomicStore(&sched[S_CSLOT + c], h);
    atomicStore(&sched[S_CLOCAL + c], c - run0);
    let pen_um = u32(clamp(-contacts[c * 5u].w * 1.0e6, 0.0, 1.0e7));
    let hit_val = (pen_um << 2u) | 1u;
    if (a >= 0 && (body_kind(a) == 2u || (HAS_CABLES == 1u && body_kind(a) == 4u))) { atomicMax(&wlinkhit[u32(a)], hit_val); }
    if (b >= 0 && (body_kind(b) == 2u || (HAS_CABLES == 1u && body_kind(b) == 4u))) { atomicMax(&wlinkhit[u32(b)], hit_val); }
  }
${markClampAnchors(C, 'wlinkhit[anchor - 1u]')}  storageBarrier(); workgroupBarrier();
  // Phase 2: compact occupied slots into units.
  // One scan counts the units (low half) and their contacts (high half): each unit's offset in the
  // coloring walk (units in slot order, a unit's contacts together, as they arrive per pair).
  let per = (uh_active + WG - 1u) / WG;
  var cnt = 0u; var csz = 0u;
  for (var k = 0u; k < per; k++) {
    let h = tid * per + k;
    if (h < uh_active && atomicLoad(&sched[S_HKEY + h]) != 0u) { cnt++; csz += atomicLoad(&sched[S_HCNT + h]); }
  }
  wscan[tid] = cnt | (csz << 16u);
  workgroupBarrier();
  scan(tid);
  var u = (wscan[tid] & 0xffffu) - cnt;
  var woff = (wscan[tid] >> 16u) - csz;
  for (var k = 0u; k < per; k++) {
    let h = tid * per + k;
    if (h >= uh_active) { continue; }
    let key = atomicLoad(&sched[S_HKEY + h]);
    if (key != 0u) {
      if (u < MAXU) {
        wkey[u] = key;
        atomicStore(&sched[S_USIZE_TMP + u], atomicLoad(&sched[S_HCNT + h]));
      }
      atomicStore(&sched[S_SLOT2U + h], u);
      atomicStore(&sched[S_UWOFF + h], woff);
      woff += atomicLoad(&sched[S_HCNT + h]);
      u++;
    }
  }
  if (tid == WG - 1u) { wnu = min(wscan[tid] & 0xffffu, MAXU); wnwalk = wscan[tid] >> 16u; }
${
  hasArt
    ? `  // Steel's joint split: n_j = contact-bearing links whose root path crosses joint j.
  for (var l = tid; l < NL; l += WG) {
    if (atomicLoad(&wlinkhit[u32(link_body(l))]) == 0u) { continue; }
    var j = i32(l);
    loop {
      if (j < 0) { break; }
      atomicAdd(&wjsplit[u32(j)], 1u);
      j = link_parent(u32(j));
    }
  }
  storageBarrier(); workgroupBarrier();
  for (var l = tid; l < NL; l += WG) {
    if (atomicLoad(&wlinkhit[u32(link_body(l))]) == 0u) { continue; }
    var path: array<u32, MAXPATH>;
    let np = link_path(l, &path);
    var cnt: array<u32, MAXPATH>;
    for (var i = 0u; i < np; i++) { cnt[i] = atomicLoad(&wjsplit[path[i]]); }
    link_response(l, &cnt);
  }
  for (var d = tid; d < ND; d += WG) {
    let lim = dof_limit(d);
    let dr = dof_drive(d);
    if (lim.z > 0.5 || ${frictionRow(C)} || dof_passive(d).z >= 0.0 || statF[SF_DOF + d * 5u + 3u].w > 0.0 || (DRIVE_ROWS == 1u && (dr.y > 0.0 || dr.z > 0.0))) {
      let l = u32(lim.w);
      if (link_type(l) == JT_DISTANCE) {
        let qs = link_qs(l);
        let p = vec3f(art[A_Q + qs], art[A_Q + qs + 1u], art[A_Q + qs + 2u]);
        let dist = length(p);
        let dir = select(vec3f(1.0, 0.0, 0.0), p / dist, dist > 1e-7);
        art[A_HINV + d] = dof_dist_hinv(l, dir);
      } else {
        art[A_HINV + d] = dof_hinv(l, d - link_dof(l));
      }
    }
  }
`
    : ''
}  storageBarrier(); workgroupBarrier();
${hasCables ? '  rod_build_split_response(tid);\n' : ''}  for (var c = tid; c < nc; c += WG) {
    let h = atomicLoad(&sched[S_CSLOT + c]);
    if (h >= UH) { continue; }
    let u0 = atomicLoad(&sched[S_SLOT2U + h]);
    atomicStore(&sched[S_WALK + atomicLoad(&sched[S_UWOFF + h]) + atomicLoad(&sched[S_CLOCAL + c])], select(c, 0xffffffffu, u0 >= MAXU));
  }
  let nu = wnu;
  // Phases 3-4: units keep their slot order (the sweep colors contact points, phase 6c); contact offsets
  // in that order.
  if (tid == 0u) { atomicStore(&sched[S_META + 0u], nu); atomicStore(&sched[S_META + 2u], nc); }
  for (var i = tid; i < nu; i += WG) {
    atomicStore(&sched[S_UKEY + i], wkey[i]);
    atomicStore(&sched[S_USIZE + i], atomicLoad(&sched[S_USIZE_TMP + i]));
    wcol[i] = i;
  }
  storageBarrier(); workgroupBarrier();
  let per2 = (MAXU + WG - 1u) / WG;
  var s2 = 0u;
  for (var k = 0u; k < per2; k++) { let i = tid * per2 + k; if (i < nu) { s2 += atomicLoad(&sched[S_USIZE + i]); } }
  wscan[tid] = s2;
  workgroupBarrier();
  scan(tid);
  var off = wscan[tid] - s2;
  for (var k = 0u; k < per2; k++) {
    let i = tid * per2 + k;
    if (i < nu) { atomicStore(&sched[S_USTART + i], off); off += atomicLoad(&sched[S_USIZE + i]); }
  }
  if (tid == 0u) { atomicStore(&sched[S_USTART + nu], wscan[WG - 1u]); }
  storageBarrier(); workgroupBarrier();
  // Phase 5: list each unit's contacts and reduce them by group (bp_contact, bp_value).
  for (var c = tid; c < nc; c += WG) {
    let slot = atomicLoad(&sched[S_CSLOT + c]);
    if (slot >= 0xfffffffeu) { continue; }
    let u0 = atomicLoad(&sched[S_SLOT2U + slot]);
    if (u0 >= MAXU) { continue; }
    atomicStore(&sched[S_CORDER + atomicLoad(&sched[S_USTART + wcol[u0]]) + atomicLoad(&sched[S_CLOCAL + c])], c);
  }
  storageBarrier(); workgroupBarrier();
  // Each listed contact's group key, then its group's leader. If every unit in the step has <= 32
  // contacts, use a direct linear scan with zero atomics; if any unit exceeds 32, every unit in
  // the step uses a dynamically sized O(nl) hash table.
  let nl = min(atomicLoad(&sched[S_USTART + nu]), MAXC);
  if (tid == 0u) { atomicStore(&wcount[0], 0u); }
  workgroupBarrier();
  for (var p = tid; p < nl; p += WG) {
    let g = bp_contact(atomicLoad(&sched[S_CORDER + p]));
    atomicStore(&sched[S_RK0 + p], g.k.x); atomicStore(&sched[S_RK1 + p], g.k.y); atomicStore(&sched[S_RK2 + p], g.k.z);
    rows[p] = vec4f(g.pos.x, g.pos.y, g.gap, bitcast<f32>(g.pk));
  }
  for (var sp = tid; sp < nu; sp += WG) {
    atomicStore(&sched[S_OSTART + sp], atomicLoad(&sched[S_USTART + sp]));
    if (atomicLoad(&sched[S_USIZE + sp]) > 32u) { atomicStore(&wcount[0], 1u); }
  }
  storageBarrier();
  let use_rht = uniform_atomic_load(tid, &wcount[0]) != 0u;
  let rh = select(0u, min(RH, 1u << (32u - countLeadingZeros(max(nl * 2u, 255u)))), use_rht && nl > 0u);
  if (use_rht) {
    for (var i = tid; i < rh; i += WG) { atomicStore(&sched[S_RHT + i], 0u); }
    storageBarrier(); workgroupBarrier();
    for (var p = tid; p < nl; p += WG) { group_insert(p, nu, rh - 1u); }
    storageBarrier(); workgroupBarrier();
  }
  for (var p = tid; p < nl; p += WG) {
    let u = unit_of(p, nu);
    let st = atomicLoad(&sched[S_USTART + u]);
    let k0 = atomicLoad(&sched[S_RK0 + p]); let k1 = atomicLoad(&sched[S_RK1 + p]); let k2 = atomicLoad(&sched[S_RK2 + p]);
    var lead = p;
    var found = false;
    if (use_rht) {
      let m = group_find(p, nu, rh - 1u);
      if (m != 0xffffffffu) { lead = m; found = true; }
    }
    if (!found) {
      for (var m = st; m < p; m++) {
        if (atomicLoad(&sched[S_RK2 + m]) == k2 && atomicLoad(&sched[S_RK0 + m]) == k0 && atomicLoad(&sched[S_RK1 + m]) == k1) { lead = m; break; }
      }
    }
    atomicStore(&sched[S_LEAD + p], lead);
    if (lead == p) {
      for (var q = 0u; q < 26u; q++) { atomicStore(&sched[S_SLOT + p * 26u + q], 0u); }
    }
  }
  storageBarrier(); workgroupBarrier();
  // Slot winners by (score, identity): the score's max first, then the identity among its ties.
  for (var p = tid; p < nl; p += WG) {
    let rp = rows[p];
    let g = BPC(vec3u(0u), rp.xy, rp.z, bitcast<u32>(rp.w));
    let sl = S_SLOT + atomicLoad(&sched[S_LEAD + p]) * 26u;
    let qmax = select(13u, 7u, rp.z > 0.0);
    for (var q = 0u; q < qmax; q++) { let v = bp_value(g, q); if (v.y != 0u) { atomicMax(&sched[sl + q * 2u], v.x); } }
  }
  storageBarrier(); workgroupBarrier();
  for (var p = tid; p < nl; p += WG) {
    let rp = rows[p];
    let g = BPC(vec3u(0u), rp.xy, rp.z, bitcast<u32>(rp.w));
    let sl = S_SLOT + atomicLoad(&sched[S_LEAD + p]) * 26u;
    let qmax = select(13u, 7u, rp.z > 0.0);
    for (var q = 0u; q < qmax; q++) { let v = bp_value(g, q); if (v.y != 0u && v.x == atomicLoad(&sched[sl + q * 2u])) { atomicMax(&sched[sl + q * 2u + 1u], v.y); } }
  }
  storageBarrier(); workgroupBarrier();
  for (var p = tid; p < nl; p += WG) {
    let rp = rows[p];
    let g = BPC(vec3u(0u), rp.xy, rp.z, bitcast<u32>(rp.w));
    let sl = S_SLOT + atomicLoad(&sched[S_LEAD + p]) * 26u;
    let qmax = select(13u, 7u, rp.z > 0.0);
    var win = false;
    for (var q = 0u; q < qmax; q++) {
      let v = bp_value(g, q);
      if (v.y != 0u && v.x == atomicLoad(&sched[sl + q * 2u]) && v.y == atomicLoad(&sched[sl + q * 2u + 1u])) { win = true; break; }
    }
    // Compliant contacts stay whole: Steel does not take reduced ones.
    atomicStore(&sched[S_LEAD + p], select(0u, 1u, win || COMPL == 1u));
  }
  storageBarrier(); workgroupBarrier();
  // Compact each unit's survivors in listing order.
  for (var sp = tid; sp < nu; sp += WG) {
    let n = atomicLoad(&sched[S_USIZE + sp]);
    let st = atomicLoad(&sched[S_USTART + sp]);
    var kept = 0u;
    for (var j = 0u; j < n; j++) {
      if (st + j >= MAXC) { break; }
      if (atomicLoad(&sched[S_LEAD + st + j]) != 0u) { atomicStore(&sched[S_KEPT + st + kept], atomicLoad(&sched[S_CORDER + st + j])); kept++; }
    }
    atomicStore(&sched[S_USIZE + sp], kept);
  }
  storageBarrier(); workgroupBarrier();
  s2 = 0u;
  for (var k = 0u; k < per2; k++) { let i = tid * per2 + k; if (i < nu) { s2 += atomicLoad(&sched[S_USIZE + i]); } }
  wscan[tid] = s2;
  workgroupBarrier();
  scan(tid);
  off = wscan[tid] - s2;
  for (var k = 0u; k < per2; k++) {
    let i = tid * per2 + k;
    if (i < nu) { atomicStore(&sched[S_USTART + i], off); off += atomicLoad(&sched[S_USIZE + i]); }
  }
  if (tid == 0u) { atomicStore(&sched[S_USTART + nu], wscan[WG - 1u]); }
  storageBarrier(); workgroupBarrier();
  // Phase 5b: schedule contact colors before row construction (LONGEST_FIRST == 0) so rows in
  // parallel mass-splitting batches can scale their effective mass by each shared body's batch share.
  let total = min(atomicLoad(&sched[S_USTART + nu]), MAXC);
  for (var i = tid; i < NBP; i += WG) { atomicStore(&sched[S_SHLIST + i], 0u); }
  if (tid == 0u) { wexact = NCOL; wsh = 0u; atomicStore(&sched[S_META + 4u], NCOL); atomicStore(&sched[S_META + 7u], 0u); }
${
  !hasLongestFirst
    ? `  {
    for (var c = tid; c < nc; c += WG) { atomicStore(&sched[S_ROWOF + c], 0xffffffffu); }
    for (var i = tid; i < NBP * NCOLW; i += WG) { wmask[i] = 0u; }
    for (var i = tid; i < NCOL + 2u; i += WG) { atomicStore(&wcount[i], 0u); }
    for (var sp = tid; sp < nu; sp += WG) { atomicStore(&sched[S_UTC + sp], 0u); atomicStore(&sched[S_UTP + sp], 0u); }
    storageBarrier(); workgroupBarrier();
    for (var row = tid; row < total; row += WG) {
      let sp = unit_of(row, nu);
      let c = atomicLoad(&sched[S_KEPT + atomicLoad(&sched[S_OSTART + sp]) + row - atomicLoad(&sched[S_USTART + sp])]);
      atomicStore(&sched[S_RUNIT + row], sp);
      atomicStore(&sched[S_RCON + row], c);
      if (c < nc) { atomicStore(&sched[S_ROWOF + c], row); }
      let key = atomicLoad(&sched[S_UKEY + sp]);
      let a = i32(key & 0xffffu) - 1; let b = i32(key >> 16u) - 1;
      if (a >= 0) { atomicAdd(&sched[S_SHLIST + u32(a)], 1u); }
      if (b >= 0) { atomicAdd(&sched[S_SHLIST + u32(b)], 1u); }
    }
    storageBarrier(); workgroupBarrier();
    if (tid == 0u) {
      for (var k = 0u; k <= NCOL; k++) { wbuck[k] = 0u; }
      var largest = 0u; var carrying = 0u;
      for (var b = 0u; b < NB; b++) {
        let deg = min(atomicLoad(&sched[S_SHLIST + b]), NCOL);
        if (deg > 0u) { wbuck[deg] += 1u; carrying += 1u; largest = max(largest, deg); }
      }
      var exact = NCOL;
      if (largest > NBATCH && NCOL > NBATCH) {
        let limit = NCOL - NBATCH;
        let outliers = max(carrying / 50u, select(0u, 1u, largest > limit));
        var palette = min(largest, limit);
        var bodies_over = 0u;
        for (var k = NCOL; k >= 1u; k--) {
          if (bodies_over > outliers) { break; }
          if (k <= limit && k + NBATCH < largest) { palette = k; }
          bodies_over += wbuck[k];
        }
        if (palette < largest) { exact = max(palette, 1u); }
      }
      wexact = exact;
      atomicStore(&sched[S_META + 4u], exact);
      wnc = min(wnwalk, MAXC);
    }
    let exact_c = workgroupUniformLoad(&wexact);
    let ncu = workgroupUniformLoad(&wnc);
    for (var base = 0u; base < ncu; base += MAXU) {
      let n = min(MAXU, ncu - base);
      for (var i = tid; i < n; i += WG) {
        let wc = atomicLoad(&sched[S_WALK + base + i]);
        let row = select(0xffffffffu, atomicLoad(&sched[S_ROWOF + min(wc, MAXC - 1u)]), wc < MAXC);
        wkey[i] = select(0xffffffffu, atomicLoad(&sched[S_UKEY + atomicLoad(&sched[S_RUNIT + min(row, MAXC - 1u)])]), row < total);
      }
      color_in_order(tid, n, exact_c, base);
      for (var i = tid; i < n; i += WG) {
        if (wkey[i] == 0xffffffffu) { continue; }
        let c = atomicLoad(&sched[S_WALK + base + i]);
        let row = atomicLoad(&sched[S_ROWOF + c]);
        let col = wcol[i];
        atomicStore(&sched[S_PCOL + row], col);
        atomicAdd(&wcount[col], 1u);
        atomicMax(&sched[S_UTP + atomicLoad(&sched[S_RUNIT + row])], ((col + 1u) << 16u) | c);
      }
      workgroupBarrier();
    }
    storageBarrier(); workgroupBarrier();
    for (var sp = tid; sp < nu; sp += WG) {
      let packed = atomicLoad(&sched[S_UTP + sp]);
      atomicStore(&sched[S_UTC + sp], packed >> 16u);
      atomicStore(&sched[S_UTP + sp], select(0xffffffffu, atomicLoad(&sched[S_ROWOF + (packed & 0xffffu)]), packed != 0u));
    }
    if (exact_c < NCOL) {
      for (var i = tid; i < NBP * NBATCH; i += WG) { atomicStore(&sched[S_SHCNT + i], 0u); }
      storageBarrier(); workgroupBarrier();
      for (var row = tid; row < total; row += WG) {
        let col = atomicLoad(&sched[S_PCOL + row]);
        if (col >= exact_c && col < NCOL) {
          let bi = col - exact_c;
          let key = atomicLoad(&sched[S_UKEY + atomicLoad(&sched[S_RUNIT + row])]);
          let a = i32(key & 0xffffu) - 1; let b = i32(key >> 16u) - 1;
          if (a >= 0) { atomicAdd(&sched[S_SHCNT + u32(a) * NBATCH + bi], 1u); }
          if (b >= 0) { atomicAdd(&sched[S_SHCNT + u32(b) * NBATCH + bi], 1u); }
        }
      }
      storageBarrier(); workgroupBarrier();
      if (tid == 0u) {
        var nsh = 0u;
        for (var b = 0u; b < NB; b++) {
          var is_sh = false;
          for (var bi = 0u; bi < NBATCH; bi++) {
            if (atomicLoad(&sched[S_SHCNT + b * NBATCH + bi]) > 1u) { is_sh = true; break; }
          }
          if (is_sh) {
            atomicStore(&sched[S_SHLIST + nsh], b);
            for (var f = 0u; f < 12u; f++) { atomicStore(&sched[S_SHACC + b * 12u + f], 0u); }
            nsh += 1u;
          }
        }
        wsh = nsh;
        atomicStore(&sched[S_META + 7u], nsh);
      }
    }
    storageBarrier(); workgroupBarrier();
  }
`
    : '  storageBarrier(); workgroupBarrier();\n'
}  let exact_c = workgroupUniformLoad(&wexact);
  let nsh_c = workgroupUniformLoad(&wsh);
  // Phase 6: build rows.
  let rbase = P.parity * WH;
  for (var idx = tid; idx < total; idx += WG) {
${
  !hasLongestFirst
    ? `    let sp = atomicLoad(&sched[S_RUNIT + idx]);
    let c = atomicLoad(&sched[S_RCON + idx]);`
    : `    let sp = unit_of(idx, nu);
    let c = atomicLoad(&sched[S_KEPT + atomicLoad(&sched[S_OSTART + sp]) + idx - atomicLoad(&sched[S_USTART + sp])]);`
}
    let c0 = contacts[c * 5u]; let c1 = contacts[c * 5u + 1u]; let cmeta = contacts[c * 5u + 2u];
    let a = i32(cmeta.x); let b = i32(cmeta.y);
    let key = max(u32(cmeta.z) | (u32(cmeta.w) << 16u), 1u);
    let p = c0.xyz; let phi = c0.w;
    var n = c1.xyz;
    let nl = length(n);
    if (nl > 1e-6 && nl < 1e15) { n /= nl; } else { n = vec3f(0.0, 0.0, 1.0); }
    let mu = select(0.0, c1.w * F_FSCALE, phi <= F_FGAP);
    var t1 = cross(n, vec3f(1.0, 0.0, 0.0));
    if (dot(t1, t1) < 0.1) { t1 = cross(n, vec3f(0.0, 1.0, 0.0)); }
    t1 = normalize(t1);
    let t2 = cross(n, t1);
    var ca = vec3f(0.0); var cb = vec3f(0.0);
    if (a >= 0) { ca = poses[P_BODY + u32(a) * 2u].xyz; }
    if (b >= 0) { cb = poses[P_BODY + u32(b) * 2u].xyz; }
    // Lever arms: the witness points on each surface, or their midpoint with contact_shared_anchor
    // (contact_friction_shared_anchor moves only the friction rows to the midpoint).
    let half = select(0.5 * phi, 0.0, SHARED == 1u);
    let ra = p - n * half - ca; let rb = p + n * half - cb;
    var fa = ra; var fb = rb;
    if (FSHARED == 1u) { fa = p - ca; fb = p - cb; }
    var ma_s = 1.0; var mb_s = 1.0;
${
  !hasLongestFirst
    ? `    if (exact_c < NCOL) {
      let col_s = atomicLoad(&sched[S_PCOL + idx]);
      if (col_s >= exact_c && col_s < NCOL) {
        let bi_s = col_s - exact_c;
        if (a >= 0) { ma_s = f32(max(atomicLoad(&sched[S_SHCNT + u32(a) * NBATCH + bi_s]), 1u)); }
        if (b >= 0) { mb_s = f32(max(atomicLoad(&sched[S_SHCNT + u32(b) * NBATCH + bi_s]), 1u)); }
      }
    }
`
    : ''
}    let o = idx * ROWS;
    let dirs = array<vec3f, 3>(n, t1, t2);
${hasCables ? '    let same_rod = is_same_rod_chain(a, b);\n' : ''}    var Ma: array<array<vec3f, 2>, 3>; var Mb: array<array<vec3f, 2>, 3>;
    for (var r = 0u; r < 3u; r++) {
      let d = dirs[r];
      let aa = select(fa, ra, r == 0u); let ab = select(fb, rb, r == 0u);
${
  hasCables
    ? `      if (same_rod) {
        let ms = max(ma_s, mb_s);
        let pr = rod_refine_chain_pair(a, b, -d, -cross(aa, d), d, cross(ab, d), ROD_SPLIT_SAME == 0u);
        Ma[r] = array<vec3f, 2>(pr[0][0] * ms, pr[0][1] * ms);
        Mb[r] = array<vec3f, 2>(pr[1][0] * ms, pr[1][1] * ms);
      } else {
        let raw_a = body_response(a, -d, -cross(aa, d));
        let raw_b = body_response(b, d, cross(ab, d));
        Ma[r] = array<vec3f, 2>(raw_a[0] * ma_s, raw_a[1] * ma_s);
        Mb[r] = array<vec3f, 2>(raw_b[0] * mb_s, raw_b[1] * mb_s);
      }`
    : `      let raw_a = body_response(a, -d, -cross(aa, d));
      let raw_b = body_response(b, d, cross(ab, d));
      Ma[r] = array<vec3f, 2>(raw_a[0] * ma_s, raw_a[1] * ma_s);
      Mb[r] = array<vec3f, 2>(raw_b[0] * mb_s, raw_b[1] * mb_s);`
}
      rows[o + 7u + r * 4u] = vec4f(Ma[r][0], 0.0); rows[o + 8u + r * 4u] = vec4f(Ma[r][1], 0.0);
      rows[o + 9u + r * 4u] = vec4f(Mb[r][0], 0.0); rows[o + 10u + r * 4u] = vec4f(Mb[r][1], 0.0);
    }
    // K_ij = J_i M^-1 J_j^T.
    var K: array<f32, 9>;
    for (var r = 0u; r < 3u; r++) {
      for (var s = 0u; s < 3u; s++) {
        let d = dirs[r];
        let aa = select(fa, ra, r == 0u); let ab = select(fb, rb, r == 0u);
        K[r * 3u + s] = dot(-d, Ma[s][0]) + dot(-cross(aa, d), Ma[s][1]) + dot(d, Mb[s][0]) + dot(cross(ab, d), Mb[s][1]);
      }
    }
${hasExtra ? '    rows[o + PO] = vec4f(fa, 1.0); rows[o + PO + 1u] = vec4f(fb, 0.0); rows[o + PO + 2u] = vec4f(p, 0.0);\n' : ''}${hasTors && !sparseTors ? '    rows[o + TO + 3u] = vec4f(0.0, 0.0, 0.0, contacts[c * 5u + 3u].w); rows[o + TO + 4u] = vec4f(p, 0.0);\n' : ''}${
      hasFmode
        ? `    rows[o + FMO] = vec4f(K[0], 0.5 * (K[1] + K[3]), 0.5 * (K[2] + K[6]), 0.0);
    rows[o + FMO + 1u] = vec4f(K[4], 0.5 * (K[5] + K[7]), K[8], 0.0);
`
        : ''
    }    // Rows with no response (e.g. along a joint axis against the world) are inert.
    let kscale = max(K[0] + K[4] + K[8], 1e-30);
    var effn = 0.0;
    if (K[0] > 1e-6 * kscale && K[0] > 1e-12) { effn = 1.0 / (K[0] + F_CFM); }
    var k00 = K[4] + 1e-6 * kscale + F_CFM; let k01 = 0.5 * (K[5] + K[7]); var k11 = K[8] + 1e-6 * kscale + F_CFM;
    let det = k00 * k11 - k01 * k01;
    var rhs = 0.0;
    if (phi < 0.0) { rhs = max(hertz_w.x * phi / P.dt, -depen_cap(a, b)); } else { rhs = F_SPEC * phi / P.dt; }
    // Restitution from the pre-step closing speed; a firing row targets the rebound and stays rigid.
    var bounce = false;
${
  hasRest
    ? `    let e = contacts[c * 5u + 3u].x;
    if (e > 0.0) {
      let ta0 = pre_twist(a); let tb0 = pre_twist(b);
      let vn0 = dot(n, (tb0[0] + cross(tb0[1], rb)) - (ta0[0] + cross(ta0[1], ra)));
      bounce = restitution_fires(e, phi, vn0);
      if (bounce) { rhs = e * vn0; }
    }
`
    : ''
}    // Warm start from the previous substep's table.
    var ln = 0.0; var lt = vec2f(0.0);
    if (P.warm_scale > 0.0) {
      var lf = vec3f(0.0);
      var h = key % WH;
      for (var probe = 0u; probe < 32u; probe++) {
        let k = atomicLoad(&warm[rbase + h]);
        if (k == 0u) { break; }
        if (k == key) {
          let vo = 2u * WH * 1u + (rbase + h) * 4u;
          ln = bitcast<f32>(atomicLoad(&warm[vo])) * P.warm_scale;
          lf = vec3f(bitcast<f32>(atomicLoad(&warm[vo + 1u])), bitcast<f32>(atomicLoad(&warm[vo + 2u])), bitcast<f32>(atomicLoad(&warm[vo + 3u]))) * P.warm_scale;
          break;
        }
        h = (h + 1u) % WH;
      }
      lt = vec2f(dot(lf, t1), dot(lf, t2));
      let lim = mu * ln;
      let lm = length(lt);
      if (lm > lim) { lt *= lim / max(lm, 1e-12); }
    }
    var effc = effn; var rhsc = rhs;
${
  hasCompl
    ? `    {
      // contact_compliance: a spring-damper normal (Steel's compliant rows).
      // Shape ke and kd are the pair's: split them over the pair's kept points.
      let kc = contacts[c * 5u + 4u] / f32(max(atomicLoad(&sched[S_USIZE + sp]), 1u));
      var gam = 0.0;
      var cslope = 0.0;
      if (kc.x > 0.0) {
        let ce = select(0.0, kc.y, phi <= 0.0);
        let den = P.dt * kc.x + ce;
        gam = 1.0 / (P.dt * den);
        cslope = kc.x / den;
        rhsc = cslope * phi;
        if (effn > 0.0) { effc = 1.0 / (1.0 / effn + gam); }
      }
      rows[o + CO] = vec4f(gam, cslope, 0.0, 0.0);
    }
`
    : ''
}    rows[o + 0u] = vec4f(n, effc);
    rows[o + 1u] = vec4f(t1, rhsc);
    rows[o + 2u] = vec4f(t2, mu);
    rows[o + 3u] = vec4f(ra, f32(key & 0xffffu));
    rows[o + 4u] = vec4f(rb, f32(key >> 16u));
    // Steel regularizes a split row against its unsplit diagonal, so the split changes the step
    // and not the fixed point: w' = w d / (w d + (1 - w) d_unsplit).
    var wrow = select(1.0, hertz_w.y, phi <= 0.0);
    if (wrow < 1.0 && (${hasArt || hasCables ? `(a >= 0 && (${hasArt && hasCables ? 'body_kind(a) == 2u || body_kind(a) == 4u' : hasArt ? 'body_kind(a) == 2u' : 'body_kind(a) == 4u'})) || (b >= 0 && (${hasArt && hasCables ? 'body_kind(b) == 2u || body_kind(b) == 4u' : hasArt ? 'body_kind(b) == 2u' : 'body_kind(b) == 4u'})) || ` : ''}ma_s > 1.0 || mb_s > 1.0)) {
      var ua: array<vec3f, 2>; var ub: array<vec3f, 2>;
${
  hasCables
    ? `      if (same_rod) {
        let pru = rod_refine_chain_pair(a, b, -n, -cross(ra, n), n, cross(rb, n), true);
        ua = pru[0]; ub = pru[1];
      } else {
        ua = body_response_unsplit(a, -n, -cross(ra, n)); ub = body_response_unsplit(b, n, cross(rb, n));
      }`
    : `      ua = body_response_unsplit(a, -n, -cross(ra, n)); ub = body_response_unsplit(b, n, cross(rb, n));`
}
      let du = dot(-n, ua[0]) + dot(-cross(ra, n), ua[1]) + dot(n, ub[0]) + dot(cross(rb, n), ub[1]);
      if (du > 0.0 && K[0] != du) { wrow = wrow * K[0] / (wrow * K[0] + (1.0 - wrow) * du); }
    }
    rows[o + 5u] = vec4f(k11 / det, -k01 / det, k00 / det, select(wrow, 1.0, bounce));
    rows[o + 6u] = vec4f(ln, lt, select(phi, 1e30, bounce));  // w: phi for the velocity pass (1e30: restitution)
${
  hasAng
    ? `    {
      // Torsional (about n) and rolling (about t1, t2) rows: angular-only Jacobians.
      let mat = contacts[c * 5u + 3u];
      var KA: array<f32, 9>;
      var MA: array<array<vec3f, 2>, 3>; var MB: array<array<vec3f, 2>, 3>;
      for (var r = 0u; r < 3u; r++) {
        let d = dirs[r];
${
  hasCables
    ? `        if (same_rod) {
          let ms = max(ma_s, mb_s);
          let pr = rod_refine_chain_pair(a, b, vec3f(0.0), -d, vec3f(0.0), d, false);
          MA[r] = array<vec3f, 2>(pr[0][0] * ms, pr[0][1] * ms);
          MB[r] = array<vec3f, 2>(pr[1][0] * ms, pr[1][1] * ms);
        } else {
          let raw_a = body_response(a, vec3f(0.0), -d);
          let raw_b = body_response(b, vec3f(0.0), d);
          MA[r] = array<vec3f, 2>(raw_a[0] * ma_s, raw_a[1] * ma_s);
          MB[r] = array<vec3f, 2>(raw_b[0] * mb_s, raw_b[1] * mb_s);
        }`
    : `        let raw_a = body_response(a, vec3f(0.0), -d);
        let raw_b = body_response(b, vec3f(0.0), d);
        MA[r] = array<vec3f, 2>(raw_a[0] * ma_s, raw_a[1] * ma_s);
        MB[r] = array<vec3f, 2>(raw_b[0] * mb_s, raw_b[1] * mb_s);`
}
        rows[o + 22u + r * 4u] = vec4f(MA[r][0], 0.0); rows[o + 23u + r * 4u] = vec4f(MA[r][1], 0.0);
        rows[o + 24u + r * 4u] = vec4f(MB[r][0], 0.0); rows[o + 25u + r * 4u] = vec4f(MB[r][1], 0.0);
      }
      for (var r = 0u; r < 3u; r++) {
        for (var s3 = 0u; s3 < 3u; s3++) { KA[r * 3u + s3] = dot(-dirs[r], MA[s3][1]) + dot(dirs[r], MB[s3][1]); }
      }
      let ks = max(KA[0], 1e-12);
      let r00 = KA[4] + 1e-9; let r01 = 0.5 * (KA[5] + KA[7]); let r11 = KA[8] + 1e-9;
      let rd = r00 * r11 - r01 * r01;
      rows[o + 19u] = vec4f(mat.y, mat.z, select(0.0, 1.0 / ks, KA[0] > 1e-12), 0.0);
      rows[o + 20u] = vec4f(r11 / rd, -r01 / rd, r00 / rd, 0.0);
      rows[o + 21u] = vec4f(0.0);
${
  hasAngArt
    ? `      {
        // Raw 5x5 response H (t1, t2, spin, roll1, roll2), upper triangle, for the elliptic block.
        var JA: array<array<vec3f, 2>, 5>; var JB: array<array<vec3f, 2>, 5>;
        var RA: array<array<vec3f, 2>, 5>; var RB: array<array<vec3f, 2>, 5>;
        for (var q = 0u; q < 2u; q++) {
          let d = dirs[q + 1u];
          JA[q] = array<vec3f, 2>(-d, -cross(fa, d)); JB[q] = array<vec3f, 2>(d, cross(fb, d));
          RA[q] = Ma[q + 1u]; RB[q] = Mb[q + 1u];
        }
        for (var q = 0u; q < 3u; q++) {
          JA[q + 2u] = array<vec3f, 2>(vec3f(0.0), -dirs[q]); JB[q + 2u] = array<vec3f, 2>(vec3f(0.0), dirs[q]);
          RA[q + 2u] = MA[q]; RB[q + 2u] = MB[q];
        }
        var Hu: array<f32, 16>;
        var idx = 0u;
        for (var x = 0u; x < 5u; x++) {
          for (var y = x; y < 5u; y++) {
            Hu[idx] = dot(JA[x][0], RA[y][0]) + dot(JA[x][1], RA[y][1]) + dot(JB[x][0], RB[y][0]) + dot(JB[x][1], RB[y][1]);
            idx++;
          }
        }
        Hu[15] = 0.0;
        for (var q = 0u; q < 4u; q++) { rows[o + EO + q] = vec4f(Hu[q * 4u], Hu[q * 4u + 1u], Hu[q * 4u + 2u], Hu[q * 4u + 3u]); }
      }
`
    : ''
}    }
`
    : ''
}  }
  // Phase 6b: friction patches. A unit's points whose normals agree with its deepest point form
  // one region; its friction acts at one or two anchors that share the region's normal load and
  // carry a tangential displacement across steps (Steel's friction anchors).
${
  hasTors
    ? `  storageBarrier(); workgroupBarrier();
  for (var sp = tid; sp < nu; sp += WG) { build_torsion(sp); }
`
    : ''
}${
      hasPatch
        ? `  storageBarrier(); workgroupBarrier();
  if (tid == 0u) { atomicStore(&wbig_cnt, 0u); atomicStore(&sched[S_PACT_CNT], 0u); }
  storageBarrier(); workgroupBarrier();
  for (var sp = tid; sp < nu; sp += WG) {
    if (nsh_c > 0u && atomicLoad(&sched[S_UTC + sp]) > exact_c) { continue; }
    let n = min(atomicLoad(&sched[S_USIZE + sp]), MAXC - min(atomicLoad(&sched[S_USTART + sp]), MAXC));
    if (n == 0u) { continue; }
    if (n > 32u && WG <= MAXU) {
      let idx_big = atomicAdd(&wbig_cnt, 1u);
      if (idx_big < 64u) { wbig[idx_big] = sp; continue; }
    }
    let idx_p = atomicAdd(&sched[S_PACT_CNT], 1u);
    if (idx_p < MAXU) { atomicStore(&sched[S_PACT_LIST + idx_p], sp); }
  }
  storageBarrier(); workgroupBarrier();
  let npact = min(atomicLoad(&sched[S_PACT_CNT]), MAXU);
  for (var pi = tid; pi < npact; pi += WG) {
    build_patch(atomicLoad(&sched[S_PACT_LIST + pi]));
  }
  storageBarrier();
  let nbig = min(uniform_atomic_load(tid, &wbig_cnt), 64u);
  for (var bi = 0u; bi < nbig; bi++) {
    build_patch_cooperative(tid, wbig[bi]);
  }
`
        : ''
    }  storageBarrier(); workgroupBarrier();
  // Phase 6c: finish color offsets (LONGEST_FIRST == 1 colors here after row_count is known).
  let totp = total;
${
  hasLongestFirst
    ? `  for (var c = tid; c < nc; c += WG) { atomicStore(&sched[S_ROWOF + c], 0xffffffffu); }
  for (var i = tid; i < NBP * NCOLW; i += WG) { wmask[i] = 0u; }
  for (var i = tid; i < NCOL + 2u; i += WG) { atomicStore(&wcount[i], 0u); }
  for (var sp = tid; sp < nu; sp += WG) { atomicStore(&sched[S_UTC + sp], 0u); atomicStore(&sched[S_UTP + sp], 0xffffffffu); }
  storageBarrier(); workgroupBarrier();
  for (var row = tid; row < totp; row += WG) {
    let sp = unit_of(row, nu);
    let c = atomicLoad(&sched[S_KEPT + atomicLoad(&sched[S_OSTART + sp]) + row - atomicLoad(&sched[S_USTART + sp])]);
    atomicStore(&sched[S_RUNIT + row], sp);
    atomicStore(&sched[S_RCON + row], c);
    if (c < nc) { atomicStore(&sched[S_ROWOF + c], row); }
  }
  storageBarrier(); workgroupBarrier();
`
    : ''
}  if (tid == 0u) {
${
  hasLongestFirst
    ? `    // propagation_color_order "longest_first": by row count first, then contact index.
    for (var lp = 0u; lp < 8u; lp++) {
    for (var c = 0u; c < nc; c++) {
      let row = atomicLoad(&sched[S_ROWOF + c]);
      if (row >= totp) { continue; }
      if (row_count(row) != 7u - lp) { continue; }
      let sp = atomicLoad(&sched[S_RUNIT + row]);
      let key = atomicLoad(&sched[S_UKEY + sp]);
      let a = i32(key & 0xffffu) - 1; let b = i32(key >> 16u) - 1;
      let col = first_free_color(a, b, NCOL, c);
      atomicStore(&sched[S_PCOL + row], col);
      atomicAdd(&wcount[col], 1u);
      if (col + 1u >= atomicLoad(&sched[S_UTC + sp])) { atomicStore(&sched[S_UTC + sp], col + 1u); atomicStore(&sched[S_UTP + sp], row); }
    }
    }
`
    : ''
}    var acc = 0u; var ncol = 0u;
    for (var c = 0u; c <= NCOL; c++) {
      let n = atomicLoad(&wcount[c]);
      atomicStore(&sched[S_CSTART + c], acc);
      atomicStore(&wcount[c], acc);
      acc += n;
      if (n > 0u) { ncol = c + 1u; }
    }
    atomicStore(&sched[S_CSTART + NCOL + 1u], acc);
    atomicStore(&sched[S_META + 1u], ncol);
  }
  storageBarrier(); workgroupBarrier();
  for (var row = tid; row < totp; row += WG) {
    let slot = atomicAdd(&wcount[atomicLoad(&sched[S_PCOL + row])], 1u);
    if (slot < MAXC) { atomicStore(&sched[S_PORD + slot], row); }
  }
  storageBarrier(); workgroupBarrier();
  sort_overflow_color(tid, nc, totp);
${
  hasDense
    ? `  // Phase 7: dense rows for same-articulation contacts, in contact order, then loop closures and
  // mimics: fixed slots, so the dense sweep order repeats run to run.
  var nloop_rows = 0u;
${hasLoops ? '  for (var k = 0u; k < NLOOP; k++) { nloop_rows += select(1u, 2u, statF[SF_LOOP + k * 5u].w > 0.5); }\n' : ''}  if (tid == 0u) { atomicStore(&sched[S_META + 3u], ndc + nloop_rows + NMIMIC); }
  for (var c = c_lo; c < c_hi; c++) {
    if (atomicLoad(&sched[S_CSLOT + c]) != 0xffffffffu || atomicLoad(&sched[S_CLOCAL + c]) == 0u) { continue; }
    let slot = dslot;
    dslot++;
    if (slot >= MAXDENSE) { continue; }
    let c0 = contacts[c * 5u]; let c1 = contacts[c * 5u + 1u]; let cmeta = contacts[c * 5u + 2u];
    let a = i32(cmeta.x); let b = i32(cmeta.y);
    let key = max(u32(cmeta.z) | (u32(cmeta.w) << 16u), 1u);
    let p = c0.xyz; let phi = c0.w;
    var n = c1.xyz;
    let nl = length(n);
    if (nl > 1e-6 && nl < 1e15) { n /= nl; } else { n = vec3f(0.0, 0.0, 1.0); }
    let mu = select(0.0, c1.w * F_FSCALE, phi <= F_FGAP);
    var t1 = cross(n, vec3f(1.0, 0.0, 0.0));
    if (dot(t1, t1) < 0.1) { t1 = cross(n, vec3f(0.0, 1.0, 0.0)); }
    t1 = normalize(t1);
    let t2 = cross(n, t1);
    let art_id = u32(body_art(a));
    let ai = art_info(art_id);
    var J: array<f32, JDIM>;
    for (var k = 0u; k < JDIM; k++) { J[k] = 0.0; }
    add_gen_jac(u32(body_link(b)), p, 1.0, n, t1, t2, ai.z, &J);
    add_gen_jac(u32(body_link(a)), p, -1.0, n, t1, t2, ai.z, &J);
    let o = A_DENSE + slot * DPS;
    var K: array<f32, 9>;
    for (var r = 0u; r < 3u; r++) {
      var tau: array<f32, NDA>; var y: array<f32, NDA>;
      for (var k = 0u; k < NDA; k++) { tau[k] = select(0.0, J[r * NDA + k], k < ai.w); y[k] = 0.0; }
      art_solve_gen(art_id, &tau, &y);
      for (var k = 0u; k < ai.w; k++) {
        art[o + DHDR + r * NDA + k] = J[r * NDA + k];
        art[o + DHDR + 3u * NDA + r * NDA + k] = y[k];
      }
      for (var s2 = 0u; s2 < 3u; s2++) {
        var acc = 0.0;
        for (var k = 0u; k < ai.w; k++) { acc += J[s2 * NDA + k] * y[k]; }
        K[s2 * 3u + r] = acc;
      }
    }
    let kscale = max(K[0] + K[4] + K[8], 1e-30);
    var effn = 0.0;
    if (K[0] > 1e-6 * kscale && K[0] > 1e-12) { effn = 1.0 / (K[0] + F_CFM); }
    let k00 = K[4] + 1e-6 * kscale + F_CFM; let k01 = 0.5 * (K[5] + K[7]); let k11 = K[8] + 1e-6 * kscale + F_CFM;
    let det = k00 * k11 - k01 * k01;
    var rhs = 0.0;
    if (phi < 0.0) { rhs = max(hertz_w.x * phi / P.dt, -depen_cap(a, b)); } else { rhs = F_SPEC * phi / P.dt; }
    var bounce = false;
${
  hasRest
    ? `    let e = contacts[c * 5u + 3u].x;
    if (e > 0.0) {
      var vn0 = 0.0;
      for (var k = 0u; k < ai.w; k++) { vn0 += J[k] * art[A_QD + ai.z + k]; }
      bounce = restitution_fires(e, phi, vn0);
      if (bounce) { rhs = e * vn0; }
    }
`
    : ''
}    var gam = 0.0; var cslope = 0.0;
${
  hasCompl
    ? `    if (COMPL == 1u) {
      let kc = contacts[c * 5u + 4u];
      if (kc.x > 0.0) {
        let ce = select(0.0, kc.y, phi <= 0.0);
        let den = P.dt * kc.x + ce;
        gam = 1.0 / (P.dt * den);
        cslope = kc.x / den;
        rhs = cslope * phi;
        if (effn > 0.0) { effn = 1.0 / (1.0 / effn + gam); }
      }
    }
`
    : ''
}    var ln = 0.0; var lf = vec3f(0.0);
    var h = key % WH;
    for (var probe = 0u; probe < 32u; probe++) {
      let k = atomicLoad(&warm[rbase + h]);
      if (k == 0u) { break; }
      if (k == key) {
        let vo = 2u * WH + (rbase + h) * 4u;
        ln = bitcast<f32>(atomicLoad(&warm[vo])) * P.warm_scale;
        lf = vec3f(bitcast<f32>(atomicLoad(&warm[vo + 1u])), bitcast<f32>(atomicLoad(&warm[vo + 2u])), bitcast<f32>(atomicLoad(&warm[vo + 3u]))) * P.warm_scale;
        break;
      }
      h = (h + 1u) % WH;
    }
    var lt = vec2f(dot(lf, t1), dot(lf, t2));
    if (length(lt) > mu * ln) { lt *= mu * ln / max(length(lt), 1e-12); }
    art[o] = f32(art_id); art[o + 1u] = f32(key & 0xffffu); art[o + 2u] = f32(key >> 16u); art[o + 3u] = mu;
    art[o + 4u] = rhs; art[o + 5u] = effn;
    art[o + 6u] = k11 / det; art[o + 7u] = -k01 / det; art[o + 8u] = k00 / det;
    art[o + 9u] = ln; art[o + 10u] = lt.x; art[o + 11u] = lt.y;
    st3(o + 12u, t1); st3(o + 15u, t2); st3(o + 18u, n);
    art[o + 21u] = 0.0;
    art[o + 23u] = gam;
    art[o + 24u] = select(select(1.0, hertz_w.y, phi <= 0.0), 1.0, bounce);
    art[o + 22u] = select(phi, 1e30, bounce);
${
  hasDiffTape
    ? `    art[o + DDIFF + 0u] = f32(a + 1); art[o + DDIFF + 1u] = f32(b + 1);
    st3(o + DDIFF + 2u, p - ld3(lo(u32(body_link(a))) + L_COM));
    st3(o + DDIFF + 5u, p - ld3(lo(u32(body_link(b))) + L_COM));
    art[o + DDIFF + 8u] = cslope;
`
    : ''
}  }
${
  hasLoops
    ? `  // Loop closures (Steel's connect rows): skipped when DIRECT_CLOSURE == 1u (handled by closureBuild/closureSolve).
${loopRowsWGSL(hasDiffTape)}`
    : ''
}${
        hasMimics
          ? `  // Mimic rows: qd_follower - c1 * qd_leader, Baumgarte on q_follower - c1 * q_leader - c0.
  for (var i = tid; i < NMIMIC; i += WG) {
    let M0 = statF[SF_MIMIC + i * 2u]; let M1 = statF[SF_MIMIC + i * 2u + 1u];
    let slot = ndc + nloop_rows + i;
    if (slot >= MAXDENSE) { continue; }
    var J: array<f32, JDIM>;
    for (var k = 0u; k < JDIM; k++) { J[k] = 0.0; }
    J[u32(M0.y)] = 1.0; J[u32(M0.z)] -= M0.w;
    let phi = art[A_Q + u32(M1.x)] - M0.w * art[A_Q + u32(M1.y)] - M1.z;
    put_bilateral(A_DENSE + slot * DPS, u32(M0.x), &J, 1u, vec3f(P.beta * phi / P.dt, 0.0, 0.0));
${hasDiffTape ? '    art[A_DENSE + slot * DPS + DDIFF] = f32(i);\n' : ''}  }
`
          : ''
      }`
    : '  if (tid == 0u) { atomicStore(&sched[S_META + 3u], 0u); }\n'
}
}
`
  );
}

// ---------------------------------------------------------------------------
// Solve: warm start + colored Gauss-Seidel sweeps over body-disjoint units in one
// workgroup, exact articulation propagation after each sweep, then integration.
