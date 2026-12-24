// Native Cables & O(N) Featherstone ABA RodTree Solver (CPU reference + GPU buffer compiler).
// Ported from steel-metal (`feat/native-cables`: SteelRodMaterial, SteelMetalRodTree,
// CompileTopology cable validation, SceneDescription+Cables, SceneDocument round-trip).

// Joint type constants aligned with steel-webgpu `sim.js` (`JT`) + `JOINT_CABLE`.
export const JT_PRISMATIC = 0;
export const JT_REVOLUTE = 1;
export const JT_BALL = 2;
export const JT_FIXED = 3;
export const JT_FREE = 4;
export const JT_DISTANCE = 5;
export const JT_D6 = 6;
export const JOINT_CABLE = 7;
export const JT_CABLE = JOINT_CABLE;

// RodTree GPU record & accumulator strides (in floats).
export const ROD_CHAIN_REC_FLOATS = 148; // B(36), W(36), S(36), Q(36), e(4)
export const ROD_ABA_ACCUM_FLOATS = 48;  // I(36), p(6), a(6)

// Cable flags packed into articulation flags (`rodStatU`).
export const CABLE_FLAG_INEXTENSIBLE = 1;
export const CABLE_FLAG_EXTENSIBLE = 2;
export const CABLE_FLAG_CLOSED = 4;
export const CABLE_FLAG_PINNED_ROOT = 8;
export const CABLE_FLAG_CHAIN = 16;
export const CABLE_FLAG_SPATIAL = 32;

// Default sleep thresholds (matching steel-metal cable sleeping).
export const ROD_SLEEP_LIN_THRESH = 0.01;
export const ROD_SLEEP_ANG_THRESH = 0.05;
export const ROD_SLEEP_STEPS = 16;

// ---------------------------------------------------------------------------
// Small 3D vector & quaternion helpers (xyzw quaternion layout).
// ---------------------------------------------------------------------------

function v3(x = 0, y = 0, z = 0) { return [x, y, z]; }
function v3Add(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
function v3Sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function v3Scale(a, s) { return [a[0] * s, a[1] * s, a[2] * s]; }
function v3Dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function v3Cross(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}
function v3LenSq(a) { return a[0] * a[0] + a[1] * a[1] + a[2] * a[2]; }
function v3Len(a) { return Math.sqrt(v3LenSq(a)); }
function v3Norm(a) {
  const l = v3Len(a);
  return l > 1e-12 ? [a[0] / l, a[1] / l, a[2] / l] : [0, 0, 1];
}

export function quatMul(a, b) {
  return [
    a[3] * b[0] + b[3] * a[0] + (a[1] * b[2] - a[2] * b[1]),
    a[3] * b[1] + b[3] * a[1] + (a[2] * b[0] - a[0] * b[2]),
    a[3] * b[2] + b[3] * a[2] + (a[0] * b[1] - a[1] * b[0]),
    a[3] * b[3] - (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]),
  ];
}

export function quatConj(q) { return [-q[0], -q[1], -q[2], q[3]]; }

export function quatNorm(q) {
  const l = Math.hypot(q[0], q[1], q[2], q[3]);
  return l > 1e-12 ? [q[0] / l, q[1] / l, q[2] / l, q[3] / l] : [0, 0, 0, 1];
}

export function quatRot(q, v) {
  const tx = 2 * (q[1] * v[2] - q[2] * v[1]);
  const ty = 2 * (q[2] * v[0] - q[0] * v[2]);
  const tz = 2 * (q[0] * v[1] - q[1] * v[0]);
  return [
    v[0] + q[3] * tx + (q[1] * tz - q[2] * ty),
    v[1] + q[3] * ty + (q[2] * tx - q[0] * tz),
    v[2] + q[3] * tz + (q[0] * ty - q[1] * tx),
  ];
}

export function quatInvRot(q, v) { return quatRot(quatConj(q), v); }

export function quatFromAxisAngle(axis, angle) {
  const s = Math.sin(0.5 * angle);
  return [axis[0] * s, axis[1] * s, axis[2] * s, Math.cos(0.5 * angle)];
}

/** Build unit quaternion [qx, qy, qz, qw] whose columns are orthonormal basis (u, v, t). */
export function quatFromBasis(u, v, t) {
  const m00 = u[0], m01 = v[0], m02 = t[0];
  const m10 = u[1], m11 = v[1], m12 = t[1];
  const m20 = u[2], m21 = v[2], m22 = t[2];
  const tr = m00 + m11 + m22;
  let x, y, z, w;
  if (tr > 0) {
    const s = Math.sqrt(tr + 1.0) * 2;
    w = 0.25 * s;
    x = (m21 - m12) / s;
    y = (m02 - m20) / s;
    z = (m10 - m01) / s;
  } else if (m00 > m11 && m00 > m22) {
    const s = Math.sqrt(1.0 + m00 - m11 - m22) * 2;
    w = (m21 - m12) / s;
    x = 0.25 * s;
    y = (m01 + m10) / s;
    z = (m02 + m20) / s;
  } else if (m11 > m22) {
    const s = Math.sqrt(1.0 + m11 - m00 - m22) * 2;
    w = (m02 - m20) / s;
    x = (m01 + m10) / s;
    y = 0.25 * s;
    z = (m12 + m21) / s;
  } else {
    const s = Math.sqrt(1.0 + m22 - m00 - m11) * 2;
    w = (m10 - m01) / s;
    x = (m02 + m20) / s;
    y = (m12 + m21) / s;
    z = 0.25 * s;
  }
  return quatNorm([x, y, z, w]);
}

function xformMul(a, b) {
  const p = v3Add(a.p, quatRot(a.q, b.p));
  const q = quatNorm(quatMul(a.q, b.q));
  return { p, q };
}

function xformInvPoint(xf, pt) {
  return quatInvRot(xf.q, v3Sub(pt, xf.p));
}

// ---------------------------------------------------------------------------
// Exact Discrete Elastic Rod Material Math (mirrored verbatim from
// `SteelRodMaterial.swift` & `RodMaterial.metal`).
// ---------------------------------------------------------------------------

/**
 * Parallel-transport (Bishop) material frames for a polyline so each segment's
 * local +Z axis aligns with its tangent.
 */
export function parallelTransportFrames(points, closed = false) {
  const segCount = closed ? points.length : points.length - 1;
  if (segCount < 1) throw new Error('cable requires at least 2 points (or 3 when closed)');
  const tangents = [];
  for (let i = 0; i < segCount; i++) {
    const p0 = points[i];
    const p1 = points[(i + 1) % points.length];
    const d = v3Sub(p1, p0);
    const len = v3Len(d);
    if (!(len > 1e-12)) throw new Error(`degenerate zero-length cable segment ${i}`);
    tangents.push(v3Scale(d, 1 / len));
  }
  const t0 = tangents[0];
  const ref = Math.abs(t0[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
  let u = v3Norm(v3Cross(ref, t0));
  let v = v3Cross(t0, u);
  const quats = [quatFromBasis(u, v, t0)];
  for (let i = 1; i < segCount; i++) {
    const tPrev = tangents[i - 1];
    const tCur = tangents[i];
    const axis = v3Cross(tPrev, tCur);
    const sinA = v3Len(axis);
    const cosA = Math.max(-1, Math.min(1, v3Dot(tPrev, tCur)));
    if (sinA > 1e-12) {
      const angle = Math.atan2(sinA, cosA);
      const dq = quatFromAxisAngle(v3Scale(axis, 1 / sinA), angle);
      u = v3Norm(quatRot(dq, u));
    } else if (cosA < 0) {
      u = v3Scale(u, -1);
    }
    // Re-orthogonalize against tCur
    u = v3Norm(v3Sub(u, v3Scale(tCur, v3Dot(u, tCur))));
    v = v3Cross(tCur, u);
    quats.push(quatFromBasis(u, v, tCur));
  }
  return quats;
}

/**
 * Isotropic solid circular cross-section cable constitutive parameters
 * (Newton `newton.Rod` elastic formula, transverse shear correction factor k = 0.9).
 */
export function cableMaterialElastic({
  radius,
  youngsModulus,
  poissonsRatio = 0.3,
  stretchDamping = 0,
  shearDamping = undefined,
  bendDamping = 0,
  twistDamping = undefined,
  dahlEpsMax = 0,
  dahlTau = 0,
}) {
  if (!(radius > 0) || !(youngsModulus >= 0) || !(poissonsRatio > -1 && poissonsRatio < 0.5)) {
    throw new Error('invalid elastic cable material parameters');
  }
  const G = youngsModulus / (2 * (1 + poissonsRatio));
  const area = Math.PI * radius * radius;
  const I = 0.25 * Math.PI * Math.pow(radius, 4);
  const J = 2 * I;
  const kShear = 0.9;
  return {
    stretchRigidity: youngsModulus * area,
    shearRigidity: kShear * G * area,
    bendRigidity: youngsModulus * I,
    twistRigidity: G * J,
    stretchDamping,
    shearDamping: shearDamping ?? stretchDamping,
    bendDamping,
    twistDamping: twistDamping ?? bendDamping,
    dahlEpsMax,
    dahlTau,
  };
}

/**
 * Material curvature `2 (z x t) / (1 + t_z)` (capped at 20 near 180 deg fold),
 * parallel-transported twist, and their 3x3 left-rotation Jacobian `Jw`
 * (rows: bendX, bendY, twist).
 */
export function rodAngularMeasure(q) {
  const t = quatRot(q, [0, 0, 1]);
  const denom = 2 * (q[3] * q[3] + q[2] * q[2]);
  const cr = [-t[1], t[0], 0];
  const c = v3Len(cr);
  const dCross0 = [t[2], 0, -t[0]];
  const dCross1 = [0, t[2], -t[1]];

  let bend, dBend0, dBend1;
  if (denom > 1e-12 && 2 * c <= 20 * denom) {
    const invDenom = 1 / denom;
    bend = v3Scale(cr, 2 * invDenom);
    dBend0 = v3Add(v3Scale(dCross0, 2 * invDenom), v3Scale(cr, bend[0] * invDenom));
    dBend1 = v3Add(v3Scale(dCross1, 2 * invDenom), v3Scale(cr, bend[1] * invDenom));
  } else {
    const unit = c > 1e-12 ? v3Scale(cr, 1 / c) : [1, 0, 0];
    bend = v3Scale(unit, 20);
    const gain = 20 / Math.max(c, 1e-3);
    const p00 = 1 - unit[0] * unit[0];
    const p01 = -unit[0] * unit[1];
    const p11 = 1 - unit[1] * unit[1];
    dBend0 = v3Scale(v3Add(v3Scale(dCross0, p00), v3Scale(dCross1, p01)), gain);
    dBend1 = v3Scale(v3Add(v3Scale(dCross0, p01), v3Scale(dCross1, p11)), gain);
  }

  let twist, twistRow;
  if (denom > 1e-12) {
    twist = Math.atan2(2 * q[2] * q[3], q[3] * q[3] - q[2] * q[2]);
    twistRow = [t[0] / denom, t[1] / denom, 1];
  } else {
    const normal = quatRot(q, [1, 0, 0]);
    twist = Math.atan2(-normal[1], normal[0]);
    twistRow = [t[0], t[1], t[2]];
  }

  return {
    alpha: [bend[0], bend[1], twist],
    Jw: [dBend0, dBend1, twistRow],
  };
}

export function rodAngleDelta(a, b) {
  const dz = a[2] - b[2];
  return [a[0] - b[0], a[1] - b[1], Math.atan2(Math.sin(dz), Math.cos(dz))];
}

export function rodStrain(q, rest) {
  const ang = rodAngularMeasure(q);
  const ref = rodAngularMeasure(rest);
  return { strain: rodAngleDelta(ang.alpha, ref.alpha), Jw: ang.Jw };
}

export function rodAdvanceDahlStress(previous, increment, envelope, decay) {
  const dir = increment > 0 ? 1 : (increment < 0 ? -1 : 0);
  const x = Math.abs(increment) / decay;
  const frac = x < 1e-3 ? x * (1 - 0.5 * x) : (1 - Math.exp(-x));
  return previous + (dir * envelope - previous) * frac;
}

export function rodDahlTerms(prevStress, delta, limit, decay, k, rate) {
  const bound = limit * k;
  if (!(bound > 0 && decay > 0)) return { stress: 0, tangent: 0 };
  const stress = rodAdvanceDahlStress(prevStress, delta, bound, decay);
  const loaded = rate !== 0 ? (rate > 0 ? 1 : -1) * stress : Math.abs(stress);
  return { stress, tangent: Math.max(0, (bound - loaded) / decay) };
}

export function rodRotationIncrement(w, dt) {
  const mag = v3Len(w);
  if (mag * dt < 1e-4) {
    const h = 0.5 * dt;
    return quatNorm([w[0] * h, w[1] * h, w[2] * h, 1]);
  }
  const angle = mag * dt;
  const inv = 1 / mag;
  const s = Math.sin(0.5 * angle);
  return [w[0] * inv * s, w[1] * inv * s, w[2] * inv * s, Math.cos(0.5 * angle)];
}

export function rodRotationDisplacement(q, arm) {
  const u = [q[0], q[1], q[2]];
  const t = v3Add(v3Scale(arm, q[3]), v3Cross(u, arm));
  return v3Scale(v3Cross(u, t), 2);
}

/**
 * Linearize a 3-DOF inextensible cable joint.
 * Returns generalized torque `tau` (3), row-major 3x3 `block` (9 floats), and `strain` (3).
 */
export function rodLinearize3(
  q, rest, w, ke, kd, dt,
  dahlLimit = 0, dahlDecay = 0, dahlInit = false, dahlPrevStrain = [0, 0, 0], dahlPrevStress = [0, 0, 0]
) {
  const { strain: a, Jw } = rodStrain(q, rest);
  const delta = dahlInit ? rodAngleDelta(a, dahlPrevStrain) : [0, 0, 0];
  const rate = [v3Dot(Jw[0], w), v3Dot(Jw[1], w), v3Dot(Jw[2], w)];
  const force = [0, 0, 0];
  const hd = [0, 0, 0];
  const newStress = [0, 0, 0];
  for (let i = 0; i < 3; i++) {
    const k = ke[i];
    const dahl = (dahlLimit > 0 && dahlDecay > 0 && dahlInit)
      ? rodDahlTerms(dahlPrevStress[i], delta[i], dahlLimit, dahlDecay, k, rate[i])
      : { stress: 0, tangent: 0 };
    newStress[i] = dahl.stress;
    const d = kd[i] + dt * (k + dahl.tangent);
    force[i] = -(k * a[i] + dahl.stress + d * rate[i]);
    hd[i] = dt * d;
  }
  const tau = [
    Jw[0][0] * force[0] + Jw[1][0] * force[1] + Jw[2][0] * force[2],
    Jw[0][1] * force[0] + Jw[1][1] * force[1] + Jw[2][1] * force[2],
    Jw[0][2] * force[0] + Jw[1][2] * force[1] + Jw[2][2] * force[2],
  ];
  const block = new Float64Array(9);
  for (let i = 0; i < 3; i++) {
    const jr = Jw[i];
    const hdi = hd[i];
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        block[r * 3 + c] += hdi * jr[r] * jr[c];
      }
    }
  }
  return { tau, block, strain: a, stress: newStress };
}

/**
 * Linearize a 6-DOF extensible cable joint.
 * Returns `tauLin` (3), `tauAng` (3), row-major 6x6 `block` (36 floats), and `strain` (3).
 */
export function rodLinearize6(
  p, q, rest, vCom, w, lever,
  keLin, kdLin, keAng, kdAng, dt,
  dahlLimit = 0, dahlDecay = 0, dahlInit = false, dahlPrevStrain = [0, 0, 0], dahlPrevStress = [0, 0, 0]
) {
  const { strain: a, Jw } = rodStrain(q, rest);
  const delta = dahlInit ? rodAngleDelta(a, dahlPrevStrain) : [0, 0, 0];
  const rateLin = v3Add(vCom, v3Cross(lever, w));
  const rateAng = [v3Dot(Jw[0], w), v3Dot(Jw[1], w), v3Dot(Jw[2], w)];

  const forceLin = [0, 0, 0];
  const forceAng = [0, 0, 0];
  const hdLin = [0, 0, 0];
  const hdAng = [0, 0, 0];
  const newStress = [0, 0, 0];

  for (let i = 0; i < 3; i++) {
    const k = keLin[i];
    const d = kdLin[i] + dt * k;
    forceLin[i] = -(k * p[i] + d * rateLin[i]);
    hdLin[i] = dt * d;
  }
  for (let i = 0; i < 3; i++) {
    const k = keAng[i];
    const dahl = (dahlLimit > 0 && dahlDecay > 0 && dahlInit)
      ? rodDahlTerms(dahlPrevStress[i], delta[i], dahlLimit, dahlDecay, k, rateAng[i])
      : { stress: 0, tangent: 0 };
    newStress[i] = dahl.stress;
    const d = kdAng[i] + dt * (k + dahl.tangent);
    forceAng[i] = -(k * a[i] + dahl.stress + d * rateAng[i]);
    hdAng[i] = dt * d;
  }

  const tauLin = forceLin;
  const fCrossL = v3Cross(forceLin, lever);
  const tauAng = [
    fCrossL[0] + Jw[0][0] * forceAng[0] + Jw[1][0] * forceAng[1] + Jw[2][0] * forceAng[2],
    fCrossL[1] + Jw[0][1] * forceAng[0] + Jw[1][1] * forceAng[1] + Jw[2][1] * forceAng[2],
    fCrossL[2] + Jw[0][2] * forceAng[0] + Jw[1][2] * forceAng[1] + Jw[2][2] * forceAng[2],
  ];

  const M = new Float64Array(36);
  const sRows = [
    [0, -lever[2], lever[1]],
    [lever[2], 0, -lever[0]],
    [-lever[1], lever[0], 0],
  ];
  for (let i = 0; i < 3; i++) {
    const wgt = hdLin[i];
    M[i * 6 + i] += wgt;
    const sr = sRows[i];
    for (let c = 0; c < 3; c++) {
      const v = wgt * sr[c];
      M[i * 6 + (3 + c)] += v;
      M[(3 + c) * 6 + i] += v;
    }
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        M[(3 + r) * 6 + (3 + c)] += wgt * sr[r] * sr[c];
      }
    }
  }
  for (let i = 0; i < 3; i++) {
    const wgt = hdAng[i];
    const jr = Jw[i];
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        M[(3 + r) * 6 + (3 + c)] += wgt * jr[r] * jr[c];
      }
    }
  }
  return { tauLin, tauAng, block: M, strain: a, stress: newStress };
}

// ---------------------------------------------------------------------------
// Validation & RodTree Eligibility (`833c060`, `b7a1946`, `697d3dd`, `b4d7dc8`).
// ---------------------------------------------------------------------------

function isFinitePos(x) { return typeof x === 'number' && Number.isFinite(x) && x > 0; }
function isFiniteNonNeg(x) { return typeof x === 'number' && Number.isFinite(x) && x >= 0; }

/**
 * Validate a cable descriptor (rest-pose validation, positive stiffness/damping/
 * segment-length checks, and RodTree eligibility checks matching steel-metal
 * commits `833c060`, `b7a1946`, `697d3dd`, `b4d7dc8`).
 */
export function validateCableDescriptor(desc) {
  const errors = [];
  const rodTreeReasons = [];

  if (!desc || typeof desc !== 'object') {
    return { valid: false, errors: ['cable descriptor must be an object'], rodTreeEligible: false, rodTreeReasons: ['invalid descriptor'] };
  }

  const extensible = desc.extensible !== false;
  const closed = Boolean(desc.closed);

  // 1. Geometry / segment lengths
  if (Array.isArray(desc.points)) {
    const minPts = closed ? 3 : 2;
    if (desc.points.length < minPts) {
      errors.push(`cable requires at least ${minPts} points (got ${desc.points.length})`);
    } else {
      const segCount = closed ? desc.points.length : desc.points.length - 1;
      for (let i = 0; i < desc.points.length; i++) {
        const pt = desc.points[i];
        if (!Array.isArray(pt) || pt.length < 3 || !pt.slice(0, 3).every(Number.isFinite)) {
          errors.push(`points[${i}] must be a finite 3D vector`);
        }
      }
      if (errors.length === 0) {
        for (let i = 0; i < segCount; i++) {
          const p0 = desc.points[i];
          const p1 = desc.points[(i + 1) % desc.points.length];
          const len = v3Len(v3Sub(p1, p0));
          if (!(len > 1e-6)) {
            errors.push(`segment ${i} has non-positive or degenerate length (${len})`);
          }
        }
      }
    }
  } else if (Array.isArray(desc.segmentLengths)) {
    if (desc.segmentLengths.length < 1) {
      errors.push('segmentLengths must contain at least 1 segment');
    }
    for (let i = 0; i < desc.segmentLengths.length; i++) {
      if (!isFinitePos(desc.segmentLengths[i]) || desc.segmentLengths[i] <= 1e-6) {
        errors.push(`segmentLengths[${i}] must be > 1e-6 (got ${desc.segmentLengths[i]})`);
      }
    }
  } else {
    errors.push('cable descriptor must provide points or segmentLengths');
  }

  // 2. Physical properties
  if (desc.radius !== undefined && !isFinitePos(desc.radius)) {
    errors.push(`radius must be positive finite (got ${desc.radius})`);
  }
  if (desc.density !== undefined && !isFinitePos(desc.density)) {
    errors.push(`density must be positive finite (got ${desc.density})`);
  }
  if (desc.massPerSegment !== undefined && !isFinitePos(desc.massPerSegment)) {
    errors.push(`massPerSegment must be positive finite (got ${desc.massPerSegment})`);
  }

  // 3. Stiffness & damping checks
  const stiffFields = ['bendStiffness', 'twistStiffness', 'stretchStiffness', 'shearStiffness'];
  const dampFields = ['bendDamping', 'twistDamping', 'stretchDamping', 'shearDamping'];
  for (const f of stiffFields) {
    if (desc[f] !== undefined && !isFiniteNonNeg(desc[f])) {
      errors.push(`${f} must be finite and >= 0 (got ${desc[f]})`);
    }
  }
  for (const f of dampFields) {
    if (desc[f] !== undefined && !isFiniteNonNeg(desc[f])) {
      errors.push(`${f} must be finite and >= 0 (got ${desc[f]})`);
    }
  }
  if (desc.material) {
    const m = desc.material;
    for (const f of ['bendRigidity', 'twistRigidity', 'stretchRigidity', 'shearRigidity',
      'bendDamping', 'twistDamping', 'stretchDamping', 'shearDamping']) {
      if (m[f] !== undefined && !isFiniteNonNeg(m[f])) {
        errors.push(`material.${f} must be finite and >= 0 (got ${m[f]})`);
      }
    }
  }

  // 4. Dahl hysteresis validation
  const dahlEpsMax = desc.dahlEpsMax ?? desc.material?.dahlEpsMax ?? 0;
  const dahlTau = desc.dahlTau ?? desc.material?.dahlTau ?? 0;
  if (!isFiniteNonNeg(dahlEpsMax)) errors.push(`dahlEpsMax must be finite and >= 0 (got ${dahlEpsMax})`);
  if (!isFiniteNonNeg(dahlTau)) errors.push(`dahlTau must be finite and >= 0 (got ${dahlTau})`);
  if (dahlEpsMax > 0 && !(dahlTau > 0)) {
    errors.push('dahlTau must be > 0 when dahlEpsMax > 0');
  }

  // 5. Rest-pose validation (commit `833c060`)
  const expectedCoordCount = extensible ? 7 : 4;
  const restList = desc.restPositions ?? (desc.restPosition ? [desc.restPosition] : null);
  if (restList) {
    for (let i = 0; i < restList.length; i++) {
      const rest = restList[i];
      if (!Array.isArray(rest) || rest.length !== expectedCoordCount) {
        errors.push(
          `restPositions[${i}] has ${rest?.length ?? 0} values; expected ${expectedCoordCount} for ${extensible ? 'extensible' : 'inextensible'} cable joint`
        );
        continue;
      }
      if (!rest.every(Number.isFinite)) {
        errors.push(`restPositions[${i}] contains non-finite values`);
        continue;
      }
      if (extensible) {
        const linNormSq = rest[0] * rest[0] + rest[1] * rest[1] + rest[2] * rest[2];
        if (linNormSq > 1e-12) {
          errors.push(
            `restPositions[${i}]: nonzero translational restPosition is not supported on extensible cable joints; encode rest offset in parentFrame/childFrame`
          );
        }
      }
      const qi = extensible ? 3 : 0;
      const qNorm = Math.hypot(rest[qi], rest[qi + 1], rest[qi + 2], rest[qi + 3]);
      if (!(qNorm > 1e-6)) {
        errors.push(`restPositions[${i}] has zero-norm quaternion`);
      }
    }
  }

  // 6. RodTree eligibility checks (`SteelMetalRodTree.isEligible`: `833c060`, `b7a1946`, `697d3dd`, `b4d7dc8`)
  const opts = desc.solverOptions ?? {};
  if ((opts.velocityIterations ?? 0) > 0) {
    rodTreeReasons.push('RodTree fast path does not support velocityIterations > 0');
  }
  if ((opts.contactHertz ?? 0) > 0) {
    rodTreeReasons.push('RodTree fast path does not support contactHertz > 0');
  }
  if (opts.contactFrictionPositionIterations !== undefined && opts.contactFrictionPositionIterations >= 0) {
    rodTreeReasons.push('RodTree fast path does not support delayed contact friction');
  }
  if (opts.contactFrictionGapMax !== undefined && Number.isFinite(opts.contactFrictionGapMax)) {
    rodTreeReasons.push('RodTree fast path does not support finite contactFrictionGapMax');
  }
  if (opts.freeRigidTorsionalFriction != null || opts.freeRigidRollingFriction != null) {
    rodTreeReasons.push('RodTree fast path does not support free-rigid angular friction overrides');
  }
  if ((desc.restitution ?? 0) > 0 || (opts.groundRestitution ?? 0) > 0) {
    rodTreeReasons.push('RodTree fast path requires zero restitution');
  }
  if ((desc.jointFriction ?? 0) > 0) {
    rodTreeReasons.push('RodTree fast path does not support jointFriction > 0');
  }
  if (desc.velocityLimit !== undefined && Number.isFinite(desc.velocityLimit) && desc.velocityLimit > 0) {
    rodTreeReasons.push('RodTree fast path does not support finite joint velocityLimit');
  }
  if (opts.directClosure && closed) {
    rodTreeReasons.push('direct-closure solver excludes cable closures (use RodTree or ColoredSolver)');
  }
  if (Array.isArray(desc.closures)) {
    for (let i = 0; i < desc.closures.length; i++) {
      const cl = desc.closures[i];
      if (!cl.isCable && (cl.damping ?? 0) > 0 && !cl.lockRotation) {
        rodTreeReasons.push(`closures[${i}]: damped ball closures are not supported on RodTree`);
      }
    }
  }

  return {
    valid: errors.length === 0,
    errors,
    rodTreeEligible: errors.length === 0 && rodTreeReasons.length === 0,
    rodTreeReasons,
  };
}

// ---------------------------------------------------------------------------
// RodTree Compiler (`compileRodTree`)
// ---------------------------------------------------------------------------

function capsuleInertia(mass, radius, length) {
  // Solid cylinder approximation matching SceneDescription+Cables.swift
  const Izz = 0.5 * mass * radius * radius;
  const Ixx = (1 / 12) * mass * (3 * radius * radius + length * length);
  return [Ixx, Ixx, Izz];
}

/**
 * Compile cable descriptors (and optional explicit bodies/joints) into a
 * topologically ordered RodTree with active-subtree ranges and GPU static buffers
 * (`rodStatF`, `rodStatU`).
 *
 * Supports:
 * - High-level cable descriptors (`cables = [{ points, extensible, radius, density, ... }]`)
 * - Branched trees (cable descriptors with `parentBody` / `parentJoint` or explicit `bodies` & `joints`)
 * - Mixed `JOINT_CABLE` (3-DOF inextensible / 6-DOF extensible), `JT_REVOLUTE`, `JT_PRISMATIC`, `JT_BALL`, `JT_FIXED`, `JT_FREE`.
 */
export function compileRodTree(cables = [], bodies = [], joints = [], extra = {}) {
  const rawBodies = [];
  const rawJoints = [];
  const closures = [];
  const rodAnchors = Array.isArray(extra?.rodAnchors) ? extra.rodAnchors : [];
  const rodClamps = Array.isArray(extra?.rodClamps) ? extra.rodClamps : [];
  const anchorBySceneBody = new Map();
  for (const a of rodAnchors) {
    if (a && typeof a.body === 'number') anchorBySceneBody.set(a.body, a);
  }
  const clampBySceneBody = new Map();
  for (const c of rodClamps) {
    if (c && typeof c.body === 'number') clampBySceneBody.set(c.body, c);
  }

  // Normalize SceneBuilder / newton_export.py per-joint CableJointJson[] directly into
  // RodTree rawBodies & rawJoints, preserving exact global `sceneBody` indices, branching
  // topologies (e.g. Y-junction), and pinned/zero-mass anchors (e.g. plectoneme, Y-junction).
  if (Array.isArray(cables) && cables.length > 0 && cables[0] && cables[0].child !== undefined && !cables[0].points && !cables[0].segmentLengths) {
    const getBodyXf = (b) => {
      const q = bodies?.q?.[b];
      if (!q) return { p: [0, 0, 0], q: [0, 0, 0, 1] };
      return { p: [q[0], q[1], q[2]], q: quatNorm([q[3], q[4], q[5], q[6]]) };
    };
    const xformInv = (xf) => {
      const iq = quatConj(xf.q);
      return { p: quatRot(iq, v3Scale(xf.p, -1)), q: iq };
    };

    // Index scene joint X_p / X_c by (parent, child) and record FIXED-root joints when available.
    const sceneJointFrames = new Map();
    const fixedJointByChild = new Map();
    if (joints && Array.isArray(joints.parent) && Array.isArray(joints.child)) {
      for (let i = 0; i < joints.parent.length; i++) {
        const key = `${joints.parent[i]}:${joints.child[i]}`;
        const xp = joints.X_p?.[i];
        const xc = joints.X_c?.[i];
        const parsedXp = xp ? { p: [xp[0], xp[1], xp[2]], q: quatNorm([xp[3], xp[4], xp[5], xp[6]]) } : null;
        const parsedXc = xc ? { p: [xc[0], xc[1], xc[2]], q: quatNorm([xc[3], xc[4], xc[5], xc[6]]) } : null;
        if (parsedXp && parsedXc) {
          sceneJointFrames.set(key, { xp: parsedXp, xc: parsedXc });
        }
        if (Array.isArray(joints.type) && joints.type[i] === JT_FIXED) {
          fixedJointByChild.set(joints.child[i], {
            parent: joints.parent[i],
            xp: parsedXp,
            xc: parsedXc,
          });
        }
      }
    }

    // Collect all unique scene bodies referenced by cable edges.
    const sbToRb = new Map();
    const rbPinned = [];
    const ensureBody = (sb) => {
      if (sbToRb.has(sb)) return sbToRb.get(sb);
      const rb = rawBodies.length;
      sbToRb.set(sb, rb);
      const rawMass = bodies?.mass?.[sb] ?? 0.02;
      const isPinned = rawMass <= 0 || Boolean(bodies?.kinematic?.[sb]);
      rbPinned.push(isPinned);
      const rawI = bodies?.inertia?.[sb];
      let inertia = [1e-5, 1e-5, 1e-5];
      if (Array.isArray(rawI) && rawI.length === 9) {
        inertia = [Math.max(rawI[0], 1e-8), Math.max(rawI[4], 1e-8), Math.max(rawI[8], 1e-8)];
      } else if (Array.isArray(rawI) && rawI.length === 3) {
        inertia = [Math.max(rawI[0], 1e-8), Math.max(rawI[1], 1e-8), Math.max(rawI[2], 1e-8)];
      }
      const com = bodies?.com?.[sb] ? [...bodies.com[sb]] : [0, 0, 0];
      const xf = getBodyXf(sb);
      rawBodies.push({
        sceneBody: sb,
        mass: isPinned ? 0.02 : Math.max(rawMass, 1e-6),
        inertia: isPinned ? [1e-5, 1e-5, 1e-5] : inertia,
        com,
        radius: 0.01,
        segmentLength: 0.05,
        restFrame: xf.q,
      });
      return rb;
    };

    const parseXf = (arr) => {
      if (!arr || arr.length < 7) return null;
      return { p: [arr[0], arr[1], arr[2]], q: quatNorm([arr[3], arr[4], arr[5], arr[6]]) };
    };

    // Build undirected adjacency of cable edges and record world-anchored cable joints (parent < 0).
    const adj = new Map();
    const worldAnchors = new Map();
    const origChildSet = new Set();
    for (const cj of cables) {
      if (cj.child < 0) continue;
      if (cj.parent < 0) {
        const cRb = ensureBody(cj.child);
        const frames = sceneJointFrames.get(`-1:${cj.child}`);
        const xfC = getBodyXf(cj.child);
        const xp = parseXf(cj.X_p) ?? frames?.xp ?? xfC;
        const xc = parseXf(cj.X_c) ?? frames?.xc ?? { p: [0, 0, 0], q: [0, 0, 0, 1] };
        if (!worldAnchors.has(cRb)) worldAnchors.set(cRb, []);
        worldAnchors.get(cRb).push({ xp, xc, cj });
        continue;
      }
      const pRb = ensureBody(cj.parent);
      const cRb = ensureBody(cj.child);
      origChildSet.add(cRb);
      const frames = sceneJointFrames.get(`${cj.parent}:${cj.child}`);
      const xfP = getBodyXf(cj.parent);
      const xfC = getBodyXf(cj.child);
      const midWorld = v3Scale(v3Add(xfP.p, xfC.p), 0.5);
      const xp = parseXf(cj.X_p) ?? frames?.xp ?? { p: xformInvPoint(xfP, midWorld), q: [0, 0, 0, 1] };
      const xc = parseXf(cj.X_c) ?? frames?.xc ?? { p: xformInvPoint(xfC, midWorld), q: [0, 0, 0, 1] };
      const edge = { pRb, cRb, xp, xc, cj };
      if (!adj.has(pRb)) adj.set(pRb, []);
      if (!adj.has(cRb)) adj.set(cRb, []);
      adj.get(pRb).push(edge);
      adj.get(cRb).push(edge);
    }

    // Orient each connected component from a rodAnchor, world-anchored, or pinned body (if any), else an original root.
    const visitedBody = new Uint8Array(rawBodies.length);
    let compArtIdx = 0;
    for (let startRb = 0; startRb < rawBodies.length; startRb++) {
      if (visitedBody[startRb]) continue;
      // Gather component nodes
      const comp = [];
      const qComp = [startRb];
      visitedBody[startRb] = 1;
      while (qComp.length > 0) {
        const u = qComp.shift();
        comp.push(u);
        for (const e of adj.get(u) ?? []) {
          const v = e.pRb === u ? e.cRb : e.pRb;
          if (!visitedBody[v]) { visitedBody[v] = 1; qComp.push(v); }
        }
      }
      // Count world anchors in this connected component; RodTree supports at most 1 world anchor per tree.
      let compWorldAnchorCount = 0;
      for (const rb of comp) compWorldAnchorCount += (worldAnchors.get(rb)?.length ?? 0);
      if (compWorldAnchorCount > 1) {
        throw new Error(
          `compileRodTree: cable component has ${compWorldAnchorCount} world anchors; ` +
          `at most one world anchor per connected cable component is supported (multiple world anchors form a closed loop)`,
        );
      }

      // Compute physical segment mass & inertia from non-pinned bodies in this component
      // so pinned/clamped bodies stay well-conditioned in ABA (never 1e6).
      let massSum = 0;
      let ixSum = 0;
      let iySum = 0;
      let izSum = 0;
      let dynCount = 0;
      for (const rb of comp) {
        if (!rbPinned[rb] && rawBodies[rb].mass > 0 && rawBodies[rb].mass < 1e5) {
          massSum += rawBodies[rb].mass;
          ixSum += rawBodies[rb].inertia[0];
          iySum += rawBodies[rb].inertia[1];
          izSum += rawBodies[rb].inertia[2];
          dynCount++;
        }
      }
      const avgMass = dynCount > 0 ? massSum / dynCount : 0.02;
      const avgInertia = dynCount > 0 ? [ixSum / dynCount, iySum / dynCount, izSum / dynCount] : [1e-5, 1e-5, 1e-5];
      for (const rb of comp) {
        if (rbPinned[rb] || rawBodies[rb].mass >= 1e5 || rawBodies[rb].mass <= 0) {
          rawBodies[rb].mass = avgMass;
          rawBodies[rb].inertia = [...avgInertia];
        }
      }

      // Pick primary root: prefer rodAnchors, else FIXED root joint, else world-anchored, else pinned (not in rodClamps if another pinned exists), else original root.
      const compSbSet = new Set(comp.map((rb) => rawBodies[rb].sceneBody));
      const isFixedRoot = (rb) => {
        const fj = fixedJointByChild.get(rawBodies[rb].sceneBody);
        return Boolean(fj && (fj.parent < 0 || !compSbSet.has(fj.parent)));
      };
      let rootRb = comp.find((rb) => anchorBySceneBody.has(rawBodies[rb].sceneBody));
      if (rootRb === undefined) rootRb = comp.find((rb) => isFixedRoot(rb));
      if (rootRb === undefined) rootRb = comp.find((rb) => worldAnchors.has(rb));
      if (rootRb === undefined) rootRb = comp.find((rb) => rbPinned[rb] && !clampBySceneBody.has(rawBodies[rb].sceneBody));
      if (rootRb === undefined) rootRb = comp.find((rb) => rbPinned[rb]);
      if (rootRb === undefined) rootRb = comp.find((rb) => !origChildSet.has(rb)) ?? comp[0];

      const rootSb = rawBodies[rootRb].sceneBody;
      const rootXf = getBodyXf(rootSb);
      const anchorEntry = anchorBySceneBody.get(rootSb);
      const fixedRootEntry = isFixedRoot(rootRb) ? fixedJointByChild.get(rootSb) : null;
      const rootHasClamp = clampBySceneBody.has(rootSb);
      let rootIsFixed = false;

      if (anchorEntry && typeof anchorEntry.anchor_body === 'number' && anchorEntry.anchor_body >= 0) {
        const anchorSb = anchorEntry.anchor_body;
        const anchorXf = getBodyXf(anchorSb);
        const relXf = xformMul(xformInv(anchorXf), rootXf);
        const pos = anchorEntry.offset
          ? [anchorEntry.offset[0], anchorEntry.offset[1], anchorEntry.offset[2]]
          : (anchorEntry.pos ? [anchorEntry.pos[0], anchorEntry.pos[1], anchorEntry.pos[2]] : relXf.p);
        const quat = anchorEntry.quat ? quatNorm(anchorEntry.quat) : relXf.q;
        const xp = { p: pos, q: quat };
        const twistSign = anchorEntry.twist_sign ?? 0;
        rootIsFixed = true;
        rawJoints.push({
          type: JT_FIXED,
          extensible: false,
          parentBody: -1,
          childBody: rootRb,
          dofCount: 0,
          coordCount: 0,
          xp,
          xc: { p: [0, 0, 0], q: [0, 0, 0, 1] },
          axis: [0, 0, 1],
          keLin: [0, 0, 0], kdLin: [0, 0, 0],
          keAng: [0, 0, 0], kdAng: [0, 0, 0],
          restRotation: [0, 0, 0, 1],
          dahlEpsMax: 0, dahlTau: 0,
          armature: [],
          segmentLength: 0.05,
          initQ: null, initQd: null,
          rootAnchor: { anchorSceneBody: anchorSb, pos: xp.p, quat: xp.q, twistSign, flags: 1 },
        });
      } else if (worldAnchors.has(rootRb)) {
        const wa = worldAnchors.get(rootRb)[0];
        const cj = wa.cj;
        const extensible = Boolean(cj.extensible);
        const dofCount = extensible ? 6 : 3;
        const coordCount = extensible ? 7 : 4;
        const ks = cj.stretch_stiffness ?? 1e4;
        const kdS = cj.stretch_damping ?? 0;
        const kShear = cj.shear_stiffness ?? ks;
        const kdShear = cj.shear_damping ?? kdS;
        const kb = cj.bend_stiffness ?? 1;
        const kdB = cj.bend_damping ?? 0.05;
        const kt = cj.twist_stiffness ?? kb;
        const kdT = cj.twist_damping ?? kdB;
        const xwcj = xformMul(rootXf, wa.xc);
        const xRel = xformMul(xformInv(wa.xp), xwcj);
        const restQ = cj.rest_q;
        const restRot = cj.rest_rotation
          ? quatNorm(cj.rest_rotation)
          : (restQ && restQ.length >= 4 ? quatNorm(restQ.slice(restQ.length - 4)) : xRel.q);
        const twistSign = anchorEntry?.twist_sign ?? 0;
        rawJoints.push({
          type: JOINT_CABLE,
          extensible,
          parentBody: -1,
          childBody: rootRb,
          dofCount,
          coordCount,
          xp: wa.xp,
          xc: wa.xc,
          axis: [0, 0, 1],
          keLin: extensible ? [kShear, kShear, ks] : [0, 0, 0],
          kdLin: extensible ? [kdShear, kdShear, kdS] : [0, 0, 0],
          keAng: [kb, kb, kt],
          kdAng: [kdB, kdB, kdT],
          restRotation: restRot,
          dahlEpsMax: cj.dahl_eps_max ?? 0,
          dahlTau: cj.dahl_tau ?? 0,
          armature: new Array(dofCount).fill(0),
          segmentLength: cj.rest_length ?? 0.05,
          initQ: extensible ? [...xRel.p, ...xRel.q] : [...xRel.q],
          initQd: null,
          rootAnchor: { anchorSceneBody: -1, pos: wa.xp.p, quat: wa.xp.q, twistSign, flags: twistSign !== 0 ? 2 : 0 },
        });
      } else if (anchorEntry) {
        const pos = anchorEntry.pos
          ? [anchorEntry.pos[0], anchorEntry.pos[1], anchorEntry.pos[2]]
          : (anchorEntry.offset ? [anchorEntry.offset[0], anchorEntry.offset[1], anchorEntry.offset[2]] : rootXf.p);
        const quat = anchorEntry.quat ? quatNorm(anchorEntry.quat) : rootXf.q;
        const xp = { p: pos, q: quat };
        const twistSign = anchorEntry.twist_sign ?? 0;
        rootIsFixed = true;
        rawJoints.push({
          type: JT_FIXED,
          extensible: false,
          parentBody: -1,
          childBody: rootRb,
          dofCount: 0,
          coordCount: 0,
          xp,
          xc: { p: [0, 0, 0], q: [0, 0, 0, 1] },
          axis: [0, 0, 1],
          keLin: [0, 0, 0], kdLin: [0, 0, 0],
          keAng: [0, 0, 0], kdAng: [0, 0, 0],
          restRotation: [0, 0, 0, 1],
          dahlEpsMax: 0, dahlTau: 0,
          armature: [],
          segmentLength: 0.05,
          initQ: null, initQd: null,
          rootAnchor: { anchorSceneBody: -1, pos: xp.p, quat: xp.q, twistSign, flags: twistSign !== 0 ? 2 : 0 },
        });
      } else if (fixedRootEntry) {
        const anchorSb = typeof fixedRootEntry.parent === 'number' && fixedRootEntry.parent >= 0 ? fixedRootEntry.parent : -1;
        const xc = fixedRootEntry.xc ?? { p: [0, 0, 0], q: [0, 0, 0, 1] };
        let xp = fixedRootEntry.xp;
        if (!xp) {
          if (anchorSb >= 0) {
            xp = xformMul(xformInv(getBodyXf(anchorSb)), xformMul(rootXf, xc));
          } else {
            xp = xformMul(rootXf, xc);
          }
        }
        rootIsFixed = true;
        rawJoints.push({
          type: JT_FIXED,
          extensible: false,
          parentBody: -1,
          childBody: rootRb,
          dofCount: 0,
          coordCount: 0,
          xp,
          xc,
          axis: [0, 0, 1],
          keLin: [0, 0, 0], kdLin: [0, 0, 0],
          keAng: [0, 0, 0], kdAng: [0, 0, 0],
          restRotation: [0, 0, 0, 1],
          dahlEpsMax: 0, dahlTau: 0,
          armature: [],
          segmentLength: 0.05,
          initQ: null, initQd: null,
          rootAnchor: { anchorSceneBody: anchorSb, pos: xp.p, quat: xp.q, twistSign: 0, flags: anchorSb >= 0 ? 1 : 0 },
        });
      } else if (rbPinned[rootRb] && !rootHasClamp) {
        rootIsFixed = true;
        rawJoints.push({
          type: JT_FIXED,
          extensible: false,
          parentBody: -1,
          childBody: rootRb,
          dofCount: 0,
          coordCount: 0,
          xp: rootXf,
          xc: { p: [0, 0, 0], q: [0, 0, 0, 1] },
          axis: [0, 0, 1],
          keLin: [0, 0, 0], kdLin: [0, 0, 0],
          keAng: [0, 0, 0], kdAng: [0, 0, 0],
          restRotation: [0, 0, 0, 1],
          dahlEpsMax: 0, dahlTau: 0,
          armature: [],
          segmentLength: 0.05,
          initQ: null, initQd: null,
          rootAnchor: { anchorSceneBody: -1, pos: rootXf.p, quat: rootXf.q, twistSign: 0, flags: 0 },
        });
      } else {
        rawJoints.push({
          type: JT_FREE,
          extensible: true,
          parentBody: -1,
          childBody: rootRb,
          dofCount: 6,
          coordCount: 7,
          xp: { p: [0, 0, 0], q: [0, 0, 0, 1] },
          xc: { p: [0, 0, 0], q: [0, 0, 0, 1] },
          axis: [0, 0, 1],
          keLin: [0, 0, 0], kdLin: [0, 0, 0],
          keAng: [0, 0, 0], kdAng: [0, 0, 0],
          restRotation: [0, 0, 0, 1],
          dahlEpsMax: 0, dahlTau: 0,
          armature: [0, 0, 0, 0, 0, 0],
          segmentLength: 0.05,
          initQ: [...rootXf.p, ...rootXf.q],
          initQd: null,
          rootAnchor: { anchorSceneBody: -1, pos: [0, 0, 0], quat: [0, 0, 0, 1], twistSign: 0, flags: 0 },
        });
      }

      // Create 6-DOF weld or 3-DOF swivel clamp closures for any non-root pinned body or body listed in rodClamps.
      for (const rb of comp) {
        const sb = rawBodies[rb].sceneBody;
        const clamp = clampBySceneBody.get(sb);
        const needClamp = (rb !== rootRb && rbPinned[rb]) || (Boolean(clamp) && !(rb === rootRb && rootIsFixed));
        if (!needClamp) continue;
        const xf = getBodyXf(sb);
        const comW = v3Add(xf.p, quatRot(xf.q, rawBodies[rb].com));
        const anchorSceneBody =
          typeof clamp?.anchor_body === 'number' && clamp.anchor_body >= 0 ? clamp.anchor_body : -1;
        const lockRotation = clamp?.lock_rotation !== false;
        let targetPos;
        let targetQuat;
        if (anchorSceneBody >= 0) {
          if (clamp?.offset) {
            targetPos = [clamp.offset[0], clamp.offset[1], clamp.offset[2]];
          } else {
            const axf = getBodyXf(anchorSceneBody);
            targetPos = quatRot(quatConj(axf.q), v3Sub(comW, axf.p));
          }
          targetQuat = clamp?.quat ? quatNorm(clamp.quat) : [0, 0, 0, 1];
        } else {
          targetPos = clamp?.pos ? [clamp.pos[0], clamp.pos[1], clamp.pos[2]] : comW;
          targetQuat = clamp?.quat ? quatNorm(clamp.quat) : xf.q;
        }
        const compliance = clamp?.compliance ?? 1e-6;
        const twistAxis = clamp?.twist_axis ? v3Norm(clamp.twist_axis) : quatRot(targetQuat, [0, 0, 1]);
        const twistSign = clamp?.twist_sign ?? 0;
        closures.push({
          type: 'world_clamp',
          artIdx: compArtIdx,
          bodyA: -1,
          bodyB: rb,
          anchorSceneBody,
          lockRotation,
          targetPos,
          targetQuat,
          compliance,
          twistAxis,
          twistSign,
        });
      }
      compArtIdx++;

      // BFS tree from rootRb
      const inTree = new Set([rootRb]);
      const queue = [rootRb];
      while (queue.length > 0) {
        const u = queue.shift();
        for (const e of adj.get(u) ?? []) {
          const forward = e.pRb === u;
          const v = forward ? e.cRb : e.pRb;
          if (inTree.has(v)) continue;
          inTree.add(v);
          queue.push(v);

          const xp = forward ? e.xp : e.xc;
          const xc = forward ? e.xc : e.xp;
          const xfU = getBodyXf(rawBodies[u].sceneBody);
          const xfV = getBodyXf(rawBodies[v].sceneBody);
          const xwpj = xformMul(xfU, xp);
          const xwcj = xformMul(xfV, xc);
          const xRel = xformMul(xformInv(xwpj), xwcj);

          const cj = e.cj;
          const extensible = Boolean(cj.extensible);
          const dofCount = extensible ? 6 : 3;
          const coordCount = extensible ? 7 : 4;
          const ks = cj.stretch_stiffness ?? 1e4;
          const kdS = cj.stretch_damping ?? 0;
          const kShear = cj.shear_stiffness ?? ks;
          const kdShear = cj.shear_damping ?? kdS;
          const kb = cj.bend_stiffness ?? 1;
          const kdB = cj.bend_damping ?? 0.05;
          const kt = cj.twist_stiffness ?? kb;
          const kdT = cj.twist_damping ?? kdB;
          const restQ = cj.rest_q;
          const restRot = cj.rest_rotation
            ? quatNorm(cj.rest_rotation)
            : (restQ && restQ.length >= 4 ? quatNorm(restQ.slice(restQ.length - 4)) : xRel.q);

          rawJoints.push({
            type: JOINT_CABLE,
            extensible,
            parentBody: u,
            childBody: v,
            dofCount,
            coordCount,
            xp,
            xc,
            axis: [0, 0, 1],
            keLin: extensible ? [kShear, kShear, ks] : [0, 0, 0],
            kdLin: extensible ? [kdShear, kdShear, kdS] : [0, 0, 0],
            keAng: [kb, kb, kt],
            kdAng: [kdB, kdB, kdT],
            restRotation: restRot,
            dahlEpsMax: cj.dahl_eps_max ?? 0,
            dahlTau: cj.dahl_tau ?? 0,
            armature: new Array(dofCount).fill(0),
            segmentLength: cj.rest_length ?? 0.05,
            initQ: extensible ? [...xRel.p, ...xRel.q] : [...xRel.q],
            initQd: null,
          });
        }
      }
    }

    cables = [];
    bodies = [];
    joints = [];
  }

  // Copy explicit bodies & joints first (if provided)
  for (let i = 0; i < bodies.length; i++) {
    const b = bodies[i];
    rawBodies.push({
      mass: b.mass ?? 0.1,
      inertia: b.inertia ? [...b.inertia] : [1e-4, 1e-4, 1e-4],
      com: b.com ? [...b.com] : [0, 0, 0],
      radius: b.radius ?? 0.01,
      segmentLength: b.segmentLength ?? 0.1,
      restFrame: b.restFrame ? quatNorm(b.restFrame) : [0, 0, 0, 1],
    });
  }
  for (let i = 0; i < joints.length; i++) {
    const j = joints[i];
    const type = j.type ?? JOINT_CABLE;
    const extensible = j.extensible !== undefined ? Boolean(j.extensible) : (j.dofCount === 6 || type === JT_FREE);
    const dofCount = j.dofCount ?? (
      type === JOINT_CABLE ? (extensible ? 6 : 3) :
      type === JT_FREE ? 6 :
      type === JT_BALL ? 3 :
      (type === JT_REVOLUTE || type === JT_PRISMATIC) ? 1 : 0
    );
    const coordCount = j.coordCount ?? (
      type === JOINT_CABLE ? (extensible ? 7 : 4) :
      type === JT_FREE ? 7 :
      type === JT_BALL ? 4 :
      (type === JT_REVOLUTE || type === JT_PRISMATIC) ? 1 : 0
    );
    rawJoints.push({
      type,
      extensible,
      parentBody: j.parent ?? j.parentBody ?? -1,
      childBody: j.child ?? j.childBody,
      dofCount,
      coordCount,
      xp: { p: j.xp?.p ? [...j.xp.p] : [0, 0, 0], q: j.xp?.q ? quatNorm(j.xp.q) : [0, 0, 0, 1] },
      xc: { p: j.xc?.p ? [...j.xc.p] : [0, 0, 0], q: j.xc?.q ? quatNorm(j.xc.q) : [0, 0, 0, 1] },
      axis: j.axis ? v3Norm(j.axis) : [0, 0, 1],
      keLin: j.keLin ? [...j.keLin] : [0, 0, 0],
      kdLin: j.kdLin ? [...j.kdLin] : [0, 0, 0],
      keAng: j.keAng ? [...j.keAng] : [0, 0, 0],
      kdAng: j.kdAng ? [...j.kdAng] : [0, 0, 0],
      restRotation: j.restRotation ? quatNorm(j.restRotation) : [0, 0, 0, 1],
      dahlEpsMax: j.dahlEpsMax ?? 0,
      dahlTau: j.dahlTau ?? 0,
      armature: j.armature ? [...j.armature] : new Array(dofCount).fill(0),
      segmentLength: j.segmentLength ?? 0,
      initQ: j.initQ ? [...j.initQ] : null,
      initQd: j.initQd ? [...j.initQd] : null,
    });
  }

  // Expand high-level cable descriptors into bodies and joints
  for (let cIdx = 0; cIdx < cables.length; cIdx++) {
    const desc = cables[cIdx];
    const check = validateCableDescriptor(desc);
    if (!check.valid) {
      throw new Error(`Invalid cable descriptor [${cIdx}]: ${check.errors.join('; ')}`);
    }

    const extensible = desc.extensible !== false;
    const closed = Boolean(desc.closed);
    const pinnedRoot = desc.pinnedRoot !== false;
    const radius = desc.radius ?? 0.01;
    const density = desc.density ?? 1200;

    // Build polyline points if only segmentLengths were provided
    let points = desc.points;
    if (!points) {
      const origin = desc.origin ?? [0, 0, 0];
      const dir = v3Norm(desc.direction ?? [1, 0, 0]);
      points = [origin];
      let cur = [...origin];
      for (const L of desc.segmentLengths) {
        cur = v3Add(cur, v3Scale(dir, L));
        points.push(cur);
      }
    }

    const segCount = closed ? points.length : points.length - 1;
    const frames = parallelTransportFrames(points, closed);
    const segLengths = [];
    for (let i = 0; i < segCount; i++) {
      segLengths.push(v3Len(v3Sub(points[(i + 1) % points.length], points[i])));
    }

    // Constitutive rigidities / stiffnesses
    const mat = desc.material;
    const bendRig = mat?.bendRigidity ?? null;
    const twistRig = mat?.twistRigidity ?? bendRig;
    const stretchRig = mat?.stretchRigidity ?? null;
    const shearRig = mat?.shearRigidity ?? stretchRig;
    const bendDampRig = mat?.bendDamping ?? null;
    const twistDampRig = mat?.twistDamping ?? bendDampRig;
    const stretchDampRig = mat?.stretchDamping ?? null;
    const shearDampRig = mat?.shearDamping ?? stretchDampRig;

    const dahlEpsMax = desc.dahlEpsMax ?? mat?.dahlEpsMax ?? 0;
    const dahlTau = desc.dahlTau ?? mat?.dahlTau ?? 0;

    const firstBodyIdx = rawBodies.length;
    for (let i = 0; i < segCount; i++) {
      const L = segLengths[i];
      const mass = desc.massPerSegment ?? (density * Math.PI * radius * radius * L);
      const inertia = capsuleInertia(mass, radius, L);
      rawBodies.push({
        mass,
        inertia,
        com: [0, 0, 0], // Body origin placed at segment midpoint (COM)
        radius,
        segmentLength: L,
        restFrame: frames[i],
      });
    }

    // Create tree joints for each segment
    for (let i = 0; i < segCount; i++) {
      const L = segLengths[i];
      const childBody = firstBodyIdx + i;
      const isRoot = i === 0;
      const parentBody = isRoot ? (desc.parentBody ?? -1) : (firstBodyIdx + i - 1);

      const lDual = isRoot ? L : 0.5 * (segLengths[i - 1] + L);

      const keBend = desc.bendStiffness ?? (bendRig != null ? bendRig / lDual : 1.0);
      const keTwist = desc.twistStiffness ?? (twistRig != null ? twistRig / lDual : keBend);
      const keStretch = desc.stretchStiffness ?? (stretchRig != null ? stretchRig / lDual : 1000.0);
      const keShear = desc.shearStiffness ?? (shearRig != null ? shearRig / lDual : keStretch);

      const kdBend = desc.bendDamping ?? (bendDampRig != null ? bendDampRig / lDual : 0.05);
      const kdTwist = desc.twistDamping ?? (twistDampRig != null ? twistDampRig / lDual : kdBend);
      const kdStretch = desc.stretchDamping ?? (stretchDampRig != null ? stretchDampRig / lDual : 1.0);
      const kdShear = desc.shearDamping ?? (shearDampRig != null ? shearDampRig / lDual : kdStretch);

      // Joint frames: body origin at midpoint of segment, local +Z along tangent.
      // Parent anchor is at +L_prev/2 along parent +Z (or points[0] in world / parent frame for root).
      // Child anchor is at -L/2 along child +Z.
      let xp, xc;
      if (isRoot) {
        if (parentBody >= 0) {
          const pOff = desc.parentAnchor ?? [0, 0, rawBodies[parentBody].segmentLength * 0.5];
          const pRot = desc.parentFrameRot
            ? quatNorm(desc.parentFrameRot)
            : quatNorm(quatMul(quatConj(rawBodies[parentBody].restFrame), frames[0]));
          xp = { p: [...pOff], q: pRot };
        } else {
          xp = { p: [...points[0]], q: frames[0] };
        }
        xc = { p: [0, 0, -0.5 * L], q: [0, 0, 0, 1] };
      } else {
        const Lprev = segLengths[i - 1];
        const relRest = quatNorm(quatMul(quatConj(frames[i - 1]), frames[i]));
        xp = { p: [0, 0, 0.5 * Lprev], q: relRest };
        xc = { p: [0, 0, -0.5 * L], q: [0, 0, 0, 1] };
      }

      // Root joint type: pinnedRoot -> JOINT_CABLE (or JT_FIXED if rootFixed), unpinned -> JT_FREE
      let type = JOINT_CABLE;
      let jExt = extensible;
      if (isRoot && desc.rootFixed) {
        type = JT_FIXED;
        jExt = false;
      } else if (isRoot && !pinnedRoot) {
        type = JT_FREE;
        jExt = true;
      }

      const dofCount = type === JT_FIXED ? 0 : (type === JT_FREE || jExt ? 6 : 3);
      const coordCount = type === JT_FIXED ? 0 : (type === JT_FREE || jExt ? 7 : 4);

      const restRot = desc.restRotations?.[i] ? quatNorm(desc.restRotations[i]) : [0, 0, 0, 1];
      const initQ = desc.initialPositions?.[i] ? [...desc.initialPositions[i]] : null;

      rawJoints.push({
        type,
        extensible: jExt,
        parentBody,
        childBody,
        dofCount,
        coordCount,
        xp,
        xc,
        axis: [0, 0, 1],
        keLin: type === JOINT_CABLE && jExt ? [keShear, keShear, keStretch] : [0, 0, 0],
        kdLin: type === JOINT_CABLE && jExt ? [kdShear, kdShear, kdStretch] : [0, 0, 0],
        keAng: type === JOINT_CABLE ? [keBend, keBend, keTwist] : [0, 0, 0],
        kdAng: type === JOINT_CABLE ? [kdBend, kdBend, kdTwist] : [0, 0, 0],
        restRotation: restRot,
        dahlEpsMax,
        dahlTau,
        armature: new Array(dofCount).fill(desc.armature ?? 0),
        segmentLength: L,
        initQ,
        initQd: null,
      });
    }

    // Loop closure for closed ring cables
    if (closed && segCount >= 3) {
      const Llast = segLengths[segCount - 1];
      const Lfirst = segLengths[0];
      const lDual = 0.5 * (Llast + Lfirst);
      const keBend = desc.bendStiffness ?? (bendRig != null ? bendRig / lDual : 1.0);
      const keTwist = desc.twistStiffness ?? (twistRig != null ? twistRig / lDual : keBend);
      const keStretch = desc.stretchStiffness ?? (stretchRig != null ? stretchRig / lDual : 1000.0);
      const keShear = desc.shearStiffness ?? (shearRig != null ? shearRig / lDual : keStretch);
      const kdBend = desc.bendDamping ?? (bendDampRig != null ? bendDampRig / lDual : 0.05);
      const kdTwist = desc.twistDamping ?? (twistDampRig != null ? twistDampRig / lDual : kdBend);
      const kdStretch = desc.stretchDamping ?? (stretchDampRig != null ? stretchDampRig / lDual : 1.0);
      const kdShear = desc.shearDamping ?? (shearDampRig != null ? shearDampRig / lDual : kdStretch);
      closures.push({
        bodyA: firstBodyIdx + segCount - 1,
        bodyB: firstBodyIdx,
        rA: [0, 0, 0.5 * Llast],
        rB: [0, 0, -0.5 * Lfirst],
        parentRot: quatNorm(quatMul(quatConj(frames[segCount - 1]), frames[0])),
        childRot: [0, 0, 0, 1],
        restRotation: [0, 0, 0, 1],
        keLin: [keShear, keShear, keStretch],
        kdLin: [kdShear, kdShear, kdStretch],
        keAng: [keBend, keBend, keTwist],
        kdAng: [kdBend, kdBend, kdTwist],
        dahlEpsMax,
        dahlTau,
        isCable: true,
      });
    }
  }

  // Topological DFS preorder sort so every subtree is a contiguous range [subtreeStart[j], subtreeEnd[j]]
  const bodyCount = rawBodies.length;
  const rawJointCount = rawJoints.length;
  const childrenByBody = new Map();
  const rootJointIndices = [];

  for (let j = 0; j < rawJointCount; j++) {
    const pb = rawJoints[j].parentBody;
    if (pb < 0) {
      rootJointIndices.push(j);
    } else {
      if (!childrenByBody.has(pb)) childrenByBody.set(pb, []);
      childrenByBody.get(pb).push(j);
    }
  }

  const orderedJoints = [];
  const artJointStart = [];
  const artJointEnd = [];
  const subtreeStart = new Int32Array(rawJointCount);
  const subtreeEnd = new Int32Array(rawJointCount);
  const parentJoint = new Int32Array(rawJointCount).fill(-1);
  const visited = new Uint8Array(rawJointCount);

  function dfs(rawIdx, pJointNewIdx) {
    if (visited[rawIdx]) throw new Error(`cycle detected in RodTree at joint ${rawIdx}`);
    visited[rawIdx] = 1;
    const newIdx = orderedJoints.length;
    orderedJoints.push(rawJoints[rawIdx]);
    parentJoint[newIdx] = pJointNewIdx;
    subtreeStart[newIdx] = newIdx;
    const childBody = rawJoints[rawIdx].childBody;
    const kids = childrenByBody.get(childBody) ?? [];
    for (const k of kids) {
      dfs(k, newIdx);
    }
    subtreeEnd[newIdx] = orderedJoints.length - 1;
  }

  for (const rIdx of rootJointIndices) {
    const start = orderedJoints.length;
    dfs(rIdx, -1);
    artJointStart.push(start);
    artJointEnd.push(orderedJoints.length);
  }

  if (orderedJoints.length !== rawJointCount) {
    throw new Error('disconnected or cyclic joint graph in compileRodTree');
  }

  const jointCount = orderedJoints.length;
  const articulationCount = artJointStart.length;

  // Allocate typed topology & parameter arrays
  const parentBody = new Int32Array(jointCount);
  const childBody = new Int32Array(jointCount);
  const bodyJoint = new Int32Array(bodyCount).fill(-1);
  const jointType = new Uint32Array(jointCount);
  const jointExtensible = new Uint8Array(jointCount);
  const jointDofStart = new Int32Array(jointCount + 1);
  const jointDofCount = new Int32Array(jointCount);
  const jointCoordStart = new Int32Array(jointCount + 1);
  const jointCoordCount = new Int32Array(jointCount);
  const jointArticulation = new Int32Array(jointCount);

  const segmentLengths = new Float32Array(jointCount);
  const restFrames = new Float32Array(bodyCount * 4);
  const restRotations = new Float32Array(jointCount * 4);
  const xpArr = new Float32Array(jointCount * 7);
  const xcArr = new Float32Array(jointCount * 7);
  const jointAxis = new Float32Array(jointCount * 3);
  const keLin = new Float32Array(jointCount * 3);
  const kdLin = new Float32Array(jointCount * 3);
  const keAng = new Float32Array(jointCount * 3);
  const kdAng = new Float32Array(jointCount * 3);
  const dahlParams = new Float32Array(jointCount * 2);

  let dofCursor = 0;
  let coordCursor = 0;
  for (let j = 0; j < jointCount; j++) {
    const rj = orderedJoints[j];
    parentBody[j] = rj.parentBody;
    childBody[j] = rj.childBody;
    bodyJoint[rj.childBody] = j;
    jointType[j] = rj.type;
    jointExtensible[j] = rj.extensible ? 1 : 0;
    jointDofStart[j] = dofCursor;
    jointDofCount[j] = rj.dofCount;
    dofCursor += rj.dofCount;
    jointCoordStart[j] = coordCursor;
    jointCoordCount[j] = rj.coordCount;
    coordCursor += rj.coordCount;
    segmentLengths[j] = rj.segmentLength;

    restRotations.set(rj.restRotation, j * 4);
    xpArr.set([...rj.xp.p, ...rj.xp.q], j * 7);
    xcArr.set([...rj.xc.p, ...rj.xc.q], j * 7);
    jointAxis.set(rj.axis, j * 3);
    keLin.set(rj.keLin, j * 3);
    kdLin.set(rj.kdLin, j * 3);
    keAng.set(rj.keAng, j * 3);
    kdAng.set(rj.kdAng, j * 3);
    dahlParams[j * 2 + 0] = rj.dahlEpsMax;
    dahlParams[j * 2 + 1] = rj.dahlTau;
  }
  jointDofStart[jointCount] = dofCursor;
  jointCoordStart[jointCount] = coordCursor;

  const dofCount = dofCursor;
  const coordCount = coordCursor;
  const armature = new Float32Array(dofCount);
  const defaultQ = new Float32Array(coordCount);
  const defaultQd = new Float32Array(dofCount);

  for (let j = 0; j < jointCount; j++) {
    const rj = orderedJoints[j];
    const ds = jointDofStart[j];
    const cs = jointCoordStart[j];
    for (let k = 0; k < rj.dofCount; k++) {
      armature[ds + k] = rj.armature[k] ?? 0;
      defaultQd[ds + k] = rj.initQd ? (rj.initQd[k] ?? 0) : 0;
    }
    if (rj.initQ && rj.initQ.length === rj.coordCount) {
      defaultQ.set(rj.initQ, cs);
    } else if (rj.coordCount === 4) {
      defaultQ.set([0, 0, 0, 1], cs);
    } else if (rj.coordCount === 7) {
      defaultQ.set([0, 0, 0, 0, 0, 0, 1], cs);
    }
  }

  const artDofStart = new Int32Array(articulationCount + 1);
  const artFlags = new Uint32Array(articulationCount);
  const bodyArt = new Int32Array(bodyCount).fill(-1);
  for (let a = 0; a < articulationCount; a++) {
    const j0 = artJointStart[a];
    const j1 = artJointEnd[a];
    artDofStart[a] = jointDofStart[j0];
    let hasInext = false;
    let hasExt = false;
    let allSpatial = true;
    let isChain = j1 > j0 && subtreeEnd[j0] === j1 - 1;
    for (let j = j0; j < j1; j++) {
      jointArticulation[j] = a;
      bodyArt[childBody[j]] = a;
      if (j > j0 && (parentBody[j] !== childBody[j - 1] || subtreeEnd[j] !== j1 - 1)) {
        isChain = false;
      }
      const jt = jointType[j];
      if (jt === JOINT_CABLE) {
        if (jointExtensible[j]) hasExt = true;
        else { hasInext = true; allSpatial = false; }
      } else if (jt !== JT_FIXED && jt !== JT_FREE) {
        allSpatial = false;
      }
    }
    let flags = 0;
    if (hasInext) flags |= CABLE_FLAG_INEXTENSIBLE;
    if (hasExt) flags |= CABLE_FLAG_EXTENSIBLE;
    if (closures.length > 0) flags |= CABLE_FLAG_CLOSED;
    if (isChain) flags |= CABLE_FLAG_CHAIN;
    if (hasExt && allSpatial) flags |= CABLE_FLAG_SPATIAL;
    artFlags[a] = flags;
  }
  artDofStart[articulationCount] = dofCount;

  // Ensure every closure's artIdx matches the final DFS-ordered articulation of bodyB.
  for (const clos of closures) {
    if (typeof clos.bodyB === 'number' && clos.bodyB >= 0 && clos.bodyB < bodyCount) {
      clos.artIdx = bodyArt[clos.bodyB];
    } else if (clos.artIdx === undefined) {
      clos.artIdx = 0;
    }
  }

  const bodyMass = new Float32Array(bodyCount);
  const bodyInertia = new Float32Array(bodyCount * 3);
  const bodyCom = new Float32Array(bodyCount * 3);
  const bodyRadius = new Float32Array(bodyCount);
  for (let b = 0; b < bodyCount; b++) {
    bodyMass[b] = rawBodies[b].mass;
    bodyInertia.set(rawBodies[b].inertia, b * 3);
    bodyCom.set(rawBodies[b].com, b * 3);
    bodyRadius[b] = rawBodies[b].radius;
    restFrames.set(rawBodies[b].restFrame, b * 4);
  }

  // Pack GPU static buffers: `rodStatF` (vec4f-aligned Float32Array) and `rodStatU` (Uint32Array)
  // Layout of rodStatF (in vec4f units):
  //   [RF_BODY .. + 2*bodyCount]:
  //     +0: (inertia.x, inertia.y, inertia.z, mass)
  //     +1: (com.x, com.y, com.z, radius)
  //   [RF_JOINT .. + 10*jointCount]:
  //     +0: (xp.p.xyz, segmentLength)
  //     +1: (xp.q.xyzw)
  //     +2: (xc.p.xyz, dahlEpsMax)
  //     +3: (xc.q.xyzw)
  //     +4: (axis.xyz, dahlTau)
  //     +5: (keLin.xyz, 0)
  //     +6: (kdLin.xyz, 0)
  //     +7: (keAng.xyz, 0)
  //     +8: (kdAng.xyz, 0)
  //     +9: (restRotation.xyzw)
  //   [RF_ARM .. + max(1, ceil(dofCount/4))]: armature per dof
  //   [RF_ANCHOR .. + max(articulationCount, 1)*2]:
  //     +0: (anchorPos.xyz, twistSign)
  //     +1: (anchorQuat.xyzw)
  //   [RF_CLOS .. + max(closures.length, 1)*3]:
  //     +0: (targetPos.xyz, compliance)
  //     +1: (targetQuat.xyzw)
  //     +2: (twistAxis.xyz, twistSign)
  const RF_BODY = 0;
  const RF_JOINT = RF_BODY + bodyCount * 2;
  const RF_ARM = RF_JOINT + jointCount * 10;
  const armVec4s = Math.max(1, Math.ceil(dofCount / 4));
  const RF_ANCHOR = RF_ARM + armVec4s;
  const anchorCount = Math.max(articulationCount, 1);
  const RF_CLOS = RF_ANCHOR + anchorCount * 2;
  const closSlots = Math.max(closures.length, 1);
  const rodStatF = new Float32Array((RF_CLOS + closSlots * 3) * 4);

  for (let b = 0; b < bodyCount; b++) {
    const o = (RF_BODY + b * 2) * 4;
    rodStatF[o + 0] = bodyInertia[b * 3 + 0];
    rodStatF[o + 1] = bodyInertia[b * 3 + 1];
    rodStatF[o + 2] = bodyInertia[b * 3 + 2];
    rodStatF[o + 3] = bodyMass[b];
    rodStatF[o + 4] = bodyCom[b * 3 + 0];
    rodStatF[o + 5] = bodyCom[b * 3 + 1];
    rodStatF[o + 6] = bodyCom[b * 3 + 2];
    rodStatF[o + 7] = bodyRadius[b];
  }
  for (let j = 0; j < jointCount; j++) {
    const o = (RF_JOINT + j * 10) * 4;
    rodStatF[o + 0] = xpArr[j * 7 + 0];
    rodStatF[o + 1] = xpArr[j * 7 + 1];
    rodStatF[o + 2] = xpArr[j * 7 + 2];
    rodStatF[o + 3] = segmentLengths[j];
    rodStatF[o + 4] = xpArr[j * 7 + 3];
    rodStatF[o + 5] = xpArr[j * 7 + 4];
    rodStatF[o + 6] = xpArr[j * 7 + 5];
    rodStatF[o + 7] = xpArr[j * 7 + 6];
    rodStatF[o + 8] = xcArr[j * 7 + 0];
    rodStatF[o + 9] = xcArr[j * 7 + 1];
    rodStatF[o + 10] = xcArr[j * 7 + 2];
    rodStatF[o + 11] = dahlParams[j * 2 + 0];
    rodStatF[o + 12] = xcArr[j * 7 + 3];
    rodStatF[o + 13] = xcArr[j * 7 + 4];
    rodStatF[o + 14] = xcArr[j * 7 + 5];
    rodStatF[o + 15] = xcArr[j * 7 + 6];
    rodStatF[o + 16] = jointAxis[j * 3 + 0];
    rodStatF[o + 17] = jointAxis[j * 3 + 1];
    rodStatF[o + 18] = jointAxis[j * 3 + 2];
    rodStatF[o + 19] = dahlParams[j * 2 + 1];
    rodStatF[o + 20] = keLin[j * 3 + 0];
    rodStatF[o + 21] = keLin[j * 3 + 1];
    rodStatF[o + 22] = keLin[j * 3 + 2];
    rodStatF[o + 23] = 0;
    rodStatF[o + 24] = kdLin[j * 3 + 0];
    rodStatF[o + 25] = kdLin[j * 3 + 1];
    rodStatF[o + 26] = kdLin[j * 3 + 2];
    rodStatF[o + 27] = 0;
    rodStatF[o + 28] = keAng[j * 3 + 0];
    rodStatF[o + 29] = keAng[j * 3 + 1];
    rodStatF[o + 30] = keAng[j * 3 + 2];
    rodStatF[o + 31] = 0;
    rodStatF[o + 32] = kdAng[j * 3 + 0];
    rodStatF[o + 33] = kdAng[j * 3 + 1];
    rodStatF[o + 34] = kdAng[j * 3 + 2];
    rodStatF[o + 35] = 0;
    rodStatF[o + 36] = restRotations[j * 4 + 0];
    rodStatF[o + 37] = restRotations[j * 4 + 1];
    rodStatF[o + 38] = restRotations[j * 4 + 2];
    rodStatF[o + 39] = restRotations[j * 4 + 3];
  }
  for (let d = 0; d < dofCount; d++) {
    rodStatF[RF_ARM * 4 + d] = armature[d];
  }
  if (articulationCount === 0) {
    rodStatF[(RF_ANCHOR + 1) * 4 + 3] = 1;
  } else {
    for (let a = 0; a < articulationCount; a++) {
      const rj0 = orderedJoints[artJointStart[a]];
      const ra = rj0?.rootAnchor;
      const pos = ra?.pos ?? rj0?.xp?.p ?? [0, 0, 0];
      const quat = ra?.quat ?? rj0?.xp?.q ?? [0, 0, 0, 1];
      const twistSign = ra?.twistSign ?? 0;
      const o = (RF_ANCHOR + a * 2) * 4;
      rodStatF[o + 0] = pos[0];
      rodStatF[o + 1] = pos[1];
      rodStatF[o + 2] = pos[2];
      rodStatF[o + 3] = twistSign;
      rodStatF[o + 4] = quat[0];
      rodStatF[o + 5] = quat[1];
      rodStatF[o + 6] = quat[2];
      rodStatF[o + 7] = quat[3];
    }
  }
  if (closures.length === 0) {
    rodStatF[(RF_CLOS + 1) * 4 + 3] = 1;
  } else {
    for (let c = 0; c < closures.length; c++) {
      const cl = closures[c];
      const o = (RF_CLOS + c * 3) * 4;
      if (cl.type === 'world_clamp') {
        const tp = cl.targetPos ?? [0, 0, 0];
        const tq = cl.targetQuat ?? [0, 0, 0, 1];
        const ax = cl.twistAxis ?? [0, 0, 1];
        rodStatF[o + 0] = tp[0];
        rodStatF[o + 1] = tp[1];
        rodStatF[o + 2] = tp[2];
        rodStatF[o + 3] = cl.compliance ?? 1e-6;
        rodStatF[o + 4] = tq[0];
        rodStatF[o + 5] = tq[1];
        rodStatF[o + 6] = tq[2];
        rodStatF[o + 7] = tq[3];
        rodStatF[o + 8] = ax[0];
        rodStatF[o + 9] = ax[1];
        rodStatF[o + 10] = ax[2];
        rodStatF[o + 11] = cl.twistSign ?? 0;
      } else {
        const rA = cl.rA ?? [0, 0, 0];
        const rq = cl.restRotation ?? [0, 0, 0, 1];
        const rB = cl.rB ?? [0, 0, 0];
        rodStatF[o + 0] = rA[0];
        rodStatF[o + 1] = rA[1];
        rodStatF[o + 2] = rA[2];
        rodStatF[o + 3] = cl.compliance ?? 1e-6;
        rodStatF[o + 4] = rq[0];
        rodStatF[o + 5] = rq[1];
        rodStatF[o + 6] = rq[2];
        rodStatF[o + 7] = rq[3];
        rodStatF[o + 8] = rB[0];
        rodStatF[o + 9] = rB[1];
        rodStatF[o + 10] = rB[2];
        rodStatF[o + 11] = 0;
      }
    }
  }

  // Build parallel chunk-scan plan for chain cables (1 thread/chunk -> fits <= 128 chunks in 1 solve WG, zero subgroups).
  const artChunkStart = new Uint32Array(Math.max(articulationCount, 1));
  const artChunkCount = new Uint32Array(Math.max(articulationCount, 1));
  const chunks = [];
  const chunkable = [];
  for (let a = 0; a < articulationCount; a++) {
    const j0 = artJointStart[a];
    const j1 = artJointEnd[a];
    const rj0 = orderedJoints[j0];
    const anchorSb = rj0?.rootAnchor && typeof rj0.rootAnchor.anchorSceneBody === 'number' ? rj0.rootAnchor.anchorSceneBody : -1;
    if ((artFlags[a] & CABLE_FLAG_CHAIN) !== 0 && (j1 - j0) >= 12 && (anchorSb < 0 || jointDofCount[j0] === 0)) {
      chunkable.push(a);
    }
  }
  const chunk2Lvl = 0;
  if (chunkable.length > 0 && chunkable.length <= 64) {
    // Optimal 1-thread-per-chunk count m ~ sqrt(2 * len) minimizes 4*(len/m) + 2*(m-1) critical-path matvecs.
    const maxPerArt = Math.min(20, Math.max(2, Math.floor(128 / chunkable.length)));
    for (const a of chunkable) {
      const j0 = artJointStart[a];
      const j1 = artJointEnd[a];
      const len = j1 - j0;
      const optM = Math.max(2, Math.round(Math.sqrt(2 * len)));
      const m = Math.min(maxPerArt, optM, Math.floor(len / 3), 128 - chunks.length);
      if (m < 2) continue;
      artChunkStart[a] = chunks.length;
      artChunkCount[a] = m;
      for (let k = 0; k < m; k++) {
        const jLo = j0 + Math.floor((k * len) / m);
        const jHi = j0 + Math.floor(((k + 1) * len) / m) - 1;
        chunks.push({ artIdx: a, jLo, jHi, localIdx: k, artChunks: m });
      }
    }
  }
  const chunkCount = chunks.length;
  const chunkSlots = Math.max(chunkCount, 1);

  // Layout of rodStatU (u32 array):
  //   Header (8 u32): [articulationCount, jointCount, bodyCount, dofCount, coordCount, closureCount, chunkCount, 0]
  //   RU_ART       (4 u32 per art): [jointStart, jointEnd, dofStart, flags]
  //   RU_JOINT     (8 u32 per joint): [type, parentJoint+1, parentBody+1, childBody, dofStart, dofCount, coordStart, subtreeEnd]
  //   RU_BJ        (bodyCount u32): bodyJoint[b] + 1
  //   RU_SB        (bodyCount u32): global sceneBody index for each rod body b
  //   RU_ANCHOR    (max(articulationCount, 1) * 2 u32): [anchorSceneBody + 1, flags]
  //   RU_CLOS      (max(closures.length, 1) * 4 u32): [artIdx, bodyB, kind, flags]
  //   RU_CHUNK_ART (max(articulationCount, 1) * 2 u32): [chunkStart, chunkCount]
  //   RU_CHUNK     (max(chunkCount, 1) * 4 u32): [artIdx, jLo, jHi, localIdx | (artChunks << 16)]
  const RU_ART = 8;
  const RU_JOINT = RU_ART + articulationCount * 4;
  const RU_BJ = RU_JOINT + jointCount * 8;
  const RU_SB = RU_BJ + bodyCount;
  const RU_ANCHOR = RU_SB + bodyCount;
  const RU_CLOS = RU_ANCHOR + anchorCount * 2;
  const RU_CHUNK_ART = RU_CLOS + closSlots * 4;
  const RU_CHUNK = RU_CHUNK_ART + anchorCount * 2;
  const rodStatU = new Uint32Array(Math.max(RU_CHUNK + chunkSlots * 4, 8));
  const sceneBody = new Int32Array(bodyCount);
  for (let b = 0; b < bodyCount; b++) {
    sceneBody[b] = rawBodies[b].sceneBody ?? b;
  }
  rodStatU[0] = articulationCount;
  rodStatU[1] = jointCount;
  rodStatU[2] = bodyCount;
  rodStatU[3] = dofCount;
  rodStatU[4] = coordCount;
  rodStatU[5] = closures.length;
  rodStatU[6] = chunkCount;
  for (let a = 0; a < articulationCount; a++) {
    const o = RU_ART + a * 4;
    rodStatU[o + 0] = artJointStart[a];
    rodStatU[o + 1] = artJointEnd[a];
    rodStatU[o + 2] = artDofStart[a];
    rodStatU[o + 3] = artFlags[a];
  }
  for (let j = 0; j < jointCount; j++) {
    const o = RU_JOINT + j * 8;
    rodStatU[o + 0] = jointType[j];
    rodStatU[o + 1] = parentJoint[j] + 1; // 0 = root
    rodStatU[o + 2] = parentBody[j] + 1;  // 0 = world
    rodStatU[o + 3] = childBody[j];
    rodStatU[o + 4] = jointDofStart[j];
    rodStatU[o + 5] = jointDofCount[j];
    rodStatU[o + 6] = jointCoordStart[j];
    rodStatU[o + 7] = subtreeEnd[j];
  }
  for (let b = 0; b < bodyCount; b++) {
    rodStatU[RU_BJ + b] = bodyJoint[b] + 1;
    rodStatU[RU_SB + b] = sceneBody[b];
  }
  for (let a = 0; a < articulationCount; a++) {
    const rj0 = orderedJoints[artJointStart[a]];
    const ra = rj0?.rootAnchor;
    const anchorSb = ra && typeof ra.anchorSceneBody === 'number' && ra.anchorSceneBody >= 0 ? ra.anchorSceneBody : -1;
    rodStatU[RU_ANCHOR + a * 2 + 0] = (anchorSb + 1) >>> 0;
    rodStatU[RU_ANCHOR + a * 2 + 1] = (ra?.flags ?? 0) >>> 0;
    rodStatU[RU_CHUNK_ART + a * 2 + 0] = artChunkStart[a] >>> 0;
    rodStatU[RU_CHUNK_ART + a * 2 + 1] = artChunkCount[a] >>> 0;
  }
  for (let c = 0; c < closures.length; c++) {
    const cl = closures[c];
    const o = RU_CLOS + c * 4;
    rodStatU[o + 0] = (cl.artIdx ?? 0) >>> 0;
    rodStatU[o + 1] = (cl.bodyB ?? 0) >>> 0;
    rodStatU[o + 2] = (cl.type === 'world_clamp' ? (cl.lockRotation === false ? 2 : 0) : 1) >>> 0;
    const anchorSb = typeof cl.anchorSceneBody === 'number' && cl.anchorSceneBody >= 0 ? cl.anchorSceneBody : -1;
    rodStatU[o + 3] = (anchorSb >= 0 ? anchorSb + 1 : (cl.flags ?? 0)) >>> 0;
  }
  for (let c = 0; c < chunkCount; c++) {
    const ch = chunks[c];
    const o = RU_CHUNK + c * 4;
    rodStatU[o + 0] = ch.artIdx >>> 0;
    rodStatU[o + 1] = ch.jLo >>> 0;
    rodStatU[o + 2] = ch.jHi >>> 0;
    rodStatU[o + 3] = ((ch.localIdx & 0xffff) | ((ch.artChunks & 0xffff) << 16)) >>> 0;
  }

  return {
    articulationCount,
    jointCount,
    bodyCount,
    dofCount,
    coordCount,
    chunkCount,
    chunk2Lvl,
    sceneBody,
    bodyArt,
    artJointStart: Int32Array.from(artJointStart),
    artJointEnd: Int32Array.from(artJointEnd),
    artDofStart,
    artFlags,
    parentJoint,
    parentBody,
    childBody,
    bodyJoint,
    jointArticulation,
    subtreeStart,
    subtreeEnd,
    jointType,
    jointExtensible,
    jointDofStart,
    jointDofCount,
    jointCoordStart,
    jointCoordCount,
    segmentLengths,
    restFrames,
    restRotations,
    xp: xpArr,
    xc: xcArr,
    jointAxis,
    keLin,
    kdLin,
    keAng,
    kdAng,
    dahlParams,
    armature,
    bodyMass,
    bodyInertia,
    bodyCom,
    bodyRadius,
    defaultQ,
    defaultQd,
    closures,
    rodStatF,
    rodStatU,
    layout: { RF_BODY, RF_JOINT, RF_ARM, RF_ANCHOR, RF_CLOS, RU_ART, RU_JOINT, RU_BJ, RU_SB, RU_ANCHOR, RU_CLOS, RU_CHUNK_ART, RU_CHUNK },
  };
}

/** Create a mutable simulation state for `stepRodTreeCPU`. */
export function createRodTreeState(tree) {
  const state = {
    q: new Float64Array(tree.defaultQ),
    qd: new Float64Array(tree.defaultQd),
    bodyPos: new Float64Array(tree.bodyCount * 3),
    bodyQuat: new Float64Array(tree.bodyCount * 4),
    bodyComWorld: new Float64Array(tree.bodyCount * 3),
    bodyTwists: new Float64Array(tree.bodyCount * 6), // [vx,vy,vz, wx,wy,wz]
    dahlStrain: new Float64Array(tree.jointCount * 3),
    dahlStress: new Float64Array(tree.jointCount * 3),
    dahlInit: new Uint8Array(tree.jointCount),
    asleep: new Uint8Array(tree.articulationCount),
    sleepSteps: new Int32Array(tree.articulationCount),
    maxActiveJoint: new Int32Array(tree.articulationCount),
  };
  for (let b = 0; b < tree.bodyCount; b++) {
    state.bodyQuat[b * 4 + 3] = 1;
  }
  for (let a = 0; a < tree.articulationCount; a++) {
    state.maxActiveJoint[a] = tree.artJointEnd[a] - 1;
  }
  forwardKinematicsCPU(tree, state);
  return state;
}

/** Reset Dahl hysteresis state (matching commit `7abbfc6`). */
export function resetDahlState(state) {
  state.dahlStrain.fill(0);
  state.dahlStress.fill(0);
  state.dahlInit.fill(0);
}

// ---------------------------------------------------------------------------
// 6x6 matrix helpers for CPU O(N) Featherstone ABA
// ---------------------------------------------------------------------------

function mat6Zero() { return new Float64Array(36); }
function mat6Eye() {
  const m = new Float64Array(36);
  for (let i = 0; i < 6; i++) m[i * 6 + i] = 1;
  return m;
}
function mat6Mul(A, B) {
  const C = new Float64Array(36);
  for (let r = 0; r < 6; r++) {
    for (let k = 0; k < 6; k++) {
      const ark = A[r * 6 + k];
      if (ark === 0) continue;
      for (let c = 0; c < 6; c++) C[r * 6 + c] += ark * B[k * 6 + c];
    }
  }
  return C;
}
function mat6MulT(A, B) {
  const C = new Float64Array(36);
  for (let r = 0; r < 6; r++) {
    for (let c = 0; c < 6; c++) {
      let s = 0;
      for (let k = 0; k < 6; k++) s += A[r * 6 + k] * B[c * 6 + k];
      C[r * 6 + c] = s;
    }
  }
  return C;
}
function mat6MulAT(A, B) {
  const C = new Float64Array(36);
  for (let r = 0; r < 6; r++) {
    for (let c = 0; c < 6; c++) {
      let s = 0;
      for (let k = 0; k < 6; k++) s += A[k * 6 + r] * B[k * 6 + c];
      C[r * 6 + c] = s;
    }
  }
  return C;
}
function mat6Vec(A, x) {
  const y = new Float64Array(6);
  for (let r = 0; r < 6; r++) {
    let s = 0;
    for (let c = 0; c < 6; c++) s += A[r * 6 + c] * x[c];
    y[r] = s;
  }
  return y;
}
function mat6TVec(A, x) {
  const y = new Float64Array(6);
  for (let r = 0; r < 6; r++) {
    let s = 0;
    for (let c = 0; c < 6; c++) s += A[c * 6 + r] * x[c];
    y[r] = s;
  }
  return y;
}
function mat6Sym(A) {
  for (let r = 0; r < 6; r++) {
    for (let c = r + 1; c < 6; c++) {
      const avg = 0.5 * (A[r * 6 + c] + A[c * 6 + r]);
      A[r * 6 + c] = avg;
      A[c * 6 + r] = avg;
    }
  }
  return A;
}
function mat6Inv(A) {
  const aug = new Float64Array(36);
  const inv = mat6Eye();
  aug.set(A);
  for (let col = 0; col < 6; col++) {
    let piv = col;
    let best = Math.abs(aug[col * 6 + col]);
    for (let r = col + 1; r < 6; r++) {
      const v = Math.abs(aug[r * 6 + col]);
      if (v > best) { best = v; piv = r; }
    }
    if (piv !== col) {
      for (let c = 0; c < 6; c++) {
        let t = aug[col * 6 + c]; aug[col * 6 + c] = aug[piv * 6 + c]; aug[piv * 6 + c] = t;
        t = inv[col * 6 + c]; inv[col * 6 + c] = inv[piv * 6 + c]; inv[piv * 6 + c] = t;
      }
    }
    const diag = aug[col * 6 + col];
    const invDiag = Math.abs(diag) > 1e-18 ? 1 / diag : 0;
    for (let c = 0; c < 6; c++) {
      aug[col * 6 + c] *= invDiag;
      inv[col * 6 + c] *= invDiag;
    }
    for (let r = 0; r < 6; r++) {
      if (r === col) continue;
      const f = aug[r * 6 + col];
      if (f === 0) continue;
      for (let c = 0; c < 6; c++) {
        aug[r * 6 + c] -= f * aug[col * 6 + c];
        inv[r * 6 + c] -= f * inv[col * 6 + c];
      }
    }
  }
  return inv;
}

// Spatial wrench shift T_f(e) = [[I, 0], [[e]_x, I]] and twist shift T_v(e) = T_f(e)^T.
function shiftWrenchVec(f, e) {
  const top = [f[0], f[1], f[2]];
  const cr = v3Cross(e, top);
  return Float64Array.from([f[0], f[1], f[2], f[3] + cr[0], f[4] + cr[1], f[5] + cr[2]]);
}
function shiftTwistVec(v, e) {
  const ang = [v[3], v[4], v[5]];
  const cr = v3Cross(ang, e);
  return Float64Array.from([v[0] + cr[0], v[1] + cr[1], v[2] + cr[2], v[3], v[4], v[5]]);
}
function shiftWrenchMat(M, e) {
  // T_f(e) * M * T_f(e)^T
  const tmp = new Float64Array(36);
  for (let c = 0; c < 6; c++) {
    const colTop = [M[0 * 6 + c], M[1 * 6 + c], M[2 * 6 + c]];
    const cr = v3Cross(e, colTop);
    tmp[0 * 6 + c] = M[0 * 6 + c];
    tmp[1 * 6 + c] = M[1 * 6 + c];
    tmp[2 * 6 + c] = M[2 * 6 + c];
    tmp[3 * 6 + c] = M[3 * 6 + c] + cr[0];
    tmp[4 * 6 + c] = M[4 * 6 + c] + cr[1];
    tmp[5 * 6 + c] = M[5 * 6 + c] + cr[2];
  }
  const out = new Float64Array(36);
  for (let r = 0; r < 6; r++) {
    const rowLeft = [tmp[r * 6 + 0], tmp[r * 6 + 1], tmp[r * 6 + 2]];
    const cr = v3Cross(e, rowLeft);
    out[r * 6 + 0] = tmp[r * 6 + 0];
    out[r * 6 + 1] = tmp[r * 6 + 1];
    out[r * 6 + 2] = tmp[r * 6 + 2];
    out[r * 6 + 3] = tmp[r * 6 + 3] + cr[0];
    out[r * 6 + 4] = tmp[r * 6 + 4] + cr[1];
    out[r * 6 + 5] = tmp[r * 6 + 5] + cr[2];
  }
  return out;
}

function getXp(tree, j) {
  const o = j * 7;
  return { p: [tree.xp[o], tree.xp[o + 1], tree.xp[o + 2]], q: [tree.xp[o + 3], tree.xp[o + 4], tree.xp[o + 5], tree.xp[o + 6]] };
}
function getXc(tree, j) {
  const o = j * 7;
  return { p: [tree.xc[o], tree.xc[o + 1], tree.xc[o + 2]], q: [tree.xc[o + 3], tree.xc[o + 4], tree.xc[o + 5], tree.xc[o + 6]] };
}

/** Compute world body poses & COM positions from generalized coordinates `state.q`. */
export function forwardKinematicsCPU(tree, state) {
  const { jointCount, parentBody, childBody, jointType, jointCoordStart, jointDofCount, bodyCom } = tree;
  for (let j = 0; j < jointCount; j++) {
    const parent = parentBody[j];
    const child = childBody[j];
    const t = jointType[j];
    const cs = jointCoordStart[j];
    const dc = jointDofCount[j];

    let xwpj = getXp(tree, j);
    if (parent >= 0) {
      const pXf = {
        p: [state.bodyPos[parent * 3], state.bodyPos[parent * 3 + 1], state.bodyPos[parent * 3 + 2]],
        q: [state.bodyQuat[parent * 4], state.bodyQuat[parent * 4 + 1], state.bodyQuat[parent * 4 + 2], state.bodyQuat[parent * 4 + 3]],
      };
      xwpj = xformMul(pXf, xwpj);
    }

    let mp = [0, 0, 0];
    let mq = [0, 0, 0, 1];
    if (t === JT_FREE || (t === JOINT_CABLE && dc === 6)) {
      mp = [state.q[cs], state.q[cs + 1], state.q[cs + 2]];
      mq = quatNorm([state.q[cs + 3], state.q[cs + 4], state.q[cs + 5], state.q[cs + 6]]);
    } else if (t === JT_BALL || (t === JOINT_CABLE && dc === 3)) {
      mq = quatNorm([state.q[cs], state.q[cs + 1], state.q[cs + 2], state.q[cs + 3]]);
    } else if (t === JT_REVOLUTE) {
      const axis = [tree.jointAxis[j * 3], tree.jointAxis[j * 3 + 1], tree.jointAxis[j * 3 + 2]];
      mq = quatFromAxisAngle(axis, state.q[cs]);
    } else if (t === JT_PRISMATIC) {
      const axis = [tree.jointAxis[j * 3], tree.jointAxis[j * 3 + 1], tree.jointAxis[j * 3 + 2]];
      mp = v3Scale(axis, state.q[cs]);
    }

    const xwCj = xformMul(xwpj, { p: mp, q: mq });
    const xc = getXc(tree, j);
    const xcInvQ = quatConj(xc.q);
    const xcInvP = quatRot(xcInvQ, v3Scale(xc.p, -1));
    const xChild = xformMul(xwCj, { p: xcInvP, q: xcInvQ });

    state.bodyPos[child * 3 + 0] = xChild.p[0];
    state.bodyPos[child * 3 + 1] = xChild.p[1];
    state.bodyPos[child * 3 + 2] = xChild.p[2];
    state.bodyQuat[child * 4 + 0] = xChild.q[0];
    state.bodyQuat[child * 4 + 1] = xChild.q[1];
    state.bodyQuat[child * 4 + 2] = xChild.q[2];
    state.bodyQuat[child * 4 + 3] = xChild.q[3];

    const comLocal = [bodyCom[child * 3], bodyCom[child * 3 + 1], bodyCom[child * 3 + 2]];
    const comW = v3Add(xChild.p, quatRot(xChild.q, comLocal));
    state.bodyComWorld[child * 3 + 0] = comW[0];
    state.bodyComWorld[child * 3 + 1] = comW[1];
    state.bodyComWorld[child * 3 + 2] = comW[2];
  }
}

/**
 * Exact CPU reference O(N) Featherstone ABA step for extensible & inextensible
 * cables (plus revolute/prismatic/ball/fixed/free joints).
 *
 * Implements:
 * - Pass 1: Root-to-leaf FK, child-COM spatial twists, Coriolis/bias wrenches,
 *           and implicit cable material linearization (bend/twist/stretch + Dahl).
 * - Pass 2: Leaf-to-root articulated inertia I^A & bias p^A accumulation with
 *           cancellation-free reduced inertia (6-DOF orthogonal form & Joseph form).
 * - Pass 3: Root-to-leaf acceleration/velocity update, semi-implicit Rodrigues
 *           integration, and optional cable sleeping.
 */
export function stepRodTreeCPU(tree, state, dt, opts = {}) {
  const gravity = opts.gravity ?? [0, -9.81, 0];
  const linearDamping = Math.max(opts.linearDamping ?? 0, 0);
  const angularDamping = Math.max(opts.angularDamping ?? 0, 0);
  const enableSleep = Boolean(opts.enableSleep);
  const sleepLinThresh = opts.sleepLinThresh ?? ROD_SLEEP_LIN_THRESH;
  const sleepAngThresh = opts.sleepAngThresh ?? ROD_SLEEP_ANG_THRESH;
  const sleepStepsReq = opts.sleepSteps ?? ROD_SLEEP_STEPS;
  const externalWrenches = opts.externalWrenches ?? null; // optional Float64Array(bodyCount * 6)
  const bodyNoGravity = opts.bodyNoGravity ?? null; // optional boolean[] / Uint8Array(bodyCount)
  const wake = Boolean(opts.wake);

  if (wake) {
    state.asleep.fill(0);
    state.sleepSteps.fill(0);
  }

  forwardKinematicsCPU(tree, state);

  const {
    articulationCount, artJointStart, artJointEnd,
    parentBody, childBody, jointType, jointDofStart, jointDofCount, jointCoordStart,
    bodyMass, bodyInertia, bodyCom, keLin, kdLin, keAng, kdAng, restRotations, dahlParams, armature,
  } = tree;

  const vHat = new Float64Array(tree.dofCount);
  const bodyAcc = new Float64Array(tree.bodyCount * 6);
  const abaI = Array.from({ length: tree.bodyCount }, () => mat6Zero());
  const abaP = Array.from({ length: tree.bodyCount }, () => new Float64Array(6));
  const jointTau = new Float64Array(tree.dofCount);
  const jointMmat = Array.from({ length: tree.jointCount }, () => mat6Zero());
  const recS = Array.from({ length: tree.jointCount }, () => mat6Zero());
  const recQ = Array.from({ length: tree.jointCount }, () => mat6Zero());
  const recDInvU = Array.from({ length: tree.jointCount }, () => new Float64Array(6));
  const recEOff = Array.from({ length: tree.jointCount }, () => [0, 0, 0]);
  const biasAcc = Array.from({ length: tree.bodyCount }, () => new Float64Array(6));

  let steppedArticulations = 0;

  for (let a = 0; a < articulationCount; a++) {
    const jStart = artJointStart[a];
    const jEnd = artJointEnd[a];
    if (enableSleep && state.asleep[a]) {
      let woke = false;
      const contactImpulses = opts.contactImpulses ?? null;
      for (let j = jStart; j < jEnd; j++) {
        const b = childBody[j];
        if (externalWrenches) {
          for (let k = 0; k < 6; k++) {
            if (Math.abs(externalWrenches[b * 6 + k]) > 1e-10) { woke = true; break; }
          }
          if (woke) break;
        }
        if (contactImpulses) {
          const imp = contactImpulses.get(b);
          if (imp && imp.some((v) => Math.abs(v) > 1e-10)) { woke = true; break; }
        }
      }
      if (!woke) continue;
      state.asleep[a] = 0;
      state.sleepSteps[a] = 0;
    }
    steppedArticulations++;

    // -----------------------------------------------------------------------
    // Pass 1: Root-to-leaf twists, bias wrenches, and cable material forces
    // -----------------------------------------------------------------------
    for (let j = jStart; j < jEnd; j++) {
      const parent = parentBody[j];
      const child = childBody[j];
      const t = jointType[j];
      const ds = jointDofStart[j];
      const dc = jointDofCount[j];
      const cs = jointCoordStart[j];

      let xwpj = getXp(tree, j);
      if (parent >= 0) {
        const pXf = {
          p: [state.bodyPos[parent * 3], state.bodyPos[parent * 3 + 1], state.bodyPos[parent * 3 + 2]],
          q: [state.bodyQuat[parent * 4], state.bodyQuat[parent * 4 + 1], state.bodyQuat[parent * 4 + 2], state.bodyQuat[parent * 4 + 3]],
        };
        xwpj = xformMul(pXf, xwpj);
      }
      const rotP = xwpj.q;
      const rotB = [state.bodyQuat[child * 4], state.bodyQuat[child * 4 + 1], state.bodyQuat[child * 4 + 2], state.bodyQuat[child * 4 + 3]];

      const vParLin = parent >= 0 ? [state.bodyTwists[parent * 6], state.bodyTwists[parent * 6 + 1], state.bodyTwists[parent * 6 + 2]] : [0, 0, 0];
      const vParAng = parent >= 0 ? [state.bodyTwists[parent * 6 + 3], state.bodyTwists[parent * 6 + 4], state.bodyTwists[parent * 6 + 5]] : [0, 0, 0];
      const comC = [state.bodyComWorld[child * 3], state.bodyComWorld[child * 3 + 1], state.bodyComWorld[child * 3 + 2]];
      const comP = parent >= 0 ? [state.bodyComWorld[parent * 3], state.bodyComWorld[parent * 3 + 1], state.bodyComWorld[parent * 3 + 2]] : [0, 0, 0];
      const eOff = parent >= 0 ? v3Sub(comC, comP) : [0, 0, 0];
      recEOff[j] = eOff;

      const xc = getXc(tree, j);
      const childComLocal = [bodyCom[child * 3], bodyCom[child * 3 + 1], bodyCom[child * 3 + 2]];
      const childArm = quatRot(rotB, v3Sub(childComLocal, xc.p));

      let vjComLin = [0, 0, 0];
      let vjComAng = [0, 0, 0];
      if (t === JT_FREE || (t === JOINT_CABLE && dc === 6)) {
        vjComLin = quatRot(rotP, [state.qd[ds], state.qd[ds + 1], state.qd[ds + 2]]);
        vjComAng = quatRot(rotP, [state.qd[ds + 3], state.qd[ds + 4], state.qd[ds + 5]]);
      } else if (t === JT_BALL || (t === JOINT_CABLE && dc === 3)) {
        vjComAng = quatRot(rotP, [state.qd[ds], state.qd[ds + 1], state.qd[ds + 2]]);
        vjComLin = v3Cross(vjComAng, childArm);
      } else if (t === JT_REVOLUTE) {
        const axis = quatRot(rotP, [tree.jointAxis[j * 3], tree.jointAxis[j * 3 + 1], tree.jointAxis[j * 3 + 2]]);
        vjComAng = v3Scale(axis, state.qd[ds]);
        vjComLin = v3Cross(vjComAng, childArm);
      } else if (t === JT_PRISMATIC) {
        const axis = quatRot(rotP, [tree.jointAxis[j * 3], tree.jointAxis[j * 3 + 1], tree.jointAxis[j * 3 + 2]]);
        vjComLin = v3Scale(axis, state.qd[ds]);
      }

      const vCom = v3Add(v3Add(vParLin, v3Cross(vParAng, eOff)), vjComLin);
      const va = v3Add(vParAng, vjComAng);
      state.bodyTwists[child * 6 + 0] = vCom[0];
      state.bodyTwists[child * 6 + 1] = vCom[1];
      state.bodyTwists[child * 6 + 2] = vCom[2];
      state.bodyTwists[child * 6 + 3] = va[0];
      state.bodyTwists[child * 6 + 4] = va[1];
      state.bodyTwists[child * 6 + 5] = va[2];

      // Bias acceleration at child COM
      const aParLin = parent >= 0 ? [biasAcc[parent][0], biasAcc[parent][1], biasAcc[parent][2]] : [0, 0, 0];
      const aParAng = parent >= 0 ? [biasAcc[parent][3], biasAcc[parent][4], biasAcc[parent][5]] : [0, 0, 0];
      let aCom = [0, 0, 0];
      let aAng = [0, 0, 0];
      if (!(t === JT_FREE && parent < 0)) {
        const centrip = v3Cross(vParAng, v3Cross(vParAng, eOff));
        const coriolis = v3Scale(v3Cross(vParAng, vjComLin), 2);
        if (t === JOINT_CABLE && dc === 6) {
          aAng = v3Add(aParAng, v3Cross(va, vjComAng));
          aCom = v3Add(v3Add(v3Add(aParLin, v3Cross(aParAng, eOff)), centrip), v3Add(coriolis, v3Cross(vjComLin, vjComAng)));
        } else if (t === JT_PRISMATIC) {
          aAng = aParAng;
          aCom = v3Add(v3Add(v3Add(aParLin, v3Cross(aParAng, eOff)), centrip), coriolis);
        } else {
          aAng = v3Add(aParAng, v3Cross(vParAng, vjComAng));
          aCom = v3Add(v3Add(v3Add(aParLin, v3Cross(aParAng, eOff)), centrip),
            v3Add(coriolis, v3Cross(vjComAng, v3Cross(vjComAng, childArm))));
        }
      }
      biasAcc[child][0] = aCom[0]; biasAcc[child][1] = aCom[1]; biasAcc[child][2] = aCom[2];
      biasAcc[child][3] = aAng[0]; biasAcc[child][4] = aAng[1]; biasAcc[child][5] = aAng[2];

      // Body inertial bias wrench at child COM
      const m = bodyMass[child];
      const prin = [bodyInertia[child * 3], bodyInertia[child * 3 + 1], bodyInertia[child * 3 + 2]];
      const wLocal = quatInvRot(rotB, va);
      const aLocal = quatInvRot(rotB, aAng);
      const mom = quatRot(rotB, [prin[0] * wLocal[0], prin[1] * wLocal[1], prin[2] * wLocal[2]]);
      const IaAng = quatRot(rotB, [prin[0] * aLocal[0], prin[1] * aLocal[1], prin[2] * aLocal[2]]);
      const gBody = bodyNoGravity && bodyNoGravity[child] ? [0, 0, 0] : gravity;
      let force = v3Add(v3Scale(v3Sub(aCom, gBody), m), v3Scale(vCom, m * linearDamping));
      let torque = v3Add(v3Add(IaAng, v3Cross(va, mom)), v3Scale(mom, angularDamping));

      if (externalWrenches) {
        force = v3Sub(force, [externalWrenches[child * 6], externalWrenches[child * 6 + 1], externalWrenches[child * 6 + 2]]);
        torque = v3Sub(torque, [externalWrenches[child * 6 + 3], externalWrenches[child * 6 + 4], externalWrenches[child * 6 + 5]]);
      }

      abaP[child][0] = force[0]; abaP[child][1] = force[1]; abaP[child][2] = force[2];
      abaP[child][3] = torque[0]; abaP[child][4] = torque[1]; abaP[child][5] = torque[2];

      // Cable internal elastic + implicit damping + Dahl hysteresis linearization
      const M = jointMmat[j];
      if (t === JOINT_CABLE) {
        const qRest = [restRotations[j * 4], restRotations[j * 4 + 1], restRotations[j * 4 + 2], restRotations[j * 4 + 3]];
        const dLim = dahlParams[j * 2 + 0];
        const dDec = dahlParams[j * 2 + 1];
        const hasDahl = dLim > 0 && dDec > 0;
        const prevStrain = [state.dahlStrain[j * 3], state.dahlStrain[j * 3 + 1], state.dahlStrain[j * 3 + 2]];
        const prevStress = [state.dahlStress[j * 3], state.dahlStress[j * 3 + 1], state.dahlStress[j * 3 + 2]];
        const init = state.dahlInit[j] !== 0;

        if (dc === 3) {
          const qj = [state.q[cs], state.q[cs + 1], state.q[cs + 2], state.q[cs + 3]];
          const wj = [state.qd[ds], state.qd[ds + 1], state.qd[ds + 2]];
          const lin = rodLinearize3(
            qj, qRest, wj,
            [keAng[j * 3], keAng[j * 3 + 1], keAng[j * 3 + 2]],
            [kdAng[j * 3], kdAng[j * 3 + 1], kdAng[j * 3 + 2]],
            dt, dLim, dDec, init, prevStrain, prevStress
          );
          for (let k = 0; k < 3; k++) jointTau[ds + k] += lin.tau[k];
          for (let r = 0; r < 3; r++) {
            for (let c = 0; c < 3; c++) M[r * 6 + c] = lin.block[r * 3 + c];
          }
          if (hasDahl) {
            state.dahlStrain.set(lin.strain, j * 3);
            state.dahlStress.set(lin.stress, j * 3);
            state.dahlInit[j] = 1;
          }
        } else if (dc === 6) {
          const pj = [state.q[cs], state.q[cs + 1], state.q[cs + 2]];
          const qj = [state.q[cs + 3], state.q[cs + 4], state.q[cs + 5], state.q[cs + 6]];
          const vj = [state.qd[ds], state.qd[ds + 1], state.qd[ds + 2]];
          const wj = [state.qd[ds + 3], state.qd[ds + 4], state.qd[ds + 5]];
          const rAc = xformInvPoint(xc, childComLocal);
          const lever = quatRot(qj, rAc);
          const lin = rodLinearize6(
            pj, qj, qRest, vj, wj, lever,
            [keLin[j * 3], keLin[j * 3 + 1], keLin[j * 3 + 2]],
            [kdLin[j * 3], kdLin[j * 3 + 1], kdLin[j * 3 + 2]],
            [keAng[j * 3], keAng[j * 3 + 1], keAng[j * 3 + 2]],
            [kdAng[j * 3], kdAng[j * 3 + 1], kdAng[j * 3 + 2]],
            dt, dLim, dDec, init, prevStrain, prevStress
          );
          for (let k = 0; k < 3; k++) {
            jointTau[ds + k] += lin.tauLin[k];
            jointTau[ds + 3 + k] += lin.tauAng[k];
          }
          M.set(lin.block);
          if (hasDahl) {
            state.dahlStrain.set(lin.strain, j * 3);
            state.dahlStress.set(lin.stress, j * 3);
            state.dahlInit[j] = 1;
          }
        }
      } else if (dc === 1) {
        // Revolute / prismatic passive spring & damping
        const k = t === JT_PRISMATIC ? keLin[j * 3] : keAng[j * 3];
        const cD = t === JT_PRISMATIC ? kdLin[j * 3] : kdAng[j * 3];
        const dEff = cD + dt * k;
        jointTau[ds] += -(k * state.q[cs] + dEff * state.qd[ds]);
        M[0] = dt * dEff;
      }
    }

    // -----------------------------------------------------------------------
    // Pass 2: Leaf-to-root O(N) ABA factorization
    // -----------------------------------------------------------------------
    const linScale = 1 + dt * linearDamping;
    const angScale = 1 + dt * angularDamping;

    for (let j = jEnd - 1; j >= jStart; j--) {
      const parent = parentBody[j];
      const child = childBody[j];
      const t = jointType[j];
      const ds = jointDofStart[j];
      const dc = jointDofCount[j];
      const eOff = recEOff[j];

      const rotB = [state.bodyQuat[child * 4], state.bodyQuat[child * 4 + 1], state.bodyQuat[child * 4 + 2], state.bodyQuat[child * 4 + 3]];
      const m = bodyMass[child] * linScale;
      const prin = [
        bodyInertia[child * 3] * angScale,
        bodyInertia[child * 3 + 1] * angScale,
        bodyInertia[child * 3 + 2] * angScale,
      ];
      // World-space inertia tensor R * diag(prin) * R^T
      const col0 = quatRot(rotB, [1, 0, 0]);
      const col1 = quatRot(rotB, [0, 1, 0]);
      const col2 = quatRot(rotB, [0, 0, 1]);
      const Ia = mat6Zero();
      for (let i = 0; i < 6; i++) {
        for (let k = 0; k < 6; k++) Ia[i * 6 + k] = abaI[child][i * 6 + k];
      }
      Ia[0] += m; Ia[7] += m; Ia[14] += m;
      for (let r = 0; r < 3; r++) {
        for (let c = 0; c < 3; c++) {
          Ia[(3 + r) * 6 + (3 + c)] +=
            col0[r] * prin[0] * col0[c] +
            col1[r] * prin[1] * col1[c] +
            col2[r] * prin[2] * col2[c];
        }
      }
      const pa = abaP[child];

      if (dc === 0) {
        if (parent >= 0) {
          const shiftedI = shiftWrenchMat(Ia, eOff);
          const shiftedP = shiftWrenchVec(pa, eOff);
          for (let k = 0; k < 36; k++) abaI[parent][k] += shiftedI[k];
          for (let k = 0; k < 6; k++) abaP[parent][k] += shiftedP[k];
        }
        continue;
      }

      // Build child-COM motion subspace S (6 x dc, zero-padded to 6x6)
      let xwpj = getXp(tree, j);
      if (parent >= 0) {
        const pXf = {
          p: [state.bodyPos[parent * 3], state.bodyPos[parent * 3 + 1], state.bodyPos[parent * 3 + 2]],
          q: [state.bodyQuat[parent * 4], state.bodyQuat[parent * 4 + 1], state.bodyQuat[parent * 4 + 2], state.bodyQuat[parent * 4 + 3]],
        };
        xwpj = xformMul(pXf, xwpj);
      }
      const rotP = xwpj.q;
      const S = mat6Zero();
      if (dc === 6) {
        for (let aIdx = 0; aIdx < 3; aIdx++) {
          const ax = quatRot(rotP, [aIdx === 0 ? 1 : 0, aIdx === 1 ? 1 : 0, aIdx === 2 ? 1 : 0]);
          S[0 * 6 + aIdx] = ax[0]; S[1 * 6 + aIdx] = ax[1]; S[2 * 6 + aIdx] = ax[2];
          S[3 * 6 + (3 + aIdx)] = ax[0]; S[4 * 6 + (3 + aIdx)] = ax[1]; S[5 * 6 + (3 + aIdx)] = ax[2];
        }
      } else if (dc === 3) {
        const xc = getXc(tree, j);
        const childArm = quatRot(rotB, v3Sub([bodyCom[child * 3], bodyCom[child * 3 + 1], bodyCom[child * 3 + 2]], xc.p));
        for (let aIdx = 0; aIdx < 3; aIdx++) {
          const ax = quatRot(rotP, [aIdx === 0 ? 1 : 0, aIdx === 1 ? 1 : 0, aIdx === 2 ? 1 : 0]);
          const lin = v3Cross(ax, childArm);
          S[0 * 6 + aIdx] = lin[0]; S[1 * 6 + aIdx] = lin[1]; S[2 * 6 + aIdx] = lin[2];
          S[3 * 6 + aIdx] = ax[0];  S[4 * 6 + aIdx] = ax[1];  S[5 * 6 + aIdx] = ax[2];
        }
      } else if (dc === 1) {
        const ax = quatRot(rotP, [tree.jointAxis[j * 3], tree.jointAxis[j * 3 + 1], tree.jointAxis[j * 3 + 2]]);
        if (t === JT_PRISMATIC) {
          S[0 * 6 + 0] = ax[0]; S[1 * 6 + 0] = ax[1]; S[2 * 6 + 0] = ax[2];
        } else {
          const xc = getXc(tree, j);
          const childArm = quatRot(rotB, v3Sub([bodyCom[child * 3], bodyCom[child * 3 + 1], bodyCom[child * 3 + 2]], xc.p));
          const lin = v3Cross(ax, childArm);
          S[0 * 6 + 0] = lin[0]; S[1 * 6 + 0] = lin[1]; S[2 * 6 + 0] = lin[2];
          S[3 * 6 + 0] = ax[0];  S[4 * 6 + 0] = ax[1];  S[5 * 6 + 0] = ax[2];
        }
      }
      recS[j].set(S);

      const U = mat6Mul(Ia, S);
      const K = mat6Zero();
      const M = jointMmat[j];
      for (let r = 0; r < dc; r++) {
        for (let c = 0; c < dc; c++) {
          K[r * 6 + c] = M[r * 6 + c] + (r === c ? armature[ds + r] : 0);
        }
      }

      const STU = mat6MulAT(S, U);
      const D = mat6Eye();
      for (let r = 0; r < dc; r++) {
        for (let c = 0; c < dc; c++) {
          D[r * 6 + c] = STU[r * 6 + c] + K[r * 6 + c];
        }
      }
      const Dinv = mat6Inv(D);
      for (let r = 0; r < 6; r++) {
        for (let c = 0; c < 6; c++) {
          if (r >= dc || c >= dc) Dinv[r * 6 + c] = 0;
        }
      }

      const Wu = mat6Mul(U, Dinv); // 6x6
      // P = I - Wu * S^T
      const WuST = mat6MulT(Wu, S);
      const P = mat6Eye();
      for (let k = 0; k < 36; k++) P[k] -= WuST[k];

      // Q = -Wu^T * T_v(e)
      const negWuT = mat6Zero();
      for (let r = 0; r < 6; r++) {
        for (let c = 0; c < 6; c++) negWuT[r * 6 + c] = -Wu[c * 6 + r];
      }
      // Right-multiply by T_v(e) = [[I, -[e]_x], [0, I]]
      const Q = mat6Zero();
      for (let r = 0; r < 6; r++) {
        const mRow = [negWuT[r * 6 + 0], negWuT[r * 6 + 1], negWuT[r * 6 + 2]];
        const cr = v3Cross(eOff, mRow);
        Q[r * 6 + 0] = negWuT[r * 6 + 0];
        Q[r * 6 + 1] = negWuT[r * 6 + 1];
        Q[r * 6 + 2] = negWuT[r * 6 + 2];
        Q[r * 6 + 3] = negWuT[r * 6 + 3] + cr[0];
        Q[r * 6 + 4] = negWuT[r * 6 + 4] + cr[1];
        Q[r * 6 + 5] = negWuT[r * 6 + 5] + cr[2];
      }
      recQ[j].set(Q);

      const stPa = mat6TVec(S, pa);
      const u = new Float64Array(6);
      for (let k = 0; k < dc; k++) u[k] = jointTau[ds + k] - stPa[k];
      const dInvU = mat6Vec(Dinv, u);
      recDInvU[j].set(dInvU);

      if (parent >= 0) {
        let Ired;
        if (dc === 6) {
          // Cancellation-free 6-DOF form: I_red = 0.5 * (Wu * K * S^T + transpose)
          Ired = mat6Sym(mat6MulT(mat6Mul(Wu, K), S));
        } else {
          // Cancellation-free Joseph form: I_red = P * Ia * P^T + Wu * K * Wu^T
          const t1 = mat6MulT(mat6Mul(P, Ia), P);
          const t2 = mat6MulT(mat6Mul(Wu, K), Wu);
          Ired = new Float64Array(36);
          for (let k = 0; k < 36; k++) Ired[k] = t1[k] + t2[k];
          mat6Sym(Ired);
        }
        const shiftedI = shiftWrenchMat(Ired, eOff);
        const uDinvU = mat6Vec(U, dInvU);
        const pPassed = new Float64Array(6);
        for (let k = 0; k < 6; k++) pPassed[k] = pa[k] + uDinvU[k];
        const shiftedP = shiftWrenchVec(pPassed, eOff);
        for (let k = 0; k < 36; k++) abaI[parent][k] += shiftedI[k];
        for (let k = 0; k < 6; k++) abaP[parent][k] += shiftedP[k];
      }
    }

    // -----------------------------------------------------------------------
    // Pass 3: Root-to-leaf acceleration / velocity update + integration
    // -----------------------------------------------------------------------
    for (let j = jStart; j < jEnd; j++) {
      const parent = parentBody[j];
      const child = childBody[j];
      const ds = jointDofStart[j];
      const dc = jointDofCount[j];
      const eOff = recEOff[j];

      const aPar = parent >= 0
        ? bodyAcc.subarray(parent * 6, parent * 6 + 6)
        : new Float64Array(6);
      const aParShifted = shiftTwistVec(aPar, eOff);
      const qAPar = mat6Vec(recQ[j], aPar);
      const qdd = new Float64Array(6);
      for (let k = 0; k < dc; k++) qdd[k] = recDInvU[j][k] + qAPar[k];
      const sQdd = mat6Vec(recS[j], qdd);
      for (let k = 0; k < 6; k++) bodyAcc[child * 6 + k] = aParShifted[k] + sQdd[k];

      const vH = new Float64Array(6);
      for (let k = 0; k < dc; k++) {
        vH[k] = state.qd[ds + k] + dt * qdd[k];
        vHat[ds + k] = vH[k];
      }
      const vPar = parent >= 0
        ? state.bodyTwists.subarray(parent * 6, parent * 6 + 6)
        : new Float64Array(6);
      const vChild = shiftTwistVec(vPar, eOff);
      const sVH = mat6Vec(recS[j], vH);
      for (let k = 0; k < 6; k++) state.bodyTwists[child * 6 + k] = vChild[k] + sVH[k];
    }

    // Semi-implicit integration of q and qd
    for (let j = jStart; j < jEnd; j++) {
      const child = childBody[j];
      const t = jointType[j];
      const ds = jointDofStart[j];
      const dc = jointDofCount[j];
      const cs = jointCoordStart[j];

      if (t === JOINT_CABLE && dc === 3) {
        const w = [vHat[ds], vHat[ds + 1], vHat[ds + 2]];
        const r = [state.q[cs], state.q[cs + 1], state.q[cs + 2], state.q[cs + 3]];
        const rNew = quatNorm(quatMul(rodRotationIncrement(w, dt), r));
        state.q.set(rNew, cs);
        state.qd[ds] = vHat[ds];
        state.qd[ds + 1] = vHat[ds + 1];
        state.qd[ds + 2] = vHat[ds + 2];
      } else if ((t === JOINT_CABLE && dc === 6) || t === JT_FREE) {
        const v = [vHat[ds], vHat[ds + 1], vHat[ds + 2]];
        const w = [vHat[ds + 3], vHat[ds + 4], vHat[ds + 5]];
        const p = [state.q[cs], state.q[cs + 1], state.q[cs + 2]];
        const r = [state.q[cs + 3], state.q[cs + 4], state.q[cs + 5], state.q[cs + 6]];
        const xc = getXc(tree, j);
        const childComLocal = [bodyCom[child * 3], bodyCom[child * 3 + 1], bodyCom[child * 3 + 2]];
        const rAc = xformInvPoint(xc, childComLocal);
        const rNew = quatNorm(quatMul(rodRotationIncrement(w, dt), r));
        const dpdt = v3Sub(v, v3Cross(w, quatRot(r, rAc)));
        state.q[cs + 0] = p[0] + dpdt[0] * dt;
        state.q[cs + 1] = p[1] + dpdt[1] * dt;
        state.q[cs + 2] = p[2] + dpdt[2] * dt;
        state.q.set(rNew, cs + 3);
        for (let k = 0; k < 6; k++) state.qd[ds + k] = vHat[ds + k];
      } else if (t === JT_BALL) {
        const w = [vHat[ds], vHat[ds + 1], vHat[ds + 2]];
        const r = [state.q[cs], state.q[cs + 1], state.q[cs + 2], state.q[cs + 3]];
        const rNew = quatNorm(quatMul(rodRotationIncrement(w, dt), r));
        state.q.set(rNew, cs);
        for (let k = 0; k < 3; k++) state.qd[ds + k] = vHat[ds + k];
      } else if (dc === 1) {
        state.q[cs] += vHat[ds] * dt;
        state.qd[ds] = vHat[ds];
      }
    }

    // Sleep check for this articulation
    if (enableSleep) {
      let maxLin = 0;
      let maxAng = 0;
      for (let j = jStart; j < jEnd; j++) {
        const b = childBody[j];
        const vL = Math.hypot(state.bodyTwists[b * 6], state.bodyTwists[b * 6 + 1], state.bodyTwists[b * 6 + 2]);
        const vA = Math.hypot(state.bodyTwists[b * 6 + 3], state.bodyTwists[b * 6 + 4], state.bodyTwists[b * 6 + 5]);
        if (vL > maxLin) maxLin = vL;
        if (vA > maxAng) maxAng = vA;
      }
      if (maxLin < sleepLinThresh && maxAng < sleepAngThresh) {
        state.sleepSteps[a]++;
        if (state.sleepSteps[a] >= sleepStepsReq) {
          state.asleep[a] = 1;
        }
      } else {
        state.sleepSteps[a] = 0;
        state.asleep[a] = 0;
      }
    }
  }

  forwardKinematicsCPU(tree, state);
  return { steppedArticulations };
}

// ---------------------------------------------------------------------------
// Scene JSON Round-Trip (`serializeCableScene` / `parseCableScene`, `d01cddb`)
// ---------------------------------------------------------------------------

/**
 * Serialize cable descriptors to JSON matching steel-metal's `SceneDocument`
 * cable schema (`rest_q`, `dahl_eps_max`, `dahl_tau`, `joint_type = JOINT_CABLE`).
 */
export function serializeCableScene(cables) {
  const payload = {
    version: 1,
    joint_type: JOINT_CABLE,
    cables: cables.map((c, idx) => {
      const extensible = c.extensible !== false;
      const closed = Boolean(c.closed);
      const out = {
        name: c.name ?? `cable_${idx}`,
        extensible,
        closed,
        pinned_root: c.pinnedRoot !== false,
        root_fixed: Boolean(c.rootFixed),
        radius: c.radius ?? 0.01,
        density: c.density ?? 1200,
        points: c.points ? c.points.map((p) => [p[0], p[1], p[2]]) : undefined,
        segment_lengths: c.segmentLengths ? [...c.segmentLengths] : undefined,
        bend_stiffness: c.bendStiffness,
        twist_stiffness: c.twistStiffness,
        stretch_stiffness: c.stretchStiffness,
        shear_stiffness: c.shearStiffness,
        bend_damping: c.bendDamping,
        twist_damping: c.twistDamping,
        stretch_damping: c.stretchDamping,
        shear_damping: c.shearDamping,
        material: c.material ? { ...c.material } : undefined,
        rest_q: c.restPositions ? c.restPositions.flat() : undefined,
        rest_rotations: c.restRotations ? c.restRotations.map((q) => [...q]) : undefined,
        dahl_eps_max: c.dahlEpsMax ?? c.material?.dahlEpsMax ?? 0,
        dahl_tau: c.dahlTau ?? c.material?.dahlTau ?? 0,
        parent_body: c.parentBody ?? -1,
      };
      // Strip undefined keys for clean JSON
      for (const k of Object.keys(out)) {
        if (out[k] === undefined) delete out[k];
      }
      return out;
    }),
  };
  return JSON.stringify(payload, null, 2);
}

/**
 * Parse a serialized cable scene JSON string (or object) back into cable descriptors.
 */
export function parseCableScene(json) {
  const doc = typeof json === 'string' ? JSON.parse(json) : json;
  if (!doc || !Array.isArray(doc.cables)) {
    throw new Error('invalid cable scene JSON: missing cables array');
  }
  return doc.cables.map((c) => {
    const extensible = c.extensible !== false;
    const coordPerJoint = extensible ? 7 : 4;
    let restPositions;
    if (Array.isArray(c.rest_q) && c.rest_q.length > 0) {
      restPositions = [];
      for (let i = 0; i < c.rest_q.length; i += coordPerJoint) {
        restPositions.push(c.rest_q.slice(i, i + coordPerJoint));
      }
    }
    const desc = {
      name: c.name,
      extensible,
      closed: Boolean(c.closed),
      pinnedRoot: c.pinned_root !== false,
      rootFixed: Boolean(c.root_fixed),
      radius: c.radius,
      density: c.density,
      points: c.points,
      segmentLengths: c.segment_lengths,
      bendStiffness: c.bend_stiffness,
      twistStiffness: c.twist_stiffness,
      stretchStiffness: c.stretch_stiffness,
      shearStiffness: c.shear_stiffness,
      bendDamping: c.bend_damping,
      twistDamping: c.twist_damping,
      stretchDamping: c.stretch_damping,
      shearDamping: c.shear_damping,
      material: c.material,
      restPositions,
      restRotations: c.rest_rotations,
      dahlEpsMax: c.dahl_eps_max ?? 0,
      dahlTau: c.dahl_tau ?? 0,
      parentBody: c.parent_body ?? -1,
    };
    for (const k of Object.keys(desc)) {
      if (desc[k] === undefined) delete desc[k];
    }
    return desc;
  });
}
