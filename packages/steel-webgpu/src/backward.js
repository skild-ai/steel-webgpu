// Differentiability: Implicit Active-Set Adjoint / Backward Pass (CPU reference + GPU tape layout).
//
// Ported from steel-metal:
//   - 2afa45a (PR #53): Implicit active-set adjoint for Euler constraint solves.
//   - 282031a (PR #89): Pinch-block implicit endpoint adjoint with damped QR fallback.
//   - 6d9f689 (PR #90): Clean implicit endpoint pullbacks API.
//   - c8f9c93 + 89fdcc7: Exact analytical backward VJP for extensible & inextensible cable joints.
//   - 15ddbeb: Bilateral loop-closure backward tape support.

import { quatMul, quatNorm, quatRot, rodAngularMeasure, rodAngleDelta } from './cable.js';

// ---------------------------------------------------------------------------
// Constants & Active-Set Row Types / Classifications
// ---------------------------------------------------------------------------

export const ROW_TYPE_CONTACT_NORMAL = 0;
export const ROW_TYPE_FRICTION_T1 = 1;
export const ROW_TYPE_FRICTION_T2 = 2;
export const ROW_TYPE_CLOSURE = 3;
export const ROW_TYPE_PINCH_NORMAL = 4;
export const ROW_TYPE_PINCH_T1 = 5;
export const ROW_TYPE_PINCH_T2 = 6;

export const ACTIVE_INACTIVE = 0;
export const ACTIVE_NORMAL = 1;
export const ACTIVE_STICKING = 2;
export const ACTIVE_SLIDING = 3;
export const ACTIVE_BILATERAL = 4;

export const BACKWARD_DEFAULTS = {
  slideTol: 1e-3,          // |lambda_t| >= (1 - slideTol) * mu * lambda_n => sliding
  activeTol: 1e-9,         // lambda_n > activeTol => active normal
  contactImplicitReg: 0,   // optional implicit contact regularization
  fallbackReg: 1e-2,       // automatic damped QR / Tikhonov fallback (commit 282031a)
  rankTol: 1e-7,           // relative rank threshold for pivoted QR
  residualTol: 1e-4,       // trigger damped fallback if relative adjoint residual exceeds this
};

// ---------------------------------------------------------------------------
// Small 3D Vector & Linear Algebra Helpers (Float64 for exact VJP precision)
// ---------------------------------------------------------------------------

function dot3(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function cross3(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function add3(a, b) {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

function scale3(a, s) {
  return [a[0] * s, a[1] * s, a[2] * s];
}

function len3(a) {
  return Math.hypot(a[0], a[1], a[2]);
}

/** Dense matrix-vector multiply y = A * x (A is m x n row-major). */
function matVec(A, x, m, n) {
  const y = new Float64Array(m);
  for (let i = 0; i < m; i++) {
    let s = 0;
    const off = i * n;
    for (let j = 0; j < n; j++) s += A[off + j] * x[j];
    y[i] = s;
  }
  return y;
}

/** Dense transpose matrix-vector multiply y = A^T * x (A is m x n row-major). */
function matTVec(A, x, m, n) {
  const y = new Float64Array(n);
  for (let i = 0; i < m; i++) {
    const xi = x[i];
    if (xi === 0) continue;
    const off = i * n;
    for (let j = 0; j < n; j++) y[j] += A[off + j] * xi;
  }
  return y;
}

/** Solve symmetric positive-definite linear system A * x = b via Cholesky (with tiny jitter fallback). */
export function solveSPD(A, b, n) {
  if (n === 0) return new Float64Array(0);
  const L = new Float64Array(n * n);
  let jitter = 0;
  for (let attempt = 0; attempt < 4; attempt++) {
    let ok = true;
    L.fill(0);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j <= i; j++) {
        let sum = A[i * n + j] + (i === j ? jitter : 0);
        for (let k = 0; k < j; k++) sum -= L[i * n + k] * L[j * n + k];
        if (i === j) {
          if (!(sum > 1e-18)) {
            ok = false;
            break;
          }
          L[i * n + j] = Math.sqrt(sum);
        } else {
          L[i * n + j] = sum / L[j * n + j];
        }
      }
      if (!ok) break;
    }
    if (ok) break;
    jitter = jitter === 0 ? 1e-10 : jitter * 100;
  }

  // Forward substitution L y = b
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let sum = b[i];
    for (let k = 0; k < i; k++) sum -= L[i * n + k] * y[k];
    y[i] = sum / L[i * n + i];
  }
  // Backward substitution L^T x = y
  const x = new Float64Array(n);
  for (let i = n - 1; i >= 0; i--) {
    let sum = y[i];
    for (let k = i + 1; k < n; k++) sum -= L[k * n + i] * x[k];
    x[i] = sum / L[i * n + i];
  }
  return x;
}

/**
 * Rank-aware Householder QR with column pivoting for solving M * x = b
 * (M is n x n row-major, possibly non-symmetric or rank-deficient).
 * Returns { x, rank, residual, normM }.
 */
export function solvePivotedQR(M, b, n, rankTol = 1e-7) {
  if (n === 0) return { x: new Float64Array(0), rank: 0, residual: 0, normM: 0 };
  const R = new Float64Array(M);
  const rhs = new Float64Array(b);
  const perm = new Int32Array(n);
  const colNormSq = new Float64Array(n);

  let frobSq = 0;
  for (let j = 0; j < n; j++) {
    perm[j] = j;
    let s = 0;
    for (let i = 0; i < n; i++) {
      const v = R[i * n + j];
      s += v * v;
    }
    colNormSq[j] = s;
    frobSq += s;
  }
  const normM = Math.sqrt(frobSq);
  if (!(normM > 0)) {
    let bNorm = 0;
    for (let i = 0; i < n; i++) bNorm += b[i] * b[i];
    return { x: new Float64Array(n), rank: 0, residual: Math.sqrt(bNorm), normM: 0 };
  }

  let rMax = 0;
  let rank = 0;
  for (let k = 0; k < n; k++) {
    // Select pivot column with largest remaining norm^2
    let p = k;
    let best = colNormSq[k];
    for (let j = k + 1; j < n; j++) {
      if (colNormSq[j] > best) {
        best = colNormSq[j];
        p = j;
      }
    }
    if (p !== k) {
      const tp = perm[k]; perm[k] = perm[p]; perm[p] = tp;
      const tn = colNormSq[k]; colNormSq[k] = colNormSq[p]; colNormSq[p] = tn;
      for (let i = 0; i < n; i++) {
        const tmp = R[i * n + k];
        R[i * n + k] = R[i * n + p];
        R[i * n + p] = tmp;
      }
    }

    // Householder reflection on column k, rows k..n-1
    let normSq = 0;
    for (let i = k; i < n; i++) normSq += R[i * n + k] * R[i * n + k];
    const norm = Math.sqrt(normSq);
    if (k === 0) rMax = norm;
    if (!(norm > rankTol * Math.max(rMax, 1e-12))) {
      break;
    }
    rank = k + 1;

    const rkk = R[k * n + k];
    const sign = rkk >= 0 ? 1 : -1;
    const u0 = rkk + sign * norm;
    const v = new Float64Array(n - k);
    v[0] = 1;
    let vNormSq = 1;
    for (let i = k + 1; i < n; i++) {
      const vi = R[i * n + k] / u0;
      v[i - k] = vi;
      vNormSq += vi * vi;
    }
    const beta = 2 / vNormSq;

    // Apply reflection to R[k..n-1, k..n-1]
    for (let j = k; j < n; j++) {
      let dot = 0;
      for (let i = k; i < n; i++) dot += v[i - k] * R[i * n + j];
      const s = beta * dot;
      for (let i = k; i < n; i++) R[i * n + j] -= s * v[i - k];
    }
    // Apply reflection to rhs[k..n-1]
    let dotB = 0;
    for (let i = k; i < n; i++) dotB += v[i - k] * rhs[i];
    const sB = beta * dotB;
    for (let i = k; i < n; i++) rhs[i] -= sB * v[i - k];

    // Recompute remaining column norms accurately
    for (let j = k + 1; j < n; j++) {
      let cn = 0;
      for (let i = k + 1; i < n; i++) cn += R[i * n + j] * R[i * n + j];
      colNormSq[j] = cn;
    }
  }

  // Back-substitution on leading rank x rank upper-triangular block
  const y = new Float64Array(n);
  for (let i = rank - 1; i >= 0; i--) {
    let s = rhs[i];
    for (let j = i + 1; j < rank; j++) s -= R[i * n + j] * y[j];
    const diag = R[i * n + i];
    y[i] = Math.abs(diag) > 1e-15 ? s / diag : 0;
  }

  const x = new Float64Array(n);
  for (let j = 0; j < n; j++) x[perm[j]] = y[j];

  // Explicit residual ||M x - b||_2
  const Mx = matVec(M, x, n, n);
  let resSq = 0;
  for (let i = 0; i < n; i++) {
    const d = Mx[i] - b[i];
    resSq += d * d;
  }
  return { x, rank, residual: Math.sqrt(resSq), normM };
}

/**
 * Damped least-squares (Tikhonov) solve: (M^T M + reg^2 I) x = M^T b.
 * Used as fallback when pivoted QR is rank-deficient or ill-conditioned (commit 282031a).
 */
export function solveDampedNormalEq(M, b, n, damping) {
  const N = new Float64Array(n * n);
  const rhs = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      let s = 0;
      for (let k = 0; k < n; k++) s += M[k * n + i] * M[k * n + j];
      N[i * n + j] = s;
    }
    N[i * n + i] += damping * damping;
    let rb = 0;
    for (let k = 0; k < n; k++) rb += M[k * n + i] * b[k];
    rhs[i] = rb;
  }
  return solveSPD(N, rhs, n);
}

// ---------------------------------------------------------------------------
// Exact Analytical Cable Joint Residual & Derivative (commits c8f9c93 + 89fdcc7)
// ---------------------------------------------------------------------------

/**
 * Evaluate the implicit discrete elastic rod cable joint residual force/torque
 * (3-vector for inextensible `dc = 3`, 6-vector `[fLin, tauLin + tauAng]` for extensible `dc = 6`).
 */
export function rodCableResidual({
  extensible = false,
  pLin = [0, 0, 0],
  qAng = [0, 0, 0, 1],
  qRest = [0, 0, 0, 1],
  rAc = [0, 0, 0],
  vLin = [0, 0, 0],
  vAng = [0, 0, 0],
  aLin = [0, 0, 0],
  aAng = [0, 0, 0],
  keLin = [0, 0, 0],
  kdLin = [0, 0, 0],
  keAng = [0, 0, 0],
  kdAng = [0, 0, 0],
  dt = 1 / 60,
}) {
  const dc = extensible ? 6 : 3;
  const ang = rodAngularMeasure(qAng);
  const ref = rodAngularMeasure(qRest);
  const a0 = rodAngleDelta(ang.alpha, ref.alpha);
  const wTot = [vAng[0] + dt * aAng[0], vAng[1] + dt * aAng[1], vAng[2] + dt * aAng[2]];
  const rateAng = [
    dot3(ang.Jw[0], wTot),
    dot3(ang.Jw[1], wTot),
    dot3(ang.Jw[2], wTot),
  ];
  const fAng = [0, 0, 0];
  for (let i = 0; i < 3; i++) {
    const dEff = kdAng[i] + dt * keAng[i];
    fAng[i] = keAng[i] * a0[i] + dEff * rateAng[i];
  }
  const tauAng = add3(
    add3(scale3(ang.Jw[0], fAng[0]), scale3(ang.Jw[1], fAng[1])),
    scale3(ang.Jw[2], fAng[2]),
  );
  if (dc === 3) {
    return new Float64Array([tauAng[0], tauAng[1], tauAng[2]]);
  }
  const lever = quatRot(qAng, rAc);
  const vTot = [vLin[0] + dt * aLin[0], vLin[1] + dt * aLin[1], vLin[2] + dt * aLin[2]];
  const rateLin = add3(vTot, cross3(lever, wTot));
  const fLin = [0, 0, 0];
  for (let i = 0; i < 3; i++) {
    const dEff = kdLin[i] + dt * keLin[i];
    fLin[i] = keLin[i] * pLin[i] + dEff * rateLin[i];
  }
  const tauLin = cross3(fLin, lever);
  return new Float64Array([
    fLin[0], fLin[1], fLin[2],
    tauLin[0] + tauAng[0], tauLin[1] + tauAng[1], tauLin[2] + tauAng[2],
  ]);
}

/**
 * Exact analytical forward-mode directional derivative of `rodCableResidual`
 * along left-perturbed rotation `q' = normalize(quatMul([0.5 * dtheta, 1], qAng))`.
 * Ported verbatim from steel-metal commit 89fdcc7 (`rod_cable_residual_dtheta`).
 */
export function rodCableResidualDtheta({
  extensible = false,
  pLin = [0, 0, 0],
  qAng = [0, 0, 0, 1],
  qRest = [0, 0, 0, 1],
  rAc = [0, 0, 0],
  vLin = [0, 0, 0],
  vAng = [0, 0, 0],
  aLin = [0, 0, 0],
  aAng = [0, 0, 0],
  keLin = [0, 0, 0],
  kdLin = [0, 0, 0],
  keAng = [0, 0, 0],
  kdAng = [0, 0, 0],
  dt = 1 / 60,
}, dtheta) {
  const dc = extensible ? 6 : 3;
  const t = quatRot(qAng, [0, 0, 1]);
  const dtv = cross3(dtheta, t);
  const denom = 2 * (qAng[3] * qAng[3] + qAng[2] * qAng[2]);
  const ddenom = dtv[2];
  const cr = [-t[1], t[0], 0];
  const dcr = [-dtv[1], dtv[0], 0];
  const c = len3(cr);
  const dCross0 = [t[2], 0, -t[0]];
  const ddCross0 = [dtv[2], 0, -dtv[0]];
  const dCross1 = [0, t[2], -t[1]];
  const ddCross1 = [0, dtv[2], -dtv[1]];

  let bend, dbend, Jw0, dJw0, Jw1, dJw1;
  if (denom > 1e-12 && 2 * c <= 20 * denom) {
    const invD = 1 / denom;
    const dInvD = -ddenom * invD * invD;
    bend = scale3(cr, 2 * invD);
    dbend = add3(scale3(cr, 2 * dInvD), scale3(dcr, 2 * invD));
    Jw0 = add3(scale3(dCross0, 2 * invD), scale3(cr, bend[0] * invD));
    dJw0 = add3(
      add3(scale3(dCross0, 2 * dInvD), scale3(ddCross0, 2 * invD)),
      add3(scale3(cr, dbend[0] * invD + bend[0] * dInvD), scale3(dcr, bend[0] * invD)),
    );
    Jw1 = add3(scale3(dCross1, 2 * invD), scale3(cr, bend[1] * invD));
    dJw1 = add3(
      add3(scale3(dCross1, 2 * dInvD), scale3(ddCross1, 2 * invD)),
      add3(scale3(cr, dbend[1] * invD + bend[1] * dInvD), scale3(dcr, bend[1] * invD)),
    );
  } else {
    const invC = c > 1e-12 ? 1 / c : 0;
    const unit = c > 1e-12 ? scale3(cr, invC) : [1, 0, 0];
    const dcVal = c > 1e-12 ? dot3(unit, dcr) : 0;
    const dunit = c > 1e-12 ? scale3(add3(dcr, scale3(unit, -dcVal)), invC) : [0, 0, 0];
    bend = scale3(unit, 20);
    const gain = 20 / Math.max(c, 1e-3);
    const dgain = c > 1e-3 ? (-gain * dcVal) / c : 0;
    const p00 = 1 - unit[0] * unit[0];
    const p01 = -unit[0] * unit[1];
    const p11 = 1 - unit[1] * unit[1];
    const dp00 = -2 * unit[0] * dunit[0];
    const dp01 = -(dunit[0] * unit[1] + unit[0] * dunit[1]);
    const dp11 = -2 * unit[1] * dunit[1];
    const v0 = add3(scale3(dCross0, p00), scale3(dCross1, p01));
    const dv0 = add3(
      add3(scale3(dCross0, dp00), scale3(ddCross0, p00)),
      add3(scale3(dCross1, dp01), scale3(ddCross1, p01)),
    );
    const v1 = add3(scale3(dCross0, p01), scale3(dCross1, p11));
    const dv1 = add3(
      add3(scale3(dCross0, dp01), scale3(ddCross0, p01)),
      add3(scale3(dCross1, dp11), scale3(ddCross1, p11)),
    );
    Jw0 = scale3(v0, gain);
    dJw0 = add3(scale3(v0, dgain), scale3(dv0, gain));
    Jw1 = scale3(v1, gain);
    dJw1 = add3(scale3(v1, dgain), scale3(dv1, gain));
  }

  let twist, Jw2, dJw2;
  if (denom > 1e-12) {
    const invD = 1 / denom;
    const dInvD = -ddenom * invD * invD;
    twist = Math.atan2(2 * qAng[2] * qAng[3], qAng[3] * qAng[3] - qAng[2] * qAng[2]);
    Jw2 = [t[0] * invD, t[1] * invD, 1];
    dJw2 = [dtv[0] * invD + t[0] * dInvD, dtv[1] * invD + t[1] * dInvD, 0];
  } else {
    const normal = quatRot(qAng, [1, 0, 0]);
    twist = Math.atan2(-normal[1], normal[0]);
    Jw2 = [t[0], t[1], t[2]];
    dJw2 = [dtv[0], dtv[1], dtv[2]];
  }

  const ref = rodAngularMeasure(qRest);
  const a0 = rodAngleDelta([bend[0], bend[1], twist], ref.alpha);
  const dAlpha = [dot3(Jw0, dtheta), dot3(Jw1, dtheta), dot3(Jw2, dtheta)];
  const wTot = [vAng[0] + dt * aAng[0], vAng[1] + dt * aAng[1], vAng[2] + dt * aAng[2]];
  const rateAng = [dot3(Jw0, wTot), dot3(Jw1, wTot), dot3(Jw2, wTot)];
  const dRateAng = [dot3(dJw0, wTot), dot3(dJw1, wTot), dot3(dJw2, wTot)];
  const fAng = [0, 0, 0];
  const dFAng = [0, 0, 0];
  for (let i = 0; i < 3; i++) {
    const dEff = kdAng[i] + dt * keAng[i];
    fAng[i] = keAng[i] * a0[i] + dEff * rateAng[i];
    dFAng[i] = keAng[i] * dAlpha[i] + dEff * dRateAng[i];
  }
  const dTauAng = add3(
    add3(
      add3(scale3(dJw0, fAng[0]), scale3(Jw0, dFAng[0])),
      add3(scale3(dJw1, fAng[1]), scale3(Jw1, dFAng[1])),
    ),
    add3(scale3(dJw2, fAng[2]), scale3(Jw2, dFAng[2])),
  );

  if (dc === 3) {
    return new Float64Array([dTauAng[0], dTauAng[1], dTauAng[2]]);
  }
  const lever = quatRot(qAng, rAc);
  const dlever = cross3(dtheta, lever);
  const vTot = [vLin[0] + dt * aLin[0], vLin[1] + dt * aLin[1], vLin[2] + dt * aLin[2]];
  const rateLin = add3(vTot, cross3(lever, wTot));
  const dRateLin = cross3(dlever, wTot);
  const fLin = [0, 0, 0];
  const dFLin = [0, 0, 0];
  for (let i = 0; i < 3; i++) {
    const dEff = kdLin[i] + dt * keLin[i];
    fLin[i] = keLin[i] * pLin[i] + dEff * rateLin[i];
    dFLin[i] = dEff * dRateLin[i];
  }
  const dTauLin = add3(cross3(dFLin, lever), cross3(fLin, dlever));
  return new Float64Array([
    dFLin[0], dFLin[1], dFLin[2],
    dTauLin[0] + dTauAng[0], dTauLin[1] + dTauAng[1], dTauLin[2] + dTauAng[2],
  ]);
}

/**
 * Exact analytical Jacobians `(dR_dq, dR_dv, dR_da)` of `rodCableResidual` for a cable joint
 * (no finite differences). Each matrix is `dc x dc` row-major (`dc = 3` or `6`).
 */
export function rodCableJacobians(cable) {
  const dc = cable.extensible ? 6 : 3;
  const dt = cable.dt ?? 1 / 60;
  const qAng = cable.qAng ?? [0, 0, 0, 1];
  const rAc = cable.rAc ?? [0, 0, 0];
  const keLin = cable.keLin ?? [0, 0, 0];
  const kdLin = cable.kdLin ?? [0, 0, 0];
  const keAng = cable.keAng ?? [0, 0, 0];
  const kdAng = cable.kdAng ?? [0, 0, 0];

  const dR_dq = new Float64Array(dc * dc);
  const dR_dv = new Float64Array(dc * dc);
  const dR_da = new Float64Array(dc * dc);

  const ang = rodAngularMeasure(qAng);
  const lever = dc === 6 ? quatRot(qAng, rAc) : [0, 0, 0];
  const angOff = dc === 6 ? 3 : 0;

  // dR / dq: linear columns (if extensible) + exact analytical angular columns
  if (dc === 6) {
    for (let k = 0; k < 3; k++) {
      const fL = [k === 0 ? keLin[0] : 0, k === 1 ? keLin[1] : 0, k === 2 ? keLin[2] : 0];
      const tL = cross3(fL, lever);
      dR_dq[0 * dc + k] = fL[0];
      dR_dq[1 * dc + k] = fL[1];
      dR_dq[2 * dc + k] = fL[2];
      dR_dq[3 * dc + k] = tL[0];
      dR_dq[4 * dc + k] = tL[1];
      dR_dq[5 * dc + k] = tL[2];
    }
  }
  for (let a = 0; a < 3; a++) {
    const eAxis = [a === 0 ? 1 : 0, a === 1 ? 1 : 0, a === 2 ? 1 : 0];
    const col = rodCableResidualDtheta(cable, eAxis);
    for (let r = 0; r < dc; r++) {
      dR_dq[r * dc + angOff + a] = col[r];
    }
  }

  // dR / dv (and dR / da = dt * dR / dv)
  for (let k = 0; k < dc; k++) {
    const dvLin = dc === 6 && k < 3 ? [k === 0 ? 1 : 0, k === 1 ? 1 : 0, k === 2 ? 1 : 0] : [0, 0, 0];
    const dvAng = k >= angOff ? [k === angOff ? 1 : 0, k === angOff + 1 ? 1 : 0, k === angOff + 2 ? 1 : 0] : [0, 0, 0];
    const rA = [dot3(ang.Jw[0], dvAng), dot3(ang.Jw[1], dvAng), dot3(ang.Jw[2], dvAng)];
    const fA = [
      (kdAng[0] + dt * keAng[0]) * rA[0],
      (kdAng[1] + dt * keAng[1]) * rA[1],
      (kdAng[2] + dt * keAng[2]) * rA[2],
    ];
    const tA = add3(
      add3(scale3(ang.Jw[0], fA[0]), scale3(ang.Jw[1], fA[1])),
      scale3(ang.Jw[2], fA[2]),
    );
    if (dc === 3) {
      dR_dv[0 * dc + k] = tA[0];
      dR_dv[1 * dc + k] = tA[1];
      dR_dv[2 * dc + k] = tA[2];
    } else {
      const rL = add3(dvLin, cross3(lever, dvAng));
      const fL = [
        (kdLin[0] + dt * keLin[0]) * rL[0],
        (kdLin[1] + dt * keLin[1]) * rL[1],
        (kdLin[2] + dt * keLin[2]) * rL[2],
      ];
      const tL = cross3(fL, lever);
      dR_dv[0 * dc + k] = fL[0];
      dR_dv[1 * dc + k] = fL[1];
      dR_dv[2 * dc + k] = fL[2];
      dR_dv[3 * dc + k] = tL[0] + tA[0];
      dR_dv[4 * dc + k] = tL[1] + tA[1];
      dR_dv[5 * dc + k] = tL[2] + tA[2];
    }
  }
  for (let i = 0; i < dc * dc; i++) dR_da[i] = dt * dR_dv[i];
  return { dR_dq, dR_dv, dR_da };
}

/**
 * Exact analytical VJP for a cable joint residual `R(q, v, a)` given upstream cotangent `dR` (length `dc`).
 * Returns `{ dq, dv, da }` (Float64Arrays of length `dc`), with `dq` in local tangent `[dpLin, dtheta]`
 * for extensible (`dc = 6`) or `[dtheta]` for inextensible (`dc = 3`).
 */
export function rodCableResidualVJP(cable, dR) {
  const dc = cable.extensible ? 6 : 3;
  const { dR_dq, dR_dv, dR_da } = rodCableJacobians(cable);
  return {
    dq: matTVec(dR_dq, dR, dc, dc),
    dv: matTVec(dR_dv, dR, dc, dc),
    da: matTVec(dR_da, dR, dc, dc),
  };
}

// ---------------------------------------------------------------------------
// StepTape Factory & Active-Set Classification
// ---------------------------------------------------------------------------

/**
 * Create a forward-pass endpoint tape object for a single substep.
 *
 * `meta` fields:
 *  - `dt`: substep duration (seconds)
 *  - `nDofs`: number of generalized velocity DOFs
 *  - `nBodies`: number of rigid bodies (optional, default 0)
 *  - `M` or `massDiag`: mass matrix (`nDofs x nDofs` flat) or diagonal (`nDofs`)
 *  - `q0`, `qd0`, `qdFree`, `q1`, `qd1`: generalized positions & velocities
 *  - `kp`, `kd`: optional PD joint stiffness & damping arrays (`nDofs`)
 *  - `targetQ`, `targetQd`, `tau`: optional PD targets & generalized forces (`nDofs`)
 *  - `bodyPoses0`, `bodyVel0`, `bodyPoses1`, `bodyVel1`: optional body snapshots
 *  - `bodyDofOffsets`: optional map from body index -> starting DOF index (default `b * 6`)
 *  - `contacts`: array of contact records `{ normal, t1, t2, J_n, J_t1, J_t2, lambdaN, lambdaT, mu, biasN, biasT, regN, regT, diagN, diagT, dbDq0N, dbDq0T, pinchGroup, loadIndices }`
 *  - `closures`: array of bilateral loop-closure row records `{ J, lambda, bias, reg, diag, dbDq0 }`
 *  - `pinchBlocks`: optional array of pinch block metadata `{ group, contactIndices, reg }`
 *  - `cables`: optional array of cable joint snapshots `{ dofOffset, extensible, pLin, qAng, qRest, rAc, vLin, vAng, aLin, aAng, keLin, kdLin, keAng, kdAng }`
 */
export function createStepTape(meta = {}) {
  const nDofs = meta.nDofs ?? (meta.qd0 ? meta.qd0.length : 0);
  const nBodies = meta.nBodies ?? 0;
  const dt = meta.dt ?? 1 / 60;

  let M;
  if (meta.M) {
    M = Float64Array.from(meta.M);
  } else {
    M = new Float64Array(nDofs * nDofs);
    const diag = meta.massDiag;
    for (let i = 0; i < nDofs; i++) {
      M[i * nDofs + i] = diag ? diag[i] : 1;
    }
  }

  const zeros = () => new Float64Array(nDofs);

  return {
    dt,
    nDofs,
    nBodies,
    M,
    q0: meta.q0 ? Float64Array.from(meta.q0) : zeros(),
    qd0: meta.qd0 ? Float64Array.from(meta.qd0) : zeros(),
    qdFree: meta.qdFree ? Float64Array.from(meta.qdFree) : zeros(),
    q1: meta.q1 ? Float64Array.from(meta.q1) : zeros(),
    qd1: meta.qd1 ? Float64Array.from(meta.qd1) : zeros(),
    kp: meta.kp ? Float64Array.from(meta.kp) : zeros(),
    kd: meta.kd ? Float64Array.from(meta.kd) : zeros(),
    targetQ: meta.targetQ ? Float64Array.from(meta.targetQ) : zeros(),
    targetQd: meta.targetQd ? Float64Array.from(meta.targetQd) : zeros(),
    effortLimit: meta.effortLimit ? Float64Array.from(meta.effortLimit) : zeros(),
    tau: meta.tau ? Float64Array.from(meta.tau) : zeros(),
    bodyPoses0: meta.bodyPoses0 ? Float64Array.from(meta.bodyPoses0) : new Float64Array(nBodies * 7),
    bodyVel0: meta.bodyVel0 ? Float64Array.from(meta.bodyVel0) : new Float64Array(nBodies * 6),
    bodyPoses1: meta.bodyPoses1 ? Float64Array.from(meta.bodyPoses1) : new Float64Array(nBodies * 7),
    bodyVel1: meta.bodyVel1 ? Float64Array.from(meta.bodyVel1) : new Float64Array(nBodies * 6),
    bodyDofOffsets: meta.bodyDofOffsets ? Int32Array.from(meta.bodyDofOffsets) : null,
    contacts: meta.contacts ? meta.contacts.map((c) => ({ ...c })) : [],
    closures: meta.closures ? meta.closures.map((c) => ({ ...c })) : [],
    pinchBlocks: meta.pinchBlocks ? meta.pinchBlocks.map((p) => ({ ...p })) : [],
    cables: meta.cables ? meta.cables.map((c) => ({ ...c })) : [],
    // Optional integration mode: 'semi_implicit' (default: q1 = q0 + dt * qd1) or 'explicit' (q1 = q0 + dt * qd0)
    integrationMode: meta.integrationMode ?? 'semi_implicit',
    // Optional PD mode: 'implicit' (default), 'explicit', or 'scaled' (effort-scaled implicit stiffness)
    pdMode: meta.pdMode ?? 'implicit',
  };
}

/**
 * Assemble the effective free-motion inertia matrix H = M + dt * diag(kd) + dt^2 * diag(kp) + dt * cable_dR_da.
 */
function buildEffectiveMassH(tape) {
  const { nDofs, dt, M, q0, qd0, kp, kd, targetQ, targetQd, effortLimit, cables, pdMode } = tape;
  const H = new Float64Array(M);
  if (pdMode === 'implicit' || pdMode === 'scaled') {
    for (let i = 0; i < nDofs; i++) {
      let driveK = dt * kd[i] + dt * dt * kp[i];
      if (pdMode === 'scaled' && effortLimit[i] > 0 && driveK > 0) {
        const u0 = kp[i] * (targetQ[i] - q0[i] - dt * qd0[i]) + kd[i] * (targetQd[i] - qd0[i]);
        if (Math.abs(u0) > effortLimit[i]) {
          driveK *= effortLimit[i] / Math.abs(u0);
        }
      }
      H[i * nDofs + i] += driveK;
    }
  }
  // Cable joints contribute implicit tangent stiffness H_cable = dt * (dR/da) = dt^2 * (dR/dv)
  // Note: for forward equation M * a + R(q0, v0, a) = tau => (M + dR/da) * a = ...
  // Writing in terms of qd_free = qd0 + dt * a: (M + dR/da) * qd_free = ...
  for (const cable of cables) {
    const off = cable.dofOffset ?? 0;
    const dc = cable.extensible ? 6 : 3;
    const { dR_da } = rodCableJacobians({ ...cable, dt });
    for (let r = 0; r < dc; r++) {
      for (let c = 0; c < dc; c++) {
        H[(off + r) * nDofs + (off + c)] += dR_da[r * dc + c];
      }
    }
  }
  return H;
}

/**
 * Flatten contacts (normal + 2 tangents) and bilateral closures into a unified
 * constraint row list for the implicit active-set adjoint solve.
 */
function flattenConstraintRows(tape, Hinv, opts) {
  const { nDofs, qd1, contacts, closures } = tape;
  const rows = [];
  const contactNormalRowIndex = new Int32Array(contacts.length).fill(-1);

  for (let ci = 0; ci < contacts.length; ci++) {
    const c = contacts[ci];
    const Jn = Float64Array.from(c.J_n ?? new Float64Array(nDofs));
    const Yn = matVec(Hinv, Jn, nDofs, nDofs);
    let diagN = c.diagN;
    if (diagN === undefined) {
      diagN = 0;
      for (let d = 0; d < nDofs; d++) diagN += Jn[d] * Yn[d];
    }
    const nIdx = rows.length;
    contactNormalRowIndex[ci] = nIdx;
    rows.push({
      kind: c.pinchGroup ? ROW_TYPE_PINCH_NORMAL : ROW_TYPE_CONTACT_NORMAL,
      contactIndex: ci,
      pinchGroup: c.pinchGroup ?? 0,
      J: Jn,
      Y: Yn,
      lambda: c.lambdaN ?? 0,
      bias: c.biasN ?? 0,
      reg: c.regN ?? 0,
      diag: diagN,
      dbDq0: c.dbDq0N ? Float64Array.from(c.dbDq0N) : null,
      mu: c.mu ?? 0,
      parentRow: -1,
      siblingOffset: 0,
      loadRows: null,
    });

    const mu = c.mu ?? 0;
    const hasTangents = c.J_t1 && c.J_t2 && (mu > 0 || c.forceTangentRows);
    if (hasTangents) {
      const Jt1 = Float64Array.from(c.J_t1);
      const Jt2 = Float64Array.from(c.J_t2);
      const Yt1 = matVec(Hinv, Jt1, nDofs, nDofs);
      const Yt2 = matVec(Hinv, Jt2, nDofs, nDofs);
      let diagT1 = Array.isArray(c.diagT) ? c.diagT[0] : c.diagT;
      let diagT2 = Array.isArray(c.diagT) ? c.diagT[1] : c.diagT;
      if (diagT1 === undefined) {
        diagT1 = 0;
        for (let d = 0; d < nDofs; d++) diagT1 += Jt1[d] * Yt1[d];
      }
      if (diagT2 === undefined) {
        diagT2 = 0;
        for (let d = 0; d < nDofs; d++) diagT2 += Jt2[d] * Yt2[d];
      }
      const lt = c.lambdaT ?? [0, 0];
      const bt = c.biasT ?? [0, 0];
      const rt = Array.isArray(c.regT) ? c.regT : [c.regT ?? 0, c.regT ?? 0];
      const dbT1 = c.dbDq0T && c.dbDq0T[0] ? Float64Array.from(c.dbDq0T[0]) : null;
      const dbT2 = c.dbDq0T && c.dbDq0T[1] ? Float64Array.from(c.dbDq0T[1]) : null;

      rows.push({
        kind: c.pinchGroup ? ROW_TYPE_PINCH_T1 : ROW_TYPE_FRICTION_T1,
        contactIndex: ci,
        pinchGroup: c.pinchGroup ?? 0,
        J: Jt1,
        Y: Yt1,
        lambda: lt[0] ?? 0,
        bias: bt[0] ?? 0,
        reg: rt[0] ?? 0,
        diag: diagT1,
        dbDq0: dbT1,
        mu,
        parentRow: nIdx,
        siblingOffset: +1,
        loadContactIndices: c.loadIndices ?? null,
        loadRows: null,
      });
      rows.push({
        kind: c.pinchGroup ? ROW_TYPE_PINCH_T2 : ROW_TYPE_FRICTION_T2,
        contactIndex: ci,
        pinchGroup: c.pinchGroup ?? 0,
        J: Jt2,
        Y: Yt2,
        lambda: lt[1] ?? 0,
        bias: bt[1] ?? 0,
        reg: rt[1] ?? 0,
        diag: diagT2,
        dbDq0: dbT2,
        mu,
        parentRow: nIdx,
        siblingOffset: -1,
        loadContactIndices: c.loadIndices ?? null,
        loadRows: null,
      });
    }
  }

  // Resolve pooled patch normal load rows if provided
  for (const r of rows) {
    if (r.loadContactIndices && r.loadContactIndices.length > 0) {
      r.loadRows = r.loadContactIndices
        .map((ci) => contactNormalRowIndex[ci])
        .filter((idx) => idx >= 0);
    } else if (r.parentRow >= 0) {
      r.loadRows = [r.parentRow];
    }
  }

  // Append bilateral loop-closure rows
  for (let li = 0; li < closures.length; li++) {
    const cl = closures[li];
    const Jc = Float64Array.from(cl.J);
    const Yc = matVec(Hinv, Jc, nDofs, nDofs);
    let diagC = cl.diag;
    if (diagC === undefined) {
      diagC = 0;
      for (let d = 0; d < nDofs; d++) diagC += Jc[d] * Yc[d];
    }
    rows.push({
      kind: ROW_TYPE_CLOSURE,
      closureIndex: li,
      pinchGroup: 0,
      J: Jc,
      Y: Yc,
      lambda: cl.lambda ?? 0,
      bias: cl.bias ?? 0,
      reg: cl.reg ?? 0,
      diag: diagC,
      dbDq0: cl.dbDq0 ? Float64Array.from(cl.dbDq0) : null,
      mu: 0,
      parentRow: -1,
      siblingOffset: 0,
      loadRows: null,
    });
  }

  // Classify each row into active-set projection (matching ConstraintSolutionBackward.metal)
  const slideTol = opts.slideTol ?? BACKWARD_DEFAULTS.slideTol;
  const activeTol = opts.activeTol ?? BACKWARD_DEFAULTS.activeTol;
  const implicitReg = opts.contactImplicitReg ?? BACKWARD_DEFAULTS.contactImplicitReg;

  const classifications = new Int32Array(rows.length);
  // Each row projection stores:
  //   impulse: [p_self, p_sib]   -> (1 - p_self) d_lambda_self - p_sib d_lambda_sib
  //   speed:   [s_self, s_sib]   -> + s_self du_self + s_sib du_sib
  //   load:    scalar            -> - load * sum_{k in loadRows} d_lambda_k
  //   reg:     effective regularizer on du
  const proj = new Array(rows.length);

  for (let i = 0; i < rows.length; i++) {
    const r = rows[i];
    if (r.kind === ROW_TYPE_CLOSURE) {
      classifications[i] = ACTIVE_BILATERAL;
      proj[i] = {
        active: true,
        impulse: [1, 0],
        speed: [1, 0],
        load: 0,
        reg: r.reg,
      };
    } else if (r.kind === ROW_TYPE_CONTACT_NORMAL || r.kind === ROW_TYPE_PINCH_NORMAL) {
      const isActive = r.lambda > activeTol;
      classifications[i] = isActive ? ACTIVE_NORMAL : ACTIVE_INACTIVE;
      proj[i] = isActive
        ? {
            active: true,
            impulse: [1, 0],
            speed: [1, 0],
            load: 0,
            reg: r.reg + implicitReg * Math.max(0, r.diag),
          }
        : {
            active: false,
            impulse: [0, 0],
            speed: [0, 0],
            load: 0,
            reg: 0,
          };
    } else if (r.kind === ROW_TYPE_FRICTION_T1 || r.kind === ROW_TYPE_PINCH_T1) {
      const r2 = rows[i + 1];
      let loadN = 0;
      for (const lr of r.loadRows) loadN += Math.max(0, rows[lr].lambda);
      const radius = r.mu * loadN;
      const lx = r.lambda;
      const ly = r2.lambda;
      const mag = Math.hypot(lx, ly);

      // Compute endpoint tangent velocity u_t = J_t * qd1 + bias_t + reg_t * lambda_t
      let u1 = r.bias + r.reg * lx;
      let u2 = r2.bias + r2.reg * ly;
      for (let d = 0; d < nDofs; d++) {
        u1 += r.J[d] * qd1[d];
        u2 += r2.J[d] * qd1[d];
      }

      if (!(radius > activeTol)) {
        classifications[i] = ACTIVE_INACTIVE;
        classifications[i + 1] = ACTIVE_INACTIVE;
        proj[i] = { active: false, impulse: [0, 0], speed: [0, 0], load: 0, reg: 0 };
        proj[i + 1] = { active: false, impulse: [0, 0], speed: [0, 0], load: 0, reg: 0 };
      } else if (mag >= (1 - slideTol) * radius && mag > 1e-12) {
        // Sliding Coulomb friction cone:
        //   Radial projection Jacobian: P_t = (mu * lambda_n / |lambda_t|) * (I - t_hat t_hat^T)
        //   Matching steel-metal `ConstraintSolutionBackward.metal`:
        //     slope = (radius / (radius + h * s + reg * radius)) * (I - u u^T)
        //     loadSlope = mu * u
        //   where u = lambda_t / |lambda_t|, s = max(0, -(u . speed)) or |speed|
        classifications[i] = ACTIVE_SLIDING;
        classifications[i + 1] = ACTIVE_SLIDING;
        const ux = lx / mag;
        const uy = ly / mag;
        const h1 = r.diag > 1e-12 ? 1 / r.diag : 1;
        const h2 = r2.diag > 1e-12 ? 1 / r2.diag : 1;
        const h = 0.5 * (h1 + h2);
        const slideSpeed = Math.max(0, -(ux * u1 + uy * u2));
        const denom = radius + h * slideSpeed + implicitReg * radius;
        const alpha = denom > 1e-15 ? radius / denom : 0;

        // S = alpha * (I - u u^T)
        const s00 = alpha * (1 - ux * ux);
        const s01 = alpha * (-ux * uy);
        const s11 = alpha * (1 - uy * uy);

        // Row i:   (1 - s00) d_lx - s01 d_ly + h * (s00 du1 + s01 du2) - (mu * ux) dN = 0
        // Row i+1: (1 - s11) d_ly - s01 d_lx + h * (s11 du2 + s01 du1) - (mu * uy) dN = 0
        proj[i] = {
          active: true,
          impulse: [s00, s01],
          speed: [h * s00, h * s01],
          load: r.mu * ux,
          reg: r.reg,
        };
        proj[i + 1] = {
          active: true,
          impulse: [s11, s01],
          speed: [h * s11, h * s01],
          load: r.mu * uy,
          reg: r2.reg,
        };
      } else {
        // Sticking friction: 2D tangent equality u_t = 0
        classifications[i] = ACTIVE_STICKING;
        classifications[i + 1] = ACTIVE_STICKING;
        proj[i] = {
          active: true,
          impulse: [1, 0],
          speed: [1, 0],
          load: 0,
          reg: r.reg + implicitReg * Math.max(0, r.diag),
        };
        proj[i + 1] = {
          active: true,
          impulse: [1, 0],
          speed: [1, 0],
          load: 0,
          reg: r2.reg + implicitReg * Math.max(0, r2.diag),
        };
      }
      i++; // advance past T2
    }
  }

  return { rows, proj, classifications };
}

/**
 * Assemble the active-set optimality Jacobian A = dF / dlambda on active rows,
 * equilibrated by row effective mass scales, and solve A^T z = g_lambda with
 * pivoted Householder QR + automatic damped fallback (commit 282031a).
 */
function solveConstraintAdjoint(rows, proj, gLambda, opts) {
  const m = rows.length;
  const activeIndices = [];
  for (let i = 0; i < m; i++) {
    if (proj[i].active) activeIndices.push(i);
  }
  const k = activeIndices.length;
  const zFull = new Float64Array(m);
  if (k === 0) {
    return { z: zFull, activeCount: 0, rank: 0, usedFallback: false, residual: 0 };
  }

  const invMap = new Int32Array(m).fill(-1);
  for (let a = 0; a < k; a++) invMap[activeIndices[a]] = a;

  // Row equilibration scale (sqrt of diagonal mobility)
  const scale = new Float64Array(k);
  for (let a = 0; a < k; a++) {
    const r = rows[activeIndices[a]];
    const d = Math.max(r.diag + proj[activeIndices[a]].reg, 1e-12);
    scale[a] = 1 / Math.sqrt(d);
  }

  // Assemble G_act[a, b] = J_i . Y_j + delta_ij * reg_i
  const nDofs = rows[0].J.length;
  const G = new Float64Array(k * k);
  for (let a = 0; a < k; a++) {
    const ri = rows[activeIndices[a]];
    for (let b = 0; b < k; b++) {
      const rj = rows[activeIndices[b]];
      let s = 0;
      for (let d = 0; d < nDofs; d++) s += ri.J[d] * rj.Y[d];
      if (a === b) s += proj[activeIndices[a]].reg;
      G[a * k + b] = s;
    }
  }

  // Helper to assemble A (with optional extra diagonal fallback regularization on contact/friction rows)
  function assembleAT(extraFallbackReg) {
    const AT = new Float64Array(k * k);
    for (let a = 0; a < k; a++) {
      const i = activeIndices[a];
      const ri = rows[i];
      const pi = proj[i];
      const sibRow = i + ri.siblingOffset;
      const sibA = ri.siblingOffset !== 0 ? invMap[sibRow] : -1;

      const isCF = ri.kind !== ROW_TYPE_CLOSURE;
      const extraRegI = isCF ? extraFallbackReg * Math.max(0, ri.diag) : 0;

      for (let b = 0; b < k; b++) {
        const j = activeIndices[b];
        let val = (i === j ? 1 - pi.impulse[0] : 0) - (j === sibRow && sibA >= 0 ? pi.impulse[1] : 0);
        if (pi.speed[0] !== 0) {
          val += pi.speed[0] * (G[a * k + b] + (a === b ? extraRegI : 0));
        }
        if (pi.speed[1] !== 0 && sibA >= 0) {
          const extraRegSib = isCF ? extraFallbackReg * Math.max(0, rows[sibRow].diag) : 0;
          val += pi.speed[1] * (G[sibA * k + b] + (sibA === b ? extraRegSib : 0));
        }
        if (pi.load !== 0 && ri.loadRows) {
          for (const lr of ri.loadRows) {
            if (lr === j && rows[lr].lambda > (opts.activeTol ?? BACKWARD_DEFAULTS.activeTol)) {
              val -= pi.load;
            }
          }
        }
        // Equilibrated transpose: (D A^T D^-1)[b, a] = A[a, b] * scale[b] / scale[a]
        AT[b * k + a] = val * scale[b] / scale[a];
      }
    }
    return AT;
  }

  const rhsEq = new Float64Array(k);
  let rhsNormSq = 0;
  for (let b = 0; b < k; b++) {
    rhsEq[b] = gLambda[activeIndices[b]] * scale[b];
    rhsNormSq += rhsEq[b] * rhsEq[b];
  }
  const rhsNorm = Math.sqrt(rhsNormSq);
  if (!(rhsNorm > 0)) {
    return { z: zFull, activeCount: k, rank: k, usedFallback: false, residual: 0 };
  }

  const rankTol = opts.rankTol ?? BACKWARD_DEFAULTS.rankTol;
  const residualTol = opts.residualTol ?? BACKWARD_DEFAULTS.residualTol;
  const fallbackReg = opts.fallbackReg ?? BACKWARD_DEFAULTS.fallbackReg;

  const AT = assembleAT(0);
  let sol = solvePivotedQR(AT, rhsEq, k, rankTol);
  let zEq = sol.x;
  let usedFallback = false;

  // Automatic damped QR / Tikhonov fallback if rank-deficient or residual too high (commit 282031a)
  if ((sol.rank < k || sol.residual > residualTol * rhsNorm) && fallbackReg > 0) {
    const ATdamped = assembleAT(fallbackReg);
    const dampedSol = solvePivotedQR(ATdamped, rhsEq, k, rankTol);
    if (dampedSol.rank === k && dampedSol.residual <= sol.residual) {
      zEq = dampedSol.x;
      sol = dampedSol;
      usedFallback = true;
    } else {
      zEq = solveDampedNormalEq(AT, rhsEq, k, Math.sqrt(fallbackReg));
      usedFallback = true;
    }
  }

  for (let a = 0; a < k; a++) {
    zFull[activeIndices[a]] = zEq[a] / scale[a];
  }

  return {
    z: zFull,
    activeCount: k,
    rank: sol.rank,
    usedFallback,
    residual: sol.residual / Math.max(rhsNorm, 1e-12),
  };
}

// ---------------------------------------------------------------------------
// Single-Step Implicit Active-Set Adjoint VJP (`backwardStepCPU`)
// ---------------------------------------------------------------------------

/**
 * Compute exact implicit active-set adjoint VJP for a single recorded substep.
 *
 * @param {object} tape - StepTape created by `createStepTape(...)`
 * @param {object} upstreamGrad - `{ dq1?, dqd1?, dlambda? }`
 * @param {object} [opts] - solver tolerances / fallback options
 * @returns {{
 *   dq0: Float64Array,
 *   dqd0: Float64Array,
 *   dtau: Float64Array,
 *   dTargetQ: Float64Array,
 *   dTargetQd: Float64Array,
 *   dBodyWrench: Float64Array,
 *   dbias: Float64Array,
 *   diagnostics: { activeCount: number, rank: number, usedFallback: boolean, residual: number, classifications: Int32Array }
 * }}
 */
export function backwardStepCPU(tape, upstreamGrad = {}, opts = {}) {
  const { dt, nDofs, nBodies, M, kp, kd, cables, integrationMode, pdMode, bodyDofOffsets } = tape;

  const dq1 = upstreamGrad.dq1 ? Float64Array.from(upstreamGrad.dq1) : new Float64Array(nDofs);
  const dqd1 = upstreamGrad.dqd1 ? Float64Array.from(upstreamGrad.dqd1) : new Float64Array(nDofs);

  const dq0 = new Float64Array(nDofs);
  const dqd0 = new Float64Array(nDofs);
  const dtau = new Float64Array(nDofs);
  const dTargetQ = new Float64Array(nDofs);
  const dTargetQd = new Float64Array(nDofs);
  const dBodyWrench = new Float64Array(nBodies * 6);

  // 1. Pull back through position integration
  //    semi_implicit: q1 = q0 + dt * qd1  =>  dq0 += dq1, dqd1_eff = dqd1 + dt * dq1
  //    explicit:      q1 = q0 + dt * qd0  =>  dq0 += dq1, dqd0 += dt * dq1, dqd1_eff = dqd1
  const dqd1Eff = new Float64Array(dqd1);
  for (let d = 0; d < nDofs; d++) {
    dq0[d] += dq1[d];
    if (integrationMode === 'explicit') {
      dqd0[d] += dt * dq1[d];
    } else {
      dqd1Eff[d] += dt * dq1[d];
    }
  }

  // 2. Build effective mass H and its inverse H^-1
  const H = buildEffectiveMassH(tape);
  const Hinv = new Float64Array(nDofs * nDofs);
  for (let j = 0; j < nDofs; j++) {
    const ej = new Float64Array(nDofs);
    ej[j] = 1;
    const col = solveSPD(H, ej, nDofs);
    for (let i = 0; i < nDofs; i++) Hinv[i * nDofs + j] = col[i];
  }

  // 3. Flatten constraint rows (contacts, friction, pinch blocks, bilateral closures)
  const { rows, proj, classifications } = flattenConstraintRows(tape, Hinv, opts);
  const m = rows.length;

  // Direct cotangent on qd_free from qd1 = qd_free + H^-1 J^T lambda
  const dqdFree = new Float64Array(dqd1Eff);
  const dbias = new Float64Array(m);

  let diagnostics = {
    activeCount: 0,
    rank: 0,
    usedFallback: false,
    residual: 0,
    classifications,
  };

  if (m > 0) {
    // g_lambda = dlambda + J H^-1 dqd1Eff = dlambda + Y^T dqd1Eff
    const gLambda = new Float64Array(m);
    const dlambdaIn = upstreamGrad.dlambda ?? null;
    for (let i = 0; i < m; i++) {
      let s = dlambdaIn && i < dlambdaIn.length ? dlambdaIn[i] : 0;
      const Yi = rows[i].Y;
      for (let d = 0; d < nDofs; d++) s += Yi[d] * dqd1Eff[d];
      gLambda[i] = s;
    }

    const adj = solveConstraintAdjoint(rows, proj, gLambda, opts);
    diagnostics = {
      activeCount: adj.activeCount,
      rank: adj.rank,
      usedFallback: adj.usedFallback,
      residual: adj.residual,
      classifications,
    };

    // Pull back row cotangent speedBar = -(B^T z)_i = -(speed_self * z_i + speed_sib_of_sib * z_sib)
    for (let i = 0; i < m; i++) {
      const pi = proj[i];
      const sib = i + rows[i].siblingOffset;
      let speedBar = -pi.speed[0] * adj.z[i];
      if (rows[i].siblingOffset !== 0 && sib >= 0 && sib < m) {
        speedBar -= proj[sib].speed[1] * adj.z[sib];
      }
      dbias[i] = speedBar;
      if (speedBar !== 0) {
        const Ji = rows[i].J;
        for (let d = 0; d < nDofs; d++) dqdFree[d] += Ji[d] * speedBar;
        if (rows[i].dbDq0) {
          const dbq = rows[i].dbDq0;
          for (let d = 0; d < nDofs; d++) dq0[d] += dbq[d] * speedBar;
        }
      }
    }
  }

  // 4. Pull back through unconstrained free-motion step:
  //    H * qd_free = M * qd0 + dt * (tau + bodyWrench + kp*(targetQ - q0) + kd*targetQd) - dt * R_cable_0
  //    For cable joints, the implicit equation is:
  //      M * (qd_free - qd0)/dt + R_cable(q0, qd0, (qd_free - qd0)/dt) = tau + ...
  //    Differentiating:
  //      H * dqd_free = (M + dR_da - dt * dR_dv) * dqd0 - dt * dR_dq * dq0 + dt * (dtau + ...)
  //    Wait: since dR_da = dt * dR_dv, notice that (M + dR_da - dt * dR_dv) = M!
  //    Let's verify that!
  //      R_cable depends on v_tot = v0 + dt * a = v0 + (qd_free - v0) = qd_free!
  //      So d(v_tot)/dv0 = 0 and d(v_tot)/d(qd_free) = I!
  //      That means M * (qd_free - qd0)/dt + R_cable(q0, qd_free) = tau_ext
  //      => (M + dt * dR/d(qd_free)) * dqd_free = M * dqd0 - dt * (dR/dq0) * dq0 + dt * dtau_ext!
  //      Since dR_da = dt * dR_dv, H = M + dR_da = M + dt * dR_dv is EXACT!
  const w = solveSPD(H, dqdFree, nDofs);

  // dqd0 += M^T * w
  const Mw = matTVec(M, w, nDofs, nDofs);
  const { q0, qd0, qd1, targetQ, targetQd, effortLimit } = tape;
  for (let d = 0; d < nDofs; d++) {
    dqd0[d] += Mw[d];
    dtau[d] += dt * w[d];
    if (pdMode === 'scaled' && effortLimit[d] > 0 && (kp[d] > 0 || kd[d] > 0)) {
      const u0 = kp[d] * (targetQ[d] - q0[d] - dt * qd0[d]) + kd[d] * (targetQd[d] - qd0[d]);
      if (Math.abs(u0) > effortLimit[d]) {
        const driveK = dt * dt * kp[d] + dt * kd[d];
        const scaledK = (driveK * effortLimit[d]) / Math.abs(u0);
        const du0Bar = w[d] * (qd1[d] - qd0[d]) * (scaledK / u0);
        dqd0[d] += scaledK * w[d] - (dt * kp[d] + kd[d]) * du0Bar;
        dTargetQ[d] += kp[d] * du0Bar;
        dTargetQd[d] += kd[d] * du0Bar;
        dq0[d] -= kp[d] * du0Bar;
        continue;
      }
    }
    if (pdMode === 'implicit' || pdMode === 'scaled') {
      dTargetQ[d] += dt * kp[d] * w[d];
      dTargetQd[d] += dt * kd[d] * w[d];
      dq0[d] -= dt * kp[d] * w[d];
    } else {
      dTargetQ[d] += dt * kp[d] * w[d];
      dTargetQd[d] += dt * kd[d] * w[d];
      dq0[d] -= dt * kp[d] * w[d];
      dqd0[d] -= dt * kd[d] * w[d];
    }
  }

  // Pull back cable joints via exact analytical VJP (-dt * (dR/dq0)^T * w)
  for (const cable of cables) {
    const off = cable.dofOffset ?? 0;
    const dc = cable.extensible ? 6 : 3;
    const wSlice = new Float64Array(dc);
    for (let r = 0; r < dc; r++) wSlice[r] = -dt * w[off + r];
    const { dq: dqCable } = rodCableResidualVJP({ ...cable, dt }, wSlice);
    for (let r = 0; r < dc; r++) dq0[off + r] += dqCable[r];
  }

  // Scatter body wrench cotangents (dt * w for each body's 6-DOF slice)
  for (let b = 0; b < nBodies; b++) {
    const off = bodyDofOffsets ? bodyDofOffsets[b] : b * 6;
    if (off < 0 || off + 6 > nDofs) continue;
    for (let k = 0; k < 6; k++) {
      dBodyWrench[b * 6 + k] = dt * w[off + k];
    }
  }

  return {
    dq0,
    dqd0,
    dtau,
    dTargetQ,
    dTargetQd,
    dBodyWrench,
    dbias,
    diagnostics,
  };
}

// ---------------------------------------------------------------------------
// Multi-Step Reverse-Mode Rollout (`backwardRolloutCPU`)
// ---------------------------------------------------------------------------

/**
 * Chain `backwardStepCPU` in reverse from `t = T - 1` down to `0`, propagating
 * state cotangents `(dq, dqd)` and accumulating per-step control/target gradients.
 *
 * @param {object[]} tapes - array of `T` StepTape objects
 * @param {object} terminalGrad - `{ dq?, dqd?, stepGrads?: Array<{ dq?, dqd?, dlambda? }> }`
 * @param {object} [opts]
 */
export function backwardRolloutCPU(tapes, terminalGrad = {}, opts = {}) {
  const T = tapes.length;
  if (T === 0) {
    return {
      dq0: new Float64Array(0),
      dqd0: new Float64Array(0),
      dtau: [],
      dTargetQ: [],
      dTargetQd: [],
      dBodyWrench: [],
      diagnostics: [],
    };
  }

  const nDofs = tapes[T - 1].nDofs;
  let curDq = terminalGrad.dq ? Float64Array.from(terminalGrad.dq) : new Float64Array(nDofs);
  let curDqd = terminalGrad.dqd ? Float64Array.from(terminalGrad.dqd) : new Float64Array(nDofs);
  const stepGrads = terminalGrad.stepGrads ?? null;

  const dtau = new Array(T);
  const dTargetQ = new Array(T);
  const dTargetQd = new Array(T);
  const dBodyWrench = new Array(T);
  const diagnostics = new Array(T);

  for (let t = T - 1; t >= 0; t--) {
    const sg = stepGrads && stepGrads[t] ? stepGrads[t] : null;
    if (sg && sg.dq) {
      for (let d = 0; d < curDq.length; d++) curDq[d] += sg.dq[d];
    }
    if (sg && sg.dqd) {
      for (let d = 0; d < curDqd.length; d++) curDqd[d] += sg.dqd[d];
    }
    const res = backwardStepCPU(
      tapes[t],
      { dq1: curDq, dqd1: curDqd, dlambda: sg ? sg.dlambda : undefined },
      opts,
    );
    curDq = res.dq0;
    curDqd = res.dqd0;
    dtau[t] = res.dtau;
    dTargetQ[t] = res.dTargetQ;
    dTargetQd[t] = res.dTargetQd;
    dBodyWrench[t] = res.dBodyWrench;
    diagnostics[t] = res.diagnostics;
  }

  return {
    dq0: curDq,
    dqd0: curDqd,
    dtau,
    dTargetQ,
    dTargetQd,
    dBodyWrench,
    diagnostics,
  };
}

// ---------------------------------------------------------------------------
// GPU Tape Buffer Layout (`tapeBufferLayout`)
// ---------------------------------------------------------------------------

/**
 * Compute GPU tape & adjoint buffer sizes and WGSL constants for `wgsl/backward.js`.
 *
 * Per-step layout in `tapeF` (f32):
 *   - bodies: `maxBodies * 27` floats (pose, velocity, inverse mass or flags, wrench, pre-step orientation and spin)
 *   - dofs:   `maxDofs * 10` floats (q0, qd0, targetQ, kp, kd, targetQd, qw, flags, qd1, pre-step velocity scale)
 *   - rows:   `maxRows * 22` floats (`maxRows = maxContacts * (angular ? 6 : 3)`, up to 6 rows per contact with
 *             angular friction; per row: dir3, bias, rA3, diag, rB3, lambda, mu, reg, gap slope, flags, armA3, armB3)
 * Per-step layout in `tapeU` (u32):
 *   - header: 4 u32 (rowCount, activeCount, bodyCount, dofCount)
 *   - rowMeta: `maxRows * 4` u32 (bodyA+1, bodyB+1, typeAndClass, parentAndPinch)
 * Adjoint workspace `adjointF` (f32):
 *   - per-DOF cotangents: `maxDofs * 6` (dq, dqd, dtau, dTargetQ, dTargetQd, scratch)
 *   - per-body wrench cotangents: `maxBodies * 6`
 *   - per-row cotangents & projection: `maxRows * ADJ_ROW_STRIDE` (`12`, or `22` with angular friction:
 *     z, speedBar, gLambda, scale, pImp0, pImp1, pSpd0, pSpd1, pLoad, reg, activeIdx, pad, plus angular terms)
 *   - row Jacobians and inverse-mass responses: two maxRows by maxDofs arrays
 *   - per-body pose cotangents and three per-step control gradients per DOF
 *   - dense active-set adjoint matrix workspace: `adjMaxActive * adjMaxActive` (up to 128x128)
 */
export function tapeBufferLayout(
  maxSteps = 64,
  maxContacts = 256,
  maxDofs = 64,
  maxBodies = 64,
  angular = false,
) {
  const steps = Math.max(1, maxSteps | 0);
  const contacts = Math.max(1, maxContacts | 0);
  const dofs = Math.max(1, maxDofs | 0);
  const bodies = Math.max(1, maxBodies | 0);
  const rowsPerContact = angular ? 6 : 3;
  const maxRows = contacts * rowsPerContact;
  const adjMaxActive = Math.min(maxRows, 128);

  const TAPE_BODY_FLOATS = 27;
  const TAPE_DOF_FLOATS = 10;
  const TAPE_ROW_FLOATS = 22;

  const TAPE_OFF_BODIES = 0;
  const TAPE_OFF_DOFS = TAPE_OFF_BODIES + bodies * TAPE_BODY_FLOATS;
  const TAPE_OFF_ROWS = TAPE_OFF_DOFS + dofs * TAPE_DOF_FLOATS;
  const TAPE_STEP_FLOATS = TAPE_OFF_ROWS + maxRows * TAPE_ROW_FLOATS;

  const TAPE_U_HDR = 4;
  const TAPE_U_ROW_STRIDE = 4;
  const TAPE_STEP_UINTS = TAPE_U_HDR + maxRows * TAPE_U_ROW_STRIDE;

  const ADJ_OFF_DQ = 0;
  const ADJ_OFF_DQD = dofs;
  const ADJ_OFF_DTAU = dofs * 2;
  const ADJ_OFF_DTGTQ = dofs * 3;
  const ADJ_OFF_DTGTQD = dofs * 4;
  const ADJ_OFF_SCRATCH = dofs * 5;
  const ADJ_OFF_WRENCH = dofs * 6;
  const ADJ_OFF_ROWS = ADJ_OFF_WRENCH + bodies * 6;
  const ADJ_ROW_STRIDE = angular ? 22 : 12;
  const ADJ_OFF_MAT = ADJ_OFF_ROWS + maxRows * ADJ_ROW_STRIDE;
  const ADJ_OFF_OVERFLOW = ADJ_OFF_MAT + adjMaxActive * adjMaxActive + adjMaxActive * 4;
  const ADJ_OFF_J = ADJ_OFF_OVERFLOW + 8;
  const ADJ_OFF_Y = ADJ_OFF_J + maxRows * dofs;
  const ADJ_OFF_BODY_Q = ADJ_OFF_Y + maxRows * dofs;
  const ADJ_OFF_HISTORY = ADJ_OFF_BODY_Q + bodies * 6;
  const ADJ_TOTAL_FLOATS = ADJ_OFF_HISTORY + steps * dofs * 3;

  const tapeFCount = steps * TAPE_STEP_FLOATS;
  const tapeUCount = steps * TAPE_STEP_UINTS;
  const adjointFCount = ADJ_TOTAL_FLOATS;

  const tapeFBytes = tapeFCount * 4;
  const tapeUBytes = tapeUCount * 4;
  const adjointFBytes = adjointFCount * 4;

  const constants = {
    TAPE_MAX_STEPS: steps,
    TAPE_MAX_CONTACTS: contacts,
    TAPE_MAX_ROWS: maxRows,
    TAPE_CONTACT_STRIDE: rowsPerContact,
    TAPE_MAX_DOFS: dofs,
    TAPE_MAX_BODIES: bodies,
    TAPE_BODY_FLOATS,
    TAPE_DOF_FLOATS,
    TAPE_ROW_FLOATS,
    TAPE_OFF_BODIES,
    TAPE_OFF_DOFS,
    TAPE_OFF_ROWS,
    TAPE_STEP_FLOATS,
    TAPE_U_HDR,
    TAPE_U_ROW_STRIDE,
    TAPE_STEP_UINTS,
    ADJ_MAX_ACTIVE: adjMaxActive,
    ADJ_OFF_DQ,
    ADJ_OFF_DQD,
    ADJ_OFF_DTAU,
    ADJ_OFF_DTGTQ,
    ADJ_OFF_DTGTQD,
    ADJ_OFF_SCRATCH,
    ADJ_OFF_WRENCH,
    ADJ_OFF_ROWS,
    ADJ_ROW_STRIDE,
    ADJ_OFF_MAT,
    ADJ_OFF_OVERFLOW,
    ADJ_OFF_J, ADJ_OFF_Y, ADJ_OFF_BODY_Q, ADJ_OFF_HISTORY,
    F_TAPE_SLIDE_EPS: BACKWARD_DEFAULTS.slideTol,
    F_TAPE_ACTIVE_EPS: BACKWARD_DEFAULTS.activeTol,
    F_TAPE_FALLBACK_REG: BACKWARD_DEFAULTS.fallbackReg,
    F_TAPE_RANK_TOL: BACKWARD_DEFAULTS.rankTol,
  };

  return {
    constants,
    buffers: {
      tapeF: { group: 2, binding: 0, count: tapeFCount, bytes: tapeFBytes },
      tapeU: { group: 2, binding: 1, count: tapeUCount, bytes: tapeUBytes },
      adjointF: { group: 2, binding: 2, count: adjointFCount, bytes: adjointFBytes },
    },
    sizes: {
      tapeFBytes,
      tapeUBytes,
      adjointFBytes,
      totalBytes: tapeFBytes + tapeUBytes + adjointFBytes,
    },
  };
}
