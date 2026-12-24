import { describe, expect, it } from 'vite-plus/test';
import {
  ACTIVE_BILATERAL,
  ACTIVE_INACTIVE,
  ACTIVE_NORMAL,
  ACTIVE_SLIDING,
  ACTIVE_STICKING,
  backwardRolloutCPU,
  backwardStepCPU,
  createStepTape,
  rodCableResidual,
  rodCableResidualDtheta,
  rodCableResidualVJP,
  solveSPD,
  tapeBufferLayout,
} from '../src/backward.js';
import { solveClosureBlockCPU } from '../src/closure.js';
import { solvePinchBlockAPGCPU } from '../src/pinch.js';
import { backwardAdjointWGSL, tapeCaptureWGSL } from '../src/wgsl/backward.js';
import { Sim } from '../src/sim.js';

function quatMul(a: number[], b: number[]): number[] {
  return [
    a[3] * b[0] + b[3] * a[0] + (a[1] * b[2] - a[2] * b[1]),
    a[3] * b[1] + b[3] * a[1] + (a[2] * b[0] - a[0] * b[2]),
    a[3] * b[2] + b[3] * a[2] + (a[0] * b[1] - a[1] * b[0]),
    a[3] * b[3] - (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]),
  ];
}

function quatNorm(q: number[]): number[] {
  const l = Math.hypot(q[0], q[1], q[2], q[3]);
  return l > 1e-12 ? [q[0] / l, q[1] / l, q[2] / l, q[3] / l] : [0, 0, 0, 1];
}

// ---------------------------------------------------------------------------
// Test Helpers
// ---------------------------------------------------------------------------

function relErr(a: number, b: number, floor = 1e-6): number {
  return Math.abs(a - b) / Math.max(Math.abs(a), Math.abs(b), floor);
}

function assertCleanWGSL(wgsl: string) {
  expect(wgsl).not.toMatch(/\bundefined\b/);
  expect(wgsl).not.toMatch(/\bNaN\b/);
  expect(wgsl).not.toContain('[object Object]');

  const consts = [...wgsl.matchAll(/^const\s+([A-Za-z0-9_]+)\s*:/gm)].map((m) => m[1]);
  const seen = new Set<string>();
  const dups: string[] = [];
  for (const name of consts) {
    if (seen.has(name)) dups.push(name);
    seen.add(name);
  }
  expect(dups).toEqual([]);

  const code = wgsl.replace(/\/\/[^\n]*/g, '');
  let braces = 0;
  let parens = 0;
  for (const ch of code) {
    if (ch === '{') braces++;
    else if (ch === '}') braces--;
    else if (ch === '(') parens++;
    else if (ch === ')') parens--;
    expect(braces).toBeGreaterThanOrEqual(0);
    expect(parens).toBeGreaterThanOrEqual(0);
  }
  expect(braces).toBe(0);
  expect(parens).toBe(0);
}

/**
 * Forward solver for a single 3D rigid body (6 DOFs: [vx, vy, vz, wx, wy, wz])
 * contacting a horizontal ground plane z = 0 with unilateral normal + Coulomb friction.
 */
function forwardPlaneContactStep(params: {
  dt: number;
  massDiag: number[];
  q0: number[];
  qd0: number[];
  tau: number[];
  mu: number;
  beta?: number;
  kp?: number[];
  kd?: number[];
  targetQ?: number[];
  targetQd?: number[];
}) {
  const { dt, massDiag, q0, qd0, tau, mu, beta = 0 } = params;
  const nDofs = 6;
  const kp = params.kp ?? new Array(nDofs).fill(0);
  const kd = params.kd ?? new Array(nDofs).fill(0);
  const targetQ = params.targetQ ?? new Array(nDofs).fill(0);
  const targetQd = params.targetQd ?? new Array(nDofs).fill(0);

  // Free motion: H * qdFree = M * qd0 + dt * (tau + kp*(targetQ - q0) + kd*targetQd)
  const hDiag = massDiag.map((m, i) => m + dt * kd[i] + dt * dt * kp[i]);
  const qdFree = new Float64Array(nDofs);
  for (let i = 0; i < nDofs; i++) {
    const rhs = massDiag[i] * qd0[i] + dt * (tau[i] + kp[i] * (targetQ[i] - q0[i]) + kd[i] * targetQd[i]);
    qdFree[i] = rhs / hDiag[i];
  }

  // Contact at bottom of sphere of radius 0.5: J_n = [0,0,1, 0,0,0], J_t1 = [1,0,0, 0,-0.5,0], J_t2 = [0,1,0, 0.5,0,0]
  const r = 0.5;
  const J_n = [0, 0, 1, 0, 0, 0];
  const J_t1 = [1, 0, 0, 0, -r, 0];
  const J_t2 = [0, 1, 0, r, 0, 0];

  const phi = q0[2] - r; // signed gap
  const biasN = beta > 0 ? (beta / dt) * phi : 0;
  const dbDq0N = beta > 0 ? [0, 0, beta / dt, 0, 0, 0] : undefined;

  const diagN = 1 / hDiag[2];
  const diagT1 = 1 / hDiag[0] + (r * r) / hDiag[4];
  const diagT2 = 1 / hDiag[1] + (r * r) / hDiag[3];

  // Unilateral normal impulse
  const vnFree = qdFree[2] + biasN;
  const lambdaN = Math.max(0, -vnFree / diagN);

  // Tangent velocity after normal (normal & tangents are decoupled for diagonal mass here)
  const vt1Free = qdFree[0] - r * qdFree[4];
  const vt2Free = qdFree[1] + r * qdFree[3];

  let lt1 = 0;
  let lt2 = 0;
  const radius = mu * lambdaN;
  if (radius > 0) {
    // Exact 2D isotropic/orthotropic friction cone solve (here diagT1 == diagT2 when massDiag[0]==massDiag[1] & Ixx==Iyy)
    const lt1Stick = -vt1Free / diagT1;
    const lt2Stick = -vt2Free / diagT2;
    const magStick = Math.hypot(lt1Stick, lt2Stick);
    if (magStick <= radius) {
      lt1 = lt1Stick;
      lt2 = lt2Stick;
    } else {
      // Exact sliding fixed point: lambda_t = -radius * u_t / |u_t|
      // When diagT1 == diagT2 == dT, u_t is collinear with vtFree!
      const vtMag = Math.hypot(vt1Free, vt2Free);
      lt1 = -(radius * vt1Free) / vtMag;
      lt2 = -(radius * vt2Free) / vtMag;
    }
  }

  const qd1 = new Float64Array(qdFree);
  for (let d = 0; d < nDofs; d++) {
    qd1[d] += (J_n[d] * lambdaN + J_t1[d] * lt1 + J_t2[d] * lt2) / hDiag[d];
  }
  const q1 = new Float64Array(nDofs);
  for (let d = 0; d < nDofs; d++) q1[d] = q0[d] + dt * qd1[d];

  const tape = createStepTape({
    dt,
    nDofs,
    nBodies: 1,
    massDiag,
    q0,
    qd0,
    qdFree,
    q1,
    qd1,
    kp,
    kd,
    targetQ,
    targetQd,
    tau,
    contacts: [
      {
        normal: [0, 0, 1],
        t1: [1, 0, 0],
        t2: [0, 1, 0],
        J_n,
        J_t1,
        J_t2,
        lambdaN,
        lambdaT: [lt1, lt2],
        mu,
        biasN,
        biasT: [0, 0],
        dbDq0N,
      },
    ],
  });

  return { q1, qd1, lambdaN, lambdaT: [lt1, lt2], tape };
}

// ---------------------------------------------------------------------------
// 1. Unilateral Normal Contact (Active vs Inactive)
// ---------------------------------------------------------------------------

describe('backwardStepCPU — unilateral normal contact', () => {
  it('matches central FD for active resting/bouncing contact with Baumgarte bias', () => {
    const base = {
      dt: 0.02,
      massDiag: [2.0, 2.0, 2.0, 0.5, 0.5, 0.5],
      q0: [0.1, -0.2, 0.48, 0, 0, 0],
      qd0: [0.3, -0.4, -1.5, 0.2, -0.1, 0.05],
      tau: [0.5, -0.3, -19.62, 0.1, -0.2, 0.05],
      mu: 0,
      beta: 0.2,
    };
    const weightsQ = [0.7, -0.4, 1.3, 0.2, -0.5, 0.9];
    const weightsQd = [-0.6, 0.8, 1.1, -0.3, 0.4, -0.2];

    const loss = (p: typeof base) => {
      const out = forwardPlaneContactStep(p);
      let L = 0;
      for (let i = 0; i < 6; i++) L += weightsQ[i] * out.q1[i] + weightsQd[i] * out.qd1[i];
      return L;
    };

    const fwd = forwardPlaneContactStep(base);
    expect(fwd.lambdaN).toBeGreaterThan(0);

    const bw = backwardStepCPU(fwd.tape, { dq1: weightsQ, dqd1: weightsQd });
    expect(bw.diagnostics.classifications[0]).toBe(ACTIVE_NORMAL);
    expect(bw.diagnostics.activeCount).toBe(1);

    const eps = 1e-6;
    for (let i = 0; i < 6; i++) {
      const pPlus = { ...base, q0: [...base.q0] };
      const pMinus = { ...base, q0: [...base.q0] };
      pPlus.q0[i] += eps;
      pMinus.q0[i] -= eps;
      const fdQ0 = (loss(pPlus) - loss(pMinus)) / (2 * eps);
      expect(relErr(bw.dq0[i], fdQ0)).toBeLessThan(1e-5);

      const vPlus = { ...base, qd0: [...base.qd0] };
      const vMinus = { ...base, qd0: [...base.qd0] };
      vPlus.qd0[i] += eps;
      vMinus.qd0[i] -= eps;
      const fdQd0 = (loss(vPlus) - loss(vMinus)) / (2 * eps);
      expect(relErr(bw.dqd0[i], fdQd0)).toBeLessThan(1e-5);

      const tPlus = { ...base, tau: [...base.tau] };
      const tMinus = { ...base, tau: [...base.tau] };
      tPlus.tau[i] += eps;
      tMinus.tau[i] -= eps;
      const fdTau = (loss(tPlus) - loss(tMinus)) / (2 * eps);
      expect(relErr(bw.dtau[i], fdTau)).toBeLessThan(1e-5);
      expect(relErr(bw.dBodyWrench[i], fdTau)).toBeLessThan(1e-5);
    }
  });

  it('matches central FD for inactive (separating) contact', () => {
    const base = {
      dt: 0.02,
      massDiag: [2.0, 2.0, 2.0, 0.5, 0.5, 0.5],
      q0: [0, 0, 0.6, 0, 0, 0],
      qd0: [0.3, -0.4, 2.5, 0.1, -0.2, 0.3],
      tau: [0.5, -0.3, -19.62, 0.1, -0.2, 0.05],
      mu: 0.5,
      beta: 0.2,
    };
    const weightsQ = [0.5, -0.2, 0.9, -0.1, 0.3, 0.4];
    const weightsQd = [0.3, 0.7, -0.8, 0.2, -0.4, 0.6];

    const loss = (p: typeof base) => {
      const out = forwardPlaneContactStep(p);
      let L = 0;
      for (let i = 0; i < 6; i++) L += weightsQ[i] * out.q1[i] + weightsQd[i] * out.qd1[i];
      return L;
    };

    const fwd = forwardPlaneContactStep(base);
    expect(fwd.lambdaN).toBe(0);

    const bw = backwardStepCPU(fwd.tape, { dq1: weightsQ, dqd1: weightsQd });
    expect(bw.diagnostics.classifications[0]).toBe(ACTIVE_INACTIVE);
    expect(bw.diagnostics.activeCount).toBe(0);

    const eps = 1e-6;
    for (let i = 0; i < 6; i++) {
      const vPlus = { ...base, qd0: [...base.qd0] };
      const vMinus = { ...base, qd0: [...base.qd0] };
      vPlus.qd0[i] += eps;
      vMinus.qd0[i] -= eps;
      const fdQd0 = (loss(vPlus) - loss(vMinus)) / (2 * eps);
      expect(relErr(bw.dqd0[i], fdQd0)).toBeLessThan(1e-5);
    }
  });
});

// ---------------------------------------------------------------------------
// 2. Sticking vs Sliding Coulomb Friction
// ---------------------------------------------------------------------------

describe('backwardStepCPU — sticking & sliding Coulomb friction', () => {
  it('matches central FD in the sticking friction regime (2D tangent equality)', () => {
    const base = {
      dt: 0.02,
      massDiag: [2.0, 2.0, 2.0, 0.5, 0.5, 0.5],
      q0: [0, 0, 0.5, 0, 0, 0],
      qd0: [0.15, -0.1, -2.0, 0.05, -0.05, 0.2],
      tau: [0.2, -0.1, -19.62, 0.05, -0.05, 0.1],
      mu: 0.8,
      beta: 0,
    };
    const weightsQ = [1.1, -0.7, 0.5, 0.4, -0.9, 0.3];
    const weightsQd = [0.8, 0.6, -0.4, -0.5, 1.2, -0.3];

    const loss = (p: typeof base) => {
      const out = forwardPlaneContactStep(p);
      let L = 0;
      for (let i = 0; i < 6; i++) L += weightsQ[i] * out.q1[i] + weightsQd[i] * out.qd1[i];
      return L;
    };

    const fwd = forwardPlaneContactStep(base);
    expect(Math.hypot(fwd.lambdaT[0], fwd.lambdaT[1])).toBeLessThan(base.mu * fwd.lambdaN);

    const bw = backwardStepCPU(fwd.tape, { dq1: weightsQ, dqd1: weightsQd });
    expect(bw.diagnostics.classifications[0]).toBe(ACTIVE_NORMAL);
    expect(bw.diagnostics.classifications[1]).toBe(ACTIVE_STICKING);
    expect(bw.diagnostics.classifications[2]).toBe(ACTIVE_STICKING);

    const eps = 1e-6;
    for (let i = 0; i < 6; i++) {
      const vPlus = { ...base, qd0: [...base.qd0] };
      const vMinus = { ...base, qd0: [...base.qd0] };
      vPlus.qd0[i] += eps;
      vMinus.qd0[i] -= eps;
      const fdQd0 = (loss(vPlus) - loss(vMinus)) / (2 * eps);
      expect(relErr(bw.dqd0[i], fdQd0)).toBeLessThan(1e-5);

      const tPlus = { ...base, tau: [...base.tau] };
      const tMinus = { ...base, tau: [...base.tau] };
      tPlus.tau[i] += eps;
      tMinus.tau[i] -= eps;
      const fdTau = (loss(tPlus) - loss(tMinus)) / (2 * eps);
      expect(relErr(bw.dtau[i], fdTau)).toBeLessThan(1e-5);
    }
  });

  it('matches central FD in the sliding Coulomb friction regime (radial projection Jacobian)', () => {
    const base = {
      dt: 0.02,
      massDiag: [2.0, 2.0, 2.0, 0.5, 0.5, 0.5],
      q0: [0, 0, 0.5, 0, 0, 0],
      qd0: [3.2, -1.7, -1.2, 0.3, -0.4, 0.2],
      tau: [0.4, -0.2, -19.62, 0.1, -0.1, 0.05],
      mu: 0.3,
      beta: 0,
    };
    const weightsQ = [0.9, -0.5, 0.7, -0.3, 0.8, 0.2];
    const weightsQd = [1.2, -0.9, 0.6, 0.5, -0.7, 0.4];

    const loss = (p: typeof base) => {
      const out = forwardPlaneContactStep(p);
      let L = 0;
      for (let i = 0; i < 6; i++) L += weightsQ[i] * out.q1[i] + weightsQd[i] * out.qd1[i];
      return L;
    };

    const fwd = forwardPlaneContactStep(base);
    const magT = Math.hypot(fwd.lambdaT[0], fwd.lambdaT[1]);
    expect(Math.abs(magT - base.mu * fwd.lambdaN)).toBeLessThan(1e-9);

    const bw = backwardStepCPU(fwd.tape, { dq1: weightsQ, dqd1: weightsQd });
    expect(bw.diagnostics.classifications[0]).toBe(ACTIVE_NORMAL);
    expect(bw.diagnostics.classifications[1]).toBe(ACTIVE_SLIDING);
    expect(bw.diagnostics.classifications[2]).toBe(ACTIVE_SLIDING);

    const eps = 1e-6;
    for (let i = 0; i < 6; i++) {
      const vPlus = { ...base, qd0: [...base.qd0] };
      const vMinus = { ...base, qd0: [...base.qd0] };
      vPlus.qd0[i] += eps;
      vMinus.qd0[i] -= eps;
      const fdQd0 = (loss(vPlus) - loss(vMinus)) / (2 * eps);
      expect(relErr(bw.dqd0[i], fdQd0)).toBeLessThan(1e-4);

      const tPlus = { ...base, tau: [...base.tau] };
      const tMinus = { ...base, tau: [...base.tau] };
      tPlus.tau[i] += eps;
      tMinus.tau[i] -= eps;
      const fdTau = (loss(tPlus) - loss(tMinus)) / (2 * eps);
      expect(relErr(bw.dtau[i], fdTau)).toBeLessThan(1e-4);
    }
  });
});

// ---------------------------------------------------------------------------
// 3. Coupled Pinch Block (2-Finger Opposed Grasp) Implicit Endpoint Adjoint
// ---------------------------------------------------------------------------

describe('backwardStepCPU — coupled pinch block implicit endpoint adjoint', () => {
  /**
   * 2-finger opposed grasp on a 3D object (object: DOFs 0..2 linear xyz; finger L: DOF 3 along +x;
   * finger R: DOF 4 along -x). Two contacts on left (-x) and right (+x) faces with Coulomb friction.
   * Solved via Stage 1 `solvePinchBlockAPGCPU`.
   */
  function forwardPinchGraspStep(qd0: number[], tau: number[], mu: number, dt = 0.01) {
    const nDofs = 5;
    const massDiag = [1.5, 1.5, 1.5, 0.8, 0.8];
    const qdFree = qd0.map((v, i) => v + (dt * tau[i]) / massDiag[i]);

    // Contact 0 (left finger pushing object in +x): J_n0 = [+1, 0, 0, -1, 0]
    // Contact 1 (right finger pushing object in -x): J_n1 = [-1, 0, 0, 0, +1]
    // Tangents along y and z on both faces
    const Jrows = [
      [1, 0, 0, -1, 0], // n0
      [0, 1, 0, 0, 0], // t0_1 (y)
      [0, 0, 1, 0, 0], // t0_2 (z)
      [-1, 0, 0, 0, 1], // n1
      [0, 1, 0, 0, 0], // t1_1 (y)
      [0, 0, 1, 0, 0], // t1_2 (z)
    ];

    const m = 6;
    const G = new Float64Array(m * m);
    const b = new Float64Array(m);
    for (let i = 0; i < m; i++) {
      let bi = 0;
      for (let d = 0; d < nDofs; d++) bi += Jrows[i][d] * qdFree[d];
      b[i] = bi;
      for (let j = 0; j < m; j++) {
        let g = 0;
        for (let d = 0; d < nDofs; d++) g += (Jrows[i][d] * Jrows[j][d]) / massDiag[d];
        G[i * m + j] = g;
      }
    }

    const apg = solvePinchBlockAPGCPU(G, b, mu, 2, {
      maxIter: 800,
      tol: 1e-10,
      creg: new Float64Array(m).fill(1e-4),
    });

    const qd1 = new Float64Array(qdFree);
    for (let i = 0; i < m; i++) {
      for (let d = 0; d < nDofs; d++) {
        qd1[d] += (Jrows[i][d] * apg.lambda[i]) / massDiag[d];
      }
    }

    const tape = createStepTape({
      dt,
      nDofs,
      massDiag,
      qd0,
      qdFree,
      qd1,
      tau,
      pinchBlocks: [{ group: 1, contactIndices: [0, 1] }],
      contacts: [
        {
          J_n: Jrows[0],
          J_t1: Jrows[1],
          J_t2: Jrows[2],
          lambdaN: apg.lambda[0],
          lambdaT: [apg.lambda[1], apg.lambda[2]],
          mu,
          regN: 1e-4,
          regT: [1e-4, 1e-4],
          pinchGroup: 1,
        },
        {
          J_n: Jrows[3],
          J_t1: Jrows[4],
          J_t2: Jrows[5],
          lambdaN: apg.lambda[3],
          lambdaT: [apg.lambda[4], apg.lambda[5]],
          mu,
          regN: 1e-4,
          regT: [1e-4, 1e-4],
          pinchGroup: 1,
        },
      ],
    });

    return { qd1, lambda: apg.lambda, tape };
  }

  it('matches central FD for a coupled 2-finger pinch grasp (sliding & opposed normals)', () => {
    // Fingers squeeze inward (qd0[3]=+2.5, qd0[4]=-2.0), object slides strongly in y/z so friction is sliding
    const qd0 = [0.2, 4.0, -3.0, 2.5, -2.0];
    const tau = [0.1, -0.5, -14.7, 5.0, -4.5];
    const mu = 0.25;
    const weights = [0.8, -1.1, 0.9, 0.5, -0.7];

    const loss = (v0: number[], f: number[]) => {
      const out = forwardPinchGraspStep(v0, f, mu);
      let L = 0;
      for (let i = 0; i < 5; i++) L += weights[i] * out.qd1[i];
      return L;
    };

    const fwd = forwardPinchGraspStep(qd0, tau, mu);
    expect(fwd.lambda[0]).toBeGreaterThan(0.5);
    expect(fwd.lambda[3]).toBeGreaterThan(0.5);

    const bw = backwardStepCPU(fwd.tape, { dqd1: weights });
    expect(bw.diagnostics.activeCount).toBe(6);

    const eps = 1e-4;
    for (let i = 0; i < 5; i++) {
      const vp = [...qd0];
      vp[i] += eps;
      const vm = [...qd0];
      vm[i] -= eps;
      const fdV = (loss(vp, tau) - loss(vm, tau)) / (2 * eps);
      expect(relErr(bw.dqd0[i], fdV, 1e-4)).toBeLessThan(2e-3);

      const tp = [...tau];
      tp[i] += eps;
      const tm = [...tau];
      tm[i] -= eps;
      const fdT = (loss(qd0, tp) - loss(qd0, tm)) / (2 * eps);
      expect(relErr(bw.dtau[i], fdT, 1e-4)).toBeLessThan(2e-3);
    }
  });

  it('activates damped QR fallback cleanly on rank-deficient redundant pinch contacts (commit 282031a)', () => {
    // Two identical normal rows (rank-1 system of size 2) -> rank deficient!
    const tape = createStepTape({
      dt: 0.01,
      nDofs: 2,
      massDiag: [1, 1],
      qd0: [-1, 0],
      qdFree: [-1, 0],
      qd1: [0, 0],
      contacts: [
        { J_n: [1, 0], lambdaN: 0.5, mu: 0, pinchGroup: 1 },
        { J_n: [1, 0], lambdaN: 0.5, mu: 0, pinchGroup: 1 },
      ],
    });
    const bw = backwardStepCPU(tape, { dqd1: [1, 0.5] }, { fallbackReg: 1e-2 });
    expect(bw.diagnostics.usedFallback).toBe(true);
    expect(Number.isFinite(bw.dqd0[0])).toBe(true);
    expect(Number.isFinite(bw.dqd0[1])).toBe(true);
    // Perpendicular DOF 1 is unaffected by the x-normal pinch
    expect(Math.abs(bw.dqd0[1] - 0.5)).toBeLessThan(1e-6);
  });
});

// ---------------------------------------------------------------------------
// 4. Bilateral Loop-Closure Implicit Adjoint (commit 15ddbeb)
// ---------------------------------------------------------------------------

describe('backwardStepCPU — bilateral loop-closure implicit adjoint', () => {
  function forwardClosureStep(params: { dt: number; q0: number[]; qd0: number[]; tau: number[]; targetQ: number[]; targetQd: number[] }) {
    const { dt, q0, qd0, tau, targetQ, targetQd } = params;
    const nDofs = 4;
    const massDiag = [1.2, 0.8, 1.5, 0.9];
    const kp = [10, 12, 8, 15];
    const kd = [1.5, 1.0, 2.0, 1.2];

    const hDiag = massDiag.map((m, i) => m + dt * kd[i] + dt * dt * kp[i]);
    const qdFree = new Float64Array(nDofs);
    for (let i = 0; i < nDofs; i++) {
      qdFree[i] = (massDiag[i] * qd0[i] + dt * (tau[i] + kp[i] * (targetQ[i] - q0[i]) + kd[i] * targetQd[i])) / hDiag[i];
    }

    // Two coupled bilateral loop-closure rows with Baumgarte position stabilization
    const J0 = [1.0, -0.5, 0.3, 0.0];
    const J1 = [0.0, 0.8, -1.0, 0.6];
    const beta = 0.25;
    const reg = 1e-5;
    const b0 = (beta / dt) * (J0[0] * q0[0] + J0[1] * q0[1] + J0[2] * q0[2] + J0[3] * q0[3]);
    const b1 = (beta / dt) * (J1[0] * q0[0] + J1[1] * q0[1] + J1[2] * q0[2] + J1[3] * q0[3]);

    const J = [J0, J1];
    const G = new Float64Array(4);
    const rhs = new Float64Array(2);
    for (let i = 0; i < 2; i++) {
      let r = i === 0 ? b0 : b1;
      for (let d = 0; d < nDofs; d++) r += J[i][d] * qdFree[d];
      rhs[i] = -r;
      for (let j = 0; j < 2; j++) {
        let g = i === j ? reg : 0;
        for (let d = 0; d < nDofs; d++) g += (J[i][d] * J[j][d]) / hDiag[d];
        G[i * 2 + j] = g;
      }
    }

    // Verify Stage 1 `solveClosureBlockCPU` (Float32) matches Float64 `solveSPD` to 1e-6,
    // and use Float64 `solveSPD` for central FD so Float32 quantization doesn't pollute tiny tau grads.
    const cl32 = solveClosureBlockCPU(G, rhs, 2);
    const lam = solveSPD(G, rhs, 2);
    expect(Math.abs(cl32.lambda[0] - lam[0])).toBeLessThan(1e-5);
    expect(Math.abs(cl32.lambda[1] - lam[1])).toBeLessThan(1e-5);

    const qd1 = new Float64Array(qdFree);
    for (let i = 0; i < 2; i++) {
      for (let d = 0; d < nDofs; d++) qd1[d] += (J[i][d] * lam[i]) / hDiag[d];
    }
    const q1 = new Float64Array(nDofs);
    for (let d = 0; d < nDofs; d++) q1[d] = q0[d] + dt * qd1[d];

    const tape = createStepTape({
      dt,
      nDofs,
      massDiag,
      q0,
      qd0,
      qdFree,
      q1,
      qd1,
      kp,
      kd,
      targetQ,
      targetQd,
      tau,
      closures: [
        { J: J0, lambda: lam[0], bias: b0, reg, dbDq0: J0.map((v) => (beta / dt) * v) },
        { J: J1, lambda: lam[1], bias: b1, reg, dbDq0: J1.map((v) => (beta / dt) * v) },
      ],
    });

    return { q1, qd1, tape };
  }

  it('matches central FD across q0, qd0, tau, targetQ, targetQd', () => {
    const base = {
      dt: 0.015,
      q0: [0.3, -0.2, 0.15, -0.4],
      qd0: [0.8, -0.5, 0.6, -0.3],
      tau: [1.2, -0.7, 0.4, -0.9],
      targetQ: [0.5, 0.1, -0.2, 0.3],
      targetQd: [0.2, -0.3, 0.1, 0.4],
    };
    const wQ = [0.6, -0.8, 1.2, -0.4];
    const wQd = [-0.5, 0.9, -0.3, 0.7];

    const loss = (p: typeof base) => {
      const out = forwardClosureStep(p);
      let L = 0;
      for (let i = 0; i < 4; i++) L += wQ[i] * out.q1[i] + wQd[i] * out.qd1[i];
      return L;
    };

    const fwd = forwardClosureStep(base);
    const bw = backwardStepCPU(fwd.tape, { dq1: wQ, dqd1: wQd });
    expect(bw.diagnostics.classifications[0]).toBe(ACTIVE_BILATERAL);
    expect(bw.diagnostics.classifications[1]).toBe(ACTIVE_BILATERAL);

    const eps = 1e-6;
    const fields: Array<[keyof typeof base, Float64Array]> = [
      ['q0', bw.dq0],
      ['qd0', bw.dqd0],
      ['tau', bw.dtau],
      ['targetQ', bw.dTargetQ],
      ['targetQd', bw.dTargetQd],
    ];
    for (const [key, grad] of fields) {
      const arr = base[key] as number[];
      for (let i = 0; i < 4; i++) {
        const pPlus = { ...base, [key]: [...arr] };
        const pMinus = { ...base, [key]: [...arr] };
        (pPlus[key] as number[])[i] += eps;
        (pMinus[key] as number[])[i] -= eps;
        const fd = (loss(pPlus) - loss(pMinus)) / (2 * eps);
        expect(relErr(grad[i], fd)).toBeLessThan(1e-4);
      }
    }
  });
});

// ---------------------------------------------------------------------------
// 5. Extensible & Inextensible Cable Joint Exact Analytical VJP (commit 89fdcc7)
// ---------------------------------------------------------------------------

describe('cable joint exact analytical VJP (commit 89fdcc7)', () => {
  function perturbQuat(q: number[], dtheta: number[]): number[] {
    const dq = [0.5 * dtheta[0], 0.5 * dtheta[1], 0.5 * dtheta[2], 1];
    return quatNorm(quatMul(dq, q));
  }

  it('matches central FD for rodCableResidualDtheta & rodCableResidualVJP (inextensible dc=3)', () => {
    const cable = {
      extensible: false,
      qAng: quatNorm([0.18, -0.24, 0.31, 0.9]),
      qRest: quatNorm([0.05, 0.08, -0.1, 0.99]),
      vAng: [0.6, -0.8, 0.4],
      aAng: [-1.2, 0.7, -0.5],
      keAng: [12.0, 14.0, 5.5],
      kdAng: [0.4, 0.5, 0.25],
      dt: 0.01,
    };

    const eps = 1e-6;
    for (let axis = 0; axis < 3; axis++) {
      const e = [axis === 0 ? 1 : 0, axis === 1 ? 1 : 0, axis === 2 ? 1 : 0];
      const analytic = rodCableResidualDtheta(cable, e);
      const rPlus = rodCableResidual({
        ...cable,
        qAng: perturbQuat(
          cable.qAng,
          e.map((v) => v * eps),
        ),
      });
      const rMinus = rodCableResidual({
        ...cable,
        qAng: perturbQuat(
          cable.qAng,
          e.map((v) => -v * eps),
        ),
      });
      for (let r = 0; r < 3; r++) {
        const fd = (rPlus[r] - rMinus[r]) / (2 * eps);
        expect(relErr(analytic[r], fd)).toBeLessThan(1e-5);
      }
    }

    const dR = [0.7, -0.5, 1.1];
    const vjp = rodCableResidualVJP(cable, dR);
    for (let i = 0; i < 3; i++) {
      const vPlus = [...cable.vAng];
      vPlus[i] += eps;
      const vMinus = [...cable.vAng];
      vMinus[i] -= eps;
      const rP = rodCableResidual({ ...cable, vAng: vPlus });
      const rM = rodCableResidual({ ...cable, vAng: vMinus });
      let fdV = 0;
      for (let r = 0; r < 3; r++) fdV += (dR[r] * (rP[r] - rM[r])) / (2 * eps);
      expect(relErr(vjp.dv[i], fdV)).toBeLessThan(1e-5);
    }
  });

  it('matches central FD for rodCableResidualDtheta & rodCableResidualVJP (extensible dc=6)', () => {
    const cable = {
      extensible: true,
      pLin: [0.03, -0.02, 0.05],
      qAng: quatNorm([0.22, 0.15, -0.19, 0.94]),
      qRest: quatNorm([-0.04, 0.06, 0.03, 0.997]),
      rAc: [0.01, -0.02, 0.12],
      vLin: [0.3, -0.4, 0.2],
      vAng: [-0.5, 0.9, -0.3],
      aLin: [0.8, -0.6, 0.4],
      aAng: [1.1, -0.9, 0.6],
      keLin: [80.0, 75.0, 200.0],
      kdLin: [1.2, 1.1, 2.5],
      keAng: [10.0, 12.0, 6.0],
      kdAng: [0.3, 0.4, 0.2],
      dt: 0.01,
    };

    const eps = 1e-6;
    const dR = [0.4, -0.9, 0.6, 1.2, -0.7, 0.5];
    const vjp = rodCableResidualVJP(cable, dR);

    // Check dpLin (0..2) and dtheta (3..5)
    for (let i = 0; i < 3; i++) {
      const pPlus = [...cable.pLin];
      pPlus[i] += eps;
      const pMinus = [...cable.pLin];
      pMinus[i] -= eps;
      const rP = rodCableResidual({ ...cable, pLin: pPlus });
      const rM = rodCableResidual({ ...cable, pLin: pMinus });
      let fd = 0;
      for (let r = 0; r < 6; r++) fd += (dR[r] * (rP[r] - rM[r])) / (2 * eps);
      expect(relErr(vjp.dq[i], fd)).toBeLessThan(1e-5);

      const e = [i === 0 ? eps : 0, i === 1 ? eps : 0, i === 2 ? eps : 0];
      const qP = rodCableResidual({ ...cable, qAng: perturbQuat(cable.qAng, e) });
      const qM = rodCableResidual({
        ...cable,
        qAng: perturbQuat(
          cable.qAng,
          e.map((x) => -x),
        ),
      });
      let fdTh = 0;
      for (let r = 0; r < 6; r++) fdTh += (dR[r] * (qP[r] - qM[r])) / (2 * eps);
      expect(relErr(vjp.dq[3 + i], fdTh)).toBeLessThan(1e-5);
    }
  });

  it('matches central FD through backwardStepCPU for an implicit extensible cable step', () => {
    const dt = 0.01;
    const massDiag = [0.5, 0.5, 0.5, 0.2, 0.2, 0.2];
    const qRest = quatNorm([0.0, 0.05, -0.05, 0.9975]);
    const rAc = [0.01, -0.015, 0.08];
    const keLin = [60, 60, 150];
    const kdLin = [0.8, 0.8, 1.5];
    const keAng = [8, 9, 4];
    const kdAng = [0.25, 0.3, 0.15];

    // Forward implicit step: M * (qd1 - qd0)/dt + R_cable(pLin, qAng, qd0, (qd1 - qd0)/dt) = tau
    // Since R_cable is affine in qd1 = qd0 + dt * a, solve directly via Newton/linear solve!
    function forwardCableStep(pLin: number[], qAng: number[], qd0: number[], tau: number[]) {
      const cable0 = {
        dofOffset: 0,
        extensible: true,
        pLin,
        qAng,
        qRest,
        rAc,
        vLin: qd0.slice(0, 3),
        vAng: qd0.slice(3, 6),
        aLin: [0, 0, 0],
        aAng: [0, 0, 0],
        keLin,
        kdLin,
        keAng,
        kdAng,
        dt,
      };
      // R_cable(a) = R0 + (dR/da) * a, with a = (qd1 - qd0)/dt
      // => (M + dR/da) * a = tau - R0
      const R0 = rodCableResidual(cable0);
      // Use exact Jacobian from backward.js (linear in a)
      const H = new Float64Array(36);
      for (let i = 0; i < 6; i++) H[i * 6 + i] = massDiag[i];
      // Evaluate dR/da columns by setting unit a
      for (let j = 0; j < 6; j++) {
        const aL = [j === 0 ? 1 : 0, j === 1 ? 1 : 0, j === 2 ? 1 : 0];
        const aA = [j === 3 ? 1 : 0, j === 4 ? 1 : 0, j === 5 ? 1 : 0];
        const Rj = rodCableResidual({ ...cable0, aLin: aL, aAng: aA });
        for (let i = 0; i < 6; i++) H[i * 6 + j] += Rj[i] - R0[i];
      }
      const rhs = new Float64Array(6);
      for (let i = 0; i < 6; i++) rhs[i] = tau[i] - R0[i];
      const a = solveSPD(H, rhs, 6);
      const qd1 = new Float64Array(6);
      for (let i = 0; i < 6; i++) qd1[i] = qd0[i] + dt * a[i];

      const tape = createStepTape({
        dt,
        nDofs: 6,
        massDiag,
        q0: [...pLin, 0, 0, 0],
        qd0,
        qdFree: qd1,
        q1: [pLin[0] + dt * qd1[0], pLin[1] + dt * qd1[1], pLin[2] + dt * qd1[2], dt * qd1[3], dt * qd1[4], dt * qd1[5]],
        qd1,
        tau,
        cables: [{ ...cable0, aLin: Array.from(a.slice(0, 3)), aAng: Array.from(a.slice(3, 6)) }],
      });
      return { qd1, tape };
    }

    const pLin = [0.02, -0.01, 0.03];
    const qAng = quatNorm([0.14, -0.18, 0.12, 0.96]);
    const qd0 = [0.2, -0.3, 0.1, -0.4, 0.5, -0.2];
    const tau = [1.0, -0.8, 0.5, 0.3, -0.4, 0.2];
    const wQd = [0.6, -0.9, 0.4, 1.1, -0.7, 0.5];

    const loss = (p: number[], q: number[], v: number[], f: number[]) => {
      const out = forwardCableStep(p, q, v, f);
      let L = 0;
      for (let i = 0; i < 6; i++) L += wQd[i] * out.qd1[i];
      return L;
    };

    const fwd = forwardCableStep(pLin, qAng, qd0, tau);
    const bw = backwardStepCPU(fwd.tape, { dqd1: wQd });

    const eps = 1e-6;
    for (let i = 0; i < 3; i++) {
      const pp = [...pLin];
      pp[i] += eps;
      const pm = [...pLin];
      pm[i] -= eps;
      const fdP = (loss(pp, qAng, qd0, tau) - loss(pm, qAng, qd0, tau)) / (2 * eps);
      expect(relErr(bw.dq0[i], fdP)).toBeLessThan(1e-4);

      const e = [i === 0 ? eps : 0, i === 1 ? eps : 0, i === 2 ? eps : 0];
      const fdTh =
        (loss(pLin, perturbQuat(qAng, e), qd0, tau) -
          loss(
            pLin,
            perturbQuat(
              qAng,
              e.map((x) => -x),
            ),
            qd0,
            tau,
          )) /
        (2 * eps);
      expect(relErr(bw.dq0[3 + i], fdTh)).toBeLessThan(1e-4);
    }
    for (let i = 0; i < 6; i++) {
      const vp = [...qd0];
      vp[i] += eps;
      const vm = [...qd0];
      vm[i] -= eps;
      const fdV = (loss(pLin, qAng, vp, tau) - loss(pLin, qAng, vm, tau)) / (2 * eps);
      expect(relErr(bw.dqd0[i], fdV)).toBeLessThan(1e-4);

      const tp = [...tau];
      tp[i] += eps;
      const tm = [...tau];
      tm[i] -= eps;
      const fdT = (loss(pLin, qAng, qd0, tp) - loss(pLin, qAng, qd0, tm)) / (2 * eps);
      expect(relErr(bw.dtau[i], fdT)).toBeLessThan(1e-4);
    }
  });
});

// ---------------------------------------------------------------------------
// 6. Multi-Step Rollout Reverse-Mode VJP (`backwardRolloutCPU`)
// ---------------------------------------------------------------------------

describe('backwardRolloutCPU — multi-step reverse-mode VJP', () => {
  it('matches central FD over a 5-step contact + PD rollout', () => {
    const T = 5;
    const dt = 0.02;
    const massDiag = [2.0, 2.0, 2.0, 0.5, 0.5, 0.5];
    const kp = [4, 4, 0, 1, 1, 1];
    const kd = [0.5, 0.5, 0, 0.2, 0.2, 0.2];
    const mu = 0.35;

    const qInit = [0.0, 0.0, 0.5, 0, 0, 0];
    const qdInit = [2.4, -1.2, -1.0, 0.1, -0.2, 0.05];
    const taus = Array.from({ length: T }, (_, t) => [0.3 * (t + 1), -0.2, -19.62, 0.05, -0.05, 0.02]);
    const targetQs = Array.from({ length: T }, (_, t) => [0.2 * t, -0.1 * t, 0.5, 0, 0, 0]);
    const targetQds = Array.from({ length: T }, () => [0.5, -0.3, 0, 0, 0, 0]);

    function runRollout(q0: number[], qd0: number[], tauSeq: number[][], tgtQSeq: number[][]) {
      let q = [...q0];
      let qd = [...qd0];
      const tapes = [];
      for (let t = 0; t < T; t++) {
        const out = forwardPlaneContactStep({
          dt,
          massDiag,
          q0: q,
          qd0: qd,
          tau: tauSeq[t],
          mu,
          kp,
          kd,
          targetQ: tgtQSeq[t],
          targetQd: targetQds[t],
        });
        tapes.push(out.tape);
        q = Array.from(out.q1);
        qd = Array.from(out.qd1);
      }
      return { qEnd: q, qdEnd: qd, tapes };
    }

    const wQ = [1.0, -0.6, 0.4, 0.2, -0.3, 0.5];
    const wQd = [0.7, 0.8, -0.5, -0.4, 0.6, -0.2];

    const loss = (q0: number[], qd0: number[], tauSeq: number[][], tgtQSeq: number[][]) => {
      const { qEnd, qdEnd } = runRollout(q0, qd0, tauSeq, tgtQSeq);
      let L = 0;
      for (let i = 0; i < 6; i++) L += wQ[i] * qEnd[i] + wQd[i] * qdEnd[i];
      return L;
    };

    const fwd = runRollout(qInit, qdInit, taus, targetQs);
    const bw = backwardRolloutCPU(fwd.tapes, { dq: wQ, dqd: wQd });
    expect(bw.dtau).toHaveLength(T);
    expect(bw.dTargetQ).toHaveLength(T);

    const eps = 1e-6;
    for (let i = 0; i < 6; i++) {
      const qp = [...qInit];
      qp[i] += eps;
      const qm = [...qInit];
      qm[i] -= eps;
      expect(relErr(bw.dq0[i], (loss(qp, qdInit, taus, targetQs) - loss(qm, qdInit, taus, targetQs)) / (2 * eps))).toBeLessThan(1e-4);

      const vp = [...qdInit];
      vp[i] += eps;
      const vm = [...qdInit];
      vm[i] -= eps;
      expect(relErr(bw.dqd0[i], (loss(qInit, vp, taus, targetQs) - loss(qInit, vm, taus, targetQs)) / (2 * eps))).toBeLessThan(1e-4);
    }

    // Check per-step control & PD target gradients at step 0 and step T-1
    for (const step of [0, 2, T - 1]) {
      for (const dof of [0, 1, 2]) {
        const tp = taus.map((row) => [...row]);
        tp[step][dof] += eps;
        const tm = taus.map((row) => [...row]);
        tm[step][dof] -= eps;
        const fdTau = (loss(qInit, qdInit, tp, targetQs) - loss(qInit, qdInit, tm, targetQs)) / (2 * eps);
        expect(relErr(bw.dtau[step][dof], fdTau)).toBeLessThan(1e-4);

        const qp = targetQs.map((row) => [...row]);
        qp[step][dof] += eps;
        const qm = targetQs.map((row) => [...row]);
        qm[step][dof] -= eps;
        const fdTgt = (loss(qInit, qdInit, taus, qp) - loss(qInit, qdInit, taus, qm)) / (2 * eps);
        expect(relErr(bw.dTargetQ[step][dof], fdTgt)).toBeLessThan(1e-4);
      }
    }
  });
});

// ---------------------------------------------------------------------------
// 7. GPU Tape Buffer Layout & WGSL Generation
// ---------------------------------------------------------------------------

describe('tapeBufferLayout & WGSL backward kernels', () => {
  it('computes consistent tape buffer layout sizes and constants', () => {
    const layout = tapeBufferLayout(32, 128, 48, 32);
    expect(layout.constants.TAPE_MAX_STEPS).toBe(32);
    expect(layout.constants.TAPE_MAX_CONTACTS).toBe(128);
    expect(layout.constants.TAPE_MAX_ROWS).toBe(384);
    expect(layout.constants.TAPE_MAX_DOFS).toBe(48);
    expect(layout.constants.TAPE_MAX_BODIES).toBe(32);
    expect(layout.sizes.tapeFBytes).toBe(layout.buffers.tapeF.count * 4);
    expect(layout.sizes.tapeUBytes).toBe(layout.buffers.tapeU.count * 4);
    expect(layout.sizes.adjointFBytes).toBe(layout.buffers.adjointF.count * 4);
    expect(layout.sizes.totalBytes).toBe(layout.sizes.tapeFBytes + layout.sizes.tapeUBytes + layout.sizes.adjointFBytes);
  });

  it('keeps the per-step control gradients separate from the contact and pose workspaces', () => {
    const { constants: c, buffers } = tapeBufferLayout(12, 96, 40, 36);
    expect(c.ADJ_MAX_ACTIVE).toBe(128);
    expect(c.ADJ_OFF_Y - c.ADJ_OFF_J).toBe(96 * 3 * 40);
    expect(c.ADJ_OFF_BODY_Q - c.ADJ_OFF_Y).toBe(96 * 3 * 40);
    expect(c.ADJ_OFF_HISTORY - c.ADJ_OFF_BODY_Q).toBe(36 * 6);
    expect(buffers.adjointF.count - c.ADJ_OFF_HISTORY).toBe(12 * 3 * 40);
  });

  it('generates clean WGSL for tapeCaptureWGSL and backwardAdjointWGSL', () => {
    const layout = tapeBufferLayout(16, 64, 32, 16);
    const C = {
      ...layout.constants,
      NB: 16,
      ND: 32,
      ROWS: 24,
      SF_BODY: 0,
      S_RUNIT: 100,
      S_UKEY: 200,
      A_Q: 0,
      A_QD: 32,
      A_TGT: 64,
      A_TGTV: 96,
      WH: 256,
      AH: 256,
    };

    const capture = tapeCaptureWGSL(C);
    const adjoint = backwardAdjointWGSL(C);

    assertCleanWGSL(capture);
    assertCleanWGSL(adjoint);

    // Expected entry points and group(2) tape bindings
    expect(capture).toContain('fn tape_capture_bodies(');
    expect(capture).toContain('fn tape_capture_dofs(');
    expect(capture).toContain('fn tape_capture_rows(');
    expect(capture).toContain('@group(2) @binding(0) var<storage, read_write> tapeF');
    expect(capture).toContain('@group(2) @binding(1) var<storage, read_write> tapeU');

    expect(adjoint).toContain('fn backward_classify_rows(');
    expect(adjoint).toContain('fn backward_solve_adjoint(');
    expect(adjoint).toContain('fn backward_pullback_dofs(');
    expect(adjoint).toContain('@group(2) @binding(2) var<storage, read_write> adjointF');
    expect(adjoint).toContain('F_TAPE_FALLBACK_REG');
    // Cross-lane storageBarrier() handoffs on adjointF
    expect(adjoint.match(/storageBarrier\(\);\s*\n\s*workgroupBarrier\(\);/g)?.length ?? 0).toBeGreaterThanOrEqual(4);
    // Active constraint overflow reporting (> ADJ_MAX_ACTIVE)
    expect(adjoint).toContain('ADJ_OFF_OVERFLOW');
    expect(adjoint).toContain('if (totalAct > ADJ_MAX_ACTIVE)');
    // Exact articulated effective-mass solve from per-substep taped state + drive effort-limit saturation
    expect(capture).toContain('let qIdx = select(d, qs + (d - d0), linkIdx < NL);');
    expect(capture).toContain('tapeF[off + 0u] = art[A_Q + qIdx];');
    // Ball / free joint pre-step quaternion scalar component qw captured & restored before art_fk + art_factor
    expect(capture).toContain('art[A_Q + qs + nd]');
    expect(adjoint).toContain('if (jt == JT_BALL || jt == JT_FREE || jt == JT_DISTANCE)');
    expect(adjoint).toContain('art[A_Q + qs + n] = tapeF[tape_dof_offset(step, d0) + 6u];');
    expect(adjoint).toContain('art[A_TGT + d] = tapeF[off + 2u];');
    expect(adjoint).toContain('art_fk(a);');
    expect(adjoint).toContain('art_factor(a);');
    expect(adjoint).toContain('art_solve_gen(a, &rhs, &w);');
    expect(adjoint).toContain('if (abs(ti) > dr.w)');
    // Row-drive scenes (DRIVE_ROWS: 1) capture post-solve row saturation and compile backward with DRIVE_ROWS: 2u
    const captureRowDrive = tapeCaptureWGSL({ ...C, DRIVE_ROWS: 1 });
    expect(captureRowDrive).toContain('abs(art[A_DRV + idx]) >= mx * (1.0 - 1e-5)');
    const adjointRowDrive = backwardAdjointWGSL({ ...C, DRIVE_ROWS: 1 });
    expect(adjointRowDrive).toContain('const DRIVE_ROWS: u32 = 2u;');
    expect(adjointRowDrive).toContain('if (DRIVE_ROWS == 2u)');
    expect(adjointRowDrive).toContain('if (art[A_DRV + d] < 0.5)');
    // Pre-clamp contact overflow, articulated-contact, joint-limit, velocity-limit, and joint-friction rejection
    expect(capture).toContain('art[A_LIM + 2u * idx] > 0.0 || art[A_LIM + 2u * idx + 1u] > 0.0');
    expect(capture).toContain('let vlg = art[A_VLG + idx];');
    expect(capture).toContain('pv.y > 0.0 || (JFL == 1u && loadCoef > 0.0) || abs(art[A_FRIC + idx]) > 0.0');
    expect(adjoint).toContain('adjointF[ADJ_OFF_OVERFLOW + 2u]');
    expect(adjoint).toContain('adjointF[ADJ_OFF_OVERFLOW + 1u] = 1.0;');
    expect(adjoint).toContain('adjointF[ADJ_OFF_OVERFLOW + 3u] = 1.0;');
    expect(adjoint).toContain('adjointF[ADJ_OFF_OVERFLOW + 4u] = 1.0;');
    expect(adjoint).toContain('adjointF[ADJ_OFF_OVERFLOW + 5u] = 1.0;');
    // All ADJ_OFF_OVERFLOW writes are single-writer (tid == 0u in backward_solve_adjoint), never in backward_pullback_dofs.
    const pullbackSection = adjoint.slice(adjoint.indexOf('fn backward_pullback_dofs('));
    expect(pullbackSection).not.toContain('ADJ_OFF_OVERFLOW');
  });

  it('rejects incomplete backward passes on tape step, contact, active-row, articulated-contact, loop-closure, mimic, joint-limit, velocity-limit, and friction overflows', async () => {
    const layout = tapeBufferLayout(4, 32, 4, 4);
    const makeMockSim = (
      tapeOverflowed: boolean,
      overflowActiveRows: number,
      artContactFlag = 0,
      contactTapeOverflow = 0,
      jointLimitFlag = 0,
      C: Record<string, number> = { NLOOP: 0, NCLOS: 0, NMIMIC: 0 },
      velocityLimitFlag = 0,
      jointFrictionFlag = 0,
      patchFrictionFlag = 0,
      selfContactFlag = 0,
    ) => {
      const outF = new Float32Array(layout.sizes.adjointFBytes / 4);
      outF[layout.constants.ADJ_OFF_OVERFLOW] = overflowActiveRows;
      outF[layout.constants.ADJ_OFF_OVERFLOW + 1] = artContactFlag;
      outF[layout.constants.ADJ_OFF_OVERFLOW + 2] = contactTapeOverflow;
      outF[layout.constants.ADJ_OFF_OVERFLOW + 3] = jointLimitFlag;
      outF[layout.constants.ADJ_OFF_OVERFLOW + 4] = velocityLimitFlag;
      outF[layout.constants.ADJ_OFF_OVERFLOW + 5] = jointFrictionFlag;
      outF[layout.constants.ADJ_OFF_OVERFLOW + 6] = patchFrictionFlag;
      outF[layout.constants.ADJ_OFF_OVERFLOW + 7] = selfContactFlag;
      return {
        differentiable: true,
        tapeLayout: layout,
        tapeSteps: 4,
        tapeOverflowed,
        C,
        NB: 4,
        NA: 1,
        ND: 4,
        scene: { json: { fps: 60 } },
        opts: { substeps: 1 },
        solver: { contact_compliance: false },
        params: [{ group: {} }],
        buffers: { adjointF: {} },
        tapeCtrlRing: [{ buf: {}, adjGroup2: {} }],
        diffPipes: {
          adjGroup0: {},
          prepareTree: { pipeline: {} },
          rowsTree: { pipeline: {} },
          tangentTree: { pipeline: {} },
          integrateBody: { pipeline: {} },
          dynamicsBody: { pipeline: {} },
          classify: { pipeline: {} },
          solveAdj: { pipeline: {} },
          pullDofs: { pipeline: {} },
        },
        device: {
          queue: {
            writeBuffer() {},
            submit() {},
            async onSubmittedWorkDone() {},
          },
          createCommandEncoder() {
            return {
              beginComputePass() {
                return {
                  setBindGroup() {},
                  setPipeline() {},
                  dispatchWorkgroups() {},
                  end() {},
                };
              },
              finish() {
                return {};
              },
            };
          },
        },
        async read() {
          return outF.buffer;
        },
      };
    };

    // Rollout one substep beyond tape capacity must reject.
    const simTapeOv = makeMockSim(true, 0);
    await expect(Sim.prototype.backward.call(simTapeOv, { dJointQd: [1, 0, 0, 0] })).rejects.toThrow(/tape capacity exceeded/i);

    // 130 active rows (> ADJ_MAX_ACTIVE=128) must reject instead of returning truncated gradients.
    const simActOv = makeMockSim(false, 130);
    await expect(Sim.prototype.backward.call(simActOv, { dJointQd: [1, 0, 0, 0] })).rejects.toThrow(/active constraint overflow.*130/i);

    // Pre-clamp contact tape overflow (e.g. 2 contacts > maxTapeContacts=1) must reject.
    const simContactOv = makeMockSim(false, 0, 0, 2);
    await expect(Sim.prototype.backward.call(simContactOv, { dBodyQd: [0, 0, 1, 0, 0, 0] })).rejects.toThrow(/contact tape overflow/i);

    // An articulated contact without a link mapping must reject instead of returning unconstrained gradients.
    const simArtContact = makeMockSim(false, 0, 1, 0);
    await expect(Sim.prototype.backward.call(simArtContact, { dJointQd: [1, 0, 0, 0] })).rejects.toThrow(/articulated bodies/i);

    // Loop closures (dense NLOOP or direct NCLOS) must reject explicitly instead of returning unconstrained gradients.
    const simLoop = makeMockSim(false, 0, 0, 0, 0, { NLOOP: 1, NCLOS: 0 });
    await expect(Sim.prototype.backward.call(simLoop, { dJointQd: [1, 0, 0, 0] })).rejects.toThrow(/loop closures/i);
    const simDirectClos = makeMockSim(false, 0, 0, 0, 0, { NLOOP: 0, NCLOS: 1 });
    await expect(Sim.prototype.backward.call(simDirectClos, { dJointQd: [1, 0, 0, 0] })).rejects.toThrow(/loop closures/i);

    // Active joint limit, velocity limit, joint friction, and mimic joints must reject explicitly.
    const simJointLim = makeMockSim(false, 0, 0, 0, 1);
    await expect(Sim.prototype.backward.call(simJointLim, { dJointQd: [1, 0, 0, 0] })).rejects.toThrow(/active joint limits/i);
    const simVelLim = makeMockSim(false, 0, 0, 0, 0, { NLOOP: 0, NCLOS: 0, NMIMIC: 0 }, 1, 0);
    await expect(Sim.prototype.backward.call(simVelLim, { dJointQd: [1, 0, 0, 0] })).rejects.toThrow(/active velocity limits/i);
    const simFric = makeMockSim(false, 0, 0, 0, 0, { NLOOP: 0, NCLOS: 0, NMIMIC: 0 }, 0, 1);
    await expect(Sim.prototype.backward.call(simFric, { dJointQd: [1, 0, 0, 0] })).rejects.toThrow(/joint friction/i);
    const simPatch = makeMockSim(false, 0, 0, 0, 0, { NLOOP: 0, NCLOS: 0, NMIMIC: 0 }, 0, 0, 1);
    await expect(Sim.prototype.backward.call(simPatch, { dJointQd: [1, 0, 0, 0] })).rejects.toThrow(/friction_anchor_beta to 0/i);
    const simMimic = makeMockSim(false, 0, 0, 0, 0, { NLOOP: 0, NCLOS: 0, NMIMIC: 1 });
    await expect(Sim.prototype.backward.call(simMimic, { dJointQd: [1, 0, 0, 0] })).rejects.toThrow(/mimic joints/i);
    const simHertz = makeMockSim(false, 0, 0, 0, 0, { NLOOP: 0, NCLOS: 0, NMIMIC: 0, HERTZ: 1 });
    await expect(Sim.prototype.backward.call(simHertz, { dJointQd: [1, 0, 0, 0] })).rejects.toThrow(/contact_hertz/i);
    for (const [flags, name] of [
      [{ VELITERS: 2 }, /velocity_iterations/],
      [{ HAS_CABLES: 1 }, /cables/],
      [{ SLEEP: 1 }, /enable_sleeping/],
      [{ FMODE: 1 }, /friction_mode/],
      [{ TORS: 1 }, /torsion_radius/],
      [{ PYRAMID: 1, ANG_ART: 1 }, /pyramidal/],
    ] as const) {
      const sim = makeMockSim(false, 0, 0, 0, 0, { NLOOP: 0, NCLOS: 0, NMIMIC: 0, ...flags });
      await expect(Sim.prototype.backward.call(sim, { dJointQd: [1, 0, 0, 0] })).rejects.toThrow(name);
    }
    const simCompliant = { ...makeMockSim(false, 0), solver: { contact_compliance: true } };
    await expect(Sim.prototype.backward.call(simCompliant, { dJointQd: [1, 0, 0, 0] })).rejects.toThrow(/contact_compliance/);
    const simBounce = { ...makeMockSim(false, 0, 0, 0, 0, { REST: 1 }), scene: { json: { fps: 60, shapes: [{ restitution: 0.5 }] } } };
    await expect(Sim.prototype.backward.call(simBounce, { dJointQd: [1, 0, 0, 0] })).rejects.toThrow(/restitution/);
    const simSelf = makeMockSim(false, 0, 0, 0, 0, { NLOOP: 0, NCLOS: 0, NMIMIC: 0 }, 0, 0, 0, 1);
    await expect(Sim.prototype.backward.call(simSelf, { dJointQd: [1, 0, 0, 0] })).rejects.toThrow(/links of one articulation/);
    const simScaled = makeMockSim(false, 0, 0, 0, 0, { NLOOP: 0, NCLOS: 0, NMIMIC: 0, DRIVE_SCALED: 1 });
    await expect(Sim.prototype.backward.call(simScaled, { dJointQd: [1, 0, 0, 0] })).rejects.toThrow(/drive_mode="scaled"/i);

    // Unconstrained (or inactive-limit) rollout succeeds cleanly.
    const simOk = makeMockSim(false, 0, 0, 0, 0);
    const res = await Sim.prototype.backward.call(simOk, { dJointQd: [1, 0, 0, 0] });
    expect(res.steps).toBe(4);

    // Articulations under gravity route through the tree pullback, also for nonconstant mass.
    const PRISMATIC = 0,
      REVOLUTE = 1,
      BALL = 2,
      FIXED = 3,
      FREE = 4;
    const run = (links: Array<[type: number, parent: number]>, steps: number) =>
      Sim.prototype.backward.call(
        { ...makeMockSim(false, 0), scene: { json: { fps: 60, gravity: [0, 0, -9.81] } }, links: links.map(([type, parent]) => ({ type, parent })) },
        { dJointQd: [1, 0, 0, 0] },
        { steps },
      );
    const poseDependent: Array<Array<[number, number]>> = [
      [
        [REVOLUTE, -1],
        [REVOLUTE, 0],
      ],
      [
        [PRISMATIC, -1],
        [REVOLUTE, 0],
      ],
      [
        [REVOLUTE, -1],
        [FIXED, 0],
        [PRISMATIC, 1],
      ],
      [
        [FREE, -1],
        [REVOLUTE, 0],
      ],
      [[BALL, -1]],
    ];
    for (const links of poseDependent) expect((await run(links, 4)).steps).toBe(4);

    // Constant mass matrix: a lone revolute on a fixed base (one step) and prismatic trees (any length).
    expect(
      (
        await run(
          [
            [FIXED, -1],
            [REVOLUTE, 0],
            [FIXED, 1],
          ],
          1,
        )
      ).steps,
    ).toBe(1);
    expect(
      (
        await run(
          [
            [REVOLUTE, -1],
            [REVOLUTE, -1],
          ],
          1,
        )
      ).steps,
    ).toBe(1);
    expect(
      (
        await run(
          [
            [PRISMATIC, -1],
            [PRISMATIC, 0],
          ],
          4,
        )
      ).steps,
    ).toBe(4);
    expect((await run([[REVOLUTE, -1]], 4)).controls).toHaveLength(4);
  });

  it('prismatic body joint force gradient scales inversely with body mass (2 kg => dt / 2)', () => {
    const dt = 0.01;
    const tape = createStepTape({
      dt,
      nDofs: 1,
      massDiag: [2.0],
      qd0: [0],
      qdFree: [0],
      qd1: [0],
    });
    const res = backwardStepCPU(tape, { dqd1: new Float64Array([1.0]) });
    expect(res.dtau[0]).toBeCloseTo(dt / 2.0, 10);
    expect(res.dqd0[0]).toBeCloseTo(1.0, 10);
  });
});
