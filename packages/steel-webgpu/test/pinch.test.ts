import { describe, expect, test } from 'vite-plus/test';
import {
  PINCH_DEFAULTS,
  detectPinchBlocksCPU,
  estimateLipschitzCPU,
  frankWolfeHullDistance,
  pinchBufferLayout,
  solvePinchBlockAPGCPU,
  validatePinchBlockConfig,
} from '../src/pinch.js';
import { SceneBuilder } from '../src/builder.js';
import { Sim } from '../src/sim.js';
import { pinchDetectWGSL, pinchSolveHookWGSL, pinchSolveWGSL } from '../src/wgsl/pinch.js';

// Helper: minimal valid steel-webgpu C constants object for WGSL generation tests.
function mockConstants(overrides: Record<string, number> = {}) {
  const layout = pinchBufferLayout(4, 16, 256);
  return {
    NB: 8,
    NBP: 8,
    NBP2: 16,
    NA: 2,
    NAP: 2,
    NL: 4,
    NLP: 4,
    ND: 8,
    NDP: 8,
    MAXC: 256,
    MAXU: 128,
    MAXPATH: 4,
    JM: 3,
    WH: 256,
    AH: 256,
    ROWS: 23,
    PO: 19,
    CO: 19,
    EXTRA: 1,
    PATCH: 1,
    COMPL: 0,
    SLEEP: 0,
    DRIVE_ROWS: 0,
    FUSE_VLIM: 1,
    F_ANCHOR_BETA: 0.2,
    JT_REVOLUTE: 1,
    JT_PRISMATIC: 0,
    JT_BALL: 2,
    JT_FREE: 4,
    JT_D6: 6,
    SF_BODY: 0,
    SF_LINK: 64,
    SF_DOF: 128,
    SU_ART: 0,
    SU_ACON: 16,
    P_BODY: 0,
    S_META: 0,
    S_USTART: 8,
    S_UKEY: 140,
    S_RUNIT: 272,
    A_Q: 0,
    A_QD: 8,
    A_SLP: 16,
    A_LINK: 64,
    A_ULOAD: 1200,
    SG: 1,
    SG32: 1,
    ...layout.constants,
    ...overrides,
  };
}

// Helper: simple uncoupled PGS baseline for convergence comparison against APG.
function solveUncoupledPGS(G: Float64Array, b: Float64Array, mu: number, nContacts: number, iterations: number) {
  const n = 3 * nContacts;
  const x = new Float64Array(n);
  for (let it = 0; it < iterations; it++) {
    for (let c = 0; c < nContacts; c++) {
      const a = 3 * c;
      // Normal update
      let un = b[a];
      for (let j = 0; j < n; j++) un += G[a * n + j] * x[j];
      const gnn = G[a * n + a];
      if (gnn > 1e-20) {
        x[a] = Math.max(0, x[a] - un / gnn);
      }
      // Tangent updates + disk projection
      let ut1 = b[a + 1];
      let ut2 = b[a + 2];
      for (let j = 0; j < n; j++) {
        ut1 += G[(a + 1) * n + j] * x[j];
        ut2 += G[(a + 2) * n + j] * x[j];
      }
      const gt1 = G[(a + 1) * n + (a + 1)];
      const gt2 = G[(a + 2) * n + (a + 2)];
      let t1 = gt1 > 1e-20 ? x[a + 1] - ut1 / gt1 : 0;
      let t2 = gt2 > 1e-20 ? x[a + 2] - ut2 / gt2 : 0;
      const lim = mu * x[a];
      const mag = Math.hypot(t1, t2);
      if (mag > lim && mag > 1e-20) {
        t1 *= lim / mag;
        t2 *= lim / mag;
      }
      x[a + 1] = t1;
      x[a + 2] = t2;
    }
  }
  return x;
}

describe('validatePinchBlockConfig (dda8723 no-silent-downgrade)', () => {
  test('returns inactive without throwing when pinchBlocks is disabled', () => {
    const res = validatePinchBlockConfig({
      pinchBlocks: false,
      contact_compliance: true,
      friction_mode: 'coulomb_newton',
    });
    expect(res.active).toBe(false);
    expect(res.disabledReason).toContain('false');
    expect(res.downgrades).toEqual([]);
  });

  test('accepts valid decoupled Coulomb-disk configuration', () => {
    const res = validatePinchBlockConfig({
      pinchBlocks: true,
      friction_mode: 'fixed_normal',
      contact_compliance: false,
      enable_torsional_rolling_friction: false,
      contact_adhesion: false,
      worldDofs: 64,
      articulationCount: 2,
      hasNonFreeArticulation: true,
    });
    expect(res).toEqual({
      active: true,
      disabledReason: null,
      downgrades: [],
    });
  });

  test('throws on contact_compliance instead of silently disabling', () => {
    expect(() => validatePinchBlockConfig({ pinchBlocks: true, contact_compliance: true })).toThrow(/contact_compliance/i);
    expect(() => validatePinchBlockConfig({ pinch_blocks: true, contactCompliance: true })).toThrow(/contact_compliance/i);
  });

  test('throws on coupled friction modes instead of silently disabling', () => {
    for (const mode of ['bisection', 'bisection_desaxce', 'coulomb_newton']) {
      expect(() => validatePinchBlockConfig({ pinchBlocks: true, friction_mode: mode })).toThrow(/decoupled friction/i);
    }
  });

  test('throws on contact adhesion instead of silently disabling', () => {
    expect(() => validatePinchBlockConfig({ pinchBlocks: true, contact_adhesion: true })).toThrow(/adhesion/i);
  });

  test('throws on angular/torsional friction instead of silently disabling', () => {
    expect(() =>
      validatePinchBlockConfig({
        pinchBlocks: true,
        enable_torsional_rolling_friction: true,
      }),
    ).toThrow(/angular or torsional/i);
  });

  test('throws on articulated contact torsion instead of silently disabling', () => {
    expect(() => validatePinchBlockConfig({ pinchBlocks: true, torsion: true })).toThrow(/torsion/i);
  });

  test('throws when worldDofs exceeds 1024', () => {
    expect(() => validatePinchBlockConfig({ pinchBlocks: true, worldDofs: 2048 })).toThrow(/1024/);
  });

  test('reports explicit topology downgrade when articulation count is insufficient', () => {
    const res = validatePinchBlockConfig({
      pinchBlocks: true,
      articulationCount: 0,
    });
    expect(res.active).toBe(false);
    expect(res.downgrades).toHaveLength(1);
    expect(res.downgrades[0]).toContain('pinchBlocks');
  });
});

describe('pinchBufferLayout', () => {
  test('computes aligned GPU buffer sizes and WGSL constants', () => {
    const layout = pinchBufferLayout(4, 16, 512);
    expect(layout.constants.PINCH_MAX_BLOCKS).toBe(4);
    expect(layout.constants.PINCH_KG).toBe(16);
    expect(layout.constants.PINCH_NB).toBe(48);
    expect(layout.constants.PINCH_GCAP).toBe(4 * 48 * 48);
    expect(layout.buffers.pinchU.binding).toBe(15);
    expect(layout.buffers.pinchF.binding).toBe(16);
    expect(layout.sizes.pinchUBytes % 16).toBe(0);
    expect(layout.sizes.pinchFBytes % 16).toBe(0);
    expect(layout.sizes.totalBytes).toBe(layout.sizes.pinchUBytes + layout.sizes.pinchFBytes);
    expect(layout.sizes.delassusGBytes).toBe(4 * 48 * 48 * 4);
  });

  test('rejects invalid non-positive dimensions', () => {
    expect(() => pinchBufferLayout(0, 16)).toThrow();
    expect(() => pinchBufferLayout(4, 0)).toThrow();
  });
});

describe('detectPinchBlocksCPU', () => {
  test('Frank-Wolfe hull distance distinguishes opposed vs non-opposed normals', () => {
    expect(
      frankWolfeHullDistance([
        [1, 0, 0],
        [-1, 0, 0],
      ]),
    ).toBeLessThan(1e-5);
    // 60-degree angle: midpoint has length cos(30 deg) ~= 0.866 > 0.5
    expect(
      frankWolfeHullDistance([
        [1, 0, 0],
        [0.5, Math.sqrt(3) / 2, 0],
      ]),
    ).toBeGreaterThan(0.8);
    // 3-finger tripod at 120 deg intervals: origin is inside convex hull
    expect(
      frankWolfeHullDistance([
        [1, 0, 0],
        [-0.5, Math.sqrt(3) / 2, 0],
        [-0.5, -Math.sqrt(3) / 2, 0],
      ]),
    ).toBeLessThan(0.1);
  });

  test('detects 1 pinch block for a 2-finger opposed grasp of a light cube', () => {
    const bodies = [
      // 0: light cube (0.05 kg)
      { mass: 0.05, invInertia: 120, com: [0, 0.5, 0], kind: 1, isFree: true },
      // 1: heavy left jaw (2.0 kg, 40:1 mass ratio)
      { mass: 2.0, invInertia: 2.0, com: [-0.15, 0.5, 0], kind: 2, isFree: false },
      // 2: heavy right jaw (2.0 kg)
      { mass: 2.0, invInertia: 2.0, com: [0.15, 0.5, 0], kind: 2, isFree: false },
    ];
    const contacts = [
      {
        bodyA: 1,
        bodyB: 0,
        normal: [1, 0, 0], // points from left jaw to cube
        point: [-0.05, 0.5, 0],
        mu: 0.8,
      },
      {
        bodyA: 2,
        bodyB: 0,
        normal: [-1, 0, 0], // points from right jaw to cube
        point: [0.05, 0.5, 0],
        mu: 0.8,
      },
    ];

    const res = detectPinchBlocksCPU(contacts, bodies);
    expect(res.blocks).toHaveLength(1);
    expect(res.blocks[0].contactIndices).toEqual([0, 1]);
    expect(res.blocks[0].pinchedBodies).toEqual([0]);
    expect(res.blocks[0].rowCount).toBe(6);
    expect(Array.from(res.ownedContacts)).toEqual([1, 1]);
  });

  test('detects 0 pinch blocks for a cube resting on a static floor', () => {
    const bodies = [
      { mass: 0.5, invInertia: 10, com: [0, 0.05, 0], kind: 1, isFree: true },
      { isStatic: true, kind: 0, invMass: 0, invInertia: 0, com: [0, 0, 0] },
    ];
    const contacts = [
      { bodyA: 1, bodyB: 0, normal: [0, 1, 0], point: [-0.05, 0, -0.05], mu: 0.6 },
      { bodyA: 1, bodyB: 0, normal: [0, 1, 0], point: [0.05, 0, -0.05], mu: 0.6 },
      { bodyA: 1, bodyB: 0, normal: [0, 1, 0], point: [-0.05, 0, 0.05], mu: 0.6 },
      { bodyA: 1, bodyB: 0, normal: [0, 1, 0], point: [0.05, 0, 0.05], mu: 0.6 },
    ];

    const res = detectPinchBlocksCPU(contacts, bodies);
    expect(res.blocks).toHaveLength(0);
    expect(Array.from(res.ownedContacts)).toEqual([0, 0, 0, 0]);
  });

  test('detects 0 pinch blocks for non-opposed moving contacts (< 120 deg)', () => {
    const bodies = [
      { mass: 0.05, invInertia: 120, com: [0, 0.5, 0], kind: 1, isFree: true },
      { mass: 2.0, invInertia: 2.0, com: [-0.15, 0.5, 0], kind: 2, isFree: false },
      { mass: 2.0, invInertia: 2.0, com: [-0.1, 0.65, 0], kind: 2, isFree: false },
    ];
    const contacts = [
      { bodyA: 1, bodyB: 0, normal: [1, 0, 0], point: [-0.05, 0.5, 0], mu: 0.8 },
      {
        bodyA: 2,
        bodyB: 0,
        normal: [0.5, -Math.sqrt(3) / 2, 0],
        point: [-0.025, 0.55, 0],
        mu: 0.8,
      },
    ];

    const res = detectPinchBlocksCPU(contacts, bodies);
    expect(res.blocks).toHaveLength(0);
    expect(Array.from(res.ownedContacts)).toEqual([0, 0]);
  });

  test('attaches static floor contact when a pinched free body also touches the ground', () => {
    const bodies = [
      { mass: 0.05, invInertia: 120, com: [0, 0.05, 0], kind: 1, isFree: true },
      { mass: 2.0, invInertia: 2.0, com: [-0.15, 0.05, 0], kind: 2, isFree: false },
      { mass: 2.0, invInertia: 2.0, com: [0.15, 0.05, 0], kind: 2, isFree: false },
      { isStatic: true, kind: 0, invMass: 0, invInertia: 0, com: [0, 0, 0] },
    ];
    const contacts = [
      { bodyA: 1, bodyB: 0, normal: [1, 0, 0], point: [-0.05, 0.05, 0], mu: 0.8 },
      { bodyA: 2, bodyB: 0, normal: [-1, 0, 0], point: [0.05, 0.05, 0], mu: 0.8 },
      { bodyA: 3, bodyB: 0, normal: [0, 1, 0], point: [0, 0, 0], mu: 0.6 },
    ];

    const res = detectPinchBlocksCPU(contacts, bodies);
    expect(res.blocks).toHaveLength(1);
    expect(res.blocks[0].contactIndices).toEqual([0, 1, 2]);
    expect(Array.from(res.ownedContacts)).toEqual([1, 1, 1]);
  });
});

describe('solvePinchBlockAPGCPU', () => {
  // Build exact 6x6 Delassus matrix for a 2-finger opposed pinch grasp of a light cube
  // (cube invMass = invMc, jaws invMass = invMj, symmetric contact arms at +-halfWidth in x).
  function buildOpposedPinchDelassus(invMc: number, invMj: number) {
    // Contact 0 (left jaw -> cube): n0 = (+1, 0, 0), t1_0 = (0, 1, 0), t2_0 = (0, 0, 1)
    // Contact 1 (right jaw -> cube): n1 = (-1, 0, 0), t1_1 = (0, 1, 0), t2_1 = (0, 0, 1)
    // Both share the cube (linear translation along x, y, z) with no net torque when arms are symmetric.
    // G_nn: diag = invMc + invMj; off-diag = -invMc (opposite normals!)
    // G_t1t1: diag = invMc + invMj; off-diag = +invMc (same tangent y!)
    // G_t2t2: diag = invMc + invMj; off-diag = +invMc (same tangent z!)
    const G = new Float64Array(36);
    const diag = invMc + invMj;
    // Contact 0 rows (0, 1, 2) and Contact 1 rows (3, 4, 5)
    G[0 * 6 + 0] = diag;
    G[3 * 6 + 3] = diag;
    G[0 * 6 + 3] = -invMc;
    G[3 * 6 + 0] = -invMc;

    G[1 * 6 + 1] = diag;
    G[4 * 6 + 4] = diag;
    G[1 * 6 + 4] = invMc;
    G[4 * 6 + 1] = invMc;

    G[2 * 6 + 2] = diag;
    G[5 * 6 + 5] = diag;
    G[2 * 6 + 5] = invMc;
    G[5 * 6 + 2] = invMc;
    return G;
  }

  test('solves 40:1 opposed 2-contact pinch grasp under gravity to exact equilibrium and outperforms PGS', () => {
    const mCube = 0.05;
    const mJaw = 2.0;
    const invMc = 1 / mCube; // 20
    const invMj = 1 / mJaw; // 0.5
    const G = buildOpposedPinchDelassus(invMc, invMj);

    // Jaws squeeze inward at 0.2 m/s each (b_n0 = -0.2, b_n1 = -0.2);
    // Gravity pulls cube down along -y during dt = 1/60s: v_y = -g * dt ~= -0.1635 m/s.
    const dt = 1 / 60;
    const vyFree = -9.81 * dt;
    const b = new Float64Array([-0.2, vyFree, 0, -0.2, vyFree, 0]);
    const mu = 0.8;

    const apg = solvePinchBlockAPGCPU(G, b, mu, 2, {
      maxIter: 200,
      tol: PINCH_DEFAULTS.TOL,
    });

    expect(apg.converged).toBe(true);
    expect(apg.lipschitz).toBeGreaterThan(0);

    // Compute post-impulse velocities u = G * lambda + b
    const u = new Float64Array(6);
    for (let i = 0; i < 6; i++) {
      let s = b[i];
      for (let j = 0; j < 6; j++) s += G[i * 6 + j] * apg.lambda[j];
      u[i] = s;
    }

    // 1. Exact equilibrium: both normals and vertical tangents have ~0 post-impulse velocity.
    for (let i = 0; i < 6; i++) {
      expect(Math.abs(u[i])).toBeLessThan(1e-4);
    }

    // 2. Coulomb friction cone & complementarity for each contact.
    for (let c = 0; c < 2; c++) {
      const ln = apg.lambda[3 * c];
      const lt = Math.hypot(apg.lambda[3 * c + 1], apg.lambda[3 * c + 2]);
      expect(ln).toBeGreaterThan(0);
      expect(lt).toBeLessThanOrEqual(mu * ln + 1e-6);
      expect(Math.abs(ln * u[3 * c])).toBeLessThan(1e-4);
    }

    // 3. Exact normal impulse analytical check:
    //    (invMc + invMj) * ln - invMc * ln = 0.2 => invMj * ln = 0.2 => ln = 0.2 * mJaw = 0.4 N*s!
    expect(apg.lambda[0]).toBeCloseTo(0.4, 3);
    expect(apg.lambda[3]).toBeCloseTo(0.4, 3);

    // 4. Exact vertical friction impulse: 2 * lt1 * (invMc + 0.5*invMj) = -vyFree => cube weight supported!
    const expectedLt1 = -vyFree / (2 * invMc + invMj);
    expect(apg.lambda[1]).toBeCloseTo(expectedLt1, 3);
    expect(apg.lambda[4]).toBeCloseTo(expectedLt1, 3);

    // 5. Fast convergence vs uncoupled PGS at the same iteration count:
    const pgsLam = solveUncoupledPGS(G, b, mu, 2, apg.iterations);
    let apgErr = 0;
    let pgsErr = 0;
    for (let i = 0; i < 6; i++) {
      let ua = b[i];
      let up = b[i];
      for (let j = 0; j < 6; j++) {
        ua += G[i * 6 + j] * apg.lambda[j];
        up += G[i * 6 + j] * pgsLam[j];
      }
      apgErr = Math.max(apgErr, Math.abs(ua));
      pgsErr = Math.max(pgsErr, Math.abs(up));
    }
    expect(apgErr).toBeLessThan(1e-4);
    expect(apgErr).toBeLessThan(pgsErr * 0.1);
  });

  test('saturates on Coulomb cone boundary during sliding', () => {
    const G = buildOpposedPinchDelassus(20, 0.5);
    // Gentle squeeze (ln = 0.04 N*s), low mu = 0.1 (max friction = 0.004 N*s), strong downward velocity.
    const b = new Float64Array([-0.02, -0.5, 0, -0.02, -0.5, 0]);
    const mu = 0.1;

    const res = solvePinchBlockAPGCPU(G, b, mu, 2, {
      maxIter: 512,
      tol: PINCH_DEFAULTS.TOL,
    });
    expect(res.converged).toBe(true);
    for (let c = 0; c < 2; c++) {
      const ln = res.lambda[3 * c];
      const lt = Math.hypot(res.lambda[3 * c + 1], res.lambda[3 * c + 2]);
      expect(ln).toBeGreaterThan(0);
      expect(lt).toBeCloseTo(mu * ln, 4);
      // Friction opposes downward (-y) velocity, so lambda_t1 > 0
      expect(res.lambda[3 * c + 1]).toBeGreaterThan(0);
    }
  });

  test('returns zero impulses for separating contacts', () => {
    const G = buildOpposedPinchDelassus(20, 0.5);
    const b = new Float64Array([1.0, 0.5, 0, 1.0, 0.5, 0]);
    const res = solvePinchBlockAPGCPU(G, b, 0.8, 2);
    expect(res.converged).toBe(true);
    for (let i = 0; i < 6; i++) {
      expect(res.lambda[i]).toBe(0);
    }
  });

  test('estimateLipschitzCPU bounds spectral norm and is capped by Gershgorin', () => {
    const G = buildOpposedPinchDelassus(20, 0.5);
    const L = estimateLipschitzCPU(G, 6);
    // Max eigenvalue of G is (invMc + invMj) + invMc = 40.5; Gershgorin bound is also 40.5.
    expect(L).toBeGreaterThanOrEqual(40.0);
    expect(L).toBeLessThanOrEqual(40.5 + 1e-6);
  });
});

describe('WGSL generation (pinchDetectWGSL & pinchSolveWGSL)', () => {
  test('generates valid SG32=1 WGSL with subgroups, 4-subgroup G assembly, and stride-33 SRAM', () => {
    const C = mockConstants({ SG: 1, SG32: 1 });
    const detectCode = pinchDetectWGSL(C);
    const solveCode = pinchSolveWGSL(C);

    for (const code of [detectCode, solveCode]) {
      expect(code).not.toContain('undefined');
      expect(code).not.toContain('NaN');
      expect(code).toContain('enable subgroups;');
      expect(code).toContain('@group(0) @binding(15)');
      expect(code).toContain('@group(0) @binding(16)');
    }

    expect(detectCode).toContain('@workgroup_size(128)');
    expect(detectCode).toContain('const PINCH_NSG: u32 = 4u;');
    expect(detectCode).toContain('fn pinch_detect(');
    expect(detectCode).toContain('PINCH_U_OWNED');
    expect(detectCode).toContain('subgroupExclusiveAdd');

    expect(solveCode).toContain('@workgroup_size(32)');
    expect(solveCode).toContain('fn pinch_solve(');
    expect(solveCode).toContain('subgroupShuffle');
    expect(solveCode).toContain('33u');
    expect(solveCode).toContain('pinch_art_apply');
  });

  test('generates valid SG32=0 scalar/workgroup fallback WGSL without subgroup builtins', () => {
    const C = mockConstants({ SG: 0, SG32: 0 });
    const detectCode = pinchDetectWGSL(C);
    const solveCode = pinchSolveWGSL(C);

    for (const code of [detectCode, solveCode]) {
      expect(code).not.toContain('undefined');
      expect(code).not.toContain('NaN');
      expect(code).not.toContain('enable subgroups');
      expect(code).not.toContain('subgroupShuffle');
      expect(code).not.toContain('subgroupAdd');
      expect(code).not.toContain('subgroupExclusiveAdd');
      expect(code).toContain('@group(0) @binding(15)');
      expect(code).toContain('@group(0) @binding(16)');
    }

    expect(detectCode).toContain('@workgroup_size(32)');
    expect(detectCode).toContain('const PINCH_NSG: u32 = 1u;');
    expect(detectCode).toContain('fn pinch_detect(');

    expect(solveCode).toContain('@workgroup_size(32)');
    expect(solveCode).toContain('fn pinch_solve(');
    expect(solveCode).toContain('33u');
    expect(solveCode).toContain('sDy');
    // Articulated pinch impulse must update A_QDH (consumed by solve) as well as A_QD.
    expect(solveCode).toContain('art[A_QDH + link_dof(l) + r] += dq[r];');
    expect(solveCode).toContain('art[A_QD + link_dof(l) + r] += dq[r];');
  });

  test('pinchSolveHookWGSL generates in-sweep APG hook for SG32=1 and SG32=0', () => {
    const sg1 = pinchSolveHookWGSL(mockConstants({ SG: 1, SG32: 1 }), { hasArt: true, artPar: true, hasPatch: true });
    expect(sg1).not.toContain('undefined');
    expect(sg1).not.toContain('NaN');
    expect(sg1).toContain('fn solve_pinch_blocks(tid: u32, it: u32)');
    expect(sg1).toContain('subgroupShuffle');
    expect(sg1).toContain('load_tw(bs.x)');
    expect(sg1).toContain('add_imp(ba, -f_imp, -cross(ra, f_imp));');
    expect(sg1).toContain('art_contact_impulses_wg(tid)');
    expect(sg1).toContain('add_unit_load(atomicLoad(&sched[S_RUNIT + r]), dl)');

    const sg0 = pinchSolveHookWGSL(mockConstants({ SG: 0, SG32: 0 }), { hasArt: true, artPar: false, hasPatch: false });
    expect(sg0).not.toContain('undefined');
    expect(sg0).not.toContain('NaN');
    expect(sg0).not.toContain('subgroupShuffle');
    expect(sg0).not.toContain('subgroupAdd');
    expect(sg0).toContain('fn solve_pinch_blocks(tid: u32, it: u32)');
    expect(sg0).toContain('pDy');
    expect(sg0).toContain('pRedF');
    expect(sg0).toContain('art_contact_impulses(tid)');
  });
});

function createMockDevice(opts: { sg32?: boolean } = {}) {
  const g = globalThis as Record<string, unknown>;
  g.GPUBufferUsage ??= { STORAGE: 128, COPY_DST: 8, COPY_SRC: 4, UNIFORM: 64, INDIRECT: 256, MAP_READ: 1 };
  g.GPUShaderStage ??= { COMPUTE: 4 };
  const writes: Array<{ label: string; offset: number; byteLength: number }> = [];
  const pipelines: Array<{ label: string; entryPoint: string }> = [];
  const dispatches: string[] = [];
  const features = new Set<string>(opts.sg32 ? ['subgroups'] : []);
  const device = {
    features,
    adapterInfo: opts.sg32 ? { subgroupMinSize: 32, subgroupMaxSize: 32 } : {},
    limits: {
      maxComputeInvocationsPerWorkgroup: 256,
      maxComputeWorkgroupStorageSize: 32768,
      maxStorageBufferBindingSize: 128 * 1024 * 1024,
    },
    queue: {
      writeBuffer(buf: { label?: string }, offset: number, data: ArrayBufferView | ArrayBuffer) {
        writes.push({ label: buf.label ?? '', offset, byteLength: data.byteLength });
      },
      submit() {},
      onSubmittedWorkDone: () => Promise.resolve(),
    },
    createBuffer(desc: { label?: string; size: number }) {
      return { label: desc.label ?? '', size: desc.size, destroy() {} };
    },
    createShaderModule(desc: { label?: string; code: string }) {
      return { label: desc.label ?? '', code: desc.code };
    },
    createBindGroupLayout(desc: unknown) {
      return desc;
    },
    createPipelineLayout(desc: unknown) {
      return desc;
    },
    createBindGroup(desc: unknown) {
      return desc;
    },
    createComputePipeline(desc: { label?: string; compute: { entryPoint: string } }) {
      const p = { label: desc.label ?? '', entryPoint: desc.compute.entryPoint };
      pipelines.push(p);
      return p;
    },
    createCommandEncoder() {
      let curPipe = '';
      return {
        beginComputePass() {
          return {
            setBindGroup() {},
            setPipeline(p: { label: string }) {
              curPipe = p.label;
            },
            dispatchWorkgroups() {
              dispatches.push(curPipe);
            },
            dispatchWorkgroupsIndirect() {
              dispatches.push(curPipe);
            },
            end() {},
          };
        },
        copyBufferToBuffer() {},
        finish() {
          return {};
        },
      };
    },
  };
  return { device: device as unknown as GPUDevice, writes, pipelines, dispatches };
}

function buildGripperScene(opts: { condim?: 3 | 4 | 6; torsionRadius?: number } = {}) {
  const sb = new SceneBuilder();
  sb.addGroundPlane();
  const base = sb.addBody({ mass: 1.0, xform: [0, 0.5, 0, 0, 0, 0, 1] });
  sb.addShapeBox(base, { hx: 0.05, hy: 0.05, hz: 0.05 });
  const jaw = sb.addBody({ mass: 2.0, xform: [0.1, 0.5, 0, 0, 0, 0, 1] });
  sb.addShapeBox(jaw, {
    hx: 0.02,
    hy: 0.05,
    hz: 0.05,
    condim: opts.condim ?? 3,
  });
  sb.addJointFixed(-1, base);
  sb.addJointPrismatic(base, jaw, { axis: [1, 0, 0] });
  const cube = sb.addBody({ mass: 0.05, xform: [0, 0.5, 0, 0, 0, 0, 1] });
  sb.addShapeBox(cube, { hx: 0.04, hy: 0.04, hz: 0.04 });
  sb.addJointFree(cube);
  const built = sb.finalize();
  if (opts.torsionRadius) {
    built.json.shapes.find((s: { body: number }) => s.body === jaw)!.torsion_radius = opts.torsionRadius;
  }
  return built;
}

describe('Sim GPU pinch_blocks wiring and incompatibility guards', () => {
  test('enables pinch_blocks on GPU, dispatches pinchDetect before solve, and resets pinch buffers', () => {
    const { device, writes, dispatches } = createMockDevice({ sg32: true });
    const sim = new Sim(device, buildGripperScene(), {
      substeps: 1,
      iterations: 8,
      solver: { pinch_blocks: true },
    });

    expect(sim.pinchActive).toBe(true);
    expect(sim.pinchStatus.active).toBe(true);
    expect((sim as any).C.PINCH_BLOCKS).toBe(1);
    expect((sim as any).pipes.pinchDetect).toBeDefined();
    expect((sim as any).pipes.pinchSolve).toBeUndefined();

    // step(1) dispatches pinchDetect after prepare and before solveMain.
    sim.step(1);
    const detectIdx = dispatches.indexOf('pinchDetect');
    const solveMainIdx = dispatches.indexOf('solveMain');
    expect(detectIdx).toBeGreaterThan(-1);
    expect(solveMainIdx).toBeGreaterThan(detectIdx);

    // reset() clears both pinchU and pinchF.
    writes.length = 0;
    sim.reset();
    expect(writes.some((w) => w.label === 'pinchU')).toBe(true);
    expect(writes.some((w) => w.label === 'pinchF')).toBe(true);
  });

  test('rejects prepareInterval > 1 when pinch_blocks is active', () => {
    const { device } = createMockDevice();
    expect(
      () =>
        new Sim(device, buildGripperScene(), {
          substeps: 4,
          prepareInterval: 2,
          solver: { pinch_blocks: true },
        }),
    ).toThrow(/pinch_blocks needs prepareInterval = 1/);
  });

  test('rejects Sim.backward() when pinch_blocks is active', async () => {
    const { device } = createMockDevice();
    const sim = new Sim(device, buildGripperScene(), {
      substeps: 1,
      differentiable: true,
      solver: { pinch_blocks: true },
    });
    await expect(sim.backward()).rejects.toThrow(/pinch_blocks not yet supported in GPU backward/);
  });

  test('enforces steel-metal incompatibility guards on Sim construction', () => {
    const { device } = createMockDevice();
    expect(
      () =>
        new Sim(device, buildGripperScene(), {
          solver: { pinch_blocks: true, contact_compliance: true },
        }),
    ).toThrow(/contact_compliance/i);
    expect(
      () =>
        new Sim(device, buildGripperScene(), {
          solver: { pinch_blocks: true, friction_mode: 'coulomb_newton' },
        }),
    ).toThrow(/decoupled friction/i);
    expect(
      () =>
        new Sim(device, buildGripperScene(), {
          solver: { pinch_blocks: true, enable_torsional_rolling_friction: true, friction_anchor_beta: 0 },
        }),
    ).toThrow(/angular or torsional/i);
    expect(
      () =>
        new Sim(device, buildGripperScene({ condim: 4 }), {
          solver: { pinch_blocks: true },
        }),
    ).toThrow(/angular or torsional/i);
    expect(
      () =>
        new Sim(device, buildGripperScene({ torsionRadius: 0.05 }), {
          solver: { pinch_blocks: true },
        }),
    ).toThrow(/torsion/i);
  });

  test('reports structured downgrade when scene has no articulations', () => {
    const { device } = createMockDevice();
    const sb = new SceneBuilder();
    sb.addGroundPlane();
    const b = sb.addBody({ mass: 1.0, xform: [0, 0.5, 0, 0, 0, 0, 1] });
    sb.addShapeBox(b, { hx: 0.1, hy: 0.1, hz: 0.1 });
    sb.addJointFree(b);
    const sim = new Sim(device, sb.finalize(), { solver: { pinch_blocks: true } });
    expect(sim.pinchActive).toBe(false);
    expect(sim.pinchStatus.downgrades).toHaveLength(1);
    expect(sim.pinchStatus.downgrades[0]).toContain('pinchBlocks:');
  });
});

test('a distance joint hands its initial velocity to the articulation state', () => {
  const { device } = createMockDevice();
  const b = new SceneBuilder();
  const bob = b.addBody({ xform: [0, 0, 1.5, 0, 0, 0, 1], mass: 2, twist: [1, 0, 0, 0, 0, 2] });
  b.addJointDistance(-1, bob, { maxDistance: 1, parentXform: [0, 0, 2, 0, 0, Math.SQRT1_2, Math.SQRT1_2] });
  const sim = new Sim(device, b.finalize()) as any;
  // reset() writes this same array.
  const qd = sim.initial.art.slice(sim.layout.A.A_QD, sim.layout.A.A_QD + 6);
  [0, -1, 0, 0, 0, 2].forEach((v, i) => expect(qd[i]).toBeCloseTo(v, 6));
});

describe('loop closures packed by Sim', () => {
  const loopScene = (add: (b: SceneBuilder, tip: number) => void) => {
    const b = new SceneBuilder();
    const arm = b.addBody({ mass: 1 });
    b.addJointRevolute(-1, arm, { axis: [0, 1, 0] });
    const tip = b.addBody({ mass: 1 });
    b.addJointRevolute(arm, tip, { axis: [0, 1, 0] });
    add(b, tip);
    return b.finalize();
  };

  test('a distance loop is a rigid rod or an error, never a silent substitute', () => {
    const { device } = createMockDevice();
    const make = (minDistance: number, maxDistance: number, direct_loop_closure: boolean) =>
      new Sim(
        device,
        loopScene((b, tip) => b.addJointDistance(-1, tip, { minDistance, maxDistance })),
        { solver: { direct_loop_closure } },
      );
    expect(() => make(1, 1, true)).not.toThrow();
    expect(() => make(0.2, 1, true)).toThrow(/equal positive minDistance and maxDistance/);
    expect(() => make(-1, 1, true)).toThrow(/equal positive minDistance and maxDistance/);
    expect(() => make(1, 1, false)).toThrow(/need direct_loop_closure/);
  });

  test('a damped ball loop takes a second dense slot that carries its inertia and damping', () => {
    const { device } = createMockDevice();
    const loop = (extra: object) => {
      const sim = new Sim(
        device,
        loopScene((b, tip) => b.addLoopClosure({ type: 'ball', parent: -1, child: tip, ...extra })),
        { solver: { direct_loop_closure: false } },
      ) as any;
      const o = sim.layout.SF.SF_LOOP * 4;
      return [sim.statF[o + 3], sim.statF[o + 7], sim.statF[o + 11]];
    };
    expect(loop({})).toEqual([0, 0, 0]);
    expect(loop({ relativeInertia: 0.5, relativeDamping: 0.25 })).toEqual([4, 0.5, 0.25]);
  });
});
