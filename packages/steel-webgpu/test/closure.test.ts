import { describe, expect, test } from 'vite-plus/test';
import {
  CLOSURE_KIND,
  CLOSURE_RANK_FLOOR,
  CLOSURE_SMALL_BLOCK_MAX,
  buildClosurePlan,
  evaluateClosureSleep,
  factorClosureBlockCPU,
  shouldSkipSleepingClosure,
  shouldVetoClosureSleep,
  solveClosureBlockCPU,
} from '../src/closure.js';
import { CLOSURE_HELPERS, CLOSURE_USES, closureBuildWGSL, closureSolveWGSL, closureWGSL } from '../src/wgsl/closure.js';
import { prepareWGSL } from '../src/wgsl/prepare.js';
import { solveWGSL } from '../src/wgsl/solve.js';
import { BUFFER_NAMES } from '../src/wgsl/common.js';

function makeBaseC(planConstants: Record<string, number> = {}) {
  return {
    NB: 8,
    NA: 2,
    NL: 6,
    ND: 12,
    NDA: 12,
    JDIM: 36,
    JM: 6,
    MAXPATH: 6,
    MAXLP: 6,
    WH: 64,
    AH: 64,
    SLEEP: 1,
    F_SLEEP_LIN: 0.05,
    F_SLEEP_ANG: 0.15,
    DRIVE_ROWS: 0,
    FUSE_VLIM: 1,
    JFL: 0,
    JT_REVOLUTE: 1,
    JT_PRISMATIC: 0,
    JT_BALL: 2,
    JT_FREE: 4,
    JT_D6: 6,
    SF_BODY: 0,
    SF_LINK: 64,
    SF_DOF: 100,
    SF_CLOS: 200,
    SU_ART: 0,
    SU_ACON: 8,
    SU_CLOS: 16,
    SU_CBLK: 64,
    SU_CORD: 128,
    S_UFF: 32,
    A_Q: 0,
    A_QD: 16,
    A_QDH: 32,
    A_TGT: 48,
    A_TGTV: 64,
    A_JF: 80,
    A_JFL: 96,
    A_BF: 112,
    A_SLP: 180,
    A_LINK: 240,
    A_CLOS_J: 2000,
    A_CLOS_Y: 2500,
    A_CLOS_RHS: 3000,
    A_CLOS_LAM: 3100,
    A_CLOS_VLAM: 3200,
    A_CLOS_G: 3300,
    A_CLOS_BASIS: 4000,
    A_CLOS_WARM: 4500,
    A_CLOS_SKIP: 4600,
    A_CLOS_FACTORED: 4700,
    ...planConstants,
  };
}

function matVec(G: ArrayLike<number>, x: ArrayLike<number>, n: number): number[] {
  const out = new Array<number>(n).fill(0);
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let j = 0; j < n; j++) s += G[i * n + j] * x[j];
    out[i] = s;
  }
  return out;
}

describe('buildClosurePlan', () => {
  test('plans a single 4-bar linkage revolute closure on the small-block path', () => {
    const arts = [{ linkStart: 0, linkCount: 3, dofStart: 0, dofCount: 3 }];
    const loops = [
      {
        type: 'revolute',
        artB: 0,
        artA: -1,
        parentLink: -1,
        childLink: 2,
        rA: [0.05, 0, 0],
        rB: [0.025, 0, 0],
        axisA: [0, 0, 1],
        axisB: [0, 0, 1],
      },
    ];

    const plan = buildClosurePlan(loops, arts);
    expect(plan.constants.NCLOS).toBe(1);
    expect(plan.constants.NCLOS_ROWS).toBe(5);
    expect(plan.constants.NCLOS_BLOCKS).toBe(1);
    expect(plan.constants.MAX_BLOCK_ROWS).toBe(5);
    expect(plan.excluded).toHaveLength(0);
    expect(plan.blocks).toHaveLength(1);
    expect(plan.blocks[0].rowCount).toBe(5);
    expect(plan.blocks[0].useWorkgroupSRAM).toBe(false);
    expect(plan.directFactoredArtMask[0]).toBe(1);

    // Check packed static descriptors
    expect(plan.closureDescU[0]).toBe(0); // blockId
    expect(plan.closureDescU[1]).toBe(0); // rowOffsetInBlock
    expect(plan.closureDescU[2]).toBe(5); // rowCount
    expect(plan.closureDescU[3]).toBe(0); // globalRowStart
    expect(plan.closureDescF[7]).toBe(CLOSURE_KIND.REVOLUTE);
  });

  test('groups multi-loop Delta and Stewart mechanisms into coupled SRAM supernode blocks', () => {
    // Delta robot: 3 spherical closures on 1 articulation -> 9 rows (> CLOSURE_SMALL_BLOCK_MAX=8)
    const deltaArts = [{ linkStart: 0, linkCount: 9, dofStart: 0, dofCount: 9 }];
    const deltaLoops = [
      { type: 'spherical', artB: 0, parentLink: 0, childLink: 3, rA: [0.1, 0, 0], rB: [0, 0, 0] },
      { type: 'spherical', artB: 0, parentLink: 1, childLink: 4, rA: [-0.05, 0.086, 0], rB: [0, 0, 0] },
      { type: 'spherical', artB: 0, parentLink: 2, childLink: 5, rA: [-0.05, -0.086, 0], rB: [0, 0, 0] },
    ];
    const deltaPlan = buildClosurePlan(deltaLoops, deltaArts);
    expect(deltaPlan.constants.NCLOS).toBe(3);
    expect(deltaPlan.constants.NCLOS_ROWS).toBe(9);
    expect(deltaPlan.constants.NCLOS_BLOCKS).toBe(1);
    expect(deltaPlan.blocks[0].rowCount).toBe(9);
    expect(deltaPlan.blocks[0].useWorkgroupSRAM).toBe(true);
    expect(deltaPlan.blocks[0].rowCount).toBeGreaterThan(CLOSURE_SMALL_BLOCK_MAX);

    // Stewart platform: 6 spherical closures on 1 articulation -> 18 rows
    const stewartArts = [{ linkStart: 0, linkCount: 13, dofStart: 0, dofCount: 18 }];
    const stewartLoops = Array.from({ length: 6 }, (_, i) => ({
      type: 'spherical',
      artB: 0,
      parentLink: i,
      childLink: 6 + i,
      rA: [Math.cos((i * Math.PI) / 3), Math.sin((i * Math.PI) / 3), 0],
      rB: [0, 0, 0],
    }));
    const stewartPlan = buildClosurePlan(stewartLoops, stewartArts);
    expect(stewartPlan.constants.NCLOS).toBe(6);
    expect(stewartPlan.constants.NCLOS_ROWS).toBe(18);
    expect(stewartPlan.constants.NCLOS_BLOCKS).toBe(1);
    expect(stewartPlan.blocks[0].useWorkgroupSRAM).toBe(true);
    expect(stewartPlan.sizes.workFloats).toBeGreaterThan(0);
  });

  test('merges cross-articulation closures and separates independent articulations', () => {
    const arts = [
      { linkStart: 0, linkCount: 2, dofStart: 0, dofCount: 2 },
      { linkStart: 2, linkCount: 2, dofStart: 2, dofCount: 2 },
      { linkStart: 4, linkCount: 2, dofStart: 4, dofCount: 2 },
    ];
    const loops = [
      { type: 'fixed', artA: 0, artB: 1, parentLink: 1, childLink: 2 }, // 6 rows, couples art 0 & 1
      { type: 'distance', artA: -1, artB: 1, parentLink: -1, childLink: 3, restLength: 0.5 }, // 1 row, merges with 0&1
      { type: 'mimic', artB: 2, followerDof: 1, leaderDof: 0, c0: 0, c1: -1 }, // 1 row, separate block on art 2
    ];
    const plan = buildClosurePlan(loops, arts);
    expect(plan.constants.NCLOS).toBe(3);
    expect(plan.constants.NCLOS_ROWS).toBe(8);
    expect(plan.constants.NCLOS_BLOCKS).toBe(2);
    expect(plan.blocks[0].artIds).toEqual([0, 1]);
    expect(plan.blocks[0].rowCount).toBe(7);
    expect(plan.blocks[1].artIds).toEqual([2]);
    expect(plan.blocks[1].rowCount).toBe(1);
  });

  test('excludes cables, disabled, broken, and world-only closures', () => {
    const arts = [{ linkStart: 0, linkCount: 3, dofStart: 0, dofCount: 3 }];
    const loops = [
      { type: 'spherical', artB: 0, childLink: 2, isCable: true },
      { type: 'cable', artB: 0, childLink: 2 },
      { type: 'revolute', artB: 0, childLink: 2, disabled: true },
      { type: 'fixed', artB: 0, childLink: 2, broken: true },
      { type: 'spherical', artA: -1, artB: -1 },
      { type: 'spherical', artB: 0, childLink: 2 },
    ];
    const plan = buildClosurePlan(loops, arts);
    expect(plan.constants.NCLOS).toBe(1);
    expect(plan.constants.NCLOS_ROWS).toBe(3);
    expect(plan.excluded.map((e) => e.reason)).toEqual(['cable', 'cable', 'disabled', 'broken', 'world_only']);
  });

  test('handles empty closures and validates numeric options', () => {
    const empty = buildClosurePlan([], []);
    expect(empty.constants.NCLOS).toBe(0);
    expect(empty.constants.NCLOS_ROWS).toBe(0);
    expect(empty.constants.NCLOS_BLOCKS).toBe(0);
    expect(empty.constants.MAX_BLOCK_ROWS).toBe(1);

    expect(() => buildClosurePlan([], [], { rankFloor: -1 })).toThrow(RangeError);
    expect(() => buildClosurePlan([], [], { cfm: -1e-6 })).toThrow(RangeError);
    expect(() => buildClosurePlan([], [], { pivotShift: Number.NaN })).toThrow(RangeError);
  });
});

describe('solveClosureBlockCPU', () => {
  test('solves a well-conditioned SPD 3x3 closure block accurately', () => {
    const G = new Float32Array([4.0, 1.2, -0.5, 1.2, 3.5, 0.8, -0.5, 0.8, 2.5]);
    const rhs = new Float32Array([1.5, -2.0, 0.75]);

    const res = solveClosureBlockCPU(G, rhs, 3);
    expect(res.rank).toBe(3);
    expect(res.dropped).toEqual([]);
    const check = matVec(G, res.lambda, 3);
    for (let i = 0; i < 3; i++) {
      expect(check[i]).toBeCloseTo(rhs[i], 5);
    }
  });

  test('drops exact rank-deficient redundant row cleanly (planar 4-bar)', () => {
    // 5x5 matrix of rank 4: row 4 = 0.5 * row 0 + 0.5 * row 1
    const base = [
      [2.0, 0.3, 0.0, 0.1],
      [0.3, 1.8, 0.2, 0.0],
      [0.0, 0.2, 1.5, -0.1],
      [0.1, 0.0, -0.1, 1.2],
    ];
    const G = new Float32Array(25);
    for (let i = 0; i < 4; i++) {
      for (let j = 0; j < 4; j++) G[i * 5 + j] = base[i][j];
    }
    for (let j = 0; j < 4; j++) {
      const v = 0.5 * base[0][j] + 0.5 * base[1][j];
      G[4 * 5 + j] = v;
      G[j * 5 + 4] = v;
    }
    G[4 * 5 + 4] = 0.5 * G[4 * 5 + 0] + 0.5 * G[4 * 5 + 1];

    const rhs = new Float32Array([1.0, -0.5, 0.25, 0.75, 0.25]);
    const res = solveClosureBlockCPU(G, rhs, 5);
    expect(res.rank).toBe(4);
    expect(res.dropped).toEqual([4]);
    expect(res.lambda[4]).toBe(0);
    expect(res.L[4 * 5 + 4]).toBe(-1);

    // Active 4x4 subsystem is solved accurately.
    const check = matVec(G, res.lambda, 5);
    for (let i = 0; i < 4; i++) {
      expect(check[i]).toBeCloseTo(rhs[i], 5);
    }
  });

  test('c5c4e21 rank floor (1e-4) prevents float32 roundoff blowup on near-singular G', () => {
    // Construct a redundant 2x2 Schur complement with O(2e-6) float32 cancellation noise
    // on the second diagonal and 1e-4 residual noise in rhs.
    const a = 10.0;
    const roundoffNoise = 2e-6 * a;
    const G = new Float32Array([a, a, a, a + roundoffNoise]);
    const rhs = new Float32Array([0.0, 1e-4]);

    // With the old 1e-7 floor (below float32 eps), the noise pivot passes and blows up lambda.
    const oldRes = solveClosureBlockCPU(G, rhs, 2, 1e-7);
    expect(oldRes.rank).toBe(2);
    expect(Math.abs(oldRes.lambda[1])).toBeGreaterThan(1.0);

    // With c5c4e21 default 1e-4 rank floor, row 1 is dropped cleanly with zero blowup.
    const fixedRes = solveClosureBlockCPU(G, rhs, 2, CLOSURE_RANK_FLOOR);
    expect(fixedRes.rank).toBe(1);
    expect(fixedRes.dropped).toEqual([1]);
    expect(fixedRes.lambda[1]).toBe(0);
    expect(Math.abs(fixedRes.lambda[0])).toBeLessThan(1e-6);
  });

  test('factorClosureBlockCPU supports pivotShift fallback when all pivots collapse', () => {
    const G = new Float32Array([1e-12, 0, 0, 1e-12]);
    const res = factorClosureBlockCPU(G, 2, { rankFloor: 1e-4, cfm: 1e-6, pivotShift: 1e-3 });
    expect(res.rank).toBe(2);
    expect(res.shifted).toBe(false);
    expect(res.L[0]).toBeGreaterThan(0);
  });
});

describe('shouldVetoClosureSleep & closed-loop sleeping (0d77c88)', () => {
  test('allows sleep when spherical, revolute, fixed, and distance closures are aligned', () => {
    const poses = [
      { p: [0, 0, 0], q: [0, 0, 0, 1] },
      { p: [1, 0, 0], q: [0, 0, 0, 1] },
    ];
    const closures = [
      { type: 'spherical', bodyA: 0, bodyB: 1, rA: [0.5, 0, 0], rB: [-0.5, 0, 0] },
      {
        type: 'revolute',
        bodyA: 0,
        bodyB: 1,
        rA: [0.5, 0, 0],
        rB: [-0.5, 0, 0],
        axisA: [0, 0, 1],
        axisB: [0, 0, 1],
      },
      {
        type: 'fixed',
        bodyA: 0,
        bodyB: 1,
        rA: [0.5, 0, 0],
        rB: [-0.5, 0, 0],
        restRotation: [0, 0, 0, 1],
      },
      { type: 'distance', bodyA: 0, bodyB: 1, rA: [0, 0, 0], rB: [0, 0, 0], restLength: 1.0 },
    ];

    expect(shouldVetoClosureSleep(closures, poses)).toBe(false);
    const detail = evaluateClosureSleep(closures, poses);
    expect(detail.veto).toBe(false);
    expect(detail.vetoedClosures).toEqual([]);
  });

  test('vetoes sleep on anchor gap, hinge axis tilt, weld rotation error, or target velocity', () => {
    const basePoses = [
      { p: [0, 0, 0], q: [0, 0, 0, 1] },
      { p: [1.01, 0, 0], q: [0, 0, 0, 1] },
    ];
    // Anchor gap 0.01 > default posTol (~8.3e-4)
    expect(shouldVetoClosureSleep([{ type: 'spherical', bodyA: 0, bodyB: 1, rA: [0.5, 0, 0], rB: [-0.5, 0, 0] }], basePoses)).toBe(true);

    // Hinge axis misaligned by 5 degrees
    const angle = (5 * Math.PI) / 180;
    const tiltedPoses = [
      { p: [0, 0, 0], q: [0, 0, 0, 1] },
      { p: [1, 0, 0], q: [Math.sin(angle / 2), 0, 0, Math.cos(angle / 2)] },
    ];
    expect(
      shouldVetoClosureSleep(
        [
          {
            type: 'revolute',
            bodyA: 0,
            bodyB: 1,
            rA: [0.5, 0, 0],
            rB: [-0.5, 0, 0],
            axisA: [0, 0, 1],
            axisB: [0, 0, 1],
          },
        ],
        tiltedPoses,
      ),
    ).toBe(true);

    // Weld orientation error
    expect(
      shouldVetoClosureSleep(
        [
          {
            type: 'fixed',
            bodyA: 0,
            bodyB: 1,
            rA: [0.5, 0, 0],
            rB: [-0.5, 0, 0],
            restRotation: [0, 0, 0, 1],
          },
        ],
        tiltedPoses,
      ),
    ).toBe(true);

    // Nonzero target velocity vetoes sleep even when geometrically aligned
    const alignedPoses = [
      { p: [0, 0, 0], q: [0, 0, 0, 1] },
      { p: [1, 0, 0], q: [0, 0, 0, 1] },
    ];
    expect(
      shouldVetoClosureSleep([{ type: 'spherical', bodyA: 0, bodyB: 1, rA: [0.5, 0, 0], rB: [-0.5, 0, 0], targetLinear: [0.1, 0, 0] }], alignedPoses),
    ).toBe(true);

    // Disabled / broken closures do not veto sleep
    expect(
      shouldVetoClosureSleep(
        [
          { type: 'spherical', bodyA: 0, bodyB: 1, rA: [0.5, 0, 0], rB: [-0.5, 0, 0], disabled: true },
          { type: 'spherical', bodyA: 0, bodyB: 1, rA: [0.5, 0, 0], rB: [-0.5, 0, 0], broken: true },
        ],
        basePoses,
      ),
    ).toBe(false);
  });

  test('supports flat Float32Array body poses and stationary fixed-boundary row skipping', () => {
    // 2 bodies, 8 floats per body: [px,py,pz,0, qx,qy,qz,qw]
    const flatPoses = new Float32Array([0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1]);
    const clos = [{ type: 'spherical', bodyA: 0, bodyB: 1, rA: [0.5, 0, 0], rB: [-0.5, 0, 0] }];
    expect(shouldVetoClosureSleep(clos, flatPoses)).toBe(false);

    flatPoses[8] = 1.05; // shift body 1 x by 5cm
    expect(shouldVetoClosureSleep(clos, flatPoses)).toBe(true);

    // Stationary fixed boundary (art 0) + asleep dynamic articulation (art 1) -> skip rows
    expect(
      shouldSkipSleepingClosure(
        { artA: 0, artB: 1 },
        {
          asleep: [0, 1],
          fixedBoundary: [1, 0],
          velocities: [
            [0, 0],
            [0, 0],
          ],
        },
      ),
    ).toBe(true);

    // Moving fixed boundary (nonzero velocity) -> do NOT skip rows
    expect(
      shouldSkipSleepingClosure(
        { artA: 0, artB: 1 },
        {
          asleep: [0, 1],
          fixedBoundary: [1, 0],
          velocities: [
            [0.2, 0],
            [0, 0],
          ],
        },
      ),
    ).toBe(false);
  });
});

describe('WGSL closure shaders', () => {
  const plan = buildClosurePlan(
    [
      { type: 'revolute', artB: 0, parentLink: -1, childLink: 2, rA: [0.1, 0, 0], rB: [0, 0, 0] },
      { type: 'spherical', artB: 0, parentLink: 0, childLink: 1, rA: [0, 0, 0], rB: [0, 0, 0] },
    ],
    [{ linkStart: 0, linkCount: 3, dofStart: 0, dofCount: 3 }],
    { warmStart: true },
  );
  const C = makeBaseC(plan.constants);

  function assertCleanWGSL(src: string) {
    expect(src).not.toContain('undefined');
    expect(src).not.toContain('NaN');

    // Verify balanced braces and parentheses in non-comment WGSL code.
    const codeOnly = src.replace(/\/\/[^\n]*/g, '');
    let braces = 0;
    let parens = 0;
    for (const ch of codeOnly) {
      if (ch === '{') braces++;
      else if (ch === '}') braces--;
      else if (ch === '(') parens++;
      else if (ch === ')') parens--;
      expect(braces).toBeGreaterThanOrEqual(0);
      expect(parens).toBeGreaterThanOrEqual(0);
    }
    expect(braces).toBe(0);
    expect(parens).toBe(0);

    // Verify buffer bindings match common.js BUFFER_NAMES indices.
    for (const name of CLOSURE_USES) {
      const idx = BUFFER_NAMES.indexOf(name);
      expect(idx).toBeGreaterThanOrEqual(0);
      expect(src).toContain(`@group(0) @binding(${idx})`);
      expect(src).toContain(` ${name}: `);
    }
  }

  test('closureBuildWGSL generates clean WGSL with row build, Schur complement, and sleep veto', () => {
    const wgsl = closureBuildWGSL(C);
    assertCleanWGSL(wgsl);
    expect(wgsl).toContain('@compute @workgroup_size(CLOS_WG)');
    expect(wgsl).toContain('fn main(');
    expect(wgsl).toContain('clos_check_misaligned');
    expect(wgsl).toContain('clos_endpoint_at_rest');
    expect(wgsl).toContain('clos_assemble_block_G');
    expect(wgsl).toContain('clos_seed_warm_load');
    expect(wgsl).toContain('art_solve_gen');
  });

  test('closureSolveWGSL generates clean WGSL with hybrid small/SRAM Cholesky and vel-pass preservation', () => {
    const wgsl = closureSolveWGSL(C);
    assertCleanWGSL(wgsl);
    expect(wgsl).toContain('@compute @workgroup_size(CLOS_WG)');
    expect(wgsl).toContain('fn main(');
    expect(wgsl).toContain('F_CLOS_RANK_FLOOR');
    expect(wgsl).toContain('F_CLOS_PIVOT_SHIFT');
    expect(wgsl).toContain('clos_solve_block_small');
    expect(wgsl).toContain('clos_solve_block_sram');
    expect(wgsl).toContain('A_CLOS_VLAM');
    expect(wgsl).toContain('A_CLOS_FACTORED');
    expect(wgsl).toContain('clos_store_warm_load');
  });

  test('closureWGSL exposes both build_closures and solve_closures entry points', () => {
    const wgsl = closureWGSL(C);
    assertCleanWGSL(wgsl);
    expect(wgsl).toContain('fn build_closures(');
    expect(wgsl).toContain('fn solve_closures(');
    expect(CLOSURE_HELPERS).toContain('fn clos_row_norm_valid(');
  });

  test('closure misalignment sleep veto runs in prepare before sleep commit and solve refreshes twists after closure update', () => {
    const prep = prepareWGSL({
      ...C,
      DIRECT_CLOSURE: 1,
      SLEEP: 1,
      NCOL: 8,
      NCOLW: 1,
      NBP: 16,
      NBP2: 32,
      NLP: 16,
      NDP: 16,
      UH: 64,
      ROWS: 24,
      MAXC: 64,
      TGT_HELD: 0,
      CTRL_KIND: 0,
      CTRL_A: 0,
      CTRL_B: 0,
      PATCH: 0,
      EXTRA: 0,
      COMPL: 0,
      FRIC: 0,
      SG: 0,
      SG32: 0,
      HAS_CABLES: 0,
      PINCH_BLOCKS: 0,
    });
    expect(prep).toContain('fn clos_check_misaligned_prep(');
    const vetoIdx = prep.indexOf('clos_check_misaligned_prep(c)');
    const ageIdx = prep.indexOf('// Ages: reset in vetoed or unsupported islands');
    expect(vetoIdx).toBeGreaterThan(0);
    expect(ageIdx).toBeGreaterThan(vetoIdx);

    const build = closureBuildWGSL(C);
    expect(build).toContain('let misaligned = clos_check_misaligned(c);');
    expect(build).toContain('art[A_SLP + na * 4u + 1u] = 0.0;');

    const sol = solveWGSL({
      ...C,
      DIRECT_CLOSURE: 1,
      NCOL: 8,
      NCOLW: 1,
      NBP: 16,
      NBP2: 32,
      NLP: 16,
      NDP: 16,
      UH: 64,
      ROWS: 24,
      MAXC: 64,
      PATCH: 0,
      EXTRA: 0,
      COMPL: 0,
      FRIC: 0,
      SG: 0,
      SG32: 0,
      HAS_CABLES: 0,
      PINCH_BLOCKS: 0,
    });
    expect(sol).toContain('art_twists(tid);');
    // Direct loop closure solver stages compact live-row Cholesky factor into workgroup SRAM once per substep.
    expect(sol).toContain('var<workgroup> wDirL: array<f32, 2080>;');
    expect(sol).toContain('var<workgroup> wDirLive: array<u32, 64>;');
    expect(sol).toContain('var<workgroup> wDirInvD: array<f32, 64>;');
    expect(sol).toContain('if (workgroupUniformLoad(&wDirCachedBlk) != blk_id)');
    // Verify fallback path without SRAM cache when workgroup memory budget is tight.
    const solFallback = solveWGSL({
      ...C,
      DIRECT_CLOSURE: 1,
      NCOL: 8,
      NCOLW: 1,
      NBP: 450,
      NBP2: 900,
      NLP: 16,
      NDP: 16,
      UH: 64,
      ROWS: 24,
      MAXC: 64,
      PATCH: 0,
      EXTRA: 0,
      COMPL: 0,
      FRIC: 0,
      SG: 0,
      SG32: 0,
      HAS_CABLES: 0,
      PINCH_BLOCKS: 0,
    });
    expect(solFallback).not.toContain('var<workgroup> wDirL:');
    expect(solFallback).toContain('art_twists(tid);');
  });

  test('fixed closure derives restRotation = parentQuat * conj(childQuat) for aligned non-identity welds', () => {
    const s = Math.SQRT1_2;
    const qZ90: [number, number, number, number] = [0, 0, s, s];
    const arts = [{ linkStart: 0, linkCount: 1, dofStart: 0, dofCount: 1 }];
    const plan = buildClosurePlan(
      [
        {
          type: 'fixed',
          parentLink: -1,
          childLink: 0,
          parentBody: -1,
          childBody: 0,
          art: 0,
          rA: [0, 0, 0],
          rB: [0, 0, 0],
          parentQuat: qZ90,
          childQuat: [0, 0, 0, 1],
        },
      ],
      arts,
    );
    // Packed vec4 4 (indices 16..19) must store qZ90, not identity.
    expect(plan.closureDescF[16]).toBeCloseTo(0, 6);
    expect(plan.closureDescF[17]).toBeCloseTo(0, 6);
    expect(plan.closureDescF[18]).toBeCloseTo(s, 6);
    expect(plan.closureDescF[19]).toBeCloseTo(s, 6);

    // Aligned child at qZ90 has zero angular error and does not veto sleep.
    const res = evaluateClosureSleep(plan.closures, [{ p: [0, 0, 0], q: qZ90 }], { dt: 0.01 });
    expect(res.veto).toBe(false);
    expect(res.maxAngErr).toBeLessThan(1e-6);
  });

  test('prismatic closure packs 5 rows, allows axis slide without sleep veto, and vetoes off-axis/rotation error', () => {
    const arts = [{ linkStart: 0, linkCount: 1, dofStart: 0, dofCount: 2 }];
    const plan = buildClosurePlan(
      [
        {
          type: 'prismatic',
          parentLink: -1,
          childLink: 0,
          parentBody: -1,
          childBody: 0,
          art: 0,
          rA: [0, 0, 0],
          rB: [0, 0, 0],
          axisA: [1, 0, 0],
          restRotation: [0, 0, 0, 1],
        },
      ],
      arts,
    );
    expect(plan.closures[0].kind).toBe(CLOSURE_KIND.PRISMATIC);
    expect(plan.closures[0].rows).toBe(5);
    expect(plan.constants.NCLOS_ROWS).toBe(5);

    // Pure slide along X axis does not veto sleep.
    const ok = evaluateClosureSleep(plan.closures, [{ p: [0.42, 0, 0], q: [0, 0, 0, 1] }], { dt: 0.01 });
    expect(ok.veto).toBe(false);
    // Off-axis displacement along Y vetoes sleep.
    const offAxis = evaluateClosureSleep(plan.closures, [{ p: [0.42, 0.05, 0], q: [0, 0, 0, 1] }], { dt: 0.01 });
    expect(offAxis.veto).toBe(true);
    // Rotation error vetoes sleep.
    const s = Math.sin(0.1);
    const rotErr = evaluateClosureSleep(plan.closures, [{ p: [0.42, 0, 0], q: [0, 0, s, Math.cos(0.1)] }], { dt: 0.01 });
    expect(rotErr.veto).toBe(true);
  });

  test('damped spherical closure packs 6 rows, sets resists-rotation flag, and emits clos_row_cfm in WGSL', () => {
    const arts = [{ linkStart: 0, linkCount: 1, dofStart: 0, dofCount: 3 }];
    const plan = buildClosurePlan(
      [
        {
          type: 'ball',
          parentLink: -1,
          childLink: 0,
          parentBody: -1,
          childBody: 0,
          art: 0,
          rA: [0, 0, 0],
          rB: [0, 0, 0],
          relativeDamping: 0.5,
          relativeInertia: 0.1,
        },
      ],
      arts,
    );
    expect(plan.closures[0].rows).toBe(6);
    expect(plan.closureDescF[16]).toBeCloseTo(0.1, 6);
    expect(plan.closureDescF[17]).toBeCloseTo(0.5, 6);
    expect(plan.closureDescF[23] & 16).toBe(16);
    const wgsl = closureBuildWGSL(C);
    assertCleanWGSL(wgsl);
    expect(wgsl).toContain('const CLOS_PRISMATIC: u32 = 5u;');
    expect(wgsl).toContain('fn clos_row_cfm(');
  });
});
