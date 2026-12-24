import { describe, expect, it } from 'vite-plus/test';
import { ART, ART_ACCESS, ART_PREPARE_DENSE, ART_PREPARE_PRE, ART_PREPARE_RESP, ART_SOLVE } from '../src/artwgsl.js';
import { SceneBuilder } from '../src/builder.js';
import { Sim, resolveAmortizationSchedule } from '../src/sim.js';
import { prepareSplitStages, prepareWGSL } from '../src/wgsl/prepare.js';
import { solveSplitStages, solveWGSL } from '../src/wgsl/solve.js';
import { rodTreeSolveHooksWGSL } from '../src/wgsl/cable.js';
import { tapeCaptureWGSL } from '../src/wgsl/backward.js';
import { contactStoreWGSL, contactUpdateWGSL } from '../src/wgsl/sort.js';

/** Minimal legacy `C` dictionary matching existing `sim.js` callers (no new feature flags). */
function legacyC(overrides: Record<string, number> = {}): Record<string, number> {
  return {
    TGT_HELD: 0,
    NEST: 0,
    MO: 20,
    NB: 8,
    NBP: 8,
    NBP2: 16,
    NCOLW: 2,
    NCOL: 64,
    NBATCH: 8,
    RH: 256,
    NS: 16,
    NA: 2,
    NAP: 2,
    NL: 6,
    ND: 6,
    NDP: 6,
    NLOOP: 0,
    NMIMIC: 0,
    CTRL_KIND: 0,
    CTRL_A: 0,
    CTRL_B: 0,
    NLP: 6,
    NDA: 4,
    JDIM: 12,
    MAXDENSE: 64,
    DHDR: 25,
    DPS: 49,
    MAXP: 1024,
    MAXC: 512,
    MAXU: 256,
    UH: 512,
    WH: 1024,
    ROWS: 24,
    PO: 19,
    FMO: 23,
    FMODE: 0,
    PATCH: 1,
    F_ANCHOR_BETA: 0.2,
    EXTRA: 1,
    SHARED: 0,
    FSHARED: 0,
    F_CFM: 1e-6,
    F_OMEGA: 1.0,
    F_SPEC: 1.0,
    F_GAP_GATE: 1e30,
    F_FGAP: 1e30,
    F_FSCALE: 1.0,
    F_REST_SPEED: 0.5,
    REST: 1,
    PWG: 256,
    CSB: 512,
    CTI: 0,
    SLEEP: 0,
    F_SLEEP_LIN: 0.05,
    F_SLEEP_ANG: 0.15,
    F_SLEEP_TIME: 0.5,
    DRIVE_ROWS: 0,
    VEL_DRIVE_ACTIVE: 0,
    FUSE_VLIM: 1,
    VLIM_ON: 0,
    FSTART: 0,
    VELITERS: 0,
    AH: 512,
    ANG: 0,
    ANG_ART: 0,
    F_FR_MUT: -1,
    F_FR_MUR: -1,
    JFL: 0,
    TORS: 0,
    TO: 23,
    EO: 23,
    PYRAMID: 0,
    CO: 23,
    COMPL: 0,
    F_CREEP: 0,
    F_BP_CELL: 0.06,
    LONGEST_FIRST: 0,
    SG: 0,
    SG32: 0,
    F_VLIM_FRAC: 0,
    F_JL_GAP: 0.05,
    F_JL_SPEED: 2,
    VLIM_FREE: 0,
    JT_REVOLUTE: 1,
    JT_PRISMATIC: 0,
    JT_BALL: 2,
    JT_FREE: 4,
    JT_D6: 6,
    FRICTION_COMBINE: 0,
    RESTITUTION_COMBINE: 0,
    JM: 3,
    MAXPATH: 4,
    MAXLP: 4,
    // Static / pose / sched / art offsets
    SF_BODY: 0,
    SF_SHAPE: 64,
    SF_HAABB: 176,
    SF_VERTS: 180,
    SF_FPLANE: 190,
    SF_LINK: 200,
    SF_DOF: 236,
    SF_PATH: 266,
    SF_LOOP: 270,
    SF_MIMIC: 275,
    SF_CTRL: 277,
    SU_HULL: 0,
    SU_FACE: 4,
    SU_FV: 8,
    SU_HEDGE: 12,
    SU_EDGE: 16,
    SU_ART: 20,
    SU_ACON: 28,
    SU_FILTER: 30,
    P_BODY: 0,
    P_SHAPE: 16,
    P_AABB: 48,
    P_PREV: 80,
    S_HKEY: 0,
    S_HCNT: 512,
    S_SLOT2U: 1024,
    S_CSLOT: 1536,
    S_CLOCAL: 2048,
    S_USIZE_TMP: 2560,
    S_UKEY: 2816,
    S_USIZE: 3072,
    S_USTART: 3328,
    S_CSTART: 3585,
    S_META: 3651,
    S_CORDER: 3659,
    S_RK0: 4171,
    S_RK1: 4683,
    S_RK2: 5195,
    S_KEPT: 5707,
    S_OSTART: 6219,
    S_LEAD: 6475,
    S_SLOT: 6987,
    S_ROWOF: 20299,
    S_RUNIT: 20811,
    S_PCOL: 21323,
    S_PORD: 21835,
    S_UTC: 22347,
    S_UTP: 22603,
    S_UF: 22859,
    S_UFF: 22869,
    S_RCON: 22879,
    S_WWIN: 23391,
    S_UWOFF: 24415,
    S_WALK: 24927,
    S_WSLOT: 25439,
    S_RHT: 26015,
    S_SHCNT: 26271,
    S_SHLIST: 26335,
    S_SHACC: 26343,
    A_Q: 0,
    A_QD: 6,
    A_QDH: 12,
    A_INT: 18,
    A_TGT: 24,
    A_TGTV: 30,
    A_LIM: 36,
    A_DRV: 48,
    A_JFL: 54,
    A_JF: 60,
    A_BF: 66,
    A_SLP: 130,
    A_FRIC: 170,
    A_HINV: 176,
    A_LINK: 182,
    A_SNAP: 1790,
    A_VLG: 1860,
    A_VSC: 1860,
    A_AVL: 1914,
    A_LG: 1916,
    A_RL: 1922,
    A_RLN: 1928,
    A_ULOAD: 1930,
    A_DENSE: 2186,
    ...overrides,
  };
}

// https://www.w3.org/TR/WGSL/#reserved-words
const WGSL_RESERVED = new Set(
  `NULL Self abstract active alignas alignof as asm asm_fragment async attribute auto await become cast catch class co_await co_return co_yield
  coherent column_major common compile compile_fragment concept const_cast consteval constexpr constinit crate debugger decltype delete demote
  demote_to_helper do dynamic_cast enum explicit export extends extern external fallthrough filter final finally friend from fxgroup get goto
  groupshared highp impl implements import inline instanceof interface layout lowp macro macro_rules match mediump meta mod module move mut
  mutable namespace new nil noexcept noinline nointerpolation non_coherent noncoherent noperspective null nullptr of operator package packoffset
  partial pass patch pixelfragment precise precision premerge priv protected pub public readonly ref regardless register reinterpret_cast require
  resource restrict self set shared sizeof smooth snorm static static_assert static_cast std subroutine super target template this thread_local
  throw trait try type typedef typeid typename typeof union unless unorm unsafe unsized use using varying virtual volatile wgsl where with
  writeonly yield`.split(/\s+/),
);

function assertCleanWGSL(wgsl: string) {
  const declared = [...wgsl.matchAll(/\b(?:let|var(?:<[^>]*>)?|const|fn|struct)\s+([A-Za-z_]\w*)/g)].map((m) => m[1]);
  expect(declared.filter((name) => WGSL_RESERVED.has(name))).toEqual([]);
  expect(wgsl).not.toMatch(/\bundefined\b/);
  expect(wgsl).not.toMatch(/\bNaN\b/);
  expect(wgsl).not.toContain('[object Object]');

  // No duplicate top-level const declarations.
  const consts = [...wgsl.matchAll(/^const\s+([A-Za-z0-9_]+)\s*:/gm)].map((m) => m[1]);
  const seen = new Set<string>();
  const dups: string[] = [];
  for (const name of consts) {
    if (seen.has(name)) dups.push(name);
    seen.add(name);
  }
  expect(dups).toEqual([]);

  // Balanced braces and parentheses (ignoring line comments).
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

describe('artwgsl sparse tree routines', () => {
  it('exports ART with ABA entry points and sparse reverse-Cholesky routines', () => {
    expect(ART).toContain('const LB: u32 = 268u;');
    expect(ART).toContain('const NDA2: u32 = NDA * NDA;');
    expect(ART).toContain('fn art_fk(a: u32)');
    expect(ART).toContain('fn art_factor(a: u32)');
    expect(ART).toContain('fn art_solve_gen(a: u32,');
    expect(ART).toContain('fn art_build_dof_parent(');
    expect(ART).toContain('fn art_assemble_mass_sparse(');
    expect(ART).toContain('fn art_cholesky_factor_sparse(');
    expect(ART).toContain('fn art_cholesky_solve_sparse(');
    // Single-DOF fast path and sparse branch pruning.
    expect(ART).toContain('if (n == 0u)');
    expect(ART).toContain('if (n == 1u)');
    expect(ART).toContain('var is_active: array<bool, MAXLP>;');
  });

  it('zeros rejected pivot rows in inv_spd so gimbal-locked D6 joints remain symmetric and non-cancelling', () => {
    expect(ART).toContain('if (!(diag > 1e-20)) {');
    expect(ART).toContain('for (var k = 0u; k < n; k++) { (*D)[c * JM + k] = 0.0; Di[c * JM + k] = 0.0; }');

    // Mirror exact Gauss-Jordan inv_spd logic on singular PSD blocks.
    const invSpd = (Din: number[], n: number, JM = 6) => {
      const D = Float32Array.from({ length: JM * JM }, (_, i) => Din[i] ?? 0);
      const Di = new Float32Array(JM * JM);
      for (let i = 0; i < n; i++) Di[i * JM + i] = 1;
      for (let c = 0; c < n; c++) {
        const diag = D[c * JM + c];
        if (!(diag > 1e-20)) {
          for (let k = 0; k < n; k++) {
            D[c * JM + k] = 0;
            Di[c * JM + k] = 0;
          }
          continue;
        }
        const pv = 1 / diag;
        for (let k = 0; k < n; k++) {
          D[c * JM + k] *= pv;
          Di[c * JM + k] *= pv;
        }
        for (let r = 0; r < n; r++) {
          if (r === c) continue;
          const f = D[r * JM + c];
          if (f === 0) continue;
          for (let k = 0; k < n; k++) {
            D[r * JM + k] -= f * D[c * JM + k];
            Di[r * JM + k] -= f * Di[c * JM + k];
          }
        }
      }
      return Di;
    };

    // Gimbal-locked XYZ D6 at [0, pi/2, 0] with unit inertia & zero armature: axes [ex, ey, ex]
    const JM = 6;
    const Dgimbal = new Array<number>(JM * JM).fill(0);
    const mat3 = [
      [1, 0, 1],
      [0, 1, 0],
      [1, 0, 1],
    ];
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) Dgimbal[r * JM + c] = mat3[r][c];
    const Di = invSpd(Dgimbal, 3, JM);
    expect(Di[0]).toBeCloseTo(1, 6);
    expect(Di[1 * JM + 1]).toBeCloseTo(1, 6);
    expect(Di[2 * JM]).toBe(0);
    expect(Di[2]).toBe(0);
    expect(Di[2 * JM + 2]).toBe(0);

    // Mid-row singular PSD block [[1, 1, 1], [1, 1, 1], [1, 1, 2]] -> [[2, 0, -1], [0, 0, 0], [-1, 0, 1]]
    const Dmid = new Array<number>(JM * JM).fill(0);
    const mid3 = [
      [1, 1, 1],
      [1, 1, 1],
      [1, 1, 2],
    ];
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) Dmid[r * JM + c] = mid3[r][c];
    const DiMid = invSpd(Dmid, 3, JM);
    expect(DiMid[0]).toBeCloseTo(2, 6);
    expect(DiMid[2]).toBeCloseTo(-1, 6);
    expect(DiMid[2 * JM]).toBeCloseTo(-1, 6);
    expect(DiMid[2 * JM + 2]).toBeCloseTo(1, 6);
    for (let k = 0; k < 3; k++) {
      expect(DiMid[1 * JM + k]).toBe(0);
      expect(DiMid[k * JM + 1]).toBe(0);
    }
  });
});

describe('prepareWGSL & solveWGSL generation', () => {
  it('generates clean WGSL for legacy default C without new flags', () => {
    const C = legacyC();
    const prep = prepareWGSL(C);
    const sol = solveWGSL(C);
    assertCleanWGSL(prep);
    assertCleanWGSL(sol);

    // Fixed-iteration path must not emit convergence tracking when CONV_EPS_ON is off.
    expect(sol).not.toContain('sweep_converged');
    expect(sol).not.toContain('record_dv');
    // PR #111 fixes are present in prepare.
    expect(prep).toContain('fn pair_heaviness(');
    expect(prep).toContain('fn pair_bid(');
    expect(prep).toContain('fn contact_shape_pair(');
    expect(prep).toContain('select(0u, 1u, largest > limit)');
    expect(prep).toContain('0x00f1bbcdu');
    // PR #57 cooperative patch builder is present.
    expect(prep).toContain('fn build_patch_cooperative(');
    expect(prep).toContain('fn sortable_float(');
  }, 15_000);

  it('avoids atomicCompareExchangeWeak, which fails to compile on iOS without WebKit bug 323873 fixed', () => {
    const C = legacyC({ REST: 0 });
    const stages = [...prepareSplitStages(C), ...solveSplitStages(C)].map((s) => s.code);
    for (const code of [prepareWGSL(C), solveWGSL(C), ...stages]) expect(code).not.toContain('atomicCompareExchangeWeak');
  });

  it('keeps every split solve stage within ten storage buffers', () => {
    for (const CONV_EPS_ON of [0, 1]) {
      for (const PINCH_BLOCKS of [0, 1]) {
        const stages = solveSplitStages(legacyC({ CONV_EPS_ON, F_CONV_EPS: 1e-5, PINCH_BLOCKS }));
        for (const st of stages) {
          expect(st.uses.length).toBeLessThanOrEqual(10);
          expect(st.code.match(/var<storage/g)!.length).toBe(st.uses.length);
        }
        // The sweep count travels through sched, and the post stage reports it.
        expect(stages[0].code.includes('atomicStore(&sched[S_META + 10u], pos_sweeps)')).toBe(CONV_EPS_ON === 1);
        expect(stages[1].code.includes('atomicStore(&stats[9], atomicLoad(&sched[S_META + 10u]))')).toBe(CONV_EPS_ON === 1);
      }
    }
  });

  it('supports CONV_EPS_ON early exit in solveWGSL', () => {
    const C = legacyC({ CONV_EPS_ON: 1, F_CONV_EPS: 1e-4 });
    const sol = solveWGSL(C);
    assertCleanWGSL(sol);
    expect(sol).toContain('fn sweep_converged(tid: u32) -> bool');
    expect(sol).toContain('fn record_dv(dv: vec3f)');
    expect(sol).toContain('fn record_dv_scalar(dv: f32)');
    expect(sol).toContain('F_CONV_EPS');
    expect(sol).toContain('atomicStore(&stats[9], pos_sweeps)');
  });

  it('supports critically-damped HERTZ contact impedance', () => {
    const C = legacyC({ HERTZ: 1, F_CONTACT_HERTZ: 30, F_CONTACT_DAMPING: 1.0, SAMPLE_SUBSTEPS: 2 });
    const prep = prepareWGSL(C);
    const sol = solveWGSL(C);
    assertCleanWGSL(prep);
    assertCleanWGSL(sol);
    expect(prep).toContain('fn contact_hertz_weights(');
    expect(prep).toContain('contact_hertz_weights(F_CONTACT_HERTZ, P.dt, P.iterations)');
    expect(prep).toContain('hertz_w.x');
    expect(prep).toContain('hertz_w.y');
  });

  it('finishes the striped velocity load before other lanes clear sleeping articulations', () => {
    const sol = solveWGSL(legacyC({ SLEEP: 1 }));
    const load = sol.indexOf('aqd[i] = art[A_QDH + i]');
    const clear = sol.indexOf('aqd[d] = 0.0', load);
    expect(load).toBeGreaterThan(0);
    expect(clear).toBeGreaterThan(load);
    expect(sol.slice(load, clear)).toContain('workgroupBarrier();');
  });

  it('only lets constant drives sleep when target history has been allocated', () => {
    const C = legacyC({ SLEEP: 1, A_SLP_TGT: 5400, A_SLP_QD: 5410 });
    const prep = prepareWGSL(C);
    const sol = solveWGSL(C);
    assertCleanWGSL(prep);
    assertCleanWGSL(sol);
    expect(prep).toContain('goal != art[A_SLP_TGT + d]');
    expect(prep).toContain('art[A_TGTV + d] != 0.0');
    expect(prep).toContain('art[A_JF + d] != 0.0');
    expect(sol).toContain('if (node_asleep(i32(NB + a))) { return; }');
    // A slow approach is not settled, and an applied joint force wakes any articulation.
    expect(prep).toContain('!drives_settled(ai, art[A_SLP + n * 4u])');
    expect(prep).toContain('if (limited || !(travel <= 1e-3)) { settled = false; }');
    expect(prep).toContain('if (art[A_JF + d] != 0.0) { veto = true; }');
    const legacy = prepareWGSL(legacyC({ SLEEP: 1 }));
    expect(legacy).toContain('if (dr.y > 0.0 || dr.z > 0.0) { veto = true; }');
    expect(legacy).not.toContain('A_SLP_TGT');
  });

  it('schedules a brake even on an undriven shaft and wakes on release', () => {
    const C = legacyC({ SLEEP: 1, A_BRAKE: 5500, A_SLP_BRAKE: 5506 });
    for (const code of [
      prepareWGSL(C),
      prepareSplitStages(C)
        .map((s) => s.code)
        .join('\n'),
    ]) {
      expect(code).toContain('brake != art[A_SLP_BRAKE + d]');
      expect(code.match(/art\[A_BRAKE \+ d\] > 0.0/g)).toHaveLength(2);
    }
    for (const code of [solveWGSL(C), solveSplitStages(C)[0].code]) {
      expect(code).toContain('var fr = pv.y + art[A_BRAKE + d]');
      expect(code).toContain('-fr * P.dt, fr * P.dt');
    }
    expect(tapeCaptureWGSL(C)).toContain('art[A_BRAKE + d]');
    expect(prepareWGSL(legacyC())).not.toContain('A_BRAKE');
    expect(solveWGSL(legacyC())).not.toContain('A_BRAKE');
  });

  it('maps held brake effort to the scalar DOF and rejects invalid commands', () => {
    const writes: number[][] = [];
    const sim = Object.assign(Object.create(Sim.prototype), {
      layout: { A: { A_BRAKE: 12 }, SF: { SF_DOF: 0 } },
      dofMap: new Map([
        [3, 1],
        [4, 0],
      ]),
      statF: new Float32Array(40),
      device: { queue: { writeBuffer: (_buf: unknown, offset: number, data: Float32Array) => writes.push([offset, ...data]) } },
      buffers: { art: {} },
    });
    sim.statF[31] = 1;
    for (const effort of [-1, Infinity, NaN, 1e50]) expect(() => sim.setJointBrake(3, effort)).toThrow(/effort/);
    for (const dof of [0, 4]) expect(() => sim.setJointBrake(dof, 1)).toThrow(/scalar/);
    sim.setJointBrake(3, 0.25);
    sim.setJointBrake(3, 0);
    expect(writes).toEqual([
      [52, 0.25],
      [52, 0],
    ]);
    delete sim.layout.A.A_BRAKE;
    expect(() => sim.setJointBrake(3, 0.25)).toThrow(/jointBrakes/);
  });

  it('supports displacement-based SLEEP_MOTION sleeping', () => {
    const C = legacyC({ SLEEP: 1, SLEEP_MOTION: 1, F_SLEEP_MOTION: 0.005, A_SLP_POSE: 5500 });
    const prep = prepareWGSL(C);
    assertCleanWGSL(prep);
    expect(prep).toContain('fn sleep_material_displacement_sq(');
    expect(prep).toContain('fn sleep_first_order_displacement_sq(');
    expect(prep).toContain('fn sleep_displacement_quiet(');
    expect(prep).toContain('A_SLP_POSE + n * 8u');

    const offPrep = prepareWGSL(legacyC({ SLEEP: 1, SLEEP_MOTION: 0 }));
    assertCleanWGSL(offPrep);
    expect(offPrep).not.toContain('A_SLP_POSE + n * 8u');
  });

  it('supports SPARSE_TORS sparse torsion witness storage', () => {
    const C = legacyC({
      TORS: 1,
      SPARSE_TORS: 1,
      MAXTORS: 64,
      A_TORS: 5600,
      S_UTORS: 27000,
      S_TMEM: 27512,
    });
    const prep = prepareWGSL(C);
    const sol = solveWGSL(C);
    assertCleanWGSL(prep);
    assertCleanWGSL(sol);
    expect(prep).toContain('sched[S_UTORS + sp]');
    expect(prep).toContain('sched[S_TMEM + i]');
    expect(prep).toContain('A_TORS + ts * 20u');
    expect(sol).toContain('sched[S_UTORS + us]');
    expect(sol).toContain('sched[S_TMEM + m]');
    expect(sol).toContain('A_TORS + atomicLoad(&sched[S_UTORS + us]) * 20u');
  });

  it('supports COMPL + PATCH + warm-starting together (PR #80)', () => {
    const C = legacyC({ COMPL: 1, PATCH: 1, EXTRA: 1, F_ANCHOR_BETA: 0.2, REST: 0 });
    const prep = prepareWGSL(C);
    const sol = solveWGSL(C);
    assertCleanWGSL(prep);
    assertCleanWGSL(sol);
    expect(prep).toContain('fn patch_seed_key(');
    expect(prep).toContain('art[o + 23u] = gam;');
    expect(sol).toContain('if (COMPL == 1u && !vpass) { res += rows[o + CO].x * lam.x; }');
    expect(sol).toContain('if (COMPL == 1u && !vpass) { dres += art[o + 23u] * lam.x; }');
  });

  it('supports DIRECT_CLOSURE, PINCH_BLOCKS, and HAS_CABLES hook points', () => {
    const C = legacyC({ DIRECT_CLOSURE: 1, PINCH_BLOCKS: 1, HAS_CABLES: 1 });
    const solDefault = solveWGSL(C);
    assertCleanWGSL(solDefault);
    expect(solDefault).toContain('solve_direct_closures(tid, it);');
    expect(solDefault).toContain('solve_pinch_blocks(tid, P.iterations);');
    expect(solDefault).toContain('solve_cables(tid, it);');

    const solCustom = solveWGSL(C, {
      directClosureWGSL: 'fn solve_direct_closures(tid: u32, it: u32) { _ = tid + it; }\n',
      pinchBlocksWGSL: 'fn solve_pinch_blocks(tid: u32, it: u32) { _ = tid + it; }\n',
      cablesWGSL: 'fn solve_cables(tid: u32, it: u32) { _ = tid + it; }\n',
    });
    assertCleanWGSL(solCustom);
    expect(solCustom).toContain('_ = tid + it;');
  });

  it('supports DRIVE_SCALED and nonpositive drive guard on 1-DOF, multi-DOF, and sparse mass paths', () => {
    const C = legacyC({
      DRIVE_SCALED: 1,
      HERTZ: 1,
      F_CONTACT_HERTZ: 60,
      F_CONTACT_DAMPING: 1.0,
    });
    const prep = prepareWGSL(C);
    assertCleanWGSL(prep);
    // Both 1-DOF (n == 1u) and multi-DOF branches in art_factor must have DRIVE_SCALED, driveK > 0, and clamped damping.
    expect(prep.match(/if \(DRIVE_SCALED == 1u\)/g)?.length).toBeGreaterThanOrEqual(2);
    expect(prep.match(/scaledK \*= dr\.w \/ abs\(u0\);/g)?.length).toBeGreaterThanOrEqual(2);
    expect(prep.match(/&& driveK > 0\.0\)/g)?.length).toBeGreaterThanOrEqual(3);
    expect(prep.match(/max\(dof_passive\(d\)\.x, 0\.0\)/g)?.length).toBeGreaterThanOrEqual(2);
    expect(ART).toContain('let damp = max(dof_passive(d_glob).x, 0.0);');
    expect(prep).not.toContain('SURFACE_NORMAL_VEL');
    expect(prep).not.toContain('row_weight');
  });

  it('rejects unsupported contact_surface_normal_velocity and invalid contact_hertz combinations', () => {
    const b = new SceneBuilder();
    const box = b.addBody({ xform: [0, 0, 1, 0, 0, 0, 1], mass: 1 });
    b.addShapeBox(box, { hx: 0.1, hy: 0.1, hz: 0.1 });
    b.addGroundPlane();
    const scene = b.finalize();
    const fakeDevice = {
      features: new Set(),
      limits: { maxComputeInvocationsPerWorkgroup: 256, maxComputeWorkgroupStorageSize: 32768, maxStorageBufferBindingSize: 128 * 1024 * 1024 },
    };
    const expectReject = (opts: Record<string, unknown>, pattern: RegExp) => {
      expect(() => new Sim(fakeDevice as never, scene, opts)).toThrow(pattern);
    };
    expectReject({ solver: { contact_surface_normal_velocity: true } }, /contact_surface_normal_velocity/);
    expectReject({ contactHertz: -10 }, /contact_hertz must be finite and >= 0/);
    expectReject({ contactHertz: Number.NaN }, /contact_hertz must be finite and >= 0/);
    expectReject({ contactHertz: 60, contactDampingRatio: -1 }, /contact_damping_ratio must be finite and >= 0/);
    expectReject({ contactDampingRatio: 2.0 }, /contact_damping_ratio requires contact_hertz > 0/);
    expectReject({ contactHertz: 60, solver: { contact_compliance: true } }, /incompatible with contact_compliance/);
    expectReject({ contactHertz: 60, solver: { friction_mode: 'bisection' } }, /requires friction_mode="fixed_normal"/);
  });

  it('generates clean WGSL with all new and existing flags enabled together', () => {
    const C = legacyC({
      CONV_EPS_ON: 1,
      F_CONV_EPS: 1e-5,
      HERTZ: 1,
      F_CONTACT_HERTZ: 25,
      F_CONTACT_DAMPING: 1.0,
      SAMPLE_SUBSTEPS: 4,
      SLEEP: 1,
      SLEEP_MOTION: 1,
      F_SLEEP_MOTION: 0.004,
      A_SLP_POSE: 5500,
      TORS: 1,
      SPARSE_TORS: 1,
      MAXTORS: 64,
      A_TORS: 5600,
      S_UTORS: 27000,
      S_TMEM: 27512,
      COMPL: 1,
      PATCH: 1,
      EXTRA: 1,
      F_ANCHOR_BETA: 0.2,
      DIRECT_CLOSURE: 1,
      PINCH_BLOCKS: 1,
      HAS_CABLES: 1,
      SG: 1,
      SG32: 1,
      CTI: 1,
      NEST: 1,
      VELITERS: 2,
      ANG: 1,
      ANG_ART: 1,
    });
    assertCleanWGSL(prepareWGSL(C));
    assertCleanWGSL(solveWGSL(C));
  });

  it('emits mass-split rod response in prepareWGSL when HAS_CABLES is enabled, plus unit-normal guard and crank drive', () => {
    const prepNoCables = prepareWGSL(legacyC({ HAS_CABLES: 0 }));
    expect(prepNoCables).not.toContain('fn rod_build_split_response(');
    // Unit-normal guard prevents degenerate/zero-normal NaNs in prepare.
    expect(prepNoCables).toContain('let nl = length(n);');

    const prepCablesAndCrank = prepareWGSL(
      legacyC({
        HAS_CABLES: 1,
        CTRL_KIND: 2,
        CTRL_A: 0,
        CTRL_B: 0,
        ROD_NA: 1,
        ROD_NB: 4,
        ROD_NJ: 4,
        ROD_NCLOS: 1,
        RU_ART: 200,
        RU_JOINT: 210,
        RU_CLOS: 240,
        RD_RESP: 0,
        RD_S: 200,
        RD_DIL: 400,
        RD_H: 600,
        RD_X_C: 800,
        RD_B_COM: 900,
      }),
    );
    assertCleanWGSL(prepCablesAndCrank);
    expect(prepCablesAndCrank).toContain('fn rod_build_split_response(');
    expect(prepCablesAndCrank).toContain('wgt = max(art[A_ROD_ACC + child * 48u + 1u], 1.0);');
    expect(prepCablesAndCrank).toContain('CTRL_KIND == 2u');
  });

  it('emits clean parallel-compiled split stages for prepareSplitStages and solveSplitStages', () => {
    const C = legacyC({ S_LINKHIT: 27000, HAS_FREE_BODIES: 1 });
    const pStages = prepareSplitStages(C);
    expect(pStages.map((s) => s.name)).toEqual(['preparePre', 'prepareSched', 'prepareResp', 'prepareRows', 'preparePatch']);
    for (const st of pStages) {
      assertCleanWGSL(st.code);
      expect(st.code).toContain('@compute @workgroup_size(');
    }
    expect(pStages[0].code).toContain('fn art_factor(');
    expect(pStages[1].code).not.toContain('fn art_fk(');
    expect(pStages[1].code).not.toContain('var<storage, read_write> art:');

    const sStages = solveSplitStages(C);
    expect(sStages.map((s) => s.name)).toEqual(['solveMain', 'solvePost']);
    for (const st of sStages) {
      assertCleanWGSL(st.code);
      expect(st.code).toContain('@compute @workgroup_size(');
    }
    expect(sStages[0].code).toContain('var<workgroup> wng_ex: u32;');
    expect(sStages[0].code).not.toContain('fn art_fk(');
    expect(sStages[0].code).not.toContain('fn solve_unit_batch(');
    expect(sStages[1].code).toContain('fn art_fk(');

    // Split ART slices keep prepare/solve modules minimal.
    expect(ART_ACCESS).not.toContain('fn art_fk(');
    expect(ART_PREPARE_PRE).toContain('fn art_factor(');
    expect(ART_PREPARE_RESP).toContain('fn link_response(');
    expect(ART_PREPARE_DENSE).toContain('fn art_solve_gen(');
    expect(ART_SOLVE).toContain('fn art_fk(');
  });

  it('resolves the refresh intervals', () => {
    const resolve = resolveAmortizationSchedule;
    expect(resolve({ substeps: 8 })).toEqual({ collisionInterval: 1, massMatrixInterval: 1, prepareInterval: 1 });
    expect(resolve({ substeps: 8, collisionInterval: 'frame', massMatrixInterval: 4, prepareInterval: 2 })).toEqual({
      collisionInterval: 8,
      massMatrixInterval: 4,
      prepareInterval: 2,
    });
    expect(resolve({ substeps: 8, prepareInterval: 4 }).collisionInterval).toBe(4);
    expect(resolve({ substeps: 8 }, { collision_interval: 4, prepare_interval: 2, update_mass_matrix_interval: 3 })).toEqual({
      collisionInterval: 4,
      massMatrixInterval: 3,
      prepareInterval: 2,
    });
  });

  it('throws on a refresh interval the scene cannot run', () => {
    const all = { substeps: 8, collisionInterval: 4, massMatrixInterval: 4, prepareInterval: 2 };
    const caps = {
      differentiable: 'differentiable',
      hasCompliance: 'contact_compliance',
      hasTorsion: 'torsional',
      finiteGapGate: 'contact_gap_gate',
      finiteFrictionGapMax: 'contact_friction_gap_max',
      driveModeScaled: 'scaled',
      hasCables: 'cable',
      hasPinch: 'pinch_blocks',
      hasDirectClosure: 'loop joint',
      hasLoops: 'loop joint',
      hasLongestFirst: 'longest_first',
    };
    for (const [cap, message] of Object.entries(caps)) {
      expect(() => resolveAmortizationSchedule(all, {}, { [cap]: true }), cap).toThrow(message);
      expect(() => resolveAmortizationSchedule({ substeps: 8 }, {}, { [cap]: true }), cap).not.toThrow();
    }
    expect(() => resolveAmortizationSchedule({ substeps: 8, collisionInterval: 2, prepareInterval: 4 })).toThrow('must not exceed collisionInterval');
    expect(() => resolveAmortizationSchedule({ substeps: 4, collisionInterval: 8 })).toThrow('4 substeps');
    for (const bad of [0, -1, 1.5, NaN]) expect(() => resolveAmortizationSchedule({ substeps: 8, prepareInterval: bad })).toThrow('whole number');
  });

  it('emits clean WGSL for contactStore/contactUpdate, mass-factor reuse, and PREP_AMORT micro-stepping', () => {
    const C = legacyC({ S_LINKHIT: 27000, HAS_FREE_BODIES: 1, PREP_AMORT: 1, A_VMEAN: 50000, SLEEP: 1 });
    assertCleanWGSL(contactStoreWGSL(C));
    assertCleanWGSL(contactUpdateWGSL(C));

    const pStages = prepareSplitStages(C);
    for (const st of pStages) assertCleanWGSL(st.code);
    expect(pStages[0].code).toContain('let refresh_mass =');
    expect(pStages[0].code).toContain('let art_dt = P.dt * f32(max(P.amort.y, 1u));');
    expect(pStages[1].code).toContain('if (!force_sched && !sleep_changed) { return; }');

    const sStages = solveSplitStages(C);
    for (const st of sStages) assertCleanWGSL(st.code);
    expect(sStages[0].code).toContain('let prep_frozen = (P.amort.x & 16u) != 0u;');
    expect(sStages[0].code).toContain('A_VMEAN');
    expect(sStages[1].code).toContain('let dt_int = P.dt * f32(max(P.amort.y, 1u));');
    expect(sStages[1].code).toContain('if (use_vmean)');
  });

  it('factors the mass matrix every massMatrixInterval substeps, and when its inputs change', () => {
    const stale = (substepCount: number, interval: number, dt = 1, massEpoch = 0, lastMass: object | null = { substep: 4, dt: 1, epoch: 0 }) =>
      (Sim.prototype as any).massStale.call({ substepCount, massEpoch, lastMass }, interval, dt);
    expect(stale(6, 4)).toBe(false);
    expect(stale(8, 4)).toBe(true);
    expect(stale(10, 4)).toBe(true);
    expect(stale(6, 4, 2)).toBe(true);
    expect(stale(6, 4, 1, 1)).toBe(true);
    expect(stale(0, 4, 1, 0, null)).toBe(true);
  });

  it('adds loop and mimic rows to the contact rows of the last schedule, not to the last total', () => {
    const stages = prepareSplitStages(legacyC({ S_LINKHIT: 27000, HAS_FREE_BODIES: 1, NMIMIC: 1, SF_MIMIC: 0 }));
    const code = (name: string) => stages.find((st) => st.name === name)!.code;
    expect(code('prepareSched')).toContain('atomicStore(&sched[S_META + 9u], wscan[WG - 1u] >> 16u)');
    expect(code('prepareRows')).toContain('let ndc = atomicLoad(&sched[S_META + 9u]);');
    expect(code('prepareRows')).not.toContain('atomicLoad(&sched[S_META + 3u])');
  });

  it('keeps the prepareSched early return uniform when sleeping is on', () => {
    const sched = prepareSplitStages(legacyC({ S_LINKHIT: 27000, HAS_FREE_BODIES: 1, SLEEP: 1 })).find((st) => st.name === 'prepareSched')!.code;
    expect(sched).toContain('let sleep_changed = workgroupUniformLoad(&wsleep_changed) != 0u;');
  });

  it('keeps contacts until the last substep before a detection', () => {
    const C = legacyC({ HAS_FREE_BODIES: 1, PREP_AMORT: 1, A_VMEAN: 50000 });
    const codes = [solveWGSL(C), solveSplitStages(C).find((st) => st.name === 'solvePost')!.code];
    for (const code of codes)
      expect(code).toMatch(/\(P\.amort\.x & 32u\) != 0u\) \{\s*atomicStore\(&counters\[0\], 0u\);\s*atomicStore\(&counters\[1\], 0u\);\s*\}/);
  });

  it('skips only the named stage, and throws when it does not exist', () => {
    const run: string[] = [];
    const pass = { setBindGroup() {}, setPipeline: (p: string) => run.push(p), dispatchWorkgroups() {} };
    const sim = { pipes: { solve: { stages: ['solveMain', 'solvePost'].map((name) => ({ name, pipeline: name, groups: 1 })) } } };
    const dispatch = (Sim.prototype as any).dispatchStagesExcept;
    dispatch.call(sim, pass, 'solve', null, 'solvePost');
    expect(run).toEqual(['solveMain']);
    expect(() => dispatch.call(sim, pass, 'solve', null, 'missing')).toThrow('no stage');
  });

  it('emits compact friction-patch pair listing and active-extent tracking in prepare and solve', () => {
    const C = legacyC({
      S_LINKHIT: 27000,
      S_UH_EXT: 27100,
      S_WH_EXT: 27101,
      S_WH_LIST: 27103,
      S_AH_EXT: 28300,
      S_AH_LIST: 28302,
      S_PACT_CNT: 29400,
      S_PACT_LIST: 29401,
      PATCH: 1,
    });

    // Monolithic prepareWGSL / solveWGSL
    const prepMono = prepareWGSL(C);
    const solveMono = solveWGSL(C);
    assertCleanWGSL(prepMono);
    assertCleanWGSL(solveMono);
    expect(prepMono).toContain('let uh_ext = min(atomicLoad(&sched[S_UH_EXT]), UH);');
    expect(prepMono).toContain('let uh_active = min(wscan[WG - 1u] & 0xffffu, UH);');
    expect(prepMono).toContain('let ah_write = atomicLoad(&sched[S_AH_EXT + write_gen]);');
    expect(prepMono).toContain('let wh_write = atomicLoad(&sched[S_WH_EXT + write_gen]);');
    expect(prepMono).toContain('let npact = min(atomicLoad(&sched[S_PACT_CNT]), MAXU);');
    expect(prepMono).toContain('build_patch(atomicLoad(&sched[S_PACT_LIST + pi]));');
    expect(solveMono).toContain('atomicAdd(&sched[S_WH_EXT + write_gen], 1u)');
    expect(solveMono).toContain('atomicAdd(&sched[S_AH_EXT + (1u - P.parity)], 1u)');

    // Split stages prepareSplitStages / solveSplitStages
    const pStages = prepareSplitStages(C);
    const sStages = solveSplitStages(C);
    for (const st of [...pStages, ...sStages]) {
      assertCleanWGSL(st.code);
    }
    const preStage = pStages.find((s) => s.name === 'preparePre')!;
    const schedStage = pStages.find((s) => s.name === 'prepareSched')!;
    const patchStage = pStages.find((s) => s.name === 'preparePatch')!;
    const postStage = sStages.find((s) => s.name === 'solvePost')!;
    expect(preStage.code).toMatch(/if \(reschedule\) \{\s*let uh_ext = min\(atomicLoad\(&sched\[S_UH_EXT\]\), UH\);/);
    expect(preStage.code).toContain('let ah_write = atomicLoad(&sched[S_AH_EXT + write_gen]);');
    expect(preStage.code).toContain('let wh_write = atomicLoad(&sched[S_WH_EXT + write_gen]);');
    expect(schedStage.code).toMatch(/if \(!force_sched && sleep_changed\) \{\s*let uh_ext = min\(atomicLoad\(&sched\[S_UH_EXT\]\), UH\);/);
    expect(schedStage.code).toContain('let uh_active = min(wscan[WG - 1u] & 0xffffu, UH);');
    expect(patchStage.code).toContain('let npact = min(atomicLoad(&sched[S_PACT_CNT]), MAXU);');
    expect(patchStage.code).toContain('build_patch(atomicLoad(&sched[S_PACT_LIST + pi]));');
    expect(postStage.code).toContain('atomicAdd(&sched[S_WH_EXT + write_gen], 1u)');
    expect(postStage.code).toContain('atomicAdd(&sched[S_AH_EXT + (1u - P.parity)], 1u)');
  });

  it('wires in-sweep pinch_blocks APG solve in monolithic and split solve WGSL for SG32=0 and SG32=1', () => {
    for (const sg32 of [0, 1]) {
      for (const velIters of [0, 2]) {
        const C = legacyC({
          PINCH_BLOCKS: 1,
          S_PINCH_OWNED: 27000,
          SG: sg32,
          SG32: sg32,
          VELITERS: velIters,
        });

        const mono = solveWGSL(C);
        const stages = solveSplitStages(C);
        const mainStage = stages.find((st) => st.name === 'solveMain')!;
        const postStage = stages.find((st) => st.name === 'solvePost')!;

        expect(mainStage.uses).toContain('pinchU');
        expect(mainStage.uses).toContain('pinchF');
        expect(postStage.uses).not.toContain('pinchU');
        expect(postStage.uses).not.toContain('pinchF');
        assertCleanWGSL(postStage.code);

        for (const code of [mono, mainStage.code]) {
          assertCleanWGSL(code);
          expect(code).toContain('@group(0) @binding(15) var<storage, read_write> pinchU: array<u32>;');
          expect(code).toContain('@group(0) @binding(16) var<storage, read_write> pinchF: array<f32>;');
          // Regular PGS sweeps skip S_PINCH_OWNED contacts while still applying warm-start (mode == 0u).
          expect(code).toContain('if (mode != 0u && atomicLoad(&sched[S_PINCH_OWNED + i]) != 0u) { continue; }');
          // Real APG solver is emitted (not the empty stub).
          expect(code).toContain('fn pinch_apg_solve_wg(');
          expect(code).toContain('fn solve_pinch_blocks(tid: u32, it: u32)');
          expect(code).not.toContain('fn solve_pinch_blocks(tid: u32, it: u32) {}');
          // In-sweep execution order: gravity -> sweep -> solve_pinch_blocks (-> vpass when VELITERS > 0).
          const gravIdx = code.indexOf('P.gravity.xyz * P.dt');
          const callIdx = code.indexOf('solve_pinch_blocks(tid, P.iterations);');
          expect(gravIdx).toBeGreaterThan(-1);
          expect(callIdx).toBeGreaterThan(gravIdx);
          if (velIters > 0) {
            const vpassIdx = code.indexOf('vpass = true;');
            expect(vpassIdx).toBeGreaterThan(callIdx);
          }
          if (sg32 === 1) {
            expect(code).toContain('enable subgroups;');
            expect(code).toContain('subgroupShuffle');
          } else {
            expect(code).not.toContain('enable subgroups;');
            expect(code).not.toContain('subgroupShuffle');
            expect(code).toContain('pRedF');
          }
        }
      }
    }
  });

  it('validates JT_DISTANCE tree joints and PRISMATIC/FIXED dense loop closures with naga', () => {
    const C = legacyC({
      SLEEP: 1,
      NLOOP: 2,
      DIRECT_CLOSURE: 0,
      JT_FIXED: 3,
      JT_DISTANCE: 5,
    });
    const prepMono = prepareWGSL(C);
    const solveMono = solveWGSL(C);
    assertCleanWGSL(prepMono);
    assertCleanWGSL(solveMono);
    expect(prepMono).toContain('fn dof_dist_hinv(');
    expect(prepMono).toContain('link_type(l) == JT_DISTANCE');
    expect(prepMono).toContain('link_type(ai.x) != JT_FREE && link_type(ai.x) != JT_DISTANCE');
    expect(prepMono).toContain('if (lkind == 3u)');
    expect(prepMono).toContain('if (lkind == 4u)');
    // `a < b, c > d` parses as a template list in Tint, which naga accepts.
    expect(solveMono).not.toMatch(/\(\w+(\.\w+)? < [^()]*, [^()]* > /);
    expect(solveMono).toContain('if (link_type(l) == JT_DISTANCE)');
    expect(solveMono).toContain('t == JT_FREE || t == JT_DISTANCE');
    for (const st of [...prepareSplitStages(C), ...solveSplitStages(C)]) {
      assertCleanWGSL(st.code);
    }
  });

  it('validates two-way rod_anchors WGSL across spatial, chunked, and non-spatial solve paths with naga', () => {
    const variants: Array<Record<string, number>> = [
      { ROD_ALL_SPATIAL: 1, ROD_CHUNK_ON: 0, SG: 0, SG32: 0 },
      { ROD_ALL_SPATIAL: 1, ROD_CHUNK_ON: 1, ROD_NCHUNK: 4, ROD_ALL_CHUNKED: 1, SG: 0, SG32: 0 },
      { ROD_ALL_SPATIAL: 0, ROD_CHUNK_ON: 0, SG: 0, SG32: 0 },
    ];
    for (const variant of variants) {
      const C = legacyC({
        HAS_CABLES: 1,
        SLEEP: 1,
        ROD_NA: 2,
        ROD_NB: 4,
        ROD_NCLOS: 0,
        ROD_REACTION: 1,
        ROD_SLEEP_ON: 1,
        RU_ART: 100,
        RU_JOINT: 120,
        RU_SB: 180,
        RU_ANCHOR: 200,
        RU_CLOS: 210,
        RU_CHUNK_ART: 220,
        RU_CHUNK: 230,
        RF_JOINT: 100,
        RF_ANCHOR: 200,
        RF_CLOS: 210,
        A_ROD_Q: 9000,
        A_ROD_QD: 9100,
        A_ROD_VHAT: 9200,
        A_ROD_REC: 9300,
        A_ROD_ACC: 10000,
        A_ROD_TWIST: 10400,
        A_ROD_SLP: 10500,
        A_ROD_IMP: 10520,
        A_ROD_EXTRA: 10600,
        A_ROD_CLOS: 10700,
        A_ROD_CLOS_K: 10800,
        A_ROD_ANC_IMP: 10900,
        A_ROD_RESP: 11000,
        A_ROD_RESP_EXACT: 11200,
        A_ROD_ACT: 11400,
        A_ROD_WGT: 11420,
        A_ROD_CHUNK: 11440,
        ...variant,
      });
      const hooks = rodTreeSolveHooksWGSL(C);
      assertCleanWGSL(prepareWGSL(C));
      assertCleanWGSL(solveWGSL(C, { rodHooks: hooks }));
      for (const st of [...prepareSplitStages(C), ...solveSplitStages(C, { rodHooks: hooks })]) {
        assertCleanWGSL(st.code);
      }
    }
  }, 30_000);
});
