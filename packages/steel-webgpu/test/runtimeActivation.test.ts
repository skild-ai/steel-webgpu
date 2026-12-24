import { describe, expect, it } from 'vite-plus/test';
import { ART } from '../src/artwgsl.js';
import { Sim, TemplatePool } from '../src/index.js';
import { broadWGSL } from '../src/wgsl/broad.js';
import { BODY } from '../src/wgsl/common.js';
import { prepareWGSL } from '../src/wgsl/prepare.js';
import { solveSplitStages, solveWGSL } from '../src/wgsl/solve.js';

function makeMinimalC(overrides: Record<string, number> = {}): Record<string, number> {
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
    F_REST_VEL: 0.1,
    F_REST_FRAC: 0.0,
    F_COMPL_BETA: 0.2,
    F_COMPL_GAMMA: 0.0,
    F_TORSION: 0.0,
    COMPL: 0,
    HERTZ: 0,
    SWEEP_VEL: 1,
    DETECT_EVERY_SUBSTEP: 0,
    LONGEST_FIRST: 1,
    HAS_FREE: 1,
    HAS_ART: 1,
    HAS_CABLES: 0,
    HAS_SDF: 0,
    HAS_DIRECT_CLOSURE: 0,
    HAS_PINCH_BLOCKS: 0,
    SLEEP: 1,
    SLEEP_MOTION: 0,
    F_SLEEP_LIN: 0.05,
    F_SLEEP_ANG: 0.05,
    F_SLEEP_TIME: 0.5,
    F_SLEEP_MOTION_SQ: 0.0,
    REQ_SLEEP_SUPP: 0,
    VELITERS: 0,
    WARM_SEED: 1,
    CONV_EPS_ON: 0,
    F_CONV_EPS: 0.0,
    SPARSE_TORS: 0,
    TORSION: 0,
    TORS_MAX: 0,
    FRICTION_COMBINE: 0,
    REST_COMBINE: 0,
    ART_PAR: 0,
    VLIM_ON: 0,
    F_VLIM_FRAC: 0.9,
    WG: 64,
    SF_BODY: 0,
    SF_SHAPE: 64,
    SF_LINK: 176,
    SF_DOF: 212,
    SF_HAABB: 242,
    SF_LOOP: 274,
    SF_MIMIC: 274,
    SU_FILTER: 0,
    SU_ART: 32,
    SU_ACON: 40,
    P_BODY: 0,
    P_SHAPE: 16,
    P_AABB: 48,
    P_PREV: 80,
    A_Q: 0,
    A_QD: 16,
    A_QDH: 32,
    A_TGT: 48,
    A_LINK: 64,
    A_LIM: 512,
    A_DRV: 528,
    A_JFL: 536,
    A_JF: 544,
    A_BF: 552,
    A_SLP: 616,
    A_SLP_POSE: 656,
    A_SNAP: 656,
    A_HINV: 720,
    A_VLG: 728,
    A_AVL: 736,
    S_META: 0,
    S_USTART: 8,
    S_USIZE: 264,
    S_CSTART: 520,
    S_PCOL: 600,
    S_RUNIT: 1112,
    S_UTP: 1624,
    S_UTC: 1880,
    S_SHCNT: 2136,
    S_SHLIST: 2200,
    S_SLOT: 2208,
    S_UF: 2400,
    S_UFF: 2410,
    AH: 256,
    ...overrides,
  };
}

/** Lightweight mock Sim instance exercising Sim.prototype.setBodyActive / setArticulationActivity / reset. */
function makeMockSim(
  NB: number,
  NA: number,
  bodyArtMap: number[] = [],
  opts: {
    bodyKindMap?: number[];
    warmStart?: number;
    warmSize?: number;
    supportsClearBuffer?: boolean;
    C?: Record<string, number>;
  } = {},
) {
  const SF_BODY = 0;
  const statF = new Float32Array(NB * 32);
  const bodyKind: number[] = [];
  for (let b = 0; b < NB; b++) {
    const o = (SF_BODY + b * 8) * 4;
    const art = bodyArtMap[b] ?? -1;
    const kind = opts.bodyKindMap?.[b] ?? (art >= 0 ? 2 : 1);
    bodyKind.push(kind);
    statF[o + 1] = kind;
    statF[o + 2] = art;
    statF[o + 31] = 0; // flags = 0 (active, dynamic, gravity enabled)
  }
  const writes: Array<{ buffer: string; offset: number; byteLength: number; data: Float32Array | Uint32Array }> = [];
  const clears: Array<{ buffer: string }> = [];
  const warmSize = opts.warmSize ?? 128;
  const buffers = {
    statF: { name: 'statF', size: statF.byteLength },
    poses: { name: 'poses', size: NB * 32 },
    vel: { name: 'vel', size: NB * 32 },
    art: { name: 'art', size: (NB + NA) * 16 },
    warm: { name: 'warm', size: warmSize },
    sched: { name: 'sched', size: 64 },
    counters: { name: 'counters', size: 64 },
    stats: { name: 'stats', size: 64 },
  };
  const sim = Object.create(Sim.prototype);
  sim.NB = NB;
  sim.NA = NA;
  sim.bodyKind = bodyKind;
  sim._bodyActive = new Array(NB).fill(true);
  sim._artActive = new Array(NA).fill(true);
  sim._tapeHadInactive = false;
  sim.statF = statF;
  sim.massEpoch = 0;
  sim.opts = { warmStart: opts.warmStart ?? 1, substeps: 1, regularization: 0 };
  sim.C = { SLEEP: 1, ...(opts.C ?? {}) };
  sim.layout = { SF: { SF_BODY }, A: { A_SLP: 0 } };
  sim.buffers = buffers;
  sim.initial = {
    bodyPose: new Float32Array(NB * 8),
    bodyVel: new Float32Array(NB * 8),
    art: new Float32Array((NB + NA) * 4),
  };
  const supportsClearBuffer = opts.supportsClearBuffer ?? true;
  sim.device = {
    ...(supportsClearBuffer
      ? {
          createCommandEncoder() {
            return {
              clearBuffer(buf: { name: string }) {
                clears.push({ buffer: buf.name });
              },
              finish() {
                return {};
              },
            };
          },
        }
      : {}),
    queue: {
      submit() {},
      writeBuffer(buf: { name: string }, offset: number, data: Float32Array | Uint32Array | ArrayBuffer, dataOffset = 0, size?: number) {
        const view =
          data instanceof ArrayBuffer
            ? new Uint32Array(data, dataOffset, (size ?? data.byteLength) / 4)
            : data instanceof Uint32Array
              ? new Uint32Array(data.buffer, data.byteOffset, data.length)
              : new Float32Array(data.buffer, data.byteOffset, data.length);
        writes.push({ buffer: buf.name, offset, byteLength: view.byteLength, data: view.slice() });
      },
    },
  };
  return { sim, statF, writes, clears };
}

describe('TemplatePool', () => {
  it('supports O(1) acquire, release, exhaustion, and recycling', () => {
    const pool = new TemplatePool(3);
    expect(pool.capacity).toBe(3);
    expect(pool.activeCount).toBe(0);
    expect(pool.availableCount).toBe(3);
    expect(pool.activeMask).toEqual([false, false, false]);

    const s0 = pool.acquire({ position: [0, 0, 1], rotation: [0, 0, 0, 1] }, [0, 0, 0, 0, 0, 0]);
    const s1 = pool.acquire({ position: [1, 0, 1], rotation: [0, 0, 0, 1] });
    const s2 = pool.acquire();
    expect([s0, s1, s2]).toEqual([0, 1, 2]);
    expect(pool.activeCount).toBe(3);
    expect(pool.availableCount).toBe(0);
    expect(pool.isActive(1)).toBe(true);

    // Exhausted pool returns null.
    expect(pool.acquire()).toBeNull();

    // Release is idempotent and recycles slot 1.
    expect(pool.release(1)).toBe(true);
    expect(pool.release(1)).toBe(false);
    expect(pool.release(99)).toBe(false);
    expect(pool.activeCount).toBe(2);
    expect(pool.isActive(1)).toBe(false);
    expect(pool.getPose(1)).toBeNull();

    const recycled = pool.acquire({ position: [5, 0, 2], rotation: [0, 0, 0, 1] }, [0, 0, -2, 0, 0, 0]);
    expect(recycled).toBe(1);
    expect(pool.activeCount).toBe(3);
    expect(pool.getPose(1)).toEqual({ position: [5, 0, 2], rotation: [0, 0, 0, 1] });
    expect(pool.getTwist(1)).toEqual([0, 0, -2, 0, 0, 0]);

    pool.releaseAll();
    expect(pool.activeCount).toBe(0);
    expect(pool.availableCount).toBe(3);
    expect(pool.activeMask).toEqual([false, false, false]);
  });

  it('accepts custom non-contiguous slot indices and rejects duplicates', () => {
    const pool = new TemplatePool([10, 20, 30]);
    expect(pool.acquire()).toBe(10);
    expect(pool.acquire()).toBe(20);
    expect(pool.isActive(10)).toBe(true);
    expect(pool.isActive(30)).toBe(false);
    expect(() => new TemplatePool([1, 2, 1])).toThrow(/duplicate slot index/);
  });
});

describe('Sim runtime activation API', () => {
  it('toggles body inactive bit (8), wakes sleep node, and clears warm-start via clearBuffer without rebuilding pipelines', () => {
    const { sim, statF, writes, clears } = makeMockSim(3, 0, [], { warmStart: 1, supportsClearBuffer: true });
    sim.setBodyActive(1, false);
    expect(statF[1 * 32 + 31]).toBe(8);
    expect(sim.massEpoch).toBe(1);
    expect(sim._bodyActive).toEqual([true, false, true]);
    expect(writes.some((w) => w.buffer === 'statF' && w.offset === (1 * 32 + 31) * 4 && w.data[0] === 8)).toBe(true);
    expect(writes.some((w) => w.buffer === 'art' && w.offset === 1 * 16)).toBe(true);
    expect(clears).toEqual([{ buffer: 'warm' }]);
    expect(writes.some((w) => w.buffer === 'warm')).toBe(false);

    // No-op when unchanged.
    const prevWrites = writes.length;
    const prevClears = clears.length;
    sim.setBodyActive(1, false);
    expect(writes.length).toBe(prevWrites);
    expect(clears.length).toBe(prevClears);

    // Reactivate body 1.
    sim.setBodyActive(1, true);
    expect(statF[1 * 32 + 31]).toBe(0);
    expect(sim.massEpoch).toBe(2);
    expect(sim._bodyActive).toEqual([true, true, true]);
    expect(clears.length).toBe(2);
  });

  it('rejects setBodyActive on cable segments (bodyKind 4) and articulated links (bodyKind 2/3)', () => {
    const { sim } = makeMockSim(4, 1, [-1, 0, 0, -1], { bodyKindMap: [1, 3, 2, 4] });
    // Free body 0 succeeds.
    expect(() => sim.setBodyActive(0, false)).not.toThrow();
    // Articulated links (immovable root kind 3 and movable link kind 2) throw.
    expect(() => sim.setBodyActive(1, false)).toThrow(/cannot target a single link of an articulation/);
    expect(() => sim.setBodyActive(2, false)).toThrow(/cannot target a single link of an articulation/);
    // Cable segment (kind 4) throws.
    expect(() => sim.setBodyActive(3, false)).toThrow(/not supported on cable segments/);
  });

  it('setArticulationActive / setArticulationActivity always index 0..<NA and throw when NA === 0 or length mismatches', () => {
    // Scene with 3 free bodies and NA = 0: articulation APIs never silently fall back to body indexing.
    const freeOnly = makeMockSim(3, 0);
    expect(() => freeOnly.sim.setArticulationActive(0, false)).toThrow(/out of range/);
    expect(() => freeOnly.sim.setArticulationActivity([false, true, true])).toThrow(/expects length 0/);
    expect(() => freeOnly.sim.setArticulationActivity([])).not.toThrow();

    // 4 bodies: bodies 0,1 belong to articulation 0; bodies 2,3 belong to articulation 1.
    const { sim, statF } = makeMockSim(4, 2, [0, 0, 1, 1]);
    sim.setArticulationActivity([false, true]);
    expect(statF[31]).toBe(8);
    expect(statF[1 * 32 + 31]).toBe(8);
    expect(statF[2 * 32 + 31]).toBe(0);
    expect(statF[3 * 32 + 31]).toBe(0);
    expect(sim._artActive).toEqual([false, true]);

    sim.setArticulationActive(0, true);
    expect(statF[31]).toBe(0);
    expect(statF[1 * 32 + 31]).toBe(0);
    expect(sim._artActive).toEqual([true, true]);

    expect(() => sim.setArticulationActivity([true])).toThrow(/expects length 2/);
    expect(() => sim.setArticulationActive(5, false)).toThrow(/out of range/);
    expect(() => sim.setArticulationActive(-1, false)).toThrow(/out of range/);
    expect(() => sim.setBodyActive(-1, false)).toThrow(/out of range/);
  });

  it('setArticulationActivity on a 48-body scene clears warm-start at most once with 0 CPU upload bytes', () => {
    // 16 articulations × 3 links each = 48 bodies.
    const bodyArtMap = Array.from({ length: 48 }, (_, b) => Math.floor(b / 3));
    const { sim, writes, clears } = makeMockSim(48, 16, bodyArtMap, {
      warmStart: 1,
      warmSize: 1024 * 1024,
      supportsClearBuffer: true,
    });
    sim.setArticulationActivity(new Array(16).fill(false));
    expect(clears).toEqual([{ buffer: 'warm' }]);
    const warmUploadBytes = writes.filter((w) => w.buffer === 'warm').reduce((sum, w) => sum + w.byteLength, 0);
    expect(warmUploadBytes).toBe(0);

    // Fallback when clearBuffer is unavailable still uploads warm-start at most once (not 48x).
    const fallback = makeMockSim(48, 16, bodyArtMap, {
      warmStart: 1,
      warmSize: 1024,
      supportsClearBuffer: false,
    });
    fallback.sim.setArticulationActivity(new Array(16).fill(false));
    const warmWrites = fallback.writes.filter((w) => w.buffer === 'warm');
    expect(warmWrites.length).toBe(1);
    expect(warmWrites[0].byteLength).toBe(1024);

    // When warmStart is disabled (0), warm buffer is not cleared at all.
    const noWarm = makeMockSim(48, 16, bodyArtMap, {
      warmStart: 0,
      warmSize: 1024 * 1024,
      supportsClearBuffer: true,
    });
    noWarm.sim.setArticulationActivity(new Array(16).fill(false));
    expect(noWarm.clears.length).toBe(0);
    expect(noWarm.writes.some((w) => w.buffer === 'warm')).toBe(false);
  });

  it('reset() preserves body and articulation activity masks while clearing _tapeHadInactive', () => {
    const { sim, statF, writes } = makeMockSim(4, 1, [-1, -1, 0, 0]);
    sim.setBodyActive(0, false);
    sim.setArticulationActive(0, false);
    sim._tapeHadInactive = true;
    expect(statF[31]).toBe(8);
    expect(statF[2 * 32 + 31]).toBe(8);
    expect(statF[3 * 32 + 31]).toBe(8);
    expect(sim._bodyActive).toEqual([false, true, false, false]);
    expect(sim._artActive).toEqual([false]);

    writes.length = 0;
    sim.reset();
    expect(statF[31] & 8).toBe(8);
    expect(statF[1 * 32 + 31] & 8).toBe(0);
    expect(statF[2 * 32 + 31] & 8).toBe(8);
    expect(statF[3 * 32 + 31] & 8).toBe(8);
    expect(sim._bodyActive).toEqual([false, true, false, false]);
    expect(sim._artActive).toEqual([false]);
    expect(sim._tapeHadInactive).toBe(false);
    expect(writes.some((w) => w.buffer === 'statF')).toBe(false);
  });

  it('rejects runtime activity on models with loop closures or mimic joints', () => {
    for (const [label, cOverride] of [
      ['NLOOP', { NLOOP: 1 }],
      ['NCLOS', { NCLOS: 1 }],
      ['NMIMIC', { NMIMIC: 1 }],
    ] as const) {
      const { sim } = makeMockSim(3, 1, [-1, 0, 0], { C: cOverride });
      expect(() => sim.setBodyActive(0, false), label).toThrow(/loop closures or mimic joints/);
      expect(() => sim.setArticulationActive(0, false), label).toThrow(/loop closures or mimic joints/);
      expect(() => sim.setArticulationActivity([false]), label).toThrow(/loop closures or mimic joints/);
    }
  });

  it('Sim.backward() throws when a rollout was taped with an inactive body', async () => {
    const { sim } = makeMockSim(2, 0, [], { warmStart: 0 });
    sim.ND = 0;
    sim.differentiable = true;
    sim.tapeSteps = 0;
    sim.tapeOverflowed = false;
    sim.tapeMassSnaps = [];
    sim.frameSlot = 0;
    sim.prepBlockCount = 0;
    sim.amortization = { collisionInterval: 1, massMatrixInterval: 1, prepareInterval: 1 };
    sim.massStale = () => true;
    sim.scene = { json: { fps: 60 } };
    sim.solver = { contact_compliance: 0 };
    sim.tapeLayout = { constants: { TAPE_MAX_STEPS: 8, TAPE_MAX_CONTACTS: 16 } };
    sim.tapeCtrlRing = [{ buf: { name: 'tapeCtrl' }, tapeGroup2: {} }];
    sim.diffPipes = {
      group0: {},
      capDofs: { pipeline: {} },
      capBodies: { pipeline: {} },
      capRows: { pipeline: {} },
      capExtra: { pipeline: {} },
    };
    sim.pipes = { solve: {} };
    sim.nextSubstep = () => ({});
    sim.dispatch = () => {};
    sim.advanceClock = () => {};
    const noopEnc = {
      beginComputePass() {
        return {
          setBindGroup() {},
          setPipeline() {},
          dispatchWorkgroups() {},
          end() {},
        };
      },
    };

    // Deactivate body 0 and record a taped frame.
    sim.setBodyActive(0, false);
    sim.encodeFrame(noopEnc);
    expect(sim.tapeSteps).toBe(1);
    expect(sim._tapeHadInactive).toBe(true);
    await expect(sim.backward()).rejects.toThrow(
      'Sim.backward(): inactive bodies/articulations are not yet supported in GPU backward; refusing to return unconstrained gradients',
    );

    // Even if reactivated afterwards, the recorded tape still contained an inactive body.
    sim.setBodyActive(0, true);
    await expect(sim.backward()).rejects.toThrow(
      'Sim.backward(): inactive bodies/articulations are not yet supported in GPU backward; refusing to return unconstrained gradients',
    );

    // Also rejects if taped while active and deactivated before calling backward().
    sim.reset();
    expect(sim._tapeHadInactive).toBe(false);
    sim.encodeFrame(noopEnc);
    expect(sim._tapeHadInactive).toBe(false);
    sim.setBodyActive(0, false);
    await expect(sim.backward()).rejects.toThrow(
      'Sim.backward(): inactive bodies/articulations are not yet supported in GPU backward; refusing to return unconstrained gradients',
    );
  });
});

describe('WGSL active-mask guards', () => {
  it('emits body_inactive and art_inactive guards across broad, prepare, art, and solve kernels', () => {
    const C = makeMinimalC();
    expect(BODY).toContain('fn body_inactive(b: i32) -> bool');
    expect(BODY).toContain('(body_flags(b) & 8u) != 0u');

    const broad = broadWGSL(C);
    expect(broad).toContain('if (body_inactive(bi) || body_inactive(bj)) { return; }');

    const prep = prepareWGSL(C);
    expect(prep).toContain('if (body_inactive(a) || body_inactive(b)) { return true; }');

    expect(ART).toContain('fn art_inactive(a: u32) -> bool');
    expect(ART).toContain('if (ai.y > 0u && body_inactive(link_body(ai.x))) { return; }');

    const solve = solveWGSL(C);
    expect(solve).toContain('if ((fl & 8u) != 0u)');
    expect(solve).toContain('if (body_inactive(i32(b))) { vel[b * 2u] = vec4f(0.0); vel[b * 2u + 1u] = vec4f(0.0); continue; }');
    expect(solve).toContain('if (art_inactive(a)) { return false; }');
    const propStart = solve.indexOf('fn art_propagate(a: u32, vlim: bool, rows: bool)');
    expect(propStart).toBeGreaterThan(-1);
    expect(solve.slice(propStart, propStart + 160)).toContain('if (art_inactive(a)) { return; }');

    const split = solveSplitStages(C);
    const allSplitSrc = split.map((s: { code?: string; src?: string }) => s.code ?? s.src ?? JSON.stringify(s)).join('\n');
    expect(allSplitSrc).toContain('if (body_inactive(i32(b)))');
    expect(allSplitSrc).toContain('if (ai.y > 0u && body_inactive(link_body(ai.x)))');

    // Level-parallel integrator checks art_inactive consistently instead of per-link body_inactive.
    const parC = makeMinimalC({ NA: 2, NL: 8, NLP: 8, MAXLP: 8, MAXPATH: 4 });
    const parSolve = solveWGSL(parC);
    const fnStart = parSolve.indexOf('fn art_integrate_fk_wg(tid: u32)');
    expect(fnStart).toBeGreaterThan(-1);
    const fnBody = parSolve.slice(fnStart, fnStart + 2000);
    expect(fnBody).toContain('art_inactive(u32(body_art(link_body(l))))');
    expect(fnBody).not.toContain('body_inactive(link_body(l))');
  });
});
