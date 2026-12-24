import { describe, expect, test } from 'vite-plus/test';
import {
  JOINT_CABLE,
  JT_FIXED,
  JT_FREE,
  compileRodTree,
  createRodTreeState,
  parseCableScene,
  quatFromAxisAngle,
  resetDahlState,
  rodAngularMeasure,
  serializeCableScene,
  stepRodTreeCPU,
  validateCableDescriptor,
} from '../src/cable.js';
import {
  CABLE_COLORED_HELPERS,
  ROD_MATERIAL_WGSL,
  rodTreeBackwardABAWGSL,
  rodTreeFactorWGSL,
  rodTreeForwardWGSL,
  rodTreeIntegrateWGSL,
  rodTreeSolveHooksWGSL,
} from '../src/wgsl/cable.js';
import { prepareSplitStages, prepareWGSL } from '../src/wgsl/prepare.js';
import { solveSplitStages, solveWGSL } from '../src/wgsl/solve.js';

import { SceneBuilder } from '../src/builder.js';
import { Sim } from '../src/sim.js';

function makeStraightPoints(nSegments: number, segLen: number, axis: [number, number, number] = [1, 0, 0]) {
  const pts: [number, number, number][] = [];
  for (let i = 0; i <= nSegments; i++) {
    pts.push([axis[0] * i * segLen, axis[1] * i * segLen, axis[2] * i * segLen]);
  }
  return pts;
}

describe('validateCableDescriptor', () => {
  test('accepts valid extensible and inextensible cable descriptors', () => {
    const ext = validateCableDescriptor({
      points: makeStraightPoints(5, 0.1),
      extensible: true,
      radius: 0.01,
      density: 1200,
      bendStiffness: 2.0,
      twistStiffness: 1.5,
      stretchStiffness: 500.0,
      bendDamping: 0.05,
      restPositions: [[0, 0, 0, 0, 0, 0, 1]],
    });
    expect(ext.valid).toBe(true);
    expect(ext.errors).toEqual([]);
    expect(ext.rodTreeEligible).toBe(true);

    const inext = validateCableDescriptor({
      points: makeStraightPoints(5, 0.1),
      extensible: false,
      radius: 0.008,
      bendStiffness: 1.0,
      twistStiffness: 1.0,
      bendDamping: 0.02,
      restPositions: [[0, 0, 0, 1]],
    });
    expect(inext.valid).toBe(true);
    expect(inext.errors).toEqual([]);
    expect(inext.rodTreeEligible).toBe(true);
  });

  test('rejects invalid rest lengths, negative stiffness/damping, and bad restPosition', () => {
    // Degenerate zero-length segment
    const zeroSeg = validateCableDescriptor({
      points: [
        [0, 0, 0],
        [0, 0, 0],
        [1, 0, 0],
      ],
      extensible: false,
    });
    expect(zeroSeg.valid).toBe(false);
    expect(zeroSeg.errors.some((e) => e.includes('length'))).toBe(true);

    // Negative stiffness & damping
    const negStiff = validateCableDescriptor({
      segmentLengths: [0.1, 0.1],
      bendStiffness: -5,
      bendDamping: -0.1,
    });
    expect(negStiff.valid).toBe(false);
    expect(negStiff.errors.some((e) => e.includes('bendStiffness'))).toBe(true);
    expect(negStiff.errors.some((e) => e.includes('bendDamping'))).toBe(true);

    // Nonzero translational restPosition on extensible cable (steel-metal 833c060)
    const badTransRest = validateCableDescriptor({
      points: makeStraightPoints(3, 0.1),
      extensible: true,
      restPositions: [[0.05, 0, 0, 0, 0, 0, 1]],
    });
    expect(badTransRest.valid).toBe(false);
    expect(badTransRest.errors.some((e) => e.includes('nonzero translational restPosition'))).toBe(true);

    // Wrong restPosition length for inextensible cable
    const badInextRest = validateCableDescriptor({
      points: makeStraightPoints(3, 0.1),
      extensible: false,
      restPositions: [[0, 0, 0, 0, 0, 0, 1]],
    });
    expect(badInextRest.valid).toBe(false);
    expect(badInextRest.errors.some((e) => e.includes('expected 4'))).toBe(true);
  });

  test('enforces RodTree eligibility guards (833c060 / b7a1946 / b4d7dc8)', () => {
    const res = validateCableDescriptor({
      points: makeStraightPoints(4, 0.1),
      extensible: false,
      restitution: 0.2,
      jointFriction: 0.1,
      solverOptions: {
        velocityIterations: 2,
        contactHertz: 60,
        freeRigidTorsionalFriction: 0.05,
      },
    });
    expect(res.valid).toBe(true);
    expect(res.rodTreeEligible).toBe(false);
    expect(res.rodTreeReasons.length).toBeGreaterThanOrEqual(4);
  });
});

describe('compileRodTree', () => {
  test('compiles a 10-segment cantilever rod with valid topology and GPU buffers', () => {
    const tree = compileRodTree([
      {
        points: makeStraightPoints(10, 0.1),
        extensible: false,
        radius: 0.01,
        density: 1200,
        bendStiffness: 1.5,
        twistStiffness: 1.0,
        bendDamping: 0.05,
      },
    ]);

    expect(tree.articulationCount).toBe(1);
    expect(tree.jointCount).toBe(10);
    expect(tree.bodyCount).toBe(10);
    expect(tree.dofCount).toBe(30);
    expect(tree.coordCount).toBe(40);
    expect(tree.jointType[0]).toBe(JOINT_CABLE);
    expect(tree.parentJoint[0]).toBe(-1);
    for (let j = 1; j < 10; j++) {
      expect(tree.parentJoint[j]).toBe(j - 1);
      expect(tree.subtreeStart[j]).toBe(j);
      expect(tree.subtreeEnd[j]).toBe(9);
    }
    expect(tree.subtreeStart[0]).toBe(0);
    expect(tree.subtreeEnd[0]).toBe(9);

    expect(tree.rodStatF.length).toBeGreaterThan(0);
    expect(tree.rodStatU.length).toBeGreaterThan(0);
    expect(tree.rodStatF.every(Number.isFinite)).toBe(true);
    expect(tree.rodStatU[1]).toBe(10); // jointCount
    expect(tree.rodStatU[2]).toBe(10); // bodyCount
  });

  test('compiles a branched cable tree with contiguous DFS subtree ranges', () => {
    // Trunk: 3 segments (bodies 0, 1, 2), then two branches off body 2:
    // Branch A: 2 segments, Branch B: 3 segments.
    const tree = compileRodTree([
      {
        name: 'trunk',
        points: makeStraightPoints(3, 0.1, [0, 0, 1]),
        extensible: false,
      },
      {
        name: 'branchA',
        points: [
          [0, 0, 0.3],
          [0.1, 0, 0.4],
          [0.2, 0, 0.5],
        ],
        extensible: false,
        parentBody: 2,
      },
      {
        name: 'branchB',
        points: [
          [0, 0, 0.3],
          [-0.1, 0, 0.4],
          [-0.2, 0, 0.5],
          [-0.3, 0, 0.6],
        ],
        extensible: true,
        parentBody: 2,
      },
    ]);

    expect(tree.articulationCount).toBe(1);
    expect(tree.jointCount).toBe(8);
    expect(tree.bodyCount).toBe(8);
    // Topological invariant: every parent joint appears strictly before its children
    for (let j = 0; j < tree.jointCount; j++) {
      const pj = tree.parentJoint[j];
      expect(pj).toBeLessThan(j);
      expect(tree.subtreeEnd[j]).toBeGreaterThanOrEqual(tree.subtreeStart[j]);
      if (pj >= 0) {
        expect(tree.subtreeEnd[j]).toBeLessThanOrEqual(tree.subtreeEnd[pj]);
      }
    }
    // Root subtree covers all 8 joints
    expect(tree.subtreeStart[0]).toBe(0);
    expect(tree.subtreeEnd[0]).toBe(7);
    // Trunk tip (joint 2) has 2 child branches covering joints 3..7
    expect(tree.subtreeEnd[2]).toBe(7);
  });
});

describe('stepRodTreeCPU', () => {
  test('(a) inextensible hanging cantilever rod preserves segment lengths, bends smoothly, damps, and sleeps', () => {
    const nSeg = 8;
    const segLen = 0.1;
    const tree = compileRodTree([
      {
        points: makeStraightPoints(nSeg, segLen, [1, 0, 0]),
        extensible: false,
        rootFixed: false,
        pinnedRoot: true,
        radius: 0.01,
        density: 1200,
        bendStiffness: 0.8,
        twistStiffness: 0.8,
        bendDamping: 0.15,
        twistDamping: 0.15,
      },
    ]);
    const state = createRodTreeState(tree);
    const dt = 1 / 240;

    let maxSpeedMid = 0;
    for (let step = 0; step < 300; step++) {
      stepRodTreeCPU(tree, state, dt, { gravity: [0, -9.81, 0], linearDamping: 0.5, angularDamping: 0.5 });
      if (step === 60) {
        for (let b = 0; b < tree.bodyCount; b++) {
          const v = Math.hypot(state.bodyTwists[b * 6], state.bodyTwists[b * 6 + 1], state.bodyTwists[b * 6 + 2]);
          if (v > maxSpeedMid) maxSpeedMid = v;
        }
      }
    }

    // All coordinates and velocities remain finite
    expect(Array.from(state.q).every(Number.isFinite)).toBe(true);
    expect(Array.from(state.qd).every(Number.isFinite)).toBe(true);

    // Tip drooped significantly downward under gravity
    const tipY = state.bodyComWorld[(nSeg - 1) * 3 + 1];
    expect(tipY).toBeLessThan(-0.05);

    // Segment center-to-center distances are preserved (inextensible 3-DOF joints)
    for (let b = 1; b < nSeg; b++) {
      const dx = state.bodyComWorld[b * 3 + 0] - state.bodyComWorld[(b - 1) * 3 + 0];
      const dy = state.bodyComWorld[b * 3 + 1] - state.bodyComWorld[(b - 1) * 3 + 1];
      const dz = state.bodyComWorld[b * 3 + 2] - state.bodyComWorld[(b - 1) * 3 + 2];
      const dist = Math.hypot(dx, dy, dz);
      // Center-to-center distance of two equal-length rigid segments joined at their endpoints is <= segLen
      // and for smooth bending stays very close to segLen (never stretches beyond segLen)
      expect(dist).toBeLessThanOrEqual(segLen + 1e-4);
      expect(dist).toBeGreaterThan(segLen * 0.85);
    }

    // Continue stepping with damping and sleep enabled until it settles & sleeps
    for (let step = 0; step < 600; step++) {
      stepRodTreeCPU(tree, state, dt, {
        gravity: [0, -9.81, 0],
        linearDamping: 2.0,
        angularDamping: 2.0,
        enableSleep: true,
      });
    }
    let finalMaxSpeed = 0;
    for (let b = 0; b < tree.bodyCount; b++) {
      const v = Math.hypot(state.bodyTwists[b * 6], state.bodyTwists[b * 6 + 1], state.bodyTwists[b * 6 + 2]);
      if (v > finalMaxSpeed) finalMaxSpeed = v;
    }
    expect(finalMaxSpeed).toBeLessThan(maxSpeedMid);
    expect(state.asleep[0]).toBe(1);
  });

  test('(b) extensible elastic rod under gravity stretches according to stretchStiffness and damps', () => {
    const makeHangingExtensible = (stretchStiffness: number) => {
      const tree = compileRodTree([
        {
          points: makeStraightPoints(5, 0.1, [0, -1, 0]),
          extensible: true,
          pinnedRoot: true,
          radius: 0.015,
          density: 2000,
          stretchStiffness,
          shearStiffness: stretchStiffness,
          bendStiffness: 5.0,
          twistStiffness: 5.0,
          stretchDamping: 2.0,
          shearDamping: 2.0,
          bendDamping: 0.2,
          twistDamping: 0.2,
        },
      ]);
      const state = createRodTreeState(tree);
      const initTipY = state.bodyComWorld[4 * 3 + 1];
      const dt = 1 / 240;
      for (let step = 0; step < 300; step++) {
        stepRodTreeCPU(tree, state, dt, { gravity: [0, -9.81, 0], linearDamping: 0.5 });
      }
      const finalTipY = state.bodyComWorld[4 * 3 + 1];
      return { stretch: initTipY - finalTipY, state };
    };

    const soft = makeHangingExtensible(40.0);
    const stiff = makeHangingExtensible(400.0);

    expect(Array.from(soft.state.q).every(Number.isFinite)).toBe(true);
    expect(Array.from(stiff.state.q).every(Number.isFinite)).toBe(true);
    // Both stretch downward under gravity
    expect(soft.stretch).toBeGreaterThan(0.01);
    expect(stiff.stretch).toBeGreaterThan(0.001);
    // Softer rod stretches significantly more than 10x stiffer rod
    expect(soft.stretch).toBeGreaterThan(stiff.stretch * 3.0);
  });

  test('(c) twist and bend recovery from deformed initial pose back toward rest pose', () => {
    const nSeg = 4;
    const tree = compileRodTree([
      {
        points: makeStraightPoints(nSeg, 0.1, [0, 0, 1]),
        extensible: false,
        rootFixed: true,
        radius: 0.01,
        density: 1000,
        bendStiffness: 2.0,
        twistStiffness: 1.5,
        bendDamping: 0.15,
        twistDamping: 0.15,
        dahlEpsMax: 0.05,
        dahlTau: 0.1,
      },
    ]);
    expect(tree.jointType[0]).toBe(JT_FIXED);

    const state = createRodTreeState(tree);
    // Apply initial bend (0.4 rad about X) and twist (0.5 rad about Z) on joints 1..3
    const qBent = quatFromAxisAngle([1, 0, 0], 0.4);
    const qTwisted = quatFromAxisAngle([0, 0, 1], 0.5);
    for (let j = 1; j < nSeg; j++) {
      const cs = tree.jointCoordStart[j];
      const qInit = j % 2 === 1 ? qBent : qTwisted;
      state.q.set(qInit, cs);
    }

    const strainNorm = () => {
      let s = 0;
      for (let j = 1; j < nSeg; j++) {
        const cs = tree.jointCoordStart[j];
        const q = [state.q[cs], state.q[cs + 1], state.q[cs + 2], state.q[cs + 3]];
        const { alpha } = rodAngularMeasure(q);
        s += Math.hypot(alpha[0], alpha[1], alpha[2]);
      }
      return s;
    };

    const initialStrain = strainNorm();
    expect(initialStrain).toBeGreaterThan(1.0);

    const dt = 1 / 240;
    for (let step = 0; step < 300; step++) {
      stepRodTreeCPU(tree, state, dt, { gravity: [0, 0, 0], angularDamping: 0.5 });
    }
    const finalStrain = strainNorm();
    expect(finalStrain).toBeLessThan(initialStrain * 0.25);

    // Dahl hysteresis state was populated and can be cleanly reset (`7abbfc6`)
    expect(state.dahlInit[1]).toBe(1);
    resetDahlState(state);
    expect(state.dahlInit[1]).toBe(0);
    expect(state.dahlStress[3]).toBe(0);
  });
});

describe('serializeCableScene / parseCableScene', () => {
  test('round-trips cable descriptors including rest_q and Dahl parameters', () => {
    const original = [
      {
        name: 'power_cord',
        extensible: true,
        closed: false,
        pinnedRoot: true,
        radius: 0.006,
        density: 1400,
        points: makeStraightPoints(4, 0.08),
        bendStiffness: 0.5,
        twistStiffness: 0.4,
        stretchStiffness: 800,
        bendDamping: 0.02,
        restPositions: [[0, 0, 0, 0, 0, 0, 1]],
        dahlEpsMax: 0.02,
        dahlTau: 0.05,
      },
      {
        name: 'rubber_ring',
        extensible: false,
        closed: true,
        pinnedRoot: false,
        radius: 0.005,
        density: 1100,
        points: [
          [0, 0, 0],
          [0.1, 0, 0],
          [0.1, 0.1, 0],
          [0, 0.1, 0],
        ],
        bendStiffness: 1.2,
        twistStiffness: 1.0,
        dahlEpsMax: 0,
        dahlTau: 0,
      },
    ];

    const json = serializeCableScene(original);
    const parsed = parseCableScene(json);

    expect(parsed).toHaveLength(2);
    expect(parsed[0].name).toBe('power_cord');
    expect(parsed[0].extensible).toBe(true);
    expect(parsed[0].points).toEqual(original[0].points);
    expect(parsed[0].restPositions).toEqual(original[0].restPositions);
    expect(parsed[0].dahlEpsMax).toBeCloseTo(0.02);
    expect(parsed[0].dahlTau).toBeCloseTo(0.05);
    expect(parsed[1].name).toBe('rubber_ring');
    expect(parsed[1].closed).toBe(true);
    expect(parsed[1].extensible).toBe(false);
    expect(validateCableDescriptor(parsed[0]).valid).toBe(true);
    expect(validateCableDescriptor(parsed[1]).valid).toBe(true);
  });
});

describe('WGSL shader generation', () => {
  test('rodTreeForwardWGSL and rodTreeBackwardABAWGSL produce clean WGSL without undefined or NaN', () => {
    const C = {
      ROD_NA: 2,
      ROD_NJ: 20,
      ROD_NB: 20,
      ROD_ND: 60,
      ROD_NC: 80,
      RF_BODY: 0,
      RF_JOINT: 40,
      RF_ARM: 240,
      RU_ART: 8,
      RU_JOINT: 16,
      RU_BJ: 176,
      F_ROD_LDAMP: 0.1,
      F_ROD_ADAMP: 0.2,
      ROD_SLEEP_ON: 1,
      ROD_WARM_ON: 1,
      ROD_CLOS_ON: 1,
    };

    const fwd = rodTreeForwardWGSL(C);
    const bwd = rodTreeBackwardABAWGSL(C);

    for (const src of [fwd, bwd, ROD_MATERIAL_WGSL, CABLE_COLORED_HELPERS]) {
      expect(src).not.toContain('undefined');
      expect(src).not.toContain('NaN');
      expect(src.length).toBeGreaterThan(500);
    }

    expect(fwd).toContain('@compute @workgroup_size(64)');
    expect(fwd).toContain('rod_angular_measure');
    expect(fwd).toContain('rod_dahl_terms');
    expect(fwd).toContain('JT_CABLE');
    expect(fwd).toContain('JT_REVOLUTE');
    expect(fwd).toContain('JT_PRISMATIC');

    expect(bwd).toContain('@compute @workgroup_size(64)');
    expect(bwd).toContain('rod_m6_inv');
    expect(bwd).toContain('rod_shift_wrench_mat');
    expect(bwd).toContain('rod_rotation_increment');
    expect(bwd).toContain('ROD_SLEEP_ON');
    expect(bwd).toContain('A_ROD_MAXJ');

    expect(CABLE_COLORED_HELPERS).toContain('colored_cable_eval_3dof');
    expect(CABLE_COLORED_HELPERS).toContain('colored_cable_eval_6dof');

    // Sleeping cables must check wake events (A_ROD_TOUCH, A_ROD_IMP, isolated impact dv) before returning on A_ROD_SLP
    expect(fwd).toContain('var woke = art[A_ROD_TOUCH + a] > 0.5;');
    expect(bwd).toContain('var woke = art[A_ROD_TOUCH + a] > 0.5;');
    expect(bwd).toContain('let dv_lin = v_post_lin - (v_pre_lin + rod_b_gravity(csb) * dt);');
    expect(bwd).toContain('if (woke) {');
    expect(bwd).toContain('art[A_ROD_SLP + a * 2u + 1u] = 0.0;');
  });
});

describe('SceneBuilder cable compilation (world anchors, explicit frames, wake on impact)', () => {
  test('preserves world-anchored cable joints and explicit X_p / X_c frames through compileRodTree', () => {
    // 1. Single world-anchored cable compiles to 1 JOINT_CABLE joint (not 0).
    const bSingle = new SceneBuilder();
    const s0 = bSingle.addBody({ xform: [0, 0, 1, 0, 0, 0, 1], mass: 0.05 });
    bSingle.addJointCable(-1, s0, {
      parentXform: [0.1, 0.2, 1.5, 0, 0, 0, 1],
      childXform: [0, 0, 0.125, 0, 0, 0, 1],
      bendStiffness: 1.5,
      bendDamping: 0.05,
    });
    const S1 = bSingle.finalize().json;
    const t1 = compileRodTree(S1.cables!, S1.bodies, S1.joints);
    expect(t1.jointCount).toBe(1);
    expect(t1.parentBody[0]).toBe(-1);
    expect(t1.jointType[0]).toBe(JOINT_CABLE);
    expect(t1.xp[0]).toBeCloseTo(0.1, 6);
    expect(t1.xp[1]).toBeCloseTo(0.2, 6);
    expect(t1.xp[2]).toBeCloseTo(1.5, 6);
    expect(t1.xc[0]).toBeCloseTo(0, 6);
    expect(t1.xc[1]).toBeCloseTo(0, 6);
    expect(t1.xc[2]).toBeCloseTo(0.125, 6);

    // 2. With a second body attached, adding a world anchor replaces the JT_FREE root with JOINT_CABLE,
    //    and moving the body-to-body attachment by 0.125 m updates both compiled frames.
    const buildTwo = (withWorldAnchor: boolean, offset: number) => {
      const b = new SceneBuilder();
      const a0 = b.addBody({ xform: [0, 0, 1, 0, 0, 0, 1], mass: 0.05 });
      const a1 = b.addBody({ xform: [0.2, 0, 1, 0, 0, 0, 1], mass: 0.05 });
      if (withWorldAnchor) {
        b.addJointCable(-1, a0, { parentXform: [0, 0, 1.2, 0, 0, 0, 1], childXform: [0, 0, 0, 0, 0, 0, 1] });
      }
      b.addJointCable(a0, a1, {
        parentXform: [0.05 + offset, 0, 0, 0, 0, 0, 1],
        childXform: [-0.05 + offset, 0, 0, 0, 0, 0, 1],
      });
      const S = b.finalize().json;
      return compileRodTree(S.cables!, S.bodies, S.joints);
    };

    const freeTree = buildTwo(false, 0);
    const anchoredTree = buildTwo(true, 0);
    const shiftedTree = buildTwo(true, 0.125);

    expect(freeTree.jointType[0]).toBe(JT_FREE);
    expect(anchoredTree.jointType[0]).toBe(JOINT_CABLE);
    expect(anchoredTree.parentBody[0]).toBe(-1);
    expect(shiftedTree.xp[7] - anchoredTree.xp[7]).toBeCloseTo(0.125, 6);
    expect(shiftedTree.xc[7] - anchoredTree.xc[7]).toBeCloseTo(0.125, 6);

    // 3. Multiple world anchors on one connected component must throw an actionable error instead of silently dropping the 2nd anchor.
    const bMulti = new SceneBuilder();
    const m0 = bMulti.addBody({ xform: [0, 0, 1, 0, 0, 0, 1], mass: 0.05 });
    const m1 = bMulti.addBody({ xform: [0.2, 0, 1, 0, 0, 0, 1], mass: 0.05 });
    bMulti.addJointCable(-1, m0, { parentXform: [0, 0, 1, 0, 0, 0, 1], childXform: [0, 0, 0, 0, 0, 0, 1] });
    bMulti.addJointCable(m0, m1, { parentXform: [0.1, 0, 0, 0, 0, 0, 1], childXform: [-0.1, 0, 0, 0, 0, 0, 1] });
    bMulti.addJointCable(-1, m1, { parentXform: [0.2, 0, 1, 0, 0, 0, 1], childXform: [0, 0, 0, 0, 0, 0, 1] });
    const SMulti = bMulti.finalize().json;
    expect(() => compileRodTree(SMulti.cables!, SMulti.bodies, SMulti.joints)).toThrow(/world anchor/i);
  });

  test('settled sleeping cable wakes on external contact impulse without calling reset', () => {
    const tree = compileRodTree([
      {
        name: 'sleep_wake_cable',
        extensible: false,
        pinnedRoot: true,
        radius: 0.005,
        density: 1200,
        points: makeStraightPoints(3, 0.1, [0, 0, -1]),
        bendStiffness: 0.5,
        twistStiffness: 0.5,
        bendDamping: 0.5,
        twistDamping: 0.5,
      },
    ]);
    const state = createRodTreeState(tree);
    // Let the hanging cable settle until asleep.
    for (let s = 0; s < 400 && state.asleep[0] === 0; s++) {
      stepRodTreeCPU(tree, state, 1 / 240, {
        gravity: [0, 0, -9.81],
        enableSleep: true,
        sleepSteps: 20,
      });
    }
    expect(state.asleep[0]).toBe(1);
    const tip = tree.bodyCount - 1;
    const posBeforeX = state.bodyPos[tip * 3];

    // Strike the tip segment with an external wrench (impact) without calling reset.
    const wrenches = new Float64Array(tree.bodyCount * 6);
    wrenches[tip * 6 + 0] = 5.0;
    const res = stepRodTreeCPU(tree, state, 1 / 240, {
      gravity: [0, 0, -9.81],
      enableSleep: true,
      sleepSteps: 20,
      externalWrenches: wrenches,
    });
    expect(res.steppedArticulations).toBe(1);
    expect(state.asleep[0]).toBe(0);
    expect(Math.abs(state.bodyPos[tip * 3] - posBeforeX)).toBeGreaterThan(1e-4);
  });

  test('rodAnchors and rodClamps compile and emit counter-twist + clamp hooks in WGSL', () => {
    const b = new SceneBuilder();
    const b0 = b.addBody({ xform: [0, 0, 1.0, 0, 0, 0, 1], mass: 0.05 });
    const b1 = b.addBody({ xform: [0.1, 0, 1.0, 0, 0, 0, 1], mass: 0.05 });
    b.addJointCable(b0, b1, {
      parentXform: [0.05, 0, 0, 0, 0, 0, 1],
      childXform: [-0.05, 0, 0, 0, 0, 0, 1],
      bendStiffness: 5,
      twistStiffness: 50,
    });
    const S = b.finalize().json;
    const tree = compileRodTree(S.cables!, S.bodies, S.joints, {
      rodAnchors: [{ body: b0, anchor_body: -1, offset: [0, 0, 1], quat: [0, 0, 0, 1], twist_sign: -0.5 }],
      rodClamps: [{ body: b1, pos: [0.1, 0, 1], quat: [0, 0, 0, 1], compliance: 1e-7, twist_axis: [1, 0, 0], twist_sign: 0.5 }],
    });
    expect(tree.closures.length).toBe(1);
    expect(tree.closures[0].type).toBe('world_clamp');
    expect(tree.rodStatU[tree.layout.RU_ANCHOR + 1]).toBeGreaterThan(0);

    const cfg = {
      NB: 2,
      NS: 2,
      NA: 1,
      NL: 1,
      ND: 1,
      NDA: 1,
      MAXLP: 2,
      NLOOP: 0,
      NMIMIC: 0,
      MAXP: 16,
      MAXC: 16,
      MAXU: 16,
      UH: 32,
      WH: 32,
      AH: 32,
      ROWS: 24,
      PO: 20,
      CO: 20,
      DPS: 24,
      NCOL: 8,
      NCOLW: 1,
      NBP: 4,
      NBP2: 8,
      NLP: 2,
      NDP: 2,
      SF_BODY: 0,
      SF_SHAPE: 16,
      SF_LINK: 32,
      SF_DOF: 40,
      SF_PATH: 48,
      SF_LOOP: 50,
      SF_MIMIC: 52,
      SF_CTRL: 54,
      SU_ART: 0,
      SU_ACON: 4,
      P_BODY: 0,
      P_SHAPE: 4,
      P_AABB: 8,
      P_PREV: 12,
      A_Q: 0,
      A_QD: 4,
      A_QDH: 8,
      A_SLP: 12,
      S_UFF: 0,
      HAS_CABLES: 1,
      ROD_NA: 1,
      ROD_NB: 2,
      ROD_NJ: 2,
      ROD_NQ: 10,
      ROD_NQD: 9,
      ROD_NANCHOR: 1,
      ROD_NCLOS: 1,
      CTRL_KIND: 3,
      RF_BODY: 60,
      RF_JOINT: 70,
      RF_ARM: 80,
      RF_ANCHOR: 90,
      RF_CLOS: 96,
      RU_ART: 8,
      RU_JOINT: 16,
      RU_BJ: 32,
      RU_SB: 40,
      RU_ANCHOR: 48,
      RU_CLOS: 56,
      RD_Q: 0,
      RD_QD: 16,
      RD_QDH: 32,
      RD_TW: 48,
      RD_IMP: 64,
      RD_RESP: 80,
      RD_IA: 160,
      RD_P: 240,
      RD_S: 260,
      RD_D: 340,
      RD_DIL: 420,
      RD_Z: 500,
      RD_H: 580,
      RD_DAHL: 660,
      RD_CLOS_L: 700,
      RD_SLEEP: 720,
      RD_X_P: 740,
      RD_X_C: 760,
      RD_B_COM: 780,
      RD_B_Q: 800,
      RD_W_P: 820,
      RD_B_P: 840,
    };
    const fwd = rodTreeForwardWGSL(cfg);
    const fac = rodTreeFactorWGSL(cfg);
    const hooks = rodTreeSolveHooksWGSL(cfg);
    expect(fwd).toContain('CTRL_KIND == 3u');
    expect(fwd).toContain('ROD_NANCHOR');
    expect(hooks).toContain('rod_s_solve6_from_resp');
    expect(hooks).toContain('ROD_NCLOS');
    // Unsplit R_child pass was replaced by mass-split rod_build_split_response in prepareWGSL.
    expect(fac).not.toContain('A_ROD_RESP + child * 36u');
  });

  test('chunk scan planner builds 1-thread-per-chunk partitions for long chains and cable piles', () => {
    // 1. Single 80-segment extensible chain (plectoneme topology): optM = round(sqrt(160)) = 13 chunks, chunk2Lvl = 0.
    const single = compileRodTree([
      {
        name: 'long_chain',
        points: makeStraightPoints(80, 0.025, [1, 0, 0]),
        extensible: true,
        radius: 0.015,
        bendStiffness: 1.5,
        twistStiffness: 1.5,
      },
    ]);
    expect(single.chunk2Lvl).toBe(0);
    expect(single.chunkCount).toBe(13);
    expect(single.rodStatU[single.layout.RU_CHUNK_ART + 0]).toBe(0);
    expect(single.rodStatU[single.layout.RU_CHUNK_ART + 1]).toBe(13);
    let expectedLo = 0;
    for (let c = 0; c < single.chunkCount; c++) {
      const o = single.layout.RU_CHUNK + c * 4;
      expect(single.rodStatU[o + 0]).toBe(0);
      expect(single.rodStatU[o + 1]).toBe(expectedLo);
      const hi = single.rodStatU[o + 2];
      expect(hi).toBeGreaterThanOrEqual(expectedLo);
      expect(single.rodStatU[o + 3] & 0xffff).toBe(c);
      expect(single.rodStatU[o + 3] >>> 16).toBe(13);
      expectedLo = hi + 1;
    }
    expect(expectedLo).toBe(80);

    // 2. Nine 40-segment cables (pile topology): 9 x optM(round(sqrt(80))=9) = 81 chunks <= 128, chunk2Lvl = 0.
    const pileDescs = Array.from({ length: 9 }, (_, i) => ({
      name: `pile_${i}`,
      points: makeStraightPoints(40, 0.05, [1, 0, 0]).map(([x, y, z]) => [x, y + i * 0.1, z + 0.3] as [number, number, number]),
      extensible: true,
      radius: 0.012,
      bendStiffness: 15,
      twistStiffness: 15,
    }));
    const pile = compileRodTree(pileDescs);
    expect(pile.articulationCount).toBe(9);
    expect(pile.chunk2Lvl).toBe(0);
    expect(pile.chunkCount).toBe(81);
    for (let a = 0; a < 9; a++) {
      const c0 = pile.rodStatU[pile.layout.RU_CHUNK_ART + a * 2];
      const cm = pile.rodStatU[pile.layout.RU_CHUNK_ART + a * 2 + 1];
      expect(cm).toBe(9);
      let lo = pile.artJointStart[a];
      for (let k = 0; k < cm; k++) {
        const o = pile.layout.RU_CHUNK + (c0 + k) * 4;
        expect(pile.rodStatU[o + 0]).toBe(a);
        expect(pile.rodStatU[o + 1]).toBe(lo);
        const hi = pile.rodStatU[o + 2];
        expect(hi).toBeGreaterThanOrEqual(lo);
        lo = hi + 1;
      }
      expect(lo).toBe(pile.artJointEnd[a]);
    }
  });

  test('ROD_ALL_SPATIAL, 2-level chunk scan, momentum_post_cables, and unified cable island sleeping emit clean WGSL', () => {
    const C: Record<string, number> = {
      TGT_HELD: 0,
      NEST: 1,
      MO: 20,
      NB: 80,
      NBP: 80,
      NBP2: 160,
      NCOLW: 2,
      NCOL: 64,
      NBATCH: 8,
      RH: 256,
      NS: 81,
      NA: 0,
      NAP: 1,
      NL: 0,
      ND: 0,
      NDP: 1,
      NLOOP: 0,
      NMIMIC: 0,
      CTRL_KIND: 0,
      CTRL_A: 0,
      CTRL_B: 0,
      NLP: 1,
      NDA: 1,
      JDIM: 3,
      MAXDENSE: 64,
      DHDR: 25,
      DPS: 31,
      MAXP: 1024,
      MAXC: 512,
      MAXU: 256,
      UH: 512,
      WH: 1024,
      ROWS: 24,
      PO: 19,
      FMO: 19,
      FMODE: 0,
      PATCH: 0,
      F_ANCHOR_BETA: 0,
      EXTRA: 0,
      SHARED: 0,
      FSHARED: 0,
      F_CFM: 1e-6,
      F_OMEGA: 1,
      F_SPEC: 1,
      F_GAP_GATE: 1e30,
      F_FGAP: 1e30,
      F_FSCALE: 1,
      F_REST_SPEED: 0.5,
      REST: 1,
      PWG: 256,
      CSB: 512,
      CTI: 0,
      SLEEP: 1,
      F_SLEEP_LIN: 0.05,
      F_SLEEP_ANG: 0.15,
      F_SLEEP_TIME: 0.5,
      DRIVE_ROWS: 0,
      VEL_DRIVE_ACTIVE: 0,
      FUSE_VLIM: 1,
      VLIM_ON: 0,
      FSTART: 0,
      VELITERS: 0,
      AH: 64,
      ANG: 0,
      ANG_ART: 0,
      F_FR_MUT: -1,
      F_FR_MUR: -1,
      JFL: 0,
      TORS: 0,
      TO: 19,
      EO: 19,
      PYRAMID: 0,
      CO: 19,
      COMPL: 0,
      F_CREEP: 0,
      F_BP_CELL: 0.06,
      LONGEST_FIRST: 0,
      SG: 1,
      SG32: 1,
      F_VLIM_FRAC: 0,
      F_JL_GAP: 0.05,
      F_JL_SPEED: 2,
      VLIM_FREE: 0,
      JT_REVOLUTE: 1,
      JT_PRISMATIC: 0,
      JT_BALL: 2,
      JT_FREE: 4,
      JT_D6: 6,
      JT_CABLE: 7,
      FRICTION_COMBINE: 0,
      RESTITUTION_COMBINE: 0,
      JM: 3,
      MAXPATH: 1,
      MAXLP: 1,
      SF_BODY: 0,
      SF_SHAPE: 640,
      SF_LINK: 1000,
      SF_DOF: 1010,
      SF_PATH: 1020,
      SF_LOOP: 1030,
      SF_MIMIC: 1040,
      SF_CTRL: 1050,
      SU_ART: 0,
      SU_ACON: 4,
      P_BODY: 0,
      P_SHAPE: 160,
      P_AABB: 322,
      P_PREV: 484,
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
      S_ROWOF: 20300,
      S_RUNIT: 20812,
      S_PCOL: 21324,
      S_PORD: 21836,
      S_UTC: 22348,
      S_UTP: 22604,
      S_UF: 22860,
      S_UFF: 22941,
      S_RCON: 23022,
      S_WWIN: 23534,
      S_UWOFF: 24558,
      S_WALK: 25070,
      S_WSLOT: 25582,
      S_RHT: 26158,
      S_SHCNT: 26414,
      S_SHLIST: 27054,
      S_SHACC: 27134,
      A_Q: 0,
      A_QD: 4,
      A_QDH: 8,
      A_INT: 12,
      A_TGT: 16,
      A_TGTV: 20,
      A_LIM: 24,
      A_DRV: 28,
      A_JFL: 32,
      A_JF: 36,
      A_BF: 40,
      A_SLP: 680,
      A_FRIC: 1004,
      A_HINV: 1008,
      A_LINK: 1012,
      A_SNAP: 1280,
      A_VLG: 1924,
      A_VSC: 1924,
      A_AVL: 2408,
      A_LG: 2412,
      A_RL: 2416,
      A_RLN: 2420,
      A_ULOAD: 2424,
      A_DENSE: 2428,
      HAS_CABLES: 1,
      ROD_NA: 1,
      ROD_NJ: 80,
      ROD_NB: 80,
      ROD_ND: 480,
      ROD_NC: 560,
      ROD_NCLOS: 1,
      ROD_NCHUNK: 25,
      ROD_CHUNK_ON: 1,
      ROD_CHUNK_LEVELS: 4,
      ROD_CHUNK_2LVL: 1,
      ROD_ALL_SPATIAL: 1,
      ROD_PROP_INT: 1,
      ROD_SPLIT_SAME: 1,
      ROD_SLEEP_ON: 1,
      ROD_SLEEP_STEPS: 16,
      F_ROD_SLEEP_LIN: 0.01,
      F_ROD_SLEEP_ANG: 0.05,
      RF_BODY: 1060,
      RF_JOINT: 1220,
      RF_ARM: 2020,
      RF_ANCHOR: 2200,
      RF_CLOS: 2210,
      RU_ART: 10,
      RU_JOINT: 14,
      RU_BJ: 654,
      RU_SB: 734,
      RU_ANCHOR: 814,
      RU_CLOS: 816,
      RU_CHUNK_ART: 820,
      RU_CHUNK: 822,
      A_ROD_Q: 4412,
      A_ROD_QD: 4972,
      A_ROD_VHAT: 5452,
      A_ROD_TAU: 5932,
      A_ROD_MMAT: 6412,
      A_ROD_REC: 9292,
      A_ROD_ACC: 21132,
      A_ROD_TWIST: 24972,
      A_ROD_DAHL: 25452,
      A_ROD_SLP: 26092,
      A_ROD_IMP: 26094,
      A_ROD_EXTRA: 26574,
      A_ROD_MAXJ: 27534,
      A_ROD_TOUCH: 27535,
      A_ROD_CLOS: 27536,
      A_ROD_RESP: 27552,
      A_ROD_RESP_EXACT: 30432,
      A_ROD_ACT: 33312,
      A_ROD_WGT: 33392,
      A_ROD_CHUNK: 33472,
    };
    const fwd = rodTreeForwardWGSL(C);
    const fac = rodTreeFactorWGSL(C);
    const hooks = rodTreeSolveHooksWGSL(C);
    const integ = rodTreeIntegrateWGSL(C);
    const prep = prepareWGSL(C);
    const slv = solveWGSL(C, { cableWGSL: hooks });

    expect(fwd).toContain('ROD_ALL_SPATIAL == 1u');
    expect(fwd).toContain('P.pick_target.w > 0.5');
    expect(fac).toContain('main_chunks');
    expect(fac).toContain('main_fwd_chunks');
    expect(fac).toContain('rm6_mul');
    expect(fac).not.toContain('subgroupShuffle');
    expect(hooks).toContain('solve_cables_chunks');
    expect(hooks).toContain('wCabClampL');
    expect(hooks).not.toContain('subgroupShuffle');
    expect(integ).toContain('ROD_ALL_SPATIAL == 1u');
    expect(prep).toContain('let NN = NB + NA + ROD_NA;');
    expect(prep).toContain('A_ROD_SLP + a * 2u + 1u');
    expect(prep).toContain('rod_build_split_response');
    expect(prep).toContain('pen_f');
    expect(slv).toContain('momentum_post_cables');
    expect(slv).toContain('subgroupAdd');
    expect(slv).toContain('clamp(round(v / q), vec3f(-2.0e9), vec3f(2.0e9))');

    // RodTree honors per-body gravity, applied COM wrenches (A_BF), and wakes sleeping cables on A_BF.
    expect(fwd).toContain('fn rod_b_gravity(csb: u32) -> vec3f');
    expect(fwd).toContain('fn rod_b_force(csb: u32) -> vec3f');
    expect(fwd).toContain('fn rod_b_torque(csb: u32) -> vec3f');
    expect(fwd).toContain('let force_b = m * (a_com - g_b) + (m * max(F_ROD_LDAMP, 0.0)) * v_com - f_ext;');
    expect(fwd).toContain('let torque_b = ia_ang + cross(v_ang, mom) + max(F_ROD_ADAMP, 0.0) * mom - t_ext;');
    expect(fwd).toContain('if (dot(f_ext, f_ext) + dot(t_ext, t_ext) > 0.0) { woke = true; break; }');
    expect(prep).toContain('let bf = A_BF + b * 8u;');
    const bwdAba = rodTreeBackwardABAWGSL(C);
    expect(bwdAba).toContain('rod_b_gravity(csb) * dt');
    expect(bwdAba).toContain('dot(f_ext, f_ext) + dot(t_ext, t_ext) > 0.0');
  });

  test('stepRodTreeCPU honors per-body bodyNoGravity and externalWrenches', () => {
    const b = new SceneBuilder({ gravity: [0, 0, -9.81], fps: 100 });
    const b0 = b.addBody({ xform: [0, 0, 1, 0, 0, 0, 1], mass: 1, inertia: [0.01, 0, 0, 0, 0.01, 0, 0, 0, 0.01] });
    const b1 = b.addBody({ xform: [0, 0, 1.1, 0, 0, 0, 1], mass: 1, inertia: [0.01, 0, 0, 0, 0.01, 0, 0, 0, 0.01] });
    b.addJointCable(b0, b1, {
      parentXform: [0, 0, 0.05, 0, 0, 0, 1],
      childXform: [0, 0, -0.05, 0, 0, 0, 1],
      extensible: true,
      stretchStiffness: 1000,
      bendStiffness: 1,
      twistStiffness: 1,
    });
    const scene = b.finalize();
    const tree = compileRodTree(scene.json.cables ?? [], scene.json.bodies, scene.json.joints);

    // Per-body gravity disabled on both segments -> zero Z velocity under gravity.
    const stNoGrav = createRodTreeState(tree);
    stepRodTreeCPU(tree, stNoGrav, 0.01, { gravity: [0, 0, -9.81], bodyNoGravity: [true, true] });
    expect(stNoGrav.bodyTwists[2]).toBeCloseTo(0, 6);
    expect(stNoGrav.bodyTwists[8]).toBeCloseTo(0, 6);

    // +10 N applied force along X on both 1 kg segments -> vx = 0.1 m/s after 10 ms.
    const stWrench = createRodTreeState(tree);
    const w = new Float64Array([10, 0, 0, 0, 0, 0, 10, 0, 0, 0, 0, 0]);
    stepRodTreeCPU(tree, stWrench, 0.01, { gravity: [0, 0, 0], externalWrenches: w });
    expect(stWrench.bodyTwists[0]).toBeCloseTo(0.1, 5);
    expect(stWrench.bodyTwists[6]).toBeCloseTo(0.1, 5);
  });

  test('Sim.setBodyMassProperties keeps RodTree RF_BODY and host arrays in sync and rejects off-diagonal inertia', () => {
    const b = new SceneBuilder({ gravity: [0, 0, -9.81], fps: 100 });
    const seg = b.addBody({ xform: [0, 0, 1, 0, 0, 0, 1], mass: 1, inertia: [0.01, 0, 0, 0, 0.01, 0, 0, 0, 0.01] });
    b.addJointCable(-1, seg, {
      parentXform: [0, 0, 1, 0, 0, 0, 1],
      childXform: [0, 0, 0, 0, 0, 0, 1],
      extensible: true,
      stretchStiffness: 10000,
      stretchDamping: 0,
    });
    const scene = b.finalize();
    const rodTree = compileRodTree(scene.json.cables ?? [], scene.json.bodies, scene.json.joints);
    const SF_BODY = 0;
    const RF_BODY = 16;
    const statF = new Float32Array((RF_BODY + Math.ceil(rodTree.rodStatF.length / 4)) * 4);
    statF[(SF_BODY + seg * 8) * 4 + 3] = 0;
    statF.set(rodTree.rodStatF, RF_BODY * 4);
    const origRadius = statF[RF_BODY * 4 + 7];
    const statFBuf = { name: 'statF' };
    const artBuf = { name: 'art' };
    const A_SLP = 100;
    const A_ROD_SLP = 200;
    const writes: Array<{ buf: unknown; byteOffset: number; len: number; values: number[] }> = [];
    const mockSim = {
      NB: 1,
      NA: 0,
      bodyKind: [4],
      rodBodyOfSceneBody: new Int32Array([0]),
      rodTree,
      scene,
      statF,
      massEpoch: 0,
      layout: { SF: { SF_BODY }, RF: { RF_BODY }, A: { A_SLP, A_ROD_SLP } },
      buffers: { statF: statFBuf, art: artBuf },
      device: {
        queue: {
          writeBuffer(buf: unknown, byteOffset: number, data: Float32Array) {
            writes.push({ buf, byteOffset, len: data.length, values: Array.from(data) });
          },
        },
      },
    };

    Sim.prototype.setBodyMassProperties.call(mockSim, seg, { mass: 2, com: [0, 0, 0.02], inertia: [0.02, 0.03, 0.04] });
    expect(rodTree.bodyMass[0]).toBeCloseTo(2, 6);
    expect(Array.from(rodTree.bodyInertia)).toEqual([expect.closeTo(0.02, 6), expect.closeTo(0.03, 6), expect.closeTo(0.04, 6)]);
    expect(Array.from(rodTree.bodyCom)).toEqual([expect.closeTo(0, 6), expect.closeTo(0, 6), expect.closeTo(0.02, 6)]);
    const ro = RF_BODY * 4;
    expect(statF[ro + 0]).toBeCloseTo(0.02, 6);
    expect(statF[ro + 1]).toBeCloseTo(0.03, 6);
    expect(statF[ro + 2]).toBeCloseTo(0.04, 6);
    expect(statF[ro + 3]).toBeCloseTo(2, 6);
    expect(statF[ro + 6]).toBeCloseTo(0.02, 6);
    expect(statF[ro + 7]).toBe(origRadius);
    expect(writes).toHaveLength(4);
    expect(writes[0]).toMatchObject({ buf: statFBuf, byteOffset: 0, len: 32 });
    expect(writes[1]).toMatchObject({ buf: statFBuf, byteOffset: ro * 4, len: 8 });
    // Mass edit must wake the sleeping RodTree cable (both A_ROD_SLP and island A_SLP).
    expect(writes[2]).toMatchObject({ buf: artBuf, byteOffset: A_ROD_SLP * 4, len: 2, values: [0, 0] });
    expect(writes[3]).toMatchObject({ buf: artBuf, byteOffset: (A_SLP + 4) * 4, len: 2, values: [0, 0] });

    // Off-diagonal inertia and non-positive mass are rejected without mutating RodTree state.
    expect(() =>
      Sim.prototype.setBodyMassProperties.call(mockSim, seg, {
        inertia: [0.02, 0.005, 0, 0.005, 0.02, 0, 0, 0, 0.02],
      }),
    ).toThrow(/diagonal inertia/i);
    expect(() => Sim.prototype.setBodyMassProperties.call(mockSim, seg, { mass: 0 })).toThrow(/positive mass/i);
    expect(rodTree.bodyMass[0]).toBe(2);
  });

  test('moving-body swivel rodClamps, articulated vel[] writeback, and CTRL_KIND == 4 emit valid WGSL', () => {
    const b = new SceneBuilder();
    const anchorL = b.addBody({ xform: [-0.5, 0, 0.6, 0, 0, 0, 1], mass: 2.0 });
    const anchorR = b.addBody({ xform: [0.5, 0, 0.6, 0, 0, 0, 1], mass: 2.0 });
    const seg0 = b.addBody({ xform: [-0.25, 0, 0.55, 0, 0, 0, 1], mass: 0.02 });
    const seg1 = b.addBody({ xform: [0.25, 0, 0.55, 0, 0, 0, 1], mass: 0.02 });
    b.addJointCable(seg0, seg1, {
      parentXform: [0.25, 0, 0, 0, 0, 0, 1],
      childXform: [-0.25, 0, 0, 0, 0, 0, 1],
      extensible: true,
      stretchStiffness: 15000,
      bendStiffness: 0.01,
      twistStiffness: 0.1,
    });
    const S = b.finalize().json;
    const tree = compileRodTree(S.cables!, S.bodies, S.joints, {
      rodAnchors: [{ body: seg0, anchor_body: anchorL, offset: [0.25, 0, -0.05], quat: [0, 0, 0, 1] }],
      rodClamps: [{ body: seg1, anchor_body: anchorR, offset: [-0.25, 0, -0.05], lock_rotation: false, compliance: 1e-6 }],
    });
    expect(tree.closures).toHaveLength(1);
    expect(tree.closures[0].anchorSceneBody).toBe(anchorR);
    expect(tree.closures[0].lockRotation).toBe(false);
    // RU_CLOS packs [artIdx, bodyB, kind (2 = 3-DOF swivel), anchorSceneBody + 1]
    const cu = tree.layout.RU_CLOS;
    expect(tree.rodStatU[cu + 2]).toBe(2);
    expect(tree.rodStatU[cu + 3]).toBe(anchorR + 1);
    // RU_ANCHOR packs [anchorSceneBody + 1, flags]
    expect(tree.rodStatU[tree.layout.RU_ANCHOR]).toBe(anchorL + 1);

    const cfg: Record<string, number> = {
      TGT_HELD: 0,
      NEST: 0,
      MO: 20,
      NB: 4,
      NBP: 4,
      NBP2: 8,
      NCOLW: 1,
      NCOL: 32,
      NBATCH: 8,
      RH: 64,
      NS: 4,
      NA: 2,
      NAP: 2,
      NL: 2,
      ND: 2,
      NDP: 2,
      NLOOP: 0,
      NMIMIC: 0,
      CTRL_KIND: 4,
      CTRL_A: 32,
      CTRL_B: 14,
      NLP: 2,
      NDA: 2,
      JDIM: 6,
      MAXDENSE: 16,
      DHDR: 25,
      DPS: 37,
      MAXP: 32,
      MAXC: 32,
      MAXU: 16,
      UH: 32,
      WH: 32,
      ROWS: 20,
      PO: 19,
      FMO: 19,
      FMODE: 0,
      PATCH: 0,
      F_ANCHOR_BETA: 0,
      EXTRA: 0,
      SHARED: 0,
      FSHARED: 0,
      F_CFM: 1e-6,
      F_OMEGA: 1,
      F_SPEC: 1,
      F_GAP_GATE: 1e30,
      F_FGAP: 1e30,
      F_FSCALE: 1,
      F_REST_SPEED: 0.5,
      REST: 0,
      PWG: 256,
      CSB: 512,
      CTI: 0,
      SLEEP: 0,
      F_SLEEP_LIN: 0.05,
      F_SLEEP_ANG: 0.15,
      F_SLEEP_TIME: 0.5,
      SLEEP_MOTION: 0,
      F_SLEEP_MOTION: 0.005,
      CONV_EPS_ON: 0,
      F_CONV_EPS: 0,
      HERTZ: 0,
      F_CONTACT_HERTZ: 0,
      F_CONTACT_DAMPING: 1,
      SAMPLE_SUBSTEPS: 1,
      SPARSE_TORS: 0,
      MAXTORS: 1,
      HAS_HULL_ADJ: 0,
      SWEEP_VEL: 0,
      HAS_SDF: 0,
      SG: 0,
      SG32: 0,
      DETECT_EVERY_SUBSTEP: 1,
      MAXPATH: 4,
      JM: 6,
      ART_PAR: 0,
      VPASS: 0,
      VELITERS: 0,
      VLIM: 0,
      VLIM_FREE: 0,
      F_VLIM_FRAC: 0,
      DRIVE_ROWS: 0,
      JFL: 0,
      CLOS_DIRECT: 0,
      NCLOS: 0,
      NCLOS_BLOCKS: 0,
      MAX_BLOCK_ROWS: 1,
      PINCH_SOLVE: 0,
      PINCH_MAX_BLOCKS: 1,
      PINCH_MAX_ROWS: 1,
      COMP: 0,
      ANG_ON: 0,
      ANG_ART: 0,
      TORS_ON: 0,
      HAS_FREE: 0,
      SF_BODY: 0,
      SF_SHAPE: 32,
      SF_LINK: 60,
      SF_DOF: 72,
      SF_PATH: 82,
      SF_LOOP: 84,
      SF_MIMIC: 86,
      SF_CTRL: 88,
      SF_CLOS: 90,
      SF_CLOS_BLK: 90,
      SU_ART: 0,
      SU_ACON: 8,
      SU_CLOS_BLK: 16,
      P_BODY: 0,
      P_SHAPE: 8,
      P_AABB: 16,
      P_PREV: 24,
      S_HKEY: 0,
      S_HCNT: 32,
      S_SLOT2U: 64,
      S_CSLOT: 96,
      S_CLOCAL: 128,
      S_USIZE_TMP: 160,
      S_UKEY: 176,
      S_USIZE: 192,
      S_USTART: 208,
      S_CSTART: 225,
      S_META: 259,
      S_CORDER: 267,
      S_RK0: 299,
      S_RK1: 331,
      S_RK2: 363,
      S_KEPT: 395,
      S_OSTART: 427,
      S_LEAD: 443,
      S_SLOT: 475,
      S_ROWOF: 1307,
      S_RUNIT: 1339,
      S_PCOL: 1371,
      S_PORD: 1403,
      S_UTC: 1435,
      S_UTP: 1451,
      S_UF: 1467,
      S_UFF: 1474,
      S_RCON: 1481,
      S_WWIN: 1513,
      S_UWOFF: 1545,
      S_WALK: 1577,
      S_WSLOT: 1609,
      S_RHT: 1657,
      S_SHCNT: 1721,
      S_SHLIST: 1753,
      S_SHACC: 1757,
      S_LINKHIT: 1805,
      S_UTORS: 1809,
      S_TMEM: 1810,
      S_PINCH_OWNED: 1811,
      A_Q: 0,
      A_QD: 4,
      A_QDH: 8,
      A_INT: 12,
      A_TGT: 16,
      A_TGTV: 20,
      A_LIM: 24,
      A_DRV: 28,
      A_JFL: 32,
      A_JF: 36,
      A_BF: 40,
      A_SLP: 72,
      A_SLP_POSE: 100,
      A_FRIC: 101,
      A_HINV: 105,
      A_LINK: 109,
      A_SNAP: 300,
      A_VLG: 340,
      A_VSC: 340,
      A_AVL: 370,
      A_LG: 374,
      A_RL: 378,
      A_RLN: 382,
      A_ULOAD: 386,
      A_TORS: 387,
      A_DENSE: 388,
      A_CLOS_J: 980,
      A_CLOS_Y: 981,
      A_CLOS_RHS: 982,
      A_CLOS_LAM: 983,
      A_CLOS_VLAM: 984,
      A_CLOS_G: 985,
      A_CLOS_BASIS: 986,
      A_CLOS_WARM: 987,
      A_CLOS_SKIP: 988,
      A_CLOS_FACTORED: 989,
      HAS_CABLES: 1,
      ROD_NA: 1,
      ROD_NB: 2,
      ROD_NJ: 2,
      ROD_NQ: 7,
      ROD_NQD: 6,
      ROD_NANCHOR: 1,
      ROD_NCLOS: 1,
      ROD_SLEEP_ON: 0,
      ROD_ALL_SPATIAL: 1,
      ROD_CHUNK_ON: 0,
      ROD_ALL_CHUNKED: 0,
      ROD_NCHUNK: 0,
      ROD_PROP_INT: 1,
      ROD_SPLIT_SAME: 1,
      RF_BODY: 500,
      RF_JOINT: 520,
      RF_ARM: 550,
      RF_ANCHOR: 560,
      RF_CLOS: 570,
      RU_ART: 32,
      RU_JOINT: 40,
      RU_BJ: 56,
      RU_SB: 64,
      RU_ANCHOR: 72,
      RU_CLOS: 80,
      RU_CHUNK_ART: 88,
      RU_CHUNK: 96,
      A_ROD_Q: 1000,
      A_ROD_QD: 1010,
      A_ROD_VHAT: 1020,
      A_ROD_TAU: 1030,
      A_ROD_MMAT: 1040,
      A_ROD_REC: 1120,
      A_ROD_ACC: 1420,
      A_ROD_TWIST: 1520,
      A_ROD_DAHL: 1540,
      A_ROD_SLP: 1560,
      A_ROD_IMP: 1570,
      A_ROD_EXTRA: 1590,
      A_ROD_MAXJ: 1620,
      A_ROD_TOUCH: 1624,
      A_ROD_CLOS: 1628,
      A_ROD_RESP: 1650,
      A_ROD_RESP_EXACT: 1730,
      A_ROD_ACT: 1810,
      A_ROD_WGT: 1814,
      A_ROD_CHUNK: 1818,
    };
    const hooks = rodTreeSolveHooksWGSL(cfg);
    expect(hooks).toContain('rod_s_solve3_from_resp');
    expect(hooks).toContain('ckind == 2u');
    const prepFull = prepareWGSL(cfg);
    expect(prepFull).toContain('ctrl_jump_rope_step');
    const prepSplit = prepareSplitStages(cfg);
    expect(prepSplit[0].code).toContain('ctrl_jump_rope_step');
    // Articulated link velocities (kind == 2u) must be published to vel[] in both solve variants
    // so moving-body rod anchors read live hand twists instead of stale zeros.
    const solveFull = solveWGSL(cfg, { rodHooks: hooks });
    expect(solveFull).toContain('if (kind == 2u)');
    const solveSplit = solveSplitStages(cfg, { rodHooks: hooks });
    expect(solveSplit[0].code).toContain('if (kind == 1u || kind == 2u)');

    // A dynamic anchor takes the opposite impulse, sized with its own response, and stays awake.
    expect(hooks).not.toContain('rod_s_react');
    const reaction = { ...cfg, ROD_REACTION: 1, SLEEP: 1, A_ROD_CLOS_K: 1900 };
    const reactionHooks = rodTreeSolveHooksWGSL(reaction);
    expect(reactionHooks).toContain('resp = rod_s_clamp_matrix(');
    expect(solveWGSL(reaction, { rodHooks: reactionHooks })).toContain('rod_s_react();');
    const marked = 'if (anchor > 0u && body_kind(i32(anchor) - 1) == 2u)';
    expect(prepareWGSL(reaction)).toContain(marked);
    expect(
      prepareSplitStages(reaction)
        .map((stage) => stage.code)
        .join(''),
    ).toContain(marked);
    expect(prepareWGSL(reaction)).toContain('Ropes with clamps never sleep');
    expect(prepareWGSL(cfg)).not.toContain(marked);
  });

  test('compileRodTree preserves distinct shear/stretch stiffness, rest_q, and Dahl parameters', () => {
    const b = new SceneBuilder({ fps: 60 });
    const s0 = b.addBody({ mass: 0.05, inertia: [1e-4, 0, 0, 0, 1e-4, 0, 0, 0, 1e-4], xform: [0, 0, 0.5, 0, 0, 0, 1] });
    const s1 = b.addBody({ mass: 0.05, inertia: [1e-4, 0, 0, 0, 1e-4, 0, 0, 0, 1e-4], xform: [0, 0, 0.4, 0, 0, 0, 1] });
    const scene = b.finalize();
    const restQuat = [0, 0, Math.sin(0.25), Math.cos(0.25)];
    scene.json.cables = [
      {
        parent: s0,
        child: s1,
        extensible: true,
        rest_length: 0.1,
        shear_stiffness: 2500,
        shear_damping: 1.5,
        stretch_stiffness: 18000,
        stretch_damping: 4.0,
        bend_stiffness: 0.5,
        bend_damping: 0.02,
        twist_stiffness: 1.2,
        twist_damping: 0.04,
        rest_q: [0, 0, -0.1, ...restQuat],
        dahl_eps_max: 0.02,
        dahl_tau: 0.15,
      },
    ];
    const rt = compileRodTree(scene.json.cables ?? [], scene.json.bodies, scene.json.joints);
    const cableIdx = Array.from(rt.jointType).indexOf(JOINT_CABLE);
    expect(cableIdx).toBeGreaterThanOrEqual(0);
    expect(Array.from(rt.keLin.subarray(cableIdx * 3, cableIdx * 3 + 3))).toEqual([2500, 2500, 18000]);
    expect(Array.from(rt.kdLin.subarray(cableIdx * 3, cableIdx * 3 + 3))).toEqual([1.5, 1.5, 4.0]);
    expect(rt.restRotations[cableIdx * 4 + 2]).toBeCloseTo(restQuat[2], 5);
    expect(rt.restRotations[cableIdx * 4 + 3]).toBeCloseTo(restQuat[3], 5);
    expect(rt.dahlParams[cableIdx * 2 + 0]).toBeCloseTo(0.02, 6);
    expect(rt.dahlParams[cableIdx * 2 + 1]).toBeCloseTo(0.15, 6);
  });

  test('FIXED-root cable trees compile into JT_FIXED roots and wire body-attached anchors into RU_ANCHOR', () => {
    // 1. World-fixed root cable (JT_FIXED with parent = -1)
    const bw = new SceneBuilder();
    const s0 = bw.addBody({ xform: [0, 0, 1.0, 0, 0, 0, 1], mass: 0.05 });
    const s1 = bw.addBody({ xform: [0, 0, 0.8, 0, 0, 0, 1], mass: 0.05 });
    bw.addJointFixed(-1, s0, { parentXform: [0, 0, 1.0, 0, 0, 0, 1] });
    bw.addJointCable(s0, s1, {
      parentXform: [0, 0, -0.1, 0, 0, 0, 1],
      childXform: [0, 0, 0.1, 0, 0, 0, 1],
      bendStiffness: 1.0,
    });
    const Sw = bw.finalize().json;
    const treeW = compileRodTree(Sw.cables!, Sw.bodies, Sw.joints);
    expect(treeW.jointType[0]).toBe(JT_FIXED);
    expect(treeW.jointDofCount[0]).toBe(0);
    expect(treeW.rodStatU[treeW.layout.RU_ANCHOR]).toBe(0);

    // 2. Body-attached FIXED-root cable (JT_FIXED with parent = anchorBody >= 0)
    const ba = new SceneBuilder();
    const anchor = ba.addBody({ xform: [0, 0, 1.2, 0, 0, 0, 1], mass: 2.0 });
    const c0 = ba.addBody({ xform: [0, 0, 1.0, 0, 0, 0, 1], mass: 0.05 });
    const c1 = ba.addBody({ xform: [0, 0, 0.8, 0, 0, 0, 1], mass: 0.05 });
    ba.addJointFixed(anchor, c0, { parentXform: [0, 0, -0.2, 0, 0, 0, 1] });
    ba.addJointCable(c0, c1, {
      parentXform: [0, 0, -0.1, 0, 0, 0, 1],
      childXform: [0, 0, 0.1, 0, 0, 0, 1],
      bendStiffness: 1.0,
    });
    const Sa = ba.finalize().json;
    const treeA = compileRodTree(Sa.cables!, Sa.bodies, Sa.joints);
    expect(treeA.jointType[0]).toBe(JT_FIXED);
    expect(treeA.jointDofCount[0]).toBe(0);
    expect(treeA.rodStatU[treeA.layout.RU_ANCHOR]).toBe(anchor + 1);
  });

  test('two-way rod_anchors emit anchor reaction, link-hit marking, and sleep veto even with ROD_NCLOS == 0', () => {
    const cfg: Record<string, number> = {
      TGT_HELD: 0,
      NEST: 0,
      MO: 20,
      NB: 4,
      NBP: 4,
      NBP2: 8,
      NCOLW: 1,
      NCOL: 32,
      NBATCH: 4,
      RH: 64,
      NS: 4,
      NA: 1,
      NAP: 1,
      NL: 1,
      ND: 1,
      NDP: 1,
      NLOOP: 0,
      NMIMIC: 0,
      CTRL_KIND: 0,
      CTRL_A: 0,
      CTRL_B: 0,
      NLP: 1,
      NDA: 1,
      JDIM: 3,
      MAXDENSE: 4,
      DHDR: 25,
      DPS: 31,
      MAXP: 64,
      MAXC: 64,
      MAXU: 32,
      UH: 64,
      WH: 64,
      ROWS: 24,
      PO: 19,
      FMO: 23,
      FMODE: 0,
      PATCH: 0,
      F_ANCHOR_BETA: 0,
      EXTRA: 0,
      SHARED: 0,
      FSHARED: 0,
      F_CFM: 1e-6,
      F_OMEGA: 1.0,
      F_SPEC: 1.0,
      F_GAP_GATE: 1e30,
      F_FGAP: 1e30,
      F_FSCALE: 1.0,
      F_REST_SPEED: 0.5,
      REST: 0,
      PWG: 256,
      CSB: 512,
      CTI: 0,
      SLEEP: 1,
      F_SLEEP_LIN: 0.05,
      F_SLEEP_ANG: 0.15,
      F_SLEEP_TIME: 0.5,
      SLEEP_MOTION: 0,
      F_SLEEP_MOTION: 0.005,
      CONV_EPS_ON: 0,
      F_CONV_EPS: 0,
      HERTZ: 0,
      F_CONTACT_HERTZ: 0,
      F_CONTACT_DAMPING: 1,
      SAMPLE_SUBSTEPS: 1,
      SPARSE_TORS: 0,
      MAXTORS: 1,
      HAS_HULL_ADJ: 0,
      HAS_LARGE_HULL: 0,
      HAS_SDF: 0,
      SWEEP_VEL: 0,
      DETECT_EVERY_SUBSTEP: 1,
      PREP_AMORT: 0,
      HAS_HULLS: 0,
      HAS_PRIM: 1,
      HAS_FREE_BODIES: 1,
      SDF_NEED_FALLBACK: 0,
      DIRECT_CLOSURE: 0,
      PINCH_BLOCKS: 0,
      HAS_CABLES: 1,
      ROD_NA: 1,
      ROD_NJ: 2,
      ROD_NB: 2,
      ROD_ND: 6,
      ROD_NC: 7,
      ROD_NCLOS: 0,
      ROD_REACTION: 1,
      ROD_ALL_SPATIAL: 1,
      ROD_CHUNK_ON: 0,
      ROD_NCHUNK: 0,
      ROD_CHUNK_LEVELS: 0,
      ROD_CHUNK_2LVL: 0,
      ROD_ALL_CHUNKED: 0,
      ROD_PROP_INT: 1,
      ROD_SPLIT_SAME: 1,
      ROD_SLEEP_ON: 1,
      SF_BODY: 0,
      SF_SHAPE: 32,
      SF_LINK: 48,
      SF_DOF: 54,
      SF_PATH: 59,
      SF_LOOP: 60,
      SF_MIMIC: 61,
      SF_CTRL: 62,
      RF_BODY: 64,
      RF_JOINT: 68,
      RF_ARM: 88,
      RF_ANCHOR: 90,
      RF_CLOS: 92,
      SU_ART: 0,
      SU_LINK: 4,
      SU_ACON: 8,
      RU_ART: 12,
      RU_JOINT: 16,
      RU_BJ: 32,
      RU_SB: 36,
      RU_ANCHOR: 40,
      RU_CLOS: 42,
      RU_CHUNK_ART: 46,
      RU_CHUNK: 48,
      P_BODY: 0,
      P_SHAPE: 8,
      A_Q: 0,
      A_QD: 8,
      A_QDH: 16,
      A_TGT: 24,
      A_TGTV: 32,
      A_JF: 40,
      A_BF: 48,
      A_DRV: 80,
      A_LIM: 88,
      A_FRIC: 104,
      A_VLG: 112,
      A_VSC: 112,
      A_AVL: 160,
      A_LG: 168,
      A_RL: 176,
      A_RLN: 184,
      A_HINV: 192,
      A_LINK: 200,
      A_DENSE: 400,
      A_SLP: 560,
      A_SLP_POSE: 600,
      A_SNAP: 664,
      A_JFL: 720,
      A_ROD_Q: 740,
      A_ROD_QD: 760,
      A_ROD_VHAT: 780,
      A_ROD_MMAT: 800,
      A_ROD_TAU: 880,
      A_ROD_REC: 900,
      A_ROD_ACC: 1200,
      A_ROD_TWIST: 1300,
      A_ROD_DAHL: 1320,
      A_ROD_SLP: 1340,
      A_ROD_IMP: 1350,
      A_ROD_EXTRA: 1370,
      A_ROD_MAXJ: 1400,
      A_ROD_TOUCH: 1410,
      A_ROD_CLOS: 1420,
      A_ROD_CLOS_K: 1440,
      A_ROD_ANC_IMP: 1480,
      A_ROD_RESP: 1500,
      A_ROD_RESP_EXACT: 1580,
      A_ROD_ACT: 1660,
      A_ROD_WGT: 1670,
      A_ROD_CHUNK: 1680,
      S_META: 0,
      S_CSLOT: 16,
      S_CLOCAL: 80,
      S_UKEY: 144,
      S_USTART: 208,
      S_UWOFF: 272,
      S_SLOT2U: 336,
      S_WALK: 400,
      S_RUNIT: 464,
      S_UCOL: 528,
      S_CORD: 592,
      S_CSTART: 656,
      S_UF: 720,
      S_UFF: 740,
      S_PCOL: 760,
      S_PORD: 824,
      S_PSTART: 888,
      S_LINKHIT: 952,
      S_UH_EXT: 960,
      S_WH_EXT: 961,
      S_WH_LIST: 963,
      S_AH_EXT: 1027,
      S_AH_LIST: 1029,
      S_PACT_CNT: 1093,
      S_PACT_LIST: 1094,
      JM: 6,
      MAXLP: 2,
      MAXPATH: 2,
      LS: 160,
      DRIVE_ROWS: 0,
      FUSE_VLIM: 1,
      VLIM_ON: 0,
      FSTART: 0,
      VELITERS: 0,
      AH: 64,
      ANG: 0,
      ANG_ART: 0,
      F_FR_MUT: 0,
      F_FR_MUR: 0,
      JFL: 0,
      TORS: 0,
      TO: 24,
      EO: 24,
      PYRAMID: 0,
      CO: 24,
      COMPL: 0,
      F_CREEP: 0,
      F_BP_CELL: 0.25,
      LONGEST_FIRST: 0,
      SG: 0,
      SG32: 0,
      F_VLIM_FRAC: 0.9,
      F_JL_GAP: 0.05,
      F_JL_SPEED: 0,
      VLIM_FREE: 0,
      JT_REVOLUTE: 1,
      JT_PRISMATIC: 0,
      JT_BALL: 2,
      JT_FIXED: 3,
      JT_FREE: 4,
      JT_DISTANCE: 5,
      JT_D6: 6,
      JT_CABLE: 7,
    };
    const hooks = rodTreeSolveHooksWGSL(cfg);
    expect(hooks).toContain('fn rod_s_anchor_solve(');
    expect(hooks).toContain('fn rod_s_react()');
    expect(hooks).toContain('A_ROD_ANC_IMP');
    // The root's inertia lives beside the reaction impulse: prepare overwrites A_ROD_ACC with contact shares.
    expect(rodTreeFactorWGSL(cfg)).toContain('A_ROD_ANC_IMP + a * 48u + 12u');
    expect(hooks).toContain('let ib = ao + 12u;');
    expect(solveWGSL(cfg, { rodHooks: hooks })).toContain('rod_s_react();');
    const prep = prepareWGSL(cfg);
    expect(prep).toContain('for (var a = tid; a < ROD_NA; a += WG)');
    expect(prep).toContain('statU[RU_ANCHOR + a * 2u]');
    expect(
      prepareSplitStages(cfg)
        .map((s) => s.code)
        .join(''),
    ).toContain('statU[RU_ANCHOR + a * 2u]');
  });
});
