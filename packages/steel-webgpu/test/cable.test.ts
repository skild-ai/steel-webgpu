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
  rodTreeSolveHooksWGSL,
} from '../src/wgsl/cable.js';

import { SceneBuilder } from '../src/builder.js';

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
        contactRegularization: 1e-4,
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
    expect(bwd).toContain('let dv_lin = v_post_lin - (v_pre_lin + gravity * dt);');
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
});
