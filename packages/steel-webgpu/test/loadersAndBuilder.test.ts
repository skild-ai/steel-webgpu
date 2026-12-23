import { describe, expect, test } from 'vite-plus/test';
import { SceneBuilder, computePrincipalInertia, convexHull } from '../src/builder.js';
import { loadMJCF } from '../src/loaders.js';

function mat3Mul(a: number[], b: number[]): number[] {
  const out = new Array(9).fill(0);
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      for (let k = 0; k < 3; k++) out[r * 3 + c] += a[r * 3 + k] * b[k * 3 + c];
    }
  }
  return out;
}

function mat3Transpose(m: number[]): number[] {
  return [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]];
}

function mat3Det(m: number[]): number {
  return m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
}

function quatToMat3(q: [number, number, number, number]): number[] {
  const [x, y, z, w] = q;
  return [
    1 - 2 * (y * y + z * z),
    2 * (x * y - z * w),
    2 * (x * z + y * w),
    2 * (x * y + z * w),
    1 - 2 * (x * x + z * z),
    2 * (y * z - x * w),
    2 * (x * z - y * w),
    2 * (y * z + x * w),
    1 - 2 * (x * x + y * y),
  ];
}

describe('MJCF ref pose preservation and ctrlrange shifting', () => {
  test('preserves authored hinge and slide reference pose at q=0 and shifts limits, springref, and position ctrlrange', async () => {
    const xml = `
      <mujoco>
        <compiler angle="degree"/>
        <worldbody>
          <body name="arm" pos="0 0 1">
            <joint name="hinge_j" type="hinge" axis="0 1 0" ref="30" range="-60 90" stiffness="5" springref="45"/>
            <geom type="sphere" size="0.1" mass="1"/>
            <body name="slider" pos="0 0 0.5">
              <joint name="slide_j" type="slide" axis="1 0 0" ref="0.25" range="-0.5 1.0" stiffness="10" springref="0.5"/>
              <geom type="sphere" size="0.1" mass="1"/>
            </body>
          </body>
        </worldbody>
        <actuator>
          <position name="hinge_pos" joint="hinge_j" kp="20" gear="2" ctrlrange="-1 2"/>
          <position name="slide_pos" joint="slide_j" kp="30" gear="4" ctrlrange="-2 4"/>
        </actuator>
      </mujoco>
    `;
    const b = new SceneBuilder();
    const res = await loadMJCF(b, xml);
    const scene = b.finalize();
    const J = scene.json.joints as Record<string, number[]>;

    const deg = Math.PI / 180;
    const hingeRef = 30 * deg;
    const slideRef = 0.25;

    expect(res.jointRefs?.get('hinge_j')).toBeCloseTo(hingeRef, 12);
    expect(res.jointRefs?.get('slide_j')).toBeCloseTo(slideRef, 12);

    const hd = b.jointDof(res.joints.get('hinge_j')!);
    const sd = b.jointDof(res.joints.get('slide_j')!);

    // Joints start at q = 0 (preserving authored reference pose)
    expect(J.q[hd]).toBe(0);
    expect(J.q[sd]).toBe(0);

    // Limits shifted by -ref
    expect(J.lower[hd]).toBeCloseTo(-90 * deg, 12);
    expect(J.upper[hd]).toBeCloseTo(60 * deg, 12);
    expect(J.lower[sd]).toBeCloseTo(-0.75, 12);
    expect(J.upper[sd]).toBeCloseTo(0.75, 12);

    // Spring rest point shifted by -ref
    expect(J.spring_stiffness[hd]).toBe(5);
    expect(J.spring_ref[hd]).toBeCloseTo(15 * deg, 12);
    expect(J.spring_stiffness[sd]).toBe(10);
    expect(J.spring_ref[sd]).toBeCloseTo(0.25, 12);

    // Position actuator ctrlrange shifted by -gear * ref
    const hingeAct = res.actuators?.find((a) => a.name === 'hinge_pos');
    const slideAct = res.actuators?.find((a) => a.name === 'slide_pos');
    expect(hingeAct?.controlRange?.[0]).toBeCloseTo(-1 - 2 * hingeRef, 12);
    expect(hingeAct?.controlRange?.[1]).toBeCloseTo(2 - 2 * hingeRef, 12);
    expect(slideAct?.controlRange?.[0]).toBeCloseTo(-2 - 4 * slideRef, 12);
    expect(slideAct?.controlRange?.[1]).toBeCloseTo(4 - 4 * slideRef, 12);
  });
});

describe('MJCF actuator gearing', () => {
  test('scales position, velocity, and affine general actuator gains by gear^2 and force limits by |gear|', async () => {
    const xml = `
      <mujoco>
        <worldbody>
          <body name="b1">
            <joint name="j_pos" type="hinge" axis="0 0 1"/>
            <geom type="sphere" size="0.1" mass="1"/>
          </body>
          <body name="b2">
            <joint name="j_vel" type="hinge" axis="0 0 1"/>
            <geom type="sphere" size="0.1" mass="1"/>
          </body>
          <body name="b3">
            <joint name="j_gen" type="hinge" axis="0 0 1"/>
            <geom type="sphere" size="0.1" mass="1"/>
          </body>
        </worldbody>
        <actuator>
          <position name="a_pos" joint="j_pos" kp="10" kv="2" gear="3" forcerange="-5 8"/>
          <velocity name="a_vel" joint="j_vel" kv="4" gear="-2.5" forcerange="-6 4" ctrlrange="-10 10"/>
          <general name="a_gen" joint="j_gen" biastype="affine" gainprm="12 0 0" biasprm="0 -12 -3" gear="2" forcerange="-7 7"/>
        </actuator>
      </mujoco>
    `;
    const b = new SceneBuilder();
    const res = await loadMJCF(b, xml);
    const scene = b.finalize();
    const J = scene.json.joints as Record<string, number[]>;

    const dPos = b.jointDof(res.joints.get('j_pos')!);
    const dVel = b.jointDof(res.joints.get('j_vel')!);
    const dGen = b.jointDof(res.joints.get('j_gen')!);

    // Position: kp * 9, kv * 9, effortLimit = 3 * 8
    expect(J.ke[dPos]).toBeCloseTo(90, 12);
    expect(J.kd[dPos]).toBeCloseTo(18, 12);
    expect(J.effort[dPos]).toBeCloseTo(24, 12);

    // Velocity: ke = 0, kv * 6.25, effortLimit = 2.5 * 6, ctrlrange unshifted
    expect(J.ke[dVel]).toBe(0);
    expect(J.kd[dVel]).toBeCloseTo(25, 12);
    expect(J.effort[dVel]).toBeCloseTo(15, 12);
    const velAct = res.actuators?.find((a) => a.name === 'a_vel');
    expect(velAct?.controlRange).toEqual([-10, 10]);

    // General affine PD: kp * 4, kv * 4, effortLimit = 2 * 7
    expect(J.ke[dGen]).toBeCloseTo(48, 12);
    expect(J.kd[dGen]).toBeCloseTo(12, 12);
    expect(J.effort[dGen]).toBeCloseTo(14, 12);
  });
});

describe('MJCF actuator force limits', () => {
  // Loads one hinge driven by one actuator, and returns the dof's effortLimit and the actuator's forceRange.
  async function limits(defaults: string, actuator: string, { joint = '', compiler = '' } = {}) {
    const b = new SceneBuilder();
    const res = await loadMJCF(
      b,
      `<mujoco>
        <compiler ${compiler}/>
        <default>${defaults}</default>
        <worldbody>
          <body><joint name="j" type="hinge" axis="0 0 1" ${joint}/><geom type="sphere" size="0.1" mass="1"/></body>
        </worldbody>
        <actuator>${actuator}</actuator>
      </mujoco>`,
    );
    const J = b.finalize().json.joints as Record<string, number[]>;
    return { effort: J.effort[b.jointDof(res.joints.get('j')!)], forceRange: res.actuators?.[0]?.forceRange };
  }
  const servo = '<default class="servo"><position kp="10" forcerange="-3.35 3.35"/></default>';

  test('reads forcerange from the default class, as from the actuator itself', async () => {
    const limited = { effort: 3.35, forceRange: [-3.35, 3.35] };
    expect(await limits(servo, '<position joint="j" class="servo"/>')).toEqual(limited);
    expect(await limits('', '<position joint="j" kp="10" forcerange="-3.35 3.35"/>')).toEqual(limited);
    // The main class, a parent class, and a default written by another actuator element.
    expect(await limits('<position forcerange="-3.35 3.35"/>', '<position joint="j"/>')).toEqual(limited);
    const nested = '<default class="a"><position forcerange="-3.35 3.35"/><default class="b"><position kp="5"/></default></default>';
    expect(await limits(nested, '<position joint="j" class="b"/>')).toEqual(limited);
    const general = '<default class="g"><general forcerange="-3.35 3.35"/></default>';
    for (const tag of ['position', 'velocity', 'motor']) expect(await limits(general, `<${tag} joint="j" class="g"/>`)).toEqual(limited);
  });

  test('an actuator overrides its class, and gear scales the class range', async () => {
    expect((await limits(servo, '<position joint="j" class="servo" forcerange="-3.5 1"/>')).effort).toBe(3.5);
    expect((await limits(servo, '<position joint="j" class="servo" gear="-2"/>')).effort).toBeCloseTo(6.7, 12);
  });

  test('forcelimited and autolimits decide whether a class range applies', async () => {
    const unlimited = { effort: 1e6, forceRange: null };
    const off = '<default class="off"><position forcelimited="false" forcerange="-3 3"/></default>';
    expect(await limits(servo, '<position joint="j" class="servo" forcelimited="false"/>')).toEqual(unlimited);
    expect(await limits(off, '<position joint="j" class="off"/>')).toEqual(unlimited);
    expect((await limits(off, '<position joint="j" class="off" forcelimited="true"/>')).effort).toBe(3);
    const manual = { compiler: 'autolimits="false"' };
    expect(await limits(servo, '<position joint="j" class="servo"/>', manual)).toEqual(unlimited);
    expect((await limits(servo, '<position joint="j" class="servo" forcelimited="true"/>', manual)).effort).toBe(3.35);
    expect(await limits('', '<position joint="j"/>')).toEqual(unlimited);
  });

  test('the tighter of forcerange and the joint actuatorfrcrange wins', async () => {
    const position = '<position joint="j" class="servo"/>';
    expect((await limits(servo, position, { joint: 'actuatorfrcrange="-2 2"' })).effort).toBe(2);
    expect((await limits(servo, position, { joint: 'actuatorfrcrange="-9 9"' })).effort).toBe(3.35);
  });
});

describe('MJCF inertiafromgeom="false" across welded bodies', () => {
  const inertiaTag = '<inertial pos="0 0 0" mass="5" diaginertia=".02 .03 .04"/>';
  const makeXml = (parentInertial: string, childInertial: string, joint = '') => `
    <mujoco>
      <compiler inertiafromgeom="false"/>
      <worldbody>
        <body name="root">
          <freejoint/>
          ${parentInertial}
          <geom type="sphere" size=".1" mass="3"/>
          <body name="mount">
            <body name="fixture">
              ${joint}
              ${childInertial}
              <geom type="sphere" size=".1" mass="2"/>
            </body>
          </body>
        </body>
      </worldbody>
    </mujoco>
  `;

  test('honors explicit inertia on root or welded descendant while keeping collision shapes massless', async () => {
    for (const [p, c, expectedMasses] of [
      [inertiaTag, '', [5, 0, 0]],
      ['', inertiaTag, [0, 0, 5]],
    ] as const) {
      const b = new SceneBuilder();
      await loadMJCF(b, makeXml(p, c));
      const scene = b.finalize();
      expect(scene.json.bodies.mass).toEqual(expectedMasses);
      scene.json.bodies.mass?.forEach((m, i) => {
        if (m === 0) expect(scene.json.bodies.inertia?.[i]).toEqual([0, 0, 0, 0, 0, 0, 0, 0, 0]);
      });
      // Both collision shapes are preserved
      expect(scene.json.shapes.filter((s) => s.body >= 0)).toHaveLength(2);
    }
  });

  test('leaves moving body without <inertial> massless when boundmass is not set', async () => {
    const b = new SceneBuilder();
    await loadMJCF(b, makeXml('', ''));
    const scene = b.finalize();
    expect(scene.json.bodies.mass).toEqual([0, 0, 0]);
    expect(scene.json.bodies.inertia?.[0]).toEqual([0, 0, 0, 0, 0, 0, 0, 0, 0]);
  });

  test('applies compiler boundmass and boundinertia before checking inertia support', async () => {
    const xml = `
      <mujoco>
        <compiler inertiafromgeom="false" boundmass="0.5" boundinertia="0.01"/>
        <worldbody>
          <body name="root">
            <freejoint/>
            <geom type="sphere" size=".1" mass="2"/>
            <body name="mount"/>
          </body>
        </worldbody>
      </mujoco>
    `;
    const b = new SceneBuilder();
    await loadMJCF(b, xml);
    const scene = b.finalize();
    expect(scene.json.bodies.mass).toEqual([0.5, 0.5]);
    expect(scene.json.bodies.inertia?.[0]).toEqual([0.01, 0, 0, 0, 0.01, 0, 0, 0, 0.01]);
    expect(scene.json.bodies.inertia?.[1]).toEqual([0.01, 0, 0, 0, 0.01, 0, 0, 0, 0.01]);
  });
});

describe('MJCF deep body hierarchy and includes', () => {
  test('handles >32 nested body levels with an included fingertip file', async () => {
    const depth = 40;
    let chain = '<include file="tip.xml"/>';
    for (let i = depth - 1; i >= 0; i--) {
      chain = `<body name="link_${i}"><joint name="j_${i}"/><geom type="sphere" size=".01"/>${chain}</body>`;
    }
    const xml = `<mujoco><worldbody>${chain}</worldbody></mujoco>`;
    const files: Record<string, string> = {
      'http://example.test/robot/tip.xml': '<mujoco><body name="fingertip"><geom type="sphere" size=".01"/></body></mujoco>',
    };
    const b = new SceneBuilder();
    const res = await loadMJCF(b, xml, {
      baseUrl: 'http://example.test/robot/arm.xml',
      loadFile: async (url) => {
        if (!(url in files)) throw new Error(`missing ${url}`);
        return files[url];
      },
    });
    const scene = b.finalize();
    expect(scene.json.bodies.count).toBe(depth + 1);
    expect(res.bodies.has('link_0')).toBe(true);
    expect(res.bodies.has(`link_${depth - 1}`)).toBe(true);
    expect(res.bodies.has('fingertip')).toBe(true);
  });

  test('rejects cyclic MJCF includes and chains exceeding depth 16', async () => {
    const xml = '<mujoco><include file="self.xml"/></mujoco>';
    await expect(
      loadMJCF(new SceneBuilder(), xml, {
        baseUrl: 'http://example.test/self.xml',
        loadFile: async () => xml,
      }),
    ).rejects.toThrow(/already included/);

    let n = 0;
    await expect(
      loadMJCF(new SceneBuilder(), '<mujoco><include file="f0.xml"/></mujoco>', {
        baseUrl: 'http://example.test/root.xml',
        loadFile: async () => `<mujoco><include file="f${++n}.xml"/></mujoco>`,
      }),
    ).rejects.toThrow(/16 deep/);
  });
});

describe('SceneBuilder improvements', () => {
  test('preserves per-shape contact stiffness (ke) and damping (kd) including zero', () => {
    const b = new SceneBuilder();
    b.addGroundPlane({ ke: 1200, kd: 45 });
    const body = b.addBody({ xform: [0, 0, 0.5, 0, 0, 0, 1] });
    b.addShapeBox(body, { hx: 0.1, hy: 0.1, hz: 0.1, ke: 0, kd: 0 });
    b.addShapeSphere(body, { radius: 0.1, ke: 5000, kd: 120 });

    const scene = b.finalize();
    expect(scene.json.shapes[0].ke).toBe(1200);
    expect(scene.json.shapes[0].kd).toBe(45);
    expect(scene.json.shapes[1].ke).toBe(0);
    expect(scene.json.shapes[1].kd).toBe(0);
    expect(scene.json.shapes[2].ke).toBe(5000);
    expect(scene.json.shapes[2].kd).toBe(120);
  });

  test('preserves authored convex hull face tables and falls back when incomplete', () => {
    const verts = [
      [0, 0, 0],
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ];
    const authored = convexHull(verts);
    const b = new SceneBuilder();
    const body = b.addBody();
    b.addShapeConvexHull(body, { vertices: authored.verts, faces: authored.faces });
    // Incomplete face table (only 2 faces) falls back to rebuilding hull
    b.addShapeConvexHull(body, { vertices: authored.verts, faces: authored.faces.slice(0, 2) });

    const scene = b.finalize();
    expect(scene.json.shapes[0].hull?.nf).toBe(4);
    expect(scene.json.shapes[1].hull?.nf).toBe(4);
  });

  test('addJointCable stores extensible and inextensible cable descriptors and computes rest_length', () => {
    const b = new SceneBuilder();
    const b0 = b.addBody({ xform: [0, 0, 1, 0, 0, 0, 1] });
    const b1 = b.addBody({ xform: [0, 0, 0.5, 0, 0, 0, 1] });
    b.addShapeSphere(b0, { radius: 0.05 });
    b.addShapeSphere(b1, { radius: 0.05 });

    const c0 = b.addJointCable(-1, b0, {
      parentXform: [0, 0, 2, 0, 0, 0, 1],
      childXform: [0, 0, 0, 0, 0, 0, 1],
      extensible: false,
      bendStiffness: 0.5,
      bendDamping: 0.01,
      twistStiffness: 0.2,
      twistDamping: 0.005,
      label: 'top_cable',
    });
    const c1 = b.addJointCable(b0, b1, {
      extensible: true,
      restLength: 0.4,
      stretchStiffness: 2000,
      stretchDamping: 10,
      label: 'stretch_cable',
    });
    expect(c0).toBe(0);
    expect(c1).toBe(1);

    const scene = b.finalize();
    expect(scene.json.cables).toHaveLength(2);
    expect(scene.json.cables?.[0]).toMatchObject({
      parent: -1,
      child: b0,
      extensible: false,
      rest_length: 1,
      stretch_stiffness: 0,
      bend_stiffness: 0.5,
      twist_stiffness: 0.2,
      label: 'top_cable',
    });
    expect(scene.json.cables?.[1]).toMatchObject({
      parent: b0,
      child: b1,
      extensible: true,
      rest_length: 0.4,
      stretch_stiffness: 2000,
      stretch_damping: 10,
      label: 'stretch_cable',
    });
    // collisionFilterParent filtered collision between b0 and b1 shapes
    expect(scene.json.filters).toContainEqual([0, 1]);
  });

  test('addShapeMesh preserves triangle mesh vertices and indices for MeshSDF without forcing convex hull', () => {
    // Unit tetrahedron triangle mesh
    const vertices = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1];
    const indices = [0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3];
    const b = new SceneBuilder();
    const body = b.addBody();
    b.addShapeMesh(body, { vertices, indices, sdf: true, sdfResolution: 32, sdfMargin: 0.01, ke: 3000, kd: 50 });

    const scene = b.finalize();
    const sh = scene.json.shapes[0];
    expect(sh.type).toBe(scene.json.geo_type_names?.MESH);
    expect(sh.sdf).toBe(true);
    expect(sh.sdf_resolution).toBe(32);
    expect(sh.sdf_margin).toBe(0.01);
    expect(sh.hull).toBeUndefined();
    expect(sh.mesh?.nv).toBe(4);
    expect(sh.mesh?.nt).toBe(4);
    expect(Array.from(scene.f32(sh.mesh!.v))).toEqual(vertices);
    expect(Array.from(scene.u32(sh.mesh!.i))).toEqual(indices);
    // Closed mesh volume = 1/6, default density = 1000 => mass = 1000/6
    expect(scene.json.bodies.mass?.[0]).toBeCloseTo(1000 / 6, 4);
  });

  test('addLoopClosure supports spherical, revolute, and fixed loop closures with articulation = -1', () => {
    const b = new SceneBuilder();
    const b0 = b.addBody({ xform: [0, 0, 1, 0, 0, 0, 1] });
    const b1 = b.addBody({ xform: [1, 0, 1, 0, 0, 0, 1] });
    const b2 = b.addBody({ xform: [2, 0, 1, 0, 0, 0, 1] });
    b.addJointRevolute(-1, b0, { axis: [0, 1, 0] });
    b.addJointRevolute(b0, b1, { axis: [0, 1, 0] });
    b.addJointRevolute(b1, b2, { axis: [0, 1, 0] });

    b.addLoopClosure({ type: 'spherical', parent: -1, child: b2, parentXform: [2, 0, 1, 0, 0, 0, 1], label: 'loop_ball' });
    b.addLoopClosure({ type: 'revolute', parent: b0, child: b2, axis: [0, 0, 1], label: 'loop_rev' });
    b.addLoopClosure({ type: 'fixed', parent: b1, child: b2, label: 'loop_fix' });

    const scene = b.finalize();
    const J = scene.json.joints as { type: number[]; articulation: number[]; label: string[] };
    const JT = scene.json.joint_type_names!;

    const iBall = J.label.indexOf('loop_ball');
    const iRev = J.label.indexOf('loop_rev');
    const iFix = J.label.indexOf('loop_fix');

    expect(J.articulation[iBall]).toBe(-1);
    expect(J.type[iBall]).toBe(JT.BALL);
    expect(J.articulation[iRev]).toBe(-1);
    expect(J.type[iRev]).toBe(JT.REVOLUTE);
    expect(J.articulation[iFix]).toBe(-1);
    expect(J.type[iFix]).toBe(JT.FIXED);
  });
});

describe('computePrincipalInertia', () => {
  test('keeps identity frame for diagonal inertia tensor', () => {
    const res = computePrincipalInertia(2.5, [0.1, -0.2, 0.3], [0.4, 0, 0, 0, 0.5, 0, 0, 0, 0.8]);
    expect(res.isIdentity).toBe(true);
    expect(res.mass).toBe(2.5);
    expect(res.invMass).toBeCloseTo(0.4, 12);
    expect(res.com).toEqual([0.1, -0.2, 0.3]);
    expect(res.principalInertia).toEqual([0.4, 0.5, 0.8]);
    expect(res.principalQuat).toEqual([0, 0, 0, 1]);
    expect(res.invInertia[0]).toBeCloseTo(2.5, 12);
    expect(res.invInertia[4]).toBeCloseTo(2.0, 12);
    expect(res.invInertia[8]).toBeCloseTo(1.25, 12);
  });

  test('diagonalizes an off-diagonal symmetric 3x3 inertia tensor into a proper rotation', () => {
    // Construct I = R * diag(0.1, 0.3, 0.7) * R^T for a known 3D rotation
    const ax = [1 / Math.sqrt(3), 1 / Math.sqrt(3), 1 / Math.sqrt(3)];
    const angle = 0.7;
    const s = Math.sin(angle / 2);
    const q: [number, number, number, number] = [ax[0] * s, ax[1] * s, ax[2] * s, Math.cos(angle / 2)];
    const R = quatToMat3(q);
    const D = [0.1, 0, 0, 0, 0.3, 0, 0, 0, 0.7];
    const I = mat3Mul(mat3Mul(R, D), mat3Transpose(R));

    const res = computePrincipalInertia(4.0, [0, 0, 0.2], I);
    expect(res.isIdentity).toBe(false);
    expect(mat3Det(res.principalAxes)).toBeCloseTo(1, 10);

    // Eigenvalues match {0.1, 0.3, 0.7}
    const sorted = [...res.principalInertia].sort((a, b) => a - b);
    expect(sorted[0]).toBeCloseTo(0.1, 10);
    expect(sorted[1]).toBeCloseTo(0.3, 10);
    expect(sorted[2]).toBeCloseTo(0.7, 10);

    // Reconstruct R_out * diag(moments) * R_out^T == I
    const Dout = [res.principalInertia[0], 0, 0, 0, res.principalInertia[1], 0, 0, 0, res.principalInertia[2]];
    const rebuilt = mat3Mul(mat3Mul(res.principalAxes, Dout), mat3Transpose(res.principalAxes));
    for (let k = 0; k < 9; k++) expect(rebuilt[k]).toBeCloseTo(I[k], 10);

    // I * invInertia == identity
    const prod = mat3Mul(res.inertia, res.invInertia);
    const eye = [1, 0, 0, 0, 1, 0, 0, 0, 1];
    for (let k = 0; k < 9; k++) expect(prod[k]).toBeCloseTo(eye[k], 10);

    // principalQuat matches principalAxes
    const Rq = quatToMat3(res.principalQuat);
    for (let k = 0; k < 9; k++) expect(Rq[k]).toBeCloseTo(res.principalAxes[k], 10);
  });

  test('rejects negative mass and invalid tensor lengths', () => {
    expect(() => computePrincipalInertia(-1, [0, 0, 0], [1, 1, 1])).toThrow(/invalid mass/);
    expect(() => computePrincipalInertia(1, [0, 0, 0], [1, 2])).toThrow(/3 or 9 elements/);
  });
});
