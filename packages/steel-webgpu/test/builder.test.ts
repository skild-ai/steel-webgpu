import { expect, test } from 'vite-plus/test';
import { SceneBuilder } from '../src';
import { buildGeometry } from '../src/three/sceneLoader';

test('a built scene reads its visual meshes back, so the scene graph can draw them', () => {
  const b = new SceneBuilder();
  const body = b.addBody({ xform: [0, 0, 1, 0, 0, 0, 1] });
  b.addShapeBox(body, { hx: 0.1, hy: 0.1, hz: 0.1 });
  b.addVisualMesh(body, { vertices: [0, 0, 0, 1, 0, 0, 0, 1, 0], indices: [0, 1, 2] });
  const scene = b.finalize();

  const { pos, idx, uv } = scene.mesh(scene.json.visuals[0].mesh!);
  expect([...pos]).toEqual([0, 0, 0, 1, 0, 0, 0, 1, 0]);
  expect([...idx]).toEqual([0, 1, 2]);
  expect(uv).toBeNull();
  // SteelWorld.load builds a LoadedScene's geometry this way when no SceneLoader prebuilt it.
  const normals = [...buildGeometry(scene).values()].map((g) => [...g.normal]);
  expect(normals).toContainEqual([0, 0, 1, 0, 0, 1, 0, 0, 1]);
});

test('sliding priority is per shape, opt-in and finite', () => {
  const b = new SceneBuilder();
  const body = b.addBody();
  b.addShapeSphere(body, { radius: 0.05, mu: 0.7 });
  b.addShapeSphere(body, { radius: 0.01, mu: 0.19, muPriority: 1 });
  const [leg, foot] = b.finalize().json.shapes;
  expect(leg).not.toHaveProperty('mu_priority');
  expect(foot).toMatchObject({ mu: 0.19, mu_priority: 1 });
  const invalid = new SceneBuilder();
  invalid.addShapeSphere(invalid.addBody(), { radius: 0.01, muPriority: Infinity });
  expect(() => invalid.finalize()).toThrow('muPriority must be finite');
});

test('angular contact dimensions remain opt-in and survive scene packing', () => {
  const b = new SceneBuilder();
  for (const condim of [undefined, 4, 6] as const) {
    b.addShapeSphere(b.addBody(), { radius: 0.05, ...(condim ? { condim } : {}), muTorsional: 0.002, muRolling: 0.0002 });
  }
  expect(b.finalize().json.shapes.map((s) => [s.condim, s.mu_torsional, s.mu_rolling])).toEqual([
    [3, 0.002, 0.0002],
    [4, 0.002, 0.0002],
    [6, 0.002, 0.0002],
  ]);
});

test('addJointDistance packs JT_DISTANCE (type 5) with 6 dofs, 7 coords, and radial limits', () => {
  const b = new SceneBuilder();
  const base = b.addBody({ xform: [0, 0, 1, 0, 0, 0, 1], mass: 1 });
  const bob = b.addBody({ xform: [0, 0, 0.5, 0, 0, 0, 1], mass: 1 });
  b.addJointFixed(-1, base, { parentXform: [0, 0, 1, 0, 0, 0, 1] });
  b.addJointDistance(base, bob, { minDistance: 0.2, maxDistance: 1.5, q: [0, 0, -0.5, 0, 0, 0, 1] });
  const J = b.finalize().json.joints as Record<string, any>;
  expect(J.type).toEqual([3, 5]);
  expect(J.qd_start[2] - J.qd_start[1]).toBe(6);
  expect(J.q_start[2] - J.q_start[1]).toBe(7);
  expect(J.lower[J.qd_start[1]]).toBeCloseTo(0.2, 6);
  expect(J.upper[J.qd_start[1]]).toBeCloseTo(1.5, 6);
});

test('addLoopClosure supports prismatic closures and damped ball closures', () => {
  const b = new SceneBuilder();
  const b0 = b.addBody({ mass: 1 });
  const b1 = b.addBody({ mass: 1 });
  b.addJointRevolute(-1, b0, { axis: [0, 1, 0] });
  b.addJointRevolute(b0, b1, { axis: [0, 1, 0] });
  b.addLoopClosure({ type: 'prismatic', parent: -1, child: b1, axis: [1, 0, 0] });
  b.addLoopClosure({ type: 'ball', parent: -1, child: b1, relativeDamping: 0.25, relativeInertia: 0.05 });
  const J = b.finalize().json.joints as Record<string, any>;
  expect(J.type.slice(2)).toEqual([0, 2]);
  expect(J.articulation.slice(2)).toEqual([-1, -1]);
  expect(J.loop_damping).toEqual([0, 0, 0, 0.25]);
  expect(J.loop_inertia).toEqual([0, 0, 0, 0.05]);
});

test('a distance joint without q starts where its bodies were placed', () => {
  const b = new SceneBuilder();
  const top = b.addBody({ xform: [0, 0, 1.5, 0, 0, 0, 1], twist: [1, 0, 0, 0, 0, 2] });
  const turned: [number, number, number, number, number, number, number] = [0, 0, 2, 0, 0, Math.SQRT1_2, Math.SQRT1_2];
  b.addJointDistance(-1, top, { maxDistance: 1, parentXform: turned });
  const low = b.addBody({ xform: [0, 0, 0.5, 0, 0, 0, 1] });
  b.addJointDistance(top, low, { maxDistance: 2, parentXform: [0, 0, -0.1, 0, 0, 0, 1] });
  const J = b.finalize().json.joints as Record<string, any>;
  const near = (got: number[], want: number[]) => want.forEach((v, i) => expect(got[i]).toBeCloseTo(v, 10));
  // World anchor at z = 2, turned 90 degrees about z; body at z = 1.5.
  near(J.q.slice(0, 7), [0, 0, -0.5, 0, 0, -Math.SQRT1_2, Math.SQRT1_2]);
  // The twist is given in world axes and stored in the joint frame.
  near(J.qd.slice(0, 6), [0, -1, 0, 0, 0, 2]);
  // Parent anchor at z = 1.4; child at z = 0.5.
  near(J.q.slice(7, 14), [0, 0, -0.9, 0, 0, 0, 1]);
});

test('a distance joint starts with the velocity of its child frame, not of the COM', () => {
  const b = new SceneBuilder();
  const bob = b.addBody({ xform: [0, 0, 1, 0, 0, 0, 1], com: [0.1, 0, 0], twist: [1, 0, 0, 0, 0, 2] });
  b.addJointDistance(-1, bob, { maxDistance: 1, childXform: [0.3, 0, 0, 0, 0, 0, 1] });
  const J = b.finalize().json.joints as Record<string, any>;
  // The frame sits 0.2 m along x from the COM and the body spins at 2 rad/s about z.
  [1, 0.4, 0, 0, 0, 2].forEach((v, i) => expect(J.qd[i]).toBeCloseTo(v, 10));

  // The same COM, taken from a shape instead.
  const c = new SceneBuilder();
  const ball = c.addBody({ xform: [0, 0, 1, 0, 0, 0, 1], twist: [1, 0, 0, 0, 0, 2] });
  c.addShapeSphere(ball, { radius: 0.05, xform: [0.1, 0, 0, 0, 0, 0, 1] });
  c.addJointDistance(-1, ball, { maxDistance: 1, childXform: [0.3, 0, 0, 0, 0, 0, 1] });
  const K = c.finalize().json.joints as Record<string, any>;
  [1, 0.4, 0, 0, 0, 2].forEach((v, i) => expect(K.qd[i]).toBeCloseTo(v, 10));
});
