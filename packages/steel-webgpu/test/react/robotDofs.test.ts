import { expect, test } from 'vite-plus/test';
import { SceneBuilder, type LoadedRobot } from '../../src';
import { robotDofs } from '../../src/react/robots';

test('MJCF joint names map to Newton dofs, hinges and slides a body combines into one D6 joint included', () => {
  // What loadMJCF adds for an upper arm hinged to the world and a forearm with a slide and a hinge.
  const b = new SceneBuilder();
  const upper = b.addBody({ label: 'upper' });
  const lower = b.addBody({ label: 'lower' });
  const shoulder = b.addJointRevolute(-1, upper, { axis: [0, 1, 0] });
  const forearm = b.addJointD6(upper, lower, { linearAxes: [[1, 0, 0]], angularAxes: [[0, 1, 0]] });
  const robot: LoadedRobot = {
    bodies: new Map([
      ['upper', upper],
      ['lower', lower],
    ]),
    joints: new Map([
      ['shoulder', shoulder],
      ['reach_elbow', forearm],
    ]),
    dofs: new Map([
      ['shoulder', [shoulder, 0]],
      ['reach', [forearm, 0]],
      ['elbow', [forearm, 1]],
    ]),
  };
  b.finalize();

  expect(Object.fromEntries(robotDofs(robot, b))).toEqual({ shoulder: 0, reach_elbow: 1, reach: 1, elbow: 2 });
});

test('URDF joints map to their first Newton dof', () => {
  const b = new SceneBuilder();
  const base = b.addBody({ label: 'base' });
  const link = b.addBody({ label: 'link' });
  b.addJointFixed(-1, base);
  const elbow = b.addJointRevolute(base, link);
  b.finalize();

  expect(robotDofs({ bodies: new Map(), joints: new Map([['elbow', elbow]]), root: base }, b).get('elbow')).toBe(0);
});
