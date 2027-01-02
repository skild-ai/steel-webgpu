// @vitest-environment happy-dom
import { describe, expect, test } from 'vite-plus/test';
import { SceneBuilder, loadMJCF } from '../src';

// Loads a one-joint arm with the given defaults and actuator, and returns the drive gains finalize() gives it. The
// expected values below are what MuJoCo 4.1 compiles for the same XML.
async function gains(defaults: string, actuator: string) {
  const builder = new SceneBuilder();
  const robot = await loadMJCF(
    builder,
    `<mujoco><default>${defaults}</default><worldbody>
      <body name="arm"><joint name="j" axis="0 1 0"/><inertial pos="0.3 0 0" mass="2" diaginertia="0.01 0.02 0.03"/></body>
    </worldbody><actuator>${actuator}</actuator></mujoco>`,
    { baseUrl: 'https://example.test/model.xml' },
  );
  const { joints } = builder.finalize().json as unknown as { joints: { ke: number[]; kd: number[] } };
  const [joint, axis] = robot.dofs!.get('j')!;
  const i = builder.jointDof(joint) + axis;
  return { kp: joints.ke[i], kd: joints.kd[i] };
}

describe('MJCF actuator defaults are shared by all actuator elements', () => {
  const pd = '<default class="c"><general gainprm="400" biasprm="0 -200 -100"/></default>';

  test('a position takes kp and kv from a general default, as Stretch 3 writes its servos', async () => {
    expect(await gains(pd, '<position class="c" joint="j"/>')).toEqual({ kp: 400, kd: 100 });
    expect(await gains(pd, '<position class="c" joint="j" kp="30"/>')).toEqual({ kp: 30, kd: 100 });
    expect(await gains(pd, '<position class="c" joint="j" kv="7"/>')).toEqual({ kp: 400, kd: 7 });
  });

  test('a general takes a PD servo from a position default', async () => {
    expect(await gains('<default class="c"><position kp="50" kv="5"/></default>', '<general class="c" joint="j"/>')).toEqual({ kp: 50, kd: 5 });
  });

  test('a shortcut skips a default written by another shortcut', async () => {
    expect(await gains('<default class="c"><velocity kv="5"/></default>', '<position class="c" joint="j"/>')).toEqual({ kp: 1, kd: 0 });
    expect((await gains('<default class="c"><position kp="50" kv="5"/></default>', '<velocity class="c" joint="j"/>')).kd).toBe(1);
  });

  test('a shortcut reads the nearest ancestor class it can', async () => {
    const nested = '<default class="a"><general gainprm="40" biasprm="0 -40 -4"/><default class="b"><velocity kv="5"/></default></default>';
    expect(await gains(nested, '<position class="b" joint="j"/>')).toEqual({ kp: 40, kd: 4 });
  });

  test('a positive biasprm[2] in the default is a dampratio', async () => {
    const asGeneral = await gains(
      '<default class="c"><general biastype="affine" gainprm="40" biasprm="0 -40 0.5"/></default>',
      '<position class="c" joint="j"/>',
    );
    const asPosition = await gains('', '<position joint="j" kp="40" dampratio="0.5"/>');
    expect(asGeneral.kp).toBe(40);
    expect(asGeneral.kd).toBeCloseTo(asPosition.kd, 12);
  });
});

// Loads the same arm in radians and returns what the actuator controls. Expected values are MuJoCo 4.2's actuator_gear,
// actuator_ctrlrange and actuator_ctrllimited for the same XML, with a position's range then shifted by the joint ref.
async function control(defaults: string, actuator: string, { joint = '', autolimits = true } = {}) {
  const builder = new SceneBuilder();
  const robot = await loadMJCF(
    builder,
    `<mujoco><compiler angle="radian" autolimits="${autolimits}"/><default>${defaults}</default><worldbody>
      <body name="arm"><joint name="j" axis="0 1 0" ${joint}/><inertial pos="0.3 0 0" mass="2" diaginertia="0.01 0.02 0.03"/></body>
    </worldbody><actuator>${actuator}</actuator></mujoco>`,
    { baseUrl: 'https://example.test/model.xml' },
  );
  const { gear, controlRange } = robot.actuators![0];
  const { joints } = builder.finalize().json as unknown as { joints: { kd: number[] } };
  return { gear, controlRange, kd: joints.kd[builder.jointDof(robot.dofs!.get('j')![0])] };
}

describe('MJCF gear and ctrlrange are read through the default class', () => {
  const ranged = 'gear="3" ctrlrange="-6 6"';

  test('a velocity takes gear and ctrlrange from its class, as Stretch 3 writes its wheels', async () => {
    const wheel = `<default class="wheel"><velocity ${ranged} kv="100"/></default>`;
    expect(await control(wheel, '<velocity class="wheel" joint="j"/>')).toEqual({ gear: 3, controlRange: [-6, 6], kd: 900 });
    expect(await control(wheel, '<velocity class="wheel" joint="j" gear="2" ctrlrange="-1 4"/>')).toEqual({ gear: 2, controlRange: [-1, 4], kd: 400 });
  });

  test('they carry over from any actuator element and from parent classes', async () => {
    for (const from of ['general', 'position', 'velocity', 'motor'])
      for (const to of ['general', 'position', 'velocity', 'motor'])
        expect(await control(`<${from} ${ranged}/>`, `<${to} joint="j"/>`), `${from} to ${to}`).toMatchObject({ gear: 3, controlRange: [-6, 6] });
    const nested = `<default class="a"><motor ${ranged}/><default class="b"><position kp="5"/></default></default>`;
    expect(await control(nested, '<position class="b" joint="j"/>')).toMatchObject({ gear: 3, controlRange: [-6, 6] });
  });

  test('ctrllimited and autolimits decide whether a class range applies', async () => {
    expect((await control('<motor ctrllimited="false" ctrlrange="-6 6"/>', '<motor joint="j"/>')).controlRange).toBeNull();
    expect((await control('<motor ctrllimited="false"/>', '<motor joint="j" ctrlrange="-6 6"/>')).controlRange).toBeNull();
    expect((await control('<motor ctrlrange="-6 6"/>', '<motor joint="j" ctrllimited="false"/>')).controlRange).toBeNull();
    expect((await control('<motor ctrllimited="true" ctrlrange="-6 6"/>', '<motor joint="j"/>', { autolimits: false })).controlRange).toEqual([-6, 6]);
  });

  test('a position shifts a class ctrlrange by gear times the joint ref', async () => {
    const r = await control(`<position ${ranged}/>`, '<position joint="j"/>', { joint: 'ref="0.5"' });
    expect(r.controlRange).toEqual([-7.5, 4.5]);
  });
});
