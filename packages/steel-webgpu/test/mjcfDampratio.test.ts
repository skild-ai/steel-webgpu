// @vitest-environment happy-dom
import { afterEach, describe, expect, test, vi } from 'vite-plus/test';
import { SceneBuilder, loadMJCF } from '../src';

// Loads an MJCF and returns the drive damping finalize() gives each named joint.
async function kdOf(xml: string) {
  const builder = new SceneBuilder();
  const robot = await loadMJCF(builder, xml, { baseUrl: 'https://example.test/model.xml' });
  // The joint arrays finalize() writes; SceneJson leaves them untyped.
  const { joints } = builder.finalize().json as unknown as { joints: { kd: number[] } };
  const kd = (name: string) => {
    const [joint, axis] = robot.dofs!.get(name)!;
    return joints.kd[builder.jointDof(joint) + axis];
  };
  return kd;
}

const servo = (joint: string, attrs: string) => `<actuator><position joint="${joint}" ${attrs}/></actuator>`;

afterEach(() => vi.restoreAllMocks());

describe('MJCF position servo dampratio', () => {
  test('a pendulum: kd = dampratio 2 sqrt(kp (I + m r^2 + armature))', async () => {
    const kd = await kdOf(`<mujoco><worldbody>
      <body name="arm"><joint name="swing" axis="0 1 0" armature="0.1"/>
        <inertial pos="0.3 0 0" mass="2" diaginertia="0.01 0.02 0.03"/></body>
    </worldbody>${servo('swing', 'kp="10" dampratio="1"')}</mujoco>`);
    expect(kd('swing')).toBeCloseTo(2 * Math.sqrt(10 * (0.02 + 2 * 0.3 ** 2 + 0.1)), 9);
  });

  test('a chain: the inertia is 1 / (M^-1)ii, which lets the links above move', async () => {
    const [m1, a1, I1, L1, m2, a2, I2] = [1, 0.2, 0.01, 0.4, 0.5, 0.15, 0.005];
    const kd = await kdOf(`<mujoco><worldbody>
      <body name="upper"><joint name="shoulder" axis="0 1 0"/><inertial pos="${a1} 0 0" mass="${m1}" diaginertia="1 ${I1} 1"/>
        <body name="lower" pos="${L1} 0 0"><joint name="elbow" axis="0 1 0"/><inertial pos="${a2} 0 0" mass="${m2}" diaginertia="1 ${I2} 1"/></body>
      </body>
    </worldbody>${servo('elbow', 'kp="20" dampratio="0.7"')}</mujoco>`);
    const M11 = I1 + m1 * a1 ** 2 + I2 + m2 * (L1 + a2) ** 2,
      M22 = I2 + m2 * a2 ** 2,
      M12 = I2 + m2 * a2 * (L1 + a2);
    const inertia = (M11 * M22 - M12 ** 2) / M11;
    expect(kd('elbow')).toBeCloseTo(0.7 * 2 * Math.sqrt(20 * inertia), 9);
    expect(inertia).toBeLessThan(M22);
    expect(kd('shoulder')).toBe(0);
  });

  test('a floating base turns against the joint: the inertias combine in series', async () => {
    const [Ib, Ic] = [0.08, 0.02];
    const kd = await kdOf(`<mujoco><worldbody>
      <body name="base" pos="0 0 1"><freejoint/><inertial pos="0 0 0" mass="3" diaginertia="1 ${Ib} 1"/>
        <body name="wheel"><joint name="spin" axis="0 1 0"/><inertial pos="0 0 0" mass="1" diaginertia="1 ${Ic} 1"/></body>
      </body>
    </worldbody>${servo('spin', 'kp="5" dampratio="1"')}</mujoco>`);
    expect(kd('spin')).toBeCloseTo(2 * Math.sqrt((5 * Ib * Ic) / (Ib + Ic)), 9);
  });

  test('kv wins over dampratio, with a warning, and stays as given', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const kd = await kdOf(`<mujoco><worldbody>
      <body name="arm"><joint name="swing" axis="0 1 0"/><inertial pos="0.3 0 0" mass="2" diaginertia="0.01 0.02 0.03"/></body>
    </worldbody>${servo('swing', 'kp="10" kv="3" dampratio="1"')}</mujoco>`);
    expect(kd('swing')).toBe(3);
    expect(warn).toHaveBeenCalledOnce();
  });

  test('a dof that moves no mass has no defined damping', async () => {
    await expect(
      kdOf(`<mujoco><worldbody>
        <body name="arm"><joint name="swing" axis="0 1 0"/><inertial pos="0 0 0" mass="0" diaginertia="0 0 0"/></body>
      </worldbody>${servo('swing', 'kp="10" dampratio="1"')}</mujoco>`),
    ).rejects.toThrow('moves no mass or armature');
  });
});

describe('MJCF general PD servo dampratio', () => {
  const arm = `<body name="arm"><joint name="swing" axis="0 1 0"/><inertial pos="0.3 0 0" mass="2" diaginertia="0.01 0.02 0.03"/></body>`;
  const general = (biasprm: string) =>
    `<mujoco><worldbody>${arm}</worldbody><actuator><general joint="swing" biastype="affine" gainprm="10" biasprm="${biasprm}"/></actuator></mujoco>`;

  test('a positive biasprm[2] is a dampratio, as for <position>', async () => {
    const kd = await kdOf(general('0 -10 1'));
    const asPosition = await kdOf(`<mujoco><worldbody>${arm}</worldbody>${servo('swing', 'kp="10" dampratio="1"')}</mujoco>`);
    expect(kd('swing')).toBeGreaterThan(0);
    expect(kd('swing')).toBeCloseTo(asPosition('swing'), 12);
  });

  test('a negative biasprm[2] is -kv', async () => {
    const kd = await kdOf(general('0 -10 -3'));
    expect(kd('swing')).toBe(3);
  });
});
