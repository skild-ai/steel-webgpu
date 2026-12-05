// @vitest-environment happy-dom
import { afterEach, describe, expect, test, vi } from 'vite-plus/test';
import { SceneBuilder, loadMJCF } from '../src';

// The builder's joint list, which the loaders fill.
type Built = { joints: { label: string; mimic: { reference: number; coeffs: number[] } | null }[] };

// A palm with two slide fingers and a wrist with two hinges (one D6 joint), plus the given <equality> body.
const gripper = (equality: string) => `<mujoco>
  <worldbody>
    <body name="palm">
      <body name="left"><joint name="left" type="slide" axis="1 0 0"/><geom size="0.01"/></body>
      <body name="right"><joint name="right" type="slide" axis="-1 0 0"/><geom size="0.01"/></body>
      <body name="wrist"><joint name="pitch" axis="0 1 0"/><joint name="roll" axis="1 0 0"/><geom size="0.01"/></body>
    </body>
  </worldbody>
  <equality>${equality}</equality>
</mujoco>`;

async function load(equality: string) {
  const builder = new SceneBuilder();
  await loadMJCF(builder, gripper(equality), { baseUrl: 'https://example.test/gripper.xml' });
  const built = builder as unknown as Built;
  const index = (label: string) => built.joints.findIndex((j) => j.label === label);
  return { mimic: (label: string) => built.joints[index(label)].mimic, index };
}

afterEach(() => vi.restoreAllMocks());

describe('MJCF <equality><joint>', () => {
  test('joint1 mimics joint2 with the constant and linear polycoef terms', async () => {
    const { mimic, index } = await load('<joint joint1="right" joint2="left" polycoef="0.002 -0.5 0 0 0"/>');
    expect(mimic('right')).toEqual({ reference: index('left'), coeffs: [0.002, -0.5] });
    expect(mimic('left')).toBeNull();
  });

  test('polycoef defaults to 0 1 0 0 0, entry by entry', async () => {
    expect((await load('<joint joint1="right" joint2="left"/>')).mimic('right')?.coeffs).toEqual([0, 1]);
    expect((await load('<joint joint1="right" joint2="left" polycoef="0.01"/>')).mimic('right')?.coeffs).toEqual([0.01, 1]);
  });

  test('an inactive equality adds no mimic', async () => {
    expect((await load('<joint joint1="right" joint2="left" active="false"/>')).mimic('right')).toBeNull();
  });

  test('equalities a mimic cannot express are skipped with a warning', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const { mimic } = await load('<joint joint1="right"/><joint joint1="right" joint2="pitch"/>');
    expect(mimic('right')).toBeNull();
    expect(warn).toHaveBeenCalledTimes(2);
  });

  test('two joints of one body (one D6 joint) are not a joint coupled to itself', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const { mimic } = await load('<joint joint1="pitch" joint2="roll"/>');
    expect(mimic('pitch_roll')).toBeNull();
    expect(warn).toHaveBeenCalledOnce();
    await expect(load('<joint joint1="pitch" joint2="pitch"/>')).rejects.toThrow('pitch is both joints');
  });

  test('higher polycoef terms are dropped with a warning', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    expect((await load('<joint joint1="right" joint2="left" polycoef="0 1 3"/>')).mimic('right')?.coeffs).toEqual([0, 1]);
    expect(warn).toHaveBeenCalledOnce();
  });

  test('an unknown joint or a joint coupled to itself is an error', async () => {
    await expect(load('<joint joint1="right" joint2="thumb"/>')).rejects.toThrow('unknown joint thumb');
    await expect(load('<joint joint1="right" joint2="right"/>')).rejects.toThrow('right is both joints');
  });
});
