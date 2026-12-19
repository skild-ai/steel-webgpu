// @vitest-environment happy-dom
import { describe, expect, test } from 'vite-plus/test';
import { SceneBuilder, loadMJCF } from '../src';

// The builder's internal arrays, which the loaders fill.
type Built = {
  bodies: { label: string }[];
  joints: { parent: number; child: number; dofs: { limitLower: number; limitUpper: number }[] }[];
  shapes: { body: number; o: { mu: number } }[];
};

const BASE = 'https://example.test/robot/';
const TETRA = { vertices: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]), indices: new Uint32Array([0, 1, 2, 0, 1, 3, 0, 2, 3, 1, 2, 3]) };

// Loads files[main] with every other file served from BASE, recording each read.
async function load(files: Record<string, string>, main = 'scene.xml') {
  const builder = new SceneBuilder();
  const reads: string[] = [];
  const meshes: string[] = [];
  const loadText = async (url: string) => {
    reads.push(url.slice(BASE.length));
    const text = files[url.slice(BASE.length)];
    if (text === undefined) throw new Error(`${url}: HTTP 404`);
    return text;
  };
  const loadMesh = async (url: string) => {
    meshes.push(url.slice(BASE.length));
    return TETRA;
  };
  const robot = await loadMJCF(builder, files[main], { baseUrl: BASE + main, loadText, loadMesh });
  return { built: builder as unknown as Built, robot, reads, meshes };
}

describe('MJCF <include>', () => {
  test('a scene that includes its robot loads both, with the included compiler settings', async () => {
    const { built, robot, meshes } = await load({
      'scene.xml': `<mujoco><include file="arm.xml"/><worldbody><geom type="plane" size="1 1 0.1"/></worldbody></mujoco>`,
      'arm.xml': `<mujoco>
        <compiler angle="radian" meshdir="assets"/>
        <asset><mesh name="link" file="link.stl"/></asset>
        <worldbody><body name="link"><joint name="hinge" range="0 1.5"/><geom type="mesh" mesh="link"/></body></worldbody>
      </mujoco>`,
    });
    expect([...robot.bodies.keys()]).toEqual(['link']);
    expect(built.shapes.map((s) => s.body)).toEqual([0, -1]);
    expect(built.joints[0].dofs[0]).toMatchObject({ limitLower: 0, limitUpper: 1.5 });
    expect(meshes).toEqual(['assets/link.stl']);
  });

  test('an include inside a body adds its bodies there', async () => {
    const { built } = await load({
      'scene.xml': `<mujoco><worldbody><body name="base"><geom size="0.1"/><include file="hand.xml"/></body></worldbody></mujoco>`,
      'hand.xml': `<mujoco><body name="finger"><joint name="j"/><geom size="0.05"/></body></mujoco>`,
    });
    expect(built.bodies.map((b) => b.label)).toEqual(['base', 'finger']);
    expect(built.joints[1]).toMatchObject({ parent: 0, child: 1 });
  });

  test('a nested include resolves against the main file, else against the file that includes it', async () => {
    const files = {
      'scene.xml': `<mujoco><include file="parts/arm.xml"/></mujoco>`,
      'parts/arm.xml': `<mujoco><include file="hand.xml"/></mujoco>`,
      'parts/hand.xml': `<mujoco><worldbody><body name="beside_arm"><geom size="0.1"/></body></worldbody></mujoco>`,
    };
    const fallback = await load(files);
    expect(fallback.reads).toEqual(['parts/arm.xml', 'hand.xml', 'parts/hand.xml']);
    expect([...fallback.robot.bodies.keys()]).toEqual(['beside_arm']);

    const preferred = await load({ ...files, 'hand.xml': files['parts/hand.xml'].replace('beside_arm', 'beside_scene') });
    expect([...preferred.robot.bodies.keys()]).toEqual(['beside_scene']);
  });

  test('a later top-level default adds to the main class', async () => {
    const { built } = await load({
      'scene.xml': `<mujoco><include file="arm.xml"/><default><geom friction="0.5"/></default>
        <worldbody><body name="b"><geom size="0.1"/><geom size="0.1" class="arm"/></body></worldbody></mujoco>`,
      'arm.xml': `<mujoco><default><geom friction="0.8"/><default class="arm"><geom size="0.2"/></default></default></mujoco>`,
    });
    // The class keeps the main defaults it was declared under, as in MuJoCo.
    expect(built.shapes.map((s) => s.o.mu)).toEqual([0.5, 0.8]);
  });

  test('a file included twice is an error, as in MuJoCo', async () => {
    await expect(load({ 'scene.xml': `<mujoco><include file="a.xml"/><include file="a.xml"/></mujoco>`, 'a.xml': '<mujoco/>' })).rejects.toThrow(
      'already included',
    );
  });

  test('a missing include reports the file', async () => {
    await expect(load({ 'scene.xml': `<mujoco><include file="missing.xml"/></mujoco>` })).rejects.toThrow('missing.xml: HTTP 404');
  });
});
