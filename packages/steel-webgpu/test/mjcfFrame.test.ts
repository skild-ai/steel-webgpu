// @vitest-environment happy-dom
import { describe, expect, test } from 'vite-plus/test';
import { SceneBuilder, loadMJCF } from '../src';

type Shape = { body: number; size: number[]; xform: number[]; o: { mu?: number } };
type Built = { shapes: Shape[]; bodies: { label: string }[]; finalize(): { json: { bodies: { mass: number[]; com: number[][] } } } };

async function load(worldbody: string, defaults = '') {
  const builder = new SceneBuilder();
  await loadMJCF(builder, `<mujoco><default>${defaults}</default><worldbody>${worldbody}</worldbody></mujoco>`, { baseUrl: 'https://example.test/m.xml' });
  return builder as unknown as Built;
}

const near = (v: number[]) => v.map((x) => expect.closeTo(x, 9));

describe('MJCF geoms inside <frame>', () => {
  test('a body keeps the geoms in its frames, posed by the frame', async () => {
    const b = await load(`<body name="b"><freejoint/>
      <frame pos="1 0 0" euler="0 0 90"><geom type="box" size="0.1 0.2 0.3" pos="0 1 0"/></frame></body>`);
    expect(b.shapes).toHaveLength(1);
    // pos 0 1 0, turned 90 degrees about z, lands at -1 0 0 from the frame origin at 1 0 0.
    expect(b.shapes[0].xform.slice(0, 3)).toEqual(near([0, 0, 0]));
    expect(b.shapes[0].xform.slice(3)).toEqual(near([0, 0, Math.SQRT1_2, Math.SQRT1_2]));
  });

  test('frames nest, and their geoms count toward the body mass', async () => {
    const b = await load(`<body name="b"><freejoint/><geom type="sphere" size="0.1" density="1"/>
      <frame pos="0 0 1"><frame pos="0 0 1"><geom type="sphere" size="0.1" density="1"/></frame></frame></body>`);
    expect(b.shapes.map((s) => s.xform[2])).toEqual(near([0, 2]));
    const { mass, com } = b.finalize().json.bodies;
    expect(mass[0]).toBeCloseTo(2 * (4 / 3) * Math.PI * 0.001, 12);
    expect(com[0]).toEqual(near([0, 0, 1]));
  });

  test("a frame's childclass applies to its geoms", async () => {
    const b = await load(
      `<body name="b"><freejoint/><frame childclass="grip"><geom type="sphere" size="0.1"/></frame></body>`,
      '<default class="grip"><geom friction="0.3"/></default>',
    );
    expect(b.shapes[0].o.mu).toBe(0.3);
  });

  test('worldbody frames keep their static geoms', async () => {
    const b = await load('<frame pos="0 0 2"><geom type="box" size="1 1 0.1"/></frame>');
    expect(b.shapes).toHaveLength(1);
    expect(b.shapes[0].body).toBe(-1);
    expect(b.shapes[0].xform.slice(0, 3)).toEqual(near([0, 0, 2]));
  });
});
