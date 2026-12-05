// @vitest-environment happy-dom
import { describe, expect, test, vi } from 'vite-plus/test';
import { SceneBuilder, loadMJCF, parseOBJ } from '../src';

// A U-shaped prism, 3 x 3 x 1 with a 1 x 2.5 notch. Its COM lies in the notch, outside the solid, so MuJoCo's legacy
// mesh inertia (absolute tetrahedron volumes) differs from its exact volume of 6.5.
const U =
  `v 0 0 0;v 3 0 0;v 3 0.5 0;v 3 3 0;v 2 3 0;v 2 0.5 0;v 1 0.5 0;v 1 3 0;v 0 3 0;v 0 0.5 0;v 0 0 1;v 3 0 1;v 3 0.5 1;v 3 3 1;v 2 3 1;v 2 0.5 1;v 1 0.5 1;v 1 3 1;v 0 3 1;v 0 0.5 1;f 1 3 2;f 1 10 3;f 6 4 3;f 6 5 4;f 10 8 7;f 10 9 8;f 11 12 13;f 11 13 20;f 16 13 14;f 16 14 15;f 20 17 18;f 20 18 19;f 1 2 12;f 1 12 11;f 2 3 13;f 2 13 12;f 3 4 14;f 3 14 13;f 4 5 15;f 4 15 14;f 5 6 16;f 5 16 15;f 6 7 17;f 6 17 16;f 7 8 18;f 7 18 17;f 8 9 19;f 8 19 18;f 9 10 20;f 9 20 19;f 10 1 11;f 10 11 20`.replaceAll(
    ';',
    '\n',
  );

type Built = { json: { bodies: { mass: number[]; com: number[][]; inertia: number[][] } } };

// Load <body name="b"> with the given geoms (and compiler) and return its mass, COM and principal inertia.
async function body(geoms: string, { compiler = '', asset = '' } = {}) {
  const builder = new SceneBuilder();
  const text = `<mujoco>${compiler}<asset>${asset}</asset><worldbody><body name="b"><freejoint/>${geoms}</body></worldbody></mujoco>`;
  await loadMJCF(builder, text, { baseUrl: 'https://example.test/m.xml', loadMesh: async () => parseOBJ(U) });
  const { bodies } = (builder.finalize() as unknown as Built).json;
  const I = bodies.inertia[0];
  return { mass: bodies.mass[0], com: bodies.com[0], diag: [I[0], I[4], I[8]], offDiag: [I[1], I[2], I[5]] };
}

describe('MJCF body mass from geoms', () => {
  test('non-colliding geoms count, by mass or density, as in MuJoCo', async () => {
    const visual = await body('<geom type="box" size="0.1 0.1 0.1" contype="0" conaffinity="0" mass="2"/>');
    expect(visual.mass).toBeCloseTo(2, 12);
    const both = await body('<geom type="sphere" size="0.1"/><geom type="box" size="0.1 0.1 0.1" pos="1 0 0" contype="0" conaffinity="0"/>');
    expect(both.mass).toBeCloseTo(1000 * ((4 / 3) * Math.PI * 0.001 + 0.008), 9);
    expect(both.com[0]).toBeCloseTo(8 / (8 + (4 / 3) * Math.PI), 9);
    const none = await body('<geom type="sphere" size="0.1"/><geom type="box" size="0.1 0.1 0.1" pos="1 0 0" contype="0" conaffinity="0" density="0"/>');
    expect(none.com[0]).toBeCloseTo(0, 12);
  });

  test('geoms outside compiler inertiagrouprange add no mass', async () => {
    const r = await body('<geom type="sphere" size="0.1"/><geom type="box" size="0.1 0.1 0.1" group="3"/>', {
      compiler: '<compiler inertiagrouprange="0 2"/>',
    });
    expect(r.mass).toBeCloseTo(1000 * (4 / 3) * Math.PI * 0.001, 9);
  });

  test('ellipsoids count, though they do not collide', async () => {
    const r = await body('<geom type="ellipsoid" size="0.1 0.2 0.3" density="1"/>');
    const m = (4 / 3) * Math.PI * 0.006;
    expect(r.mass).toBeCloseTo(m, 12);
    expect(r.diag).toEqual([0.13, 0.1, 0.05].map((s) => expect.closeTo((m / 5) * s, 12)));
  });

  // Expected values are MuJoCo 3.17's body_mass, body_ipos and sorted body_inertia for the same mesh at density 1.
  test.each([
    ['legacy', 8.77118495077356, 1.4067774261603376, [6.823724736813297, 7.477118495077359, 12.990391403479967]],
    ['exact', 6.5, 1.4038461538461533, [5.773237179487178, 7.083333333333331, 11.773237179487177]],
    ['shell', 30, 1.4166666666666667, [34.70833333333332, 37.00000000000001, 62.375]],
  ])('mesh inertia="%s" matches MuJoCo', async (mode, mass, comY, principal) => {
    const inertia = mode === 'legacy' ? '' : ` inertia="${mode}"`;
    const r = await body('<geom type="mesh" mesh="u" density="1"/>', { asset: `<mesh name="u" file="u.obj"${inertia}/>` });
    expect(r.mass).toBeCloseTo(mass, 9);
    expect(r.com).toEqual([1.5, comY, 0.5].map((x) => expect.closeTo(x, 9)));
    expect(r.offDiag).toEqual([0, 0, 0].map(() => expect.closeTo(0, 9)));
    expect([...r.diag].sort((a, b) => a - b)).toEqual(principal.map((x) => expect.closeTo(x, 9)));
  });

  test('a mesh geom with a mass scales its legacy volume', async () => {
    const r = await body('<geom type="mesh" mesh="u" mass="2"/>', { asset: '<mesh name="u" file="u.obj"/>' });
    expect(r.mass).toBeCloseTo(2, 12);
    expect(r.diag.reduce((a, b) => a + b)).toBeCloseTo((2 / 8.77118495077356) * (6.823724736813297 + 7.477118495077359 + 12.990391403479967), 9);
  });

  test('an <inertial> wins unless inertiafromgeom="true"', async () => {
    const geoms = '<inertial pos="0 0 0" mass="5" diaginertia="1 1 1"/><geom type="sphere" size="0.1"/>';
    expect((await body(geoms)).mass).toBe(5);
    expect((await body(geoms, { compiler: '<compiler inertiafromgeom="true"/>' })).mass).toBeCloseTo(1000 * (4 / 3) * Math.PI * 0.001, 9);
  });

  test('inertiafromgeom="false" leaves a body without <inertial> massless', async () => {
    expect((await body('<geom type="sphere" size="0.1"/>', { compiler: '<compiler inertiafromgeom="false"/>' })).mass).toBe(0);
  });

  test('a mesh that fails to load is reported once', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const text = `<mujoco><asset><mesh name="u" file="u.obj"/></asset><worldbody><body name="b"><freejoint/>
      <geom type="sphere" size="0.1"/><geom type="mesh" mesh="u" mass="1" contype="0" conaffinity="0"/></body></worldbody></mujoco>`;
    const loadMesh = async () => {
      throw new Error('u.obj: HTTP 404');
    };
    await loadMJCF(new SceneBuilder(), text, { baseUrl: 'https://example.test/m.xml', loadMesh });
    expect(warn.mock.calls.map((c) => c.join(' '))).toEqual(['u.obj: HTTP 404']);
    warn.mockRestore();
  });
});
