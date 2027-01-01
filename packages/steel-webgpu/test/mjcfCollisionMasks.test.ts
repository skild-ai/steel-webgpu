// @vitest-environment happy-dom
import { describe, expect, test } from 'vite-plus/test';
import { SceneBuilder, loadMJCF } from '../src';

// Three separate bodies whose geoms carry the given contype/conaffinity attributes.
async function pairs(a: string, b: string, c: string) {
  const builder = new SceneBuilder();
  builder.addGroundPlane();
  const body = (name: string, masks: string) => `<body name="${name}"><freejoint/><geom size="0.01" ${masks}/></body>`;
  await loadMJCF(builder, `<mujoco><worldbody>${body('a', a)}${body('b', b)}${body('c', c)}</worldbody></mujoco>`, {
    baseUrl: 'https://example.test/masks.xml',
  });
  // Shape 0 is the ground, so a, b and c are shapes 1, 2 and 3.
  return (builder as unknown as { filters: [number, number][] }).filters;
}

describe('MJCF contype and conaffinity', () => {
  test('geoms collide by default', async () => {
    expect(await pairs('', '', '')).toEqual([]);
  });

  test('geoms that only touch the floor do not collide with each other', async () => {
    const floorOnly = 'contype="1" conaffinity="0"';
    expect(await pairs(floorOnly, floorOnly, floorOnly)).toEqual([
      [1, 2],
      [1, 3],
      [2, 3],
    ]);
  });

  test('one matching direction is enough to collide', async () => {
    expect(await pairs('contype="1" conaffinity="0"', 'contype="0" conaffinity="1"', 'contype="2" conaffinity="2"')).toEqual([
      [1, 3],
      [2, 3],
    ]);
  });

  test('masks compare bit by bit', async () => {
    expect(await pairs('contype="3" conaffinity="3"', 'contype="2" conaffinity="2"', 'contype="4" conaffinity="4"')).toEqual([
      [1, 3],
      [2, 3],
    ]);
  });
});
