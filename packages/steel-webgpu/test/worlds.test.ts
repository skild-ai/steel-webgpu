import { describe, expect, it } from 'vite-plus/test';
import { SceneBuilder, jointTransform } from '../src/builder.js';
import { Sim } from '../src/sim.js';
import { argsWGSL } from '../src/wgsl/sort.js';
import { elementBytes, worldsWGSL } from '../src/wgsl/worlds.js';

describe('worldsWGSL', () => {
  it('offsets every access, nested ones and atomics included, and leaves other names alone', () => {
    const code = worldsWGSL('fn f(i: u32) { art[sched[i] + 1u] = art[art[i]]; atomicAdd(&sched[i], 1u); cart[i] = x.art[i]; }', { art: 10, sched: 20 });
    expect(code).toContain('art[gworld * 10u + u32(sched[gworld * 20u + u32(i)] + 1u)] = art[gworld * 10u + u32(art[gworld * 10u + u32(i)])]');
    expect(code).toContain('atomicAdd(&sched[gworld * 20u + u32(i)], 1u)');
    expect(code).toContain('cart[i] = x.art[i]');
  });

  it('takes the world from the workgroup id, adding the parameter when a kernel has none', () => {
    const code = worldsWGSL(
      `@compute @workgroup_size(1)
fn a() { x = 1u; }
@compute @workgroup_size(64)
fn b(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lane: u32) { x = lane; }`,
      {},
    );
    expect(code).toMatch(/fn a\(@builtin\(workgroup_id\) gworld_id: vec3u\)\s*\{\s*gworld = gworld_id\.z;/);
    expect(code).toMatch(/lane: u32\)\s*\{\s*gworld = wid\.z;/);
    expect(code.match(/var<private> gworld/g)).toHaveLength(1);
  });

  it('knows the element size of plain and atomic buffers', () => {
    expect(elementBytes('art')).toBe(4);
    expect(elementBytes('sched')).toBe(4);
    expect(elementBytes('poses')).toBe(16);
  });
});

it('sizes the narrow phase for the world with the most pairs', () => {
  const C = { MAXP: 1024 };
  expect(argsWGSL(C)).not.toContain('worlds');
  expect(argsWGSL(C, 4)).toContain('for (var w = 0u; w < 4u; w++)');
  expect(argsWGSL(C, 4)).toContain('indirect[2] = 4u');
});

it('gives joints the same transform the builder uses for the first pose', () => {
  const b = new SceneBuilder();
  const link = b.addBody({ mass: 1 });
  b.addShapeBox(link, { hx: 0.1, hy: 0.1, hz: 0.1 });
  b.addJointRevolute(-1, link, { axis: [0, 1, 0], q: 0.5 } as never);
  const S = b.finalize().json as any;
  const T = jointTransform(S.joints.type[0], S.joints.axis, 0, S.joints.q);
  T.forEach((v: number, i: number) => expect(S.bodies.q[link][i]).toBeCloseTo(v, 6));
});

it('rejects a world count that is not a positive whole number', () => {
  for (const worlds of [0, -1, 1.5, NaN]) {
    expect(() => new Sim({} as GPUDevice, { json: { substeps: 1, iterations: 1 } } as never, { worlds })).toThrow('worlds must be a whole number');
  }
});
