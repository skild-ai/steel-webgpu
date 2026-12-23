import { expect, test, vi } from 'vite-plus/test';
import { sceneFromFiles } from '../../src/three/sceneLoader';
import type { MeshRef } from '../../src';

test('decode inline buffers before the shared geometry arrives, resolving meshes relative to the scene', () => {
  vi.stubGlobal('document', { baseURI: 'https://example.invalid/winter/room/' });
  try {
    const bin = new ArrayBuffer(16);
    new Float32Array(bin).set([1, 2, 3]);
    new Uint32Array(bin, 12).set([0]);
    const shared = new Map<string, ArrayBuffer>();
    const scene = sceneFromFiles('./models/robot', '{"visuals":[]}', bin, shared);
    const inline = { v: { off: 0, n: 3 }, i: { off: 12, n: 1 } };
    expect([...scene.mesh(inline).pos]).toEqual([1, 2, 3]);
    expect([...scene.u32(inline.i)]).toEqual([0]);
    const ref: MeshRef = { file: '../metal.bin', nv: 1, ni: 1, index: 'u16', uv: false };
    expect(() => scene.mesh(ref)).toThrow(/was not loaded/);
    shared.set('https://example.invalid/winter/room/models/metal.bin', bin);
    expect(scene.mesh(ref).pos.buffer).toBe(bin);
    expect(scene.mesh(ref).idx).toEqual(new Uint16Array([0]));
  } finally {
    vi.unstubAllGlobals();
  }
});
