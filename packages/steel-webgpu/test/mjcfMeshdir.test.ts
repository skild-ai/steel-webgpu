// @vitest-environment happy-dom
import { describe, expect, test } from 'vite-plus/test';
import { SceneBuilder, loadMJCF } from '../src';

const TETRA = { vertices: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]), indices: new Uint32Array([0, 1, 2, 0, 1, 3, 0, 2, 3, 1, 2, 3]) };

// Load a one-mesh model at https://example.test/robots/arm/arm.xml and return the URL its mesh was fetched from.
async function meshUrl(compiler: string, file = 'link.stl') {
  const urls: string[] = [];
  const loadMesh = async (url: string) => (urls.push(url), TETRA);
  const text = `<mujoco>
    ${compiler}
    <asset><mesh name="link" file="${file}"/></asset>
    <worldbody><body name="link"><geom type="mesh" mesh="link"/></body></worldbody>
  </mujoco>`;
  await loadMJCF(new SceneBuilder(), text, { baseUrl: 'https://example.test/robots/arm/arm.xml', loadMesh });
  return urls[0];
}

describe('MJCF mesh paths', () => {
  test('without meshdir, a mesh resolves next to the model', async () => {
    expect(await meshUrl('')).toBe('https://example.test/robots/arm/link.stl');
    expect(await meshUrl('<compiler angle="radian"/>', 'assets/link.stl')).toBe('https://example.test/robots/arm/assets/link.stl');
  });

  test('meshdir is relative to the model, with or without a trailing slash', async () => {
    expect(await meshUrl('<compiler meshdir="assets"/>')).toBe('https://example.test/robots/arm/assets/link.stl');
    expect(await meshUrl('<compiler meshdir="assets/"/>')).toBe('https://example.test/robots/arm/assets/link.stl');
  });

  test('assetdir stands in for meshdir, which takes precedence', async () => {
    expect(await meshUrl('<compiler assetdir="assets"/>')).toBe('https://example.test/robots/arm/assets/link.stl');
    expect(await meshUrl('<compiler assetdir="assets" meshdir="meshes"/>')).toBe('https://example.test/robots/arm/meshes/link.stl');
  });
});
