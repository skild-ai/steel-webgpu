// SPDX-License-Identifier: Apache-2.0
// Rebuild with node tools/impossible_passthrough.mjs. Both solids are generated from a
// three-lobed polar curve, with convex cells swept between adjacent cross-sections.
import { mkdirSync, writeFileSync } from 'node:fs';
import { SceneBuilder } from '../packages/steel-webgpu/src/builder.js';

const scene = new SceneBuilder();
const sectors = 24;
const pitch = 0.15;
const insertHeight = 0.072;
const sleeveHeight = 0.040;
const sleeveBase = 0.095;
const clearance = 0.0013;
const turn = (height) => (2 * Math.PI * height) / pitch;
const material = { mu: 0.08, gap: 0.00012, restitution: 0 };
const insertColor = [0.91, 0.26, 0.12];
const sleeveColor = [0.09, 0.5, 0.66];
const pose = (z, yaw = 0) => [0, 0, z, 0, 0, Math.sin(yaw / 2), Math.cos(yaw / 2)];

scene.addGroundPlane(material);
const insert = scene.addBody({ label: 'Insert', xform: pose(sleeveBase + sleeveHeight + 0.012, turn(sleeveHeight)) });

function part(body, height, layers, sleeve, color) {
  const vertices = [];
  const indices = [];
  const station = (j, k, outer) => {
    const a = (2 * Math.PI * k) / sectors;
    const z = (j * height) / layers;
    const profile = 0.016 + 0.004 * Math.cos(3 * a);
    const radius = sleeve ? (outer ? 0.027 : profile + clearance) : (outer ? profile : 0);
    return [radius * Math.cos(a + turn(z)), radius * Math.sin(a + turn(z)), z];
  };
  const layerSize = sleeve ? 2 * sectors : sectors + 1;
  const id = (j, k, outer) => j * layerSize + (outer ? k % sectors : sectors + (sleeve ? k % sectors : 0));
  const quad = (a, b, c, d) => indices.push(a, b, c, a, c, d);
  const xf = pose(sleeve ? sleeveBase : 0);

  for (let j = 0; j <= layers; j++) {
    for (let k = 0; k < sectors; k++) vertices.push(station(j, k, true));
    for (let k = 0; k < (sleeve ? sectors : 1); k++) vertices.push(station(j, k, false));
  }
  for (let k = 0; k < sectors; k++) {
    for (let j = 0; j < layers; j++) {
      const lower = [id(j, k, true), id(j, k + 1, true), id(j, k + 1, false), id(j, k, false)];
      const upper = lower.map((n) => n + layerSize);
      const corners = [...new Set([...lower, ...upper])];
      scene.addShapeConvexHull(body, { vertices: corners.map((n) => vertices[n]), xform: xf, color, ...material });
      quad(lower[0], lower[1], upper[1], upper[0]);
      if (sleeve) quad(lower[2], lower[3], upper[3], upper[2]);
    }
    if (sleeve) {
      quad(id(0, k, false), id(0, k + 1, false), id(0, k + 1, true), id(0, k, true));
      quad(id(layers, k, true), id(layers, k + 1, true), id(layers, k + 1, false), id(layers, k, false));
    } else {
      indices.push(id(0, k, false), id(0, k + 1, true), id(0, k, true));
      indices.push(id(layers, k, false), id(layers, k, true), id(layers, k + 1, true));
    }
  }
  scene.addVisualMesh(body, { vertices, indices, xform: xf, color });
}

part(insert, insertHeight, 16, false, insertColor);
part(-1, sleeveHeight, 9, true, sleeveColor);
const { json, bin } = scene.finalize({ solver: { substeps: 8, iterations: 12 } });
json.demo = 'impossible_passthrough';
json.mouse_drag = true;
json.info = {
  about: 'Gravity turns a three-lobed insert through a matching helical sleeve and drops it onto the floor.',
  camera: { eye: [0.166, -0.358, 0.23], target: [-0.044, -0.028, 0.11] },
};
for (const shape of json.shapes) {
  if (!shape.plane) {
    shape.visible = false;
    shape.object = shape.body === insert ? 'Insert' : 'Sleeve';
  }
}
for (const visual of json.visuals) visual.object = visual.body === insert ? 'Insert' : 'Sleeve';

const out = new URL('../assets/scenes/impossible_passthrough/', import.meta.url);
mkdirSync(out, { recursive: true });
writeFileSync(new URL('scene.bin', out), new Uint8Array(bin));
writeFileSync(new URL('scene.json', out), JSON.stringify(json));
