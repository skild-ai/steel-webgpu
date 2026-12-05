// SPDX-License-Identifier: Apache-2.0
// Rebuild with node tools/impossible_passthrough.mjs. Profile dimensions are in millimetres.
import { mkdirSync, writeFileSync } from 'node:fs';
import { SceneBuilder } from '../packages/steel-webgpu/src/builder.js';

const petals = 8;
const halfSector = Math.PI / petals;
const lead = 120;
const bulbClearance = 0.36,
  rootClearance = 0.72;
const root = 5.76,
  petalTip = 24;
const rim = 28,
  taper = 0.2332,
  tipHeight = 112,
  sleeveHeight = 86;
const gap = 12,
  sleeveFloor = 123;
const material = { mu: 0.035, gap: 0.00012, restitution: 0 };
const scene = new SceneBuilder({ fps: 60 });
const twist = (z) => (2 * Math.PI * z) / lead;
const pose = (z, yaw = 0) => [0, 0, z / 1000, 0, 0, Math.sin(yaw / 2), Math.cos(yaw / 2)];
scene.addGroundPlane({ ...material, mu: 0.65 });
const insert = scene.addBody({ label: 'Insert', xform: pose(sleeveFloor + sleeveHeight + gap, twist(sleeveHeight)) });

// Draw half of one flower petal in the base plane. The round bulb overhangs its narrow
// stem, so a ray from the axis can meet the same petal more than once.
const curves = [
  [
    [root * Math.cos(halfSector), root * Math.sin(halfSector)],
    [5.93, 0.9],
    [10.1, 1.5],
    [13.1, 2.3],
  ],
  [
    [13.1, 2.3],
    [15.4, 2.95],
    [16.7, 4.85],
    [19.15, 4.85],
  ],
  [
    [19.15, 4.85],
    [21.88, 4.85],
    [petalTip, 2.7],
    [petalTip, 0],
  ],
];
function flowerProfile(sleeve) {
  const profile = [];
  for (const [p, q, s, e] of curves) {
    for (let i = profile.length ? 1 : 0; i <= 80; i++) {
      const t = i / 80,
        u = 1 - t;
      let [x, y] = p.map((v, k) => u ** 3 * v + 3 * u * u * t * q[k] + 3 * u * t * t * s[k] + t ** 3 * e[k]);
      if (sleeve) {
        // Offset the mating contour along its outward normal. Allow additional clearance
        // in the tight bend at the root so the two printed profiles can turn freely.
        const [dx, dy] = p.map((v, k) => u * u * (q[k] - v) + 2 * u * t * (s[k] - q[k]) + t * t * (e[k] - s[k]));
        const clearance = bulbClearance + (rootClearance - bulbClearance) * Math.exp(-((Math.hypot(x, y) - root) ** 2) / 5);
        x -= (clearance * dy) / Math.hypot(dx, dy);
        y += (clearance * dx) / Math.hypot(dx, dy);
      }
      profile.push([Math.hypot(x, y), Math.atan2(y, x)]);
    }
  }
  // Snap the symmetry endpoints so adjacent sectors share their seam exactly.
  // Trim the rounded offset at the bisector shared by adjacent petals.
  if (sleeve) {
    const first = profile.findIndex(([, a], i) => i > 0 && a < halfSector);
    const [r0, a0] = profile[first - 1],
      [r1, a1] = profile[first];
    profile.splice(0, first, [r0 + ((r1 - r0) * (halfSector - a0)) / (a1 - a0), halfSector]);
  } else {
    profile[0] = [root, halfSector];
  }
  profile[profile.length - 1] = [petalTip + (sleeve ? bulbClearance : 0), 0];
  return profile;
}
function halfWidth(profile, r) {
  if (r <= profile[0][0]) return halfSector;
  if (r >= profile[profile.length - 1][0]) return 0;
  let low = 0,
    high = profile.length - 1;
  while (high - low > 1) {
    const mid = (low + high) >> 1;
    if (profile[mid][0] < r) low = mid;
    else high = mid;
  }
  const [a, x] = profile[low],
    [b, y] = profile[high];
  return x + ((y - x) * (r - a)) / (b - a);
}

function makePart(body, sleeve, color) {
  // Give the female opening clearance at the roots, flanks, and ends of the bulbs.
  const profile = flowerProfile(sleeve);
  const outerPetal = profile.at(-1)[0];
  const first = sleeve ? profile[0][0] : 0,
    last = sleeve ? rim : petalTip;
  const height = sleeve ? sleeveHeight : tipHeight;
  const base = sleeve ? sleeveFloor : 0;
  const noseHeight = 1.4;
  function radiusAt(z) {
    const u = sleeve ? 0 : Math.max(0, 1 - (height - z) / noseHeight);
    return Math.min(last, rim - taper * z - 1.38 * (1 - Math.sqrt(Math.max(0, 1 - u * u))));
  }
  function width(r, z) {
    const petalWidth = halfWidth(profile, r);
    let w = sleeve ? halfSector - petalWidth : petalWidth;
    // Ease the free ends of the eight sleeve fingers into rounded tips.
    if (sleeve) {
      const u = Math.max(0, 1 - (height - z) / 0.65);
      w *= Math.sqrt(Math.max(0, 1 - u * u));
    }
    // Round the lips where a flute emerges through the cone's outer surface.
    const fillet = sleeve ? 0.4 : 0.6,
      d = Math.max(0, rim - taper * z - r);
    if (r > 0 && d < fillet) {
      const inset = fillet - Math.sqrt(d * (2 * fillet - d));
      w -= (Math.min(1, r * w, r * (halfSector - w)) * inset) / r;
    }
    return w;
  }
  function point(k, r, z, a) {
    const angle = (2 * k + Number(sleeve)) * halfSector + twist(z) + a;
    return [(r * Math.cos(angle)) / 1000, (r * Math.sin(angle)) / 1000, z / 1000];
  }

  const vertices = [],
    indices = [],
    vertexIds = new Map();
  function face(points) {
    const ids = points.map((p) => {
      const key = p.map((v) => Math.round(v * 1e9)).join(',');
      if (!vertexIds.has(key)) {
        vertexIds.set(key, vertices.length);
        vertices.push(p);
      }
      return vertexIds.get(key);
    });
    for (let i = 1; i + 1 < ids.length; i++) {
      if (ids[0] !== ids[i] && ids[i] !== ids[i + 1] && ids[0] !== ids[i + 1]) indices.push(ids[0], ids[i], ids[i + 1]);
    }
  }
  const radii = [...new Set([first, ...profile.filter((_, i) => i % 4 === 0).map(([r]) => r), outerPetal, last])].sort((a, b) => a - b);
  const fractions = Array.from({ length: 9 }, (_, i) => i / 4 - 1);
  const levels = Array.from({ length: 65 }, (_, i) => (height * i) / 64);
  const shoulder = (rim - last) / taper;
  if (shoulder > 0 && shoulder < height) levels.push(shoulder);
  if (sleeve) levels.push((rim - outerPetal) / taper);
  const roundHeight = sleeve ? 0.65 : noseHeight;
  for (let i = 1; i <= 8; i++) levels.push(height - roundHeight * (i / 8) ** 2);
  levels.sort((a, b) => a - b);
  for (let k = 0; k < petals; k++) {
    for (let j = 0; j + 1 < levels.length; j++) {
      const z = levels[j],
        h = levels[j + 1];
      function surface(r, z, f) {
        const capped = Math.min(r, radiusAt(z));
        return point(k, capped, z, f * width(capped, z));
      }
      for (let i = 1; i < radii.length; i++) {
        const a = radii[i - 1],
          b = radii[i];
        if (a >= radiusAt(z)) break;
        if ((sleeve && a < outerPetal) || (!sleeve && b > root)) {
          face([surface(a, z, -1), surface(b, z, -1), surface(b, h, -1), surface(a, h, -1)]);
          face([surface(a, h, 1), surface(b, h, 1), surface(b, z, 1), surface(a, z, 1)]);
        }
        if (j === 0 || j + 2 === levels.length) {
          for (let n = 1; n < fractions.length; n++) {
            const f = fractions[n - 1],
              g = fractions[n];
            if (j === 0) face([surface(a, z, g), surface(b, z, g), surface(b, z, f), surface(a, z, f)]);
            if (j + 2 === levels.length) face([surface(a, h, f), surface(b, h, f), surface(b, h, g), surface(a, h, g)]);
          }
        }
      }
      for (let n = 1; n < fractions.length; n++) {
        const f = fractions[n - 1],
          g = fractions[n];
        face([surface(last, z, f), surface(last, z, g), surface(last, h, g), surface(last, h, f)]);
      }
    }
  }
  scene.addVisualMesh(body, { vertices, indices, xform: pose(base), color });

  // Short convex sweeps follow the undercut neck and bulb independently. Recess the
  // sliding flanks slightly to allow for chord error on the helices at a 60 Hz timestep.
  function hull(points) {
    // Leave radial clearance for the faceted bulb tips as the insert turns under load.
    if (!sleeve) points = points.map(([x, y, z]) => [x * 0.95, y * 0.95, z]);
    const center = [0, 1, 2].map((axis) => points.reduce((s, p) => s + p[axis], 0) / points.length);
    scene.addShapeConvexHull(body, {
      vertices: points.map((p) => p.map((v, i) => v - center[i])),
      xform: [center[0], center[1], center[2] + base / 1000, 0, 0, 0, 1],
      color,
      ...material,
    });
  }
  const bands = sleeve ? [first, 13, 20, outerPetal, last] : [root * 0.92, 13, 19.5, last];
  for (let k = 0; k < petals; k++) {
    for (let i = 1; i < bands.length; i++) {
      const a = bands[i - 1],
        b = bands[i];
      const top = Math.min(height, (rim - a) / taper);
      const layers = Math.ceil(top / 4.4);
      for (let j = 0; j < layers; j++) {
        const pts = [];
        for (const z of [(top * j) / layers, (top * (j + 1)) / layers]) {
          const end = Math.max(a, Math.min(radiusAt(z), b));
          for (const r of [a, (a + end) / 2, end]) {
            const flankInset = 1.6; // millimetres, measured along the arc
            const w = Math.max(0, width(r, z) - flankInset / r);
            for (const angle of [-w, 0, w]) pts.push(point(k, r, z, angle));
          }
        }
        hull(pts);
      }
    }
  }
  if (!sleeve) {
    const rings = [0, (rim - root) / taper, height - noseHeight, height - 0.3, height].flatMap((z) =>
      Array.from({ length: 24 }, (_, i) => {
        const r = Math.min(root, radiusAt(z));
        return point(0, r, z, (i * 2 * Math.PI) / 24 - twist(z));
      }),
    );
    hull(rings);
  }
}
makePart(insert, false, [0.94, 0.28, 0.1]);
makePart(-1, true, [0.06, 0.47, 0.66]);
const { json, bin } = scene.finalize({ solver: { substeps: 1, iterations: 20, nesterov_momentum: false } });
json.demo = 'impossible_passthrough';
json.mouse_drag = true;
json.info = {
  about: 'Gravity turns a flower-shaped helical insert through a matching tapered sleeve.',
  camera: { eye: [0.274, -0.505, 0.3], target: [-0.063, -0.032, 0.164] },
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
