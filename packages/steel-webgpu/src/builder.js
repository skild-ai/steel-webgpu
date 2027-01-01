// Build a scene in JavaScript, the way Newton's ModelBuilder does, without a Newton export.
// finalize() returns the same object as loadScene(), ready for new Sim(device, scene).
//
//   const b = new SceneBuilder();
//   b.addGroundPlane();
//   const box = b.addBody({ xform: [0, 0, 1, 0, 0, 0, 1] });
//   b.addShapeBox(box, { hx: 0.1, hy: 0.1, hz: 0.1 });
//   const sim = new Sim(device, b.finalize());
//
// Transforms are [px, py, pz, qx, qy, qz, qw]. Joints follow Newton: the child's pose comes from the
// parent's, parentXform, the joint coordinate and childXform; a body without a parent joint is free.

const JT = { PRISMATIC: 0, REVOLUTE: 1, BALL: 2, FIXED: 3, FREE: 4, DISTANCE: 5, D6: 6, CABLE: 7 };
const GT = { NONE: 0, PLANE: 1, HFIELD: 2, SPHERE: 3, CAPSULE: 4, ELLIPSOID: 5, CYLINDER: 6, BOX: 7, MESH: 8, CONE: 9, CONVEX_MESH: 10, GAUSSIAN: 11 };
const UNLIMITED = 1e10;
const IDENTITY = [0, 0, 0, 0, 0, 0, 1];

// Newton's ShapeConfig defaults; gap is ModelBuilder.rigid_gap.
const SHAPE_DEFAULTS = { density: 1000, mu: 1.0, restitution: 0, muTorsional: 0.005, muRolling: 0.0001, condim: 3, gap: 0.1,
  ke: 2.5e3, kd: 100, collisionGroup: 1, world: -1, color: [0.7, 0.7, 0.7] };
// Newton's JointDofConfig defaults.
const DOF_DEFAULTS = { limitLower: -UNLIMITED, limitUpper: UNLIMITED, targetPos: 0, targetVel: 0, targetKe: 0, targetKd: 0,
  damping: 0, armature: 0, effortLimit: 1e6, velocityLimit: 1e6, friction: 0, springStiffness: 0, springRef: 0 };

// --- small rigid-transform math -------------------------------------------------------------
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const scale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const norm = (a) => Math.hypot(a[0], a[1], a[2]);
function qmul(a, b) {
  return [a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]];
}
const qconj = (q) => [-q[0], -q[1], -q[2], q[3]];
function qrot(q, v) {
  const u = [q[0], q[1], q[2]];
  const t = scale(cross(u, v), 2);
  return add(add(v, scale(t, q[3])), cross(u, t));
}
function qaxis(axis, angle) {
  const n = norm(axis), s = Math.sin(angle / 2) / n;
  return [axis[0] * s, axis[1] * s, axis[2] * s, Math.cos(angle / 2)];
}
export const tmul = (a, b) => [...add(a.slice(0, 3), qrot(a.slice(3), b.slice(0, 3))), ...qmul(a.slice(3), b.slice(3))];
export function tinv(t) {
  const qi = qconj(t.slice(3));
  return [...scale(qrot(qi, t.slice(0, 3)), -1), ...qi];
}
function qmat(q) {
  const [x, y, z, w] = q;
  return [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
    2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
    2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)];
}
function matToQuat(m) {
  const [a, b, c, d, e, f, g, h, i] = m;
  const tr = a + e + i;
  let q;
  if (tr > 0) { const s = Math.sqrt(tr + 1) * 2; q = [(h - f) / s, (c - g) / s, (d - b) / s, 0.25 * s]; }
  else if (a > e && a > i) { const s = Math.sqrt(1 + a - e - i) * 2; q = [0.25 * s, (b + d) / s, (c + g) / s, (h - f) / s]; }
  else if (e > i) { const s = Math.sqrt(1 + e - a - i) * 2; q = [(b + d) / s, 0.25 * s, (f + h) / s, (c - g) / s]; }
  else { const s = Math.sqrt(1 + i - a - e) * 2; q = [(c + g) / s, (f + h) / s, 0.25 * s, (d - b) / s]; }
  const n = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
  return [q[0] / n, q[1] / n, q[2] / n, q[3] / n];
}

// --- principal inertia diagonalization -------------------------------------------------------
// Principal axes of a symmetric 3x3 inertia tensor: I = R diag(moments) R^T, with R a proper
// rotation (det +1) whose columns are the principal axes in the original frame.
const PERMS3 = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
function principalAxes(m) {
  if (m[1] === 0 && m[2] === 0 && m[3] === 0 && m[5] === 0 && m[6] === 0 && m[7] === 0) {
    return { moments: [m[0], m[4], m[8]], rotation: [1, 0, 0, 0, 1, 0, 0, 0, 1], quat: [0, 0, 0, 1], isIdentity: true };
  }
  const a = [
    [m[0], 0.5 * (m[1] + m[3]), 0.5 * (m[2] + m[6])],
    [0.5 * (m[1] + m[3]), m[4], 0.5 * (m[5] + m[7])],
    [0.5 * (m[2] + m[6]), 0.5 * (m[5] + m[7]), m[8]],
  ];
  const v = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  // Cyclic Jacobi rotations; 3x3 converges quadratically in a handful of sweeps.
  const pairs = [[0, 1], [0, 2], [1, 2]];
  for (let sweep = 0; sweep < 64; sweep++) {
    const off = a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2];
    const scl = a[0][0] * a[0][0] + a[1][1] * a[1][1] + a[2][2] * a[2][2];
    if (off <= 1e-30 * Math.max(scl, 1e-300)) break;
    for (const [p, q] of pairs) {
      if (a[p][q] === 0) continue;
      const theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
      const t = (theta >= 0 ? 1 : -1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
      const c = 1 / Math.sqrt(t * t + 1);
      const s = t * c;
      for (let k = 0; k < 3; k++) {
        const akp = a[k][p], akq = a[k][q];
        a[k][p] = c * akp - s * akq;
        a[k][q] = s * akp + c * akq;
      }
      for (let k = 0; k < 3; k++) {
        const apk = a[p][k], aqk = a[q][k];
        a[p][k] = c * apk - s * aqk;
        a[q][k] = s * apk + c * aqk;
      }
      for (let k = 0; k < 3; k++) {
        const vkp = v[k][p], vkq = v[k][q];
        v[k][p] = c * vkp - s * vkq;
        v[k][q] = s * vkp + c * vkq;
      }
    }
  }
  let cols = [0, 1, 2].map((c) => [v[0][c], v[1][c], v[2][c]]);
  let vals = [a[0][0], a[1][1], a[2][2]];
  // Keep each axis as close as possible to the original basis vector of the same index.
  let order = [0, 1, 2], bestScore = -Infinity;
  for (const perm of PERMS3) {
    const score = Math.abs(cols[perm[0]][0]) + Math.abs(cols[perm[1]][1]) + Math.abs(cols[perm[2]][2]);
    if (score > bestScore) { bestScore = score; order = perm; }
  }
  cols = order.map((k) => cols[k]);
  vals = order.map((k) => vals[k]);
  for (let i = 0; i < 3; i++) if (cols[i][i] < 0) cols[i] = [-cols[i][0], -cols[i][1], -cols[i][2]];
  const det = dot(cols[0], cross(cols[1], cols[2]));
  if (det < 0) cols[2] = [-cols[2][0], -cols[2][1], -cols[2][2]];
  const rotation = [cols[0][0], cols[1][0], cols[2][0], cols[0][1], cols[1][1], cols[2][1], cols[0][2], cols[1][2], cols[2][2]];
  return { moments: vals, rotation, quat: matToQuat(rotation), isIdentity: false };
}

function reconstructSym3(R, d) {
  const out = new Array(9).fill(0);
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) {
    out[r * 3 + c] = R[r * 3] * d[0] * R[c * 3] + R[r * 3 + 1] * d[1] * R[c * 3 + 1] + R[r * 3 + 2] * d[2] * R[c * 3 + 2];
  }
  return out;
}

// Compute principal-axis diagonalization and inverse mass properties for runtime mass/inertia edits
// (e.g. Sim.setBodyMassProperties). Accepts a 3-element diagonal or 9-element row-major 3x3 tensor.
export function computePrincipalInertia(mass, com = [0, 0, 0], inertia3x3 = [0, 0, 0, 0, 0, 0, 0, 0, 0]) {
  if (typeof mass !== 'number' || !Number.isFinite(mass) || mass < 0) throw new Error(`invalid mass: ${mass}`);
  if (!com || com.length !== 3 || !Number.isFinite(com[0]) || !Number.isFinite(com[1]) || !Number.isFinite(com[2])) {
    throw new Error('com must be a finite 3-element vector');
  }
  let I;
  if (inertia3x3.length === 3) {
    I = [inertia3x3[0], 0, 0, 0, inertia3x3[1], 0, 0, 0, inertia3x3[2]];
  } else if (inertia3x3.length === 9) {
    const m = inertia3x3;
    I = [m[0], 0.5 * (m[1] + m[3]), 0.5 * (m[2] + m[6]),
      0.5 * (m[1] + m[3]), m[4], 0.5 * (m[5] + m[7]),
      0.5 * (m[2] + m[6]), 0.5 * (m[5] + m[7]), m[8]];
  } else {
    throw new Error(`inertia3x3 must have 3 or 9 elements, got ${inertia3x3.length}`);
  }
  for (let k = 0; k < 9; k++) if (!Number.isFinite(I[k])) throw new Error('inertia3x3 contains non-finite values');
  const { moments, rotation, quat, isIdentity } = principalAxes(I);
  const invMass = mass > 0 ? 1 / mass : 0;
  const invPrincipalInertia = moments.map((v) => (v > 0 ? 1 / v : 0));
  const invInertia = isIdentity
    ? [invPrincipalInertia[0], 0, 0, 0, invPrincipalInertia[1], 0, 0, 0, invPrincipalInertia[2]]
    : reconstructSym3(rotation, invPrincipalInertia);
  return {
    mass,
    invMass,
    com: [com[0], com[1], com[2]],
    inertia: I,
    invInertia,
    principalInertia: moments,
    invPrincipalInertia,
    principalAxes: rotation,
    principalQuat: quat,
    isIdentity,
  };
}

// --- convex hulls ------------------------------------------------------------------------------
// Convex hull of a point cloud: vertices and outward polygon faces (coplanar triangles merged,
// vertices counter-clockwise about the normal, plane n . x = d), the layout the solver expects.
export function convexHull(points) {
  const seen = new Map();
  for (const p of points) { const k = `${p[0]},${p[1]},${p[2]}`; if (!seen.has(k)) seen.set(k, [p[0], p[1], p[2]]); }
  const P = [...seen.values()];
  if (P.length < 4) throw new Error('a convex hull needs at least 4 distinct points');
  let lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (const p of P) { lo = lo.map((v, k) => Math.min(v, p[k])); hi = hi.map((v, k) => Math.max(v, p[k])); }
  const eps = 1e-7 * Math.max(norm(sub(hi, lo)), 1e-12);
  // Initial tetrahedron from extreme points.
  let i0 = 0;
  for (let i = 1; i < P.length; i++) if (P[i][0] < P[i0][0]) i0 = i;
  const far = (f) => { let best = -1, bd = -1; P.forEach((p, i) => { const d = f(p); if (d > bd) { bd = d; best = i; } }); return [best, bd]; };
  const [i1] = far((p) => norm(sub(p, P[i0])));
  const e = sub(P[i1], P[i0]);
  const [i2, d2] = far((p) => norm(cross(e, sub(p, P[i0]))) / norm(e));
  if (d2 <= eps) throw new Error('convex hull points are collinear');
  const n0 = cross(e, sub(P[i2], P[i0]));
  const [i3, d3] = far((p) => Math.abs(dot(n0, sub(p, P[i0]))) / norm(n0));
  if (d3 <= eps) throw new Error('convex hull points are coplanar');
  const center = scale(add(add(P[i0], P[i1]), add(P[i2], P[i3])), 0.25);
  const face = (a, b, c) => {
    let n = cross(sub(P[b], P[a]), sub(P[c], P[a]));
    n = scale(n, 1 / norm(n));
    return { v: [a, b, c], n, d: dot(n, P[a]) };
  };
  const oriented = (a, b, c) => { const f = face(a, b, c); return dot(f.n, center) - f.d > 0 ? face(a, c, b) : f; };
  // Quickhull: each point waits on the face it is farthest outside; a face's farthest point grows the
  // hull through the connected set of faces it sees.
  const K = 1048576;
  const edges = new Map();  // directed edge a*K+b -> face
  const make = (a, b, c) => {
    const f = face(a, b, c);
    f.alive = true; f.out = [];
    for (let k = 0; k < 3; k++) edges.set(f.v[k] * K + f.v[(k + 1) % 3], f);
    return f;
  };
  let faces = [oriented(i0, i1, i2), oriented(i0, i1, i3), oriented(i0, i2, i3), oriented(i1, i2, i3)].map((f) => make(...f.v));
  const assign = (pts, cands) => {
    for (const i of pts) {
      let best = null, bd = eps;
      for (const f of cands) { const d = dot(f.n, P[i]) - f.d; if (d > bd) { bd = d; best = f; } }
      if (best) best.out.push(i);
    }
  };
  assign([...P.keys()].filter((i) => i !== i0 && i !== i1 && i !== i2 && i !== i3), faces);
  for (let guard = 0; guard < 4 * P.length + 16; guard++) {
    const f0 = faces.find((f) => f.alive && f.out.length);
    if (!f0) break;
    let p = f0.out[0], pd = -Infinity;
    for (const i of f0.out) { const d = dot(f0.n, P[i]) - f0.d; if (d > pd) { pd = d; p = i; } }
    f0.vis = true;
    const visible = [f0], seen = new Set([f0]);
    const horizon = [];
    for (let k = 0; k < visible.length; k++) {
      const f = visible[k];
      for (let e = 0; e < 3; e++) {
        const a = f.v[e], b = f.v[(e + 1) % 3];
        const nb = edges.get(b * K + a);
        if (!nb || seen.has(nb)) { if (nb && !nb.vis) horizon.push([a, b]); continue; }
        if (dot(nb.n, P[p]) - nb.d > eps) { nb.vis = true; seen.add(nb); visible.push(nb); } else horizon.push([a, b]);
      }
    }
    const orphans = [];
    for (const f of visible) {
      f.alive = false;
      for (let k = 0; k < 3; k++) { const key = f.v[k] * K + f.v[(k + 1) % 3]; if (edges.get(key) === f) edges.delete(key); }
      for (const i of f.out) if (i !== p) orphans.push(i);
    }
    const fresh = horizon.filter(([a, b]) => !edges.has(a * K + b)).map(([a, b]) => make(a, b, p));
    assign(orphans, fresh);
    faces = faces.filter((f) => f.alive).concat(fresh);
  }
  // Merge connected coplanar triangles into polygons (flood fill across shared edges).
  const planes = [];
  for (const f of faces) {
    if (f.group) continue;
    const p = { n: f.n, d: f.d, ids: new Set() };
    f.group = p;
    const stack = [f];
    while (stack.length) {
      const g = stack.pop();
      g.v.forEach((v) => p.ids.add(v));
      for (let k = 0; k < 3; k++) {
        const nb = edges.get(g.v[(k + 1) % 3] * K + g.v[k]);
        if (nb && !nb.group && dot(nb.n, p.n) > 0 && nb.v.every((v) => Math.abs(dot(p.n, P[v]) - p.d) <= 10 * eps)) { nb.group = p; stack.push(nb); }
      }
    }
    planes.push(p);
  }
  // Each face's boundary: the 2D convex hull of its points (interior and collinear points dropped),
  // counter-clockwise about the normal.
  const loops = planes.map((p) => {
    const ids = [...p.ids];
    const c = scale(ids.reduce((s, i) => add(s, P[i]), [0, 0, 0]), 1 / ids.length);
    const ref = Math.abs(p.n[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
    let u = cross(p.n, ref); u = scale(u, 1 / norm(u));
    const w = cross(p.n, u);
    const pts = ids.map((i) => ({ i, x: dot(sub(P[i], c), u), y: dot(sub(P[i], c), w) })).sort((a, b) => a.x - b.x || a.y - b.y);
    const turn = (o, a, b) => (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
    const half = (list) => {
      const h = [];
      for (const q of list) { while (h.length >= 2 && turn(h[h.length - 2], h[h.length - 1], q) <= eps * eps) h.pop(); h.push(q); }
      h.pop();
      return h;
    };
    const hullIds = [...half(pts), ...half([...pts].reverse())].map((q) => q.i);
    // Place the face plane on its outermost vertex so every vertex lies on or behind it.
    const d = hullIds.reduce((mx, i) => Math.max(mx, dot(p.n, P[i])), -Infinity);
    return { n: p.n, d, ids: hullIds };
  }).filter((l) => l.ids.length >= 3);
  const used = [...new Set(loops.flatMap((l) => l.ids))].sort((a, b) => a - b);
  const remap = new Map(used.map((v, i) => [v, i]));
  const verts = used.map((v) => P[v]);
  const out = loops.map((l) => ({ n: l.n, d: l.d, v: l.ids.map((v) => remap.get(v)) }));
  return { verts, faces: out };
}

// Hull sample points of the analytic shapes (the Newton exporter's).
function shapePoints(type, s) {
  const pts = [];
  if (type === GT.BOX) {
    for (const x of [-1, 1]) for (const y of [-1, 1]) for (const z of [-1, 1]) pts.push([x * s[0], y * s[1], z * s[2]]);
  } else if (type === GT.CYLINDER) {
    for (const z of [-s[1], s[1]]) for (let i = 0; i < 24; i++) { const a = (i * 2 * Math.PI) / 24; pts.push([s[0] * Math.cos(a), s[0] * Math.sin(a), z]); }
  } else if (type === GT.CAPSULE) {
    for (const [z0, sg] of [[s[1], 1], [-s[1], -1]]) {
      for (let e = 0; e < 4; e++) {
        const el = (e * Math.PI) / 6;
        for (let k = 0; k < 12; k++) { const az = (k * 2 * Math.PI) / 12; pts.push([s[0] * Math.cos(el) * Math.cos(az), s[0] * Math.cos(el) * Math.sin(az), z0 + sg * s[0] * Math.sin(el)]); }
      }
    }
  } else if (type === GT.SPHERE) {
    for (let e = 0; e < 7; e++) {
      const el = -Math.PI / 2 + (e * Math.PI) / 6;
      for (let k = 0; k < 12; k++) { const az = (k * 2 * Math.PI) / 12; pts.push([s[0] * Math.cos(el) * Math.cos(az), s[0] * Math.cos(el) * Math.sin(az), s[0] * Math.sin(el)]); }
    }
  }
  return pts.map((p) => p.map((v) => Math.round(v * 1e9) / 1e9));
}

// Preserve complete authored indexed convex faces; return null if missing or incomplete.
function authoredHull(pts, { faces, facePlanes, faceStart, faceVertices }) {
  const nv = pts.length;
  if (nv < 4) return null;
  if (Array.isArray(faces) && faces.length >= 4) {
    const out = [];
    for (const f of faces) {
      if (!f || !Array.isArray(f.v) || f.v.length < 3) return null;
      for (const idx of f.v) if (!Number.isInteger(idx) || idx < 0 || idx >= nv) return null;
      let n = f.n;
      if (!n || n.length !== 3) {
        const a = pts[f.v[0]], b = pts[f.v[1]], c = pts[f.v[2]];
        const cr = cross(sub(b, a), sub(c, a));
        const ln = norm(cr);
        if (ln <= 1e-12) return null;
        n = scale(cr, 1 / ln);
      }
      const d = typeof f.d === 'number' && Number.isFinite(f.d) ? f.d : f.v.reduce((mx, i) => Math.max(mx, dot(n, pts[i])), -Infinity);
      out.push({ n: [n[0], n[1], n[2]], d, v: [...f.v] });
    }
    return { verts: pts.map((p) => [p[0], p[1], p[2]]), faces: out };
  }
  if (faceStart && faceVertices && facePlanes) {
    const nf = faceStart.length - 1;
    if (nf < 4 || faceStart[0] !== 0 || faceStart[nf] !== faceVertices.length || facePlanes.length !== nf * 4) return null;
    const out = [];
    for (let f = 0; f < nf; f++) {
      const s0 = faceStart[f], s1 = faceStart[f + 1];
      if (s1 - s0 < 3) return null;
      const v = [];
      for (let k = s0; k < s1; k++) {
        const idx = faceVertices[k];
        if (idx < 0 || idx >= nv) return null;
        v.push(idx);
      }
      const n = [facePlanes[f * 4], facePlanes[f * 4 + 1], facePlanes[f * 4 + 2]];
      const d = facePlanes[f * 4 + 3];
      out.push({ n, d, v });
    }
    return { verts: pts.map((p) => [p[0], p[1], p[2]]), faces: out };
  }
  return null;
}

// Mass, center of mass and inertia about it (shape frame) of a solid shape of unit density.
function massProps(type, s, hull, mesh) {
  const diag = (m, a, b, c) => ({ m, c: [0, 0, 0], I: [a, 0, 0, 0, b, 0, 0, 0, c] });
  if (type === GT.BOX) {
    const m = 8 * s[0] * s[1] * s[2];
    return diag(m, (m / 3) * (s[1] ** 2 + s[2] ** 2), (m / 3) * (s[0] ** 2 + s[2] ** 2), (m / 3) * (s[0] ** 2 + s[1] ** 2));
  }
  if (type === GT.SPHERE) { const m = (4 / 3) * Math.PI * s[0] ** 3; const i = 0.4 * m * s[0] ** 2; return diag(m, i, i, i); }
  if (type === GT.CYLINDER) {
    const m = Math.PI * s[0] ** 2 * 2 * s[1];
    const t = m * (3 * s[0] ** 2 + 4 * s[1] ** 2) / 12;
    return diag(m, t, t, 0.5 * m * s[0] ** 2);
  }
  if (type === GT.CAPSULE) {
    const r = s[0], L = 2 * s[1];
    const mc = Math.PI * r * r * L, ms = (4 / 3) * Math.PI * r ** 3;
    const t = mc * (L * L / 12 + r * r / 4) + ms * (0.4 * r * r + L * L / 4 + 3 * L * r / 8);
    return diag(mc + ms, t, t, 0.5 * mc * r * r + 0.4 * ms * r * r);
  }
  if (type === GT.MESH && mesh && !hull) {
    const v = mesh.vertices, idx = mesh.indices;
    const nv = v.length / 3;
    if (nv < 4 || idx.length < 12) return diag(0, 0, 0, 0);
    const o = [0, 0, 0];
    for (let i = 0; i < nv; i++) { o[0] += v[i * 3]; o[1] += v[i * 3 + 1]; o[2] += v[i * 3 + 2]; }
    o[0] /= nv; o[1] /= nv; o[2] /= nv;
    let m = 0, c = [0, 0, 0];
    const C = new Array(9).fill(0);
    const pt = (k) => [v[k * 3] - o[0], v[k * 3 + 1] - o[1], v[k * 3 + 2] - o[2]];
    for (let t = 0; t + 2 < idx.length; t += 3) {
      const a = pt(idx[t]), b = pt(idx[t + 1]), d = pt(idx[t + 2]);
      const vol = dot(a, cross(b, d)) / 6;
      m += vol;
      c = add(c, scale(add(add(a, b), d), vol / 4));
      for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
        C[i * 3 + j] += (vol / 20) * (2 * (a[i] * a[j] + b[i] * b[j] + d[i] * d[j]) + a[i] * b[j] + a[j] * b[i] + a[i] * d[j] + a[j] * d[i] + b[i] * d[j] + b[j] * d[i]);
      }
    }
    if (Math.abs(m) <= 1e-15) return diag(0, 0, 0, 0);
    const sg = m < 0 ? -1 : 1;
    m *= sg;
    c = scale(c, sg / m);
    for (let k = 0; k < 9; k++) C[k] *= sg;
    const tr = C[0] + C[4] + C[8];
    const I = [0, 1, 2].flatMap((i) => [0, 1, 2].map((j) => (i === j ? tr : 0) - C[i * 3 + j]));
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) I[i * 3 + j] -= m * ((i === j ? dot(c, c) : 0) - c[i] * c[j]);
    return { m, c: add(c, o), I };
  }
  if (!hull) return diag(0, 0, 0, 0);
  // Convex hull: tetrahedra from an interior point over each face fan.
  const o = scale(hull.verts.reduce((a, v) => add(a, v), [0, 0, 0]), 1 / hull.verts.length);
  let m = 0, c = [0, 0, 0];
  const C = new Array(9).fill(0);  // second moment about o
  for (const f of hull.faces) {
    for (let k = 1; k + 1 < f.v.length; k++) {
      const a = sub(hull.verts[f.v[0]], o), b = sub(hull.verts[f.v[k]], o), d = sub(hull.verts[f.v[k + 1]], o);
      const vol = dot(a, cross(b, d)) / 6;
      m += vol;
      c = add(c, scale(add(add(a, b), d), vol / 4));
      for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
        C[i * 3 + j] += (vol / 20) * (2 * (a[i] * a[j] + b[i] * b[j] + d[i] * d[j]) + a[i] * b[j] + a[j] * b[i] + a[i] * d[j] + a[j] * d[i] + b[i] * d[j] + b[j] * d[i]);
      }
    }
  }
  c = scale(c, 1 / m);
  const tr = C[0] + C[4] + C[8];
  const I = [0, 1, 2].flatMap((i) => [0, 1, 2].map((j) => (i === j ? tr : 0) - C[i * 3 + j]));
  // Shift from o to the COM.
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) I[i * 3 + j] -= m * ((i === j ? dot(c, c) : 0) - c[i] * c[j]);
  return { m, c: add(c, o), I };
}

// The transform a joint's coordinates `q` give between its parent and child frames. The first `linear` axes slide.
export function jointTransform(type, axes, linear, q) {
  if (type === JT.REVOLUTE) return [0, 0, 0, ...qaxis(axes[0], q[0])];
  if (type === JT.PRISMATIC) return [...scale(axes[0], q[0] / norm(axes[0])), 0, 0, 0, 1];
  if (type === JT.BALL) return [0, 0, 0, ...q];
  if (type === JT.DISTANCE || type === JT.FREE) return [...q];
  if (type !== JT.D6) return IDENTITY;
  // Newton: translations along the linear axes, then rotations q2 q1 q0 about axes carried
  // through the rotations before them.
  let p = [0, 0, 0], r = [0, 0, 0, 1];
  for (let a = 0; a < linear; a++) p = add(p, scale(axes[a], q[a]));
  for (let a = linear; a < axes.length; a++) {
    const ax = qrot(r, scale(axes[a], 1 / norm(axes[a])));
    r = qmul(qaxis(ax, q[a]), r);
  }
  return [...p, ...r];
}

// --- builder ---------------------------------------------------------------------------------
export class SceneBuilder {
  constructor({ gravity = [0, 0, -9.81], fps = 60, boundMass = 0, boundInertia = 0 } = {}) {
    this.gravity = gravity;
    this.fps = fps;
    this.boundMass = boundMass;
    this.boundInertia = boundInertia;
    this.bodies = [];
    this.shapes = [];
    this.joints = [];
    this.cables = [];
    this.actuators = [];
    this.filters = [];
    this.visuals = [];
  }

  // Lower bounds on body mass and principal inertia moments (MuJoCo compiler boundmass/boundinertia).
  setMassBounds(boundMass = 0, boundInertia = 0) {
    if (boundMass < 0 || !Number.isFinite(boundMass)) throw new Error(`boundMass must be non-negative: ${boundMass}`);
    if (boundInertia < 0 || !Number.isFinite(boundInertia)) throw new Error(`boundInertia must be non-negative: ${boundInertia}`);
    this.boundMass = boundMass;
    this.boundInertia = boundInertia;
  }

  // A rigid body. mass/com/inertia (3x3 row-major, about the COM) override the shapes' densities.
  // A body that never becomes a joint child is free and starts at xform with twist [v, w].
  addBody({ xform = IDENTITY, mass, com, inertia, label, kinematic = false, gravity = true, twist = [0, 0, 0, 0, 0, 0] } = {}) {
    this.bodies.push({ xform: [...xform], mass, com, inertia, label: label ?? `body_${this.bodies.length}`, kinematic, gravity, twist });
    return this.bodies.length - 1;
  }

  // Set a body's mass, COM (body frame) and inertia about it (3x3 row-major, body frame).
  setBodyInertia(body, { mass, com, inertia }) { Object.assign(this.bodies[body], { mass, com, inertia }); }

  addShape(body, type, size, opts = {}, hullPoints = null) {
    const o = { ...SHAPE_DEFAULTS, ...opts };
    const hull = type === GT.PLANE ? null : convexHull(hullPoints ?? shapePoints(type, size));
    this.shapes.push({ body, type, size, xform: [...(o.xform ?? IDENTITY)], hull, o });
    return this.shapes.length - 1;
  }

  addShapeBox(body, { hx = 0.5, hy = 0.5, hz = 0.5, ...o } = {}) { return this.addShape(body, GT.BOX, [hx, hy, hz], o); }
  addShapeSphere(body, { radius = 0.5, ...o } = {}) { return this.addShape(body, GT.SPHERE, [radius, 0, 0], o); }
  // Capsule and cylinder axes are the shape's z.
  addShapeCapsule(body, { radius = 0.05, halfHeight = 0.5, ...o } = {}) { return this.addShape(body, GT.CAPSULE, [radius, halfHeight, 0], o); }
  addShapeCylinder(body, { radius = 0.05, halfHeight = 0.5, ...o } = {}) { return this.addShape(body, GT.CYLINDER, [radius, halfHeight, 0], o); }
  // Convex hull of `vertices` ([[x, y, z], ...] or a flat array), in the shape frame.
  // When complete authored face tables (`faces` or `faceStart`/`faceVertices`/`facePlanes`) are given,
  // they are preserved directly instead of rebuilding the hull.
  addShapeConvexHull(body, { vertices, faces, facePlanes, faceStart, faceVertices, ...o }) {
    const pts = Array.isArray(vertices[0]) ? vertices : Array.from({ length: vertices.length / 3 }, (_, i) => [vertices[3 * i], vertices[3 * i + 1], vertices[3 * i + 2]]);
    const preserved = authoredHull(pts, { faces, facePlanes, faceStart, faceVertices });
    if (preserved) {
      const cfg = { ...SHAPE_DEFAULTS, ...o };
      this.shapes.push({ body, type: GT.CONVEX_MESH, size: [1, 1, 1], xform: [...(cfg.xform ?? IDENTITY)], hull: preserved, o: cfg });
      return this.shapes.length - 1;
    }
    return this.addShape(body, GT.CONVEX_MESH, [1, 1, 1], o, pts);
  }
  // Triangle mesh collision shape (preserves vertices + indices for MeshSDF when `sdf` is true).
  addShapeMesh(body, { vertices, indices, sdf = true, sdfResolution, sdfMargin, scale: scl = [1, 1, 1], ...o }) {
    const flat = Float32Array.from(Array.isArray(vertices[0]) ? vertices.flat() : vertices);
    if (scl[0] !== 1 || scl[1] !== 1 || scl[2] !== 1) {
      for (let i = 0; i < flat.length; i++) flat[i] *= scl[i % 3];
    }
    const idx = Uint32Array.from(indices);
    if (flat.length < 9 || flat.length % 3 !== 0) throw new Error('addShapeMesh: vertices must contain at least 3 3D points');
    if (idx.length < 3 || idx.length % 3 !== 0) throw new Error('addShapeMesh: indices must contain at least one triangle');
    const cfg = { ...SHAPE_DEFAULTS, ...o };
    let hull = null;
    if (!sdf && flat.length >= 12) {
      const pts = Array.from({ length: flat.length / 3 }, (_, i) => [flat[3 * i], flat[3 * i + 1], flat[3 * i + 2]]);
      try { hull = convexHull(pts); } catch { hull = null; }
    }
    this.shapes.push({
      body, type: GT.MESH, size: [scl[0], scl[1], scl[2]], xform: [...(cfg.xform ?? IDENTITY)],
      hull, mesh: { vertices: flat, indices: idx }, sdf: Boolean(sdf), sdfResolution, sdfMargin, o: cfg,
    });
    return this.shapes.length - 1;
  }
  // Static infinite plane, normal along the shape's z.
  addGroundPlane({ height = 0, ...o } = {}) { return this.addShape(-1, GT.PLANE, [0, 0, 0], { xform: [0, 0, height, 0, 0, 0, 1], ...o }); }
  // Render-only triangle mesh (no collision).
  addVisualMesh(body, { vertices, indices, xform = IDENTITY, color = [0.7, 0.7, 0.7] }) {
    this.visuals.push({ body, vertices: Float32Array.from(vertices.flat?.() ?? vertices), indices: Uint32Array.from(indices), xform, color });
  }
  // Keep two shapes from colliding.
  addCollisionFilter(shapeA, shapeB) { this.filters.push([shapeA, shapeB]); }

  addJoint(type, parent, child, { parentXform = IDENTITY, childXform = IDENTITY, axes = [], linear = 0, q, label, collisionFilterParent = true, isLoop = false, dofs, ...dof } = {}) {
    this.joints.push({ type, parent, child, Xp: [...parentXform], Xc: [...childXform], axes, linear, q, label, filter: collisionFilterParent, isLoop,
      dofs: dofs ?? axes.map(() => ({ ...DOF_DEFAULTS, ...dof })), mimic: null });
    return this.joints.length - 1;
  }
  // Scalar joints take Newton's dof settings: limitLower/Upper, targetPos/Vel, targetKe/Kd, damping,
  // armature, effortLimit, velocityLimit, friction, springStiffness, springRef, and initial coordinate q.
  addJointRevolute(parent, child, { axis = [1, 0, 0], ...o } = {}) { return this.addJoint(JT.REVOLUTE, parent, child, { axes: [axis], ...o }); }
  addJointPrismatic(parent, child, { axis = [1, 0, 0], ...o } = {}) { return this.addJoint(JT.PRISMATIC, parent, child, { axes: [axis], linear: 1, ...o }); }
  addJointBall(parent, child, o = {}) { return this.addJoint(JT.BALL, parent, child, { axes: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], ...o }); }
  addJointFixed(parent, child, o = {}) { return this.addJoint(JT.FIXED, parent, child, o); }
  // D6 joint: linearAxes then angularAxes (up to three each), each an axis [x, y, z] or
  // { axis, ...dof settings }; q is the initial coordinate per axis.
  addJointD6(parent, child, { linearAxes = [], angularAxes = [], ...o } = {}) {
    const { parentXform, childXform, q, label, collisionFilterParent, ...shared } = o;
    const entries = [...linearAxes, ...angularAxes].map((e) => (Array.isArray(e) ? { axis: e } : e));
    return this.addJoint(JT.D6, parent, child, { parentXform, childXform, q, label, collisionFilterParent,
      axes: entries.map((e) => e.axis), linear: linearAxes.length,
      dofs: entries.map(({ axis, ...cfg }) => ({ ...DOF_DEFAULTS, ...shared, ...cfg })) });
  }
  // Cable joint connecting `parent` (-1 for world) and `child` (extensible or inextensible).
  addJointCable(parent, child, {
    parentXform = IDENTITY, childXform = IDENTITY, extensible, restLength,
    stretchStiffness = 0, stretchDamping = 0, bendStiffness = 0, bendDamping = 0,
    twistStiffness = 0, twistDamping = 0, collisionFilterParent = true, label,
  } = {}) {
    const isExtensible = extensible !== undefined ? Boolean(extensible) : (Number.isFinite(stretchStiffness) && stretchStiffness > 0);
    this.cables.push({
      parent, child, Xp: [...parentXform], Xc: [...childXform],
      extensible: isExtensible,
      restLength: restLength ?? null,
      stretchStiffness: isExtensible ? stretchStiffness : 0,
      stretchDamping: isExtensible ? stretchDamping : 0,
      bendStiffness, bendDamping, twistStiffness, twistDamping,
      filter: collisionFilterParent,
      label: label ?? `cable_${this.cables.length}`,
    });
    return this.cables.length - 1;
  }
  // Explicit loop closure (spherical/ball, revolute, fixed, or prismatic) placed outside the spanning tree.
  addLoopClosure({ type = 'spherical', parent = -1, child, parentXform = IDENTITY, childXform = IDENTITY, axis = [1, 0, 0], label, collisionFilterParent = false, relativeDamping = 0, relativeInertia = 0 } = {}) {
    if (type === 'spherical' || type === 'ball') {
      const idx = this.addJoint(JT.BALL, parent, child, { parentXform, childXform, axes: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], label: label ?? `loop_${this.joints.length}`, collisionFilterParent, isLoop: true });
      this.joints[idx].relativeDamping = relativeDamping;
      this.joints[idx].relativeInertia = relativeInertia;
      return idx;
    }
    if (type === 'revolute') {
      return this.addJoint(JT.REVOLUTE, parent, child, { parentXform, childXform, axes: [axis], label: label ?? `loop_${this.joints.length}`, collisionFilterParent, isLoop: true });
    }
    if (type === 'fixed') {
      return this.addJoint(JT.FIXED, parent, child, { parentXform, childXform, axes: [], label: label ?? `loop_${this.joints.length}`, collisionFilterParent, isLoop: true });
    }
    if (type === 'prismatic') {
      return this.addJoint(JT.PRISMATIC, parent, child, { parentXform, childXform, axes: [axis], linear: 1, label: label ?? `loop_${this.joints.length}`, collisionFilterParent, isLoop: true });
    }
    throw new Error(`unsupported loop closure type: ${type}`);
  }
  // Distance joint: 6-DOF joint (3 linear + 3 angular) with optional radial distance limits [minDistance, maxDistance].
  addJointDistance(parent, child, { minDistance = -1e6, maxDistance = 1e6, ...o } = {}) {
    const axes = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]];
    const dofs = axes.map((_, i) => ({
      ...DOF_DEFAULTS,
      ...o,
      ...(i === 0 ? { limitLower: minDistance, limitUpper: maxDistance } : {}),
    }));
    return this.addJoint(JT.DISTANCE, parent, child, { axes, linear: 3, dofs, ...o });
  }
  // Record an actuator descriptor (e.g. from MJCF) in the scene JSON.
  addActuator(actuator) {
    this.actuators.push({ ...actuator });
    return this.actuators.length - 1;
  }
  // Change dof settings of an existing joint (e.g. drive gains from an actuator).
  setJointDofConfig(joint, axisIndex, cfg) { Object.assign(this.joints[joint].dofs[axisIndex], cfg); }
  // Newton's set_joint_mimic: joint's coordinates follow coeffs[0] + coeffs[1] * reference's.
  setJointMimic(joint, reference, coeffs = [0, 1]) {
    this.joints[joint].mimic = reference === null ? null : { reference, coeffs: [...coeffs] };
  }
  // Free joint (a floating base); bodies without a parent joint get one automatically.
  addJointFree(child, o = {}) { return this.addJoint(JT.FREE, -1, child, { axes: [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]], linear: 3, ...o }); }

  // Newton dof index of a joint's first dof, valid after finalize().
  jointDof(joint) { return this.dofOf[joint]; }

  // A dof's dampratio becomes its drive damping as MuJoCo's compiler resolves it, which Newton's SolverMuJoCo
  // writes into joint_target_kd: kd = dampratio * 2 sqrt(kp / w), with w the dof's inverse weight, the diagonal of
  // the inverse joint-space mass matrix (armature included) at the initial pose. A dof given a kd keeps it.
  resolveDampratio(order, art, jointAt, parentJoint, J, pose, bodies) {
    const pending = new Set();
    order.forEach((k, idx) => { if (art[idx] >= 0 && jointAt(k).dofs.some((d) => d.dampratio > 0 && d.targetKd === 0)) pending.add(art[idx]); });
    const unit = (v) => scale(v, 1 / norm(v));
    for (const A of pending) {
      // The articulation's dofs as motion of a world point c: linear velocity lin(c) and angular velocity ang.
      const cols = [], colsOf = new Map();
      order.forEach((k, idx) => {
        if (art[idx] !== A) return;
        const j = jointAt(k), d0 = J.qd_start[idx], qs = J.q_start[idx];
        const F = j.type === JT.FREE ? pose[j.child] : tmul(j.parent >= 0 ? pose[j.parent] : IDENTITY, j.Xp);
        const R = F.slice(3), p = F.slice(0, 3);
        const own = [];
        const turn = (a, at, dof) => own.push({ dof, ang: a, lin: (c) => cross(a, sub(c, at)) });
        const slide = (a, dof) => own.push({ dof, ang: [0, 0, 0], lin: () => a });
        if (j.type === JT.REVOLUTE) turn(unit(qrot(R, j.axes[0])), p, d0);
        else if (j.type === JT.PRISMATIC) slide(unit(qrot(R, j.axes[0])), d0);
        else if (j.type === JT.BALL) [[1, 0, 0], [0, 1, 0], [0, 0, 1]].forEach((e, a) => turn(qrot(R, e), p, d0 + a));
        else if (j.type === JT.FREE) [[1, 0, 0], [0, 1, 0], [0, 0, 1]].forEach((e, a) => { slide(e, d0 + a); turn(e, p, d0 + 3 + a); });
        else if (j.type === JT.D6) {
          // As in the forward kinematics: the translations, then each rotation about its axis carried through the ones before.
          let at = [0, 0, 0], r = [0, 0, 0, 1];
          for (let a = 0; a < j.linear; a++) { slide(unit(qrot(R, j.axes[a])), d0 + a); at = add(at, scale(j.axes[a], J.q[qs + a])); }
          at = add(p, qrot(R, at));
          for (let a = j.linear; a < j.axes.length; a++) {
            const ax = qrot(r, unit(j.axes[a]));
            turn(qrot(R, ax), at, d0 + a);
            r = qmul(qaxis(ax, J.q[qs + a]), r);
          }
        }
        for (const c of own) { c.label = j.label ?? `joint_${idx}`; c.armature = J.armature[c.dof]; c.i = cols.length; cols.push(c); }
        colsOf.set(j.child, own);
      });
      // M = sum over bodies of m Jv^T Jv + Jw^T I Jw, with each body moved by the dofs of the joints above it.
      const n = cols.length;
      const M = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, k) => (i === k ? cols[i].armature : 0)));
      for (let b = 0; b < bodies.count; b++) {
        const chain = [];
        for (let x = b, guard = 0; x >= 0 && guard++ <= bodies.count;) {
          chain.push(...(colsOf.get(x) ?? []));
          x = parentJoint[x] >= 0 ? this.joints[parentJoint[x]].parent : -1;
        }
        if (!chain.length) continue;
        const m = bodies.mass[b], q = pose[b].slice(3);
        const c = add(pose[b].slice(0, 3), qrot(q, bodies.com[b]));
        const Rb = qmat(q), Ib = bodies.inertia[b];
        // World inertia R I R^T applied to w.
        const Iw = (w) => {
          const l = [0, 1, 2].map((r) => Rb[r] * w[0] + Rb[3 + r] * w[1] + Rb[6 + r] * w[2]);
          const t = [0, 1, 2].map((r) => Ib[r * 3] * l[0] + Ib[r * 3 + 1] * l[1] + Ib[r * 3 + 2] * l[2]);
          return [0, 1, 2].map((r) => Rb[r * 3] * t[0] + Rb[r * 3 + 1] * t[1] + Rb[r * 3 + 2] * t[2]);
        };
        const lin = chain.map((col) => col.lin(c)), Iang = chain.map((col) => Iw(col.ang));
        chain.forEach((ci, s) => chain.forEach((ck, t) => { M[ci.i][ck.i] += m * dot(lin[s], lin[t]) + dot(ci.ang, Iang[t]); }));
      }
      // Cholesky M = L L^T; then w_i = |L^-1 e_i|^2.
      const L = Array.from({ length: n }, () => new Array(n).fill(0));
      for (let i = 0; i < n; i++) {
        for (let k = 0; k <= i; k++) {
          let s = M[i][k];
          for (let t = 0; t < k; t++) s -= L[i][t] * L[k][t];
          if (i === k) {
            if (!(s > 1e-12 * Math.max(1, M[i][i]))) throw new Error(`dampratio: ${cols[i].label} moves no mass or armature, so its damping is undefined`);
            L[i][i] = Math.sqrt(s);
          } else L[i][k] = s / L[k][k];
        }
      }
      order.forEach((k, idx) => {
        if (art[idx] !== A) return;
        jointAt(k).dofs.forEach((d, a) => {
          if (!(d.dampratio > 0 && d.targetKd === 0)) return;
          const col = cols.find((c) => c.dof === J.qd_start[idx] + a);
          const y = new Array(n).fill(0);
          for (let r = col.i; r < n; r++) {
            let s = r === col.i ? 1 : 0;
            for (let t = col.i; t < r; t++) s -= L[r][t] * y[t];
            y[r] = s / L[r][r];
          }
          const w = y.reduce((s, v) => s + v * v, 0);
          J.kd[col.dof] = d.dampratio * 2 * Math.sqrt(d.targetKe / w);
        });
      });
    }
  }

  finalize({ solver = {} } = {}) {
    const NB = this.bodies.length;
    const parentJoint = new Array(NB).fill(-1);
    const loop = new Set();
    this.joints.forEach((j, i) => {
      if (j.child < 0 || j.child >= NB) throw new Error(`joint ${i}: bad child body ${j.child}`);
      if (j.isLoop || parentJoint[j.child] >= 0) loop.add(i); else parentJoint[j.child] = i;
    });
    // Final joint order: per root body, its (possibly implicit free) joint, then the user's tree joints
    // in insertion order; loop closures last. Parents must be added before their children.
    const order = [];
    const art = [];
    const implicit = [];
    const placed = new Set();
    const rootOf = (b) => { let r = b, n = 0; while (parentJoint[r] >= 0 && this.joints[parentJoint[r]].parent >= 0 && n++ < NB) r = this.joints[parentJoint[r]].parent; return r; };
    const roots = [...new Set([...Array(NB).keys()].map(rootOf))].sort((a, b) => a - b);
    roots.forEach((r, a) => {
      if (parentJoint[r] < 0) {
        implicit.push({ type: JT.FREE, parent: -1, child: r, Xp: IDENTITY, Xc: IDENTITY, axes: [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]], linear: 3, label: `${this.bodies[r].label}_free`, dofs: new Array(6).fill(DOF_DEFAULTS), mimic: null });
        order.push(-implicit.length);
        art.push(a);
      }
      this.joints.forEach((j, i) => {
        if (loop.has(i) || rootOf(j.child) !== r) return;
        if (j.parent >= 0 && !placed.has(j.parent) && rootOf(j.parent) === r && parentJoint[j.parent] >= 0 && !order.includes(parentJoint[j.parent])) {
          throw new Error(`joint ${i}: add the joint of parent body ${j.parent} before its children`);
        }
        order.push(i); art.push(a); placed.add(j.child);
      });
      placed.add(r);
    });
    for (const i of loop) { order.push(i); art.push(-1); }
    const jointAt = (k) => (k < 0 ? implicit[-k - 1] : this.joints[k]);

    // Joint arrays and initial coordinates.
    const J = { type: [], parent: [], child: [], X_p: [], X_c: [], axis: [], dof_dim: [], q_start: [0], qd_start: [0], articulation: art,
      q: [], qd: [], armature: [], ke: [], kd: [], effort: [], lower: [], upper: [], vel_limit: [], friction: [], passive_damping: [],
      spring_stiffness: [], spring_ref: [],
      target_q: [], target_qd: [], mimic_joint: [], mimic_coeffs: [], friction_load_coefficient: [], label: [] };
    this.dofOf = [];
    order.forEach((k, idx) => {
      const j = jointAt(k);
      if (k >= 0) this.dofOf[k] = J.qd_start[idx];
      const ndof = j.axes.length;
      const scalar = j.type === JT.REVOLUTE || j.type === JT.PRISMATIC || j.type === JT.D6;
      let q = [];
      if (j.type === JT.FREE) q = [...this.bodies[j.child].xform];
      else if (j.type === JT.DISTANCE) {
        // Without q, the joint starts where the two bodies were placed.
        const Xwp = j.parent >= 0 ? this.bodies[j.parent].xform : IDENTITY;
        q = j.q ? [...j.q] : tmul(tinv(tmul(Xwp, j.Xp)), tmul(this.bodies[j.child].xform, j.Xc));
      }
      else if (j.type === JT.BALL) q = j.q ?? [0, 0, 0, 1];
      else if (scalar) q = [j.q ?? 0].flat().concat(new Array(ndof).fill(0)).slice(0, ndof);
      J.type.push(j.type); J.parent.push(j.parent); J.child.push(j.child);
      J.X_p.push(j.Xp); J.X_c.push(j.Xc);
      J.dof_dim.push([j.linear, ndof - j.linear]);
      J.q.push(...q); J.target_q.push(...(scalar ? j.dofs.map((d) => d.targetPos) : q.map(() => 0)));
      J.q_start.push(J.q.length);
      if (j.type === JT.FREE) J.qd.push(...this.bodies[j.child].twist);
      else J.qd.push(...new Array(ndof).fill(0));
      j.axes.forEach((ax, a) => {
        const d = j.dofs[a];
        J.axis.push(ax); J.armature.push(d.armature); J.ke.push(d.targetKe); J.kd.push(d.targetKd);
        J.effort.push(d.effortLimit); J.lower.push(d.limitLower); J.upper.push(d.limitUpper);
        J.vel_limit.push(d.velocityLimit); J.friction.push(d.friction); J.passive_damping.push(d.damping);
        J.spring_stiffness.push(d.springStiffness ?? 0); J.spring_ref.push(d.springRef ?? 0);
        J.target_qd.push(d.targetVel);
      });
      J.qd_start.push(J.axis.length);
      J.mimic_joint.push(-1); J.mimic_coeffs.push(j.mimic ? j.mimic.coeffs : [0, 1]);
      J.label.push(j.label ?? `joint_${idx}`);
    });
    J.count = order.length;
    if (order.some((k) => { const j = jointAt(k); return (j.relativeDamping ?? 0) > 0 || (j.relativeInertia ?? 0) > 0; })) {
      J.loop_damping = order.map((k) => jointAt(k).relativeDamping ?? 0);
      J.loop_inertia = order.map((k) => jointAt(k).relativeInertia ?? 0);
    }
    const finalIndex = new Map(order.map((k, idx) => [k, idx]));
    order.forEach((k, idx) => { const m = jointAt(k).mimic; if (m) J.mimic_joint[idx] = finalIndex.get(m.reference); });

    // Forward kinematics for the initial body poses.
    const pose = this.bodies.map((b) => [...b.xform]);
    order.forEach((k, idx) => {
      if (art[idx] < 0) return;
      const j = jointAt(k);
      if (j.type === JT.FREE) return;
      const T = jointTransform(j.type, j.axes, j.linear, J.q.slice(J.q_start[idx], J.q_start[idx + 1]));
      const Xwp = j.parent >= 0 ? pose[j.parent] : IDENTITY;
      pose[j.child] = tmul(tmul(tmul(Xwp, j.Xp), T), tinv(j.Xc));
    });

    // Mass properties from the shapes unless given.
    const bodies = { count: NB, mass: [], inertia: [], com: [], q: pose, twist: [], label: [], kinematic: [], no_gravity: [] };
    this.bodies.forEach((b, i) => {
      let m = 0, c = [0, 0, 0];
      const parts = [];
      for (const s of this.shapes) {
        if (s.body !== i || s.type === GT.PLANE || !(s.o.mass > 0 || s.o.density > 0)) continue;
        const p = massProps(s.type, s.size, s.hull, s.mesh);
        if (p.m <= 0) continue;
        const rho = s.o.mass > 0 ? s.o.mass / p.m : s.o.density;
        const pm = p.m * rho;
        const pc = add(s.xform.slice(0, 3), qrot(s.xform.slice(3), p.c));
        parts.push({ m: pm, c: pc, I: p.I.map((v) => v * rho), R: qmat(s.xform.slice(3)) });
        m += pm; c = add(c, scale(pc, pm));
      }
      c = m > 0 ? scale(c, 1 / m) : [0, 0, 0];
      const I = new Array(9).fill(0);
      for (const p of parts) {
        const d = sub(p.c, c);
        for (let r = 0; r < 3; r++) for (let s = 0; s < 3; s++) {
          let v = 0;
          for (let a = 0; a < 3; a++) for (let e = 0; e < 3; e++) v += p.R[r * 3 + a] * p.I[a * 3 + e] * p.R[s * 3 + e];
          I[r * 3 + s] += v + p.m * ((r === s ? dot(d, d) : 0) - d[r] * d[s]);
        }
      }
      let finalMass = b.mass ?? m;
      let finalI = b.inertia ?? (b.mass !== undefined && m > 0 ? I.map((v) => (v * b.mass) / m) : I);
      if (this.boundMass > 0 && finalMass < this.boundMass) finalMass = this.boundMass;
      if (this.boundInertia > 0) {
        const ax = principalAxes(finalI);
        const clamped = ax.moments.map((v) => Math.max(v, this.boundInertia));
        if (clamped[0] !== ax.moments[0] || clamped[1] !== ax.moments[1] || clamped[2] !== ax.moments[2]) {
          finalI = ax.isIdentity ? [clamped[0], 0, 0, 0, clamped[1], 0, 0, 0, clamped[2]] : reconstructSym3(ax.rotation, clamped);
        }
      }
      bodies.mass.push(finalMass);
      bodies.com.push(b.com ?? c);
      bodies.inertia.push(finalI);
      bodies.twist.push(b.twist); bodies.label.push(b.label);
      bodies.kinematic.push(b.kinematic); bodies.no_gravity.push(!b.gravity);
    });
    // A distance joint to the world starts with its body's twist. The twist is the COM's, while the
    // coordinates move with the child frame's origin, in joint axes.
    order.forEach((k, idx) => {
      const j = jointAt(k);
      if (j.type !== JT.DISTANCE || j.parent >= 0 || art[idx] < 0) return;
      const { twist } = this.bodies[j.child], w = twist.slice(3), toJoint = qconj(j.Xp.slice(3));
      const arm = qrot(pose[j.child].slice(3), sub(j.Xc.slice(0, 3), bodies.com[j.child]));
      const qd = [...qrot(toJoint, add(twist.slice(0, 3), cross(w, arm))), ...qrot(toJoint, w)];
      qd.forEach((v, n) => { J.qd[J.qd_start[idx] + n] = v; });
    });
    this.resolveDampratio(order, art, jointAt, parentJoint, J, pose, bodies);

    // Binary blob: hull geometry, triangle collision meshes, and visual meshes.
    const chunks = [];
    let size = 0;
    const put = (arr) => { const off = size; chunks.push(arr); size += arr.byteLength; return { off, n: arr.length }; };
    const shapes = [];
    const index = new Map();
    this.shapes.forEach((s, sid) => {
      const o = s.o;
      const entry = { sid, body: s.body, xf: s.xform, type: s.type, color: o.color, mu: o.mu, gap: o.gap, restitution: o.restitution,
        mu_torsional: o.muTorsional, mu_rolling: o.muRolling, group: o.collisionGroup, condim: o.condim, ke: o.ke, kd: o.kd,
        torsion_radius: 0, world: o.world };
      if (o.muPriority !== undefined) {
        if (!Number.isFinite(o.muPriority)) throw new Error('muPriority must be finite');
        entry.mu_priority = o.muPriority;
      }
      if (s.type === GT.PLANE) entry.plane = true;
      else {
        if (s.hull) {
          const fv = [], fstart = [], fn = [];
          for (const f of s.hull.faces) { fstart.push(fv.length); fv.push(...f.v); fn.push(...f.n, f.d); }
          entry.hull = { verts: put(Float32Array.from(s.hull.verts.flat())), face_planes: put(Float32Array.from(fn)),
            face_start: put(Uint32Array.from([...fstart, fv.length])), face_verts: put(Uint32Array.from(fv)), nv: s.hull.verts.length, nf: s.hull.faces.length };
        }
        if (s.mesh) {
          entry.mesh = { v: put(s.mesh.vertices), i: put(s.mesh.indices), nv: s.mesh.vertices.length / 3, nt: s.mesh.indices.length / 3 };
          entry.sdf = s.sdf;
          if (s.sdfResolution != null) entry.sdf_resolution = s.sdfResolution;
          if (s.sdfMargin != null) entry.sdf_margin = s.sdfMargin;
        }
        if (s.type === GT.SPHERE) entry.prim = { kind: 1, r: s.size[0], h: 0 };
        if (s.type === GT.CAPSULE) entry.prim = { kind: 2, r: s.size[0], h: s.size[1] };
      }
      index.set(sid, shapes.length);
      shapes.push(entry);
    });
    const visuals = this.visuals.map((v) => ({ body: v.body, xf: v.xform, color: v.color, mesh: { v: put(v.vertices), i: put(v.indices) } }));
    // Cable joint descriptors for sim.js / cable.js.
    const cables = this.cables.map((c) => {
      if (c.child < 0 || c.child >= NB) throw new Error(`cable ${c.label}: bad child body ${c.child}`);
      if (c.parent >= NB) throw new Error(`cable ${c.label}: bad parent body ${c.parent}`);
      let restLength = c.restLength;
      if (restLength == null) {
        const wp = c.parent >= 0 ? tmul(pose[c.parent], c.Xp) : c.Xp;
        const wc = tmul(pose[c.child], c.Xc);
        restLength = norm(sub(wc.slice(0, 3), wp.slice(0, 3)));
      }
      return {
        parent: c.parent, child: c.child, X_p: c.Xp, X_c: c.Xc,
        extensible: c.extensible, rest_length: restLength,
        stretch_stiffness: c.stretchStiffness, stretch_damping: c.stretchDamping,
        bend_stiffness: c.bendStiffness, bend_damping: c.bendDamping,
        twist_stiffness: c.twistStiffness, twist_damping: c.twistDamping,
        label: c.label,
      };
    });
    // Newton's collision_filter_parent: a joint's (or cable's) two bodies do not collide.
    const pairs = new Set(this.filters.map(([a, b]) => [Math.min(a, b), Math.max(a, b)].join()));
    for (const j of [...this.joints, ...this.cables]) {
      if (!j.filter || j.parent < 0) continue;
      this.shapes.forEach((sa, a) => this.shapes.forEach((sb, b) => {
        if (a < b && ((sa.body === j.parent && sb.body === j.child) || (sa.body === j.child && sb.body === j.parent))) pairs.add(`${a},${b}`);
      }));
    }
    const targets = put(new Float32Array(0));
    const bin = new ArrayBuffer(size);
    let at = 0;
    for (const c of chunks) { new Uint8Array(bin, at, c.byteLength).set(new Uint8Array(c.buffer, c.byteOffset, c.byteLength)); at += c.byteLength; }
    const s = { substeps: 4, iterations: 12, enable_joint_limits: true, ...solver };
    const json = {
      gravity: this.gravity, fps: this.fps, substeps: s.substeps, iterations: s.iterations, bodies, joints: J, shapes, visuals,
      cables, actuators: this.actuators,
      filters: [...pairs].map((p) => p.split(',').map(Number)).map(([a, b]) => [index.get(a), index.get(b)]),
      mimics: [], targets, target_frames: 0, driven: 0, integral_count: 0, demo: 'built', control: null, solver: s, info: {},
      joint_type_names: { ...JT }, geo_type_names: { ...GT },
    };
    const f32 = (r) => new Float32Array(bin, r.off, r.n), u32 = (r) => new Uint32Array(bin, r.off, r.n);
    // Visual meshes live in the blob; mesh() reads them as loadScene's does, for the three.js scene graph.
    return { json, bin, f32, u32, mesh: (m) => ({ pos: f32(m.v), idx: u32(m.i), uv: m.uv ? f32(m.uv) : null }) };
  }
}
