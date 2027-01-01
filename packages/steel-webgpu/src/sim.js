// WebGPU port of SolverSteel's colored articulated contact path.
import {
  BUFFER_NAMES, shapesWGSL, broadWGSL, argsWGSL, narrowWGSL, narrowSdfWGSL, narrowSdfFlushWGSL, SDF_CHUNKS, SDF_SLOTS, sdfMaxPairs, csortWGSL, contactStoreWGSL, contactUpdateWGSL, prepareWGSL, prepareSplitStages, solveWGSL, solveSplitStages,
  CLOSURE_USES, closureBuildWGSL, closureSolveWGSL,
  pinchDetectWGSL,
  rodTreeForwardWGSL, rodTreeFactorWGSL, rodTreeIntegrateWGSL, rodTreeSolveHooksWGSL, rodTreeBackwardABAWGSL,
  tapeCaptureWGSL, backwardAdjointWGSL,
} from './wgsl.js';
import { computePrincipalInertia, jointTransform, tinv, tmul } from './builder.js';
import { elementBytes, worldsWGSL } from './wgsl/worlds.js';
import { cookBrickSparseMeshSDF, loadPreCookedMeshSDF, sampleBrickSparseSDF, buildHullVertexAdjacency } from './sdf.js';
import { buildClosurePlan, solveClosureBlockCPU, shouldVetoClosureSleep } from './closure.js';
import { validatePinchBlockConfig, pinchBufferLayout, detectPinchBlocksCPU, solvePinchBlockAPGCPU } from './pinch.js';
import {
  JOINT_CABLE, validateCableDescriptor, compileRodTree, createRodTreeState,
  stepRodTreeCPU, serializeCableScene, parseCableScene,
} from './cable.js';
import { tapeBufferLayout } from './backward.js';

export { SceneBuilder, convexHull, computePrincipalInertia } from './builder.js';
export { loadURDF, loadMJCF, loadUSDA, parseUSDA, parseSTL, parseOBJ, fetchMesh, quatRpy } from './loaders.js';
export { cookBrickSparseMeshSDF, sampleBrickSparseSDF, buildHullVertexAdjacency };
export { buildClosurePlan, solveClosureBlockCPU, shouldVetoClosureSleep };
export { validatePinchBlockConfig, pinchBufferLayout, detectPinchBlocksCPU, solvePinchBlockAPGCPU };
export { JOINT_CABLE, validateCableDescriptor, compileRodTree, createRodTreeState, stepRodTreeCPU, serializeCableScene, parseCableScene };

const COMBINE = ['average', 'min', 'multiply', 'max'];
const JT = { PRISMATIC: 0, REVOLUTE: 1, BALL: 2, FIXED: 3, FREE: 4, DISTANCE: 5, D6: 6, CABLE: 7 };
const LB = 268;
const L_V = 147;  // link record: spatial velocity (artwgsl.js)
const MAX_SUBSTEPS = 32;
const PIPELINES = new WeakMap();  // device -> compiled kernels by source
// Buffers that describe the scene, the same for every world.
const SHARED_BUFFERS = new Set(['statF', 'statU']);
// Workgroups of the solve with solveIslands: about the GPU cores of a phone or laptop.
const SOLVE_BINS = 8;

// Kernels of one substep, in dispatch order.
export const KERNELS = ['shapes', 'broad', 'args', 'narrow', 'csort', 'prepare', 'solve'];

// How often a frame detects contacts, factors the mass matrix and runs prepare. A schedule the scene cannot run throws.
export function resolveAmortizationSchedule(opts = {}, solver = {}, caps = {}) {
  const substeps = Math.max(1, Math.floor(opts.substeps ?? 1));
  const interval = (name, value) => {
    if (!Number.isInteger(value) || value < 1) throw new Error(`${name} must be a whole number of substeps, at least 1 (got ${value})`);
    return value;
  };
  const askedCol = opts.collisionInterval ?? solver.collision_interval;
  const mass = interval('massMatrixInterval', opts.massMatrixInterval ?? solver.update_mass_matrix_interval ?? 1);
  const prep = interval('prepareInterval', opts.prepareInterval ?? solver.prepare_interval ?? 1);
  // Prepare always runs after a detection, so an unset collisionInterval follows prepareInterval.
  const col = askedCol === 'frame' ? substeps : interval('collisionInterval', askedCol ?? prep);
  if (prep > col) throw new Error(`prepareInterval (${prep}) must not exceed collisionInterval (${col})`);
  if (col > substeps) throw new Error(`collisionInterval and prepareInterval must not exceed the frame's ${substeps} substeps (got ${col})`);
  const reject = (what, names) => {
    throw new Error(`${what} needs ${names.map((n) => `${n} = 1`).join(' and ')}`);
  };
  if (caps.differentiable && (col > 1 || mass > 1)) reject('differentiable', ['collisionInterval', 'massMatrixInterval', 'prepareInterval']);
  if (col > 1) {
    const names = ['collisionInterval', 'prepareInterval'];
    if (caps.hasCompliance) reject('contact_compliance', names);
    if (caps.hasTorsion) reject('enable_torsional_rolling_friction', names);
    if (caps.finiteGapGate) reject('contact_gap_gate', names);
    if (caps.finiteFrictionGapMax) reject('contact_friction_gap_max', names);
  }
  if (mass > 1 && caps.driveModeScaled) reject('drive_mode "scaled"', ['massMatrixInterval']);
  if (prep > 1) {
    if (caps.hasCables) reject('a cable', ['prepareInterval']);
    if (caps.hasPinch) reject('pinch_blocks', ['prepareInterval']);
    if (caps.hasDirectClosure || caps.hasLoops) reject('a loop joint', ['prepareInterval']);
    if (caps.hasLongestFirst) reject('propagation_color_order "longest_first"', ['prepareInterval']);
  }
  return { collisionInterval: col, massMatrixInterval: mass, prepareInterval: prep };
}

function quatRotate(q, v) {
  const [x, y, z, w] = q;
  const ux = 2 * (x * v[0] + y * v[1] + z * v[2]);
  const s2 = w * w - (x * x + y * y + z * z);
  const cx = y * v[2] - z * v[1], cy = z * v[0] - x * v[2], cz = x * v[1] - y * v[0];
  return [ux * x + s2 * v[0] + 2 * w * cx, ux * y + s2 * v[1] + 2 * w * cy, ux * z + s2 * v[2] + 2 * w * cz];
}

function inv3(m) {
  const [a, b, c, d, e, f, g, h, i] = m;
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
  const det = a * A + b * B + c * C;
  if (Math.abs(det) < 1e-30) return [0, 0, 0, 0, 0, 0, 0, 0, 0];
  const k = 1 / det;
  return [A * k, -(b * i - c * h) * k, (b * f - c * e) * k, B * k, (a * i - c * g) * k, -(a * f - c * d) * k, C * k, -(a * h - b * g) * k, (a * e - b * d) * k];
}

// Shared visual meshes (content-addressed, so never stale) are fetched once per page.
const SHARED = new Map();
const fetchShared = (url) => {
  if (!SHARED.has(url)) SHARED.set(url, fetch(url).then((r) => { if (!r.ok) throw new Error(`${url}: ${r.status}`); return r.arrayBuffer(); }));
  return SHARED.get(url);
};

export async function loadScene(base) {
  const [json, bin] = await Promise.all([
    fetch(`${base}/scene.json`).then((r) => r.json()),
    fetch(`${base}/scene.bin`).then((r) => r.arrayBuffer()),
  ]);
  const f32 = (r) => new Float32Array(bin, r.off, r.n);
  const u32 = (r) => new Uint32Array(bin, r.off, r.n);
  const files = new Map();
  const urls = [...new Set(json.visuals.map((v) => v.mesh?.file).filter(Boolean))];
  await Promise.all(urls.map(async (u) => files.set(u, await fetchShared(`${base}/${u}`))));
  // A visual mesh's positions, indices and UVs, from scene.bin or a shared file.
  const mesh = (m) => {
    if (!m.file) return { pos: f32(m.v), idx: u32(m.i), uv: m.uv ? f32(m.uv) : null };
    const buf = files.get(m.file);
    const pos = new Float32Array(buf, 0, m.nv * 3);
    const io = m.nv * 12;
    const idx = m.index === 'u16' ? new Uint16Array(buf, io, m.ni) : new Uint32Array(buf, io, m.ni);
    const uo = io + Math.ceil((m.ni * (m.index === 'u16' ? 2 : 4)) / 4) * 4;
    return { pos, idx, uv: m.uv ? new Float32Array(buf, uo, m.nv * 2) : null };
  };
  return { json, bin, f32, u32, mesh, base };
}

export class Sim {
  constructor(device, scene, opts = {}) {
    this.device = device;
    this.scene = scene;
    // Warm start is off by default, as in Steel.
    // An option passed as undefined keeps the scene's value.
    const given = Object.fromEntries(Object.entries(opts).filter(([, v]) => v !== undefined));
    this.opts = { substeps: scene.json.substeps, iterations: scene.json.iterations, ...given };
    this.worlds = this.opts.worlds ?? 1;
    if (!Number.isInteger(this.worlds) || this.worlds < 1) throw new Error(`worlds must be a whole number, at least 1 (got ${this.worlds})`);
    if (this.opts.substeps > MAX_SUBSTEPS) throw new Error(`at most ${MAX_SUBSTEPS} substeps`);
    this.build();
  }

  // Like new Sim, but compiles the kernels in parallel off the main thread; resolves when ready.
  static async create(device, scene, opts = {}) {
    const sim = new Sim(device, scene, { ...opts, asyncCompile: true });
    await sim.ready;
    return sim;
  }

  // Frees every GPU resource the Sim created; the device stays with its owner.
  destroy() {
    for (const b of Object.values(this.buffers)) b.destroy();
    for (const p of this.params) p.buf.destroy();
    for (const b of this.posePool ?? []) b.destroy();
    for (const pool of this.readPool?.values() ?? []) for (const b of pool) b.destroy();
    this.posePool = [];
    this.readPool = new Map();
    this.queryBuf?.destroy(); this.querySet?.destroy();
    for (const tc of this.tapeCtrlRing ?? []) tc.buf.destroy();
    this.tapeCtrlRing = [];
  }

  build() {
    const { json: S, f32, u32 } = this.scene;
    const NB = S.bodies.count;
    const J = S.joints;
    // Body -> joint, articulations.
    const jointOfBody = new Array(NB).fill(-1);
    for (let j = 0; j < J.count; j++) jointOfBody[J.child[j]] = j;
    const artJoints = new Map();
    for (let j = 0; j < J.count; j++) {
      const a = J.articulation[j];
      if (!artJoints.has(a)) artJoints.set(a, []);
      artJoints.get(a).push(j);
    }
    const bodyKind = new Array(NB).fill(1), bodyArt = new Array(NB).fill(-1), bodyLink = new Array(NB).fill(-1);
    const arts = []; const links = []; const dofs = [];
    const SO = { ...S.solver, ...this.opts.solver };
    const limitsOn = SO.enable_joint_limits ?? false;
    const q0 = [], tq0 = [], tqd0 = [];
    const qMap = new Map(), dofMap = new Map();  // Newton coordinate/dof -> port index
    const loops = [];
    // Native cables / O(N) RodTree plan (origin/feat/native-cables).
    const rodTree = S.cables?.length
      ? compileRodTree(S.cables, S.bodies, S.joints, { rodAnchors: S.rod_anchors ?? [], rodClamps: S.rod_clamps ?? [] })
      : null;
    const rodBodies = new Set(rodTree?.sceneBody ?? []);
    for (const [art, all] of artJoints) {
      if (art < 0) { loops.push(...all); continue; }
      // A fixed joint that roots a cable on another body belongs to the cable tree, which solves it as an anchor.
      const js = all.filter((j) => !(J.type[j] === JT.FIXED && rodBodies.has(J.child[j]) && !rodBodies.has(J.parent[j])));
      if (js.length === 0) continue;
      if (js.length === 1 && J.type[js[0]] === JT.FREE) continue;
      if (js.some((j) => J.type[j] === JT.CABLE)) {
        const cableChildSet = new Set(js.filter((j) => J.type[j] === JT.CABLE).map((j) => J.child[j]));
        const unsupported = js.find((j) => {
          const t = J.type[j];
          if (t === JT.CABLE || t === JT.FREE) return false;
          if (t === JT.FIXED && (J.parent[j] < 0 || !cableChildSet.has(J.parent[j]))) return false;
          return true;
        });
        if (unsupported !== undefined) {
          throw new Error(
            `Rod/cable articulation ${art} contains unsupported joint type ${J.type[unsupported]} on body ${J.child[unsupported]}; mixed rod/arm trees are not yet supported`
          );
        }
        continue;
      }
      const a = arts.length;
      const linkStart = links.length, dofStart = dofs.length;
      const localLink = new Map();
      for (const j of js) {
        const t = J.type[j];
        if (t === JT.CABLE) continue;
        const b = J.child[j];
        const l = links.length;
        localLink.set(b, l);
        const parentLink = J.parent[j] >= 0 ? localLink.get(J.parent[j]) : -1;
        if (t !== JT.FIXED && t !== JT.REVOLUTE && t !== JT.PRISMATIC && t !== JT.BALL && t !== JT.FREE && t !== JT.DISTANCE && t !== JT.D6) throw new Error(`joint type ${t} is not supported yet`);
        const ndof = J.qd_start[j + 1] - J.qd_start[j];
        const nq = J.q_start[j + 1] - J.q_start[j];
        const dof = dofs.length, qs = q0.length;
        for (let k = 0; k < ndof; k++) {
          const qd = J.qd_start[j] + k;
          const scalar = t === JT.REVOLUTE || t === JT.PRISMATIC || t === JT.D6;
          // Steel's enable_joint_limits (off by default); bounds beyond 1e5 are Newton's unlimited.
          // JT_DISTANCE enforces its radial distance bounds [lower, upper] on dof 0 whenever finite.
          // A distance joint's negative bound means no limit; a zero minimum never binds.
          const radial = t === JT.DISTANCE && k === 0;
          const lower = radial && J.lower[qd] <= 0 ? -1e6 : J.lower[qd];
          const upper = radial && J.upper[qd] < 0 ? 1e6 : J.upper[qd];
          const limited = ((limitsOn && scalar) || radial) && (lower > -1e5 || upper < 1e5);
          const friction = SO.enable_joint_friction ? J.friction[qd] : 0;
          const tmode = J.target_mode?.[qd];
          const ke = tmode === 2 ? 0 : J.ke[qd];
          dofs.push({ armature: S.bodies.kinematic?.[J.child[j]] ? 1e9 : J.armature[qd], ke, kd: J.kd[qd], effort: J.effort[qd],
            lower, upper, limited: limited ? 1 : 0, link: links.length,
            damping: J.passive_damping?.[qd] ?? 0, friction, axis: J.axis[qd], scalar,
            springKe: scalar ? J.spring_stiffness?.[qd] ?? 0 : 0, springRef: J.spring_ref?.[qd] ?? 0,
            loadCoef: SO.enable_joint_friction && scalar ? J.friction_load_coefficient?.[qd] ?? 0 : 0,
            velLimit: scalar && SO.enable_joint_velocity_limits && J.vel_limit[qd] < 1e5 ? J.vel_limit[qd] : -1 });
          tqd0.push(J.target_qd ? J.target_qd[qd] : 0);
        }
        for (let k = 0; k < nq; k++) { qMap.set(J.q_start[j] + k, q0.length); q0.push(J.q[J.q_start[j] + k]); }
        for (let k = 0; k < ndof; k++) dofMap.set(J.qd_start[j] + k, dof + k);
        // Position targets live in coordinate layout (or dof layout if length matches qd_start[count]).
        const scalarJoint = t === JT.REVOLUTE || t === JT.PRISMATIC || t === JT.D6;
        const tqSrc = J.target_q;
        const tqByDof = !!(tqSrc && tqSrc.length === J.qd_start[J.count] && J.qd_start[J.count] !== J.q_start[J.count]);
        for (let k = 0; k < ndof; k++) {
          tq0.push(scalarJoint ? (tqSrc ? tqSrc[(tqByDof ? J.qd_start[j] : J.q_start[j]) + k] : J.q[J.q_start[j] + k]) : 0);
        }
        const parentMovable = parentLink >= 0 && links[parentLink].movable;
        links.push({ type: t, parent: parentLink, dof, ndof, nlin: J.dof_dim?.[j]?.[0] ?? 0, qs, body: b, joint: j, movable: ndof > 0 || parentMovable });
        bodyKind[b] = 2; bodyArt[b] = a; bodyLink[b] = l;
      }
      const dn = dofs.length - dofStart;
      arts.push({ linkStart, linkCount: links.length - linkStart, dofStart, dofCount: dn });
    }
    const NA = arts.length, NL = links.length, ND = dofs.length;
    if (NA > 256) throw new Error(`${NA} articulations; one solve workgroup handles at most 256`);
    const mimics = [];
    const addMimic = (f, r, c0, c1) => {
      const n = J.qd_start[f + 1] - J.qd_start[f];
      for (let k = 0; k < n; k++) {
        const fd = dofMap.get(J.qd_start[f] + k), ld = dofMap.get(J.qd_start[r] + k);
        const a = bodyArt[J.child[f]];
        if (fd === undefined || ld === undefined || a !== bodyArt[J.child[r]]) throw new Error('mimic joints must share an articulation');
        const d0 = arts[a].dofStart;
        mimics.push({ art: a, f: fd - d0, l: ld - d0, c0, c1, fq: qMap.get(J.q_start[f] + k), lq: qMap.get(J.q_start[r] + k) });
      }
    };
    (J.mimic_joint ?? []).forEach((r, f) => { if (r >= 0) addMimic(f, r, J.mimic_coeffs[f][0], J.mimic_coeffs[f][1]); });
    (S.mimics ?? []).forEach((m) => { if (m.enabled) addMimic(m.follower, m.leader, m.c0, m.c1); });
    this.NB = NB; this.NA = NA; this.NL = NL; this.ND = ND;
    this.bodyKind = bodyKind;
    this._bodyActive = new Array(NB).fill(true);
    this._artActive = new Array(NA).fill(true);
    // Bodies the mouse spring may pull: free bodies and the movable links of articulations without drives
    // (robots follow their targets), or of every articulation when the scene sets mouse_drag "all"; never
    // kinematic bodies, and nothing when the scene sets mouse_drag false.
    const driven = arts.map((a) => dofs.slice(a.dofStart, a.dofStart + a.dofCount).some((d) => d.ke > 0 || d.kd > 0));
    const pullDriven = S.mouse_drag === 'all';
    this.draggable = bodyKind.map((k, b) => S.mouse_drag !== false && !S.bodies.kinematic?.[b] && (k === 1 || (k === 2 && links[bodyLink[b]].movable && (pullDriven || !driven[bodyArt[b]]))));

    // Hulls and MeshSDFs.
    const hullIndex = new Map();
    const hulls = [];
    const sdfIndex = new Map();
    const sdfs = [];
    const sdfKey = (s) => (s.sdf_cooked ? `cooked:${s.sdf_cooked.floats.off}:${s.sdf_cooked.table.off}` : `${s.mesh.v.off}:${s.mesh.i.off}`);
    const shapes = S.shapes.filter((s) => s.hull || s.plane || (s.mesh && s.sdf));
    for (const s of shapes) {
      if (s.mesh && s.sdf) {
        const key = sdfKey(s);
        if (!sdfIndex.has(key)) {
          sdfIndex.set(key, sdfs.length);
          const cooked = s.sdf_cooked
            ? loadPreCookedMeshSDF(s.sdf_cooked, f32, u32)
            : cookBrickSparseMeshSDF(f32(s.mesh.v), u32(s.mesh.i), {
              resolution: s.sdf_resolution ?? 24,
              padding: s.sdf_margin,
            });
          sdfs.push(cooked);
        }
        continue;
      }
      if (!s.hull) continue;
      const key = s.hull.verts.off;
      if (!hullIndex.has(key)) {
        hullIndex.set(key, hulls.length);
        hulls.push(s.hull);
      }
    }
    const NS = shapes.length, NH = hulls.length, NSDF = sdfs.length;
    let nVerts = 0, nFaces = 0, nFv = 0;
    for (const h of hulls) { nVerts += h.nv; nFaces += h.nf; nFv += h.face_verts.n; }
    // CSR hull vertex adjacency for hill-climbing narrowphase (bb7d2e8).
    const hullAdjs = hulls.map((h) => buildHullVertexAdjacency({
      nv: h.nv, nf: h.nf, verts: f32(h.verts), face_start: u32(h.face_start), face_verts: u32(h.face_verts),
    }));
    const nVadjNb = hullAdjs.reduce((n, a) => n + a.neighbors.length, 0);
    // MeshSDF sizes.
    const sdfDataVec4s = sdfs.reduce((n, d) => n + Math.ceil(d.packedFloats.length / 4), 0);
    const sdfEdgeVec4s = sdfs.reduce((n, d) => n + Math.ceil(d.packedEdges.length / 4), 0);
    const sdfTableU32s = sdfs.reduce((n, d) => n + d.packedTable.length, 0);
    // Direct supernodal loop-closure plan (opt-in, matching steel-metal and Newton).
    const directClosureRaw = this.opts.solver?.direct_loop_closure ?? S.solver?.direct_loop_closure;
    const directClosureFactor = this.opts.solver?.closure_direct_factor ?? S.solver?.closure_direct_factor;
    const directClosureRequested = directClosureRaw !== undefined
      ? Boolean(directClosureRaw)
      : directClosureFactor === 'sparse';
    const loopDescs = loops.map((j) => {
      const t = J.type[j];
      const world = J.parent[j] < 0;
      const pl = world ? -1 : bodyLink[J.parent[j]], cl = bodyLink[J.child[j]];
      const xp = J.X_p[j], xc = J.X_c[j];
      const ax = J.axis[J.qd_start[j]] ?? [0, 0, 1];
      const qP = [xp[3], xp[4], xp[5], xp[6]];
      const qC = [xc[3], xc[4], xc[5], xc[6]];
      // Fixed closure restRotation: aligned when qB * qC == qA * qP => qB == qA * (qP * conj(qC)).
      const qCinv = [-qC[0], -qC[1], -qC[2], qC[3]];
      const rq = [
        qP[3] * qCinv[0] + qP[0] * qCinv[3] + qP[1] * qCinv[2] - qP[2] * qCinv[1],
        qP[3] * qCinv[1] - qP[0] * qCinv[2] + qP[1] * qCinv[3] + qP[2] * qCinv[0],
        qP[3] * qCinv[2] + qP[0] * qCinv[1] - qP[1] * qCinv[0] + qP[2] * qCinv[3],
        qP[3] * qCinv[3] - qP[0] * qCinv[0] - qP[1] * qCinv[1] - qP[2] * qCinv[2],
      ];
      const rqn = Math.hypot(rq[0], rq[1], rq[2], rq[3]) || 1;
      return {
        type: t === JT.REVOLUTE ? 'revolute' : t === JT.FIXED ? 'fixed' : t === JT.PRISMATIC ? 'prismatic' : t === JT.DISTANCE ? 'distance' : 'spherical',
        parentLink: pl, childLink: cl,
        art: bodyArt[J.child[j]],
        parentBody: J.parent[j], childBody: J.child[j],
        parentAnchor: [xp[0], xp[1], xp[2]], childAnchor: [xc[0], xc[1], xc[2]],
        rA: [xp[0], xp[1], xp[2]], rB: [xc[0], xc[1], xc[2]],
        parentQuat: qP, childQuat: qC,
        restRotation: [rq[0] / rqn, rq[1] / rqn, rq[2] / rqn, rq[3] / rqn],
        parentAxis: quatRotate(qP, ax),
        childAxis: quatRotate(qC, ax),
        axisA: quatRotate(qP, ax),
        axisB: quatRotate(qC, ax),
        restLength: t === JT.DISTANCE ? J.lower[J.qd_start[j]] : 0,
        relativeDamping: J.loop_damping?.[j] ?? 0,
        relativeInertia: J.loop_inertia?.[j] ?? 0,
      };
    });
    const closPlan = directClosureRequested && loopDescs.length > 0
      ? buildClosurePlan(loopDescs, arts, {
        rankFloor: this.opts.solver?.closure_direct_pivot_floor ?? S.solver?.closure_direct_pivot_floor,
        cfm: this.opts.solver?.cfm ?? S.solver?.cfm ?? 1e-6,
        warmStart: !!(this.opts.solver?.closure_warmstart ?? S.solver?.closure_warmstart),
      })
      : null;
    const directClosureOn = !!(closPlan && closPlan.constants.NCLOS_BLOCKS > 0);
    const hasCables = !!rodTree;
    const rodBodyOfSceneBody = new Int32Array(NB).fill(-1);
    if (rodTree) {
      for (let rb = 0; rb < rodTree.bodyCount; rb++) {
        const sb = rodTree.sceneBody[rb];
        if (sb >= 0 && sb < NB) {
          bodyKind[sb] = 4;
          bodyArt[sb] = rodTree.bodyArt ? rodTree.bodyArt[rb] : 0;
          bodyLink[sb] = rb;
          rodBodyOfSceneBody[sb] = rb;
          this.draggable[sb] = S.mouse_drag !== false && !S.bodies.kinematic?.[sb];
        }
      }
    }
    this.rodBodyOfSceneBody = rodBodyOfSceneBody;
    // Unique hull edges (v0 < v1) with their two faces, for the Gauss-map edge test.
    const hullEdges = hulls.map((h) => {
      const fs = u32(h.face_start), fv = u32(h.face_verts), faces = new Map(), edges = [];
      for (let f = 0; f < h.nf; f++) {
        const n = fs[f + 1] - fs[f];
        for (let i = 0; i < n; i++) {
          const a = fv[fs[f] + i], b = fv[fs[f] + (i + 1) % n], key = Math.min(a, b) * 65536 + Math.max(a, b);
          if (!faces.has(key)) faces.set(key, []);
          faces.get(key).push(f);
          if (a < b) edges.push([a, b, key]);
        }
      }
      return edges.map(([a, b, key]) => { const fe = faces.get(key); return [a, b, fe[0], fe[fe.length - 1]]; });
    });
    const nEdges = hullEdges.reduce((n, e) => n + e.length, 0);
    const pathFloats = S.target_frames * S.driven;

    const SF = {};
    let off = 0;
    SF.SF_BODY = off; off += NB * 8;
    SF.SF_SHAPE = off; off += NS * 7;
    SF.SF_HAABB = off; off += NH * 2;
    SF.SF_VERTS = off; off += nVerts;
    SF.SF_FPLANE = off; off += nFaces;
    SF.SF_LINK = off; off += Math.max(NL, 1) * 6;
    SF.SF_DOF = off; off += Math.max(ND, 1) * 5;
    SF.SF_PATH = off; off += Math.ceil(pathFloats / 4);
    SF.SF_LOOP = off; off += Math.max(loops.length, 1) * 5;
    SF.SF_MIMIC = off; off += Math.max(mimics.length, 1) * 2;
    const ctrlVec4s = S.control?.type === 'jump_rope_policy'
      ? Math.ceil((264 + 39 * (S.control.mlp_hidden ?? 32)) / 4)
      : 1;
    SF.SF_CTRL = off; off += ctrlVec4s;
    // MeshSDF static float sections.
    SF.SF_SDF_HDR = off; off += Math.max(NSDF, 1) * 3;
    SF.SF_SDF_DATA = off; off += Math.max(sdfDataVec4s, 1);
    SF.SF_SDF_EDGES = off; off += Math.max(sdfEdgeVec4s, 1);
    // Direct loop-closure static float descriptors.
    SF.SF_CLOS = off; off += Math.max(closPlan?.sizes.statFVec4s ?? 0, 1);
    // Native cable / RodTree static float sections.
    const RF_BASE = off;
    if (rodTree) off += Math.ceil(rodTree.rodStatF.length / 4);
    else off += 1;
    const statF = new Float32Array(off * 4);
    const SU = {};
    let uoff = 0;
    SU.SU_HULL = uoff; uoff += NH * 4;
    SU.SU_FACE = uoff; uoff += nFaces * 2;
    SU.SU_FV = uoff; uoff += nFv;
    SU.SU_HEDGE = uoff; uoff += NH * 2;
    SU.SU_EDGE = uoff; uoff += nEdges * 4;
    SU.SU_VADJ_OFF = uoff; uoff += Math.max(nVerts * 2, 2);
    SU.SU_VADJ_NB = uoff; uoff += Math.max(nVadjNb, 1);
    SU.SU_SDF_HDR = uoff; uoff += Math.max(NSDF, 1) * 8;
    SU.SU_SDF_TABLE = uoff; uoff += Math.max(sdfTableU32s, 1);
    SU.SU_CLOS = uoff; uoff += Math.max(closPlan?.closureDescU.length ?? 0, 1);
    SU.SU_CBLK = uoff; uoff += Math.max(closPlan?.blockDescU.length ?? 0, 1);
    SU.SU_CORD = uoff; uoff += Math.max(closPlan?.blockOrderU.length ?? 0, 1);
    const RU_BASE = uoff;
    if (rodTree) uoff += rodTree.rodStatU.length;
    else uoff += 1;
    SU.SU_ART = uoff; uoff += Math.max(NA, 1) * 4;
    SU.SU_ACON = uoff; uoff += Math.max(NA, 1);
    // Collision filter bitset over collision-shape pairs (Newton's filter list).
    SU.SU_FILTER = uoff; uoff += Math.ceil((NS * NS) / 32);
    const statU = new Uint32Array(uoff);
    const index = new Map();
    S.shapes.forEach((sh, i) => { if (sh.hull || sh.plane || (sh.mesh && sh.sdf)) index.set(i, index.size); });
    for (const [a0, b0] of S.filters) {
      const a = index.get(a0), b = index.get(b0);
      if (a === undefined || b === undefined) continue;
      for (const k of [a * NS + b, b * NS + a]) statU[SU.SU_FILTER + (k >> 5)] |= 1 << (k & 31);
    }
    // Newton's world and collision-group rules.
    const cols = S.shapes.filter((sh) => sh.hull || sh.plane || (sh.mesh && sh.sdf));
    const groupsMeet = (ga, gb) => ga !== 0 && gb !== 0 && (ga > 0 ? ga === gb || gb < 0 : ga !== gb);
    for (let a = 0; a < NS; a++) {
      for (let b = a + 1; b < NS; b++) {
        const A = cols[a], B = cols[b];
        const wa = A.world ?? -1, wb = B.world ?? -1;
        const meet = (wa < 0 || wb < 0 || wa === wb) && groupsMeet(A.group ?? -1, B.group ?? -1);
        if (!meet) for (const k of [a * NS + b, b * NS + a]) statU[SU.SU_FILTER + (k >> 5)] |= 1 << (k & 31);
      }
    }

    // Bodies.
    const bodyPose = new Float32Array(NB * 8);
    for (let b = 0; b < NB; b++) {
      const o = (SF.SF_BODY + b * 8) * 4;
      const isRodBody = bodyKind[b] === 4;
      const m = isRodBody ? rodTree.bodyMass[bodyLink[b]] : S.bodies.mass[b];
      const link = bodyLink[b];
      // kind: 1 free body, 2 articulation link, 3 immovable link, 4 rod tree body.
      const kind = bodyKind[b] === 2 && !links[link].movable ? 3 : bodyKind[b];
      this.bodyKind[b] = kind;
      const kinematic = isRodBody ? false : !!S.bodies.kinematic?.[b];
      statF[o] = m > 0 && !kinematic ? 1 / m : 0;
      statF[o + 1] = kind; statF[o + 2] = bodyArt[b]; statF[o + 3] = link;
      const com = S.bodies.com[b];
      statF.set([com[0], com[1], com[2], Math.max(m, 0)], o + 4);
      const I = isRodBody
        ? [rodTree.bodyInertia[link * 3], 0, 0, 0, rodTree.bodyInertia[link * 3 + 1], 0, 0, 0, rodTree.bodyInertia[link * 3 + 2]]
        : S.bodies.inertia[b];
      const Ii = inv3(I);
      for (let r = 0; r < 3; r++) {
        statF.set([I[r * 3], I[r * 3 + 1], I[r * 3 + 2], 0], o + 8 + r * 4);
        statF.set(kinematic ? [0, 0, 0, 0] : [Ii[r * 3], Ii[r * 3 + 1], Ii[r * 3 + 2], 0], o + 20 + r * 4);
      }
      const bq = S.bodies.q[b];
      const q = [bq[3], bq[4], bq[5], bq[6]];
      const c = quatRotate(q, com);
      bodyPose.set([bq[0] + c[0], bq[1] + c[1], bq[2] + c[2], 0, ...q], b * 8);
    }
    // Body bounding radius about the COM (friction-anchor matching scale).
    const radius = new Float32Array(NB);
    for (const s of shapes) {
      if (s.body < 0 || s.plane) continue;
      const com = S.bodies.com[s.body];
      let sr = s.prim?.kind === 1 ? s.prim.r : s.prim?.kind === 2 ? s.prim.r + s.prim.h : 0;
      let sx = s.xf[0], sy = s.xf[1], sz = s.xf[2];
      if (s.mesh && s.sdf) {
        const d = sdfs[sdfIndex.get(sdfKey(s))];
        sr = 0.5 * Math.hypot(d.size[0], d.size[1], d.size[2]);
        const cOff = quatRotate([s.xf[3], s.xf[4], s.xf[5], s.xf[6]], d.center);
        sx += cOff[0]; sy += cOff[1]; sz += cOff[2];
      } else if (s.hull && !s.prim?.kind) {
        const v = f32(s.hull.verts);
        for (let i = 0; i < s.hull.nv; i++) sr = Math.max(sr, Math.hypot(v[i * 3], v[i * 3 + 1], v[i * 3 + 2]));
      }
      const d = Math.hypot(sx - com[0], sy - com[1], sz - com[2]);
      radius[s.body] = Math.max(radius[s.body], d + sr);
    }
    radius.forEach((r, b) => { statF[(SF.SF_BODY + b * 8) * 4 + 11] = r; });
    // Body flags (Newton): 1 kinematic (prescribed twist, infinite mass), 2 gravity disabled.
    for (let b = 0; b < NB; b++) statF[(SF.SF_BODY + b * 8) * 4 + 31] = (S.bodies.kinematic?.[b] ? 1 : 0) | (S.bodies.no_gravity?.[b] ? 2 : 0);
    // Steel's per-body limits: angular damping (default 0.05), max linear/angular velocity and
    // max depenetration velocity (default unbounded, stored as -1).
    for (let b = 0; b < NB; b++) {
      const o = (SF.SF_BODY + b * 8) * 4;
      const lim = (k) => S.bodies[k]?.[b] ?? -1;
      statF[o + 15] = S.bodies.angular_damping?.[b] ?? 0.05;
      statF[o + 19] = lim('max_linear_velocity'); statF[o + 23] = lim('max_angular_velocity'); statF[o + 27] = lim('max_depenetration_velocity');
    }
    // Reduction groups (Newton's body-pair contact reduction): each static shape its own, dynamic
    // shapes per body and exact material signature.
    const rkeys = new Map();
    const rgroup = shapes.map((s, i) => {
      const k = s.body < 0 ? `s${i}` : [s.body, s.mu, s.mu_priority ?? 0, s.restitution, s.mu_torsional, s.mu_rolling, s.ke, s.kd, s.condim, s.torsion_radius].join();
      if (!rkeys.has(k)) rkeys.set(k, rkeys.size);
      return rkeys.get(k);
    });
    // Newton geometry (type, scale) for the generic convex manifold. Box and cylinder sizes come
    // from their hulls, which the exporter builds centered on the shape frame.
    const GT = S.geo_type_names;
    const geoScale = (s) => {
      if (s.type === GT.SPHERE || s.type === GT.CAPSULE) return [s.prim.r, s.prim.h, 0];
      if (s.type !== GT.BOX && s.type !== GT.CYLINDER) return [1, 1, 1];
      const v = f32(s.hull.verts), m = [0, 0, 0];
      for (let i = 0; i < v.length; i++) m[i % 3] = Math.max(m[i % 3], Math.abs(v[i]));
      return s.type === GT.BOX ? m : [m[0], m[2], 0];
    };
    // Shapes.
    shapes.forEach((s, i) => {
      const o = (SF.SF_SHAPE + i * 7) * 4;
      const isMeshSdf = !!(s.mesh && s.sdf);
      const geoIdx = isMeshSdf ? sdfIndex.get(sdfKey(s)) : (s.hull ? hullIndex.get(s.hull.verts.off) : 0);
      statF.set([s.body, geoIdx, s.mu, s.gap ?? 0.001], o);
      let sx = s.xf[0], sy = s.xf[1], sz = s.xf[2];
      if (isMeshSdf) {
        const cOff = quatRotate([s.xf[3], s.xf[4], s.xf[5], s.xf[6]], sdfs[geoIdx].center);
        sx += cOff[0]; sy += cOff[1]; sz += cOff[2];
      }
      statF.set([sx, sy, sz, 0, s.xf[3], s.xf[4], s.xf[5], s.xf[6]], o + 4);
      statF.set([s.ke ?? 0, s.kd ?? 0, rgroup[i], s.mu_priority ?? 0], o + 20);
      statF.set([s.plane ? 4 : s.prim?.kind ?? 0, s.prim?.r ?? 0, s.prim?.h ?? 0, s.torsion_radius ?? 0], o + 12);
      statF.set([s.restitution ?? 0, s.mu_torsional ?? 0, s.mu_rolling ?? 0, s.condim ?? 3], o + 16);
      statF.set([s.plane ? GT.PLANE : (isMeshSdf ? (GT.MESH ?? 8) : s.type), ...geoScale(s)], o + 24);
    });
    // Hull geometry + CSR vertex adjacency (bb7d2e8).
    let vOff = 0, fOff = 0, fvOff = 0, eOff = 0, vadjNbOff = 0;
    const statFU32View = new Uint32Array(statF.buffer, statF.byteOffset, statF.length);
    hulls.forEach((h, hi) => {
      statU.set([eOff, hullEdges[hi].length], SU.SU_HEDGE + hi * 2);
      hullEdges[hi].forEach((e, k) => statU.set(e, SU.SU_EDGE + (eOff + k) * 4));
      eOff += hullEdges[hi].length;
      const v = f32(h.verts), planes = f32(h.face_planes), fs = u32(h.face_start), fv = u32(h.face_verts);
      const lo = [1e30, 1e30, 1e30], hiB = [-1e30, -1e30, -1e30];
      for (let i = 0; i < h.nv; i++) {
        for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], v[i * 3 + k]); hiB[k] = Math.max(hiB[k], v[i * 3 + k]); }
        statF.set([v[i * 3], v[i * 3 + 1], v[i * 3 + 2], 0], (SF.SF_VERTS + vOff + i) * 4);
      }
      statF.set([(lo[0] + hiB[0]) / 2, (lo[1] + hiB[1]) / 2, (lo[2] + hiB[2]) / 2, 0,
        (hiB[0] - lo[0]) / 2, (hiB[1] - lo[1]) / 2, (hiB[2] - lo[2]) / 2, 0], (SF.SF_HAABB + hi * 2) * 4);
      // Bitcast hill-climb seed vertex index into SF_HAABB[hi*2].w.
      const adj = hullAdjs[hi];
      statFU32View[(SF.SF_HAABB + hi * 2) * 4 + 3] = adj.seed >>> 0;
      for (let i = 0; i < h.nv; i++) {
        statU[SU.SU_VADJ_OFF + (vOff + i) * 2] = adj.ranges[i * 2] + vadjNbOff;
        statU[SU.SU_VADJ_OFF + (vOff + i) * 2 + 1] = adj.ranges[i * 2 + 1];
      }
      statU.set(adj.neighbors, SU.SU_VADJ_NB + vadjNbOff);
      vadjNbOff += adj.neighbors.length;
      statU.set([vOff, h.nv, fOff, h.nf], SU.SU_HULL + hi * 4);
      for (let f = 0; f < h.nf; f++) {
        statF.set(planes.subarray(f * 4, f * 4 + 4), (SF.SF_FPLANE + fOff + f) * 4);
        statU.set([fvOff + fs[f], fs[f + 1] - fs[f]], SU.SU_FACE + (fOff + f) * 2);
      }
      statU.set(fv, SU.SU_FV + fvOff);
      vOff += h.nv; fOff += h.nf; fvOff += fv.length;
    });
    // Pack brick-sparse narrow-band MeshSDFs (e22b909).
    let sdfDataOffF = 0, sdfTableOff = 0, sdfEdgeOff = 0;
    sdfs.forEach((d, si) => {
      const ho = (SF.SF_SDF_HDR + si * 3) * 4;
      const diag = 0.5 * Math.hypot(d.cellSize[0], d.cellSize[1], d.cellSize[2]);
      statF.set([d.origin[0], d.origin[1], d.origin[2], d.voxelSize], ho);
      statF.set([d.cellSize[0], d.cellSize[1], d.cellSize[2], diag], ho + 4);
      statF.set([0.5 * d.size[0], 0.5 * d.size[1], 0.5 * d.size[2], 0], ho + 8);
      statF.set(d.packedFloats, SF.SF_SDF_DATA * 4 + sdfDataOffF);
      statF.set(d.packedEdges, (SF.SF_SDF_EDGES + sdfEdgeOff * 2) * 4);
      statU.set(d.packedTable, SU.SU_SDF_TABLE + sdfTableOff);
      const edgeCount = d.edgeCount ?? d.contactEdges.length;
      statU.set([d.dims[0], d.dims[1], d.dims[2], sdfDataOffF, sdfTableOff, sdfEdgeOff, edgeCount, 0], SU.SU_SDF_HDR + si * 8);
      sdfDataOffF += Math.ceil(d.packedFloats.length / 4) * 4;
      sdfTableOff += d.packedTable.length;
      sdfEdgeOff += edgeCount;
    });
    // Pack direct loop-closure descriptors.
    if (closPlan) {
      statF.set(closPlan.closureDescF, SF.SF_CLOS * 4);
      statU.set(closPlan.closureDescU, SU.SU_CLOS);
      statU.set(closPlan.blockDescU, SU.SU_CBLK);
      statU.set(closPlan.blockOrderU, SU.SU_CORD);
    }
    // Pack RodTree static buffers.
    const RF = rodTree
      ? {
        RF_BODY: RF_BASE + rodTree.layout.RF_BODY,
        RF_JOINT: RF_BASE + rodTree.layout.RF_JOINT,
        RF_ARM: RF_BASE + rodTree.layout.RF_ARM,
        RF_ANCHOR: RF_BASE + (rodTree.layout.RF_ANCHOR ?? 0),
        RF_CLOS: RF_BASE + (rodTree.layout.RF_CLOS ?? 0),
      }
      : { RF_BODY: RF_BASE, RF_JOINT: RF_BASE, RF_ARM: RF_BASE, RF_ANCHOR: RF_BASE, RF_CLOS: RF_BASE };
    const RU = rodTree
      ? {
        RU_ART: RU_BASE + rodTree.layout.RU_ART,
        RU_JOINT: RU_BASE + rodTree.layout.RU_JOINT,
        RU_BJ: RU_BASE + rodTree.layout.RU_BJ,
        RU_SB: RU_BASE + rodTree.layout.RU_SB,
        RU_ANCHOR: RU_BASE + (rodTree.layout.RU_ANCHOR ?? 0),
        RU_CLOS: RU_BASE + (rodTree.layout.RU_CLOS ?? 0),
        RU_CHUNK_ART: RU_BASE + (rodTree.layout.RU_CHUNK_ART ?? 0),
        RU_CHUNK: RU_BASE + (rodTree.layout.RU_CHUNK ?? 0),
      }
      : { RU_ART: RU_BASE, RU_JOINT: RU_BASE, RU_BJ: RU_BASE, RU_SB: RU_BASE, RU_ANCHOR: RU_BASE, RU_CLOS: RU_BASE, RU_CHUNK_ART: RU_BASE, RU_CHUNK: RU_BASE };
    if (rodTree) {
      statF.set(rodTree.rodStatF, RF_BASE * 4);
      statU.set(rodTree.rodStatU, RU_BASE);
    }
    // Articulations.
    links.forEach((l, i) => {
      const o = (SF.SF_LINK + i * 6) * 4;
      const xp = J.X_p[l.joint], xc = J.X_c[l.joint];
      const ax = l.ndof === 1 ? J.axis[J.qd_start[l.joint]] : [0, 0, 1];
      statF.set([l.type, l.parent, l.dof, l.body], o);
      statF.set([xp[0], xp[1], xp[2], l.ndof, xp[3], xp[4], xp[5], xp[6]], o + 4);
      statF.set([xc[0], xc[1], xc[2], l.qs, xc[3], xc[4], xc[5], xc[6]], o + 12);
      statF.set([ax[0], ax[1], ax[2], l.type === JT.D6 ? l.nlin : 0], o + 20);
    });
    dofs.forEach((d, i) => statF.set([d.armature, d.ke, d.kd, d.effort, d.lower, d.upper, d.limited, d.link,
      d.damping, d.friction, d.velLimit, d.scalar ? 1 : 0, d.axis[0], d.axis[1], d.axis[2], d.loadCoef, d.springKe, d.springRef, 0, 0], (SF.SF_DOF + i * 5) * 4));
    arts.forEach((a, i) => statU.set([a.linkStart, a.linkCount, a.dofStart, a.dofCount], SU.SU_ART + i * 4));
    // Articulations owning a mimic never sleep; closed-loop articulations can sleep when direct closure is active (0d77c88).
    for (const m of mimics) statU[SU.SU_ACON + m.art] = 1;
    if (!directClosureOn) loops.forEach((j) => { statU[SU.SU_ACON + bodyArt[J.child[j]]] = 1; });
    statF.set(f32(S.targets), SF.SF_PATH * 4);
    // Loop closures inside one articulation or to the world.
    loops.forEach((j, i) => {
      const t = J.type[j];
      if (t === JT.DISTANCE) {
        // The closure solvers have equality rows only, so a loop can be a rigid rod but not a rope or a range.
        const lo = J.lower[J.qd_start[j]], hi = J.upper[J.qd_start[j]];
        if (!directClosureOn) throw new Error('distance loop joints need direct_loop_closure');
        if (!(lo > 0 && lo === hi)) throw new Error(`distance loop joints need equal positive minDistance and maxDistance (got ${lo} and ${hi})`);
      } else if (t !== JT.BALL && t !== JT.REVOLUTE && t !== JT.FIXED && t !== JT.PRISMATIC) throw new Error(`loop joint type ${t} is not supported yet`);
      const world = J.parent[j] < 0;
      const pl = world ? -1 : bodyLink[J.parent[j]], cl = bodyLink[J.child[j]];
      if (cl < 0 || (!world && (pl < 0 || bodyArt[J.parent[j]] !== bodyArt[J.child[j]]))) throw new Error('loop joints must close inside one articulation or to the world');
      const xp = J.X_p[j], xc = J.X_c[j];
      const ax = J.axis[J.qd_start[j]] ?? [0, 0, 1];
      const qP = [xp[3], xp[4], xp[5], xp[6]];
      const qC = [xc[3], xc[4], xc[5], xc[6]];
      const ap = quatRotate(qP, ax), ac = quatRotate(qC, ax);
      const qCinv = [-qC[0], -qC[1], -qC[2], qC[3]];
      const rq = [
        qP[3] * qCinv[0] + qP[0] * qCinv[3] + qP[1] * qCinv[2] - qP[2] * qCinv[1],
        qP[3] * qCinv[1] - qP[0] * qCinv[2] + qP[1] * qCinv[3] + qP[2] * qCinv[0],
        qP[3] * qCinv[2] + qP[0] * qCinv[1] - qP[1] * qCinv[0] + qP[2] * qCinv[3],
        qP[3] * qCinv[3] - qP[0] * qCinv[0] - qP[1] * qCinv[1] - qP[2] * qCinv[2],
      ];
      const rqn = Math.hypot(rq[0], rq[1], rq[2], rq[3]) || 1;
      const inertia = J.loop_inertia?.[j] ?? 0, damping = J.loop_damping?.[j] ?? 0;
      const loopKind = t === JT.REVOLUTE ? 1 : t === JT.FIXED ? 2 : t === JT.PRISMATIC ? 3 : inertia > 0 || damping > 0 ? 4 : 0;
      const v4 = t === JT.FIXED || t === JT.PRISMATIC ? [rq[0] / rqn, rq[1] / rqn, rq[2] / rqn, rq[3] / rqn] : [...ac, 0];
      statF.set([pl, cl, bodyArt[J.child[j]], loopKind, xp[0], xp[1], xp[2], inertia, xc[0], xc[1], xc[2], damping,
        ...ap, 0, ...v4], (SF.SF_LOOP + i * 5) * 4);
    });
    // Mimic joints: one row per coordinate, follower and leader in one articulation.
    mimics.forEach((m, i) => statF.set([m.art, m.f, m.l, m.c1, m.fq, m.lq, m.c0, 0], (SF.SF_MIMIC + i * 2) * 4));
    const ctrl = S.control;
    let ctrlKind = 0, ctrlA = 0, ctrlB = 0;
    if (ctrl?.type === 'fader') {
      ctrlKind = 1; ctrlA = qMap.get(ctrl.fader_q); ctrlB = dofMap.get(ctrl.wheel_v);
      statF.set([ctrl.travel, ctrl.max_speed, 0, 0], SF.SF_CTRL * 4);
    } else if (ctrl?.type === 'crank') {
      ctrlKind = 2; ctrlA = qMap.get(ctrl.q_idx); ctrlB = dofMap.get(ctrl.dof);
      statF.set([ctrl.omega ?? -Math.PI, ctrl.ramp ?? 1.0, ctrl.lead ?? 250 / 3000, 0], SF.SF_CTRL * 4);
    } else if (ctrl?.type === 'plectoneme') {
      ctrlKind = 3;
      const totalAngle = (ctrl.turns ?? 6.0) * 2 * Math.PI;
      statF.set([totalAngle, ctrl.t_start ?? 0.5, ctrl.t_end ?? 6.5, 0], SF.SF_CTRL * 4);
    } else if (ctrl?.type === 'jump_rope_policy') {
      ctrlKind = 4;
      const H = ctrl.mlp_hidden ?? 32;
      const base = SF.SF_CTRL * 4;
      const reqQ = (idx) => {
        const m = qMap.get(idx);
        if (m === undefined) throw new Error(`jump_rope_policy: coord ${idx} not mapped`);
        return m;
      };
      const reqD = (idx) => {
        const m = dofMap.get(idx);
        if (m === undefined) throw new Error(`jump_rope_policy: dof ${idx} not mapped`);
        return m;
      };
      const hdr = [
        ctrl.omega ?? 5.5,
        Math.max(ctrl.ramp ?? 1.2, 1e-6),
        ctrl.phase_offset ?? 0.0,
        ctrl.mlp_action_scale ?? 0.45,
        ctrl.ref_pos?.[0] ?? 0,
        ctrl.ref_pos?.[1] ?? 0,
        ctrl.ref_pos?.[2] ?? 0.15,
        ctrl.ref_yaw ?? 0,
        reqQ(ctrl.duck_free_q),
        reqD(ctrl.duck_free_qd),
        ctrl.arm_dofs.length,
        ctrl.gripper_dofs.length,
        ctrl.duck_dofs.length,
        H,
        ctrl.jumping_enabled === false ? 0 : 1,
        0,
      ];
      statF.set(hdr, base);
      let k = base + 16;
      for (let i = 0; i < 14; i++) statF[k++] = reqD(ctrl.arm_dofs[i]);
      for (let i = 0; i < 14; i++) {
        for (let j = 0; j < 9; j++) statF[k++] = ctrl.arm_fourier[i][j];
      }
      for (let i = 0; i < 4; i++) statF[k++] = i < ctrl.gripper_dofs.length ? reqD(ctrl.gripper_dofs[i]) : 0;
      for (let i = 0; i < 4; i++) statF[k++] = i < ctrl.gripper_targets.length ? ctrl.gripper_targets[i] : 0;
      for (let i = 0; i < 14; i++) statF[k++] = reqQ(ctrl.duck_q_idx[i]);
      for (let i = 0; i < 14; i++) statF[k++] = reqD(ctrl.duck_dofs[i]);
      for (let i = 0; i < 14; i++) statF[k++] = ctrl.duck_home[i];
      for (let i = 0; i < 14; i++) statF[k++] = ctrl.duck_lower[i];
      for (let i = 0; i < 14; i++) statF[k++] = ctrl.duck_upper[i];
      for (let i = 0; i < 16; i++) statF[k++] = ctrl.jump_base[i];
      statF.set(ctrl.mlp_w1, k); k += H * 24;
      statF.set(ctrl.mlp_b1, k); k += H;
      statF.set(ctrl.mlp_w2, k); k += 14 * H;
      statF.set(ctrl.mlp_b2, k);
    }

    // Capacities.
    const MAXP = 16384, MAXC = 8192, MAXU = 2048, UH = 4096, WH = 16384;
    // Contact colors before the serial tail (Steel: 512); workgroup memory bounds the per-body mask.
    const ncolw = this.opts.colorWords ?? 2;
    // Contact row record in vec4s; torsional/rolling rows add 15.
    // Steel solver options (Steel's defaults), overridable per Sim through opts.solver.
    const SV = this.solver = { body_pair_cell_size: 0.06, cfm: 1e-6, relaxation: 1, baumgarte: 0.2, contact_speculative_scale: 1, contact_gap_gate: null,
      velocity_limit_activation_fraction: 0, contact_friction_gap_max: null, contact_friction_scale: 1, contact_shared_anchor: false, contact_friction_shared_anchor: false,
      contact_warmstart_decay: 1, restitution_velocity_threshold: 0.5, enable_restitution: true,
      contact_friction_position_iterations: -1, velocity_iterations: 0, joint_limit_activation_gap: null, ...S.solver, ...this.opts.solver };
    // Warm start: opts.warmStart (a scale), else Steel's contact_warmstart (off by default).
    this.opts.warmStart ??= SV.contact_warmstart ? 1 : 0;
    const iters = this.opts.iterations, fpi = SV.contact_friction_position_iterations;
    // Friction patches (Steel's friction anchors) are on unless friction_anchor_beta is 0.
    // Steel turns the anchors off for the coupled friction modes.
    const FMODES = ['fixed_normal', 'bisection', 'bisection_desaxce', 'coulomb_newton'];
    const fmode = FMODES.indexOf(SV.friction_mode ?? 'fixed_normal');
    if (fmode < 0) throw new Error(`friction_mode ${SV.friction_mode} is not supported`);
    const driveMode = SV.drive_mode ?? 'augmented';
    if (!['augmented', 'scaled', 'rows'].includes(driveMode)) throw new Error(`drive_mode ${SV.drive_mode} is not supported`);
    if (!['contact', 'longest_first'].includes(SV.propagation_color_order ?? 'contact')) throw new Error(`propagation_color_order ${SV.propagation_color_order} is not supported`);
    // Steel options the port does not take, at anything but their defaults.
    for (const [k, def] of [['enable_bilateral_preelimination', false], ['contact_surface_normal_velocity', false]]) {
      if (SV[k] !== undefined && SV[k] !== def) throw new Error(`${k}=${SV[k]} is not supported`);
    }
    if (SV.propagation_same_articulation_rows !== undefined && SV.propagation_same_articulation_rows !== false && !hasCables) {
      throw new Error(`propagation_same_articulation_rows=${SV.propagation_same_articulation_rows} is not supported`);
    }
    // Steel turns anchors off for the coupled friction modes; articulated angular rows need point friction.
    if (SV.enable_torsional_rolling_friction && (SV.friction_anchor_beta ?? 0) > 0) throw new Error('enable_torsional_rolling_friction needs friction_anchor_beta=0');
    // contact_compliance now allows friction_anchor_beta and warm-starting (5170ea5).
    const compliance = !!SV.contact_compliance;
    const anchorBeta = fmode > 0 || SV.enable_torsional_rolling_friction ? 0 : (SV.friction_anchor_beta ?? (compliance ? 0 : 0.2));
    // Angular friction rows: articulated contacts under enable_torsional_rolling_friction, free-body
    // contacts of shapes with steel:condim >= 4 (or the free_rigid_* overrides).
    const angArt = !!SV.enable_torsional_rolling_friction;
    const frMut = SV.free_rigid_torsional_friction ?? -1, frMur = SV.free_rigid_rolling_friction ?? -1;
    const angOn = angArt || frMut > 0 || frMur > 0 || S.shapes.some((s) => (s.condim ?? 3) >= 4);
    const torsOn = S.shapes.some((s) => (s.torsion_radius ?? 0) > 0);
    const sparseTors = torsOn && SV.sparse_torsion !== false;
    const MAXTORS = Math.min(MAXU, 256);
    // Pinch block validation (dda8723: no silent downgrades).
    const pinchStatus = validatePinchBlockConfig({
      ...SV,
      angular: angOn,
      torsion: torsOn,
      articulationCount: arts.length,
      hasNonFreeArticulation: arts.some((a) => links[a.linkStart]?.type !== JT.FREE),
      worldDofs: ND,
    });
    const pinchActive = pinchStatus.active;
    const pinchLayout = pinchBufferLayout(4, 16, MAXC);
    const convEps = SV.convergence_epsilon ?? 0;
    // Differentiable GPU tape & implicit adjoint (2afa45a / 282031a / 6d9f689).
    const diffOn = !!this.opts.differentiable;
    const maxTapeSteps = this.opts.maxTapeSteps ?? 64;
    const maxTapeContacts = this.opts.maxTapeContacts ?? Math.min(MAXC, 1024);
    const tapeLayout = diffOn ? tapeBufferLayout(maxTapeSteps, maxTapeContacts, Math.max(ND, 1), Math.max(NB, 1), angOn) : null;
    if (tapeLayout) {
      const maxBind = this.device.limits.maxStorageBufferBindingSize;
      for (const [name, bytes] of [
        ['tapeF', tapeLayout.sizes.tapeFBytes],
        ['tapeU', tapeLayout.sizes.tapeUBytes],
        ['adjointF', tapeLayout.sizes.adjointFBytes],
      ]) {
        if (bytes > maxBind) {
          throw new Error(`Differentiable tape buffer '${name}' (${(bytes / 1048576).toFixed(1)} MB) exceeds device.limits.maxStorageBufferBindingSize (${(maxBind / 1048576).toFixed(1)} MB); reduce maxTapeSteps or maxTapeContacts`);
        }
      }
    }
    this.differentiable = diffOn;
    this.tapeLayout = tapeLayout;
    this.tapeSteps = 0;
    this.tapeOverflowed = false;
    this._tapeHadInactive = false;
    this.tapeMassSnaps = [];
    this.massEpoch = 0;
    this._lastMassSnapEpoch = -1;
    this._lastMassSnap = null;
    const rawHertz = this.opts.contactHertz ?? SV.contact_hertz;
    const rawDamp = this.opts.contactDampingRatio ?? SV.contact_damping_ratio;
    const contactHertz = rawHertz ?? 0;
    const contactDampingRatio = rawDamp ?? 1.0;
    if (!Number.isFinite(contactHertz) || contactHertz < 0) {
      throw new Error(`contact_hertz must be finite and >= 0 (got ${contactHertz})`);
    }
    if (!Number.isFinite(contactDampingRatio) || contactDampingRatio < 0) {
      throw new Error(`contact_damping_ratio must be finite and >= 0 (got ${contactDampingRatio})`);
    }
    if (rawDamp !== undefined && rawDamp !== null && contactHertz <= 0) {
      throw new Error('contact_damping_ratio requires contact_hertz > 0');
    }
    if (contactHertz > 0 && compliance) {
      throw new Error('contact_hertz > 0 is incompatible with contact_compliance=true');
    }
    if (contactHertz > 0 && fmode > 0) {
      throw new Error(`contact_hertz > 0 requires friction_mode="fixed_normal" (got "${SV.friction_mode}")`);
    }
    const sleepMotion = SV.sleep_motion_threshold ?? 0;
    const sweepVel = !!SV.sweep_velocity_aabb;
    const PO = angOn ? 34 : 19;
    const FMO = PO + (anchorBeta > 0 || SV.contact_friction_shared_anchor ? 4 : 0);
    const TO = FMO + (fmode > 0 ? 2 : 0);
    const EO = TO + (torsOn && !sparseTors ? 5 : 0);
    const CO = EO + (angArt ? 4 : 0);
    const nest = !!SV.nesterov_momentum;
    const MO = CO + (compliance ? 1 : 0);
    const ROWS = MO + (nest ? 2 : 0);
    const P = { P_BODY: 0, P_SHAPE: NB * 2, P_AABB: NB * 2 + NS * 2, P_PREV: NB * 2 + NS * 4 };
    const MAXDENSE = 512;
    const NBATCH = 8;
    const RH = 1 << Math.ceil(Math.log2(Math.max(MAXC * 2, 256)));
    const NBP = Math.max(NB, 1);
    const rodNa = rodTree?.articulationCount ?? 0;
    const Sd = {};
    let so = 0;
    for (const [k, n] of [['S_HKEY', UH], ['S_HCNT', UH], ['S_SLOT2U', UH], ['S_CSLOT', MAXC], ['S_CLOCAL', MAXC],
      ['S_USIZE_TMP', MAXU], ['S_UKEY', MAXU], ['S_USIZE', MAXU], ['S_USTART', MAXU + 1], ['S_CSTART', ncolw * 32 + 2], ['S_META', 11], ['S_CORDER', MAXC], ['S_RK0', MAXC], ['S_RK1', MAXC], ['S_RK2', MAXC], ['S_KEPT', MAXC], ['S_OSTART', MAXU], ['S_LEAD', MAXC], ['S_SLOT', MAXC * 26], ['S_ROWOF', MAXC], ['S_RUNIT', MAXC], ['S_PCOL', MAXC], ['S_PORD', MAXC], ['S_UTC', MAXU], ['S_UTP', MAXU], ['S_UF', NB + NA + rodNa], ['S_UFF', NB + NA + rodNa],
      ['S_RCON', MAXC], ['S_WWIN', WH], ['S_UWOFF', UH], ['S_WALK', MAXC], ['S_WSLOT', MAXC + MAXDENSE],
      ['S_RHT', RH], ['S_SHCNT', NBP * NBATCH], ['S_SHLIST', NBP], ['S_SHACC', NBP * 12],
      ['S_LINKHIT', NBP],
      ['S_UTORS', sparseTors ? MAXU : 1], ['S_TMEM', sparseTors ? MAXC : 1],
      ['S_PINCH_OWNED', pinchActive ? MAXC : 1],
      ['S_UH_EXT', 1], ['S_WH_EXT', 2], ['S_WH_LIST', (MAXC + MAXDENSE) * 2],
      ['S_AH_EXT', 2], ['S_AH_LIST', anchorBeta > 0 ? MAXU * 4 : 1],
      ['S_PACT_CNT', 1], ['S_PACT_LIST', anchorBeta > 0 ? MAXU : 1]]) {
      Sd[k] = so; so += n;
    }
    // solveIslands: contact islands solved side by side, one solve workgroup per bin of islands. Paths whose state spans
    // the whole scene (pinch blocks, the convergence exit, the gradient tape, longest_first) keep the single workgroup.
    const nodes = NB + NA + rodNa;
    const bins = this.opts.solveIslands && nodes > 1 && nodes <= Math.min(1024, this.device.limits.maxComputeInvocationsPerWorkgroup, NB * ncolw) && !pinchActive && !(convEps > 0) && !this.opts.differentiable
      && SV.propagation_color_order !== 'longest_first' ? SOLVE_BINS : 1;
    if (bins > 1) {
      const table = bins * (ncolw * 32 + 2);
      for (const [k, n] of [['S_BNODE', nodes], ['S_BUNIT', MAXU], ['S_BMETA', bins * 2], ['S_BCSTART', table], ['S_BCUR', table]]) { Sd[k] = so; so += n; }
    }
    const amort = resolveAmortizationSchedule(this.opts, SV, {
      differentiable: !!this.opts.differentiable,
      hasCompliance: compliance,
      hasTorsion: torsOn,
      finiteGapGate: SV.contact_gap_gate != null && Number.isFinite(SV.contact_gap_gate),
      finiteFrictionGapMax: SV.contact_friction_gap_max != null && Number.isFinite(SV.contact_friction_gap_max),
      driveModeScaled: SV.drive_mode === 'scaled',
      hasCables,
      hasPinch: pinchActive,
      hasDirectClosure: directClosureOn,
      hasLoops: loops.length > 0,
      hasLongestFirst: SV.propagation_color_order === 'longest_first',
    });
    this.amortization = amort;
    const A = {};
    let ao = 0;
    const NQ = q0.length;
    const NDA = Math.max(1, ...arts.map((a) => a.dofCount));
    // Dense rows carry four more values when frozen micro-steps rebuild their bias (prepare.js),
    // and nine more values when differentiable tape capture records self-contact/loop/mimic metadata.
    const DDIFF = amort.prepareInterval > 1 ? 29 : 25;
    const DHDR = diffOn ? DDIFF + 9 : DDIFF, DPS = DHDR + 6 * NDA;
    const wl = closPlan?.sizes.workLayout;
    const aEntries = [
      ['A_Q', NQ], ['A_QD', ND], ['A_QDH', ND], ['A_INT', ND], ['A_TGT', ND], ['A_TGTV', ND],
      ['A_LIM', 2 * ND], ['A_DRV', ND], ['A_JFL', ND], ['A_JF', ND], ['A_BF', NB * 8], ['A_SLP', (NB + NA + rodNa) * 4],
      ['A_SLP_POSE', sleepMotion > 0 ? NB * 8 : 0],
      ['A_FRIC', ND], ['A_HINV', ND], ['A_LINK', Math.max(NL, 1) * LB], ['A_SNAP', NB * 8 + ND], ['A_VMEAN', amort.prepareInterval > 1 ? NB * 8 + ND : 0], ['A_VLG', ND + NB * 6], ['A_VSC', SO.enable_joint_velocity_limits ? ND : 0],
      ['A_AVL', NA], ['A_LG', ND], ['A_RL', ND], ['A_RLN', NA], ['A_ULOAD', anchorBeta > 0 ? MAXU : 0],
      ['A_TORS', sparseTors ? MAXTORS * 20 : 0],
      ['A_DENSE', MAXDENSE * DPS],
      ['A_CLOS_J', wl?.jFloats ?? 0], ['A_CLOS_Y', wl?.yFloats ?? 0], ['A_CLOS_RHS', wl?.rhsFloats ?? 0],
      ['A_CLOS_LAM', wl?.lamFloats ?? 0], ['A_CLOS_VLAM', wl?.vlamFloats ?? 0], ['A_CLOS_G', wl?.gFloats ?? 0],
      ['A_CLOS_BASIS', wl?.basisFloats ?? 0], ['A_CLOS_WARM', wl?.warmFloats ?? 0],
      ['A_CLOS_SKIP', wl?.skipFloats ?? 0], ['A_CLOS_FACTORED', wl?.factoredFloats ?? 0],
    ];
    if (rodTree) {
      aEntries.push(
        ['A_ROD_Q', rodTree.coordCount], ['A_ROD_QD', rodTree.dofCount], ['A_ROD_VHAT', rodTree.dofCount],
        ['A_ROD_TAU', rodTree.dofCount], ['A_ROD_MMAT', rodTree.jointCount * 36], ['A_ROD_REC', rodTree.jointCount * 148],
        ['A_ROD_ACC', rodTree.bodyCount * 48], ['A_ROD_TWIST', rodTree.bodyCount * 6], ['A_ROD_DAHL', rodTree.jointCount * 8],
        ['A_ROD_SLP', rodTree.articulationCount * 2], ['A_ROD_IMP', rodTree.bodyCount * 6],
        ['A_ROD_EXTRA', rodTree.bodyCount * 12], ['A_ROD_MAXJ', rodTree.articulationCount],
        ['A_ROD_TOUCH', rodTree.articulationCount], ['A_ROD_CLOS', Math.max(rodTree.closures.length, 1) * 16], ['A_ROD_CLOS_K', Math.max(rodTree.closures.length, 1) * 36], ['A_ROD_ANC_IMP', Math.max(rodTree.articulationCount, 1) * 48],
        ['A_ROD_RESP', rodTree.bodyCount * 36], ['A_ROD_RESP_EXACT', rodTree.bodyCount * 36],
        ['A_ROD_ACT', rodTree.bodyCount], ['A_ROD_WGT', rodTree.bodyCount],
        ['A_ROD_CHUNK', Math.max(rodTree.chunkCount ?? 0, 1) * 36],
      );
    }
    // Track held targets in the checkpointed state. Built-in controllers
    // can rewrite commands after sleep evaluation and must remain awake.
    if (SV.enable_sleeping && SV.sleep_stationary_drives && ND && !ctrlKind) aEntries.push(['A_SLP_TGT', ND], ['A_SLP_QD', ND]);
    // A brake is a held control, distinct from passive joint friction.
    // Its value and wake history travel with the other articulation state.
    if (this.opts.jointBrakes && ND) {
      aEntries.push(['A_BRAKE', ND]);
      if (SV.enable_sleeping) aEntries.push(['A_SLP_BRAKE', ND]);
    }
    for (const [k, n] of aEntries) {
      A[k] = ao; ao += Math.max(n, 1);
    }
    const sgOn = this.device.features.has('subgroups') ? 1 : 0;
    const adapterInfo = this.device.adapterInfo ?? this.device._steelAdapterInfo;
    const sg32On = sgOn && adapterInfo?.subgroupMinSize === 32 && adapterInfo?.subgroupMaxSize === 32 && this.device.limits.maxComputeInvocationsPerWorkgroup >= 32 ? 1 : 0;
    const solveDirSram = (closPlan?.constants?.NCLOS_BLOCKS ?? 0) > 0 ? 13800 : 0;
    const solvePinchSram = pinchActive ? pinchLayout.constants.PINCH_SHG * 4 + pinchLayout.constants.PINCH_NB * (sg32On ? 36 : 48) + (sg32On ? 32 : 288) : 0;
    const solveBaseSram = NBP * 2 * 32 + Math.max(ND, 1) * 4 + (ncolw * 32 + 2) * 12 + 1024 + (closPlan?.constants?.MAX_BLOCK_ROWS ?? 1) * 8 + 384 + solveDirSram + solvePinchSram;
    const rodChunkCount = rodTree?.chunkCount ?? 0;
    let rodMaxArtChunks = 0;
    let rodAllChunked = rodTree && rodChunkCount > 0 ? 1 : 0;
    if (rodTree && rodChunkCount > 0) {
      for (let a = 0; a < rodTree.articulationCount; a++) {
        const cm = rodTree.rodStatU[rodTree.layout.RU_CHUNK_ART + a * 2 + 1];
        rodMaxArtChunks = Math.max(rodMaxArtChunks, cm);
        if (cm < 2) rodAllChunked = 0;
      }
    }
    const rodAllSpatial =
      SV.rod_all_spatial !== false &&
      rodTree &&
      rodTree.artFlags.every((f) => (f & 32) !== 0) &&
      rodTree.jointDofCount.every((d) => d === 0 || d === 6) &&
      Array.from({ length: rodTree.articulationCount }, (_, a) => a).every(
        (a) => rodTree.rodStatU[rodTree.layout.RU_ANCHOR + a * 2] === 0 || rodTree.jointDofCount[rodTree.artJointStart[a]] === 0
      )
        ? 1
        : 0;
    const rodChunkLevels = 0;
    const rodClampSram = (rodTree?.closures?.length ?? 0) > 0 ? Math.max(rodTree.closures.length, 1) * 84 : 0;
    const rodChunkSram = rodChunkCount * 48 + Math.max(rodTree?.articulationCount ?? 1, 1) * 28 + rodClampSram + 192;
    const rodChunkOn = SV.rod_chunk_scan !== false && rodAllSpatial === 1 && rodChunkCount > 0 && rodChunkCount <= 128 && solveBaseSram + rodChunkSram <= 31500 ? 1 : 0;
    const rodChunk2Lvl = 0;
    const rodPropInt = Math.max(1, Math.floor(SV.propagation_interval ?? 1));
    const rodSplitSame = SV.propagation_split_same_articulation_rows !== false ? 1 : 0;
    if (this.worlds > 1) {
      const blocked = Object.entries({
        differentiable: diffOn, cables: hasCables, 'pinch blocks': pinchActive, 'direct loop closures': directClosureOn, 'SDF meshes': NSDF > 0,
      }).filter(([, on]) => on).map(([name]) => name);
      if (blocked.length) throw new Error(`worlds > 1 does not support ${blocked.join(', ')}`);
    }
    this.C = {
      ...(this.worlds > 1 && { WORLDS: this.worlds }), TGT_HELD: S.targets_held ? 1 : 0, NEST: nest ? 1 : 0, MO, NB, NBP, NBP2: NBP * 2, NCOLW: ncolw, NCOL: ncolw * 32, NBATCH, RH, NS, NA, NAP: Math.max(NA, 1), NL, ND, NDP: Math.max(ND, 1),
      NLOOP: loops.length, NMIMIC: mimics.length, CTRL_KIND: ctrlKind, CTRL_A: ctrlA, CTRL_B: ctrlB,
      NLP: Math.max(NL, 1), NDA, JDIM: 3 * NDA, MAXDENSE, DDIFF, DHDR, DPS, DIFF_TAPE: diffOn ? 1 : 0, MAXP, MAXC, MAXU, UH, WH, ROWS, PO, FMO, FMODE: fmode, PATCH: anchorBeta > 0 ? 1 : 0, F_ANCHOR_BETA: anchorBeta,
      EXTRA: anchorBeta > 0 || SV.contact_friction_shared_anchor ? 1 : 0, SHARED: SV.contact_shared_anchor ? 1 : 0, FSHARED: SV.contact_friction_shared_anchor ? 1 : 0,
      F_CFM: SV.cfm, F_OMEGA: SV.relaxation, F_SPEC: SV.contact_speculative_scale, F_GAP_GATE: SV.contact_gap_gate ?? 1e30,
      F_FGAP: SV.contact_friction_gap_max ?? 1e30, F_FSCALE: SV.contact_friction_scale, F_REST_SPEED: SV.restitution_velocity_threshold,
      REST: SV.enable_restitution && !SV.contact_compliance ? 1 : 0,
      PWG: Math.min(1024, this.device.limits.maxComputeInvocationsPerWorkgroup),  // prepare workgroup
      // Contact sort block: keys sorted in workgroup memory (vec4 per key).
      CSB: this.device.limits.maxComputeWorkgroupStorageSize >= 32768 ? 1024 : 512,
      CTI: SV.row_schedule === 'contact_then_internal' ? 1 : 0,
      SLEEP: SV.enable_sleeping ? 1 : 0, F_SLEEP_LIN: SV.sleep_linear_threshold ?? 0.05, F_SLEEP_ANG: SV.sleep_angular_threshold ?? 0.15,
      F_SLEEP_TIME: SV.sleep_quiet_time ?? 0.5,
      SLEEP_MOTION: sleepMotion > 0 ? 1 : 0, F_SLEEP_MOTION: sleepMotion > 0 ? sleepMotion : 0.005,
      CONV_EPS_ON: convEps > 0 ? 1 : 0, F_CONV_EPS: convEps,
      HERTZ: contactHertz > 0 ? 1 : 0, F_CONTACT_HERTZ: contactHertz, F_CONTACT_DAMPING: contactDampingRatio,
      SAMPLE_SUBSTEPS: amort.collisionInterval,
      SPARSE_TORS: sparseTors ? 1 : 0, MAXTORS,
      HAS_HULL_ADJ: shapes.some((s) => s.hull && !s.plane && !(s.mesh && s.sdf) && !(s.prim?.kind > 0) && s.hull.nv > 32) ? 1 : 0,
      HAS_LARGE_HULL: shapes.some((s) => s.hull && !s.plane && !(s.mesh && s.sdf) && !(s.prim?.kind > 0) && s.hull.nv > 16) ? 1 : 0,
      HAS_SDF: NSDF > 0 ? 1 : 0, SWEEP_VEL: sweepVel ? 1 : 0, DETECT_EVERY_SUBSTEP: amort.collisionInterval === 1 ? 1 : 0,
      PREP_AMORT: amort.prepareInterval > 1 ? 1 : 0,
      HAS_HULLS: shapes.some((s) => !s.plane && !(s.mesh && s.sdf) && !(s.prim?.kind > 0)) ? 1 : 0,
      HAS_PRIM: shapes.some((s) => !s.plane && !(s.mesh && s.sdf) && (s.prim?.kind ?? 0) > 0) ? 1 : 0,
      HAS_FREE_BODIES: bodyKind.some((k) => k === 1) ? 1 : 0,
      SDF_NEED_FALLBACK: (() => {
        const sc = shapes.filter((s) => s.mesh && s.sdf).length;
        return (sc * (sc - 1)) / 2 > sdfMaxPairs({ MAXC }) ? 1 : 0;
      })(),
      DIRECT_CLOSURE: directClosureOn ? 1 : 0,
      PINCH_BLOCKS: pinchActive ? 1 : 0,
      HAS_CABLES: hasCables ? 1 : 0,
      ...(closPlan ? closPlan.constants : {}),
      ...(pinchActive ? pinchLayout.constants : {}),
      ...(tapeLayout ? tapeLayout.constants : {}),
      ...(rodTree ? {
        ROD_NA: rodTree.articulationCount, ROD_NJ: rodTree.jointCount, ROD_NB: rodTree.bodyCount,
        ROD_REACTION:
          rodTree.closures.some((c) => c.anchorSceneBody >= 0 && [1, 2].includes(this.bodyKind[c.anchorSceneBody])) ||
          Array.from({ length: rodTree.articulationCount }, (_, a) => rodTree.rodStatU[rodTree.layout.RU_ANCHOR + a * 2] - 1).some(
            (sb) => sb >= 0 && [1, 2].includes(this.bodyKind[sb]),
          )
            ? 1
            : 0,
        ROD_ND: rodTree.dofCount, ROD_NC: rodTree.coordCount, ROD_NCLOS: rodTree.closures.length,
        ROD_NCHUNK: rodChunkCount, ROD_CHUNK_ON: rodChunkOn, ROD_CHUNK_LEVELS: rodChunkLevels, ROD_CHUNK_2LVL: rodChunk2Lvl, ROD_ALL_CHUNKED: rodChunkOn ? rodAllChunked : 0, ROD_PROP_INT: rodPropInt, ROD_SPLIT_SAME: rodSplitSame,
        ROD_ALL_SPATIAL: rodAllSpatial,
        ROD_HAS_DC6: rodTree.jointDofCount.some((d) => d === 6) ? 1 : 0,
        ROD_HAS_DC3: rodTree.jointDofCount.some((d) => d === 3) ? 1 : 0,
        ROD_HAS_DC1: rodTree.jointDofCount.some((d) => d === 1) ? 1 : 0,
        ROD_SLEEP_ON: SV.enable_sleeping ? 1 : 0, ROD_SLEEP_STEPS: 16,
        F_ROD_SLEEP_LIN: SV.sleep_linear_threshold ?? 0.01, F_ROD_SLEEP_ANG: SV.sleep_angular_threshold ?? 0.05,
        ROD_WARM_ON: this.opts.warmStart > 0 ? 1 : 0, ROD_CLOS_ON: rodTree.closures.length > 0 ? 1 : 0,
        F_ROD_LDAMP: SV.linear_damping ?? 0, F_ROD_ADAMP: SV.angular_damping ?? 0.05, F_ROD_MASS_LOAD: 0,
      } : {}),
      DRIVE_ROWS: driveMode === 'rows' ? 1 : 0, DRIVE_SCALED: driveMode === 'scaled' ? 1 : 0,
      VEL_DRIVE_ACTIVE: SV.velocity_drive_mode === 'active' ? 1 : 0,
      FUSE_VLIM: SV.fuse_joint_velocity_limits === false ? 0 : 1, VLIM_ON: SO.enable_joint_velocity_limits ? 1 : 0, FSTART: fpi < 0 ? 0 : iters - Math.min(fpi, iters), VELITERS: SV.velocity_iterations, AH: 4096, ANG: angOn ? 1 : 0, ANG_ART: angArt ? 1 : 0, F_FR_MUT: frMut, F_FR_MUR: frMur, JFL: dofs.some((d) => d.loadCoef > 0) ? 1 : 0, TORS: torsOn ? 1 : 0, TO, EO, PYRAMID: SV.torsional_rolling_friction_cone === 'pyramidal' ? 1 : 0, CO, COMPL: compliance ? 1 : 0, F_CREEP: SV.torsional_rolling_friction_creep_speed ?? 0, F_BP_CELL: SV.body_pair_cell_size, LONGEST_FIRST: SV.propagation_color_order === 'longest_first' ? 1 : 0, SG: sgOn, SG32: sg32On, F_VLIM_FRAC: SV.velocity_limit_activation_fraction, F_JL_GAP: Math.min(SV.joint_limit_activation_gap ?? 0.05, 1e30), F_JL_SPEED: SV.joint_limit_activation_gap == null ? 2 : 0, VLIM_FREE: S.bodies.max_linear_velocity || S.bodies.max_angular_velocity ? 1 : 0, JT_REVOLUTE: JT.REVOLUTE, JT_PRISMATIC: JT.PRISMATIC, JT_BALL: JT.BALL, JT_FIXED: JT.FIXED, JT_FREE: JT.FREE, JT_DISTANCE: JT.DISTANCE, JT_D6: JT.D6, JT_CABLE: JT.CABLE,
      FRICTION_COMBINE: COMBINE.indexOf(SO.friction_combine ?? 'average'), RESTITUTION_COMBINE: COMBINE.indexOf(SO.restitution_combine ?? 'average'),
      JM: links.some((l) => l.ndof > 3) ? 6 : 3,  // widest joint; sizes per-thread path buffers
      MAXPATH: Math.max(1, ...links.reduce((d, l) => (d.push(l.parent >= 0 ? d[l.parent] + 1 : 1), d), [])),  // deepest root path
      MAXLP: Math.max(1, ...arts.map((a) => a.linkCount)),
      ...SF, ...SU, ...RF, ...RU, ...P, ...Sd, ...A,
    };
    if (bins > 1) {
      this.C.BINS = bins;
      // Only this cable kernel propagates one complete tree per lane. Anchors, clamps and
      // chunk scans still require the shared workgroup and its reaction/scan barriers.
      this.C.ROD_BINS = rodAllSpatial && !rodChunkOn && !rodTree.closures.length &&
        rodTree.artJointStart.every((_, a) => rodTree.rodStatU[rodTree.layout.RU_ANCHOR + a * 2] === 0) ? 1 : 0;
      // The level-parallel articulation path (solve.js, artPar) updates every articulation in one workgroup.
      this.C.BIN_PIN_ARTS = NA > 0 && NA <= 4 && NL >= 8 && this.C.MAXLP >= 8 && this.C.MAXPATH <= 8 ? 1 : 0;
    }
    this.layout = { SF, SU, RF, RU, P, Sd, A };
    this.statF = statF;
    this.closPlan = closPlan;
    this.pinchActive = pinchActive;
    this.pinchStatus = pinchStatus;
    this.rodTree = rodTree;

    const dev = this.device;
    // Every world has its own range of each writable buffer; the scene's constants are shared.
    const worlds = this.worlds;
    this.worldBytes = {};
    const mk = (name, bytes, data) => {
      const own = Math.max(16, Math.ceil(bytes / 16) * 16);
      this.worldBytes[name] = own;
      const b = dev.createBuffer({ label: name, size: SHARED_BUFFERS.has(name) ? own : own * worlds, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
      if (data) dev.queue.writeBuffer(b, 0, data);
      return b;
    };
    const artInit = new Float32Array(ao);
    artInit.set(q0, A.A_Q);
    artInit.set(tq0, A.A_TGT);
    artInit.set(tqd0, A.A_TGTV);
    if (rodTree) {
      artInit.set(rodTree.defaultQ, A.A_ROD_Q);
      artInit.set(rodTree.defaultQd, A.A_ROD_QD);
      for (let a = 0; a < rodTree.articulationCount; a++) artInit[A.A_ROD_MAXJ + a] = rodTree.artJointEnd[a] - 1;
    }
    const bodyVel = new Float32Array(NB * 8);
    S.bodies.twist?.forEach((t, b) => { if (bodyKind[b] === 1) bodyVel.set([t[0], t[1], t[2], 0, t[3], t[4], t[5], 0], b * 8); });
    // Floating-base roots: twist -> free-joint qd (joint origin velocity, angular velocity; identity joint frames).
    for (const l of links) {
      const t = S.bodies.twist?.[l.body];
      if (l.type !== JT.FREE || l.parent >= 0 || !t) continue;
      const bq = S.bodies.q[l.body];
      const rc = quatRotate([bq[3], bq[4], bq[5], bq[6]], S.bodies.com[l.body]);
      const w = [t[3], t[4], t[5]];
      const v = [t[0] - (w[1] * rc[2] - w[2] * rc[1]), t[1] - (w[2] * rc[0] - w[0] * rc[2]), t[2] - (w[0] * rc[1] - w[1] * rc[0])];
      artInit.set([...v, ...w], A.A_QD + l.dof);
    }
    // A distance joint's coordinates are the pose of its child frame in the joint frame, and joints.qd is their rate.
    for (const l of links) {
      if (l.type !== JT.DISTANCE || !J.qd) continue;
      artInit.set(J.qd.slice(J.qd_start[l.joint], J.qd_start[l.joint] + 6), A.A_QD + l.dof);
    }
    this.initial = { bodyPose: bodyPose.slice(), bodyVel, art: artInit.slice() };
    this.buffers = {
      statF: mk('statF', statF.byteLength, statF),
      statU: mk('statU', statU.byteLength, statU),
      poses: mk('poses', (NB * 4 + NS * 4) * 16),
      vel: mk('vel', NB * 2 * 16),
      counters: mk('counters', 64),
      pairs: mk('pairs', MAXP * 8),
      contacts: mk('contacts', MAXC * (amort.collisionInterval > 1 ? 8 : 6) * 16),  // contact records, shape friction pairs, [+ body-local witnesses when N_col > 1]
      sched: mk('sched', so * 4),
      rows: mk('rows', MAXC * (ROWS + 2) * 16),
      warm: mk('warm', (WH * 10 + 4096 * 30) * 4),  // contact impulses, then friction anchors
      art: mk('art', ao * 4),
      stats: mk('stats', 64),
      indirect: dev.createBuffer({ label: 'indirect', size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT }),
      scratch: mk('scratch', Math.max(MAXC, NSDF > 0 ? sdfMaxPairs({ MAXC }) * SDF_CHUNKS * SDF_SLOTS * 2 : 0) * 16),  // contact sort keys + SDF winner payloads
      craw: mk('craw', MAXC * 6 * 16),  // narrowphase contacts before the sort
      pinchU: mk('pinchU', pinchActive ? pinchLayout.buffers.pinchU.bytes : 16),
      pinchF: mk('pinchF', pinchActive ? pinchLayout.buffers.pinchF.bytes : 16),
    };
    this.statsSize = 64;
    this.reset();

    // Pipelines.
    const forWorlds = (code, uses, bufferOf = (u) => u) => worlds === 1 ? code
      : worldsWGSL(code, Object.fromEntries(uses.filter((u) => !SHARED_BUFFERS.has(u)).map((u) => [u, this.worldBytes[bufferOf(u)] / elementBytes(u)])));
    const kernels = {
      shapes: [shapesWGSL, sweepVel ? ['statF', 'statU', 'poses', 'vel'] : ['statF', 'statU', 'poses']],
      broad: [broadWGSL, sweepVel ? ['statF', 'statU', 'poses', 'vel', 'counters', 'pairs'] : ['statF', 'statU', 'poses', 'counters', 'pairs']],
      args: [argsWGSL, ['counters', 'indirect']],
      narrow: [narrowWGSL, NSDF > 0 ? ['statF', 'statU', 'poses', 'counters', 'pairs', 'contacts', 'sched'] : ['statF', 'statU', 'poses', 'counters', 'pairs', 'contacts']],
      csort: [csortWGSL, ['counters', 'contacts', 'scratch', 'craw']],
      ...(amort.collisionInterval > 1 ? {
        contactStore: [contactStoreWGSL, ['poses', 'counters', 'contacts']],
        contactUpdate: [contactUpdateWGSL, ['poses', 'counters', 'contacts']],
      } : {}),
      ...(this.C.LONGEST_FIRST === 1 ? { prepare: [prepareWGSL, ['statF', 'statU', 'poses', 'vel', 'counters', 'contacts', 'sched', 'rows', 'warm', 'art']] } : {}),
    };
    const multiStageKernels = {
      ...(this.C.LONGEST_FIRST === 0 ? { prepare: prepareSplitStages(this.C) } : {}),
      solve: solveSplitStages(this.C, hasCables ? { cablesWGSL: rodTreeSolveHooksWGSL(this.C) } : {}),
    };
    if (NSDF > 0) {
      kernels.narrowSdf = [narrowSdfWGSL, ['statF', 'statU', 'poses', 'counters', 'sched', 'scratch']];
      kernels.narrowSdfFlush = [narrowSdfFlushWGSL, ['statF', 'statU', 'counters', 'sched', 'scratch', 'craw']];
    }
    if (directClosureOn) {
      kernels.closureBuild = [closureBuildWGSL, CLOSURE_USES];
      kernels.closureSolve = [closureSolveWGSL, CLOSURE_USES];
    }
    if (pinchActive) {
      const PINCH_USES = ['statF', 'statU', 'poses', 'vel', 'counters', 'sched', 'rows', 'art', 'pinchU', 'pinchF'];
      kernels.pinchDetect = [pinchDetectWGSL, PINCH_USES, 'pinch_detect'];
    }
    if (hasCables) {
      const ROD_USES = ['statF', 'statU', 'poses', 'vel', 'art'];
      kernels.rodTreeForward = [rodTreeForwardWGSL, ROD_USES];
      kernels.rodTreeFactor = [rodTreeFactorWGSL, ROD_USES];
      kernels.rodTreeIntegrate = [rodTreeIntegrateWGSL, ROD_USES];
    }
    // Pipelines with identical source are compiled once per device and shared by later Sims.
    const cache = PIPELINES.get(dev) ?? PIPELINES.set(dev, new Map()).get(dev);
    this.paramLayout = cache.get('params') ?? cache.set('params', dev.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }] })).get('params');
    this.pipes = {};
    const pending = [];
    for (const [name, [gen, uses, entryPoint = 'main']] of Object.entries(kernels)) {
      const code = name === 'args' ? gen(this.C, worlds) : forWorlds(gen(this.C), uses, (u) => (name === 'narrow' && u === 'contacts' ? 'craw' : u));
      const key = `${name}:${entryPoint}\n${code}`;
      let entry = cache.get(key);
      if (!entry) {
        const shaderModule = dev.createShaderModule({ label: name, code });
        const layout = dev.createBindGroupLayout({
        entries: uses.map((u) => ({
          binding: BUFFER_NAMES.indexOf(u),
          visibility: GPUShaderStage.COMPUTE,
            buffer: { type: u === 'statF' || u === 'statU' ? 'read-only-storage' : 'storage' },
          })),
        });
        const desc = {
          label: name,
          layout: dev.createPipelineLayout({ bindGroupLayouts: [layout, this.paramLayout] }),
          compute: { module: shaderModule, entryPoint },
        };
        entry = { module: shaderModule, layout, desc, pipeline: null, compiling: null };
        if (name === 'csort') {
          // One pipeline per sort stage; stage pipelines compile with the rest below.
          entry.stages = this.sortStages().map((st) => {
            const sd = { ...desc, compute: { module: shaderModule, entryPoint: st.entry, constants: st.constants } };
            return { ...st, pipeline: this.opts.asyncCompile ? null : dev.createComputePipeline(sd), desc: sd };
          });
          entry.pipeline = true;
        } else if (name === 'rodTreeForward') {
          entry.stages = [
            { entry: 'main_fk', groups: Math.max(1, Math.ceil(this.C.ROD_NA / 64)) },
            { entry: 'main_prep', groups: Math.max(1, Math.ceil(this.C.ROD_NJ / 64)) },
          ].map((st) => {
            const sd = { ...desc, compute: { module: shaderModule, entryPoint: st.entry } };
            return { ...st, pipeline: this.opts.asyncCompile ? null : dev.createComputePipeline(sd), desc: sd };
          });
          entry.pipeline = true;
        } else if (name === 'rodTreeFactor' && this.C.ROD_ALL_SPATIAL === 1) {
          const rodFacStages = [{ entry: 'main_bwd', groups: Math.max(1, Math.ceil(this.C.ROD_NA / 64)) }];
          if (this.C.ROD_CHUNK_ON === 1) {
            rodFacStages.push({ entry: 'main_chunks', groups: Math.max(1, Math.ceil(this.C.ROD_NCHUNK / 64)) });
            rodFacStages.push({ entry: 'main_fwd_chunks', groups: 1 });
          } else {
            rodFacStages.push({ entry: 'main_fwd', groups: Math.max(1, Math.ceil(this.C.ROD_NA / 64)) });
          }
          entry.stages = rodFacStages.map((st) => {
            const sd = { ...desc, compute: { module: shaderModule, entryPoint: st.entry } };
            return { ...st, pipeline: this.opts.asyncCompile ? null : dev.createComputePipeline(sd), desc: sd };
          });
          entry.pipeline = true;
        } else if (name === 'rodTreeFactor' && this.C.SG32 === 1) {
          const rodFacStages = [
            { entry: 'main_bwd', groups: Math.max(1, Math.ceil(this.C.ROD_NA / 10)) },
            { entry: 'main_fwd', groups: Math.max(1, Math.ceil(this.C.ROD_NA / 10)) },
          ];
          entry.stages = rodFacStages.map((st) => {
            const sd = { ...desc, compute: { module: shaderModule, entryPoint: st.entry } };
            return { ...st, pipeline: this.opts.asyncCompile ? null : dev.createComputePipeline(sd), desc: sd };
          });
          entry.pipeline = true;
        } else if (name === 'rodTreeIntegrate') {
          entry.stages = [
            { entry: 'main_int', groups: Math.max(1, Math.ceil(this.C.ROD_NJ / 64)) },
            { entry: 'main_fk_post', groups: Math.max(1, Math.ceil(this.C.ROD_NA / 64)) },
          ].map((st) => {
            const sd = { ...desc, compute: { module: shaderModule, entryPoint: st.entry } };
            return { ...st, pipeline: this.opts.asyncCompile ? null : dev.createComputePipeline(sd), desc: sd };
          });
          entry.pipeline = true;
        }
        cache.set(key, entry);
      }
      if (entry.stages) {
        this.pipes[name] = { pipeline: true, stages: entry.stages, group: dev.createBindGroup({
          layout: entry.layout,
          entries: uses.map((u) => ({ binding: BUFFER_NAMES.indexOf(u), resource: { buffer: this.buffers[u] } })),
        }) };
        for (const st of entry.stages) {
          if (!st.pipeline) { st.compiling ??= dev.createComputePipelineAsync(st.desc).then((pl) => { st.pipeline = pl; }); pending.push(st.compiling); }
        }
        continue;
      }
      // The narrowphase writes its contacts to craw; the sort lays them out in contacts.
      const bufferFor = (u) => (name === 'narrow' && u === 'contacts' ? this.buffers.craw : this.buffers[u]);
      const group = dev.createBindGroup({
        layout: entry.layout,
        entries: uses.map((u) => ({ binding: BUFFER_NAMES.indexOf(u), resource: { buffer: bufferFor(u) } })),
      });
      this.pipes[name] = { pipeline: entry.pipeline, group, module: entry.module };
      if (entry.pipeline) continue;
      if (this.opts.asyncCompile) {
        const e = entry;
        e.compiling ??= dev.createComputePipelineAsync(e.desc).then((p) => { e.pipeline = p; return p; });
        pending.push(e.compiling.then((p) => { this.pipes[name].pipeline = p; }));
      } else {
        entry.pipeline = dev.createComputePipeline(entry.desc);
        this.pipes[name].pipeline = entry.pipeline;
      }
    }
    // Parallel-compiled multi-module compute stages (prepare split + solve split).
    for (const [name, stageSpecs] of Object.entries(multiStageKernels)) {
      const stages = stageSpecs.map((source) => {
        const spec = { ...source, code: forWorlds(source.code, source.uses) };
        const ep = spec.entryPoint ?? 'main';
        const key = `${spec.name}:${ep}\n${spec.code}`;
        let entry = cache.get(key);
        if (!entry) {
          const shaderModule = dev.createShaderModule({ label: spec.name, code: spec.code });
          const layout = dev.createBindGroupLayout({
            entries: spec.uses.map((u) => ({
              binding: BUFFER_NAMES.indexOf(u),
              visibility: GPUShaderStage.COMPUTE,
              buffer: { type: u === 'statF' || u === 'statU' ? 'read-only-storage' : 'storage' },
            })),
          });
          const desc = {
            label: spec.name,
            layout: dev.createPipelineLayout({ bindGroupLayouts: [layout, this.paramLayout] }),
            compute: { module: shaderModule, entryPoint: ep },
          };
          entry = { module: shaderModule, layout, desc, pipeline: null, compiling: null };
          cache.set(key, entry);
        }
        const group = dev.createBindGroup({
          layout: entry.layout,
          entries: spec.uses.map((u) => ({ binding: BUFFER_NAMES.indexOf(u), resource: { buffer: this.buffers[u] } })),
        });
        const st = { name: spec.name, entry: ep, groups: spec.groups ?? 1, pipeline: entry.pipeline, group };
        if (!entry.pipeline) {
          if (this.opts.asyncCompile) {
            const e = entry;
            e.compiling ??= dev.createComputePipelineAsync(e.desc).then((p) => { e.pipeline = p; return p; });
            pending.push(e.compiling.then((p) => { st.pipeline = p; }));
          } else {
            entry.pipeline = dev.createComputePipeline(entry.desc);
            st.pipeline = entry.pipeline;
          }
        }
        return st;
      });
      this.pipes[name] = { pipeline: true, stages };
    }
    // Differentiable GPU tape & adjoint buffers + pipelines (@group(2)).
    if (diffOn && tapeLayout) {
      const mkTape = (name, size) => dev.createBuffer({ label: name, size: Math.max(16, Math.ceil(size / 16) * 16), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
      this.buffers.tapeF = mkTape('tapeF', tapeLayout.sizes.tapeFBytes);
      this.buffers.tapeU = mkTape('tapeU', tapeLayout.sizes.tapeUBytes);
      this.buffers.adjointF = mkTape('adjointF', tapeLayout.sizes.adjointFBytes);
      const tapeUses = ['statF', 'poses', 'vel', 'sched', 'rows', 'art'];
      const adjUses = ['statF', 'statU', 'art'];
      const mkG0Layout = (uses) => dev.createBindGroupLayout({
        entries: uses.map((u) => ({
          binding: BUFFER_NAMES.indexOf(u),
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: u === 'statF' || u === 'statU' ? 'read-only-storage' : 'storage' },
        })),
      });
      const tapeGroup0Layout = mkG0Layout(tapeUses);
      const adjGroup0Layout = mkG0Layout(adjUses);
      const tapeGroup2Layout = dev.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        ],
      });
      const adjGroup2Layout = dev.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
          { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        ],
      });
      const tapeGroup0 = dev.createBindGroup({
        layout: tapeGroup0Layout,
        entries: tapeUses.map((u) => ({ binding: BUFFER_NAMES.indexOf(u), resource: { buffer: this.buffers[u] } })),
      });
      const adjGroup0 = dev.createBindGroup({
        layout: adjGroup0Layout,
        entries: adjUses.map((u) => ({ binding: BUFFER_NAMES.indexOf(u), resource: { buffer: this.buffers[u] } })),
      });
      // Ring of 2 * MAX_SUBSTEPS uniform buffers so each substep in a frame has its own step_index.
      this.tapeCtrlRing = [];
      for (let s = 0; s < 2 * MAX_SUBSTEPS; s++) {
        const buf = dev.createBuffer({ label: `tapeCtrl_${s}`, size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        const tapeGroup2 = dev.createBindGroup({
          layout: tapeGroup2Layout,
          entries: [
            { binding: 0, resource: { buffer: this.buffers.tapeF } },
            { binding: 1, resource: { buffer: this.buffers.tapeU } },
            { binding: 3, resource: { buffer: buf } },
          ],
        });
        const adjGroup2 = dev.createBindGroup({
          layout: adjGroup2Layout,
          entries: [
            { binding: 0, resource: { buffer: this.buffers.tapeF } },
            { binding: 1, resource: { buffer: this.buffers.tapeU } },
            { binding: 2, resource: { buffer: this.buffers.adjointF } },
            { binding: 3, resource: { buffer: buf } },
          ],
        });
        this.tapeCtrlRing.push({ buf, tapeGroup2, adjGroup2 });
      }
      const capMod = dev.createShaderModule({ label: 'tapeCapture', code: tapeCaptureWGSL(this.C) });
      const capPL = dev.createPipelineLayout({ bindGroupLayouts: [tapeGroup0Layout, this.paramLayout, tapeGroup2Layout] });
      const adjMod = dev.createShaderModule({ label: 'backwardAdjoint', code: backwardAdjointWGSL(this.C) });
      const adjPL = dev.createPipelineLayout({ bindGroupLayouts: [adjGroup0Layout, this.paramLayout, adjGroup2Layout] });
      const mkPipe = (mod, layout, entryPoint) => {
        const desc = { label: entryPoint, layout, compute: { module: mod, entryPoint } };
        if (this.opts.asyncCompile) {
          const holder = { pipeline: null };
          pending.push(dev.createComputePipelineAsync(desc).then((p) => { holder.pipeline = p; }));
          return holder;
        }
        return { pipeline: dev.createComputePipeline(desc) };
      };
      this.diffPipes = {
        group0: tapeGroup0, adjGroup0,
        capBodies: mkPipe(capMod, capPL, 'tape_capture_bodies'),
        capDofs: mkPipe(capMod, capPL, 'tape_capture_dofs'),
        capRows: mkPipe(capMod, capPL, 'tape_capture_rows'),
        capExtra: mkPipe(capMod, capPL, 'tape_capture_extra'),
        prepareTree: mkPipe(adjMod, adjPL, 'backward_prepare_tree'),
        rowsTree: mkPipe(adjMod, adjPL, 'backward_tree_rows'),
        tangentTree: mkPipe(adjMod, adjPL, 'backward_tree_tangent'),
        rescaleTree: mkPipe(adjMod, adjPL, 'backward_rescale_velocity'),
        dynamicsBody: mkPipe(adjMod, adjPL, 'backward_dynamics_body'),
        integrateBody: mkPipe(adjMod, adjPL, 'backward_integrate_body'),
        classify: mkPipe(adjMod, adjPL, 'backward_classify_rows'),
        solveAdj: mkPipe(adjMod, adjPL, 'backward_solve_adjoint'),
        pullDofs: mkPipe(adjMod, adjPL, 'backward_pullback_dofs'),
      };
    }
    this.ready = Promise.all(pending).then(() => this);
    // Two frames of substeps in flight: a frame never reuses a uniform before the GPU reads it.
    this.params = [];
    for (let s = 0; s < 2 * MAX_SUBSTEPS; s++) {
      const buf = dev.createBuffer({ size: 128, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      this.params.push({ buf, group: dev.createBindGroup({ layout: this.paramLayout, entries: [{ binding: 0, resource: { buffer: buf } }] }) });
    }
    this.NS = NS;
    this.shapes = shapes;
    this.links = links;
    this.dofMap = dofMap;
    this.qMap = qMap;
    this.hasTimestamps = dev.features.has('timestamp-query');
    if (this.hasTimestamps) {
      this.querySet = dev.createQuerySet({ type: 'timestamp', count: 2 });
      this.queryBuf = dev.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    }
  }

  // Byte offset of a world's range of a buffer.
  _at(name, world = 0) {
    if (world === 0) return 0;
    if (!(Number.isInteger(world) && world > 0 && world < this.worlds)) throw new RangeError(`world ${world} out of range [0, ${this.worlds})`);
    return world * this.worldBytes[name];
  }

  reset() {
    const q = this.device.queue;
    for (let w = 0; w < this.worlds; w++) {
      q.writeBuffer(this.buffers.poses, this._at('poses', w), this.initial.bodyPose);
      q.writeBuffer(this.buffers.vel, this._at('vel', w), this.initial.bodyVel);
      q.writeBuffer(this.buffers.art, this._at('art', w), this.initial.art);
    }
    q.writeBuffer(this.buffers.warm, 0, new Uint32Array(this.buffers.warm.size / 4));
    q.writeBuffer(this.buffers.sched, 0, new Uint32Array(this.buffers.sched.size / 4));
    q.writeBuffer(this.buffers.counters, 0, new Uint32Array(this.buffers.counters.size / 4));
    q.writeBuffer(this.buffers.stats, 0, new Uint32Array(this.buffers.stats.size / 4));
    if (this.pinchActive) {
      q.writeBuffer(this.buffers.pinchU, 0, new Uint32Array(this.buffers.pinchU.size / 4));
      q.writeBuffer(this.buffers.pinchF, 0, new Float32Array(this.buffers.pinchF.size / 4));
    }
    this.phase = 0; this.time = 0; this.frame = 0; this.substepCount = 0;
    this.prepBlockCount = 0; this.lastMass = null;
    this.tapeSteps = 0;
    this.tapeOverflowed = false;
    this._tapeHadInactive = false;
    this.tapeMassSnaps = [];
    this.massEpoch = 0;
    this._lastMassSnapEpoch = -1;
    this._lastMassSnap = null;
    this.pick = null;
  }

  writeParams(slot, substep, sched = null) {
    const S = this.scene.json;
    const ab = new ArrayBuffer(128);
    const f = new Float32Array(ab), u = new Uint32Array(ab);
    const dt = 1 / S.fps / this.opts.substeps;
    const parity = sched ? sched.parity : (this.substepCount % 2);
    f[0] = dt; u[1] = substep; u[2] = parity; u[3] = this.opts.iterations;
    f[4] = this.phase; f[5] = 1 / S.fps; f[6] = this.solver.baumgarte; f[7] = 2.0;
    f.set([...S.gravity, 0], 8);
    f[13] = this.opts.warmStart * this.solver.contact_warmstart_decay; u[14] = S.target_frames; u[15] = this.userTargets ? 0 : S.driven;
    u[16] = S.integral_count;
    const pk = this.pick;
    if (pk) f.set([pk.local[0], pk.local[1], pk.local[2], pk.body, pk.target[0], pk.target[1], pk.target[2], Math.min(6, Math.max(1, pk.strength ?? 1))], 20);
    if (sched) {
      u[28] = sched.prepFlags;
      u[29] = sched.blockLen;
      u[30] = sched.colInterval;
      u[31] = 0;
    } else {
      u[28] = 1 | 2 | 4 | 8 | 32;
      u[29] = 1;
      u[30] = 1;
      u[31] = 0;
    }
    this.device.queue.writeBuffer(this.params[slot].buf, 0, ab);
  }

  // The contact sort's dispatches: block sorts, then the rank merge across blocks.
  sortStages() {
    const { CSB, MAXC } = this.C;
    return [{ entry: 'keys_block', constants: {}, groups: MAXC / CSB }, { entry: 'rank_merge', constants: {}, groups: 8 }];
  }

  // Bind and dispatch one kernel of a substep.
  dispatch(pass, name, paramGroup) {
    const p = this.pipes[name];
    if (p.stages) {
      if (p.group) pass.setBindGroup(0, p.group);
      pass.setBindGroup(1, paramGroup);
      for (const st of p.stages) {
        if (st.group) pass.setBindGroup(0, st.group);
        pass.setPipeline(st.pipeline);
        pass.dispatchWorkgroups(st.groups, 1, this.worlds);
      }
      return;
    }
    pass.setPipeline(p.pipeline);
    pass.setBindGroup(0, p.group);
    pass.setBindGroup(1, paramGroup);
    const C = this.C;
    if (name === 'shapes') pass.dispatchWorkgroups(Math.ceil(C.NS / 64), 1, this.worlds);
    else if (name === 'broad') pass.dispatchWorkgroups(Math.ceil(C.NS / 16), Math.ceil(C.NS / 16), this.worlds);
    else if (name === 'narrow') pass.dispatchWorkgroupsIndirect(this.buffers.indirect, 0);
    else if (name === 'narrowSdf') pass.dispatchWorkgroups(SDF_CHUNKS);
    else if (name === 'narrowSdfFlush') pass.dispatchWorkgroups(1);
    else if (name === 'contactStore' || name === 'contactUpdate') pass.dispatchWorkgroups(Math.ceil(C.MAXC / 64), 1, this.worlds);
    else if (name === 'closureBuild' || name === 'closureSolve') pass.dispatchWorkgroups(C.NCLOS_BLOCKS);
    else if (name === 'rodTreeForward' || name === 'rodTreeIntegrate') pass.dispatchWorkgroups(Math.ceil(C.ROD_NA / 64));
    else if (name === 'rodTreeFactor') pass.dispatchWorkgroups(Math.ceil(C.ROD_NA / 10));
    else if (name === 'args') pass.dispatchWorkgroups(1);
    else pass.dispatchWorkgroups(1, 1, this.worlds);
  }

  // Dispatch every stage of a multi-stage kernel (prepare / solve) except `skip`.
  dispatchStagesExcept(pass, name, paramGroup, skip) {
    const p = this.pipes[name];
    if (!p.stages.some((st) => st.name === skip)) throw new Error(`${name} has no stage "${skip}"`);
    if (p.group) pass.setBindGroup(0, p.group);
    pass.setBindGroup(1, paramGroup);
    for (const st of p.stages) {
      if (st.name === skip) continue;
      if (st.group) pass.setBindGroup(0, st.group);
      pass.setPipeline(st.pipeline);
      pass.dispatchWorkgroups(st.groups, 1, this.worlds);
    }
  }

  // Write the parameters of the next substep; returns its uniform bind group.
  nextSubstep(s, sched = null) {
    const slot = (this.frameSlot * this.opts.substeps + s) % this.params.length;
    this.writeParams(slot, s, sched);
    this.substepCount++;
    return this.params[slot].group;
  }

  advanceClock() {
    this.frame++;
    this.time += 1 / this.scene.json.fps;
    this.phase += 1 / this.scene.json.fps;
  }

  // Whether this prepare factors the mass matrix again: nMass substeps have passed, or its inputs changed.
  massStale(nMass, dt) {
    const m = this.lastMass;
    return !m || this.substepCount - m.substep >= nMass || m.dt !== dt || m.epoch !== this.massEpoch;
  }

  // Encode one 60 Hz frame (all substeps) into the encoder.
  encodeFrame(enc, timestamps = false) {
    const pass = enc.beginComputePass(timestamps && this.hasTimestamps
      ? { timestampWrites: { querySet: this.querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } } : {});
    const { collisionInterval: nCol, massMatrixInterval: nMass, prepareInterval: nPrep } = this.amortization;
    const substeps = this.opts.substeps;
    const dt = 1 / this.scene.json.fps / substeps;
    for (let s = 0; s < substeps; s++) {
      const doCollision = s % nCol === 0;
      const doPrepare = doCollision || s % nPrep === 0;
      const blockStart = Math.max(Math.floor(s / nCol) * nCol, Math.floor(s / nPrep) * nPrep);
      const nextBoundary = Math.min(substeps, (Math.floor(s / nCol) + 1) * nCol, (Math.floor(s / nPrep) + 1) * nPrep);
      const blockLen = nextBoundary - blockStart;
      const prepFirst = s === blockStart;
      const prepLast = s === nextBoundary - 1;
      const prepFrozen = !prepFirst;
      const detectNext = s + 1 === substeps || (s + 1) % nCol === 0;
      const artDt = dt * blockLen;
      const refreshMass = doPrepare && this.massStale(nMass, artDt);
      const prepFlags = (doCollision ? 1 : 0) | (refreshMass ? 2 : 0) | (prepFirst ? 4 : 0) | (prepFrozen ? 16 : 0) | (detectNext ? 32 : 0);
      const parity = this.prepBlockCount % 2;
      if (refreshMass) this.lastMass = { substep: this.substepCount, dt: artDt, epoch: this.massEpoch };
      const pg = this.nextSubstep(s, { prepFlags, blockLen, colInterval: nCol, parity });
      const captureThisStep = this.differentiable && this.diffPipes && this.tapeSteps < this.tapeLayout.constants.TAPE_MAX_STEPS;
      let tapeTc = null;
      if (this.differentiable && this.diffPipes) {
        if (captureThisStep) {
          if (this._bodyActive?.some((a) => !a)) {
            this._tapeHadInactive = true;
          }
          const maxTapeContacts = this.tapeLayout.constants.TAPE_MAX_CONTACTS;
          const ctrlAb = new ArrayBuffer(32);
          const cu = new Uint32Array(ctrlAb), cf = new Float32Array(ctrlAb);
          cu[0] = this.tapeSteps;
          cu[1] = maxTapeContacts;
          cu[2] = this.NB;
          cu[3] = this.ND;
          cf[4] = dt;
          cu[6] = 0;
          cu[7] = 0;
          tapeTc = this.tapeCtrlRing[(this.frameSlot * substeps + s) % this.tapeCtrlRing.length];
          this.device.queue.writeBuffer(tapeTc.buf, 0, ctrlAb);
          if (this._lastMassSnapEpoch !== this.massEpoch || !this._lastMassSnap) {
            const bOff = this.layout.SF.SF_BODY * 4;
            this._lastMassSnap = this.statF.slice(bOff, bOff + this.NB * 32);
            this._lastMassSnapEpoch = this.massEpoch;
          }
          this.tapeMassSnaps[this.tapeSteps] = this._lastMassSnap;
        } else {
          this.tapeOverflowed = true;
        }
      }
      if (this.pipes.rodTreeForward) this.dispatch(pass, 'rodTreeForward', pg);
      if (this.pipes.rodTreeFactor) this.dispatch(pass, 'rodTreeFactor', pg);
      if (doPrepare) {
        if (doCollision) {
          for (const name of ['shapes', 'broad', 'args', 'narrow', 'csort']) {
            this.dispatch(pass, name, pg);
            if (name === 'narrow') {
              if (this.pipes.narrowSdf) this.dispatch(pass, 'narrowSdf', pg);
              if (this.pipes.narrowSdfFlush) this.dispatch(pass, 'narrowSdfFlush', pg);
            }
          }
          if (this.pipes.contactStore) this.dispatch(pass, 'contactStore', pg);
        } else if (this.pipes.contactUpdate) {
          this.dispatch(pass, 'contactUpdate', pg);
        }
        if (!doCollision && !this.C.SLEEP && this.pipes.prepare.stages) {
          this.dispatchStagesExcept(pass, 'prepare', pg, 'prepareSched');
        } else {
          this.dispatch(pass, 'prepare', pg);
        }
        if (captureThisStep) {
          const dp = this.diffPipes;
          pass.setBindGroup(0, dp.group0);
          pass.setBindGroup(1, pg);
          pass.setBindGroup(2, tapeTc.tapeGroup2);
          pass.setPipeline(dp.capDofs.pipeline);
          pass.dispatchWorkgroups(Math.ceil(Math.max(1, this.NB, this.ND) / 64));
        }
        if (this.pipes.closureBuild) this.dispatch(pass, 'closureBuild', pg);
        if (this.pipes.closureSolve) this.dispatch(pass, 'closureSolve', pg);
        if (this.pipes.pinchDetect) this.dispatch(pass, 'pinchDetect', pg);
      }
      if (this.pipes.solve.stages && !prepLast) {
        this.dispatchStagesExcept(pass, 'solve', pg, 'solvePost');
      } else {
        this.dispatch(pass, 'solve', pg);
      }
      if (prepLast) this.prepBlockCount++;
      if (this.pipes.rodTreeIntegrate) this.dispatch(pass, 'rodTreeIntegrate', pg);
      if (captureThisStep) {
        const maxTapeContacts = this.tapeLayout.constants.TAPE_MAX_CONTACTS;
        const dp = this.diffPipes;
        pass.setBindGroup(0, dp.group0);
        pass.setBindGroup(1, pg);
        pass.setBindGroup(2, tapeTc.tapeGroup2);
        pass.setPipeline(dp.capBodies.pipeline);
        pass.dispatchWorkgroups(Math.ceil(Math.max(this.NB, this.ND, 1) / 64));
        pass.setPipeline(dp.capRows.pipeline);
        pass.dispatchWorkgroups(Math.ceil(maxTapeContacts / 64));
        pass.setPipeline(dp.capExtra.pipeline);
        pass.dispatchWorkgroups(1);
        this.tapeSteps++;
      }
    }
    pass.end();
    this.advanceClock();
  }

  step(frames = 1, timestamps = false) {
    for (let i = 0; i < frames; i++) {
      // Params buffers are rewritten per frame, so submit each frame on its own.
      const enc = this.device.createCommandEncoder();
      this.frameSlot = this.frame % 2;
      this.encodeFrame(enc, timestamps && i === frames - 1);
      if (timestamps && i === frames - 1 && this.hasTimestamps) enc.resolveQuerySet(this.querySet, 0, 2, this.queryBuf, 0);
      this.device.queue.submit([enc.finish()]);
    }
  }

  // Advance `frames` 60 Hz frames, at most four in flight. onFrame(sim, frame) runs before each
  // frame and may be async (read state, run a policy, set targets or forces).
  async run(frames, onFrame) {
    for (let i = 0; i < frames; i++) {
      if (onFrame) await onFrame(this, this.frame);
      this.step(1);
      if (i % 4 === 3) await this.device.queue.onSubmittedWorkDone();
    }
    await this.device.queue.onSubmittedWorkDone();
  }

  // Position and velocity target of a Newton joint dof (Control.joint_target_pos / joint_target_vel),
  // held until changed. Replaces the scene's recorded target trajectory from then on.
  setJointTarget(newtonDof, pos, vel = 0, world = 0) {
    const d = this.dofMap.get(newtonDof);
    if (d === undefined) throw new Error(`dof ${newtonDof} is not simulated as an articulation dof`);
    const A = this.layout.A, at = this._at('art', world);
    this.userTargets = true;
    this.device.queue.writeBuffer(this.buffers.art, at + (A.A_TGT + d) * 4, new Float32Array([pos]));
    this.device.queue.writeBuffer(this.buffers.art, at + (A.A_TGTV + d) * 4, new Float32Array([vel]));
  }

  // Targets for consecutive Newton dofs from `first` (a policy's action vector).
  setJointTargets(pos, vel = null, first = 0, world = 0) {
    for (let k = 0; k < pos.length; k++) this.setJointTarget(first + k, pos[k], vel ? vel[k] : 0, world);
  }

  // Position targets of every joint dof in every world, world after world, with zero velocity targets.
  setAllJointTargets(pos) {
    const n = this.scene.json.joints.qd_start.at(-1), A = this.layout.A;
    if (pos.length !== n * this.worlds) throw new RangeError(`setAllJointTargets expects ${this.worlds} x ${n} targets, got ${pos.length}`);
    this.userTargets = true;
    // A_TGTV follows A_TGT, so one write covers both.
    const row = new Float32Array(A.A_TGTV - A.A_TGT + this.ND);
    for (let w = 0; w < this.worlds; w++) {
      for (const [nd, d] of this.dofMap) row[d] = pos[w * n + nd];
      this.device.queue.writeBuffer(this.buffers.art, this._at('art', w) + A.A_TGT * 4, row);
    }
  }

  // Restart one world, from the scene's initial state or from Newton joint coordinates and velocities.
  resetWorld(world, { jointQ, jointQd } = {}) {
    const S = this.scene.json, J = S.joints, A = this.layout.A, q = this.device.queue;
    const pose = this.initial.bodyPose.slice(), vel = this.initial.bodyVel.slice(), art = this.initial.art.slice();
    if (jointQ) {
      for (const [nq, k] of this.qMap) art[A.A_Q + k] = jointQ[nq];
      // Place the bodies too: contact detection runs before the articulation update.
      const at = S.bodies.q.map((x) => [...x]);
      for (let j = 0; j < J.type.length; j++) {
        if (J.type[j] !== JT.FREE && !this.links.some((l) => l.joint === j)) continue;
        const local = jointTransform(J.type[j], J.axis.slice(J.qd_start[j], J.qd_start[j + 1]), J.dof_dim[j][0], Array.from(jointQ.slice(J.q_start[j], J.q_start[j + 1])));
        const parent = J.parent[j] >= 0 ? at[J.parent[j]] : [0, 0, 0, 0, 0, 0, 1];
        at[J.child[j]] = tmul(tmul(tmul(parent, J.X_p[j]), local), tinv(J.X_c[j]));
      }
      at.forEach((x, b) => {
        const rot = x.slice(3), c = quatRotate(rot, S.bodies.com[b]);
        pose.set([x[0] + c[0], x[1] + c[1], x[2] + c[2], 0, ...rot], b * 8);
      });
    }
    if (jointQd) {
      for (const [nd, d] of this.dofMap) art[A.A_QD + d] = jointQd[nd];
      J.type.forEach((t, j) => {
        const o = J.qd_start[j];
        if (t === JT.FREE && !this.dofMap.has(o)) vel.set([jointQd[o], jointQd[o + 1], jointQd[o + 2], 0, jointQd[o + 3], jointQd[o + 4], jointQd[o + 5], 0], J.child[j] * 8);
      });
    }
    const enc = this.device.createCommandEncoder();
    for (const name of ['warm', 'sched', 'counters']) enc.clearBuffer(this.buffers[name], this._at(name, world), this.worldBytes[name]);
    q.submit([enc.finish()]);
    // Detect contacts again before reusing any.
    q.writeBuffer(this.buffers.sched, this._at('sched', world) + (this.layout.Sd.S_META + 8) * 4, new Uint32Array([1]));
    q.writeBuffer(this.buffers.poses, this._at('poses', world), pose);
    q.writeBuffer(this.buffers.vel, this._at('vel', world), vel);
    q.writeBuffer(this.buffers.art, this._at('art', world), art);
    this.lastMass = null;
  }

  // Joint coordinates and velocities of every world, world after world, from one readback.
  async jointStates() {
    const J = this.scene.json.joints, A = this.layout.A, nq = J.q_start.at(-1), nd = J.qd_start.at(-1), size = (A.A_QD - A.A_Q + this.ND) * 4;
    if (this.qMap.size !== nq) throw new Error('jointStates needs every joint in an articulation; read free bodies with state(world)');
    const data = new Float32Array(await this.read('art', size, A.A_Q * 4, this.worlds));
    const jointQ = new Float32Array(this.worlds * nq), jointQd = new Float32Array(this.worlds * nd);
    for (let w = 0; w < this.worlds; w++) {
      const o = (w * size) / 4;
      for (const [k, i] of this.qMap) jointQ[w * nq + k] = data[o + i];
      for (const [k, i] of this.dofMap) jointQd[w * nd + k] = data[o + A.A_QD - A.A_Q + i];
    }
    return { jointQ, jointQd };
  }

  // Newton State: bodyQ (body origin position, quaternion x y z w; 7 per body), bodyQd (COM linear
  // and angular velocity, world frame; 6 per body), jointQ and jointQd in Newton's joint layout.
  async state(world = 0) {
    const S = this.scene.json, J = S.joints, NB = this.NB, A = this.layout.A;
    const [pose, vel, art, link] = await Promise.all([
      this.read('poses', NB * 32, this._at('poses', world)),
      this.read('vel', NB * 32, this._at('vel', world)),
      this.read('art', (this.ND + A.A_QD - A.A_Q) * 4, this._at('art', world) + A.A_Q * 4),
      this.read('art', Math.max(this.NL, 1) * LB * 4, this._at('art', world) + A.A_LINK * 4),
    ]).then((r) => r.map((b) => new Float32Array(b)));
    // Articulated links keep their COM twist in the link record (angular, then linear).
    for (let l = 0; l < this.NL; l++) {
      const b = this.links[l].body, o = l * LB + L_V;
      vel.set([link[o + 3], link[o + 4], link[o + 5], 0, link[o], link[o + 1], link[o + 2], 0], b * 8);
    }
    const bodyQ = new Float32Array(NB * 7), bodyQd = new Float32Array(NB * 6);
    for (let b = 0; b < NB; b++) {
      const q = pose.subarray(b * 8 + 4, b * 8 + 8);
      const r = quatRotate(q, S.bodies.com[b]);
      bodyQ.set([pose[b * 8] - r[0], pose[b * 8 + 1] - r[1], pose[b * 8 + 2] - r[2], q[0], q[1], q[2], q[3]], b * 7);
      bodyQd.set([vel[b * 8], vel[b * 8 + 1], vel[b * 8 + 2], vel[b * 8 + 4], vel[b * 8 + 5], vel[b * 8 + 6]], b * 6);
    }
    const jointQ = Float32Array.from(J.q), jointQd = new Float32Array(J.qd_start[J.qd_start.length - 1]);
    for (const [nq, q] of this.qMap) jointQ[nq] = art[q];
    for (const [nd, d] of this.dofMap) jointQd[nd] = art[A.A_QD - A.A_Q + d];
    // Free bodies outside articulations: their free joint mirrors the body.
    J.type.forEach((t, j) => {
      if ((t !== JT.FREE && t !== JT.DISTANCE) || this.qMap.has(J.q_start[j])) return;
      const b = J.child[j];
      jointQ.set(bodyQ.subarray(b * 7, b * 7 + 7), J.q_start[j]);
      jointQd.set(bodyQd.subarray(b * 6, b * 6 + 6), J.qd_start[j]);
    });
    return { bodyQ, bodyQd, jointQ, jointQd };
  }

  // Generalized force on a Newton joint dof (Control.joint_f), held until changed.
  setJointForce(newtonDof, value, world = 0) {
    const d = this.dofMap.get(newtonDof);
    if (d === undefined) throw new Error(`dof ${newtonDof} is not simulated as an articulation dof`);
    this.device.queue.writeBuffer(this.buffers.art, this._at('art', world) + (this.layout.A.A_JF + d) * 4, new Float32Array([value]));
  }

  // Additional dry friction on a scalar joint, in N·m or N. The solver
  // chooses the sign and the impulse needed to stop, up to effort * dt.
  setJointBrake(newtonDof, effort, world = 0) {
    const base = this.layout.A.A_BRAKE;
    if (base === undefined) throw new Error('setJointBrake needs jointBrakes enabled on an articulated simulation');
    const d = this.dofMap.get(newtonDof);
    if (d === undefined || !this.statF[(this.layout.SF.SF_DOF + d * 5) * 4 + 11]) {
      throw new Error(`dof ${newtonDof} is not a scalar articulation dof`);
    }
    if (!(effort >= 0) || !Number.isFinite(Math.fround(effort))) throw new RangeError('Brake effort must be finite and nonnegative');
    this.device.queue.writeBuffer(this.buffers.art, this._at('art', world) + (base + d) * 4, new Float32Array([effort]));
  }

  // Applied wrench at a body's COM, world frame (State.body_f), held until changed.
  setBodyWrench(body, force, torque, world = 0) {
    this.device.queue.writeBuffer(this.buffers.art, this._at('art', world) + (this.layout.A.A_BF + body * 8) * 4, new Float32Array([...force, 0, ...torque, 0]));
  }

  // Place a free (e.g. kinematic) body: COM position and orientation quaternion (x, y, z, w), world frame.
  setBodyPose(body, com, quat, world = 0) {
    this.device.queue.writeBuffer(this.buffers.poses, this._at('poses', world) + (this.layout.P.P_BODY + body * 2) * 16, new Float32Array([...com, 0, ...quat]));
  }

  // Prescribe a free (e.g. kinematic) body's twist: COM linear velocity and angular velocity, world frame.
  setBodyTwist(body, twist, world = 0) {
    this.device.queue.writeBuffer(this.buffers.vel, this._at('vel', world) + body * 32, new Float32Array([twist[0], twist[1], twist[2], 0, twist[3], twist[4], twist[5], 0]));
    // A sleeping body ignores its velocity, so restart its rest timer.
    if (this.bodyKind[body] === 1) this.device.queue.writeBuffer(this.buffers.art, this._at('art', world) + (this.layout.A.A_SLP + body * 4) * 4, new Float32Array(2));
  }

  _clearWarmStart() {
    if (!((this.opts?.warmStart ?? 0) > 0) || !this.buffers?.warm || !(this.buffers.warm.size > 0)) return;
    if (typeof this.device.createCommandEncoder === 'function') {
      const enc = this.device.createCommandEncoder();
      if (typeof enc?.clearBuffer === 'function') {
        enc.clearBuffer(this.buffers.warm);
        this.device.queue.submit([enc.finish()]);
        return;
      }
    }
    this.device.queue.writeBuffer(this.buffers.warm, 0, new Uint32Array(this.buffers.warm.size / 4));
  }

  // Restart a node's rest timer in every world.
  _wake(node) {
    for (let w = 0; w < (this.worlds ?? 1); w++) {
      this.device.queue.writeBuffer(this.buffers.art, this._at('art', w) + (this.layout.A.A_SLP + node * 4) * 4, new Float32Array([0, 0]));
    }
  }

  _applyBodyActivity(updates) {
    let changed = false;
    const sleepNodes = new Set();
    for (const [body, active] of updates) {
      const want = !!active;
      const o = (this.layout.SF.SF_BODY + body * 8) * 4;
      const flagIdx = o + 31;
      const oldFlags = Math.round(this.statF[flagIdx]) >>> 0;
      const newFlags = want ? oldFlags & ~8 : oldFlags | 8;
      if (this._bodyActive) this._bodyActive[body] = want;
      if (newFlags === oldFlags) continue;
      this.statF[flagIdx] = newFlags;
      this.device.queue.writeBuffer(this.buffers.statF, flagIdx * 4, new Float32Array([newFlags]));
      changed = true;
      // Wake sleep state cleanly on activation/deactivation.
      if (this.buffers.art && this.layout.A?.A_SLP !== undefined && this.C?.SLEEP === 1) {
        const kind = this.bodyKind?.[body] ?? Math.round(this.statF[o + 1]);
        const node = kind === 1 ? body : kind === 2 || kind === 3 ? this.NB + Math.round(this.statF[o + 2]) : -1;
        if (node >= 0) sleepNodes.add(node);
      }
    }
    if (!changed) return;
    this.massEpoch++;
    // Force contact reschedule on the next prepare when collisionInterval > 1 (#34).
    if (this.buffers?.sched && this.layout?.Sd?.S_META !== undefined) {
      for (let w = 0; w < (this.worlds ?? 1); w++) this.device.queue.writeBuffer(this.buffers.sched, this._at('sched', w) + (this.layout.Sd.S_META + 8) * 4, new Uint32Array([1]));
    }
    for (const node of sleepNodes) this._wake(node);
    // Clear warm-start table at most once per call so reactivated bodies do not inherit stale anchors/impulses.
    this._clearWarmStart();
  }

  _assertRuntimeActivitySupported(method) {
    if ((this.C?.NLOOP ?? 0) > 0 || (this.C?.NCLOS ?? 0) > 0 || (this.C?.NMIMIC ?? 0) > 0) {
      throw new Error(`${method} is not supported on models with loop closures or mimic joints`);
    }
  }

  // Runtime body/articulation activation (Newton PR #6127): toggle bit 3 (8) on body flags in statF
  // without rebuilding pipelines or resizing GPU buffers.
  setBodyActive(body, active) {
    this._assertRuntimeActivitySupported('setBodyActive');
    if (!Number.isInteger(body) || body < 0 || body >= this.NB) {
      throw new RangeError(`body ${body} out of range [0, ${this.NB})`);
    }
    const o = (this.layout.SF.SF_BODY + body * 8) * 4;
    const kind = this.bodyKind?.[body] ?? Math.round(this.statF[o + 1]);
    if (kind === 4) {
      throw new Error('setBodyActive is not supported on cable segments');
    }
    if (kind === 2 || kind === 3) {
      throw new Error('setBodyActive cannot target a single link of an articulation; use setArticulationActive instead');
    }
    this._applyBodyActivity([[body, !!active]]);
  }

  setArticulationActive(artIdx, active) {
    this._assertRuntimeActivitySupported('setArticulationActive');
    if (!Number.isInteger(artIdx) || artIdx < 0 || artIdx >= this.NA) {
      throw new RangeError(`articulation ${artIdx} out of range [0, ${this.NA})`);
    }
    const want = !!active;
    if (this._artActive) this._artActive[artIdx] = want;
    const updates = [];
    for (let b = 0; b < this.NB; b++) {
      const o = (this.layout.SF.SF_BODY + b * 8) * 4;
      const kind = this.bodyKind?.[b] ?? Math.round(this.statF[o + 1]);
      if ((kind === 2 || kind === 3) && Math.round(this.statF[o + 2]) === artIdx) {
        updates.push([b, want]);
      }
    }
    this._applyBodyActivity(updates);
  }

  setArticulationActivity(activeMask) {
    this._assertRuntimeActivitySupported('setArticulationActivity');
    if (!activeMask || activeMask.length !== this.NA) {
      throw new RangeError(`setArticulationActivity expects length ${this.NA}, got ${activeMask?.length}`);
    }
    if (this.NA === 0) return;
    for (let a = 0; a < this.NA; a++) {
      if (this._artActive) this._artActive[a] = !!activeMask[a];
    }
    const updates = [];
    for (let b = 0; b < this.NB; b++) {
      const o = (this.layout.SF.SF_BODY + b * 8) * 4;
      const kind = this.bodyKind?.[b] ?? Math.round(this.statF[o + 1]);
      if (kind === 2 || kind === 3) {
        const a = Math.round(this.statF[o + 2]);
        if (a >= 0 && a < this.NA) {
          updates.push([b, !!activeMask[a]]);
        }
      }
    }
    this._applyBodyActivity(updates);
  }

  // Edit a body's mass, COM, and 3x3 inertia tensor between steps (PR #52 / 833d020).
  setBodyMassProperties(body, { mass, com, inertia } = {}) {
    if (body < 0 || body >= this.NB) throw new Error(`body ${body} out of range [0, ${this.NB})`);
    const B = this.scene.json.bodies;
    const isRod = this.bodyKind[body] === 4 && !!this.rodTree;
    const o = (this.layout.SF.SF_BODY + body * 8) * 4;
    const rb = isRod ? (this.rodBodyOfSceneBody?.[body] ?? Math.round(this.statF[o + 3])) : -1;
    const m = mass ?? (isRod && rb >= 0 ? this.rodTree.bodyMass[rb] : B.mass[body]);
    const c = com ?? (isRod && rb >= 0
      ? [this.rodTree.bodyCom[rb * 3], this.rodTree.bodyCom[rb * 3 + 1], this.rodTree.bodyCom[rb * 3 + 2]]
      : B.com[body]);
    const defaultI = isRod && rb >= 0
      ? [this.rodTree.bodyInertia[rb * 3], 0, 0, 0, this.rodTree.bodyInertia[rb * 3 + 1], 0, 0, 0, this.rodTree.bodyInertia[rb * 3 + 2]]
      : B.inertia[body];
    const I = inertia ?? defaultI;
    const props = computePrincipalInertia(m, c, I);
    if (isRod && rb >= 0) {
      const offDiag = Math.max(Math.abs(props.inertia[1]), Math.abs(props.inertia[2]), Math.abs(props.inertia[5]));
      const diagScale = Math.max(Math.abs(props.inertia[0]), Math.abs(props.inertia[4]), Math.abs(props.inertia[8]), 1);
      if (offDiag > 1e-9 * diagScale) {
        throw new Error(`setBodyMassProperties: RodTree body ${body} only supports diagonal inertia in the body frame`);
      }
      if (!(props.mass > 0)) {
        throw new Error(`setBodyMassProperties: RodTree body ${body} requires positive mass (got ${props.mass})`);
      }
      if (props.inertia[0] < 0 || props.inertia[4] < 0 || props.inertia[8] < 0) {
        throw new Error(`setBodyMassProperties: RodTree body ${body} requires non-negative diagonal inertia`);
      }
    }
    if (mass !== undefined && !(props.mass > 0)) {
      throw new Error(`setBodyMassProperties: body ${body} requires positive mass (got ${props.mass})`);
    }
    const kinematic = isRod ? false : !!B.kinematic?.[body];
    this.statF[o] = props.mass > 0 && !kinematic ? props.invMass : 0;
    this.statF.set([props.com[0], props.com[1], props.com[2], Math.max(props.mass, 0)], o + 4);
    for (let r = 0; r < 3; r++) {
      this.statF[o + 8 + r * 4] = props.inertia[r * 3];
      this.statF[o + 8 + r * 4 + 1] = props.inertia[r * 3 + 1];
      this.statF[o + 8 + r * 4 + 2] = props.inertia[r * 3 + 2];
      this.statF[o + 20 + r * 4] = kinematic ? 0 : props.invInertia[r * 3];
      this.statF[o + 20 + r * 4 + 1] = kinematic ? 0 : props.invInertia[r * 3 + 1];
      this.statF[o + 20 + r * 4 + 2] = kinematic ? 0 : props.invInertia[r * 3 + 2];
    }
    B.mass[body] = props.mass;
    B.com[body] = [...props.com];
    B.inertia[body] = [...props.inertia];
    this.massEpoch++;
    this.device.queue.writeBuffer(this.buffers.statF, o * 4, this.statF.subarray(o, o + 32));
    if (isRod && rb >= 0) {
      const rIx = Math.max(props.inertia[0], 1e-8);
      const rIy = Math.max(props.inertia[4], 1e-8);
      const rIz = Math.max(props.inertia[8], 1e-8);
      const rMass = Math.max(props.mass, 1e-6);
      this.rodTree.bodyMass[rb] = rMass;
      this.rodTree.bodyInertia[rb * 3 + 0] = rIx;
      this.rodTree.bodyInertia[rb * 3 + 1] = rIy;
      this.rodTree.bodyInertia[rb * 3 + 2] = rIz;
      this.rodTree.bodyCom[rb * 3 + 0] = props.com[0];
      this.rodTree.bodyCom[rb * 3 + 1] = props.com[1];
      this.rodTree.bodyCom[rb * 3 + 2] = props.com[2];
      const ro = (this.layout.RF.RF_BODY + rb * 2) * 4;
      this.statF[ro + 0] = rIx;
      this.statF[ro + 1] = rIy;
      this.statF[ro + 2] = rIz;
      this.statF[ro + 3] = rMass;
      this.statF[ro + 4] = props.com[0];
      this.statF[ro + 5] = props.com[1];
      this.statF[ro + 6] = props.com[2];
      if (this.rodTree.rodStatF) {
        const rfo = (this.rodTree.layout.RF_BODY + rb * 2) * 4;
        this.rodTree.rodStatF.set(this.statF.subarray(ro, ro + 8), rfo);
      }
      this.device.queue.writeBuffer(this.buffers.statF, ro * 4, this.statF.subarray(ro, ro + 8));
      const rodArt = this.rodTree.bodyArt ? this.rodTree.bodyArt[rb] : Math.round(this.statF[o + 2]);
      if (this.buffers.art && this.layout.A?.A_ROD_SLP !== undefined && rodArt >= 0) {
        const wake2 = new Float32Array([0, 0]);
        this.device.queue.writeBuffer(this.buffers.art, (this.layout.A.A_ROD_SLP + rodArt * 2) * 4, wake2);
        if (this.layout.A.A_SLP !== undefined) {
          this.device.queue.writeBuffer(this.buffers.art, (this.layout.A.A_SLP + (this.NB + (this.NA ?? 0) + rodArt) * 4) * 4, wake2);
        }
      }
    } else if (this.buffers.art && this.layout.A?.A_SLP !== undefined && this.C?.SLEEP === 1) {
      const kind = this.bodyKind[body];
      const node = kind === 1 ? body : kind === 2 || kind === 3 ? this.NB + Math.round(this.statF[o + 2]) : -1;
      if (node >= 0) {
        this._wake(node);
      }
    }
    return props;
  }

  // Run GPU implicit active-set adjoint backward pass over recorded tape steps (2afa45a / 282031a).
  async backward(terminalGrad = {}, opts = {}) {
    if (!this.differentiable || !this.diffPipes || !this.tapeLayout) {
      throw new Error('Sim was not created with { differentiable: true }');
    }
    if (this.tapeOverflowed) {
      throw new Error(`Sim.backward(): tape capacity exceeded (maxTapeSteps=${this.tapeLayout.constants.TAPE_MAX_STEPS}); rollout advanced past recorded tape`);
    }
    if ((this.C?.DIRECT_CLOSURE ?? 0) === 1 || (this.C?.NCLOS ?? 0) > 0) {
      throw new Error('Sim.backward(): direct loop closures (NCLOS > 0) are not yet supported in GPU backward; refusing to return unconstrained gradients');
    }
    if (this._tapeHadInactive || (this.tapeSteps > 0 && this._bodyActive?.some((a) => !a))) {
      throw new Error('Sim.backward(): inactive bodies/articulations are not yet supported in GPU backward; refusing to return unconstrained gradients');
    }
    // The tape does not record these, so the result would be wrong rather than incomplete.
    const unsupported = [
      [this.scene.json.shapes?.some((s) => s.restitution > 0) && (this.C?.REST ?? 0) === 1, 'restitution'],
      [(this.C?.VELITERS ?? 0) > 0, 'velocity_iterations'],
      [(this.C?.HAS_CABLES ?? 0) === 1, 'cables'],
      [(this.C?.SLEEP ?? 0) === 1, 'enable_sleeping'],
      [(this.C?.FMODE ?? 0) > 0, 'friction_mode other than "fixed_normal"'],
      [(this.C?.TORS ?? 0) === 1, 'torsion_radius'],
      [(this.C?.PYRAMID ?? 0) === 1 && (this.C?.ANG_ART ?? 0) === 1, 'pyramidal torsional and rolling friction'],
      [(this.C?.PINCH_BLOCKS ?? 0) === 1, 'pinch_blocks'],
    ].filter(([on]) => on);
    if (unsupported.length) {
      throw new Error(`Sim.backward(): ${unsupported.map(([, name]) => name).join(', ')} not yet supported in GPU backward; refusing to return wrong gradients`);
    }
    const steps = Math.min(opts.steps ?? this.tapeSteps, this.tapeSteps);
    if (!Number.isInteger(steps) || steps < 0) throw new RangeError('backward steps must be a non-negative integer');
    const tl = this.tapeLayout.constants;
    const adjFloats = this.tapeLayout.sizes.adjointFBytes / 4;
    const adjInit = new Float32Array(adjFloats);
    if (terminalGrad.dBodyQ) {
      for (let i = 0; i < this.NB * 6; i++) adjInit[tl.ADJ_OFF_BODY_Q + i] = terminalGrad.dBodyQ[i] ?? 0;
    }
    if (terminalGrad.dBodyQd) {
      for (let b = 0; b < this.NB; b++) {
        const bo = tl.ADJ_OFF_WRENCH + b * 6;
        for (let k = 0; k < 6; k++) adjInit[bo + k] = terminalGrad.dBodyQd[b * 6 + k] ?? 0;
      }
    }
    if (terminalGrad.dJointQ) {
      for (let d = 0; d < this.ND; d++) {
        adjInit[tl.ADJ_OFF_DQ + d] = terminalGrad.dJointQ[d] ?? 0;
      }
    }
    if (terminalGrad.dJointQd) {
      for (let d = 0; d < this.ND; d++) {
        adjInit[tl.ADJ_OFF_DQD + d] = terminalGrad.dJointQd[d] ?? 0;
      }
    }
    this.device.queue.writeBuffer(this.buffers.adjointF, 0, adjInit);
    const dt = 1 / this.scene.json.fps / this.opts.substeps;
    const dp = this.diffPipes;
    const pg = this.params[0].group;
    // Snapshot live statF body masses and art buffer so backward uses each substep's recorded
    // masses/targets/state and never mutates live simulation state.
    const bodyOffF = this.layout?.SF?.SF_BODY !== undefined ? this.layout.SF.SF_BODY * 4 : -1;
    const liveMassSnap = bodyOffF >= 0 && this.statF ? this.statF.slice(bodyOffF, bodyOffF + this.NB * 32) : null;
    let curMassSnap = liveMassSnap;
    const artSize = this.buffers.art?.size ?? 0;
    const artBackup = artSize > 0 && typeof this.device.createBuffer === 'function'
      ? this.device.createBuffer({ size: artSize, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST })
      : null;
    if (artBackup) {
      const saveEnc = this.device.createCommandEncoder();
      saveEnc.copyBufferToBuffer(this.buffers.art, 0, artBackup, 0, artSize);
      this.device.queue.submit([saveEnc.finish()]);
    }
    for (let s = steps - 1; s >= 0; s--) {
      const stepMassSnap = this.tapeMassSnaps?.[s];
      if (bodyOffF >= 0 && stepMassSnap && stepMassSnap !== curMassSnap && this.buffers.statF) {
        this.device.queue.writeBuffer(this.buffers.statF, bodyOffF * 4, stepMassSnap);
        curMassSnap = stepMassSnap;
      }
      const ctrlAb = new ArrayBuffer(32);
      const cu = new Uint32Array(ctrlAb), cf = new Float32Array(ctrlAb);
      cu[0] = s; cu[1] = tl.TAPE_MAX_CONTACTS; cu[2] = this.NB; cu[3] = this.ND;
      cf[4] = dt; cu[6] = 0; cu[7] = 0;
      const tc = this.tapeCtrlRing[s % this.tapeCtrlRing.length];
      this.device.queue.writeBuffer(tc.buf, 0, ctrlAb);
      const enc = this.device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setBindGroup(0, dp.adjGroup0);
      pass.setBindGroup(1, pg);
      pass.setBindGroup(2, tc.adjGroup2);
      pass.setPipeline(dp.integrateBody.pipeline);
      pass.dispatchWorkgroups(Math.ceil(Math.max(1, this.NB) / 64));
      if (this.NA > 0 && this.ND > 0) {
        pass.setPipeline(dp.prepareTree.pipeline);
        pass.dispatchWorkgroups(Math.ceil(this.NA / 32));
        pass.setPipeline(dp.rowsTree.pipeline);
        pass.dispatchWorkgroups(Math.ceil(tl.TAPE_MAX_ROWS / 32), this.NA);
      }
      pass.setPipeline(dp.classify.pipeline);
      pass.dispatchWorkgroups(Math.ceil(tl.TAPE_MAX_ROWS / 64));
      pass.setPipeline(dp.solveAdj.pipeline);
      pass.dispatchWorkgroups(1);
      if (this.NA > 0 && this.ND > 0) {
        pass.setPipeline(dp.pullDofs.pipeline);
        pass.dispatchWorkgroups(Math.ceil(this.NA / 32));
        pass.setPipeline(dp.tangentTree.pipeline);
        pass.dispatchWorkgroups(Math.ceil(this.ND / 32));
        if (this.C.VLIM_ON === 1) {
          pass.setPipeline(dp.rescaleTree.pipeline);
          pass.dispatchWorkgroups(Math.ceil(this.NA / 32));
        }
      }
      pass.setPipeline(dp.dynamicsBody.pipeline);
      pass.dispatchWorkgroups(Math.ceil(Math.max(1, this.NB) / 64));
      pass.end();
      this.device.queue.submit([enc.finish()]);
    }
    if (bodyOffF >= 0 && liveMassSnap && curMassSnap !== liveMassSnap && this.buffers.statF) {
      this.device.queue.writeBuffer(this.buffers.statF, bodyOffF * 4, liveMassSnap);
    }
    if (artBackup) {
      const restEnc = this.device.createCommandEncoder();
      restEnc.copyBufferToBuffer(artBackup, 0, this.buffers.art, 0, artSize);
      this.device.queue.submit([restEnc.finish()]);
    }
    await this.device.queue.onSubmittedWorkDone();
    if (artBackup) artBackup.destroy();
    const outF = new Float32Array(await this.read('adjointF', this.tapeLayout.sizes.adjointFBytes));
    const contactOverflow = outF[tl.ADJ_OFF_OVERFLOW + 2];
    if (contactOverflow > 0) {
      throw new Error(`Sim.backward(): contact tape overflow (${contactOverflow} contacts > maxTapeContacts=${tl.TAPE_MAX_CONTACTS}); incomplete backward pass rejected`);
    }
    const artContactFlag = outF[tl.ADJ_OFF_OVERFLOW + 1];
    if (artContactFlag > 0) {
      throw new Error('Sim.backward(): missing link map for contact on articulated bodies; refusing to return unconstrained gradients');
    }
    const jointFrictionFlag = outF[tl.ADJ_OFF_OVERFLOW + 5];
    if (jointFrictionFlag > 0) {
      throw new Error('Sim.backward(): slipping load-dependent joint friction (joint_friction_load_coefficient > 0) is not yet supported in GPU backward; refusing to return unconstrained gradients');
    }
    const patchFrictionFlag = outF[tl.ADJ_OFF_OVERFLOW + 6];
    if (patchFrictionFlag > 0) {
      throw new Error('Sim.backward(): contact patch friction is not yet supported in GPU backward; set solver friction_anchor_beta to 0 for per-contact friction');
    }
    const overflowCount = outF[tl.ADJ_OFF_OVERFLOW];
    if (overflowCount > 0) {
      throw new Error(`Sim.backward(): active constraint overflow (${overflowCount} active rows > ADJ_MAX_ACTIVE=${tl.ADJ_MAX_ACTIVE}); incomplete backward pass rejected`);
    }
    const dBodyQd = new Float32Array(this.NB * 6);
    for (let b = 0; b < this.NB; b++) {
      dBodyQd.set(outF.subarray(tl.ADJ_OFF_WRENCH + b * 6, tl.ADJ_OFF_WRENCH + b * 6 + 6), b * 6);
    }
    const dJointQ = new Float32Array(this.ND);
    const dJointQd = new Float32Array(this.ND);
    const dJointForce = new Float32Array(this.ND);
    const dTargetQ = new Float32Array(this.ND);
    const dTargetQd = new Float32Array(this.ND);
    for (let d = 0; d < this.ND; d++) {
      dJointQ[d] = outF[tl.ADJ_OFF_DQ + d];
      dJointQd[d] = outF[tl.ADJ_OFF_DQD + d];
      dJointForce[d] = outF[tl.ADJ_OFF_DTAU + d];
      dTargetQ[d] = outF[tl.ADJ_OFF_DTGTQ + d];
      dTargetQd[d] = outF[tl.ADJ_OFF_DTGTQD + d];
    }
    const dBodyQ = outF.slice(tl.ADJ_OFF_BODY_Q, tl.ADJ_OFF_BODY_Q + 6 * this.NB);
    const controls = Array.from({ length: steps }, (_, s) => {
      const i = tl.ADJ_OFF_HISTORY + 3 * s * this.ND;
      return {
        dJointForce: outF.slice(i, i + this.ND),
        dTargetQ: outF.slice(i + this.ND, i + 2 * this.ND),
        dTargetQd: outF.slice(i + 2 * this.ND, i + 3 * this.ND),
      };
    });
    return { steps, dBodyQ, dBodyQd, dJointQ, dJointQd, dJointForce, dTargetQ, dTargetQd, controls };
  }

  // Staging buffers are pooled by size: stats and state are read several times a second.
  // With `worlds`, the same range of the first `worlds` worlds, one after another.
  async read(name, bytes, offset = 0, worlds = 1) {
    const dev = this.device, total = bytes * worlds;
    this.readPool ??= new Map();
    const pool = this.readPool.get(total) ?? [];
    this.readPool.set(total, pool);
    const st = pool.pop() ?? dev.createBuffer({ size: total, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = dev.createCommandEncoder();
    for (let w = 0; w < worlds; w++) enc.copyBufferToBuffer(name === 'query' ? this.queryBuf : this.buffers[name], offset + w * (this.worldBytes?.[name] ?? 0), st, w * bytes, bytes);
    dev.queue.submit([enc.finish()]);
    await st.mapAsync(GPUMapMode.READ);
    const out = st.getMappedRange().slice(0);
    st.unmap();
    pool.push(st);
    return out;
  }

  async poses() { return new Float32Array(await this.read('poses', this.NB * 32)); }

  // Queue a pose readback from a small buffer pool; resolves with a copy.
  readPosesPooled() {
    const bytes = this.NB * 32;
    this.posePool ??= [];
    const st = this.posePool.pop() ?? this.device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.buffers.poses, 0, st, 0, bytes);
    this.device.queue.submit([enc.finish()]);
    return st.mapAsync(GPUMapMode.READ).then(() => {
      const out = new Float32Array(st.getMappedRange().slice(0));
      st.unmap();
      this.posePool.push(st);
      return out;
    });
  }

  async stats() {
    const all = new Uint32Array(await this.read('stats', 64, 0, this.worlds));
    // Per counter, the world with the most.
    const s = Array.from({ length: 16 }, (_, k) => { let most = 0; for (let w = 0; w < this.worlds; w++) most = Math.max(most, all[w * 16 + k]); return most; });
    const C = this.C;
    const out = { maxContacts: s[1], maxColors: s[2], maxUnits: s[3], maxPairs: s[4], contacts: s[5], colors: s[6], maxDense: s[7], asleep: s[8] };
    // Buffers that filled up at some point; their excess pairs, contacts, units or dense rows were dropped.
    out.overflow = [['pairs', s[4], C.MAXP], ['contacts', s[1], C.MAXC], ['units', s[3], C.MAXU], ['dense rows', s[7], C.MAXDENSE]]
      .filter(([, n, cap]) => n >= cap).map(([name]) => name);
    if (this.hasTimestamps) {
      const t = new BigUint64Array(await this.read('query', 16));
      out.gpuFrameMs = Number(t[1] - t[0]) / 1e6;
    }
    return out;
  }
}

// Pre-allocated slot pool for zero-allocation runtime spawning and recycling of
// articulation or body slots at 60+ FPS (Newton PR #6127 TemplatePool).
export class TemplatePool {
  constructor(slots) {
    const list = typeof slots === 'number' ? Array.from({ length: slots }, (_, i) => i) : Array.from(slots);
    this.slots = list;
    this._freeStack = Array.from({ length: list.length }, (_, i) => list.length - 1 - i);
    this._active = new Array(list.length).fill(false);
    this._lookup = new Map();
    for (let i = 0; i < list.length; i++) {
      if (this._lookup.has(list[i])) {
        throw new Error(`TemplatePool: duplicate slot index ${list[i]}`);
      }
      this._lookup.set(list[i], i);
    }
    this._poses = new Array(list.length).fill(null);
    this._twists = new Array(list.length).fill(null);
    this._activeCount = 0;
  }

  get capacity() {
    return this.slots.length;
  }

  get activeCount() {
    return this._activeCount;
  }

  get availableCount() {
    return this.slots.length - this._activeCount;
  }

  get activeMask() {
    return this._active.slice();
  }

  isActive(slot) {
    const local = this._lookup.get(slot);
    return local !== undefined && this._active[local];
  }

  getPose(slot) {
    const local = this._lookup.get(slot);
    return local !== undefined ? this._poses[local] : null;
  }

  getTwist(slot) {
    const local = this._lookup.get(slot);
    return local !== undefined ? this._twists[local] : null;
  }

  acquire(pose = null, twist = null) {
    if (this._freeStack.length === 0) return null;
    const local = this._freeStack.pop();
    this._active[local] = true;
    this._poses[local] = pose;
    this._twists[local] = twist;
    this._activeCount++;
    return this.slots[local];
  }

  release(slot) {
    const local = this._lookup.get(slot);
    if (local === undefined || !this._active[local]) return false;
    this._active[local] = false;
    this._poses[local] = null;
    this._twists[local] = null;
    this._activeCount--;
    this._freeStack.push(local);
    return true;
  }

  releaseAll() {
    this._freeStack.length = 0;
    for (let i = this.slots.length - 1; i >= 0; i--) {
      this._active[i] = false;
      this._poses[i] = null;
      this._twists[i] = null;
      this._freeStack.push(i);
    }
    this._activeCount = 0;
  }
}
