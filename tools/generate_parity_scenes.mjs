// SPDX-License-Identifier: Apache-2.0
// Generate 3 coupled multiphysics gallery scenes exercising:
//   1. cable_pile    — 4-DOF driven robot arm + native O(N) RodTree cables + obstacle bars
//   2. delta_linkage — 6-rod closed-loop Delta parallel robot (DIRECT_CLOSURE=1) sweeping a block stack
//   3. nist_sdf_peg  — Concave 3-bore MeshSDF NIST housing + tight-clearance pegs + 2-DOF pusher arm
//
// Run: node tools/generate_parity_scenes.mjs

import { mkdirSync, writeFileSync } from 'node:fs';
import { SceneBuilder } from '../packages/steel-webgpu/src/builder.js';

const IDENTITY = [0, 0, 0, 0, 0, 0, 1];

// --- Small 3D math helpers (xyzw quaternions) --------------------------------
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const scale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const norm = (a) => Math.hypot(a[0], a[1], a[2]);
const normalize = (a) => {
  const n = norm(a) || 1;
  return [a[0] / n, a[1] / n, a[2] / n];
};

function quatAxisAngle(axis, angle) {
  const u = normalize(axis);
  const s = Math.sin(angle * 0.5);
  return [u[0] * s, u[1] * s, u[2] * s, Math.cos(angle * 0.5)];
}

function quatMul(a, b) {
  return [
    a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
    a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
    a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
    a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
  ];
}

function quatConj(q) {
  return [-q[0], -q[1], -q[2], q[3]];
}

function quatNorm(q) {
  const n = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
  return [q[0] / n, q[1] / n, q[2] / n, q[3] / n];
}

function quatRot(q, v) {
  const u = [q[0], q[1], q[2]];
  const t = scale(cross(u, v), 2);
  return add(add(v, scale(t, q[3])), cross(u, t));
}

function quatFromTo(from, to) {
  const a = normalize(from);
  const b = normalize(to);
  const d = dot(a, b);
  if (d > 0.999999) return [0, 0, 0, 1];
  if (d < -0.999999) {
    const ortho = Math.abs(a[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
    return quatAxisAngle(cross(a, ortho), Math.PI);
  }
  const c = cross(a, b);
  return quatNorm([c[0], c[1], c[2], 1 + d]);
}

function smoothstep(t) {
  const u = Math.max(0, Math.min(1, t));
  return u * u * (3 - 2 * u);
}

function appendTargets(json, bin, targetsFloat32, targetFrames, driven) {
  const oldBytes = new Uint8Array(bin);
  const pad = (4 - (oldBytes.byteLength % 4)) % 4;
  const off = oldBytes.byteLength + pad;
  const targetBytes = new Uint8Array(targetsFloat32.buffer, targetsFloat32.byteOffset, targetsFloat32.byteLength);
  const out = new ArrayBuffer(off + targetBytes.byteLength);
  new Uint8Array(out, 0, oldBytes.byteLength).set(oldBytes);
  new Uint8Array(out, off, targetBytes.byteLength).set(targetBytes);
  json.targets = { off, n: targetsFloat32.length };
  json.target_frames = targetFrames;
  json.driven = driven;
  return out;
}

function writeScene(name, json, bin) {
  const dir = new URL(`../assets/scenes/${name}/`, import.meta.url);
  mkdirSync(dir, { recursive: true });
  writeFileSync(new URL('scene.bin', dir), new Uint8Array(bin));
  writeFileSync(new URL('scene.json', dir), JSON.stringify(json));
  console.log(
    `[ok] ${name}: ${json.bodies.count} bodies, ${json.joints.count} joints, ${json.shapes.length} shapes, ` +
    `${json.cables?.length ?? 0} cables, ${json.visuals.length} visuals, ${(bin.byteLength / 1024).toFixed(1)} KB bin`,
  );
}

// =============================================================================
// 1. CABLE PILE: 4-DOF Driven Robot Arm + Tethered Cable + Pile + Obstacles
// =============================================================================
function buildCablePile() {
  const b = new SceneBuilder({ fps: 60, boundMass: 0.01, boundInertia: 5e-4 });
  const floorMat = { mu: 0.75, gap: 0.004, restitution: 0.0 };
  b.addGroundPlane(floorMat);

  // Static work cradle rails & central cross-bar on floor
  const railColor = [0.22, 0.25, 0.30];
  b.addShapeBox(-1, { hx: 0.018, hy: 0.38, hz: 0.025, xform: [-0.25, 0.0, 0.025, 0, 0, 0, 1], color: railColor, ...floorMat });
  b.addShapeBox(-1, { hx: 0.018, hy: 0.38, hz: 0.025, xform: [0.25, 0.0, 0.025, 0, 0, 0, 1], color: railColor, ...floorMat });
  b.addShapeBox(-1, { hx: 0.23, hy: 0.018, hz: 0.020, xform: [0.0, 0.04, 0.020, 0, 0, 0, 1], color: [0.30, 0.34, 0.40], ...floorMat });

  // Static robot pedestal
  const basePos = [-0.44, -0.26, 0.34];
  b.addShapeCylinder(-1, { radius: 0.055, halfHeight: 0.17, xform: [basePos[0], basePos[1], 0.17, 0, 0, 0, 1], color: [0.18, 0.20, 0.24], ...floorMat });
  b.addShapeBox(-1, { hx: 0.085, hy: 0.085, hz: 0.015, xform: [basePos[0], basePos[1], 0.015, 0, 0, 0, 1], color: [0.14, 0.16, 0.20], ...floorMat });

  // Articulation 0: 4-DOF robot arm + 8-segment tethered elastic cable (4 + 8*3 = 28 DOFs)
  const armColor = [0.84, 0.86, 0.90];
  const accentColor = [0.92, 0.58, 0.14];
  const armMat = { density: 1800, mu: 0.5, gap: 0.004, restitution: 0.0 };

  const turret = b.addBody({ label: 'arm_turret' });
  b.addShapeCylinder(turret, { radius: 0.044, halfHeight: 0.035, xform: [0, 0, 0.035, 0, 0, 0, 1], color: accentColor, ...armMat });

  const upperArm = b.addBody({ label: 'arm_upper' });
  const L_upper = 0.36;
  b.addShapeBox(upperArm, { hx: L_upper * 0.5, hy: 0.024, hz: 0.024, xform: [L_upper * 0.5, 0, 0, 0, 0, 0, 1], color: armColor, ...armMat });

  const foreArm = b.addBody({ label: 'arm_fore' });
  const L_fore = 0.32;
  b.addShapeBox(foreArm, { hx: L_fore * 0.5, hy: 0.019, hz: 0.019, xform: [L_fore * 0.5, 0, 0, 0, 0, 0, 1], color: armColor, ...armMat });

  const wrist = b.addBody({ label: 'arm_wrist' });
  b.addShapeBox(wrist, { hx: 0.024, hy: 0.022, hz: 0.020, xform: [0.018, 0, -0.010, 0, 0, 0, 1], color: accentColor, ...armMat });

  const qInit = [0.22, -0.45, 0.72, 0.0];
  b.addJointRevolute(-1, turret, {
    axis: [0, 0, 1], parentXform: [...basePos, 0, 0, 0, 1], childXform: IDENTITY,
    q: qInit[0], targetPos: qInit[0], targetKe: 120, targetKd: 14, armature: 0.05, effortLimit: 80, damping: 0.2, label: 'arm_yaw',
  });
  b.addJointRevolute(turret, upperArm, {
    axis: [0, 1, 0], parentXform: [0, 0, 0.055, 0, 0, 0, 1], childXform: IDENTITY,
    q: qInit[1], targetPos: qInit[1], targetKe: 120, targetKd: 14, armature: 0.05, effortLimit: 80, damping: 0.2, label: 'arm_shoulder',
  });
  b.addJointRevolute(upperArm, foreArm, {
    axis: [0, 1, 0], parentXform: [L_upper, 0, 0, 0, 0, 0, 1], childXform: IDENTITY,
    q: qInit[2], targetPos: qInit[2], targetKe: 90, targetKd: 10, armature: 0.03, effortLimit: 60, damping: 0.15, label: 'arm_elbow',
  });
  b.addJointRevolute(foreArm, wrist, {
    axis: [0, 0, 1], parentXform: [L_fore, 0, 0, 0, 0, 0, 1], childXform: IDENTITY,
    q: qInit[3], targetPos: qInit[3], targetKe: 35, targetKd: 4, armature: 0.01, effortLimit: 25, damping: 0.1, label: 'arm_wrist',
  });

  // Tethered 8-segment elastic cable attached to the robot wrist
  const segCount = 8;
  const segRadius = 0.012;
  const segHalfH = 0.024;
  const segLen = 0.076;
  const cableMat = { density: 1300, mu: 0.65, gap: 0.003, restitution: 0.0 };
  const cableJointCfg = {
    extensible: false, restLength: segLen,
    bendStiffness: 0.45, bendDamping: 0.05,
    twistStiffness: 0.30, twistDamping: 0.04,
  };

  let prevBody = wrist;
  for (let i = 0; i < segCount; i++) {
    const seg = b.addBody({ label: `tether_seg_${i}` });
    b.addShapeCapsule(seg, {
      radius: segRadius, halfHeight: segHalfH,
      color: i % 2 === 0 ? [0.92, 0.26, 0.18] : [0.84, 0.22, 0.15],
      ...cableMat,
    });
    const pXform = i === 0 ? [0.024, 0, -0.026, 0, 0, 0, 1] : [0, 0, -segLen * 0.5, 0, 0, 0, 1];
    const cXform = [0, 0, segLen * 0.5, 0, 0, 0, 1];
    // Start tethered cable extending gently forward/downward above the pile
    const qBall = i === 0 ? quatAxisAngle([0, 1, 0], -1.05) : [0, 0, 0, 1];
    b.addJointBall(prevBody, seg, {
      parentXform: pXform, childXform: cXform, q: qBall, damping: 0.005, armature: 0.005, label: `tether_ball_${i}`,
    });
    b.addJointCable(prevBody, seg, {
      parentXform: pXform, childXform: cXform, ...cableJointCfg, label: `tether_cable_${i}`,
    });
    prevBody = seg;
  }

  // Pile of 5 free 8-segment elastic cables stacked in alternating orientations
  const palette = [
    [0.12, 0.44, 0.82], // cobalt
    [0.08, 0.62, 0.46], // emerald
    [0.92, 0.68, 0.16], // gold
    [0.54, 0.32, 0.78], // violet
    [0.16, 0.68, 0.84], // cyan
  ];
  const cableSpecs = [
    { dir: 'x', offset: -0.07, z: 0.075, yaw: 0.06, color: palette[0] },
    { dir: 'y', offset: -0.05, z: 0.115, yaw: -0.05, color: palette[1] },
    { dir: 'x', offset: 0.06, z: 0.155, yaw: -0.08, color: palette[2] },
    { dir: 'y', offset: 0.05, z: 0.195, yaw: 0.07, color: palette[3] },
    { dir: 'x', offset: 0.0, z: 0.235, yaw: 0.18, color: palette[4] },
  ];

  cableSpecs.forEach((spec, cIdx) => {
    const baseDir = spec.dir === 'x' ? [1, 0, 0] : [0, 1, 0];
    const qYaw = quatAxisAngle([0, 0, 1], spec.yaw);
    const dir = quatRot(qYaw, baseDir);
    const ortho = spec.dir === 'x' ? [0, 1, 0] : [1, 0, 0];
    const center = add(scale(ortho, spec.offset), [0, 0, spec.z]);
    const totalLen = segCount * segLen;
    // Capsule local +Z aligns with +dir
    const qSeg = quatFromTo([0, 0, 1], dir);

    let prev = -1;
    for (let i = 0; i < segCount; i++) {
      const s = -0.5 * totalLen + (i + 0.5) * segLen;
      const wave = 0.022 * Math.sin((i / (segCount - 1)) * 2 * Math.PI);
      const pos = add(add(center, scale(dir, s)), scale(ortho, wave));
      const seg = b.addBody({ xform: [...pos, ...qSeg], label: `pile_c${cIdx}_s${i}` });
      b.addShapeCapsule(seg, {
        radius: segRadius, halfHeight: segHalfH, color: spec.color, ...cableMat,
      });
      if (i > 0) {
        const pXform = [0, 0, segLen * 0.5, 0, 0, 0, 1];
        const cXform = [0, 0, -segLen * 0.5, 0, 0, 0, 1];
        b.addJointBall(prev, seg, {
          parentXform: pXform, childXform: cXform, damping: 0.005, armature: 0.005, label: `pile_ball_c${cIdx}_s${i}`,
        });
        b.addJointCable(prev, seg, {
          parentXform: pXform, childXform: cXform,
          extensible: false, restLength: segLen,
          bendStiffness: 0.55, bendDamping: 0.06,
          twistStiffness: 0.35, twistDamping: 0.05,
          label: `pile_cable_c${cIdx}_s${i}`,
        });
      }
      prev = seg;
    }
  });

  // 3 loose dynamic obstacle blocks near the pile
  const looseBlocks = [
    { pos: [0.11, -0.22, 0.026], color: [0.82, 0.56, 0.24] },
    { pos: [-0.09, 0.23, 0.026], color: [0.76, 0.42, 0.32] },
    { pos: [0.13, 0.20, 0.026], color: [0.36, 0.62, 0.54] },
  ];
  looseBlocks.forEach((blk, idx) => {
    const body = b.addBody({ xform: [...blk.pos, 0, 0, 0, 1], label: `loose_block_${idx}` });
    b.addShapeBox(body, { hx: 0.028, hy: 0.028, hz: 0.025, density: 900, mu: 0.6, gap: 0.004, color: blk.color });
  });

  const { json, bin } = b.finalize({
    solver: { substeps: 6, iterations: 12, nesterov_momentum: false, contact_regularization: 0.08 },
  });

  // Bake 60 Hz trajectory for the 4 driven robot arm joints (8 seconds = 480 frames)
  // Keep wrist cleanly above z = 0.24..0.38 so it drags the tethered cable smoothly across the pile
  const targetFrames = 480;
  const driven = 4;
  const targets = new Float32Array(targetFrames * driven);
  for (let f = 0; f < targetFrames; f++) {
    const t = f / 60;
    const ramp = smoothstep(t / 1.0);
    const yaw = qInit[0] + ramp * (0.38 + 0.45 * Math.sin(1.25 * t - 0.4));
    const shoulder = qInit[1] + ramp * (0.14 + 0.10 * Math.sin(1.8 * t));
    const elbow = qInit[2] + ramp * (-0.08 + 0.12 * Math.cos(1.5 * t));
    const wristAng = ramp * 0.55 * Math.sin(2.0 * t);
    targets[f * driven + 0] = yaw;
    targets[f * driven + 1] = shoulder;
    targets[f * driven + 2] = elbow;
    targets[f * driven + 3] = wristAng;
  }
  const finalBin = appendTargets(json, bin, targets, targetFrames, driven);
  json.demo = 'cable_pile';
  json.mouse_drag = true;
  json.info = {
    about: 'A 4-DOF articulated arm sweeps a tethered elastic cable across a stacked pile of multi-segment cables and obstacle bars.',
    camera: { eye: [0.85, -1.15, 0.78], target: [-0.04, 0.0, 0.14] },
  };
  writeScene('cable_pile', json, finalBin);
}

// =============================================================================
// 2. DELTA LINKAGE: 6-Rod Closed-Loop Delta Robot Sweeping a Stack of Blocks
// =============================================================================
function deltaIK(px, py, pz, { Rb, Rp, L1, L2, zBase }) {
  const angles = [];
  for (let k = 0; k < 3; k++) {
    const phi = (k * 2 * Math.PI) / 3;
    const u = [Math.cos(phi), Math.sin(phi), 0];
    const t = [-Math.sin(phi), Math.cos(phi), 0];
    const S = [Rb * u[0], Rb * u[1], zBase];
    const W = [px + Rp * u[0], py + Rp * u[1], pz];
    const rel = sub(W, S);
    const r = dot(rel, u);
    const yt = dot(rel, t);
    const z = rel[2];
    const A = 2 * L1 * r;
    const B = -2 * L1 * z;
    const C = r * r + yt * yt + z * z + L1 * L1 - L2 * L2;
    const R = Math.hypot(A, B);
    const ratio = Math.max(-1, Math.min(1, C / R));
    const gamma = Math.atan2(B, A);
    const d = Math.acos(ratio);
    // Pick the elbow-out solution (larger cos(theta))
    const th1 = gamma + d;
    const th2 = gamma - d;
    angles.push(Math.cos(th1) >= Math.cos(th2) ? th1 : th2);
  }
  return angles;
}

function buildDeltaLinkage() {
  const b = new SceneBuilder({ fps: 60, boundMass: 0.02, boundInertia: 5e-4 });
  const floorMat = { mu: 0.65, gap: 0.003, restitution: 0.0 };
  b.addGroundPlane(floorMat);

  const Rb = 0.21;
  const Rp = 0.095;
  const L1 = 0.24;
  const L2 = 0.44;
  const wp = 0.030; // parallelogram half-width
  const zBase = 0.72;
  const deltaGeom = { Rb, Rp, L1, L2, zBase };

  // Static worktable + 3 outer gantry support columns
  const tableColor = [0.24, 0.27, 0.32];
  const tableTopZ = 0.17;
  b.addShapeBox(-1, { hx: 0.32, hy: 0.32, hz: 0.02, xform: [0, 0, tableTopZ - 0.02, 0, 0, 0, 1], color: tableColor, ...floorMat });
  for (const sx of [-1, 1]) {
    for (const sy of [-1, 1]) {
      b.addShapeBox(-1, { hx: 0.018, hy: 0.018, hz: (tableTopZ - 0.04) * 0.5, xform: [sx * 0.28, sy * 0.28, (tableTopZ - 0.04) * 0.5, 0, 0, 0, 1], color: [0.18, 0.20, 0.24], ...floorMat });
    }
  }
  for (let k = 0; k < 3; k++) {
    const ang = (k * 2 * Math.PI) / 3 + Math.PI / 3;
    const cx = 0.37 * Math.cos(ang);
    const cy = 0.37 * Math.sin(ang);
    b.addShapeCylinder(-1, { radius: 0.015, halfHeight: zBase * 0.5, xform: [cx, cy, zBase * 0.5, 0, 0, 0, 1], color: [0.20, 0.23, 0.28], ...floorMat });
  }

  // Initial platform pose P0 above the block stack
  const P0 = [0.0, 0.0, 0.33];
  const th0 = deltaIK(P0[0], P0[1], P0[2], deltaGeom);

  // Articulation 0: fixed top base + 3 upper arms + 6 parallel forearms + moving platform
  const mechMat = { density: 1500, mu: 0.4, gap: 0.003, restitution: 0.0 };
  const internalShapes = [];

  const baseBody = b.addBody({ label: 'delta_base' });
  internalShapes.push(
    b.addShapeCylinder(baseBody, { radius: Rb + 0.025, halfHeight: 0.020, color: [0.22, 0.26, 0.32], ...mechMat }),
  );
  b.addJointFixed(-1, baseBody, { parentXform: [0, 0, zBase, 0, 0, 0, 1], childXform: IDENTITY, label: 'delta_base_fix' });

  // 3 upper arms FIRST so their DOFs are 0, 1, 2 (driven = 3)
  const upperArms = [];
  const upperQuatsWorld = [];
  const elbowWorld = [];
  for (let k = 0; k < 3; k++) {
    const phi = (k * 2 * Math.PI) / 3;
    const u = [Math.cos(phi), Math.sin(phi), 0];
    const qPhi = quatAxisAngle([0, 0, 1], phi);
    const ua = b.addBody({ label: `upper_arm_${k}` });
    upperArms.push(ua);
    internalShapes.push(
      b.addShapeBox(ua, { hx: L1 * 0.5, hy: 0.015, hz: 0.015, xform: [L1 * 0.5, 0, 0, 0, 0, 0, 1], color: [0.92, 0.66, 0.16], ...mechMat }),
      b.addShapeBox(ua, { hx: 0.012, hy: wp + 0.010, hz: 0.012, xform: [L1, 0, 0, 0, 0, 0, 1], color: [0.26, 0.30, 0.36], ...mechMat }),
    );
    b.addJointRevolute(baseBody, ua, {
      axis: [0, 1, 0],
      parentXform: [Rb * u[0], Rb * u[1], 0, ...qPhi],
      childXform: IDENTITY,
      q: th0[k],
      targetPos: th0[k],
      targetKe: 160,
      targetKd: 18,
      armature: 0.05,
      effortLimit: 120,
      damping: 0.2,
      label: `delta_act_${k}`,
    });
    const qWorld = quatMul(qPhi, quatAxisAngle([0, 1, 0], th0[k]));
    upperQuatsWorld.push(qWorld);
    const S = [Rb * u[0], Rb * u[1], zBase];
    elbowWorld.push(add(S, quatRot(qWorld, [L1, 0, 0])));
  }

  // 3 forearms (1 sturdy link per arm -> 2 full-rank coupled spherical loop closures, NCLOS_ROWS = 6)
  const platform = b.addBody({ label: 'delta_platform' });
  const platShape = b.addShapeCylinder(platform, { radius: Rp + 0.010, halfHeight: 0.014, color: [0.88, 0.28, 0.18], ...mechMat });
  const puckShape = b.addShapeCylinder(platform, { radius: 0.048, halfHeight: 0.024, xform: [0, 0, -0.036, 0, 0, 0, 1], color: [0.94, 0.72, 0.18], density: 3500, mu: 0.55, gap: 0.003, restitution: 0.0 });
  internalShapes.push(platShape, puckShape);

  for (let k = 0; k < 3; k++) {
    const phi = (k * 2 * Math.PI) / 3;
    const u = [Math.cos(phi), Math.sin(phi), 0];
    const qUA = upperQuatsWorld[k];
    const fa = b.addBody({ label: `forearm_${k}` });
    internalShapes.push(
      b.addShapeCapsule(fa, {
        radius: 0.011, halfHeight: L2 * 0.5 - 0.011,
        xform: [0, 0, -L2 * 0.5, 0, 0, 0, 1],
        color: [0.16, 0.48, 0.78], density: 1100, mu: 0.3, gap: 0.003, restitution: 0.0,
      }),
    );
    const E = elbowWorld[k];
    const W = add(P0, scale(u, Rp));
    const dWorld = sub(W, E);
    const qFaWorld = quatFromTo([0, 0, -1], dWorld);
    const qBall = quatNorm(quatMul(quatConj(qUA), qFaWorld));
    b.addJointBall(upperArms[k], fa, {
      parentXform: [L1, 0, 0, 0, 0, 0, 1],
      childXform: IDENTITY,
      q: qBall,
      damping: 0.01,
      armature: 0.015,
      label: `elbow_ball_${k}`,
    });

    const Wlocal = scale(u, Rp);
    if (k === 0) {
      // Connect platform to spanning tree via arm 0 forearm
      const qPlat = quatConj(qFaWorld);
      b.addJointBall(fa, platform, {
        parentXform: [0, 0, -L2, 0, 0, 0, 1],
        childXform: [...Wlocal, 0, 0, 0, 1],
        q: qPlat,
        damping: 0.01,
        armature: 0.015,
        label: 'wrist_tree_0',
      });
    } else {
      // Close arms 1 and 2 onto platform via direct supernodal spherical loop closures!
      b.addLoopClosure({
        type: 'spherical',
        parent: platform,
        child: fa,
        parentXform: [...Wlocal, 0, 0, 0, 1],
        childXform: [0, 0, -L2, 0, 0, 0, 1],
        collisionFilterParent: true,
        label: `wrist_loop_${k}`,
      });
    }
  }

  // Filter all internal Delta mechanism shapes against each other
  for (let i = 0; i < internalShapes.length; i++) {
    for (let j = i + 1; j < internalShapes.length; j++) {
      b.addCollisionFilter(internalShapes[i], internalShapes[j]);
    }
  }

  // Dynamic stack of 10 blocks & cylinders on the worktable (table top at z = 0.17)
  const blkMat = { density: 850, mu: 0.55, gap: 0.003, restitution: 0.05 };
  const bx = 0.025, by = 0.025, bz = 0.022;
  const blockCoords = [
    // Tier 1 (4 boxes)
    [-0.06, -0.02, tableTopZ + bz, [0.14, 0.52, 0.80]],
    [0.00, -0.02, tableTopZ + bz, [0.92, 0.66, 0.18]],
    [0.06, -0.02, tableTopZ + bz, [0.10, 0.62, 0.46]],
    [0.00, 0.04, tableTopZ + bz, [0.84, 0.32, 0.22]],
    // Tier 2 (3 boxes)
    [-0.03, -0.02, tableTopZ + 3 * bz, [0.88, 0.34, 0.24]],
    [0.03, -0.02, tableTopZ + 3 * bz, [0.16, 0.64, 0.78]],
    [0.00, 0.035, tableTopZ + 3 * bz, [0.56, 0.36, 0.78]],
    // Tier 3 (1 top box)
    [0.00, -0.02, tableTopZ + 5 * bz, [0.94, 0.72, 0.20]],
  ];
  blockCoords.forEach(([x, y, z, color], idx) => {
    const body = b.addBody({ xform: [x, y, z, 0, 0, 0, 1], label: `stack_box_${idx}` });
    b.addShapeBox(body, { hx: bx, hy: by, hz: bz, color, ...blkMat });
  });
  // 2 upright cylinders flanking the pyramid
  const cylSpecs = [
    [-0.12, 0.05, tableTopZ + 0.036, [0.22, 0.72, 0.56]],
    [0.12, 0.05, tableTopZ + 0.036, [0.86, 0.44, 0.20]],
  ];
  cylSpecs.forEach(([x, y, z, color], idx) => {
    const body = b.addBody({ xform: [x, y, z, 0, 0, 0, 1], label: `stack_cyl_${idx}` });
    b.addShapeCylinder(body, { radius: 0.021, halfHeight: 0.036, color, ...blkMat });
  });

  const { json, bin } = b.finalize({
    solver: {
      substeps: 6, iterations: 16, direct_loop_closure: true,
      cfm: 1e-4, baumgarte: 0.15, nesterov_momentum: false, contact_regularization: 0.08,
    },
  });

  // Bake 60 Hz trajectory for the 3 Delta actuators (8 seconds = 480 frames)
  const targetFrames = 480;
  const driven = 3;
  const targets = new Float32Array(targetFrames * driven);
  for (let f = 0; f < targetFrames; f++) {
    const t = f / 60;
    let px = 0, py = 0, pz = P0[2];
    if (t < 0.85) {
      // Smoothly move out to (-0.11, -0.07) and descend to sweeping height z = 0.245
      const u = smoothstep(t / 0.85);
      px = -0.11 * u;
      py = -0.07 * u;
      pz = P0[2] + (0.245 - P0[2]) * u;
    } else {
      // Smooth figure-8 sweep across the worktable right through the stack!
      const s = t - 0.85;
      px = -0.11 * Math.cos(1.35 * s);
      py = -0.07 * Math.cos(1.35 * s) + 0.09 * Math.sin(2.7 * s);
      pz = 0.245 + 0.012 * Math.sin(2.0 * s);
    }
    const ang = deltaIK(px, py, pz, deltaGeom);
    targets[f * driven + 0] = ang[0];
    targets[f * driven + 1] = ang[1];
    targets[f * driven + 2] = ang[2];
  }
  const finalBin = appendTargets(json, bin, targets, targetFrames, driven);
  json.demo = 'delta_linkage';
  json.mouse_drag = true;
  json.info = {
    about: 'A 3-arm closed-loop Delta parallel robot (coupled spherical loop closures solved directly) sweeps a stack of dynamic blocks and cylinders across a worktable.',
    camera: { eye: [0.92, -1.08, 0.72], target: [0.0, 0.0, 0.34] },
  };
  writeScene('delta_linkage', json, finalBin);
}

// =============================================================================
// 3. NIST SDF PEG: Concave 3-Bore MeshSDF + Tight-Clearance Pegs + Pusher Arm
// =============================================================================
function makeNistHousingMesh() {
  // Watertight closed triangle mesh: 3 square cells along X in [-0.18, 0.18],
  // Y in [-0.08, 0.08], Z in [0.0, 0.09], each with a circular chamfered bore.
  const zTop = 0.11;
  const zChamfer = 0.098;
  const zFloor = 0.036;
  const rChamfer = 0.040;
  const rBore = 0.032;
  const hy = 0.08;
  const cellW = 0.12;
  const centers = [-0.12, 0.0, 0.12];
  const N = 24; // angular divisions per bore (multiple of 4 so corners align exactly!)

  const verts = [];
  const indices = [];
  const vmap = new Map();
  const addV = (x, y, z) => {
    const key = `${Math.round(x * 1e6)},${Math.round(y * 1e6)},${Math.round(z * 1e6)}`;
    let id = vmap.get(key);
    if (id === undefined) {
      id = verts.length / 3;
      verts.push(x, y, z);
      vmap.set(key, id);
    }
    return id;
  };
  const addTri = (a, b, c) => {
    if (a !== b && b !== c && a !== c) indices.push(a, b, c);
  };
  const addQuad = (a, b, c, d) => {
    addTri(a, b, c);
    addTri(a, c, d);
  };

  // Perimeter point on cell square [-cellW/2, cellW/2] x [-hy, hy] at angle index i in [0..N-1]
  // Split N into 4 equal sides of M = N/4 segments, going CCW starting from (+hx, -hy) -> (+hx, +hy) -> (-hx, +hy) -> (-hx, -hy).
  const M = N / 4;
  const hx = cellW * 0.5;
  function squareRim(cx, i) {
    const k = ((i % N) + N) % N;
    const side = Math.floor(k / M);
    const u = (k % M) / M;
    if (side === 0) return [cx + hx, -hy + 2 * hy * u]; // right (+x)
    if (side === 1) return [cx + hx - 2 * hx * u, hy];  // back (+y)
    if (side === 2) return [cx - hx, hy - 2 * hy * u];  // left (-x)
    return [cx - hx + 2 * hx * u, -hy];                 // front (-y)
  }

  for (let c = 0; c < centers.length; c++) {
    const cx = centers[c];
    const rimTop = [];
    const rimBot = [];
    const chTop = [];
    const chBot = [];
    const flRing = [];
    const flCenter = addV(cx, 0, zFloor);
    const botCenter = addV(cx, 0, 0);

    for (let i = 0; i < N; i++) {
      const [sx, sy] = squareRim(cx, i);
      rimTop.push(addV(sx, sy, zTop));
      rimBot.push(addV(sx, sy, 0));
      const ang = Math.atan2(sy, sx - cx);
      const ca = Math.cos(ang), sa = Math.sin(ang);
      chTop.push(addV(cx + rChamfer * ca, rChamfer * sa, zTop));
      chBot.push(addV(cx + rBore * ca, rBore * sa, zChamfer));
      flRing.push(addV(cx + rBore * ca, rBore * sa, zFloor));
    }

    for (let i = 0; i < N; i++) {
      const j = (i + 1) % N;
      // Top deck (normal +Z): rimTop[i] -> rimTop[j] -> chTop[j] -> chTop[i]
      addQuad(rimTop[i], rimTop[j], chTop[j], chTop[i]);
      // Chamfer funnel (normal inward/upward): chTop[i] -> chTop[j] -> chBot[j] -> chBot[i]
      addQuad(chTop[i], chTop[j], chBot[j], chBot[i]);
      // Cylindrical bore wall (normal inward): chBot[i] -> chBot[j] -> flRing[j] -> flRing[i]
      addQuad(chBot[i], chBot[j], flRing[j], flRing[i]);
      // Bore floor (normal +Z): flRing[i] -> flRing[j] -> flCenter
      addTri(flRing[i], flRing[j], flCenter);
      // Bottom face (normal -Z): rimBot[j] -> rimBot[i] -> botCenter
      addTri(rimBot[j], rimBot[i], botCenter);

      // Outer vertical walls (skip internal shared walls between adjacent cells!)
      const side = Math.floor(i / M);
      const isInternalRight = side === 0 && c < centers.length - 1;
      const isInternalLeft = side === 2 && c > 0;
      if (!isInternalRight && !isInternalLeft) {
        // Outward normal: rimBot[i] -> rimBot[j] -> rimTop[j] -> rimTop[i]
        addQuad(rimBot[i], rimBot[j], rimTop[j], rimTop[i]);
      }
    }
  }

  return {
    vertices: Float32Array.from(verts),
    indices: Uint32Array.from(indices),
    centers,
  };
}

function hexPrismVertices(radius, halfHeight) {
  const pts = [];
  for (const z of [-halfHeight, halfHeight]) {
    for (let k = 0; k < 6; k++) {
      const a = (k * Math.PI) / 3;
      pts.push([radius * Math.cos(a), radius * Math.sin(a), z]);
    }
  }
  return pts;
}

function buildNistSdfPeg() {
  const b = new SceneBuilder({ fps: 60, boundMass: 0.01, boundInertia: 1e-6 });
  const floorMat = { mu: 0.6, gap: 0.002, restitution: 0.0 };
  b.addGroundPlane(floorMat);

  // Concave 3-bore NIST socket block (MeshSDF + VisualMesh)
  const housing = makeNistHousingMesh();
  const housingColor = [0.16, 0.38, 0.58];
  b.addShapeMesh(-1, {
    vertices: housing.vertices,
    indices: housing.indices,
    sdf: true,
    sdfResolution: 32,
    mu: 0.22,
    gap: 0.001,
    restitution: 0.0,
    color: housingColor,
  });
  b.addVisualMesh(-1, {
    vertices: housing.vertices,
    indices: housing.indices,
    color: housingColor,
  });

  // Static portal gantry frame behind the housing
  const frameColor = [0.22, 0.25, 0.30];
  b.addShapeBox(-1, { hx: 0.016, hy: 0.016, hz: 0.165, xform: [-0.15, 0.115, 0.165, 0, 0, 0, 1], color: frameColor, ...floorMat });
  b.addShapeBox(-1, { hx: 0.016, hy: 0.016, hz: 0.165, xform: [0.15, 0.115, 0.165, 0, 0, 0, 1], color: frameColor, ...floorMat });
  b.addShapeBox(-1, { hx: 0.166, hy: 0.018, hz: 0.016, xform: [0.0, 0.115, 0.33, 0, 0, 0, 1], color: frameColor, ...floorMat });
  b.addShapeBox(-1, { hx: 0.026, hy: 0.075, hz: 0.016, xform: [0.0, 0.055, 0.33, 0, 0, 0, 1], color: [0.28, 0.32, 0.38], ...floorMat });

  // Articulation 0: 2-DOF articulated vertical press ram + compliant wrist pad
  const ramMat = { density: 1800, mu: 0.35, gap: 0.001, restitution: 0.0 };
  const ram = b.addBody({ label: 'pusher_ram' });
  b.addShapeCylinder(ram, { radius: 0.013, halfHeight: 0.045, xform: [0, 0, 0.02, 0, 0, 0, 1], color: [0.80, 0.83, 0.88], ...ramMat });

  const pad = b.addBody({ label: 'pusher_pad' });
  b.addShapeCylinder(pad, { radius: 0.025, halfHeight: 0.009, xform: [0, 0, -0.012, 0, 0, 0, 1], color: [0.92, 0.62, 0.16], ...ramMat });

  b.addJointPrismatic(-1, ram, {
    axis: [0, 0, -1],
    parentXform: [0.0, 0.0, 0.285, 0, 0, 0, 1],
    childXform: IDENTITY,
    q: 0.0,
    limitLower: -0.01,
    limitUpper: 0.145,
    targetPos: 0.0,
    targetKe: 220,
    targetKd: 24,
    effortLimit: 70,
    damping: 0.5,
    label: 'pusher_z',
  });
  b.addJointRevolute(ram, pad, {
    axis: [1, 0, 0],
    parentXform: [0, 0, -0.028, 0, 0, 0, 1],
    childXform: IDENTITY,
    q: 0.0,
    limitLower: -0.25,
    limitUpper: 0.25,
    targetPos: 0.0,
    targetKe: 28,
    targetKd: 4,
    effortLimit: 20,
    damping: 0.1,
    label: 'pusher_tilt',
  });

  // 3 tightly-toleranced dynamic pegs (R_peg = 0.027 inside R_bore = 0.032)
  const pegMat = { density: 2600, mu: 0.20, gap: 0.001, restitution: 0.0 };
  const pegHalfH = 0.042;

  // Peg 0 (left bore at x = -0.12): cylindrical gold peg, offset & tilted onto chamfer
  const peg0 = b.addBody({
    xform: [-0.116, 0.003, 0.168, ...quatAxisAngle([0, 1, 0], 0.06)],
    label: 'peg_left_cyl',
  });
  b.addShapeCylinder(peg0, { radius: 0.027, halfHeight: pegHalfH, color: [0.92, 0.68, 0.18], ...pegMat });
  b.addShapeCylinder(peg0, { radius: 0.016, halfHeight: 0.010, xform: [0, 0, pegHalfH + 0.010, 0, 0, 0, 1], color: [0.76, 0.54, 0.14], ...pegMat });

  // Peg 1 (right bore at x = +0.12): hexagonal coral peg, offset & tilted
  const peg1 = b.addBody({
    xform: [0.116, -0.003, 0.185, ...quatAxisAngle([1, 0, 0], -0.05)],
    label: 'peg_right_hex',
  });
  b.addShapeConvexHull(peg1, { vertices: hexPrismVertices(0.0275, pegHalfH), color: [0.88, 0.30, 0.20], ...pegMat });
  b.addShapeCylinder(peg1, { radius: 0.016, halfHeight: 0.010, xform: [0, 0, pegHalfH + 0.010, 0, 0, 0, 1], color: [0.70, 0.22, 0.15], ...pegMat });

  // Peg 2 (center bore at x = 0.0): cylindrical emerald peg driven in by the articulated pusher
  const peg2 = b.addBody({
    xform: [0.002, 0.002, 0.156, ...quatAxisAngle([0, 1, 0], -0.03)],
    label: 'peg_center_driven',
  });
  b.addShapeCylinder(peg2, { radius: 0.027, halfHeight: pegHalfH, color: [0.10, 0.64, 0.46], ...pegMat });
  b.addShapeCylinder(peg2, { radius: 0.016, halfHeight: 0.010, xform: [0, 0, pegHalfH + 0.010, 0, 0, 0, 1], color: [0.08, 0.50, 0.36], ...pegMat });

  const { json, bin } = b.finalize({ solver: { substeps: 4, iterations: 16 } });

  // Bake 60 Hz trajectory for the 2-DOF pusher arm (6 seconds = 360 frames)
  // Pad bottom when q0 = 0 is at 0.285 - 0.028 - 0.021 = 0.236.
  // Peg 2 seated on bore floor (z = 0.022) has top of knob at 0.022 + 0.084 + 0.020 = 0.126.
  // So q0 = 0.110 brings pad bottom cleanly to z = 0.126!
  const targetFrames = 360;
  const driven = 2;
  const targets = new Float32Array(targetFrames * driven);
  for (let f = 0; f < targetFrames; f++) {
    const t = f / 60;
    let qz = 0.0;
    if (t < 0.35) {
      qz = 0.0;
    } else if (t < 2.1) {
      qz = 0.110 * smoothstep((t - 0.35) / 1.75);
    } else if (t < 3.0) {
      qz = 0.110;
    } else if (t < 4.2) {
      qz = 0.110 - 0.075 * smoothstep((t - 3.0) / 1.2);
    } else if (t < 5.3) {
      qz = 0.035 + 0.075 * smoothstep((t - 4.2) / 1.1);
    } else {
      qz = 0.110;
    }
    targets[f * driven + 0] = qz;
    targets[f * driven + 1] = 0.0;
  }
  const finalBin = appendTargets(json, bin, targets, targetFrames, driven);
  json.demo = 'nist_sdf_peg';
  json.mouse_drag = true;
  json.info = {
    about: 'A 3-bore concave NIST-style MeshSDF housing receives tightly-toleranced cylindrical and hexagonal pegs while an articulated pusher arm drives the center peg home.',
    camera: { eye: [0.36, -0.48, 0.34], target: [0.0, 0.0, 0.10] },
  };
  writeScene('nist_sdf_peg', json, finalBin);
}

buildCablePile();
buildDeltaLinkage();
buildNistSdfPeg();
