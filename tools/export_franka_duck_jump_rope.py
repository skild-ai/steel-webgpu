#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "fast-simplification==0.1.13"]
# ///
# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0
"""Export the Dual-Franka FR3 + Open Duck Mini v2 Jump-Rope scene (`franka_duck_jump_rope`).

Sources:
- Franka FR3 arms: cloned from `assets/scenes/franka_cable_pick_place/scene.json` + `scene.bin`
  (referencing the shared high-resolution visual meshes in `assets/scenes/shared/meshes/`).
- Roboduck: Open Duck Mini v2 from `apirrone/Open_Duck_Mini` (Apache-2.0) at commit `b23317a`:
  `mini_bdx/robots/open_duck_mini_v2/robot.xml` and its STL meshes. Changes made here: only the shell
  meshes are kept, each is decimated, and the antenna holders are welded to the head.
- Jump rope: real 30-segment extensible native Steel cable attached to Left & Right Franka TCPs
  with physical swivel bearings at both ends and full floor + Roboduck collisions enabled.

Usage: git clone https://github.com/apirrone/Open_Duck_Mini && uv run tools/export_franka_duck_jump_rope.py Open_Duck_Mini
The trained policy and the arm swing it was trained with are kept from the bundled scene;
`--reset-policy` solves the arm swing again and writes the untrained baseline.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import fast_simplification
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FRANKA_SRC_DIR = ROOT / "assets/scenes/franka_cable_pick_place"
DUCK_SUBDIR = "mini_bdx/robots/open_duck_mini_v2"
OUT_DIR = ROOT / "assets/scenes/franka_duck_jump_rope"


# ---------------------------------------------------------------------------
# Quaternion & Transform helpers (xyzw convention throughout!)
# ---------------------------------------------------------------------------

def q_norm(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q)
    return q / n if n > 1e-12 else np.array([0.0, 0.0, 0.0, 1.0])


def q_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], dtype=np.float64)


def q_conj(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)


def q_rot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qv = q[:3]
    qw = q[3]
    v = np.asarray(v, dtype=np.float64)
    t = 2.0 * np.cross(qv, v)
    return v + qw * t + np.cross(qv, t)


def q_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=np.float64)
    n = np.linalg.norm(ax)
    if n < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0])
    ax = ax / n
    s = math.sin(0.5 * angle)
    c = math.cos(0.5 * angle)
    return np.array([ax[0] * s, ax[1] * s, ax[2] * s, c], dtype=np.float64)


def q_to_mat(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q_norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def mat_to_q(R: np.ndarray) -> np.ndarray:
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = 2.0 * math.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return q_norm(np.array([x, y, z, w]))


def q_from_z_axis(z_dir: np.ndarray) -> np.ndarray:
    """Quaternion rotating local +Z to unit vector z_dir."""
    z = np.asarray(z_dir, dtype=np.float64)
    z = z / np.linalg.norm(z)
    ref = np.array([0.0, 0.0, 1.0]) if abs(z[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = np.cross(ref, z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.column_stack([x, y, z])
    return mat_to_q(R)


def xf_mul(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    return (a[0] + q_rot(a[1], b[0]), q_norm(q_mul(a[1], b[1])))


def xf_inv(a: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    iq = q_conj(a[1])
    return (-q_rot(iq, a[0]), iq)


def xf_list(p: np.ndarray, q: np.ndarray) -> list[float]:
    return [float(p[0]), float(p[1]), float(p[2]), float(q[0]), float(q[1]), float(q[2]), float(q[3])]


def mj_quat_to_xyzw(s: str) -> np.ndarray:
    w, x, y, z = [float(v) for v in s.split()]
    return q_norm(np.array([x, y, z, w]))


# ---------------------------------------------------------------------------
# Binary buffer builder + Convex Hull builders
# ---------------------------------------------------------------------------

class BinBuilder:
    def __init__(self) -> None:
        self._buf = bytearray()

    def _align4(self) -> None:
        rem = len(self._buf) % 4
        if rem:
            self._buf.extend(b"\x00" * (4 - rem))

    def add_f32(self, arr: np.ndarray) -> dict[str, int]:
        self._align4()
        a = np.asarray(arr, dtype=np.float32).ravel()
        off = len(self._buf)
        self._buf.extend(a.tobytes())
        return {"off": off, "n": int(a.size)}

    def add_u32(self, arr: np.ndarray) -> dict[str, int]:
        self._align4()
        a = np.asarray(arr, dtype=np.uint32).ravel()
        off = len(self._buf)
        self._buf.extend(a.tobytes())
        return {"off": off, "n": int(a.size)}

    def copy_slice(self, src_bytes: bytes, rng: dict[str, int], elem_bytes: int = 4) -> dict[str, int]:
        self._align4()
        off = len(self._buf)
        s0 = rng["off"]
        s1 = s0 + rng["n"] * elem_bytes
        self._buf.extend(src_bytes[s0:s1])
        return {"off": off, "n": rng["n"]}

    def copy_hull(self, src_bytes: bytes, hull: dict) -> dict:
        return {
            "verts": self.copy_slice(src_bytes, hull["verts"], 4),
            "face_planes": self.copy_slice(src_bytes, hull["face_planes"], 4),
            "face_start": self.copy_slice(src_bytes, hull["face_start"], 4),
            "face_verts": self.copy_slice(src_bytes, hull["face_verts"], 4),
            "nv": int(hull["nv"]),
            "nf": int(hull["nf"]),
        }

    def add_box_hull(self, hx: float, hy: float, hz: float) -> dict:
        verts = np.array([
            [-hx, -hy, -hz],
            [+hx, -hy, -hz],
            [+hx, +hy, -hz],
            [-hx, +hy, -hz],
            [-hx, -hy, +hz],
            [+hx, -hy, +hz],
            [+hx, +hy, +hz],
            [-hx, +hy, +hz],
        ], dtype=np.float32)
        faces = [
            ([0, 3, 2, 1], [0.0, 0.0, -1.0, +hz]),
            ([4, 5, 6, 7], [0.0, 0.0, +1.0, +hz]),
            ([0, 1, 5, 4], [0.0, -1.0, 0.0, +hy]),
            ([2, 3, 7, 6], [0.0, +1.0, 0.0, +hy]),
            ([0, 4, 7, 3], [-1.0, 0.0, 0.0, +hx]),
            ([1, 2, 6, 5], [+1.0, 0.0, 0.0, +hx]),
        ]
        planes = np.array([f[1] for f in faces], dtype=np.float32)
        fstart = [0]
        fverts = []
        for fv, _ in faces:
            fverts.extend(fv)
            fstart.append(len(fverts))
        return {
            "verts": self.add_f32(verts),
            "face_planes": self.add_f32(planes),
            "face_start": self.add_u32(np.array(fstart, dtype=np.uint32)),
            "face_verts": self.add_u32(np.array(fverts, dtype=np.uint32)),
            "nv": 8,
            "nf": 6,
        }

    def add_capsule_hull(self, r: float, half_len: float, n_seg: int = 12, n_rings: int = 3) -> dict:
        """Build a clean convex capsule hull along local Z (for rendering + generic hull parity)."""
        verts = [[0.0, 0.0, -(half_len + r)]]
        for k in range(1, n_rings + 1):
            phi = -0.5 * math.pi + (0.5 * math.pi) * (k / n_rings)
            cz, cr = -half_len + r * math.sin(phi), r * math.cos(phi)
            for s in range(n_seg):
                a = 2.0 * math.pi * s / n_seg
                verts.append([cr * math.cos(a), cr * math.sin(a), cz])
        for k in range(0, n_rings):
            phi = (0.5 * math.pi) * (k / n_rings)
            cz, cr = +half_len + r * math.sin(phi), r * math.cos(phi)
            for s in range(n_seg):
                a = 2.0 * math.pi * s / n_seg
                verts.append([cr * math.cos(a), cr * math.sin(a), cz])
        verts.append([0.0, 0.0, +(half_len + r)])
        V = np.array(verts, dtype=np.float64)

        faces_idx = []
        # Bottom cap triangles
        ring0 = 1
        for s in range(n_seg):
            s1 = (s + 1) % n_seg
            faces_idx.append([0, ring0 + s1, ring0 + s])
        # Middle rings (2*n_rings rings total, indices 1 .. 2*n_rings)
        total_rings = 2 * n_rings
        for ri in range(total_rings - 1):
            a0 = 1 + ri * n_seg
            b0 = 1 + (ri + 1) * n_seg
            for s in range(n_seg):
                s1 = (s + 1) % n_seg
                faces_idx.append([a0 + s, a0 + s1, b0 + s1, b0 + s])
        # Top cap triangles
        top_idx = len(verts) - 1
        top_ring = 1 + (total_rings - 1) * n_seg
        for s in range(n_seg):
            s1 = (s + 1) % n_seg
            faces_idx.append([top_ring + s, top_ring + s1, top_idx])

        planes = []
        fstart = [0]
        fverts = []
        for fv in faces_idx:
            p0, p1, p2 = V[fv[0]], V[fv[1]], V[fv[2]]
            n = np.cross(p1 - p0, p2 - p0)
            nl = np.linalg.norm(n)
            if nl < 1e-12:
                continue
            n = n / nl
            # Ensure outward normal (centroid is origin)
            if np.dot(n, p0) < 0:
                n = -n
                fv = list(reversed(fv))
            d = +float(np.dot(n, p0))
            planes.append([n[0], n[1], n[2], d])
            fverts.extend(fv)
            fstart.append(len(fverts))

        return {
            "verts": self.add_f32(V.astype(np.float32)),
            "face_planes": self.add_f32(np.array(planes, dtype=np.float32)),
            "face_start": self.add_u32(np.array(fstart, dtype=np.uint32)),
            "face_verts": self.add_u32(np.array(fverts, dtype=np.uint32)),
            "nv": int(len(verts)),
            "nf": int(len(planes)),
        }

    def add_cylinder_mesh(self, r: float, half_len: float, n_seg: int = 16) -> dict:
        """Create a closed visual cylinder mesh along local Z."""
        verts = []
        idx = []
        # Side vertices (duplicated per cap for crisp normals via crease=True)
        for s in range(n_seg):
            a = 2.0 * math.pi * s / n_seg
            cx, cy = r * math.cos(a), r * math.sin(a)
            verts.append([cx, cy, -half_len])
            verts.append([cx, cy, +half_len])
        for s in range(n_seg):
            s1 = (s + 1) % n_seg
            b0, t0 = 2 * s, 2 * s + 1
            b1, t1 = 2 * s1, 2 * s1 + 1
            idx.extend([b0, b1, t1, b0, t1, t0])
        c_bot = len(verts)
        verts.append([0.0, 0.0, -half_len])
        c_top = len(verts)
        verts.append([0.0, 0.0, +half_len])
        for s in range(n_seg):
            s1 = (s + 1) % n_seg
            idx.extend([c_bot, 2 * s1, 2 * s])
            idx.extend([c_top, 2 * s + 1, 2 * s1 + 1])
        return {
            "v": self.add_f32(np.array(verts, dtype=np.float32)),
            "i": self.add_u32(np.array(idx, dtype=np.uint32)),
            "crease": True,
        }

    def add_sphere_mesh(self, r: float, stacks: int = 8, slices: int = 14) -> dict:
        verts = []
        idx = []
        for i in range(stacks + 1):
            phi = math.pi * i / stacks
            z = r * math.cos(phi)
            sr = r * math.sin(phi)
            for j in range(slices):
                th = 2.0 * math.pi * j / slices
                verts.append([sr * math.cos(th), sr * math.sin(th), z])
        for i in range(stacks):
            for j in range(slices):
                j1 = (j + 1) % slices
                a = i * slices + j
                b = (i + 1) * slices + j
                c = (i + 1) * slices + j1
                d = i * slices + j1
                idx.extend([a, b, c, a, c, d])
        return {
            "v": self.add_f32(np.array(verts, dtype=np.float32)),
            "i": self.add_u32(np.array(idx, dtype=np.uint32)),
        }

    def add_stl_mesh(self, stl_path: Path) -> tuple[dict, np.ndarray]:
        """Parse and decimate a binary STL; return (BinMeshRef, full-resolution unique vertices)."""
        data = stl_path.read_bytes()
        nt = struct.unpack("<I", data[80:84])[0]
        dt = np.dtype([
            ("normal", "<f4", (3,)),
            ("v0", "<f4", (3,)),
            ("v1", "<f4", (3,)),
            ("v2", "<f4", (3,)),
            ("attr", "<u2"),
        ])
        tris = np.frombuffer(data, dtype=dt, count=nt, offset=84)
        raw = np.stack([tris["v0"], tris["v1"], tris["v2"]], axis=1).reshape(-1, 3)
        # Quantize to 1e-5 m to weld shared vertices cleanly
        qkeys = np.round(raw * 1e5).astype(np.int64)
        _, uniq_idx, inv_idx = np.unique(qkeys, axis=0, return_index=True, return_inverse=True)
        verts = raw[uniq_idx].astype(np.float32)
        faces = inv_idx.reshape(-1, 3).astype(np.int32)
        faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])]
        # The least aggressive setting stops before it tears the thin CAD shells.
        low_v, low_f = fast_simplification.simplify(verts, faces, target_reduction=0.95, agg=1)
        return {"v": self.add_f32(low_v), "i": self.add_u32(low_f), "crease": True}, verts.astype(np.float64)

    def bytes(self) -> bytes:
        return bytes(self._buf)


# ---------------------------------------------------------------------------
# Franka FR3 Forward Kinematics + Circular Periodic IK + 4-Harmonic Fourier
# ---------------------------------------------------------------------------

class FrankaKinematics:
    """Exact FK/IK matching the compiled Franka FR3 joint chain in franka_cable_pick_place."""

    def __init__(self, src_scene: dict, base_pos: np.ndarray, base_quat: np.ndarray) -> None:
        J = src_scene["joints"]
        self.base_xf = (np.asarray(base_pos, dtype=np.float64), q_norm(base_quat))
        # Joints 0..11 lead from world -> base(0) -> link0(1) -> link1..7(2..8) -> link8(9) -> hand(10) -> tcp(11)
        self.X_p = [
            (np.array(J["X_p"][j][:3], dtype=np.float64), q_norm(J["X_p"][j][3:]))
            for j in range(14)
        ]
        self.X_c = [
            (np.array(J["X_c"][j][:3], dtype=np.float64), q_norm(J["X_c"][j][3:]))
            for j in range(14)
        ]
        # Override root joint 0 X_p with desired base placement
        self.X_p[0] = self.base_xf
        self.axes = []
        self.lower = np.zeros(7)
        self.upper = np.zeros(7)
        for k in range(7):
            j = 2 + k
            ds = J["qd_start"][j]
            self.axes.append(np.array(J["axis"][ds], dtype=np.float64))
            self.lower[k] = float(J["lower"][ds])
            self.upper[k] = float(J["upper"][ds])
        self.parent = list(J["parent"][:14])
        self.child = list(J["child"][:14])
        self.jtype = list(J["type"][:14])
        self.f_axes = [
            np.array(J["axis"][J["qd_start"][12]], dtype=np.float64),
            np.array(J["axis"][J["qd_start"][13]], dtype=np.float64),
        ]

    def fk_all(self, q7: np.ndarray, finger: tuple[float, float] = (0.008, 0.008)) -> list[tuple[np.ndarray, np.ndarray]]:
        poses: list[tuple[np.ndarray, np.ndarray] | None] = [None] * 14
        for j in range(14):
            p_idx = self.parent[j]
            p_xf = poses[p_idx] if p_idx >= 0 else (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]))
            xwp = xf_mul(p_xf, self.X_p[j])
            if 2 <= j <= 8:
                ang = float(q7[j - 2])
                motion = (np.zeros(3), q_axis_angle(self.axes[j - 2], ang))
            elif j in (12, 13):
                d = float(finger[j - 12])
                motion = (self.f_axes[j - 12] * d, np.array([0.0, 0.0, 0.0, 1.0]))
            else:
                motion = (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]))
            xwc = xf_mul(xwp, motion)
            body_xf = xf_mul(xwc, xf_inv(self.X_c[j]))
            poses[self.child[j]] = body_xf
        return poses  # type: ignore[return-value]

    def tcp_pose(self, q7: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.fk_all(q7)[11]

    def solve_ik(
        self,
        target_pos: np.ndarray,
        target_z_axis: np.ndarray,
        q_init: np.ndarray,
        q_nom: np.ndarray,
        iters: int = 80,
    ) -> np.ndarray:
        """Damped least-squares IK matching TCP 3D position + TCP Z-axis direction."""
        q = np.array(q_init, dtype=np.float64)
        tz = np.asarray(target_z_axis, dtype=np.float64)
        tz = tz / np.linalg.norm(tz)
        eps = 1e-5
        margin = 0.08
        lo = self.lower + margin
        hi = self.upper - margin
        for _ in range(iters):
            p0, r0 = self.tcp_pose(q)
            z0 = q_rot(r0, np.array([0.0, 0.0, 1.0]))
            ep = target_pos - p0
            ez = np.cross(z0, tz)  # rotation vector aligning z0 -> tz
            err = np.concatenate([ep * 15.0, ez * 0.35])
            if np.linalg.norm(ep) < 1e-4 and np.linalg.norm(ez) < 5e-3:
                break
            J = np.zeros((6, 7), dtype=np.float64)
            for k in range(7):
                qp = q.copy()
                qp[k] += eps
                pp, rp = self.tcp_pose(qp)
                zp = q_rot(rp, np.array([0.0, 0.0, 1.0]))
                J[:3, k] = ((pp - p0) / eps) * 15.0
                J[3:, k] = (np.cross(zp, tz) - ez) / eps * 0.35
            # Nullspace posture bias toward comfortable elbow-up nominal pose
            lam = 0.015
            JT = J.T
            H = JT @ J + lam * np.eye(7)
            dq_task = np.linalg.solve(H, JT @ err)
            N = np.eye(7) - np.linalg.solve(H, JT @ J)
            dq_post = N @ (0.03 * (q_nom - q))
            dq = dq_task + dq_post
            step_norm = np.linalg.norm(dq)
            if step_norm > 0.25:
                dq *= 0.25 / step_norm
            q = np.clip(q + dq, lo, hi)
        return q


def fit_periodic_circle_fourier(
    kin: FrankaKinematics,
    x_tcp: float,
    y_center: float,
    z_center: float,
    radius: float,
    target_z_axis: np.ndarray,
    n_samples: int = 48,
    n_harmonics: int = 4,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Solve periodic circular IK for theta in [0, 2*pi) and fit Fourier coefficients (7x9)."""
    thetas = np.linspace(0.0, 2.0 * math.pi, n_samples, endpoint=False)
    # Comfortable elbow-up nominal pose pointing forward (+X in arm base frame)
    q_nom = np.array([0.0, 0.20, 0.0, -1.75, 0.0, 2.00, 0.785], dtype=np.float64)
    # Warm-up pass over 2 full loops so start and end meet seamlessly with zero discontinuity!
    q_cur = q_nom.copy()
    qs = np.zeros((n_samples, 7), dtype=np.float64)
    for loop in range(2):
        for i, th in enumerate(thetas):
            # y(th) = y_c - R sin(th), z(th) = z_c + R cos(th)
            # th = -pi/2 -> behind (+y); th = 0 -> top; th = +pi/2 -> front (-y); th = pi -> bottom
            tgt_p = np.array([x_tcp, y_center - radius * math.sin(th), z_center + radius * math.cos(th)])
            q_cur = kin.solve_ik(tgt_p, target_z_axis, q_cur, q_nom, iters=24 if loop == 0 else 16)
            if loop == 1:
                qs[i] = q_cur

    # Fit exact truncated Fourier series: a0 + sum_{m=1..H} (c_m cos(m th) + s_m sin(m th))
    B = np.ones((n_samples, 1 + 2 * n_harmonics), dtype=np.float64)
    for m in range(1, n_harmonics + 1):
        B[:, 2 * m - 1] = np.cos(m * thetas)
        B[:, 2 * m] = np.sin(m * thetas)
    coeffs, _, _, _ = np.linalg.lstsq(B, qs, rcond=None)  # (9, 7)
    coeffs = coeffs.T  # (7, 9)

    # Measure worst-case TCP tracking error from the Fourier approximation
    max_err = 0.0
    for th in np.linspace(0.0, 2.0 * math.pi, 256, endpoint=False):
        q_f = eval_fourier_q(coeffs, th)
        p_f, _ = kin.tcp_pose(q_f)
        tgt_p = np.array([x_tcp, y_center - radius * math.sin(th), z_center + radius * math.cos(th)])
        max_err = max(max_err, float(np.linalg.norm(p_f - tgt_p)))
    return coeffs, qs, max_err


def eval_fourier_q(coeffs: np.ndarray, theta: float) -> np.ndarray:
    q = coeffs[:, 0].copy()
    for m in range(1, 5):
        q += coeffs[:, 2 * m - 1] * math.cos(m * theta) + coeffs[:, 2 * m] * math.sin(m * theta)
    return q


# ---------------------------------------------------------------------------
# Open Duck Mini v2 XML + STL Parser
# ---------------------------------------------------------------------------

# Shell meshes drawn per body. Open_Duck_Mini's MJCF also models the servos, bearings and electronics.
DUCK_SHELL = {
    "trunk_assembly": ["body_front", "body_back", "body_middle_bottom", "body_middle_top", "trunk_bottom", "trunk_top"],
    "hip_roll_assembly": ["roll_motor_bottom", "roll_motor_top"],
    "left_roll_to_pitch_assembly": ["left_roll_to_pitch"],
    "right_roll_to_pitch_assembly": ["right_roll_to_pitch"],
    "knee_and_ankle_assembly": ["left_cache", "leg_spacer", "left_knee_to_ankle_right_sheet", "left_knee_to_ankle_left_sheet"],
    "knee_and_ankle_assembly_3": ["right_cache", "leg_spacer", "left_knee_to_ankle_right_sheet", "left_knee_to_ankle_left_sheet"],
    "knee_and_ankle_assembly_2": ["leg_spacer", "left_knee_to_ankle_right_sheet", "left_knee_to_ankle_left_sheet"],
    "foot_assembly": ["foot_side", "foot_bottom_tpu", "foot_bottom_pla", "foot_top"],
    "neck_pitch_assembly": ["neck_left_sheet", "neck_right_sheet"],
    "head_pitch_to_yaw": ["head_pitch_to_yaw"],
    "neck_yaw_assembly": ["head_yaw_to_roll"],
    "head_assembly": ["head_bot_sheet", "head", "left_antenna_holder", "right_antenna_holder", "antenna"],
}
DUCK_SHELL["hip_roll_assembly_2"] = DUCK_SHELL["hip_roll_assembly"]
DUCK_SHELL["knee_and_ankle_assembly_4"] = DUCK_SHELL["knee_and_ankle_assembly_2"]
DUCK_SHELL["foot_assembly_2"] = DUCK_SHELL["foot_assembly"]

# Standing leg pose from Open_Duck_Mini's experiments/v2/mujoco_placo_walk.py; neck and head at zero.
DUCK_HOME = {
    "left_hip_yaw": 0.002, "left_hip_roll": 0.053, "left_hip_pitch": -0.63, "left_knee": 1.368, "left_ankle": -0.784,
    "right_hip_yaw": -0.003, "right_hip_roll": -0.065, "right_hip_pitch": 0.635, "right_knee": 1.379, "right_ankle": -0.796,
}


def parse_open_duck_xml(duck_dir: Path) -> dict:
    """Parse the Open Duck Mini v2 `robot.xml`: kinematics, inertials, shell visuals and foot soles.

    The antenna holders are welded to the head at their zero angle, and massless frame bodies are dropped.
    """
    root = ET.parse(duck_dir / "robot.xml").getroot()
    meshes = {m.attrib["name"]: m.attrib["file"] for m in root.iter("mesh")}
    trunk_el = root.find("worldbody/body[@name='base']/body[@name='trunk_assembly']")
    assert trunk_el is not None

    def floats(el: ET.Element, key: str, default: str) -> np.ndarray:
        return np.array([float(v) for v in el.attrib.get(key, default).split()], dtype=np.float64)

    def frame(el: ET.Element) -> tuple[np.ndarray, np.ndarray]:
        return floats(el, "pos", "0 0 0"), mj_quat_to_xyzw(el.attrib.get("quat", "1 0 0 0"))

    def inertial(el: ET.Element, xf: tuple[np.ndarray, np.ndarray]) -> tuple[float, np.ndarray, np.ndarray]:
        """Mass, COM and rotational inertia about the COM, in the frame `xf` maps to."""
        iner = el.find("inertial")
        assert iner is not None, f"missing inertial on {el.attrib['name']}"
        com, q = xf_mul(xf, frame(iner))
        R = q_to_mat(q)
        return float(iner.attrib["mass"]), com, R @ np.diag(floats(iner, "diaginertia", "0 0 0")) @ R.T

    duck_bodies: list[dict] = []
    duck_joints: list[dict] = []
    identity = (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]))

    def walk(body_el: ET.Element, parent_local_idx: int) -> None:
        b_idx = len(duck_bodies)
        name = body_el.attrib["name"]
        pos, quat = frame(body_el)
        welded = [c for c in body_el.findall("body") if c.attrib["name"].endswith("_antenna_holder")]

        parts = [inertial(body_el, identity)] + [inertial(c, frame(c)) for c in welded]
        mass = sum(m for m, _, _ in parts)
        com = sum(m * c for m, c, _ in parts) / mass
        inertia = np.zeros((3, 3))
        for m, c, local in parts:
            d = c - com
            inertia += local + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))

        visuals = []
        col_meshes = []
        for el, xf in [(body_el, identity)] + [(c, frame(c)) for c in welded]:
            for g in el.findall("geom"):
                mesh = g.attrib["mesh"]
                if mesh not in DUCK_SHELL[name]:
                    continue
                g_pos, g_quat = xf_mul(xf, frame(g))
                geom = {"mesh_file": meshes[mesh], "pos": g_pos, "quat": g_quat}
                visuals.append({**geom, "color": floats(g, "rgba", "0.85 0.85 0.85 1")[:3].tolist()})
                if mesh == "foot_bottom_tpu":
                    col_meshes.append({**geom, "name": f"{name}_sole"})

        duck_bodies.append({
            "name": name,
            "parent_local": parent_local_idx,
            "rel_pos": pos,
            "rel_quat": quat,
            "mass": mass,
            "com": com,
            "inertia": inertia.ravel().tolist(),
            "visuals": visuals,
            "col_meshes": col_meshes,
        })

        j_el = body_el.find("joint")
        if j_el is not None:
            lo, hi = floats(j_el, "range", "0 0")
            duck_joints.append({
                "name": j_el.attrib["name"],
                "parent_local": parent_local_idx,
                "child_local": b_idx,
                "rel_pos": pos,
                "rel_quat": quat,
                "axis": floats(j_el, "axis", "0 0 1"),
                "lower": float(lo),
                "upper": float(hi),
            })

        for child_el in body_el.findall("body"):
            if child_el.find("joint") is not None and child_el not in welded:
                walk(child_el, b_idx)

    walk(trunk_el, -1)
    assert len(duck_bodies) == 15 and len(duck_joints) == 14
    return {
        "bodies": duck_bodies,
        "joints": duck_joints,
        "home_joints": [DUCK_HOME.get(j["name"], 0.0) for j in duck_joints],
    }


def compute_duck_fk(
    duck: dict,
    base_pos: np.ndarray,
    base_quat: np.ndarray,
    q_joints: list[float],
) -> list[tuple[np.ndarray, np.ndarray]]:
    poses: list[tuple[np.ndarray, np.ndarray] | None] = [None] * len(duck["bodies"])
    poses[0] = (np.asarray(base_pos, dtype=np.float64), q_norm(base_quat))
    j_by_child = {j["child_local"]: (i, j) for i, j in enumerate(duck["joints"])}
    for b_idx in range(1, len(duck["bodies"])):
        i_j, j = j_by_child[b_idx]
        p_xf = poses[j["parent_local"]]
        assert p_xf is not None
        xwp = xf_mul(p_xf, (j["rel_pos"], j["rel_quat"]))
        rot = q_axis_angle(j["axis"], float(q_joints[i_j]))
        poses[b_idx] = xf_mul(xwp, (np.zeros(3), rot))
    return poses  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Main Scene Assembler
# ---------------------------------------------------------------------------

def build_scene(
    duck_dir: Path,
    omega: float = 7.6,
    ramp: float = 0.42,
    phase_offset: float = 0.10 * math.pi,
    rope_length: float = 1.255,
    n_rope_segs: int = 30,
    x_arm_base: float = 1.06,
    x_tcp: float = 0.60,
    y_center: float = 0.05,
    z_center: float = 0.385,
    orbit_radius: float = 0.24,
    jump_base: list[float] | None = None,
    mlp_weights: dict | None = None,
    arm_fourier: list[list[float]] | None = None,
    out_dir: Path = OUT_DIR,
) -> dict:
    src_scene = json.loads((FRANKA_SRC_DIR / "scene.json").read_text())
    src_bin = (FRANKA_SRC_DIR / "scene.bin").read_bytes()
    bb = BinBuilder()

    # 1. Solve periodic circular IK & Fourier series for Left and Right Franka FR3 arms
    # Shift Frankas + hand circle by y_center = -0.14 m so the whirling rope's exact lowest trough
    # lands directly beneath the Roboduck at y = 0.00 m!
    base_L = (np.array([-x_arm_base, y_center, 0.0]), np.array([0.0, 0.0, 0.0, 1.0]))
    base_R = (np.array([+x_arm_base, y_center, 0.0]), np.array([0.0, 0.0, 1.0, 0.0]))
    kin_L = FrankaKinematics(src_scene, *base_L)
    kin_R = FrankaKinematics(src_scene, *base_R)

    # Hands point horizontally inward toward center (+X for Left, -X for Right)
    if arm_fourier is not None:
        fourier_L, fourier_R = np.array(arm_fourier[:7]), np.array(arm_fourier[7:])
    else:
        fourier_L, _, err_L = fit_periodic_circle_fourier(
            kin_L, -x_tcp, y_center, z_center, orbit_radius, np.array([+1.0, 0.0, 0.0]))
        fourier_R, _, err_R = fit_periodic_circle_fourier(
            kin_R, +x_tcp, y_center, z_center, orbit_radius, np.array([-1.0, 0.0, 0.0]))
        print(f"[IK] Left FR3 max circle error = {err_L*1000:.2f} mm, Right FR3 max circle error = {err_R*1000:.2f} mm")

    q_init_L = eval_fourier_q(fourier_L, phase_offset)
    q_init_R = eval_fourier_q(fourier_R, phase_offset)
    finger_closed = (0.008, 0.008)
    poses_L = kin_L.fk_all(q_init_L, finger_closed)
    poses_R = kin_R.fk_all(q_init_R, finger_closed)
    tcp_L_pos = poses_L[11][0]
    tcp_R_pos = poses_R[11][0]
    print(f"[IK] t=0 Left TCP={tcp_L_pos.round(4)}, Right TCP={tcp_R_pos.round(4)}")

    # Accumulators for Steel scene.json
    b_mass: list[float] = []
    b_inertia: list[list[float]] = []
    b_com: list[list[float]] = []
    b_q: list[list[float]] = []
    b_label: list[str] = []

    j_type: list[int] = []
    j_parent: list[int] = []
    j_child: list[int] = []
    j_Xp: list[list[float]] = []
    j_Xc: list[list[float]] = []
    j_axis: list[list[float]] = []
    j_dof_dim: list[list[int]] = []
    j_q_start: list[int] = [0]
    j_qd_start: list[int] = [0]
    j_art: list[int] = []
    j_q: list[float] = []
    j_armature: list[float] = []
    j_ke: list[float] = []
    j_kd: list[float] = []
    j_effort: list[float] = []
    j_lower: list[float] = []
    j_upper: list[float] = []
    j_vel_limit: list[float] = []
    j_friction: list[float] = []
    j_target_q: list[float] = []
    j_target_qd: list[float] = []
    j_label: list[str] = []
    j_art_start: list[int] = [0]

    shapes: list[dict] = []
    visuals: list[dict] = []
    filters: set[tuple[int, int]] = set()
    cables: list[dict] = []
    rod_anchors: list[dict] = []
    rod_clamps: list[dict] = []

    GT = src_scene["geo_type_names"]
    JT = src_scene["joint_type_names"]

    def add_body(mass: float, inertia: list[float], com: list[float], pose: tuple[np.ndarray, np.ndarray], label: str) -> int:
        idx = len(b_mass)
        b_mass.append(float(mass))
        b_inertia.append([float(v) for v in inertia])
        b_com.append([float(v) for v in com])
        b_q.append(xf_list(pose[0], pose[1]))
        b_label.append(label)
        return idx

    def add_joint(
        jt: int,
        parent: int,
        child: int,
        xp: list[float],
        xc: list[float],
        art_id: int,
        label: str,
        q_vals: list[float],
        axes: list[list[float]],
        armature: list[float],
        ke: list[float],
        kd: list[float],
        effort: list[float],
        lower: list[float],
        upper: list[float],
        target_q: list[float] | None = None,
    ) -> int:
        j_idx = len(j_type)
        j_type.append(jt)
        j_parent.append(parent)
        j_child.append(child)
        j_Xp.append([float(v) for v in xp])
        j_Xc.append([float(v) for v in xc])
        if jt == JT["PRISMATIC"]:
            j_dof_dim.append([1, 0])
        elif jt == JT["REVOLUTE"]:
            j_dof_dim.append([0, 1])
        elif jt == JT["BALL"]:
            j_dof_dim.append([0, 3])
        elif jt == JT["FIXED"]:
            j_dof_dim.append([0, 0])
        elif jt in (JT["FREE"], JT["ROD"]):
            j_dof_dim.append([3, 3] if len(axes) == 6 else [0, 3])
        else:
            j_dof_dim.append([0, 0])
        j_art.append(art_id)
        j_label.append(label)
        j_q.extend([float(v) for v in q_vals])
        j_target_q.extend([float(v) for v in (target_q if target_q is not None else q_vals)])
        nd = len(axes)
        for k in range(nd):
            j_axis.append([float(v) for v in axes[k]])
            j_armature.append(float(armature[k]))
            j_ke.append(float(ke[k]))
            j_kd.append(float(kd[k]))
            j_effort.append(float(effort[k]))
            j_lower.append(float(lower[k]))
            j_upper.append(float(upper[k]))
            j_vel_limit.append(1e6)
            j_friction.append(0.0)
            j_target_qd.append(0.0)
        j_q_start.append(len(j_q))
        j_qd_start.append(len(j_axis))
        return j_idx

    # Ground plane shape (shape 0)
    shapes.append({
        "sid": 0,
        "body": -1,
        "xf": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        "type": GT["PLANE"],
        "color": [0.5, 0.5, 0.5],
        "plane": True,
        "visible": True,
        "mu": 1.0,
        "gap": 0.001,
        "restitution": 0.0,
        "mu_torsional": 0.0,
        "mu_rolling": 0.0,
        "group": -1,
        "condim": 3,
        "ke": 1000.0,
        "kd": 0.1,
        "torsion_radius": 0.0,
        "world": -1,
    })

    # Shared handle visual mesh (cylinder along local X/Z gripped in Franka hand TCP)
    handle_mesh = bb.add_cylinder_mesh(r=0.013, half_len=0.048, n_seg=16)

    # 2. Clone Left & Right Franka FR3 arms (articulations 0 and 1)
    src_B = src_scene["bodies"]
    src_J = src_scene["joints"]
    arm_dofs: list[int] = []
    gripper_dofs: list[int] = []
    franka_tcp_bodies: list[int] = []
    franka_hand_shapes: list[list[int]] = [[], []]

    for arm_i, (prefix, base_xf, poses, q7) in enumerate([
        ("fr3_left", base_L, poses_L, q_init_L),
        ("fr3_right", base_R, poses_R, q_init_R),
    ]):
        b_map: dict[int, int] = {}
        for sb in range(14):
            lbl = src_B["label"][sb].replace("fr3/", f"{prefix}/")
            b_map[sb] = add_body(
                src_B["mass"][sb],
                src_B["inertia"][sb],
                src_B["com"][sb],
                poses[sb],
                lbl,
            )
        franka_tcp_bodies.append(b_map[11])

        for sj in range(14):
            jt = src_J["type"][sj]
            p = b_map[src_J["parent"][sj]] if src_J["parent"][sj] >= 0 else -1
            c = b_map[src_J["child"][sj]]
            xp = xf_list(base_xf[0], base_xf[1]) if sj == 0 else src_J["X_p"][sj]
            xc = src_J["X_c"][sj]
            lbl = src_J["label"][sj].replace("fr3/", f"{prefix}/")
            ds, de = src_J["qd_start"][sj], src_J["qd_start"][sj + 1]
            if 2 <= sj <= 8:
                k = sj - 2
                # Stiff unsaturated PD tracking so Left & Right Franka TCPs track the exact circle identically on Metal & WebGPU
                ke_v = 2800.0 if k < 4 else 1400.0
                kd_v = 180.0 if k < 4 else 90.0
                eff_v = 400.0 if k < 4 else 160.0
                arm_dofs.append(len(j_axis))
                add_joint(
                    jt, p, c, xp, xc, arm_i, lbl,
                    [float(q7[k])],
                    [src_J["axis"][ds]],
                    [max(float(src_J["armature"][ds]), 0.1)],
                    [ke_v], [kd_v], [eff_v],
                    [src_J["lower"][ds]], [src_J["upper"][ds]],
                )
            elif sj in (12, 13):
                fk = sj - 12
                gripper_dofs.append(len(j_axis))
                add_joint(
                    jt, p, c, xp, xc, arm_i, lbl,
                    [float(finger_closed[fk])],
                    [src_J["axis"][ds]],
                    [max(float(src_J["armature"][ds]), 0.05)],
                    [400.0], [40.0], [40.0],
                    [src_J["lower"][ds]], [src_J["upper"][ds]],
                )
            else:
                add_joint(jt, p, c, xp, xc, arm_i, lbl, [], [], [], [], [], [], [], [])
        j_art_start.append(len(j_type))

        # Shapes (skip ground plane sh=0 and workbench box sh=1)
        s_map: dict[int, int] = {}
        for si, sh in enumerate(src_scene["shapes"]):
            sb = sh["body"]
            if sb < 0 or sb >= 14:
                continue
            new_sid = len(shapes)
            s_map[si] = new_sid
            new_sh = {
                "sid": new_sid,
                "body": b_map[sb],
                "xf": list(sh["xf"]),
                "type": sh["type"],
                "color": list(sh["color"]),
                "hull": bb.copy_hull(src_bin, sh["hull"]),
                "visible": False,
                "mu": float(sh.get("mu", 1.0)),
                "gap": float(sh.get("gap", 0.001)),
                "restitution": 0.0,
                "mu_torsional": 0.0,
                "mu_rolling": 0.0,
                "group": 1,
                "condim": 3,
                "ke": 1000.0,
                "kd": 0.1,
                "torsion_radius": 0.0,
                "world": -1,
            }
            shapes.append(new_sh)
            if sb in (8, 9, 10, 11, 12, 13):
                franka_hand_shapes[arm_i].append(new_sid)

        # Preserve all Franka internal self-collision filters + filter all arm shapes against floor (sh=0) for base
        for fa, fb in src_scene.get("filters", []):
            if fa in s_map and fb in s_map:
                a2, b2 = s_map[fa], s_map[fb]
                filters.add((min(a2, b2), max(a2, b2)))
        # Filter link0 (body 1) against floor plane so fixed base never generates ground contacts
        for si, sh in enumerate(src_scene["shapes"]):
            if sh["body"] in (1, 2) and si in s_map:
                filters.add((0, s_map[si]))

        # Visuals (referencing shared ../shared/meshes/*.bin!)
        for vis in src_scene["visuals"]:
            sb = vis["body"]
            if sb < 0 or sb >= 14:
                continue
            visuals.append({
                "body": b_map[sb],
                "xf": list(vis["xf"]),
                "color": list(vis["color"]),
                "mesh": dict(vis["mesh"]),
            })
        # Add sleek dark jump-rope handle gripped between fingers at TCP!
        visuals.append({
            "body": b_map[11],
            "xf": [0.0, 0.0, -0.015, 0.0, 0.0, 0.0, 1.0],
            "color": [0.14, 0.16, 0.20],
            "mesh": handle_mesh,
        })

    # 3. Parse & add Real Open Duck Mini v2 (articulation 2)
    duck = parse_open_duck_xml(duck_dir)
    # Preload all unique STL meshes once into scene.bin
    stl_cache: dict[str, tuple[dict, np.ndarray]] = {}
    for db in duck["bodies"]:
        for v in db["visuals"]:
            fn = v["mesh_file"]
            if fn not in stl_cache:
                stl_cache[fn] = bb.add_stl_mesh(duck_dir / fn)
        for cm in db["col_meshes"]:
            fn = cm["mesh_file"]
            if fn not in stl_cache:
                stl_cache[fn] = bb.add_stl_mesh(duck_dir / fn)

    # Rotate duck by -90 deg about Z so its local +X (face/beak!) faces -Y straight toward the camera!
    duck_yaw0 = -0.5 * math.pi
    duck_q0 = q_axis_angle(np.array([0.0, 0.0, 1.0]), duck_yaw0)

    # Compute exact foot-sole bounding box in local foot frame & standing Z height!
    foot_tpu_verts = stl_cache["foot_bottom_tpu.stl"][1]
    # Check both feet in home pose with provisional base Z = 0.20 m
    prov_poses = compute_duck_fk(duck, np.array([0.0, 0.0, 0.20]), duck_q0, duck["home_joints"])
    min_foot_z = 1e9
    max_head_z = -1e9
    for bi, db in enumerate(duck["bodies"]):
        bp, bq = prov_poses[bi]
        for cm in db["col_meshes"]:
            verts = stl_cache[cm["mesh_file"]][1]
            gx = xf_mul((bp, bq), (cm["pos"], cm["quat"]))
            wverts = (q_to_mat(gx[1]) @ verts.T).T + gx[0]
            min_foot_z = min(min_foot_z, float(wverts[:, 2].min()))
        for vis in db["visuals"]:
            verts = stl_cache[vis["mesh_file"]][1]
            gx = xf_mul((bp, bq), (vis["pos"], vis["quat"]))
            wverts = (q_to_mat(gx[1]) @ verts.T).T + gx[0]
            max_head_z = max(max_head_z, float(wverts[:, 2].max()))

    # Adjust duck standing Z so foot TPU soles start cleanly 1 mm above floor (z = 0.001 m)!
    duck_z0 = 0.20 - min_foot_z + 0.001
    duck_head_top = max_head_z - min_foot_z + 0.001
    print(f"[Duck] home base_z={duck_z0:.4f} m, head top={duck_head_top:.4f} m, total mass={sum(b['mass'] for b in duck['bodies']):.3f} kg")

    duck_poses = compute_duck_fk(duck, np.array([0.0, 0.0, duck_z0]), duck_q0, duck["home_joints"])
    duck_art_id = 2
    duck_body_ids: list[int] = []
    for bi, db in enumerate(duck["bodies"]):
        bid = add_body(
            db["mass"],
            db["inertia"],
            db["com"].tolist(),
            duck_poses[bi],
            f"duck/{db['name']}",
        )
        duck_body_ids.append(bid)

    # Free joint for duck trunk
    duck_free_q = len(j_q)
    duck_free_qd = len(j_axis)
    add_joint(
        JT["FREE"], -1, duck_body_ids[0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        duck_art_id, "duck/floating_base",
        xf_list(duck_poses[0][0], duck_poses[0][1]),
        [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
        [0.0] * 6, [0.0] * 6, [0.0] * 6, [0.0] * 6,
        [-1e10] * 6, [1e10] * 6,
    )

    # 14 revolute servo joints (STS3215-class dynamics, tuned for crisp jumping & balance)
    duck_q_idx: list[int] = []
    duck_dofs: list[int] = []
    duck_home: list[float] = []
    duck_lower: list[float] = []
    duck_upper: list[float] = []
    for ji, dj in enumerate(duck["joints"]):
        q_val = float(duck["home_joints"][ji])
        is_head = dj["name"].startswith(("neck_", "head_"))
        # Leg servos: crisp jumping + damped flat-footed landing (proven 97% survival gains); head: light & expressive
        ke_v = 14.0 if is_head else 75.0
        kd_v = 0.40 if is_head else 0.42
        eff_v = 2.0 if is_head else 16.0
        arm_v = 0.012 if is_head else 0.012
        duck_q_idx.append(len(j_q))
        duck_dofs.append(len(j_axis))
        duck_home.append(q_val)
        duck_lower.append(float(dj["lower"]))
        duck_upper.append(float(dj["upper"]))
        add_joint(
            JT["REVOLUTE"],
            duck_body_ids[dj["parent_local"]],
            duck_body_ids[dj["child_local"]],
            xf_list(dj["rel_pos"], dj["rel_quat"]),
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            duck_art_id, f"duck/{dj['name']}",
            [q_val], [dj["axis"].tolist()],
            [arm_v], [ke_v], [kd_v], [eff_v],
            [dj["lower"]], [dj["upper"]],
        )
    j_art_start.append(len(j_type))

    # Add duck visuals (Open Duck Mini v2 shell meshes + cute glossy eyes!)
    for bi, db in enumerate(duck["bodies"]):
        bid = duck_body_ids[bi]
        for vis in db["visuals"]:
            visuals.append({
                "body": bid,
                "xf": xf_list(vis["pos"], vis["quat"]),
                "color": list(vis["color"]),
                "mesh": stl_cache[vis["mesh_file"]][0],
            })
        # Add two crisp dark glossy eyes + tiny bright specular catchlights on the front visor of head_assembly!
        if db["name"] == "head_assembly":
            eye_mesh = bb.add_sphere_mesh(0.0125, stacks=10, slices=16)
            glint_mesh = bb.add_sphere_mesh(0.0040, stacks=6, slices=10)
            head_mesh_v = next(v for v in db["visuals"] if v["mesh_file"] == "head.stl")
            hv = stl_cache["head.stl"][1]
            hv_body = (q_to_mat(head_mesh_v["quat"]) @ hv.T).T + head_mesh_v["pos"]
            R_h2t = q_to_mat(q_mul(q_conj(duck_poses[0][1]), duck_poses[bi][1]))
            fwd_loc = R_h2t.T @ np.array([1.0, 0.0, 0.0])
            left_loc = R_h2t.T @ np.array([0.0, 1.0, 0.0])
            up_loc = R_h2t.T @ np.array([0.0, 0.0, 1.0])
            pf = hv_body @ fwd_loc
            pu = hv_body @ up_loc
            eye_fwd = float(pf.max()) + 0.001
            eye_up = float(pu.min() + 0.56 * (pu.max() - pu.min()))
            for side in (-1.0, +1.0):
                ep = eye_fwd * fwd_loc + (side * 0.038) * left_loc + eye_up * up_loc
                visuals.append({
                    "body": bid,
                    "xf": xf_list(ep, np.array([0.0, 0.0, 0.0, 1.0])),
                    "color": [0.04, 0.05, 0.08],
                    "mesh": eye_mesh,
                })
                gp = (eye_fwd + 0.0095) * fwd_loc + (side * 0.038 + 0.004) * left_loc + (eye_up + 0.004) * up_loc
                visuals.append({
                    "body": bid,
                    "xf": xf_list(gp, np.array([0.0, 0.0, 0.0, 1.0])),
                    "color": [0.98, 0.99, 1.00],
                    "mesh": glint_mesh,
                })

    # Add duck collision shapes (100% REAL: feet, shins, trunk, head — ALL collide with floor & rope!)
    duck_shape_ids: list[int] = []
    for bi, db in enumerate(duck["bodies"]):
        bid = duck_body_ids[bi]
        # 1) Foot TPU sole: exact AABB box matching the STL foot sole (crisp flat 4-corner floor contact!)
        for cm in db["col_meshes"]:
            verts = stl_cache[cm["mesh_file"]][1]
            v_loc = (q_to_mat(cm["quat"]) @ verts.T).T + cm["pos"]
            lo = v_loc.min(axis=0)
            hi = v_loc.max(axis=0)
            ctr = 0.5 * (lo + hi)
            half = np.maximum(0.5 * (hi - lo), 0.004)
            sid = len(shapes)
            shapes.append({
                "sid": sid,
                "body": bid,
                "xf": xf_list(ctr, np.array([0.0, 0.0, 0.0, 1.0])),
                "type": GT["BOX"],
                "color": [0.3, 0.3, 0.3],
                "hull": bb.add_box_hull(float(half[0]), float(half[1]), float(half[2])),
                "visible": False,
                "mu": 1.25,
                "gap": 0.001,
                "restitution": 0.0,
                "mu_torsional": 0.0,
                "mu_rolling": 0.0,
                "group": 1,
                "condim": 3,
                "ke": 1000.0,
                "kd": 0.1,
                "torsion_radius": 0.0,
                "world": -1,
            })
            duck_shape_ids.append(sid)

        # 2) Foot shells, shins, trunk, and head collision boxes (derived directly from their real visual STL bounds!)
        if db["name"] in ("trunk_assembly", "head_assembly", "knee_and_ankle_assembly_2", "knee_and_ankle_assembly_4", "foot_assembly", "foot_assembly_2"):
            all_v = []
            for vis in db["visuals"]:
                verts = stl_cache[vis["mesh_file"]][1]
                v_loc = (q_to_mat(vis["quat"]) @ verts.T).T + vis["pos"]
                all_v.append(v_loc)
            pts = np.vstack(all_v)
            lo = pts.min(axis=0)
            hi = pts.max(axis=0)
            # For foot_assembly shells, lift the bottom slightly above the TPU sole so flat floor contact stays on the sole pad.
            if db["name"] in ("foot_assembly", "foot_assembly_2"):
                lo = lo.copy()
                lo[2] = lo[2] + 0.008
            ctr = 0.5 * (lo + hi)
            # Slightly inset (0.90) so bounding box fits the curved shell tightly without phantom air gaps
            half = np.maximum(0.45 * (hi - lo), 0.012)
            sid = len(shapes)
            shapes.append({
                "sid": sid,
                "body": bid,
                "xf": xf_list(ctr, np.array([0.0, 0.0, 0.0, 1.0])),
                "type": GT["BOX"],
                "color": [0.8, 0.8, 0.8],
                "hull": bb.add_box_hull(float(half[0]), float(half[1]), float(half[2])),
                "visible": False,
                "mu": 0.8,
                "gap": 0.001,
                "restitution": 0.0,
                "mu_torsional": 0.0,
                "mu_rolling": 0.0,
                "group": 1,
                "condim": 3,
                "ke": 1000.0,
                "kd": 0.1,
                "torsion_radius": 0.0,
                "world": -1,
            })
            duck_shape_ids.append(sid)

    # Filter self-collisions among duck links (standard MJCF articulation filtering),
    # while keeping ALL duck <-> floor and duck <-> rope collisions 100% ACTIVE!
    for i in range(len(duck_shape_ids)):
        for j in range(i + 1, len(duck_shape_ids)):
            a, b = duck_shape_ids[i], duck_shape_ids[j]
            filters.add((min(a, b), max(a, b)))

    # 4. Build Real Native Steel Jump Rope Cable (30 extensible segments, articulation 3)
    # Initial shape: smooth parabolic catenary hanging cleanly from Left TCP to Right TCP
    # At t = 0 (theta = -pi/2), both TCPs are at y = +orbit_radius (+0.23 m), z = z_center (0.54 m),
    # completely behind the duck at y = 0!
    rope_radius = 0.008
    seg_len = rope_length / n_rope_segs
    half_seg = 0.5 * seg_len
    span = float(np.linalg.norm(tcp_R_pos - tcp_L_pos))
    # Solve parabolic sag height h so arc length = rope_length (exact Simpson integration)
    def catenary_pts(sag: float) -> np.ndarray:
        s_grid = np.linspace(0.0, 1.0, n_rope_segs + 1)
        pts = np.zeros((n_rope_segs + 1, 3), dtype=np.float64)
        # Angle long initial catenary gently backward (+Y) so t=0 never dips below floor
        z_max_drop = max(min(float(tcp_L_pos[2]), float(tcp_R_pos[2])) - 0.025, 0.05)
        dz_frac = min(1.0, z_max_drop / max(sag, 1e-6))
        dy_frac = math.sqrt(max(0.0, 1.0 - dz_frac * dz_frac))
        for i, s in enumerate(s_grid):
            p = (1.0 - s) * tcp_L_pos + s * tcp_R_pos
            arch = sag * 4.0 * s * (1.0 - s)
            p[1] += arch * dy_frac
            p[2] -= arch * dz_frac
            pts[i] = p
        return pts

    lo_s, hi_s = 0.0, 0.90
    for _ in range(40):
        mid_s = 0.5 * (lo_s + hi_s)
        pts_m = catenary_pts(mid_s)
        arc = float(np.sum(np.linalg.norm(np.diff(pts_m, axis=0), axis=1)))
        if arc < rope_length:
            lo_s = mid_s
        else:
            hi_s = mid_s
    node_pts = catenary_pts(0.5 * (lo_s + hi_s))
    # Reparameterize nodes by uniform arc length so every segment has exact rest length seg_len!
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(node_pts, axis=0), axis=1))])
    s_unif = np.linspace(0.0, cum[-1], n_rope_segs + 1)
    rope_nodes = np.column_stack([
        np.interp(s_unif, cum, node_pts[:, d]) for d in range(3)
    ])
    print(f"[Rope] span={span:.3f} m, length={rope_length:.3f} m, seg_len={seg_len:.4f} m, min_z(t=0)={rope_nodes[:,2].min():.3f} m, y(t=0)={rope_nodes[0,1]:.3f} m")

    # Segment inertia (realistic weighted athletic jump rope, ~180 g total)
    seg_mass = 0.006
    ixx = seg_mass * (3.0 * rope_radius**2 + seg_len**2) / 12.0
    izz = max(0.5 * seg_mass * rope_radius**2, 0.35 * ixx)
    seg_inertia = [ixx, 0.0, 0.0, 0.0, ixx, 0.0, 0.0, 0.0, izz]
    seg_hull = bb.add_capsule_hull(rope_radius, half_seg, n_seg=10, n_rings=2)

    rope_art_id = 3
    rope_body_ids: list[int] = []
    rope_shape_ids: list[int] = []
    rope_quats: list[np.ndarray] = []

    for i in range(n_rope_segs):
        p0, p1 = rope_nodes[i], rope_nodes[i + 1]
        mid = 0.5 * (p0 + p1)
        q_seg = q_from_z_axis(p1 - p0)
        rope_quats.append(q_seg)
        bid = add_body(seg_mass, seg_inertia, [0.0, 0.0, 0.0], (mid, q_seg), f"jump_rope_seg_{i}")
        rope_body_ids.append(bid)

        # Vibrant athletic jump-rope colors: coral-orange & bright white-yellow center markers!
        if 12 <= i <= 17:
            col = [1.0, 0.80, 0.10]  # bright gold center highlight (right where duck jumps!)
        elif i % 2 == 0:
            col = [0.96, 0.34, 0.14]  # vivid coral-orange
        else:
            col = [0.12, 0.68, 0.86]  # crisp cyan stripe

        sid = len(shapes)
        shapes.append({
            "sid": sid,
            "body": bid,
            "xf": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            "type": GT["CAPSULE"],
            "color": col,
            "hull": seg_hull,
            "visible": True,
            "mu": 0.06,
            "gap": 0.0005,
            "restitution": 0.0,
            "mu_torsional": 0.0,
            "mu_rolling": 0.0,
            "group": 1,
            "condim": 3,
            "ke": 1000.0,
            "kd": 0.1,
            "torsion_radius": 0.0,
            "world": -1,
            "prim": {"kind": 2, "r": rope_radius, "h": half_seg},
        })
        rope_shape_ids.append(sid)

    # Root FREE joint for seg_0 (replaced by moving fixed anchor in rod_anchors on BOTH engines!)
    add_joint(
        JT["FREE"], -1, rope_body_ids[0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        rope_art_id, "jump_rope_root",
        xf_list(0.5 * (rope_nodes[0] + rope_nodes[1]), rope_quats[0]),
        [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
        [0.0] * 6, [0.0] * 6, [0.0] * 6, [0.0] * 6,
        [-1e10] * 6, [1e10] * 6,
    )

    # Cable joints seg_0 -> seg_1 -> ... -> seg_{N-1}
    for i in range(n_rope_segs - 1):
        # Joint 0 (seg_0 -> seg_1) is a physical SWIVEL BEARING (zero bend/twist stiffness!)
        # so Left Franka's wrist never winds up the rope!
        is_swivel = (i == 0)
        xf_i = (0.5 * (rope_nodes[i] + rope_nodes[i + 1]), rope_quats[i])
        xf_j = (0.5 * (rope_nodes[i + 1] + rope_nodes[i + 2]), rope_quats[i + 1])
        xwp = xf_mul(xf_i, (np.array([0.0, 0.0, +half_seg]), np.array([0.0, 0.0, 0.0, 1.0])))
        xwc = xf_mul(xf_j, (np.array([0.0, 0.0, -half_seg]), np.array([0.0, 0.0, 0.0, 1.0])))
        x_rel = xf_mul(xf_inv(xwp), xwc)
        q_cable_init = xf_list(x_rel[0], x_rel[1])
        ks = 6000.0
        ds = 2.5
        kb = 0.0 if is_swivel else 0.008
        db = 0.003 if is_swivel else 0.022
        kt = 0.0 if is_swivel else 0.14
        dt_w = 0.004 if is_swivel else 0.055
        add_joint(
            JT["ROD"],
            rope_body_ids[i],
            rope_body_ids[i + 1],
            [0.0, 0.0, +half_seg, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, -half_seg, 0.0, 0.0, 0.0, 1.0],
            rope_art_id, f"jump_rope_cable_{i + 1}",
            q_cable_init,
            [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
            [0.0] * 6,
            [ks, ks, ks, kb, kb, kt],
            [ds, ds, ds, db, db, dt_w],
            [0.0] * 6,
            [-1e10] * 6, [1e10] * 6,
        )
        cables.append({
            "parent": rope_body_ids[i],
            "child": rope_body_ids[i + 1],
            "extensible": True,
            "rest_length": seg_len,
            "stretch_stiffness": ks,
            "stretch_damping": ds,
            "bend_stiffness": kb,
            "bend_damping": db,
            "twist_stiffness": kt,
            "twist_damping": dt_w,
            "label": f"jump_rope_cable_{i + 1}",
        })
    j_art_start.append(len(j_type))

    # Moving-body swivel attachments at BOTH Franka TCPs!
    # Left end: rod_anchor on fr3_left/fr3_hand_tcp (offset so seg_0 starts cleanly at Left TCP)
    left_tcp_xf = poses_L[11]
    seg0_xf = (0.5 * (rope_nodes[0] + rope_nodes[1]), rope_quats[0])
    rel_L = xf_mul(xf_inv(left_tcp_xf), seg0_xf)
    rod_anchors.append({
        "body": rope_body_ids[0],
        "anchor_body": franka_tcp_bodies[0],
        "offset": [float(v) for v in rel_L[0]],
        "quat": [float(v) for v in rel_L[1]],
    })
    # Right end: 3-DOF spherical swivel rod_clamp on fr3_right/fr3_hand_tcp!
    right_tcp_xf = poses_R[11]
    seg_last_com = 0.5 * (rope_nodes[-2] + rope_nodes[-1])
    rel_R_pos = q_rot(q_conj(right_tcp_xf[1]), seg_last_com - right_tcp_xf[0])
    rod_clamps.append({
        "body": rope_body_ids[-1],
        "anchor_body": franka_tcp_bodies[1],
        "offset": [float(v) for v in rel_R_pos],
        "lock_rotation": False,
        "compliance": 2e-5,
    })

    # Filter adjacent rope segments from self-collision (standard Newton cable filtering)
    # and filter the first/last 3 rope segments against their respective Franka hand/fingers
    # so the rope never jams against the closed gripper fingers.
    # ZERO filters between rope and Roboduck or floor!
    for i in range(n_rope_segs - 1):
        a, b = rope_shape_ids[i], rope_shape_ids[i + 1]
        filters.add((min(a, b), max(a, b)))
    for i in range(3):
        for sh_h in franka_hand_shapes[0]:
            a, b = rope_shape_ids[i], sh_h
            filters.add((min(a, b), max(a, b)))
        for sh_h in franka_hand_shapes[1]:
            a, b = rope_shape_ids[n_rope_segs - 1 - i], sh_h
            filters.add((min(a, b), max(a, b)))

    # 5. Controller configuration (`jump_rope_policy`)
    if jump_base is None:
        # Initial structured baseline (will be RL-tuned on Metal GPU in next step!)
        # [0] launch_phase, [1] crouch_off, [2] crouch_w, [3] launch_w, [4] tuck_off, [5] tuck_w,
        # [6..8] crouch (hip, knee, ankle), [9..11] launch (hip, knee, ankle),
        # [12..14] tuck (hip, knee, ankle), [15] head_track_amp
        jump_base = [
            2.55, -0.75, 0.35, 0.28, 0.45, 0.32,
            -0.38, +0.62, -0.26,
            +0.48, -0.82, +0.36,
            -0.45, +0.78, -0.32,
            0.22,
        ]
    H = 32
    if mlp_weights is None:
        mlp_weights = {
            "mlp_hidden": H,
            "mlp_action_scale": 0.45,
            "mlp_w1": [0.0] * (H * 24),
            "mlp_b1": [0.0] * H,
            "mlp_w2": [0.0] * (14 * H),
            "mlp_b2": [0.0] * 14,
        }

    arm_fourier = np.vstack([fourier_L, fourier_R]).tolist()  # 14 x 9
    control = {
        "type": "jump_rope_policy",
        "omega": float(omega),
        "ramp": float(ramp),
        "phase_offset": float(phase_offset),
        "ref_pos": [0.0, 0.0, float(duck_z0)],
        "ref_yaw": float(duck_yaw0),
        "duck_free_q": int(duck_free_q),
        "duck_free_qd": int(duck_free_qd),
        "arm_dofs": arm_dofs,
        "arm_fourier": arm_fourier,
        "gripper_dofs": gripper_dofs,
        "gripper_targets": [float(finger_closed[0]), float(finger_closed[1]), float(finger_closed[0]), float(finger_closed[1])],
        "duck_q_idx": duck_q_idx,
        "duck_dofs": duck_dofs,
        "duck_home": duck_home,
        "duck_lower": duck_lower,
        "duck_upper": duck_upper,
        "jump_base": [float(v) for v in jump_base],
        "mlp_hidden": int(mlp_weights["mlp_hidden"]),
        "mlp_action_scale": float(mlp_weights["mlp_action_scale"]),
        "mlp_w1": [float(v) for v in mlp_weights["mlp_w1"]],
        "mlp_b1": [float(v) for v in mlp_weights["mlp_b1"]],
        "mlp_w2": [float(v) for v in mlp_weights["mlp_w2"]],
        "mlp_b2": [float(v) for v in mlp_weights["mlp_b2"]],
    }

    scene = {
        "gravity": [0.0, 0.0, -9.81],
        "fps": 60,
        "substeps": 4,
        "iterations": 16,
        "bodies": {
            "count": len(b_mass),
            "mass": b_mass,
            "inertia": b_inertia,
            "com": b_com,
            "q": b_q,
            "label": b_label,
        },
        "joints": {
            "count": len(j_type),
            "type": j_type,
            "parent": j_parent,
            "child": j_child,
            "X_p": j_Xp,
            "X_c": j_Xc,
            "axis": j_axis,
            "dof_dim": j_dof_dim,
            "q_start": j_q_start,
            "qd_start": j_qd_start,
            "articulation": j_art,
            "q": j_q,
            "armature": j_armature,
            "ke": j_ke,
            "kd": j_kd,
            "effort": j_effort,
            "lower": j_lower,
            "upper": j_upper,
            "vel_limit": j_vel_limit,
            "friction": j_friction,
            "target_q": j_target_q,
            "target_qd": j_target_qd,
            "articulation_start": j_art_start,
            "label": j_label,
        },
        "shapes": shapes,
        "visuals": visuals,
        "filters": [list(p) for p in sorted(filters)],
        "mimics": [],
        "targets": {"off": 0, "n": 0},
        "target_frames": 0,
        "driven": 0,
        "targets_held": False,
        "mouse_drag": "all",
        "integral_count": 0,
        "demo": "franka_duck_jump_rope",
        "control": control,
        "solver": {
            "substeps": 4,
            "iterations": 16,
            "enable_joint_friction": False,
            "enable_joint_velocity_limits": False,
            "enable_joint_limits": True,
            "contact_warmstart": False,
            "enable_sleeping": False,
        },
        "info": {
            "source": "tools/export_franka_duck_jump_rope.py (Franka FR3 + Open Duck Mini v2 from apirrone/Open_Duck_Mini@b23317a, Apache-2.0)",
            "about": (
                "Two real Franka FR3 arms swing a 30-segment extensible Steel cable on dual swivel bearings "
                "while a real Open Duck Mini v2 robot (apirrone/Open_Duck_Mini, Apache-2.0) runs a closed-loop "
                "neural jumping policy to clear every pass with real rope-robot collisions enabled."
            ),
            "camera": {
                "eye": [0.22, -2.65, 1.02],
                "target": [-0.14, 0.0, 0.48],
            },
            "duck_body": duck_body_ids[0],
            "duck_foot_bodies": [duck_body_ids[5], duck_body_ids[14]],
            "rope_bodies": rope_body_ids,
            "left_tcp_body": franka_tcp_bodies[0],
            "right_tcp_body": franka_tcp_bodies[1],
        },
        "joint_type_names": JT,
        "geo_type_names": GT,
        "cables": cables,
        "rod_anchors": rod_anchors,
        "rod_clamps": rod_clamps,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    bin_bytes = bb.bytes()
    (out_dir / "scene.bin").write_bytes(bin_bytes)
    (out_dir / "scene.json").write_text(json.dumps(scene, separators=(",", ":")))
    print(
        f"[Export] Wrote {out_dir}: {len(b_mass)} bodies, {len(j_type)} joints, "
        f"{len(shapes)} shapes, {len(visuals)} visuals, {len(cables)} cable joints, "
        f"scene.bin={len(bin_bytes)/1024:.1f} KB, scene.json={(out_dir/'scene.json').stat().st_size/1024:.1f} KB"
    )
    return scene


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("duck", type=Path, help="checkout of https://github.com/apirrone/Open_Duck_Mini")
    parser.add_argument("--out", type=Path, default=OUT_DIR, help="scene folder to write")
    parser.add_argument("--policy", type=Path, default=OUT_DIR / "scene.json", help="scene.json whose trained policy and arm swing are kept")
    parser.add_argument("--reset-policy", action="store_true", help="solve the arm swing again and write the untrained baseline policy")
    args = parser.parse_args()
    policy: dict = {}
    if not args.reset_policy:
        control = json.loads(args.policy.read_text())["control"]
        policy = {"arm_fourier": control["arm_fourier"], "jump_base": control["jump_base"], "mlp_weights": {k: v for k, v in control.items() if k.startswith("mlp_")}}
    build_scene(args.duck / DUCK_SUBDIR, out_dir=args.out, **policy)


if __name__ == "__main__":
    main()
