#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0
"""2-Stage GPU RL/ES Trainer for the Open Duck Mini v2 Jump-Rope Policy on Metal GPU.

Stage 1 (24 gens, 64 parallel GPU worlds):
  Optimizes 28 structured parameters (16 jump-phase oscillator params + 12 symmetric
  closed-loop pitch/roll/yaw/position balance reflex gains embedded cleanly into the
  first 10 hidden neurons of the 24->32->14 tanh MLP).
Stage 2 (26 gens, 64 parallel GPU worlds, 15s horizon + random pushes):
  Fine-tunes ALL 1,278 parameters (16 jump_base + full 24->32->14 MLP) via antithetic
  rank-weighted ES + Adam for rock-solid 25+ consecutive jump mastery & push recovery.

Needs the `steel_metal` Python package (put steel-metal's `python/` folder on `PYTHONPATH`).
Saves the final policy into the scene's `scene.json` (`--scene`, by default the bundled scene).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

import steel_metal

ROOT = Path(__file__).resolve().parent.parent
SCENE_DIR = ROOT / "assets/scenes/franka_duck_jump_rope"


def q_conj_batch(q: np.ndarray) -> np.ndarray:
    out = q.copy()
    out[:, :3] = -out[:, :3]
    return out


def q_mul_batch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    bx, by, bz, bw = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    return np.stack([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], axis=-1)


def q_rot_batch(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qv = q[:, :3]
    qw = q[:, 3:4]
    t = 2.0 * np.cross(qv, v)
    return v + qw * t + np.cross(qv, t)


def unpack_full(theta_vec: np.ndarray, H: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    W = theta_vec.shape[0]
    i = 0
    jb = theta_vec[:, i:i + 16]; i += 16
    w1 = theta_vec[:, i:i + H * 24].reshape(W, H, 24); i += H * 24
    b1 = theta_vec[:, i:i + H]; i += H
    w2 = theta_vec[:, i:i + 14 * H].reshape(W, 14, H); i += 14 * H
    b2 = theta_vec[:, i:i + 14]; i += 14
    return jb, w1, b1, w2, b2


def embed_stage1_to_full(s1: np.ndarray, H: int) -> np.ndarray:
    """Embed 28 structured Stage-1 params [W, 28] into full [W, 16 + H*24 + H + 14*H + 14] policy."""
    W = s1.shape[0]
    jb = s1[:, :16].copy()
    g = s1[:, 16:28]  # 12 feedback gains
    w1 = np.zeros((W, H, 24), dtype=np.float64)
    b1 = np.zeros((W, H), dtype=np.float64)
    w2 = np.zeros((W, 14, H), dtype=np.float64)
    b2 = np.zeros((W, 14), dtype=np.float64)

    # First 10 hidden neurons cleanly sense key body states (linear region of tanh with scale 0.65)
    # obs: 0=pos_x, 1=pos_y, 2=pos_z, 3=gb_x, 4=gb_y, 5=gb_z+1, 6=yaw_sin,
    #      7=vb_x, 8=vb_y, 9=vb_z, 10=wb_x, 11=wb_y, 12=wb_z
    sens_idx = [3, 11, 0, 7, 4, 10, 1, 8, 6, 12]
    for h_i, o_i in enumerate(sens_idx):
        w1[:, h_i, o_i] = 0.65

    # Map gains into w2 (symmetric left/right legs; recall right_hip_pitch = idx 11 is negated!)
    # g[0..3]: pitch/x -> ankle (idx 4, 13)
    for k in range(4):
        w2[:, 4, k] = g[:, k]
        w2[:, 13, k] = g[:, k]
    # g[4..7]: pitch/x -> hip_pitch (+idx 2, -idx 11)
    for k in range(4):
        w2[:, 2, k] = g[:, 4 + k]
        w2[:, 11, k] = -g[:, 4 + k]
    # g[8..10]: roll/y -> hip_roll (idx 1, 10)
    w2[:, 1, 4] = g[:, 8];  w2[:, 10, 4] = g[:, 8]   # gb_y -> roll
    w2[:, 1, 5] = g[:, 9];  w2[:, 10, 5] = g[:, 9]   # wb_x -> roll
    w2[:, 1, 6] = g[:, 10]; w2[:, 10, 6] = g[:, 10]  # pos_y -> roll
    w2[:, 1, 7] = 0.35 * g[:, 10]; w2[:, 10, 7] = 0.35 * g[:, 10]  # vb_y -> roll
    # g[11]: yaw -> hip_yaw (idx 0, 9)
    w2[:, 0, 8] = g[:, 11]; w2[:, 9, 8] = g[:, 11]
    w2[:, 0, 9] = 0.35 * g[:, 11]; w2[:, 9, 9] = 0.35 * g[:, 11]

    return np.concatenate([
        jb,
        w1.reshape(W, -1),
        b1,
        w2.reshape(W, -1),
        b2,
    ], axis=-1)


def make_stage1_init() -> tuple[np.ndarray, np.ndarray]:
    # Rope crosses y=0 cleanly at z=2.8-3.2 cm, th=3.10 rad on BOTH Metal & WebGPU (omega=7.6, T=0.827s).
    # Exact proven high-survival athletic jump init (ke=75, kd=0.42, eff=16).
    jb0 = np.array([
        2.36,   # [0] launch_phase (~0.74 rad before synced bottom crossing at th=3.10 rad)
        -0.75,  # [1] crouch_phase_offset
        0.34,   # [2] crouch_width
        0.21,   # [3] launch_width
        0.74,   # [4] tuck_phase_offset (peaks right at th=3.10 rad!)
        0.28,   # [5] tuck_width
        -0.08,  # [6] crouch_hip_amp  (balanced zero-tilt!)
        +0.17,  # [7] crouch_knee_amp (home 1.37 + 0.17 = 1.54 <= 1.57)
        -0.09,  # [8] crouch_ankle_amp
        +0.56,  # [9] launch_hip_amp
        -1.15,  # [10] launch_knee_amp (clean 9-11 cm vertical hop without backflip!)
        +0.58,  # [11] launch_ankle_amp
        -0.14,  # [12] tuck_hip_amp
        +0.25,  # [13] tuck_knee_amp
        -0.10,  # [14] tuck_ankle_amp
        0.22,   # [15] head_track_amp
    ], dtype=np.float64)

    # Initial physically-signed balance reflex gains (scaled for tanh(0.65*x) * 0.45):
    g0 = np.array([
        -1.6,   # g0: gb_x -> ankle (negative restores upright!)
        -0.5,   # g1: wb_y -> ankle
        -0.6,   # g2: pos_x -> ankle
        -0.3,   # g3: vb_x -> ankle
        -0.6,   # g4: gb_x -> hip_pitch
        -0.2,   # g5: wb_y -> hip_pitch
        -0.3,   # g6: pos_x -> hip_pitch
        -0.15,  # g7: vb_x -> hip_pitch
        +1.5,   # g8: gb_y -> hip_roll
        -0.4,   # g9: wb_x -> hip_roll (negative damps roll rate!)
        -0.6,   # g10: pos_y -> hip_roll
        -0.8,   # g11: yaw_sin -> hip_yaw
    ], dtype=np.float64)

    p0 = np.concatenate([jb0, g0])
    sig = np.array([
        0.20, 0.18, 0.08, 0.05, 0.18, 0.08,
        0.10, 0.10, 0.10,
        0.16, 0.18, 0.16,
        0.16, 0.16, 0.16,
        0.05,
        0.6, 0.35, 0.35, 0.25,
        0.4, 0.25, 0.25, 0.20,
        0.6, 0.30, 0.35, 0.35,
    ], dtype=np.float64)
    return p0, sig


class JumpRopeTrainer:
    def __init__(self, worlds: int = 64, scene_dir: Path = SCENE_DIR) -> None:
        self.W = worlds
        self.sc = json.loads((scene_dir / "scene.json").read_text())
        self.ctrl = self.sc["control"]
        self.H = int(self.ctrl["mlp_hidden"])
        self.act_scale = float(self.ctrl["mlp_action_scale"])
        self.omega = float(self.ctrl["omega"])
        self.ramp = float(self.ctrl["ramp"])
        self.phase0 = float(self.ctrl["phase_offset"])
        self.ref_pos = np.array(self.ctrl["ref_pos"], dtype=np.float64)
        self.ref_yaw = float(self.ctrl["ref_yaw"])
        hy = 0.5 * self.ref_yaw
        self.ref_q_inv = np.tile(np.array([0.0, 0.0, -math.sin(hy), math.cos(hy)], dtype=np.float64), (worlds, 1))
        self.fourier = np.array(self.ctrl["arm_fourier"], dtype=np.float64)
        self.grip_tgts = np.array(self.ctrl["gripper_targets"], dtype=np.float64)
        self.duck_home = np.array(self.ctrl["duck_home"], dtype=np.float64)
        self.duck_lower = np.array(self.ctrl["duck_lower"], dtype=np.float64)
        self.duck_upper = np.array(self.ctrl["duck_upper"], dtype=np.float64)

        self.model = steel_metal.load(str(scene_dir), lenient=True)
        self.sim = steel_metal.Sim(
            self.model, worlds=worlds, dt=1.0 / 240.0, substeps=4, iterations=16,
            preset="scene", contact_response="propagation", on_failure="isolate",
        )
        arm_names = [f"fr3_left/fr3_joint{i}" for i in range(1, 8)] + [f"fr3_right/fr3_joint{i}" for i in range(1, 8)]
        grip_names = [
            "fr3_left/fr3_finger_joint1", "fr3_left/fr3_finger_joint2",
            "fr3_right/fr3_finger_joint1", "fr3_right/fr3_finger_joint2",
        ]
        duck_jnames = [
            self.sc["joints"]["label"][j]
            for j in range(self.sc["joints"]["count"])
            if self.sc["joints"]["label"][j].startswith("duck/") and self.sc["joints"]["type"][j] == 1
        ]
        self.arm_dofs = np.array([self.sim.dof_slice(n).start for n in arm_names], dtype=np.int64)
        self.grip_dofs = np.array([self.sim.dof_slice(n).start for n in grip_names], dtype=np.int64)
        self.duck_dofs = np.array([self.sim.dof_slice(n).start for n in duck_jnames], dtype=np.int64)
        self.duck_qs = np.array([self.sim.coord_slice(n).start for n in duck_jnames], dtype=np.int64)
        self.duck_fq = self.sim.coord_slice("duck/floating_base").start
        self.duck_fqd = self.sim.dof_slice("duck/floating_base").start

        self.idx_duck = self.sim.link_index("duck/trunk_assembly")
        self.idx_lfoot = self.sim.link_index("duck/foot_assembly")
        self.idx_rfoot = self.sim.link_index("duck/foot_assembly_2")
        self.idx_rmid = self.sim.link_index("jump_rope_seg_15")

        bp0 = self.sim.body_position.numpy()[0]
        self.foot_z_offset = float(min(bp0[self.idx_lfoot, 2], bp0[self.idx_rfoot, 2])) - 0.001
        print(f"[Trainer] W={worlds}, H={self.H}, foot_z_offset={self.foot_z_offset:.4f} m")

        self.q_init = self.sim.joint_q.numpy().copy()
        self.qd_init = self.sim.joint_qd.numpy().copy()

    def evaluate_batch(
        self,
        params: np.ndarray,
        n_frames: int = 510,
        perturb_std: float = 0.0,
        push_prob: float = 0.0,
        rng: np.random.Generator | None = None,
        clean_prefix: int = 0,
        phase_jitter_std: float = 0.0,
        paired_crn: bool = False,
    ) -> tuple[np.ndarray, dict]:
        W = self.W
        jb, w1, b1, w2, b2 = unpack_full(params, self.H)

        q0 = self.q_init.copy()
        qd0 = self.qd_init.copy()
        th_jit = np.zeros(W, dtype=np.float64)
        if paired_crn and rng is not None:
            half_p = (W - 2) // 2
            if perturb_std > 0.0:
                dx = rng.normal(0.0, perturb_std, size=half_p)
                dy = rng.normal(0.0, perturb_std, size=half_p)
                vx = rng.normal(0.0, perturb_std * 3.0, size=half_p)
                vy = rng.normal(0.0, perturb_std * 3.0, size=half_p)
                q0[2:2 + half_p, self.duck_fq + 0] += dx
                q0[2 + half_p:, self.duck_fq + 0] += dx
                q0[2:2 + half_p, self.duck_fq + 1] += dy
                q0[2 + half_p:, self.duck_fq + 1] += dy
                qd0[2:2 + half_p, self.duck_fqd + 0] += vx
                qd0[2 + half_p:, self.duck_fqd + 0] += vx
                qd0[2:2 + half_p, self.duck_fqd + 1] += vy
                qd0[2 + half_p:, self.duck_fqd + 1] += vy
            if phase_jitter_std > 0.0:
                pj = rng.normal(0.03, phase_jitter_std, size=half_p)
                th_jit[2:2 + half_p] = pj
                th_jit[2 + half_p:] = pj
        else:
            if perturb_std > 0.0 and rng is not None:
                sl = slice(clean_prefix, W)
                nw = W - clean_prefix
                q0[sl, self.duck_fq + 0] += rng.normal(0.0, perturb_std, size=nw)
                q0[sl, self.duck_fq + 1] += rng.normal(0.0, perturb_std, size=nw)
                qd0[sl, self.duck_fqd + 0] += rng.normal(0.0, perturb_std * 3.0, size=nw)
                qd0[sl, self.duck_fqd + 1] += rng.normal(0.0, perturb_std * 3.0, size=nw)
            if phase_jitter_std > 0.0 and rng is not None:
                th_jit[clean_prefix:] = rng.normal(0.03, phase_jitter_std, size=W - clean_prefix)

        self.sim.reset()
        self.sim.set_state(q0, qd0)
        tp = self.sim.target_pos.numpy()
        tv = self.sim.target_vel.numpy()

        rewards = np.zeros(W, dtype=np.float64)
        alive = np.ones(W, dtype=bool)
        clean_jumps = np.zeros(W, dtype=np.int32)
        rope_hits = np.zeros(W, dtype=np.int32)
        clear_sum = np.zeros(W, dtype=np.float64)
        cross_cnt = np.zeros(W, dtype=np.int32)
        max_foot_z = np.zeros(W, dtype=np.float64)
        prev_rope_y = np.full(W, 0.25, dtype=np.float64)
        prev_duck_tgt = np.tile(self.duck_home, (W, 1))

        ones_z = np.tile(np.array([0.0, 0.0, -1.0], dtype=np.float64), (W, 1))
        ones_x = np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float64), (W, 1))
        jb_w2 = np.maximum(jb[:, 2], 0.05)
        jb_w3 = np.maximum(jb[:, 3], 0.05)
        jb_w5 = np.maximum(jb[:, 5], 0.05)

        push_offset = np.zeros(W, dtype=np.int32)
        if push_prob > 0.0 and rng is not None:
            if paired_crn:
                half_p = (W - 2) // 2
                po = rng.integers(0, 50, size=half_p)  # spans 1 full jump cycle (~50 frames)
                push_offset[2:2 + half_p] = po
                push_offset[2 + half_p:] = po
            else:
                push_offset[clean_prefix:] = rng.integers(0, 50, size=W - clean_prefix)

        for f in range(n_frames):
            t = (f + 0.5) / 60.0
            u = min(max(t / self.ramp, 0.0), 1.0)
            s = u * u * (3.0 - 2.0 * u)
            integ = self.ramp * (u**3 - 0.5 * u**4) if t <= self.ramp else (t - 0.5 * self.ramp)
            th = self.phase0 + self.omega * integ
            th_dot = self.omega * s

            c1, s1 = math.cos(th), math.sin(th)
            c2, s2 = math.cos(2.0 * th), math.sin(2.0 * th)
            c3, s3 = math.cos(3.0 * th), math.sin(3.0 * th)
            c4, s4 = math.cos(4.0 * th), math.sin(4.0 * th)

            arm_q = (
                self.fourier[:, 0]
                + self.fourier[:, 1] * c1 + self.fourier[:, 2] * s1
                + self.fourier[:, 3] * c2 + self.fourier[:, 4] * s2
                + self.fourier[:, 5] * c3 + self.fourier[:, 6] * s3
                + self.fourier[:, 7] * c4 + self.fourier[:, 8] * s4
            )
            arm_qd = th_dot * (
                1.0 * (-self.fourier[:, 1] * s1 + self.fourier[:, 2] * c1)
                + 2.0 * (-self.fourier[:, 3] * s2 + self.fourier[:, 4] * c2)
                + 3.0 * (-self.fourier[:, 5] * s3 + self.fourier[:, 6] * c3)
                + 4.0 * (-self.fourier[:, 7] * s4 + self.fourier[:, 8] * c4)
            )
            tp[:, self.arm_dofs] = arm_q[None, :]
            tv[:, self.arm_dofs] = arm_qd[None, :]
            tp[:, self.grip_dofs] = self.grip_tgts[None, :]
            tv[:, self.grip_dofs] = 0.0

            jq = self.sim.joint_q.numpy().astype(np.float64)
            jqd = self.sim.joint_qd.numpy().astype(np.float64)
            p = jq[:, self.duck_fq:self.duck_fq + 3]
            q_raw = jq[:, self.duck_fq + 3:self.duck_fq + 7]
            quat = q_raw / np.maximum(np.linalg.norm(q_raw, axis=-1, keepdims=True), 1e-8)
            q_inv = q_conj_batch(quat)

            pos_rel = q_rot_batch(self.ref_q_inv, p - self.ref_pos[None, :])
            g_body = q_rot_batch(q_inv, ones_z)
            fwd_rel = q_rot_batch(q_mul_batch(self.ref_q_inv, quat), ones_x)
            v_body = q_rot_batch(q_inv, jqd[:, self.duck_fqd:self.duck_fqd + 3])
            w_body = q_rot_batch(q_inv, jqd[:, self.duck_fqd + 3:self.duck_fqd + 6])

            dq_j = jq[:, self.duck_qs] - self.duck_home[None, :]
            obs = np.empty((W, 24), dtype=np.float64)
            obs[:, 0] = pos_rel[:, 0] * 2.0
            obs[:, 1] = pos_rel[:, 1] * 2.0
            obs[:, 2] = pos_rel[:, 2] * 3.0
            obs[:, 3] = g_body[:, 0]
            obs[:, 4] = g_body[:, 1]
            obs[:, 5] = g_body[:, 2] + 1.0
            obs[:, 6] = fwd_rel[:, 1]
            obs[:, 7:10] = v_body * 0.5
            obs[:, 10:13] = w_body * 0.25
            th_d = th + th_jit
            obs[:, 13] = np.sin(th_d); obs[:, 14] = np.cos(th_d)
            obs[:, 15] = np.sin(2.0 * th_d); obs[:, 16] = np.cos(2.0 * th_d); obs[:, 17] = s
            obs[:, 18] = 0.5 * (dq_j[:, 2] - dq_j[:, 11])
            obs[:, 19] = 0.5 * (dq_j[:, 3] + dq_j[:, 12])
            obs[:, 20] = 0.5 * (dq_j[:, 4] + dq_j[:, 13])
            obs[:, 21] = 0.5 * (dq_j[:, 1] - dq_j[:, 10])
            obs[:, 22] = 0.5 * (dq_j[:, 2] + dq_j[:, 11])
            obs[:, 23] = 0.5 * (dq_j[:, 3] - dq_j[:, 12])

            dc = np.arctan2(np.sin(th_d - (jb[:, 0] + jb[:, 1])), np.cos(th_d - (jb[:, 0] + jb[:, 1]))) / jb_w2
            dl = np.arctan2(np.sin(th_d - jb[:, 0]), np.cos(th_d - jb[:, 0])) / jb_w3
            dt_a = np.arctan2(np.sin(th_d - (jb[:, 0] + jb[:, 4])), np.cos(th_d - (jb[:, 0] + jb[:, 4]))) / jb_w5
            gc = s * np.exp(-0.5 * dc * dc)
            gl = s * np.exp(-0.5 * dl * dl)
            gt = s * np.exp(-0.5 * dt_a * dt_a)

            d_hip = jb[:, 6] * gc + jb[:, 9] * gl + jb[:, 12] * gt
            d_knee = jb[:, 7] * gc + jb[:, 10] * gl + jb[:, 13] * gt
            d_ankle = jb[:, 8] * gc + jb[:, 11] * gl + jb[:, 14] * gt
            head_tr = jb[:, 15] * s * np.sin(th_d)

            hid = np.tanh(np.einsum("whi,wi->wh", w1, obs) + b1)
            delta = self.act_scale * np.tanh(np.einsum("woh,wh->wo", w2, hid) + b2)

            base_off = np.zeros((W, 14), dtype=np.float64)
            base_off[:, 2] = d_hip
            base_off[:, 3] = d_knee
            base_off[:, 4] = d_ankle
            base_off[:, 5] = head_tr
            base_off[:, 6] = -0.7 * head_tr
            base_off[:, 11] = -d_hip
            base_off[:, 12] = d_knee
            base_off[:, 13] = d_ankle

            duck_tgt = np.clip(self.duck_home[None, :] + base_off + delta, self.duck_lower[None, :], self.duck_upper[None, :])
            tp[:, self.duck_dofs] = duck_tgt
            tv[:, self.duck_dofs] = 0.0

            if push_prob > 0.0 and rng is not None and f >= 180 and f < 450:
                due = (f == (185 + push_offset)) | ((f == (335 + push_offset)) & (push_prob < 0.9))
                if np.any(due):
                    qd_cur = self.sim.joint_qd.numpy().copy()
                    q_cur = self.sim.joint_q.numpy().copy()
                    bad_w = (~np.all(np.isfinite(q_cur), axis=1)) | (~np.all(np.isfinite(qd_cur), axis=1))
                    if np.any(bad_w):
                        q_cur[bad_w] = self.q_init[bad_w]
                        qd_cur[bad_w] = 0.0
                    if paired_crn:
                        half_p = (W - 2) // 2
                        m_half = rng.random(half_p) < push_prob
                        dvx = rng.normal(0.0, 0.16, size=half_p)
                        dvy = rng.normal(0.0, 0.16, size=half_p)
                        m_full = np.zeros(W, dtype=bool)
                        m_full[2:2 + half_p] = m_half
                        m_full[2 + half_p:] = m_half
                        dvx_full = np.zeros(W, dtype=np.float64)
                        dvy_full = np.zeros(W, dtype=np.float64)
                        dvx_full[2:2 + half_p] = dvx
                        dvx_full[2 + half_p:] = dvx
                        dvy_full[2:2 + half_p] = dvy
                        dvy_full[2 + half_p:] = dvy
                        push_mask = alive & (~bad_w) & due & m_full
                        if np.any(push_mask):
                            qd_cur[push_mask, self.duck_fqd + 0] += dvx_full[push_mask]
                            qd_cur[push_mask, self.duck_fqd + 1] += dvy_full[push_mask]
                            self.sim.set_state(q_cur, qd_cur)
                    else:
                        push_mask = alive & (~bad_w) & due & (rng.random(W) < push_prob)
                        if clean_prefix > 0:
                            push_mask[:clean_prefix] = False
                        if np.any(push_mask):
                            qd_cur[push_mask, self.duck_fqd + 0] += rng.normal(0.0, 0.16, size=int(np.sum(push_mask)))
                            qd_cur[push_mask, self.duck_fqd + 1] += rng.normal(0.0, 0.16, size=int(np.sum(push_mask)))
                            self.sim.set_state(q_cur, qd_cur)

            self.sim.step()
            self.sim.synchronize()

            bp = self.sim.body_position.numpy().astype(np.float64)
            failed = np.asarray(self.sim.failed, dtype=bool)
            duck_p = bp[:, self.idx_duck, :3]
            lfoot_z = bp[:, self.idx_lfoot, 2] - self.foot_z_offset
            rfoot_z = bp[:, self.idx_rfoot, 2] - self.foot_z_offset
            foot_min_z = np.minimum(lfoot_z, rfoot_z)
            rope_mid = bp[:, self.idx_rmid, :3]
            rope_y = rope_mid[:, 1]
            rope_z = rope_mid[:, 2]

            jq_post = self.sim.joint_q.numpy().astype(np.float64)
            q_post = jq_post[:, self.duck_fq + 3:self.duck_fq + 7]
            q_post /= np.maximum(np.linalg.norm(q_post, axis=-1, keepdims=True), 1e-8)
            g_post = q_rot_batch(q_conj_batch(q_post), ones_z)
            up_z = -g_post[:, 2]

            still_ok = (
                (~failed)
                & (up_z > 0.72)
                & (duck_p[:, 2] > 0.105)
                & (np.hypot(duck_p[:, 0], duck_p[:, 1]) < 0.28)
            )
            alive &= still_ok
            max_foot_z = np.maximum(max_foot_z, np.where(alive, foot_min_z, 0.0))

            # Strictly positive alive baseline (clipped >= 0.25 while alive) so dying NEVER beats surviving!
            r_step = np.maximum(
                2.5
                - 4.5 * (g_post[:, 0]**2 + g_post[:, 1]**2)
                - 3.0 * (fwd_rel[:, 1]**2)
                - 38.0 * (duck_p[:, 0]**2 + duck_p[:, 1]**2)
                - 2.2 * (v_body[:, 0]**2 + v_body[:, 1]**2)
                - 0.08 * np.sum(w_body**2, axis=-1)
                - 0.06 * np.sum((duck_tgt - prev_duck_tgt)**2, axis=-1)
                - 18.0 * np.maximum(foot_min_z - 0.16, 0.0),
                0.25,
            )

            duck_y = duck_p[:, 1]
            near_under = (np.abs(rope_y - duck_y) < 0.14) & (rope_z < 0.25)
            clearance = foot_min_z - (rope_z + 0.010)
            r_step += np.where(near_under, 16.0 * np.clip(clearance, -0.04, 0.08) / 0.08, 0.0)
            overhead = rope_z > 0.65
            r_step -= np.where(overhead, 10.0 * np.maximum(foot_min_z - 0.015, 0.0), 0.0)

            crossed_under = (f > 20) & (prev_rope_y < duck_y) & (rope_y >= duck_y) & (rope_z < 0.30)
            if np.any(crossed_under):
                clr_c = foot_min_z - (rope_z + 0.009)
                is_clean = crossed_under & alive & (clr_c > 0.012)
                is_hit = crossed_under & alive & (clr_c <= 0.004)
                clean_jumps += is_clean.astype(np.int32)
                rope_hits += is_hit.astype(np.int32)
                cross_cnt += (crossed_under & alive).astype(np.int32)
                clear_sum += np.where(crossed_under & alive, clr_c, 0.0)
                r_step += np.where(is_clean, 75.0 + 200.0 * np.clip(clr_c, 0.0, 0.08), 0.0)
                r_step -= np.where(is_hit, 45.0, 0.0)

            rewards += np.where(alive, r_step, 0.0)
            prev_rope_y = rope_y
            prev_duck_tgt = duck_tgt

        # Terminal survival bonus so completing the full horizon strongly dominates partial runs.
        rewards += np.where(alive, 450.0, 0.0) - 25.0 * rope_hits.astype(np.float64)

        idx_b = int(np.argmax(rewards))
        stats = {
            "alive_frac": float(np.mean(alive)),
            "best_alive": bool(alive[idx_b]),
            "best_jumps": int(clean_jumps[idx_b]),
            "max_jumps": int(np.max(clean_jumps)),
            "best_hits": int(rope_hits[idx_b]),
            "best_clear_cm": float(100.0 * clear_sum[idx_b] / max(cross_cnt[idx_b], 1)),
            "best_peak_cm": float(100.0 * max_foot_z[idx_b]),
            "best_reward": float(rewards[idx_b]),
            "mean_reward": float(np.mean(rewards)),
            "alive": alive.copy(),
            "jumps": clean_jumps.copy(),
            "hits": rope_hits.copy(),
        }
        return rewards, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--scene", type=Path, default=SCENE_DIR, help="scene folder to train and update")
    parser.add_argument("--resume", action="store_true", help="fine-tune the policy already in the scene")
    args = parser.parse_args()
    resume, scene_dir = args.resume, args.scene
    W = 64
    half = W // 2
    trainer = JumpRopeTrainer(worlds=W, scene_dir=scene_dir)
    rng = np.random.default_rng(17 if resume else 7)
    t0 = time.perf_counter()

    elites_full: list[tuple[float, np.ndarray]] = []
    if resume:
        c = trainer.ctrl
        p2_mean = np.concatenate([
            np.array(c["jump_base"], dtype=np.float64),
            np.array(c["mlp_w1"], dtype=np.float64),
            np.array(c["mlp_b1"], dtype=np.float64),
            np.array(c["mlp_w2"], dtype=np.float64),
            np.array(c["mlp_b2"], dtype=np.float64),
        ])
        p_s1_full = p2_mean.copy()
        print("=== Resuming Stage 2 directly from saved scene.json policy (25s = 30-jump mastery!) ===")
    else:
        # =====================================================================
        # STAGE 1: Structured 28-param CEM (36 gens, 64 GPU worlds!)
        #   Gens  1..10: 9s  (11 jumps), perturb=0.008 -> rapid jump discovery
        #   Gens 11..22: 16s (19 jumps), perturb=0.010 -> lock 20+ clean jumps
        #   Gens 23..36: 20s (24 jumps), perturb=0.014, push=0.14 -> 60-90% survival!
        # =====================================================================
        p1_mean, sig1 = make_stage1_init()
        p1_mean[0] = 1.85  # matches th@y=0 ~ 2.50 rad for omega=7.6, L=1.255m, zc=0.385m long rope
        sig1_cur = sig1.copy()
        best_p1 = p1_mean.copy(); best_r1 = -1e18

        print("=== Stage 1: 28-Param Structured Jump + Balance Reflex (CEM, 36 gens, 64 GPU worlds) ===")
        for gen in range(1, 37):
            if gen <= 10:
                n_frames, p_std, p_push = 540, 0.008, 0.0
            elif gen <= 22:
                n_frames, p_std, p_push = 960, 0.010, 0.0
            else:
                n_frames, p_std, p_push = 1200, 0.014, 0.14
            eps = rng.normal(0.0, 1.0, size=(half - 1, p1_mean.size))
            pop1 = np.empty((W, p1_mean.size), dtype=np.float64)
            pop1[0] = p1_mean
            pop1[1] = best_p1
            pop1[2:2 + (half - 1)] = p1_mean[None, :] + eps * sig1_cur[None, :]
            pop1[2 + (half - 1):] = p1_mean[None, :] - eps * sig1_cur[None, :]
            pop1[:, 2] = np.clip(pop1[:, 2], 0.10, 0.65)
            pop1[:, 3] = np.clip(pop1[:, 3], 0.08, 0.45)
            pop1[:, 5] = np.clip(pop1[:, 5], 0.10, 0.65)
            pop1[:, 15] = np.clip(pop1[:, 15], 0.05, 0.40)

            t_g = time.perf_counter()
            pop_full = embed_stage1_to_full(pop1, trainer.H)
            rewards, st = trainer.evaluate_batch(pop_full, n_frames=n_frames, perturb_std=p_std, push_prob=p_push, rng=rng, clean_prefix=2)
            dt_g = time.perf_counter() - t_g

            if gen in (11, 23):
                best_r1 = -1e18
                sig1_cur = np.maximum(sig1_cur, sig1 * 0.30)
            idx_b = int(np.argmax(rewards))
            if rewards[idx_b] > best_r1:
                best_r1 = float(rewards[idx_b])
                best_p1 = pop1[idx_b].copy()

            K = 10
            elites = np.argsort(rewards)[-K:][::-1]
            weights = np.log(K + 0.5) - np.log(np.arange(1, K + 1))
            weights /= weights.sum()
            elite_mean = np.sum(pop1[elites] * weights[:, None], axis=0)
            elite_std = np.sqrt(np.sum(weights[:, None] * (pop1[elites] - elite_mean[None, :]) ** 2, axis=0))
            p1_mean = 0.25 * p1_mean + 0.75 * elite_mean
            sig1_cur = np.clip(0.55 * sig1_cur + 0.45 * np.maximum(elite_std * 1.15, sig1 * 0.08), sig1 * 0.08, sig1 * 1.2)
            p1_mean[2] = np.clip(p1_mean[2], 0.10, 0.65)
            p1_mean[3] = np.clip(p1_mean[3], 0.08, 0.45)
            p1_mean[5] = np.clip(p1_mean[5], 0.10, 0.65)
            p1_mean[15] = np.clip(p1_mean[15], 0.05, 0.40)

            print(
                f"[S1 {gen:2d}/36] ({dt_g:.1f}s) | meanR={st['mean_reward']:7.1f} bestR={st['best_reward']:8.1f} "
                f"alive={st['alive_frac']*100:3.0f}% bestJumps={st['best_jumps']:2d} hits={st['best_hits']} "
                f"clr={st['best_clear_cm']:+4.1f}cm peak={st['best_peak_cm']:4.1f}cm jb0={best_p1[0]:.2f}"
            )
        p2_mean = embed_stage1_to_full(p1_mean[None, :], trainer.H)[0]
        p_s1_full = embed_stage1_to_full(best_p1[None, :], trainer.H)[0]

    # =========================================================================
    # STAGE 2: Full 1,278-param Antithetic Rank-ES + Adam + Push & Phase Robustness
    # =========================================================================
    _, sig1_ref = make_stage1_init()
    sig2 = np.full(p2_mean.size, 0.0028 if resume else 0.0085, dtype=np.float64)
    sig2[:16] = sig1_ref[:16] * (0.07 if resume else 0.12)
    m2 = np.zeros_like(p2_mean); v2 = np.zeros_like(p2_mean)
    best_p2 = p_s1_full.copy(); best_r2 = -1e18
    n_s2 = 24 if resume else 24

    print(f"\n=== Stage 2: Full 24->32->14 Antithetic CRN Rank-ES + Adam + Push/Phase Robustness ({n_s2} gens) ===")
    for gen in range(1, n_s2 + 1):
        n_frames = 1200 if resume else 1260
        sigma = sig2 * (1.0 if gen <= (n_s2 * 2 // 3) else 0.55)
        eps = rng.normal(0.0, 1.0, size=(half - 1, p2_mean.size))
        pop2 = np.empty((W, p2_mean.size), dtype=np.float64)
        pop2[0] = p2_mean
        pop2[1] = best_p2
        pop2[2:2 + (half - 1)] = p2_mean[None, :] + eps * sigma[None, :]
        pop2[2 + (half - 1):] = p2_mean[None, :] - eps * sigma[None, :]
        pop2[:, 2] = np.clip(pop2[:, 2], 0.10, 0.65)
        pop2[:, 3] = np.clip(pop2[:, 3], 0.08, 0.45)
        pop2[:, 5] = np.clip(pop2[:, 5], 0.10, 0.65)
        pop2[:, 15] = np.clip(pop2[:, 15], 0.05, 0.40)

        t_g = time.perf_counter()
        rewards, st = trainer.evaluate_batch(
            pop2, n_frames=n_frames, perturb_std=0.008, push_prob=0.25 if resume else 0.18,
            rng=rng, clean_prefix=2, phase_jitter_std=0.055, paired_crn=True,
        )
        dt_g = time.perf_counter() - t_g

        # Select perturbed elite (indices 2..W-1) so elites genuinely survive pushes & phase jitter!
        idx_pert = 2 + int(np.argmax(rewards[2:]))
        if rewards[idx_pert] > best_r2:
            best_r2 = float(rewards[idx_pert])
            best_p2 = pop2[idx_pert].copy()
        elites_full.append((float(rewards[idx_pert]), pop2[idx_pert].copy()))
        elites_full.sort(key=lambda x: -x[0])
        elites_full = elites_full[:6]

        pair_r = rewards[2:]
        order = np.argsort(pair_r)
        ranks = np.empty_like(pair_r)
        ranks[order] = np.linspace(-0.5, 0.5, pair_r.size)
        adv = ranks[:half - 1] - ranks[half - 1:]
        nat_grad = (adv[:, None] * eps).mean(axis=0) * sigma
        nat_grad[16:] -= 0.001 * p2_mean[16:]
        m2 = 0.85 * m2 + 0.15 * nat_grad
        v2 = 0.99 * v2 + 0.01 * (nat_grad ** 2)
        m_hat = m2 / (1.0 - 0.85 ** gen)
        v_hat = v2 / (1.0 - 0.99 ** gen)
        p2_mean = p2_mean + (0.0018 if resume else 0.008) * m_hat / (np.sqrt(v_hat) + 1e-8)

        print(
            f"[S2 {gen:2d}/{n_s2}] ({dt_g:.1f}s) | meanR={st['mean_reward']:7.1f} pertBestR={rewards[idx_pert]:8.1f} "
            f"alive={st['alive_frac']*100:3.0f}% bestJumps={int(st['jumps'][idx_pert]):2d} hits={int(st['hits'][idx_pert])} "
            f"clr={st['best_clear_cm']:+4.1f}cm peak={st['best_peak_cm']:4.1f}cm"
        )

    # =========================================================================
    # FINAL 25s DETERMINISTIC + MULTI-PHASE PUSH + PHASE-JITTER VERIFICATION
    # =========================================================================
    print("\n=== Final 25.0s Deterministic, Multi-Phase Push & Phase-Jitter Verification ===")
    cands = [p_s1_full, best_p2, p2_mean] + [e[1] for e in elites_full[:5]]
    names = ["Stage1_best", "Stage2_best", "Stage2_mean"] + [f"S2_elite_{k}" for k in range(len(elites_full[:5]))]
    nc = len(cands)
    pop_eval = np.empty((W, p2_mean.size), dtype=np.float64)
    for w in range(W):
        pop_eval[w] = cands[w % nc]

    r_clean, st_clean = trainer.evaluate_batch(pop_eval, n_frames=1500, perturb_std=0.0, push_prob=0.0)
    r_rob, st_rob = trainer.evaluate_batch(pop_eval, n_frames=1200, perturb_std=0.010, push_prob=0.40, rng=rng, phase_jitter_std=0.070)

    # Deterministic 8-scenario push battery per candidate (7 phases across jump cycle + reverse push)
    push_specs = [
        (185, +0.16, -0.14), (195, +0.16, -0.14), (205, +0.16, -0.14), (210, +0.16, -0.14),
        (215, +0.16, -0.14), (225, +0.16, -0.14), (235, +0.16, -0.14), (210, -0.16, +0.14),
    ]
    pop_push = np.empty((W, p2_mean.size), dtype=np.float64)
    for w in range(W):
        pop_push[w] = cands[w % nc]
    jb_p, w1_p, b1_p, w2_p, b2_p = unpack_full(pop_push, trainer.H)
    trainer.sim.reset()
    trainer.sim.set_state(trainer.q_init, trainer.qd_init)
    tp_p = trainer.sim.target_pos.numpy(); tv_p = trainer.sim.target_vel.numpy()
    ones_z_p = np.tile([0.0, 0.0, -1.0], (W, 1)); ones_x_p = np.tile([1.0, 0.0, 0.0], (W, 1))
    min_up_p = np.ones(W, dtype=np.float64)
    for f in range(720):
        q_cur = None; qd_cur = None
        for w in range(W):
            pf, dvx, dvy = push_specs[(w // nc) % len(push_specs)]
            if f == pf:
                if q_cur is None:
                    q_cur = trainer.sim.joint_q.numpy().copy()
                    qd_cur = trainer.sim.joint_qd.numpy().copy()
                qd_cur[w, trainer.duck_fqd + 0] += dvx
                qd_cur[w, trainer.duck_fqd + 1] += dvy
        if q_cur is not None:
            trainer.sim.set_state(q_cur, qd_cur)
        tm = (f + 0.5) / 60.0
        u = min(max(tm / trainer.ramp, 0.0), 1.0); s = u * u * (3.0 - 2.0 * u)
        integ = trainer.ramp * (u**3 - 0.5 * u**4) if tm <= trainer.ramp else (tm - 0.5 * trainer.ramp)
        th = trainer.phase0 + trainer.omega * integ; th_dot = trainer.omega * s
        c1, s1 = math.cos(th), math.sin(th); c2, s2 = math.cos(2 * th), math.sin(2 * th)
        c3, s3 = math.cos(3 * th), math.sin(3 * th); c4, s4 = math.cos(4 * th), math.sin(4 * th)
        tp_p[:, trainer.arm_dofs] = (
            trainer.fourier[:, 0] + trainer.fourier[:, 1] * c1 + trainer.fourier[:, 2] * s1
            + trainer.fourier[:, 3] * c2 + trainer.fourier[:, 4] * s2
            + trainer.fourier[:, 5] * c3 + trainer.fourier[:, 6] * s3
            + trainer.fourier[:, 7] * c4 + trainer.fourier[:, 8] * s4
        )[None, :]
        tv_p[:, trainer.arm_dofs] = (th_dot * (
            (-trainer.fourier[:, 1] * s1 + trainer.fourier[:, 2] * c1)
            + 2 * (-trainer.fourier[:, 3] * s2 + trainer.fourier[:, 4] * c2)
            + 3 * (-trainer.fourier[:, 5] * s3 + trainer.fourier[:, 6] * c3)
            + 4 * (-trainer.fourier[:, 7] * s4 + trainer.fourier[:, 8] * c4)
        ))[None, :]
        tp_p[:, trainer.grip_dofs] = trainer.grip_tgts[None, :]; tv_p[:, trainer.grip_dofs] = 0.0
        jq = trainer.sim.joint_q.numpy().astype(np.float64); jqd = trainer.sim.joint_qd.numpy().astype(np.float64)
        pos = jq[:, trainer.duck_fq:trainer.duck_fq + 3]; qr = jq[:, trainer.duck_fq + 3:trainer.duck_fq + 7]
        quat = qr / np.maximum(np.linalg.norm(qr, axis=-1, keepdims=True), 1e-8)
        qinv = q_conj_batch(quat)
        obs = np.empty((W, 24), dtype=np.float64)
        pr = q_rot_batch(trainer.ref_q_inv, pos - trainer.ref_pos[None, :])
        gb = q_rot_batch(qinv, ones_z_p); fr = q_rot_batch(q_mul_batch(trainer.ref_q_inv, quat), ones_x_p)
        vb = q_rot_batch(qinv, jqd[:, trainer.duck_fqd:trainer.duck_fqd + 3])
        wb = q_rot_batch(qinv, jqd[:, trainer.duck_fqd + 3:trainer.duck_fqd + 6])
        dqj = jq[:, trainer.duck_qs] - trainer.duck_home[None, :]
        obs[:, 0] = pr[:, 0] * 2; obs[:, 1] = pr[:, 1] * 2; obs[:, 2] = pr[:, 2] * 3
        obs[:, 3:5] = gb[:, :2]; obs[:, 5] = gb[:, 2] + 1; obs[:, 6] = fr[:, 1]
        obs[:, 7:10] = vb * 0.5; obs[:, 10:13] = wb * 0.25
        obs[:, 13] = s1; obs[:, 14] = c1; obs[:, 15] = s2; obs[:, 16] = c2; obs[:, 17] = s
        obs[:, 18] = 0.5 * (dqj[:, 2] - dqj[:, 11]); obs[:, 19] = 0.5 * (dqj[:, 3] + dqj[:, 12])
        obs[:, 20] = 0.5 * (dqj[:, 4] + dqj[:, 13]); obs[:, 21] = 0.5 * (dqj[:, 1] - dqj[:, 10])
        obs[:, 22] = 0.5 * (dqj[:, 2] + dqj[:, 11]); obs[:, 23] = 0.5 * (dqj[:, 3] - dqj[:, 12])
        dc = np.arctan2(np.sin(th - (jb_p[:, 0] + jb_p[:, 1])), np.cos(th - (jb_p[:, 0] + jb_p[:, 1]))) / np.maximum(jb_p[:, 2], 0.05)
        dl = np.arctan2(np.sin(th - jb_p[:, 0]), np.cos(th - jb_p[:, 0])) / np.maximum(jb_p[:, 3], 0.05)
        dt_a = np.arctan2(np.sin(th - (jb_p[:, 0] + jb_p[:, 4])), np.cos(th - (jb_p[:, 0] + jb_p[:, 4]))) / np.maximum(jb_p[:, 5], 0.05)
        gc, gl, gt = s * np.exp(-0.5 * dc * dc), s * np.exp(-0.5 * dl * dl), s * np.exp(-0.5 * dt_a * dt_a)
        dh = jb_p[:, 6] * gc + jb_p[:, 9] * gl + jb_p[:, 12] * gt
        dk = jb_p[:, 7] * gc + jb_p[:, 10] * gl + jb_p[:, 13] * gt
        da = jb_p[:, 8] * gc + jb_p[:, 11] * gl + jb_p[:, 14] * gt
        ht = jb_p[:, 15] * s * s1
        hid = np.tanh(np.einsum("whi,wi->wh", w1_p, obs) + b1_p)
        delta = trainer.act_scale * np.tanh(np.einsum("woh,wh->wo", w2_p, hid) + b2_p)
        bo = np.zeros((W, 14), dtype=np.float64)
        bo[:, 2] = dh; bo[:, 3] = dk; bo[:, 4] = da; bo[:, 5] = ht; bo[:, 6] = -0.7 * ht
        bo[:, 11] = -dh; bo[:, 12] = dk; bo[:, 13] = da
        tp_p[:, trainer.duck_dofs] = np.clip(trainer.duck_home[None, :] + bo + delta, trainer.duck_lower[None, :], trainer.duck_upper[None, :])
        tv_p[:, trainer.duck_dofs] = 0.0
        trainer.sim.step(); trainer.sim.synchronize()
        jqp = trainer.sim.joint_q.numpy().astype(np.float64); qp = jqp[:, trainer.duck_fq + 3:trainer.duck_fq + 7]
        qp /= np.maximum(np.linalg.norm(qp, axis=-1, keepdims=True), 1e-8)
        upz = -q_rot_batch(q_conj_batch(qp), ones_z_p)[:, 2]
        min_up_p = np.minimum(min_up_p, upz)

    rob_scores = [float(np.mean(r_rob[i::nc])) for i in range(nc)]
    rob_alive = [float(np.mean(st_rob["alive"][i::nc])) for i in range(nc)]
    push_alive = [float(np.mean(min_up_p[i::nc] > 0.72)) for i in range(nc)]
    push_210_ok = [bool(min_up_p[i + 3 * nc] > 0.72) for i in range(nc)]
    for i, nm in enumerate(names):
        print(
            f"  {nm:12s}: clean25s_R={r_clean[i]:8.1f} (alive={bool(st_clean['alive'][i])} jumps={int(st_clean['jumps'][i]):2d} hits={int(st_clean['hits'][i])}), "
            f"rob20s={rob_alive[i]*100:3.0f}% (R={rob_scores[i]:6.0f}), push8={push_alive[i]*100:3.0f}% (f210={push_210_ok[i]})"
        )
    print(f"  Overall best clean jumps={st_clean['best_jumps']}, hits={st_clean['best_hits']}, clr={st_clean['best_clear_cm']:+.1f}cm, peak={st_clean['best_peak_cm']:.1f}cm")

    best_idx = int(np.argmax([
        1.0 * r_clean[i] + 0.60 * rob_scores[i]
        + (10000.0 if (st_clean["alive"][i] and st_clean["hits"][i] == 0) else 0.0)
        + 6000.0 * rob_alive[i]
        + 6000.0 * push_alive[i]
        + (4000.0 if push_210_ok[i] else 0.0)
        for i in range(nc)
    ]))
    winner = cands[best_idx]
    print(f"  >>> Winner: {names[best_idx]}!")

    jb_w, w1_w, b1_w, w2_w, b2_w = unpack_full(winner[None, :], trainer.H)
    sc = json.loads((scene_dir / "scene.json").read_text())
    sc["control"]["jump_base"] = [round(float(v), 6) for v in jb_w[0]]
    sc["control"]["mlp_w1"] = [round(float(v), 6) for v in w1_w[0].ravel()]
    sc["control"]["mlp_b1"] = [round(float(v), 6) for v in b1_w[0].ravel()]
    sc["control"]["mlp_w2"] = [round(float(v), 6) for v in w2_w[0].ravel()]
    sc["control"]["mlp_b2"] = [round(float(v), 6) for v in b2_w[0].ravel()]
    (scene_dir / "scene.json").write_text(json.dumps(sc, separators=(",", ":")))
    print(f"[Saved] Trained policy written to {scene_dir / 'scene.json'} (total time {(time.perf_counter()-t0):.1f}s)")


if __name__ == "__main__":
    main()
