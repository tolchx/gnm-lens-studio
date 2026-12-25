"""
GNM Body v4 Runtime & BlazePose DirectML Full-Body Tracker for TouchDesigner 2025+.

Implements Google's exact GNM Body v4 linear shape/expression model, skeletal PCA
proportion mapping, 64-joint bone-aligned FK, and 88-joint procedural swing-twist
deformation rig (matching gnm/shape/gnm_xnp.py & gnm_deformation_rig.py under Apache 2.0).

Body Landmark Detection Note:
Google's gnm-v4 / glr-v4 release currently ships the GNM Body *shape & rig model*
(gnm_body.npz) without an official Google body landmark detector. For live webcam,
video, or image tracking, this module pairs gnm_body.npz with MediaPipe BlazePose Full
ONNX (Apache 2.0) running locally via onnxruntime-directml.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np


_EPS = 1e-8
_SMALL_HALF_ANGLE_SQ = 1e-5


def axis_angle_to_rotmat(axis_angle: np.ndarray) -> np.ndarray:
    """Rodrigues formula: (..., 3) -> (..., 3, 3) float32 (with fast scalar 3-vec path)."""
    r = np.asarray(axis_angle, dtype=np.float32)
    if r.ndim == 1:
        rx, ry, rz = float(r[0]), float(r[1]), float(r[2])
        n2 = rx * rx + ry * ry + rz * rz
        if n2 < 1e-12:
            return np.eye(3, dtype=np.float32)
        ang = math.sqrt(n2)
        inv = 1.0 / ang
        x, y, z = rx * inv, ry * inv, rz * inv
        s = math.sin(ang)
        c = math.cos(ang)
        oc = 1.0 - c
        return np.array(
            [
                [c + x * x * oc, x * y * oc - z * s, x * z * oc + y * s],
                [y * x * oc + z * s, c + y * y * oc, y * z * oc - x * s],
                [z * x * oc - y * s, z * y * oc + x * s, c + z * z * oc],
            ],
            dtype=np.float32,
        )
    norm_sq = np.sum(r * r, axis=-1, keepdims=True)
    angle = np.sqrt(np.maximum(norm_sq, _EPS))
    axis = r / angle
    s = np.sin(angle)[..., None]
    c = np.cos(angle)[..., None]

    z = np.zeros_like(axis[..., 0])
    ax, ay, az = axis[..., 0], axis[..., 1], axis[..., 2]
    K = np.stack(
        [
            np.stack([z, -az, ay], axis=-1),
            np.stack([az, z, -ax], axis=-1),
            np.stack([-ay, ax, z], axis=-1),
        ],
        axis=-2,
    )
    I = np.broadcast_to(np.eye(3, dtype=np.float32), (*r.shape[:-1], 3, 3))
    return I + s * K + (1.0 - c) * (K @ K)


def rotmat_to_axis_angle(R: np.ndarray) -> np.ndarray:
    """Stable quaternion-based conversion: (..., 3, 3) -> (..., 3) float32 (fast scalar 3x3 path)."""
    if R.ndim == 2:
        m00, m01, m02 = float(R[0, 0]), float(R[0, 1]), float(R[0, 2])
        m10, m11, m12 = float(R[1, 0]), float(R[1, 1]), float(R[1, 2])
        m20, m21, m22 = float(R[2, 0]), float(R[2, 1]), float(R[2, 2])
        tr = m00 + m11 + m22
        if tr > 0.0:
            s = math.sqrt(max(tr + 1.0, _EPS)) * 2.0
            w, x, y, z = 0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s
        elif m00 > m11 and m00 > m22:
            s = math.sqrt(max(1.0 + m00 - m11 - m22, _EPS)) * 2.0
            w, x, y, z = (m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s
        elif m11 > m22:
            s = math.sqrt(max(1.0 + m11 - m00 - m22, _EPS)) * 2.0
            w, x, y, z = (m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s
        else:
            s = math.sqrt(max(1.0 + m22 - m00 - m11, _EPS)) * 2.0
            w, x, y, z = (m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s
        if w < 0.0:
            w, x, y, z = -w, -x, -y, -z
        d = math.sqrt(x * x + y * y + z * z)
        if d > 1e-7:
            sc = 2.0 * math.atan2(d, w) / d
            return np.array([x * sc, y * sc, z * sc], dtype=np.float32)
        return np.array([2.0 * x, 2.0 * y, 2.0 * z], dtype=np.float32)
    m00, m11, m22 = R[..., 0, 0], R[..., 1, 1], R[..., 2, 2]
    t1 = m00 + m11 + m22
    s1 = np.sqrt(np.maximum(t1 + 1.0, _EPS)) * 2.0
    w1, x1, y1, z1 = 0.25 * s1, (R[..., 2, 1] - R[..., 1, 2]) / s1, (R[..., 0, 2] - R[..., 2, 0]) / s1, (R[..., 1, 0] - R[..., 0, 1]) / s1

    s2 = np.sqrt(np.maximum(1.0 + m00 - m11 - m22, _EPS)) * 2.0
    w2, x2, y2, z2 = (R[..., 2, 1] - R[..., 1, 2]) / s2, 0.25 * s2, (R[..., 0, 1] + R[..., 1, 0]) / s2, (R[..., 0, 2] + R[..., 2, 0]) / s2

    s3 = np.sqrt(np.maximum(1.0 + m11 - m00 - m22, _EPS)) * 2.0
    w3, x3, y3, z3 = (R[..., 0, 2] - R[..., 2, 0]) / s3, (R[..., 0, 1] + R[..., 1, 0]) / s3, 0.25 * s3, (R[..., 1, 2] + R[..., 2, 1]) / s3

    s4 = np.sqrt(np.maximum(1.0 + m22 - m00 - m11, _EPS)) * 2.0
    w4, x4, y4, z4 = (R[..., 1, 0] - R[..., 0, 1]) / s4, (R[..., 0, 2] + R[..., 2, 0]) / s4, (R[..., 1, 2] + R[..., 2, 1]) / s4, 0.25 * s4

    c1 = t1 > 0
    c2 = (m00 > m11) & (m00 > m22)
    c3 = m11 > m22
    w = np.where(c1, w1, np.where(c2, w2, np.where(c3, w3, w4)))
    x = np.where(c1, x1, np.where(c2, x2, np.where(c3, x3, x4)))
    y = np.where(c1, y1, np.where(c2, y2, np.where(c3, y3, y4)))
    z = np.where(c1, z1, np.where(c2, z2, np.where(c3, z3, z4)))
    q = np.stack([x, y, z], axis=-1)
    flip = w < 0.0
    w = np.where(flip, -w, w)
    q = np.where(flip[..., None], -q, q)
    d = np.sqrt(np.maximum(np.sum(q * q, axis=-1, keepdims=True), 0.0))
    alpha = np.arctan2(d, w[..., None])
    safe_d = np.where(d > 1e-7, d, 1.0)
    scale = np.where(d > 1e-7, alpha / safe_d, 1.0)
    return (2.0 * scale * q).astype(np.float32)


def twist_angles(rotations_world: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """Exact Google gnm_deformation_rig.twist_angles (Taylor-guarded double cover)."""
    r = rotations_world
    half_sq = 0.25 * np.sum(r * r, axis=-1)
    is_small = half_sq <= _SMALL_HALF_ANGLE_SQ
    safe_sq = np.where(is_small, 1.0, half_sq)
    h = np.sqrt(safe_sq)
    real_sm = 1.0 - half_sq * (0.5 - half_sq / 24.0)
    real = np.where(is_small, real_sm, np.cos(h))
    imag_sm = 0.5 * (1.0 - half_sq * (1.0 / 6.0 - half_sq / 120.0))
    imag = np.where(is_small, imag_sm, 0.5 * np.sin(h) / h)
    along = imag * np.sum(r * axes, axis=-1)
    return (2.0 * np.arctan2(along, real)).astype(np.float32)


def shortest_arc_rotmat(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """Minimal 3x3 rotation matrix aligning unit direction v_from to v_to."""
    a = v_from / max(1e-7, float(np.linalg.norm(v_from)))
    b = v_to / max(1e-7, float(np.linalg.norm(v_to)))
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 0.99999:
        return np.eye(3, dtype=np.float32)
    if dot < -0.99999:
        # 180 deg around arbitrary orthogonal axis
        orth = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if abs(a[0]) > 0.9:
            orth = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        axis = np.cross(a, orth)
        axis /= max(1e-7, float(np.linalg.norm(axis)))
        return axis_angle_to_rotmat(axis * math.pi)
    c = np.cross(a, b)
    s_mat = np.array(
        [[0.0, -c[2], c[1]], [c[2], 0.0, -c[0]], [-c[1], c[0], 0.0]],
        dtype=np.float32,
    )
    return (np.eye(3, dtype=np.float32) + s_mat + (s_mat @ s_mat) * (1.0 / (1.0 + dot))).astype(np.float32)


def euler_deg_to_rotmat(rx: float, ry: float, rz: float) -> np.ndarray:
    """XYZ Euler degrees -> 3x3 rotation matrix."""
    ax, ay, az = math.radians(rx), math.radians(ry), math.radians(rz)
    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    cz, sz = math.cos(az), math.sin(az)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    return (Ry @ Rx @ Rz).astype(np.float32)


def _clamp_vec_norm(v: np.ndarray, max_rad: float) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n > max_rad:
        return v * (max_rad / n)
    return v


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def axis_angle_to_quat(aa: np.ndarray) -> np.ndarray:
    """(..., 3) axis-angle -> (..., 4) unit quaternion (w, x, y, z) with w >= 0."""
    norm = np.linalg.norm(aa, axis=-1, keepdims=True)
    half = 0.5 * norm
    safe_n = np.where(norm > 1e-7, norm, 1.0)
    scale = np.where(norm > 1e-7, np.sin(half) / safe_n, 0.5)
    w = np.cos(half)
    xyz = aa * scale
    q = np.concatenate([w, xyz], axis=-1).astype(np.float32)
    flip = q[..., 0:1] < 0.0
    return np.where(flip, -q, q)


def quat_to_axis_angle(q: np.ndarray) -> np.ndarray:
    """(..., 4) unit quaternion (w, x, y, z) -> (..., 3) axis-angle."""
    qn = q / np.maximum(1e-8, np.linalg.norm(q, axis=-1, keepdims=True))
    flip = qn[..., 0:1] < 0.0
    qn = np.where(flip, -qn, qn)
    w = np.clip(qn[..., 0:1], -1.0, 1.0)
    xyz = qn[..., 1:4]
    s = np.linalg.norm(xyz, axis=-1, keepdims=True)
    safe_s = np.where(s > 1e-7, s, 1.0)
    angle = 2.0 * np.arctan2(s, w)
    return np.where(s > 1e-7, xyz * (angle / safe_s), 2.0 * xyz).astype(np.float32)


def _signed_twist_around_axis(cur_vec: np.ndarray, tgt_vec: np.ndarray, axis: np.ndarray) -> float:
    """Signed angle in [-pi, pi] rotating cur_vec onto tgt_vec around unit axis."""
    u = axis / max(1e-7, float(np.linalg.norm(axis)))
    a = cur_vec - float(np.dot(cur_vec, u)) * u
    b = tgt_vec - float(np.dot(tgt_vec, u)) * u
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-5 or nb < 1e-5:
        return 0.0
    a /= na
    b /= nb
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    s = float(np.dot(np.cross(a, b), u))
    return math.atan2(s, c)


class QuatOneEuroFilter:
    """
    Velocity-adaptive One-Euro Filter operating per-joint in unit quaternion space
    with shortest-hemisphere NLERP. Eliminates idle jitter while keeping near-zero
    phase lag on fast waves, sprints, and kicks.
    """

    def __init__(self, num_joints: int = 64, fps: float = 30.0):
        self.num_joints = num_joints
        self.dt = 1.0 / max(1.0, fps)
        self.q_prev: np.ndarray | None = None
        self.vel_prev: np.ndarray | None = None

    def reset(self) -> None:
        self.q_prev = None
        self.vel_prev = None

    @staticmethod
    def _alpha(cutoff_hz: np.ndarray | float, dt: float) -> np.ndarray | float:
        tau = 1.0 / (2.0 * math.pi * np.maximum(0.05, cutoff_hz))
        return 1.0 / (1.0 + tau / dt)

    def filter(self, rot_aa: np.ndarray, smoothing: float) -> np.ndarray:
        if smoothing <= 1e-4:
            self.q_prev = axis_angle_to_quat(rot_aa)
            self.vel_prev = np.zeros(self.num_joints, dtype=np.float32)
            return rot_aa

        q_curr = axis_angle_to_quat(rot_aa)
        if self.q_prev is None:
            self.q_prev = q_curr.copy()
            self.vel_prev = np.zeros(self.num_joints, dtype=np.float32)
            return rot_aa

        # Align hemisphere for shortest geodesic path
        dots = np.sum(self.q_prev * q_curr, axis=-1, keepdims=True)
        q_curr = np.where(dots < 0.0, -q_curr, q_curr)
        abs_dot = np.clip(np.abs(dots[:, 0]), 0.0, 1.0)

        # Angular velocity (rad/s) per joint
        ang_step = 2.0 * np.arccos(abs_dot)
        vel_raw = ang_step / self.dt
        a_d = float(self._alpha(2.5, self.dt))
        vel = a_d * vel_raw + (1.0 - a_d) * self.vel_prev
        self.vel_prev = vel.astype(np.float32)

        # Map UI smoothing [0..0.92] -> (min_cutoff_hz, beta)
        s = float(np.clip(smoothing, 0.0, 0.95))
        min_cutoff = max(0.35, 4.8 * (1.0 - s) ** 1.45)
        beta = max(0.05, 1.15 * (1.0 - 0.65 * s))
        fc = min_cutoff + beta * vel
        alpha = self._alpha(fc, self.dt)[:, None].astype(np.float32)

        q_out = (1.0 - alpha) * self.q_prev + alpha * q_curr
        q_out /= np.maximum(1e-8, np.linalg.norm(q_out, axis=-1, keepdims=True))
        self.q_prev = q_out
        return quat_to_axis_angle(q_out)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


class GNMBodyEngine:
    """Fast real-time evaluator for Google GNM v4 Body (37,105 verts, 88 LBS joints)."""

    TEX_W = 256
    TEX_H = 145

    def __init__(self, weights_path: str | Path, assets_dir: str | Path):
        self.weights_path = Path(weights_path)
        self.assets_dir = Path(assets_dir)
        d = np.load(self.weights_path, allow_pickle=True)

        self.template_verts = d["template_vertex_positions"].astype(np.float32)          # (37105, 3)
        self.template_joints = d["template_joint_positions"].astype(np.float32)          # (64, 3)
        self.joint_names = [str(x) for x in d["joint_names"]]
        self.joint_idx = {n: i for i, n in enumerate(self.joint_names)}
        self.joint_parents = [int(x) for x in d["joint_parent_indices"]]
        self.num_joints = len(self.joint_names)
        self.num_verts = self.template_verts.shape[0]

        self.bone_orientations = d["bone_aligned_template_joint_orientations"].astype(np.float32)  # (64, 3, 3)
        self.bone_axes = self.bone_orientations[:, :, 2].copy()                                    # (64, 3)

        # Deformation rig (88 joints: 64 control + 24 twist helpers)
        self.ctrl_idx = d["deformation_rig/control_joint_indices"].astype(np.int32)
        self.twist_driver = d["deformation_rig/twist_driver_indices"].astype(np.int32)
        self.twist_frac = d["deformation_rig/twist_fractions"].astype(np.float32)
        self.has_driver = self.twist_driver >= 0
        self.followed_idx = self.ctrl_idx[self.has_driver]
        self.driver_idx = self.twist_driver[self.has_driver]
        self.is_self_driven = (self.driver_idx == self.followed_idx).astype(np.float32)
        self.twist_scales = self.twist_frac[self.has_driver] - self.is_self_driven
        self.output_idx = np.where(
            self.has_driver,
            self.num_joints + np.cumsum(self.has_driver, dtype=np.int32) - 1,
            self.ctrl_idx,
        )
        self.num_deform_joints = int(len(self.ctrl_idx))

        # Linear identity & expression bases
        self.identity_names = [str(x) for x in d["identity_names"]]
        self.id_name_to_idx = {n: i for i, n in enumerate(self.identity_names)}
        self.skel_map = d["skeletal_pca_mapping"].astype(np.float32)      # (61, 61)
        self.skel_stds = np.linalg.norm(self.skel_map, axis=0).astype(np.float32)
        self.v_id_basis = d["vertex_identity_basis"].astype(np.float32)   # (352, 37105, 3)
        self.j_id_basis = d["joint_identity_basis"].astype(np.float32)    # (352, 64, 3)
        self.expr_basis = d["expression_basis"].astype(np.float32)        # (383, 37105, 3)
        self.expr_names = [str(x) for x in d["expression_names"]]

        # Precompute flat matrices for BLAS speed when shape changes
        self._v_id_flat = self.v_id_basis.reshape(len(self.identity_names), -1)  # (352, 111315)
        self._j_id_flat = self.j_id_basis.reshape(len(self.identity_names), -1)  # (352, 192)
        self._expr_flat = self.expr_basis.reshape(len(self.expr_names), -1)      # (383, 111315)

        # Precompute foot vertices for ground planting
        vgn = [str(x) for x in d["vertex_group_names"]]
        if "feet_bases" in vgn:
            self.feet_mask = d["vertex_groups"][vgn.index("feet_bases")] > 0.5
        else:
            self.feet_mask = self.template_verts[:, 1] < 0.08
        self.feet_joint_ids = [
            self.joint_idx["left_foot"],
            self.joint_idx["right_foot"],
            self.joint_idx["left_toe_base"],
            self.joint_idx["right_toe_base"],
        ]

        # Precompute rest bone vectors for BlazePose retargeting
        self.rest_dirs: dict[tuple[str, str], np.ndarray] = {}
        pairs = [
            ("spine_1", "spine_3"),
            ("spine_3", "neck"),
            ("neck", "head"),
            ("left_shoulder", "left_arm"),
            ("left_arm", "left_elbow"),
            ("left_elbow", "left_hand"),
            ("right_shoulder", "right_arm"),
            ("right_arm", "right_elbow"),
            ("right_elbow", "right_hand"),
            ("left_leg", "left_knee"),
            ("left_knee", "left_foot"),
            ("left_foot", "left_toe_base"),
            ("right_leg", "right_knee"),
            ("right_knee", "right_foot"),
            ("right_foot", "right_toe_base"),
        ]
        for a, b in pairs:
            v = self.template_joints[self.joint_idx[b]] - self.template_joints[self.joint_idx[a]]
            self.rest_dirs[(a, b)] = (v / max(1e-7, float(np.linalg.norm(v)))).astype(np.float32)

        # Cached state
        self._last_id_sig: tuple[float, ...] | None = None
        self._last_expr_sig: tuple[float, ...] | None = None
        self.bind_verts = self.template_verts.copy()
        self.bind_joints = self.template_joints.copy()
        self.bind_tex = np.zeros((self.TEX_H, self.TEX_W, 4), dtype=np.float32)
        self.bind_tex_dirty = True
        self._refresh_bind_tex()

        self.identity = np.zeros(len(self.identity_names), dtype=np.float32)
        self.expression = np.zeros(len(self.expr_names), dtype=np.float32)
        self.rand_seed_id = np.zeros(len(self.identity_names), dtype=np.float32)
        self.skin_mat_tex = np.zeros((3, self.num_deform_joints, 4), dtype=np.float32)
        self.world_joints = self.template_joints.copy()
        self.last_rotations_world = np.zeros((self.num_joints, 3), dtype=np.float32)

    def _refresh_bind_tex(self) -> None:
        buf = np.zeros((self.TEX_W * self.TEX_H, 4), dtype=np.float32)
        buf[: self.num_verts, :3] = self.bind_verts
        buf[: self.num_verts, 3] = 1.0
        # Row 0 = bottom in TD scriptTOP.copyNumpyArray (OpenGL bottom-up)
        self.bind_tex = buf.reshape(self.TEX_H, self.TEX_W, 4)
        self.bind_tex_dirty = True

    def randomize_identity(self, seed: int | None = None, strength: float = 1.0) -> None:
        rng = np.random.default_rng(seed)
        vec = np.zeros(len(self.identity_names), dtype=np.float32)
        z_skel = rng.standard_normal(61).astype(np.float32) * strength
        vec[0:61] = z_skel @ self.skel_map
        for lo, hi in ((61, 161), (161, 261), (341, 349)):
            vec[lo:hi] = rng.standard_normal(hi - lo).astype(np.float32) * (0.75 * strength)
        self.rand_seed_id = vec
        self._last_id_sig = None

    def clear_random_identity(self) -> None:
        self.rand_seed_id.fill(0.0)
        self._last_id_sig = None

    def update_bind_pose(self, identity: np.ndarray, expression: np.ndarray) -> bool:
        """Recomputes bind vertices/joints only when identity or expression actually changed."""
        id_sig = tuple(np.round(identity, 4).tolist())
        expr_sig = tuple(np.round(expression, 4).tolist())
        if id_sig == self._last_id_sig and expr_sig == self._last_expr_sig:
            return False

        self._last_id_sig = id_sig
        self._last_expr_sig = expr_sig
        self.identity = identity.astype(np.float32, copy=True)
        self.expression = expression.astype(np.float32, copy=True)

        v = self.template_verts.copy()
        j = self.template_joints.copy()

        nz_id = np.flatnonzero(np.abs(self.identity) > 1e-5)
        if nz_id.size > 0:
            v_delta = self.identity[nz_id] @ self._v_id_flat[nz_id]
            j_delta = self.identity[nz_id] @ self._j_id_flat[nz_id]
            v = v + v_delta.reshape(self.num_verts, 3)
            j = j + j_delta.reshape(self.num_joints, 3)

        nz_ex = np.flatnonzero(np.abs(self.expression) > 1e-5)
        if nz_ex.size > 0:
            e_delta = self.expression[nz_ex] @ self._expr_flat[nz_ex]
            v = v + e_delta.reshape(self.num_verts, 3)

        self.bind_verts = v.astype(np.float32)
        self.bind_joints = j.astype(np.float32)
        self._refresh_bind_tex()
        return True

    def build_identity_vector(self, pars: dict[str, float]) -> np.ndarray:
        """Map UI macro proportion controls + PCA sliders into GNM Body's 352-dim identity."""
        vec = self.rand_seed_id.copy()

        # Correlated skeletal PCA modes (first 6 latents)
        z = np.zeros(61, dtype=np.float32)
        for k in range(6):
            z[k] = float(pars.get(f"Skelpca{k}", 0.0))
        if np.any(z):
            vec[0:61] += z @ self.skel_map

        def add_bones(names: list[str], delta: float) -> None:
            if abs(delta) < 1e-6:
                return
            for n in names:
                idx = self.id_name_to_idx.get(n)
                if idx is not None:
                    vec[idx] += delta

        # Macro anatomical bone lengths (0.0 = template, +0.3 = +30%, -0.3 = -30%)
        overall = float(pars.get("Heightscale", 0.0))
        torso = overall + float(pars.get("Torsoheight", 0.0))
        arm = overall + float(pars.get("Armlength", 0.0))
        leg = overall + float(pars.get("Leglength", 0.0))
        shoulder = float(pars.get("Shoulderwidth", 0.0))
        head_s = float(pars.get("Headscale", 0.0))
        hand_s = float(pars.get("Handscale", 0.0))
        foot_s = float(pars.get("Footscale", 0.0))

        add_bones(["skel_spine_1", "skel_spine_2", "skel_spine_3", "skel_neck"], torso)
        add_bones(["skel_head"], head_s)
        add_bones(["skel_left_shoulder", "skel_right_shoulder"], shoulder)
        add_bones(["skel_left_arm", "skel_right_arm", "skel_left_elbow", "skel_right_elbow"], arm)
        add_bones(["skel_left_hand", "skel_right_hand"], hand_s)
        for side in ("left", "right"):
            for finger in ("thumb", "index", "middle", "ring", "pinky"):
                add_bones([f"skel_{side}_hand_{finger}_{k}" for k in (1, 2, 3, 4)], hand_s)
        add_bones(["skel_left_leg", "skel_right_leg", "skel_left_knee", "skel_right_knee"], leg)
        add_bones(["skel_left_foot", "skel_right_foot", "skel_left_toe_base", "skel_right_toe_base"], foot_s)

        # Residual body, face, hand, teeth, eyes PCA modes
        for k in range(6):
            vec[61 + k] += float(pars.get(f"Bodyid{k}", 0.0))
        for k in range(4):
            vec[161 + k] += float(pars.get(f"Faceid{k}", 0.0))
        for k in range(2):
            vec[341 + k] += float(pars.get(f"Handid{k}", 0.0))
        vec[261] += float(pars.get("Teethid0", 0.0))
        vec[349] += float(pars.get("Eyesid0", 0.0))

        return vec

    def compute_skin_transforms(
        self,
        rotations_world: np.ndarray,
        translation: np.ndarray,
        ground_plant: bool = True,
    ) -> np.ndarray:
        """
        Exact Google 64-joint FK + 88-joint procedural swing-twist LBS matrices.
        Returns skin_mat_tex of shape (3, 88, 4) float32 for GPU glslPOP.
        Row 0: [R00, R01, R02, tx]
        Row 1: [R10, R11, R12, ty]
        Row 2: [R20, R21, R22, tz]
        where p_world = M @ p_bind directly!
        """
        R_local = axis_angle_to_rotmat(rotations_world)  # (64, 3, 3)
        j_bind = self.bind_joints                        # (64, 3)

        # Forward kinematics (tree order verified: parent < child for all 64 joints)
        T_world = np.zeros((self.num_joints, 4, 4), dtype=np.float32)
        T_world[:, 3, 3] = 1.0
        T_world[0, :3, :3] = R_local[0]
        T_world[0, :3, 3] = j_bind[0] + translation

        for ji in range(1, self.num_joints):
            pi = self.joint_parents[ji]
            loc_t = j_bind[ji] - j_bind[pi]
            # T_world[ji] = T_world[pi] @ [R_local[ji] | loc_t]
            Rp = T_world[pi, :3, :3]
            T_world[ji, :3, :3] = Rp @ R_local[ji]
            T_world[ji, :3, 3] = Rp @ loc_t + T_world[pi, :3, 3]

        # Ground-plant lowest foot joint/sole to y = 0
        if ground_plant:
            min_y = min(float(T_world[fi, 1, 3]) for fi in self.feet_joint_ids)
            # Rest foot joint sits ~0.065m above sole (approx template foot_joint y)
            rest_foot_y = min(float(j_bind[fi, 1]) for fi in self.feet_joint_ids)
            rest_sole_min = float(self.bind_verts[:, 1].min())
            sole_offset = max(0.0, rest_foot_y - rest_sole_min)
            shift_y = -(min_y - sole_offset)
            T_world[:, 1, 3] += shift_y

        self.world_joints = T_world[:, :3, 3].copy()

        # 88-joint procedural swing-twist helper transforms (exact gnm_deformation_rig.py)
        axes = self.bone_axes[self.followed_idx]
        drv_rot = rotations_world[self.driver_idx]
        drv_twists = twist_angles(drv_rot, axes)
        twists = self.twist_scales * drv_twists
        twist_mats = axis_angle_to_rotmat(axes * twists[:, None])  # (K, 3, 3)

        followed_T = T_world[self.followed_idx].copy()
        followed_T[:, :3, :3] = followed_T[:, :3, :3] @ twist_mats
        combined = np.concatenate([T_world, followed_T], axis=0)
        deform_T = combined[self.output_idx]  # (88, 4, 4)

        # Skinning transform: R_d @ (p - j_bind[ctrl[d]]) + t_d = R_d @ p + (t_d - R_d @ j_bind[ctrl[d]])
        R_d = deform_T[:, :3, :3]
        t_d = deform_T[:, :3, 3]
        j_c = j_bind[self.ctrl_idx]
        t_skin = t_d - (R_d @ j_c[..., None])[..., 0]

        # Pack into (3, 88, 4) float32 image (bottom-up rows 0, 1, 2)
        self.skin_mat_tex[0, :, :3] = R_d[:, 0, :]
        self.skin_mat_tex[0, :, 3] = t_skin[:, 0]
        self.skin_mat_tex[1, :, :3] = R_d[:, 1, :]
        self.skin_mat_tex[1, :, 3] = t_skin[:, 1]
        self.skin_mat_tex[2, :, :3] = R_d[:, 2, :]
        self.skin_mat_tex[2, :, 3] = t_skin[:, 2]
        self.last_rotations_world = rotations_world.copy()
        return self.skin_mat_tex


class BlazePoseTracker:
    """
    Real-time MediaPipe BlazePose Full ONNX DirectML tracker.
    Maps 33 3D world landmarks -> GNM Body 64-joint world-aligned axis-angle rotations.
    """

    # MediaPipe BlazePose landmark indices
    NOSE = 0
    L_EAR, R_EAR = 7, 8
    L_SHOULDER, R_SHOULDER = 11, 12
    L_ELBOW, R_ELBOW = 13, 14
    L_WRIST, R_WRIST = 15, 16
    L_PINKY, R_PINKY = 17, 18
    L_INDEX, R_INDEX = 19, 20
    L_THUMB, R_THUMB = 21, 22
    L_HIP, R_HIP = 23, 24
    L_KNEE, R_KNEE = 25, 26
    L_ANKLE, R_ANKLE = 27, 28
    L_HEEL, R_HEEL = 29, 30
    L_FOOT_IDX, R_FOOT_IDX = 31, 32

    def __init__(self, weights_dir: str | Path, deps_dir: str | Path | None = None):
        import sys
        if deps_dir is not None and str(deps_dir) not in sys.path:
            sys.path.insert(0, str(deps_dir))
        import onnxruntime as ort

        wdir = Path(weights_dir)
        providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
        self.det_sess = ort.InferenceSession(str(wdir / "pose_detection.onnx"), providers=providers)
        self.lm_sess = ort.InferenceSession(str(wdir / "pose_landmarks_detector_full.onnx"), providers=providers)
        self.det_in = self.det_sess.get_inputs()[0].name
        self.lm_in = self.lm_sess.get_inputs()[0].name
        self.provider = self.lm_sess.get_providers()[0]
        self.anchors = np.loadtxt(str(wdir / "anchors.csv"), delimiter=",", dtype=np.float32)  # (2254, 4)
        self.prev_rot: np.ndarray | None = None
        self.quat_filter = QuatOneEuroFilter(num_joints=64, fps=30.0)
        self.last_score = 0.0
        self.last_lm_2d: np.ndarray | None = None
        self.last_lm_world: np.ndarray | None = None
        self.last_vis: np.ndarray | None = None
        # Temporal smooth ROI & scene-cut tracking (MediaPipe official pipeline)
        self._roi_state: tuple[float, float, float] | None = None
        self._prev_thumb: np.ndarray | None = None
        self._last_img_wh: tuple[int, int] = (1280, 720)
        # Precomputed gentle pitch-leveling matrix (-5.5 deg around X fixes BlazePose shin/torso pitch bias)
        rad_p = math.radians(-5.5)
        cp, sp = math.cos(rad_p), math.sin(rad_p)
        self._pitch_rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float32)

    def reset_temporal(self) -> None:
        self.prev_rot = None
        self.quat_filter.reset()
        self._roi_state = None
        self._prev_thumb = None

    def detect_roi(self, rgb_u8: np.ndarray) -> tuple[float, float, float, float, float]:
        """Run BlazePose SSD detector -> (cx, cy, size, angle_rad, score) in pixel space."""
        H, W = rgb_u8.shape[:2]
        side = max(H, W)
        pad_x = (side - W) // 2
        pad_y = (side - H) // 2
        sq = np.zeros((side, side, 3), dtype=np.uint8)
        sq[pad_y : pad_y + H, pad_x : pad_x + W] = rgb_u8
        inp = cv2.resize(sq, (224, 224), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        inp = (inp / 127.5 - 1.0)[None, ...]

        boxes_raw, scores_raw = self.det_sess.run(None, {self.det_in: inp})
        scores = _sigmoid(scores_raw[0, :, 0])
        best = int(np.argmax(scores))
        best_score = float(scores[best])
        if best_score < 0.35:
            return W * 0.5, H * 0.5, side * 0.95, 0.0, best_score

        b = boxes_raw[0, best]
        ax, ay = self.anchors[best, 0] * 224.0, self.anchors[best, 1] * 224.0
        kp0_x, kp0_y = (ax + b[4]) / 224.0, (ay + b[5]) / 224.0   # mid-hip
        kp1_x, kp1_y = (ax + b[6]) / 224.0, (ay + b[7]) / 224.0   # full-body scale
        dx, dy = kp1_x - kp0_x, kp1_y - kp0_y
        radius = math.sqrt(dx * dx + dy * dy) * side * 1.25
        roi_size = max(side * 0.35, radius * 2.0)

        cx = kp0_x * side - pad_x
        cy = kp0_y * side - pad_y
        return float(cx), float(cy), float(roi_size), 0.0, best_score

    def _roi_from_landmarks(self, lm_2d: np.ndarray, W: int, H: int) -> tuple[float, float, float] | None:
        """Compute smooth square ROI in pixel coordinates from previous frame's 2D landmarks."""
        px = lm_2d[:, 0] * float(W)
        py = lm_2d[:, 1] * float(H)
        cx = 0.5 * (px[self.L_HIP] + px[self.R_HIP])
        cy = 0.5 * (py[self.L_HIP] + py[self.R_HIP])
        # Max distance from hip center to key extremities
        key_ids = (self.NOSE, self.L_SHOULDER, self.R_SHOULDER, self.L_WRIST, self.R_WRIST, self.L_ANKLE, self.R_ANKLE, self.L_FOOT_IDX, self.R_FOOT_IDX)
        dists = [math.hypot(float(px[k] - cx), float(py[k] - cy)) for k in key_ids]
        radius = max(dists) * 1.32
        roi_size = max(min(W, H) * 0.42, min(max(W, H) * 1.35, radius * 2.0))
        if not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(roi_size)):
            return None
        return float(cx), float(cy), float(roi_size)

    def track(self, rgb_u8: np.ndarray, mirror: bool = False) -> tuple[np.ndarray | None, np.ndarray | None, float]:
        """Returns (lm_2d_norm [33, 2], lm_world_m [33, 3] Y-up right-handed, score)."""
        if mirror:
            rgb_u8 = np.ascontiguousarray(rgb_u8[:, ::-1])
        H, W = rgb_u8.shape[:2]
        self._last_img_wh = (W, H)

        # Scene-cut detection via tiny 32x32 grayscale thumbnail
        thumb = cv2.resize(rgb_u8, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
        scene_cut = False
        if self._prev_thumb is not None:
            if float(np.mean(np.abs(thumb - self._prev_thumb))) > 22.0:
                scene_cut = True
        self._prev_thumb = thumb

        # Use temporal landmark-derived ROI when locked (eliminates detector box jitter & halves GPU ms)
        if not scene_cut and self._roi_state is not None and self.last_score >= 0.65:
            cx, cy, roi_size = self._roi_state
        else:
            cx, cy, roi_size, _angle, _det_score = self.detect_roi(rgb_u8)
            if scene_cut:
                self.quat_filter.reset()
                self._roi_state = None

        # Extract square crop centered at (cx, cy) of size roi_size
        half = roi_size * 0.5
        src_pts = np.array(
            [[cx - half, cy - half], [cx + half, cy - half], [cx - half, cy + half]],
            dtype=np.float32,
        )
        dst_pts = np.array([[0.0, 0.0], [255.0, 0.0], [0.0, 255.0]], dtype=np.float32)
        M = cv2.getAffineTransform(src_pts, dst_pts)
        M_inv = cv2.invertAffineTransform(M)
        crop = cv2.warpAffine(rgb_u8, M, (256, 256), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        inp = (crop.astype(np.float32) / 255.0)[None, ...]

        outs = self.lm_sess.run(None, {self.lm_in: inp})
        lm_raw = outs[0][0].reshape(-1, 5)[:33]       # x,y,z (256-px), vis, pres
        flag = float(outs[1][0, 0])
        world_raw = outs[4][0].reshape(-1, 3)[:33]    # meters (X right, Y down, Z away)

        # Fallback: if temporal ROI lost lock, re-run full detector once immediately
        if flag < 0.55 and self._roi_state is not None:
            self._roi_state = None
            cx, cy, roi_size, _angle, _det_score = self.detect_roi(rgb_u8)
            half = roi_size * 0.5
            src_pts = np.array(
                [[cx - half, cy - half], [cx + half, cy - half], [cx - half, cy + half]],
                dtype=np.float32,
            )
            M = cv2.getAffineTransform(src_pts, dst_pts)
            M_inv = cv2.invertAffineTransform(M)
            crop = cv2.warpAffine(rgb_u8, M, (256, 256), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
            inp = (crop.astype(np.float32) / 255.0)[None, ...]
            outs = self.lm_sess.run(None, {self.lm_in: inp})
            lm_raw = outs[0][0].reshape(-1, 5)[:33]
            flag = float(outs[1][0, 0])
            world_raw = outs[4][0].reshape(-1, 3)[:33]

        self.last_score = flag
        if flag < 0.35:
            self._roi_state = None
            return None, None, flag

        # Unproject 2D landmarks back to normalized [0, 1] image coords
        px = lm_raw[:, 0]
        py = lm_raw[:, 1]
        img_x = (M_inv[0, 0] * px + M_inv[0, 1] * py + M_inv[0, 2]) / max(1.0, float(W))
        img_y = (M_inv[1, 0] * px + M_inv[1, 1] * py + M_inv[1, 2]) / max(1.0, float(H))
        lm_2d = np.stack([img_x, img_y], axis=-1).astype(np.float32)

        # Update smooth temporal ROI for next frame
        next_roi = self._roi_from_landmarks(lm_2d, W, H)
        if next_roi is not None:
            if self._roi_state is None or scene_cut:
                self._roi_state = next_roi
            else:
                a_r = 0.45
                self._roi_state = (
                    (1.0 - a_r) * self._roi_state[0] + a_r * next_roi[0],
                    (1.0 - a_r) * self._roi_state[1] + a_r * next_roi[1],
                    (1.0 - a_r) * self._roi_state[2] + a_r * next_roi[2],
                )

        # Convert BlazePose world (X right, Y down, Z away) -> GNM Body world (X left, Y up, Z forward)
        world_gnm = np.stack([world_raw[:, 0], -world_raw[:, 1], -world_raw[:, 2]], axis=-1).astype(np.float32)
        # Apply verified monocular pitch-leveling (-5.5 deg around X) & gentle Z regularization (0.90)
        world_gnm = (world_gnm @ self._pitch_rx.T).astype(np.float32)
        world_gnm[:, 2] *= 0.90
        vis = _sigmoid(lm_raw[:, 3]).astype(np.float32)

        self.last_lm_2d = lm_2d
        self.last_lm_world = world_gnm
        self.last_vis = vis
        return lm_2d, world_gnm, flag

    def _refine_bone_dir(self, w: np.ndarray, idx_a: int, idx_b: int, blend_2d: float = 0.30) -> np.ndarray:
        """
        Compute 3D unit bone direction softly fused with sharper 2D image projection
        when the bone is not strongly foreshortened along Z.
        """
        v3 = w[idx_b] - w[idx_a]
        n3 = float(np.linalg.norm(v3))
        if n3 < 1e-5:
            return np.array([0.0, -1.0, 0.0], dtype=np.float32)
        u3 = v3 / n3
        if blend_2d <= 0.0 or self.last_lm_2d is None:
            return u3.astype(np.float32)

        W, H = self._last_img_wh
        aspect = float(W) / max(1.0, float(H))
        d2x = float(self.last_lm_2d[idx_b, 0] - self.last_lm_2d[idx_a, 0]) * aspect
        d2y = -float(self.last_lm_2d[idx_b, 1] - self.last_lm_2d[idx_a, 1])
        n2 = math.hypot(d2x, d2y)
        xy3 = math.hypot(float(u3[0]), float(u3[1]))
        # Only fuse XY when limb has clear 2D extent (not pointing straight at camera)
        if n2 < 0.025 or xy3 < 0.32:
            return u3.astype(np.float32)
        u2x, u2y = d2x / n2, d2y / n2
        # Project fused XY while keeping original Z magnitude
        w2 = blend_2d * _smoothstep(0.32, 0.72, xy3)
        fx = (1.0 - w2) * float(u3[0]) + w2 * (u2x * xy3)
        fy = (1.0 - w2) * float(u3[1]) + w2 * (u2y * xy3)
        out = np.array([fx, fy, float(u3[2])], dtype=np.float32)
        return (out / max(1e-6, float(np.linalg.norm(out)))).astype(np.float32)

    def retarget_to_gnm(
        self,
        engine: GNMBodyEngine,
        world_gnm: np.ndarray,
        vis: np.ndarray | None = None,
        smoothing: float = 0.25,
    ) -> np.ndarray:
        """
        Biomechanical hierarchical retargeting from BlazePose 33 3D world landmarks
        to GNM Body 64-joint world-aligned axis-angle rotations (64, 3):
          - Full-yaw pelvis & spine distribution (accurate 3/4 & side views)
          - 2-Bone analytical pole-plane IK on arms & legs (true 1-DoF anatomical knees & plane-aligned elbows)
          - Visibility-weighted anti-occlusion gating
          - Ground-leveled stance feet
          - Velocity-adaptive One-Euro filter in unit quaternion space (zero idle jitter, near-zero lag)
        """
        w = world_gnm
        jidx = engine.joint_idx
        R_world = [np.eye(3, dtype=np.float32) for _ in range(engine.num_joints)]
        R_local = [np.eye(3, dtype=np.float32) for _ in range(engine.num_joints)]
        rot_aa = np.zeros((engine.num_joints, 3), dtype=np.float32)

        def vis_w(idx: int) -> float:
            if vis is None:
                return 1.0
            return _smoothstep(0.15, 0.55, float(vis[idx]))

        def aim_joint_dir(
            jname: str,
            parent_jname: str,
            target_dir: np.ndarray,
            rest_key: tuple[str, str],
            max_deg: float = 135.0,
            weight: float = 1.0,
        ) -> None:
            ji = jidx[jname]
            pi = jidx[parent_jname]
            tn = float(np.linalg.norm(target_dir))
            if tn < 1e-4 or weight <= 1e-4:
                R_world[ji] = R_world[pi]
                return
            t_dir = target_dir / tn
            rest_dir = engine.rest_dirs[rest_key]
            cur_dir = R_world[pi] @ rest_dir
            delta_world = shortest_arc_rotmat(cur_dir, t_dir)
            aa_delta = _clamp_vec_norm(rotmat_to_axis_angle(delta_world) * weight, math.radians(max_deg))
            new_Rw = axis_angle_to_rotmat(aa_delta) @ R_world[pi]
            R_world[ji] = new_Rw
            R_local[ji] = R_world[pi].T @ new_Rw
            rot_aa[ji] = rotmat_to_axis_angle(R_local[ji])

        # 1. Pelvis / Hips orientation from hip line + spine up vector (full yaw preserved!)
        hip_mid = 0.5 * (w[self.L_HIP] + w[self.R_HIP])
        sh_mid = 0.5 * (w[self.L_SHOULDER] + w[self.R_SHOULDER])
        up_vec = sh_mid - hip_mid
        hip_left = w[self.L_HIP] - w[self.R_HIP]
        if np.linalg.norm(up_vec) > 1e-3 and np.linalg.norm(hip_left) > 1e-3:
            y_ax = up_vec / np.linalg.norm(up_vec)
            x_ax = hip_left / np.linalg.norm(hip_left)
            z_ax = np.cross(x_ax, y_ax)
            z_n = np.linalg.norm(z_ax)
            if z_n > 1e-3:
                z_ax /= z_n
                x_ax = np.cross(y_ax, z_ax)
                hip_yaw = math.atan2(float(-hip_left[2]), float(hip_left[0]))
                R_yaw = axis_angle_to_rotmat(np.array([0.0, hip_yaw, 0.0], dtype=np.float32))
                R_full = np.stack([x_ax, y_ax, z_ax], axis=1).astype(np.float32)
                aa_tilt = _clamp_vec_norm(rotmat_to_axis_angle(R_yaw.T @ R_full) * 0.72, math.radians(42.0))
                R_world[0] = R_yaw @ axis_angle_to_rotmat(aa_tilt)
                R_local[0] = R_world[0]
                rot_aa[0] = rotmat_to_axis_angle(R_local[0])

        # 2. Spine (full torso lean across spine_1..spine_3)
        torso_dir = sh_mid - hip_mid
        if np.linalg.norm(torso_dir) > 1e-3:
            torso_dir = torso_dir / np.linalg.norm(torso_dir)
            cur_up = R_world[0] @ np.array([0.0, 1.0, 0.0], dtype=np.float32)
            aa_sp = _clamp_vec_norm(rotmat_to_axis_angle(shortest_arc_rotmat(cur_up, torso_dir)), math.radians(72.0))
            for sname, frac in (("spine_1", 0.33), ("spine_2", 0.34), ("spine_3", 0.33)):
                si = jidx[sname]
                pi = engine.joint_parents[si]
                R_tgt_w = axis_angle_to_rotmat(aa_sp * frac) @ R_world[pi]
                R_local[si] = R_world[pi].T @ R_tgt_w
                rot_aa[si] = rotmat_to_axis_angle(R_local[si])
                R_world[si] = R_tgt_w

        # Shoulder line yaw into spine_3
        sh_left = w[self.L_SHOULDER] - w[self.R_SHOULDER]
        if np.linalg.norm(sh_left) > 1e-3:
            si = jidx["spine_3"]
            pi = engine.joint_parents[si]
            cur_l = R_world[si] @ np.array([1.0, 0.0, 0.0], dtype=np.float32)
            sh_l = sh_left / np.linalg.norm(sh_left)
            cur_xz = np.array([cur_l[0], 0.0, cur_l[2]], dtype=np.float32)
            tgt_xz = np.array([sh_l[0], 0.0, sh_l[2]], dtype=np.float32)
            if np.linalg.norm(cur_xz) > 1e-3 and np.linalg.norm(tgt_xz) > 1e-3:
                aa_yw = _clamp_vec_norm(rotmat_to_axis_angle(shortest_arc_rotmat(cur_xz, tgt_xz)) * 0.90, math.radians(65.0))
                R_world[si] = axis_angle_to_rotmat(aa_yw) @ R_world[si]
                R_local[si] = R_world[pi].T @ R_world[si]
                rot_aa[si] = rotmat_to_axis_angle(R_local[si])

        # 3. Neck & Head
        ear_mid = 0.5 * (w[self.L_EAR] + w[self.R_EAR])
        w_head = max(vis_w(self.L_EAR), vis_w(self.R_EAR))
        if w_head > 0.1:
            aim_joint_dir("neck", "spine_3", ear_mid - sh_mid, ("neck", "head"), max_deg=45.0, weight=0.55 * w_head)
            nose_vec = w[self.NOSE] - ear_mid
            ear_l = w[self.L_EAR] - w[self.R_EAR]
            if np.linalg.norm(nose_vec) > 1e-3 and np.linalg.norm(ear_l) > 1e-3:
                z_h = nose_vec / np.linalg.norm(nose_vec)
                x_h = ear_l / np.linalg.norm(ear_l)
                y_h = np.cross(z_h, x_h)
                if np.linalg.norm(y_h) > 1e-3:
                    y_h /= np.linalg.norm(y_h)
                    z_h = np.cross(x_h, y_h)
                    R_head_tgt = np.stack([x_h, y_h, z_h], axis=1).astype(np.float32)
                    hi = jidx["head"]
                    ni = jidx["neck"]
                    R_loc_h = R_world[ni].T @ R_head_tgt
                    aa_h = _clamp_vec_norm(rotmat_to_axis_angle(R_loc_h) * w_head, math.radians(55.0))
                    R_local[hi] = axis_angle_to_rotmat(aa_h)
                    R_world[hi] = R_world[ni] @ R_local[hi]
                    rot_aa[hi] = aa_h

        # 4. Arms (L/R): clavicle lift + 2-bone pole-plane twist alignment for anatomical elbow flexion
        for side, s_sh, s_el, s_wr, s_idx in (
            ("left", self.L_SHOULDER, self.L_ELBOW, self.L_WRIST, self.L_INDEX),
            ("right", self.R_SHOULDER, self.R_ELBOW, self.R_WRIST, self.R_INDEX),
        ):
            sh_name = f"{side}_shoulder"
            arm_name = f"{side}_arm"
            el_name = f"{side}_elbow"
            ha_name = f"{side}_hand"
            shi, ai, ei = jidx[sh_name], jidx[arm_name], jidx[el_name]
            sp3i = jidx["spine_3"]
            R_world[shi] = R_world[sp3i]

            w_up = min(vis_w(s_sh), vis_w(s_el))
            w_fo = min(vis_w(s_el), vis_w(s_wr))
            u_up = self._refine_bone_dir(w, s_sh, s_el, blend_2d=0.35)
            u_fo = self._refine_bone_dir(w, s_el, s_wr, blend_2d=0.35)

            if w_up > 0.1:
                # Clavicle/scapula natural elevation (~22% of upper-arm lift above A-pose)
                elev = max(0.0, float(u_up[1] + 0.55))
                sgn = 1.0 if side == "left" else -1.0
                aa_clav = np.array([0.0, 0.0, sgn * min(0.32, elev * 0.22) * w_up], dtype=np.float32)
                R_local[shi] = axis_angle_to_rotmat(aa_clav)
                R_world[shi] = R_world[sp3i] @ R_local[shi]
                rot_aa[shi] = aa_clav

                # Swing upper arm onto u_up
                aim_joint_dir(arm_name, sh_name, u_up, (arm_name, el_name), max_deg=142.0, weight=w_up)

                # Pole-plane twist alignment so elbow hinge axis matches (u_up x u_fo)
                if w_fo > 0.2:
                    bend_rad = math.acos(float(np.clip(np.dot(u_up, u_fo), -1.0, 1.0)))
                    bend_w = _smoothstep(math.radians(12.0), math.radians(32.0), bend_rad) * w_fo
                    if bend_w > 1e-3:
                        n_plane = np.cross(u_up, u_fo)
                        n_norm = float(np.linalg.norm(n_plane))
                        if n_norm > 1e-4:
                            n_plane = (n_plane / n_norm).astype(np.float32)
                            # Google GNM anatomical elbow flexion axis in rest frame (col 1 of bone_orientations)
                            # Sign aligns positive flexion with forward/inward elbow fold
                            hinge_rest = engine.bone_orientations[ei, :, 1] * (1.0 if side == "right" else -1.0)
                            cur_hinge = R_world[ai] @ hinge_rest
                            twist_rad = _signed_twist_around_axis(cur_hinge, n_plane, u_up)
                            twist_rad = float(np.clip(twist_rad * bend_w * 0.78, -math.radians(75.0), math.radians(75.0)))
                            R_tw = axis_angle_to_rotmat(u_up * twist_rad)
                            R_world[ai] = R_tw @ R_world[ai]
                            R_local[ai] = R_world[shi].T @ R_world[ai]
                            rot_aa[ai] = rotmat_to_axis_angle(R_local[ai])

            if w_fo > 0.1:
                aim_joint_dir(el_name, arm_name, u_fo, (el_name, ha_name), max_deg=148.0, weight=w_fo)
            w_ha = min(vis_w(s_wr), vis_w(s_idx))
            if w_ha > 0.2:
                u_ha = self._refine_bone_dir(w, s_wr, s_idx, blend_2d=0.25)
                aim_joint_dir(ha_name, el_name, u_ha, (el_name, ha_name), max_deg=60.0, weight=0.45 * w_ha)

        # 5. Legs (L/R): 2-bone pole-plane IK + true anatomical 1-DoF knee flexion + ground-level stance feet
        min_ankle_y = min(float(w[self.L_ANKLE, 1]), float(w[self.R_ANKLE, 1]))
        for side, s_hip, s_kn, s_an, s_toe in (
            ("left", self.L_HIP, self.L_KNEE, self.L_ANKLE, self.L_FOOT_IDX),
            ("right", self.R_HIP, self.R_KNEE, self.R_ANKLE, self.R_FOOT_IDX),
        ):
            leg_name = f"{side}_leg"
            kn_name = f"{side}_knee"
            ft_name = f"{side}_foot"
            tb_name = f"{side}_toe_base"
            li, ki = jidx[leg_name], jidx[kn_name]

            w_th = min(vis_w(s_hip), vis_w(s_kn))
            w_sh = min(vis_w(s_kn), vis_w(s_an))
            u_th = self._refine_bone_dir(w, s_hip, s_kn, blend_2d=0.35)
            u_sh = self._refine_bone_dir(w, s_kn, s_an, blend_2d=0.35)

            if w_th > 0.1:
                aim_joint_dir(leg_name, "hips", u_th, (leg_name, kn_name), max_deg=122.0, weight=w_th)
                # Align femur axial roll to the (u_th x u_sh) sagittal flexion plane so knee bends strictly backward!
                if w_sh > 0.2:
                    k_rad = math.acos(float(np.clip(np.dot(u_th, u_sh), -1.0, 1.0)))
                    k_w = _smoothstep(math.radians(8.0), math.radians(22.0), k_rad) * w_sh
                    if k_w > 1e-3:
                        n_knee = np.cross(u_th, u_sh)
                        nn = float(np.linalg.norm(n_knee))
                        if nn > 1e-4:
                            n_knee = (n_knee / nn).astype(np.float32)
                            # In GNM rest frame, both knees flex backward around +X (col 1 of bone_orientations)
                            hinge_rest = engine.bone_orientations[ki, :, 1]
                            cur_hinge = R_world[li] @ hinge_rest
                            tw_leg = _signed_twist_around_axis(cur_hinge, n_knee, u_th)
                            tw_leg = float(np.clip(tw_leg * k_w * 0.85, -math.radians(58.0), math.radians(58.0)))
                            R_tw = axis_angle_to_rotmat(u_th * tw_leg)
                            R_world[li] = R_tw @ R_world[li]
                            R_local[li] = R_world[0].T @ R_world[li]
                            rot_aa[li] = rotmat_to_axis_angle(R_local[li])

            if w_sh > 0.1:
                # Solve anatomical knee hinge + gentle soft residual so knees never hyperextend forward
                hinge_world = R_world[li] @ engine.bone_orientations[ki, :, 1]
                cur_shin = R_world[li] @ engine.rest_dirs[(kn_name, ft_name)]
                # Signed backward flexion angle around local knee hinge axis (clamped [0, 148] deg)
                flex_rad = _signed_twist_around_axis(cur_shin, u_sh, hinge_world)
                flex_clamped = float(np.clip(flex_rad, 0.0, math.radians(148.0))) * w_sh
                R_hinge_w = axis_angle_to_rotmat(hinge_world * flex_clamped) @ R_world[li]
                # Allow small compliant off-plane alignment (20%) to match tracking while preserving hinge purity
                hinged_shin = R_hinge_w @ engine.rest_dirs[(kn_name, ft_name)]
                aa_res = _clamp_vec_norm(rotmat_to_axis_angle(shortest_arc_rotmat(hinged_shin, u_sh)) * (0.25 * w_sh), math.radians(14.0))
                R_world[ki] = axis_angle_to_rotmat(aa_res) @ R_hinge_w
                R_local[ki] = R_world[li].T @ R_world[ki]
                rot_aa[ki] = rotmat_to_axis_angle(R_local[ki])

            w_ft = min(vis_w(s_an), vis_w(s_toe))
            if w_ft > 0.15:
                u_ft = w[s_toe] - w[s_an]
                if float(np.linalg.norm(u_ft)) > 1e-4:
                    u_ft = u_ft / float(np.linalg.norm(u_ft))
                    # Level stance foot smoothly toward horizontal ground plane when close to floor
                    is_stance = _smoothstep(0.11, 0.03, float(w[s_an, 1]) - min_ankle_y)
                    if is_stance > 0.05:
                        u_flat = np.array([u_ft[0], -0.10, u_ft[2]], dtype=np.float32)
                        if float(np.linalg.norm(u_flat)) > 1e-4:
                            u_flat /= float(np.linalg.norm(u_flat))
                            u_ft = (1.0 - 0.65 * is_stance) * u_ft + (0.65 * is_stance) * u_flat
                    aim_joint_dir(ft_name, kn_name, u_ft, (ft_name, tb_name), max_deg=55.0, weight=0.70 * w_ft)

        # 6. Velocity-adaptive One-Euro filter in unit quaternion space (zero idle jitter, near-zero lag)
        rot_filtered = self.quat_filter.filter(rot_aa, smoothing=smoothing)
        self.prev_rot = rot_filtered.copy()
        return rot_filtered
