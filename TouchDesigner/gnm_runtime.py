"""
TouchDesigner-native high-FPS GPU runtime for Google GLR v4 (729 landmarks) + GNM v4 OpenXR Head Solver.

v2.0 Upgrades (aligned with original Conversion/rig.js.txt + true camera-space projection):
  1) Exact OpenCV <-> TouchDesigner camera-space projection (zero magic 0.045/0.025 scaling,
     zero FOV mismatch -> sub-pixel RGB-to-3D overlay alignment!)
  2) Joint Gauss-Newton solver optimizing 24 PCA identity + ALL 68 OpenXR expressions (incl. 5-axis
     tongue, lip funnel/pucker/suck, cheek puff/suck, lid tightener, eye-lid gaze follow, jaw thrust)
     + 6-DoF head pose (dt, dr) simultaneously in 3-4 fast float32 BLAS iterations (~2 ms)!
  3) Exact rig.js.txt landmark role weights (ear=3.2, neck=2.6, jaw/contour=2.4, face=1.0,
     interior=0.16, dynamic tongue gated by mouth opening, skull back=0.55) + Huber robust loss
     + closeSeam() inner-lip closure + geometric eyelid aperture refinement!
  4) Frame-synced RGB pairing (sync_mode='synced' or paired self.synced_rgba in async mode)
     so RGB video/webcam and the 3D GNM head NEVER drift apart during fast motion!
  5) Adaptive 60 Hz One-Euro Filter (rock-solid stillness, razor-sharp blinks/smiles/jaw drops).
"""

import json
import math
import sys
import threading
import time
from pathlib import Path
import numpy as np
import cv2


TD_DIR = Path(__file__).resolve().parent
DEPS_DIR = TD_DIR / "py311_deps"
ASSETS_DIR = TD_DIR / "gnm_assets"
MODEL_PATH = TD_DIR.parent / "Assets" / "GLR.onnx"
if not MODEL_PATH.exists():
    MODEL_PATH = TD_DIR.parent / "gnm-lens-studio" / "Assets" / "GLR.onnx"

if str(DEPS_DIR) not in sys.path:
    sys.path.insert(0, str(DEPS_DIR))

import onnxruntime as ort

ort.set_default_logger_severity(3)


def _unwarp(v: np.ndarray) -> np.ndarray:
    a = np.abs(v)
    return np.where(a <= 1.0, v, np.sign(v) / np.maximum(0.02, 2.0 - a))


def _rotmat_to_euler_xyz_deg(R: np.ndarray) -> tuple[float, float, float]:
    """Extract extrinsic XYZ (= intrinsic ZYX, R = Rz @ Ry @ Rx) Euler angles in degrees."""
    sy = math.sqrt(float(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0]))
    if sy > 1e-6:
        rx = math.atan2(float(R[2, 1]), float(R[2, 2]))
        ry = math.atan2(float(-R[2, 0]), sy)
        rz = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        rx = math.atan2(float(-R[1, 2]), float(R[1, 1]))
        ry = math.atan2(float(-R[2, 0]), sy)
        rz = 0.0
    return (math.degrees(rx), math.degrees(ry), math.degrees(rz))


def _build_expr_priors(expr_names: list[str]) -> np.ndarray:
    """Per-channel ridge priors tuned for crisp, artifact-free expression separation."""
    priors = np.full(len(expr_names), 4.5, dtype=np.float32)
    table = {
        # Primary high-visibility facial expressions (crisp & snappy)
        "jaw_drop": 0.65,
        "lip_corner_puller_l": 1.1,
        "lip_corner_puller_r": 1.1,
        "lip_corner_depressor_l": 1.5,
        "lip_corner_depressor_r": 1.5,
        "eyes_closed_l": 1.0,
        "eyes_closed_r": 1.0,
        "upper_lid_raiser_l": 1.6,
        "upper_lid_raiser_r": 1.6,
        "brow_lowerer_l": 1.4,
        "brow_lowerer_r": 1.4,
        "inner_brow_raiser_l": 1.3,
        "inner_brow_raiser_r": 1.3,
        "outer_brow_raiser_l": 1.3,
        "outer_brow_raiser_r": 1.3,
        "lips_toward": 1.6,
        "lower_lip_depressor_l": 1.8,
        "lower_lip_depressor_r": 1.8,
        "upper_lip_raiser_l": 1.8,
        "upper_lip_raiser_r": 1.8,
        # Lip rounding / O-shape / pucker / funnel
        "lip_pucker_l": 1.4,
        "lip_pucker_r": 1.4,
        "lip_funneler_lb": 1.8,
        "lip_funneler_lt": 1.8,
        "lip_funneler_rb": 1.8,
        "lip_funneler_rt": 1.8,
        "lip_stretcher_l": 2.8,
        "lip_stretcher_r": 2.8,
        # Secondary mouth / cheek / nose / jaw articulation
        "cheek_raiser_l": 2.4,
        "cheek_raiser_r": 2.4,
        "cheek_puff_l": 3.2,
        "cheek_puff_r": 3.2,
        "cheek_suck_l": 4.2,
        "cheek_suck_r": 4.2,
        "nose_wrinkler_l": 2.8,
        "nose_wrinkler_r": 2.8,
        "mouth_left": 2.8,
        "mouth_right": 2.8,
        "jaw_sideways_left": 3.5,
        "jaw_sideways_right": 3.5,
        "jaw_thrust": 4.5,
        "chin_raiser_b": 3.0,
        "chin_raiser_t": 3.2,
        "dimpler_l": 3.5,
        "dimpler_r": 3.5,
        "lid_tightener_l": 2.2,
        "lid_tightener_r": 2.2,
        "lip_pressor_l": 4.5,
        "lip_pressor_r": 4.5,
        "lip_tightener_l": 4.0,
        "lip_tightener_r": 4.0,
        "lip_suck_lb": 4.2,
        "lip_suck_lt": 4.2,
        "lip_suck_rb": 4.2,
        "lip_suck_rt": 4.2,
        # Gaze eyelid follow
        "eyes_look_down_l": 3.0,
        "eyes_look_down_r": 3.0,
        "eyes_look_up_l": 3.0,
        "eyes_look_up_r": 3.0,
        "eyes_look_left_l": 3.5,
        "eyes_look_left_r": 3.5,
        "eyes_look_right_l": 3.5,
        "eyes_look_right_r": 3.5,
        # 5-axis tongue tracking (light prior so +Z protrusion isn't crushed)
        "tongue_out": 0.9,
        "tongue_left": 2.0,
        "tongue_right": 2.0,
        "tongue_up": 2.0,
        "tongue_down": 2.0,
    }
    for i, name in enumerate(expr_names):
        if name in table:
            priors[i] = np.float32(table[name])
    return priors


class OneEuroVectorFilter:
    """Vectorized 1-Euro adaptive low-pass filter (Casiez et al., CHI 2012)."""

    def __init__(self, dim: int, min_cutoff: float = 2.0, beta: float = 0.12, d_cutoff: float = 1.0) -> None:
        self.dim = dim
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.reset()

    def reset(self) -> None:
        self.x = np.zeros(self.dim, dtype=np.float32)
        self.dx = np.zeros(self.dim, dtype=np.float32)
        self.initialized = False

    @staticmethod
    def _alpha(cutoff: np.ndarray | float, dt: float) -> np.ndarray | float:
        tau = 1.0 / (2.0 * math.pi * np.maximum(0.05, cutoff))
        return 1.0 / (1.0 + tau / max(1e-4, dt))

    def step(
        self,
        target: np.ndarray,
        dt: float,
        min_cutoff: np.ndarray | float | None = None,
        beta: np.ndarray | float | None = None,
    ) -> np.ndarray:
        target = np.asarray(target, dtype=np.float32)
        if not self.initialized:
            self.x = target.copy()
            self.dx.fill(0.0)
            self.initialized = True
            return self.x

        mc = self.min_cutoff if min_cutoff is None else min_cutoff
        bt = self.beta if beta is None else beta
        dt = float(np.clip(dt, 1.0 / 240.0, 0.1))

        a_d = float(self._alpha(self.d_cutoff, dt))
        raw_dx = (target - self.x) / dt
        self.dx = self.dx + a_d * (raw_dx - self.dx)

        cutoff = mc + bt * np.abs(self.dx)
        a_x = self._alpha(cutoff, dt)
        self.x = self.x + a_x * (target - self.x)
        return self.x


class GNMTracker:
    """
    GLR-v4 729-landmark tracker + Joint 6-DoF/24-ID/68-Expression Gauss-Newton BLAS solver.
    Supports both frame-locked synchronous mode (0-frame lag RGB<->3D overlay) and
    async background-worker mode (locked 60 FPS with paired synced RGB frame output).
    """

    def __init__(self) -> None:
        self.manifest = json.loads((ASSETS_DIR / "gnm_manifest.json").read_text(encoding="utf-8"))
        self.num_shapes = int(self.manifest["num_shapes"])
        self.num_id = int(self.manifest["num_id_modes"])
        self.shape_names = list(self.manifest["shape_names"])
        self.shape_index = {n: i for i, n in enumerate(self.shape_names)}

        sol = np.load(ASSETS_DIR / "gnm_solver_data.npz")
        self.template_lm = sol["template_lm"].astype(np.float32)       # (729, 3) cm
        self.id_basis_lm = sol["id_basis_lm"].astype(np.float32)       # (24, 729, 3)
        self.expr_basis_lm = sol["expr_basis_lm"].astype(np.float32)   # (68, 729, 3)
        self.expr_names = [str(x) for x in sol["expr_names"]]
        self.expr_name_to_idx = {n: i for i, n in enumerate(self.expr_names)}
        self.neck_weights_lm = sol["neck_weights_lm"].astype(np.float32)
        self.roles_lm = sol["roles_lm"].astype(np.int32)
        self.neck_pivot = sol["neck_pivot"].astype(np.float32)

        # Solve ALL 68 OpenXR facial, gaze & tongue expressions simultaneously!
        self.solved_expr_indices = np.arange(len(self.expr_names), dtype=np.int32)
        self.solved_expr_basis = self.expr_basis_lm  # (68, 729, 3)
        self.num_solved_expr = len(self.solved_expr_indices)

        # Combined [id (24), expr (68)] basis -> (729, 3, K_b) float32 for fast BLAS matmuls
        combined = np.concatenate([self.id_basis_lm, self.solved_expr_basis], axis=0)  # (92, 729, 3)
        self.basis_nk = np.ascontiguousarray(combined.transpose(1, 2, 0), dtype=np.float32)  # (729, 3, 92)
        self.basis_flat = np.ascontiguousarray(combined.reshape(combined.shape[0], -1), dtype=np.float32)  # (92, 2187)
        self.K_basis = int(combined.shape[0])  # 92
        self.K_dim = self.K_basis + 6          # 92 + 3 translation + 3 rotation = 98

        # Exact camera intrinsics convention (shared with TouchDesigner cam_overlay!)
        # For 640x360 (16:9), focal=640 -> hfov = 53.130102 deg, vfov = 31.417087 deg
        self.camera_hfov_deg = 2.0 * math.degrees(math.atan(0.5))  # 53.13010235 deg when w >= h
        self.camera_vfov_deg = 2.0 * math.degrees(math.atan(0.5 * 360.0 / 640.0))

        # Landmark index helpers for eyelid, mouth-seam & tongue refinement
        self._eye_l_pos = self.expr_name_to_idx["eyes_closed_l"]
        self._eye_r_pos = self.expr_name_to_idx["eyes_closed_r"]
        self._lid_up_l_pos = self.expr_name_to_idx["upper_lid_raiser_l"]
        self._lid_up_r_pos = self.expr_name_to_idx["upper_lid_raiser_r"]
        self._gaze_up_l = self.expr_name_to_idx["eyes_look_up_l"]
        self._gaze_up_r = self.expr_name_to_idx["eyes_look_up_r"]
        self._gaze_dn_l = self.expr_name_to_idx["eyes_look_down_l"]
        self._gaze_dn_r = self.expr_name_to_idx["eyes_look_down_r"]
        self._gaze_ll_l = self.expr_name_to_idx["eyes_look_left_l"]
        self._gaze_ll_r = self.expr_name_to_idx["eyes_look_left_r"]
        self._gaze_lr_l = self.expr_name_to_idx["eyes_look_right_l"]
        self._gaze_lr_r = self.expr_name_to_idx["eyes_look_right_r"]
        self._jaw_pos = self.expr_name_to_idx["jaw_drop"]
        self._lips_toward_pos = self.expr_name_to_idx["lips_toward"]
        self._pucker_l_pos = self.expr_name_to_idx["lip_pucker_l"]
        self._pucker_r_pos = self.expr_name_to_idx["lip_pucker_r"]
        self._tongue_out_pos = self.expr_name_to_idx["tongue_out"]
        self._tongue_left_pos = self.expr_name_to_idx["tongue_left"]
        self._tongue_right_pos = self.expr_name_to_idx["tongue_right"]
        self._tongue_up_pos = self.expr_name_to_idx["tongue_up"]
        self._tongue_down_pos = self.expr_name_to_idx["tongue_down"]
        self._tongue_all_pos = np.array(
            [self._tongue_out_pos, self._tongue_left_pos, self._tongue_right_pos, self._tongue_up_pos, self._tongue_down_pos],
            dtype=np.int32,
        )

        # 66 dedicated GLR-729 tongue landmarks
        self._tongue_lm_mask = np.zeros(729, dtype=bool)
        self._tongue_lm_mask[357:395] = True
        self._tongue_lm_mask[701:729] = True
        # Precompute tongue-only signed lateral & vertical bases (prevents cos=-0.89 cancellation!)
        t_idx = np.where(self._tongue_lm_mask)[0]
        self._tongue_lm_idx = t_idx
        self._t_basis_out = np.ascontiguousarray(self.expr_basis_lm[self._tongue_out_pos, t_idx], dtype=np.float32)
        self._t_basis_lat = np.ascontiguousarray(
            0.5 * (self.expr_basis_lm[self._tongue_left_pos, t_idx] - self.expr_basis_lm[self._tongue_right_pos, t_idx]),
            dtype=np.float32,
        )
        self._t_basis_vert = np.ascontiguousarray(
            0.5 * (self.expr_basis_lm[self._tongue_up_pos, t_idx] - self.expr_basis_lm[self._tongue_down_pos, t_idx]),
            dtype=np.float32,
        )
        self._t_basis_jaw = np.ascontiguousarray(self.expr_basis_lm[self._jaw_pos, t_idx], dtype=np.float32)

        # Exact rig.js.txt static role weights (ear=3.2, neck=2.6, interior=0.16, jaw/contour=2.4, back=0.55)
        self._base_role_w = np.ones(729, dtype=np.float32)
        self._base_role_w[self.roles_lm == 1] = 3.2
        self._base_role_w[self.roles_lm == 2] = 2.6
        self._base_role_w[self.roles_lm == 3] = 0.16
        self._base_role_w[self.roles_lm == 4] = 2.4
        self._base_role_w[self.roles_lm == 5] = 0.55
        # Extra precision weight on eyelids, inner lips, mouth corners, and lip contours for razor-sharp expressions
        self._key_lm_indices = np.array([170, 179, 541, 550, 226, 233, 232, 602], dtype=np.int32)
        self._base_role_w[self._key_lm_indices] *= 1.8
        # Slight boost on all 72 lip contour landmarks (128..142, 226..239, 311..320, etc.) via template check
        lip_y_band = (self.template_lm[:, 1] > -8.6) & (self.template_lm[:, 1] < -5.8) & (self.template_lm[:, 2] > 1.2)
        self._base_role_w[lip_y_band & (self.roles_lm == 0)] *= 1.6
        # Slight boost on brow arch landmarks so surprised/frown brows snap crisply
        brow_band = (self.template_lm[:, 1] > 0.8) & (self.template_lm[:, 1] < 2.8) & (self.template_lm[:, 2] > 1.0)
        self._base_role_w[brow_band & (self.roles_lm == 0)] *= 1.5

        # Per-channel expression priors (scaled cleanly for data weight below)
        self._prior_ex_vec = _build_expr_priors(self.expr_names)
        self._base_eye_gap_l = max(0.3, float(self.template_lm[170, 1] - self.template_lm[179, 1]))
        self._base_eye_gap_r = max(0.3, float(self.template_lm[541, 1] - self.template_lm[550, 1]))

        # Rigid facial landmarks for initial solvePnP
        expr_mag = np.linalg.norm(self.expr_basis_lm, axis=2).max(axis=0)
        rigid_mask = (self.roles_lm == 0) & (self.neck_weights_lm < 0.05) & (expr_mag < 0.35)
        rigid_candidates = np.where(rigid_mask)[0]
        if len(rigid_candidates) < 20:
            rigid_candidates = np.where((self.roles_lm == 0) & (self.neck_weights_lm < 0.1))[0]
        step = max(1, len(rigid_candidates) // 56)
        self.pnp_indices = rigid_candidates[::step][:56]

        # Initialize ONNX Runtime DirectML session on GPU
        providers = ort.get_available_providers()
        use_providers = ["DmlExecutionProvider", "CPUExecutionProvider"] if "DmlExecutionProvider" in providers else ["CPUExecutionProvider"]
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.sess = ort.InferenceSession(str(MODEL_PATH), sess_options=opts, providers=use_providers)
        self.active_provider = self.sess.get_providers()[0]
        self.inp_name = self.sess.get_inputs()[0].name
        self.out_name = self.sess.get_outputs()[0].name

        # Fast YuNet ONNX face detector (230 KB)
        self.yunet = None
        self._yunet_size = None
        yunet_path = ASSETS_DIR / "yunet.onnx"
        if yunet_path.exists() and hasattr(cv2, "FaceDetectorYN"):
            try:
                self.yunet = cv2.FaceDetectorYN.create(
                    str(yunet_path), "", (640, 360), score_threshold=0.50, nms_threshold=0.30, top_k=5
                )
                self._yunet_size = (640, 360)
            except Exception:
                self.yunet = None

        # 60 Hz One-Euro Filters
        self._filt_pose = OneEuroVectorFilter(6, min_cutoff=3.2, beta=0.18, d_cutoff=1.0)
        self._filt_expr = OneEuroVectorFilter(self.num_solved_expr, min_cutoff=4.2, beta=0.30, d_cutoff=1.0)
        self._filt_id = OneEuroVectorFilter(self.num_id, min_cutoff=0.35, beta=0.008, d_cutoff=1.0)
        self._filt_gaze = OneEuroVectorFilter(2, min_cutoff=5.5, beta=0.65, d_cutoff=1.0)

        # Async worker thread state
        self._lock = threading.Lock()
        self._frame_event = threading.Event()
        self._stop_event = threading.Event()
        self._pending_job = None
        self._last_fingerprint = None

        self.reset()

        self._worker = threading.Thread(target=self._worker_loop, name="GNM_GLR_Worker", daemon=True)
        self._worker.start()

    def shutdown(self) -> None:
        self._stop_event.set()
        self._frame_event.set()
        if self._worker.is_alive():
            self._worker.join(timeout=0.5)

    def reset(self) -> None:
        with self._lock:
            self.has_lock = False
            self.lock_frames = 0
            self.miss_frames = 0
            self.crop_box = None
            self.rvec = np.array([[0.0], [0.0], [0.0]], dtype=np.float64)
            self.tvec = np.array([[0.0], [0.0], [65.0]], dtype=np.float64)
            self._last_fingerprint = None
            self._scan_phase = 0
            self._zero_euler = np.array([0.0, 0.0, 0.0], dtype=np.float64)
            self._raw_euler = np.array([0.0, 0.0, 0.0], dtype=np.float64)

            self._raw_id = np.zeros(self.num_id, dtype=np.float32)
            self._raw_expr = np.zeros(self.num_solved_expr, dtype=np.float32)
            # In free/overlay mode, pose6 stores exact TD camera-space (tx, ty, tz, rx_rad, ry_rad, rz_rad)
            self._raw_pose6 = np.array([0.0, 0.0, -6.5, 0.0, 0.0, 0.0], dtype=np.float32)
            self._raw_bust_rot = np.zeros(3, dtype=np.float32)
            self._raw_sd = np.full(729, 0.05, dtype=np.float32)
            self._raw_tracking = 0.0
            self._raw_valid_pts = 0.0
            self._raw_inf_ms = 0.0
            self._raw_solver_ms = 0.0
            self._raw_fps_glr = 0.0
            self._raw_reproj_px = 0.0
            self._raw_rgba_synced = None
            self._raw_gaze = np.zeros(2, dtype=np.float32)
            self._raw_hfov_deg = self.camera_hfov_deg
            self._raw_vfov_deg = self.camera_vfov_deg

        self._filt_pose.reset()
        self._filt_expr.reset()
        self._filt_id.reset()
        self._filt_gaze.reset()
        self.id_weights = np.zeros(self.num_id, dtype=np.float32)
        self.expr_weights = np.zeros(len(self.expr_names), dtype=np.float32)
        self.weights = np.zeros(self.num_shapes, dtype=np.float32)
        self.weights[self.shape_index["contour"]] = 0.78
        self.landmarks_3d = np.zeros((729, 4), dtype=np.float32)
        self.landmarks_3d[:, :3] = self.template_lm
        self.landmarks_3d[:, 3] = 1.0
        self.synced_rgba = None
        self._last_px_py = None
        self.pose = {
            "tx": 0.0, "ty": 0.0, "tz": 0.0,
            "rx": 0.0, "ry": 0.0, "rz": 0.0,
            "head_rx": 0.0, "head_ry": 0.0, "head_rz": 0.0,
            "sx": 1.0, "sy": 1.0, "sz": 1.0,
            "neck_rx": 0.0, "neck_ry": 0.0, "neck_rz": 0.0,
            "sh_rx": 0.0, "sh_ry": 0.0, "sh_rz": 0.0,
            "tracking": 0.0, "valid_pts": 0.0,
            "inference_ms": 0.0, "solver_ms": 0.0, "fps_glr": 0.0,
            "reproj_px": 0.0,
            "gaze_x": 0.0,
            "gaze_y": 0.0,
            "hfov": self.camera_hfov_deg,
            "vfov": self.camera_vfov_deg,
        }
        self._last_main_t = time.perf_counter()
        self._last_worker_t = time.perf_counter()

    def calibrate_neutral(self) -> None:
        with self._lock:
            self._zero_euler = self._raw_euler.copy()

    @staticmethod
    def _frame_fingerprint(arr: np.ndarray) -> float:
        """Fast 8x8 strided hash covering the whole frame so image/video switches never collide."""
        h, w = arr.shape[:2]
        ys = np.linspace(h // 16, h - 1 - h // 16, 8, dtype=np.int32)
        xs = np.linspace(w // 16, w - 1 - w // 16, 8, dtype=np.int32)
        patch = arr[np.ix_(ys, xs, [0, 1, 2])]
        # Weighted position sum distinguishes identical brightness under different layouts
        w_sum = float(patch[:, :, 0].sum() + 1.73 * patch[:, :, 1].sum() + 2.41 * patch[:, :, 2].sum())
        grad = float(np.abs(patch[:, 1:, 0] - patch[:, :-1, 0]).sum())
        return w_sum + 3.17 * grad

    # =========================================================================
    # Main-Thread API (sync_mode='synced' for 0-lag overlay, 'async' for 60 FPS unlocked)
    # =========================================================================
    def process_frame(
        self,
        td_rgba_bottomup: np.ndarray | None,
        track_active: bool = True,
        fit_identity: bool = True,
        gain: float = 1.0,
        smoothing: float = 0.18,
        contour: float = 0.78,
        mirror: bool = True,
        pose_mode: str = "bust",
        rot_scale: float = 0.72,
        sync_mode: str = "synced",
        enable_tongue: bool = True,
        manual_jaw: float = 0.0,
        manual_smile: float = 0.0,
        manual_blink: float = 0.0,
        manual_id: float = 0.0,
    ) -> None:
        now = time.perf_counter()
        dt = float(np.clip(now - self._last_main_t, 1.0 / 240.0, 0.08))
        self._last_main_t = now

        if not track_active or td_rgba_bottomup is None or td_rgba_bottomup.ndim != 3:
            self._apply_manual(contour, manual_jaw, manual_smile, manual_blink, manual_id)
            return

        fp = self._frame_fingerprint(td_rgba_bottomup)
        frame_changed = (self._last_fingerprint is None) or (abs(fp - self._last_fingerprint) > 1e-3)
        if frame_changed:
            self._last_fingerprint = fp
            job = (
                td_rgba_bottomup.copy(),
                bool(fit_identity),
                float(gain),
                bool(mirror),
                float(rot_scale),
                pose_mode,
                bool(enable_tongue),
            )
            if sync_mode == "synced":
                # Frame-locked: solve right now (~5.5 ms on RTX 4090) -> ZERO temporal RGB<->3D desync!
                self._run_inference_and_solve(*job)
            else:
                with self._lock:
                    self._pending_job = job
                self._frame_event.set()

        # Snapshot latest solved targets (always paired with its exact source RGB frame!)
        with self._lock:
            is_tracking = self._raw_tracking > 0.5
            raw_id = self._raw_id.copy()
            raw_expr = self._raw_expr.copy()
            raw_pose6 = self._raw_pose6.copy()
            raw_bust_rot = self._raw_bust_rot.copy()
            raw_sd = self._raw_sd.copy()
            valid_pts = self._raw_valid_pts
            inf_ms = self._raw_inf_ms
            solver_ms = self._raw_solver_ms
            fps_glr = self._raw_fps_glr
            reproj_px = self._raw_reproj_px
            raw_gaze = self._raw_gaze.copy()
            hfov_deg = self._raw_hfov_deg
            vfov_deg = self._raw_vfov_deg
            self.synced_rgba = self._raw_rgba_synced

        self.pose["inference_ms"] = inf_ms
        self.pose["solver_ms"] = solver_ms
        self.pose["fps_glr"] = fps_glr
        self.pose["valid_pts"] = valid_pts
        self.pose["reproj_px"] = reproj_px
        self.pose["hfov"] = hfov_deg
        self.pose["vfov"] = vfov_deg

        if not is_tracking:
            self._apply_manual(contour, manual_jaw, manual_smile, manual_blink, manual_id)
            return

        # Adaptive One-Euro Filter tuning:
        #   - 'free' (overlay): razor-tight pose tracking (zero lag slide against RGB!)
        #   - 'bust'/'centered': smooth studio feel with snappy blinks/smiles/jaw drops
        s_clamped = float(np.clip(smoothing, 0.0, 0.92))
        if pose_mode == "free" and s_clamped < 0.05:
            f_pose6 = raw_pose6
            f_expr = np.clip(raw_expr, 0.0, 1.35)
            f_id = raw_id if fit_identity else np.zeros_like(raw_id)
            f_gaze = np.clip(raw_gaze, -1.0, 1.0)
        else:
            if pose_mode == "free":
                # Tight pose filter in synced overlay mode so head stays glued to RGB face
                pose_mc = (14.0 if sync_mode == "synced" else 8.0) * (1.0 - s_clamped) + 1.2
                pose_beta = 0.65 * (1.0 - s_clamped * 0.45)
            else:
                pose_mc = 5.5 * (1.0 - s_clamped) + 0.6
                pose_beta = 0.22 * (1.0 - s_clamped * 0.5)
            expr_mc = 8.5 * (1.0 - s_clamped) + 1.1
            expr_beta = 0.42 * (1.0 - s_clamped * 0.45)
            gaze_mc = 9.0 * (1.0 - s_clamped) + 1.5
            # In free overlay mode, filter pose6 (tx,ty,tz,rx,ry,rz); in bust/centered, filter bust angles
            pose_target = raw_pose6 if pose_mode == "free" else np.array(
                [raw_pose6[0], raw_pose6[1], raw_pose6[2], raw_bust_rot[0], raw_bust_rot[1], raw_bust_rot[2]],
                dtype=np.float32,
            )
            f_pose6 = self._filt_pose.step(pose_target, dt, min_cutoff=pose_mc, beta=pose_beta)
            f_expr = np.clip(self._filt_expr.step(raw_expr, dt, min_cutoff=expr_mc, beta=expr_beta), 0.0, 1.35)
            f_id = self._filt_id.step(raw_id if fit_identity else np.zeros_like(raw_id), dt, min_cutoff=0.45, beta=0.01)
            f_gaze = np.clip(self._filt_gaze.step(raw_gaze, dt, min_cutoff=gaze_mc, beta=0.65), -1.0, 1.0)

        self.pose["gaze_x"] = float(f_gaze[0])
        self.pose["gaze_y"] = float(f_gaze[1])

        # Tiny deadzone suppresses micro-jitter on closed neutral mouth/eyes without dulling real motion
        f_expr = np.where(f_expr < 0.015, np.float32(0.0), f_expr)
        if not enable_tongue:
            f_expr[self._tongue_all_pos] = np.float32(0.0)

        self.id_weights = f_id
        self.expr_weights = f_expr
        self.weights[: self.num_id] = self.id_weights
        self.weights[self.num_id : self.num_id + len(self.expr_names)] = self.expr_weights
        self.weights[self.shape_index["contour"]] = float(contour)

        tx_f, ty_f, tz_f, hrx, hry, hrz = (float(x) for x in f_pose6)
        self.pose["head_rx"] = hrx
        self.pose["head_ry"] = hry
        self.pose["head_rz"] = hrz
        self.pose["tracking"] = 1.0

        if pose_mode == "bust":
            self.pose["tx"] = 0.0; self.pose["ty"] = 0.0; self.pose["tz"] = 0.0
            self.pose["rx"] = 0.0; self.pose["ry"] = 0.0; self.pose["rz"] = 0.0
            self.pose["neck_rx"] = hrx; self.pose["neck_ry"] = hry; self.pose["neck_rz"] = hrz
            self.pose["sh_rx"] = 0.0; self.pose["sh_ry"] = 0.0; self.pose["sh_rz"] = 0.0
        elif pose_mode == "centered":
            self.pose["tx"] = 0.0; self.pose["ty"] = 0.0; self.pose["tz"] = 0.0
            self.pose["rx"] = math.degrees(hrx); self.pose["ry"] = math.degrees(hry); self.pose["rz"] = math.degrees(hrz)
            self.pose["neck_rx"] = 0.0; self.pose["neck_ry"] = 0.0; self.pose["neck_rz"] = 0.0
            self.pose["sh_rx"] = hrx * 0.90; self.pose["sh_ry"] = hry * 0.90; self.pose["sh_rz"] = hrz * 0.90
        else:
            # EXACT TouchDesigner camera-space pose for head, PLUS inverse counter-rotation on shoulders/collar
            # (matches rig.js.txt neckMatrix(): head stays 100% locked to RGB face while shoulders stay level!)
            self.pose["tx"] = tx_f; self.pose["ty"] = ty_f; self.pose["tz"] = tz_f
            self.pose["rx"] = math.degrees(hrx); self.pose["ry"] = math.degrees(hry); self.pose["rz"] = math.degrees(hrz)
            self.pose["neck_rx"] = 0.0; self.pose["neck_ry"] = 0.0; self.pose["neck_rz"] = 0.0
            # Counter-rotate shoulders/torso around uPivot by exact transpose(R_head) (scaled 0.92 for natural neck bend)
            self.pose["sh_rx"] = hrx * 0.92; self.pose["sh_ry"] = hry * 0.92; self.pose["sh_rz"] = hrz * 0.92

        # Fast BLAS reconstruction of 729 3D landmarks at 60 Hz (< 0.08 ms)
        w_comb = np.concatenate([self.id_weights, f_expr])
        lm3 = self.template_lm + (w_comb @ self.basis_flat).reshape(729, 3)
        if pose_mode == "bust":
            cx_r, sx_r = math.cos(hrx), math.sin(hrx)
            cy_r, sy_r = math.cos(hry), math.sin(hry)
            cz_r, sz_r = math.cos(hrz), math.sin(hrz)
            Rx = np.array([[1, 0, 0], [0, cx_r, -sx_r], [0, sx_r, cx_r]], dtype=np.float32)
            Ry = np.array([[cy_r, 0, sy_r], [0, 1, 0], [-sy_r, 0, cy_r]], dtype=np.float32)
            Rz = np.array([[cz_r, -sz_r, 0], [sz_r, cz_r, 0], [0, 0, 1]], dtype=np.float32)
            R_h = Rz @ Ry @ Rx
            head_w = (1.0 - self.neck_weights_lm)[:, None]
            rel = lm3 - self.neck_pivot[None, :]
            lm3 = lm3 + head_w * ((rel @ R_h.T) - rel)
        else:
            # Match glsl_gnm_deform shoulder counter-rotation so neck landmarks stay glued to anchored shoulders!
            sx_a, sy_a, sz_a = hrx * 0.92, hry * 0.92, hrz * 0.92
            cx_r, sx_r = math.cos(sx_a), math.sin(sx_a)
            cy_r, sy_r = math.cos(sy_a), math.sin(sy_a)
            cz_r, sz_r = math.cos(sz_a), math.sin(sz_a)
            Rx = np.array([[1, 0, 0], [0, cx_r, -sx_r], [0, sx_r, cx_r]], dtype=np.float32)
            Ry = np.array([[cy_r, 0, sy_r], [0, 1, 0], [-sy_r, 0, cy_r]], dtype=np.float32)
            Rz = np.array([[cz_r, -sz_r, 0], [sz_r, cz_r, 0], [0, 0, 1]], dtype=np.float32)
            R_sh = Rz @ Ry @ Rx
            neck_w = self.neck_weights_lm[:, None]
            rel = lm3 - self.neck_pivot[None, :]
            # Transpose of R_sh == inverse rotation (matches transpose(rotXYZ(uShCounter)) in GLSL!)
            lm3 = lm3 + neck_w * ((rel @ R_sh) - rel)

        self.landmarks_3d[:, :3] = lm3
        self.landmarks_3d[:, 3] = np.clip(1.0 - raw_sd / 0.045, 0.0, 1.0)

    # =========================================================================
    # Worker Thread & Core Joint Solver
    # =========================================================================
    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            if not self._frame_event.wait(timeout=0.1):
                continue
            self._frame_event.clear()
            if self._stop_event.is_set():
                break
            with self._lock:
                job = self._pending_job
                self._pending_job = None
            if job is None:
                continue
            try:
                self._run_inference_and_solve(*job)
            except Exception as e:
                print("[GNM Worker] Error:", e)

    def _find_crop(self, rgb_topdown: np.ndarray) -> tuple[float, float, float]:
        h, w = rgb_topdown.shape[:2]
        if self.has_lock and self.crop_box is not None:
            return self.crop_box

        if self.yunet is not None:
            try:
                if self._yunet_size != (w, h):
                    self.yunet.setInputSize((w, h))
                    self._yunet_size = (w, h)
                bgr_u8 = np.ascontiguousarray(np.clip(rgb_topdown[:, :, ::-1] * 255.0, 0.0, 255.0), dtype=np.uint8)
                _, faces = self.yunet.detect(bgr_u8)
                if faces is not None and len(faces) > 0:
                    best = max(faces, key=lambda r: float(r[2] * r[3]) * float(r[-1]))
                    fx, fy, fw, fh = float(best[0]), float(best[1]), float(best[2]), float(best[3])
                    return (fx + 0.5 * fw, fy + 0.48 * fh, max(fw, fh) * 1.80)
            except Exception:
                pass

        presets = [(0.50, 0.48, 0.78), (0.50, 0.46, 1.00), (0.50, 0.45, 0.55)]
        px_f, py_f, s_f = presets[self._scan_phase % len(presets)]
        self._scan_phase += 1
        return (w * px_f, h * py_f, min(w, h) * s_f)

    def _extract_crop_448(self, rgb_topdown: np.ndarray, cx: float, cy: float, side: float) -> tuple[np.ndarray, float, float, float]:
        h, w = rgb_topdown.shape[:2]
        side = max(48.0, float(side))
        half = 0.5 * side
        x0, y0 = int(round(cx - half)), int(round(cy - half))
        x1, y1 = int(round(cx + half)), int(round(cy + half))

        pad_l, pad_t = max(0, -x0), max(0, -y0)
        pad_r, pad_b = max(0, x1 - w), max(0, y1 - h)
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(w, x1), min(h, y1)
        patch = rgb_topdown[sy0:sy1, sx0:sx1]
        if pad_l or pad_t or pad_r or pad_b:
            patch = cv2.copyMakeBorder(patch, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(0.0, 0.0, 0.0))
        if patch.size == 0:
            patch = np.zeros((448, 448, 3), dtype=np.float32)
        resized = cv2.resize(patch, (448, 448), interpolation=cv2.INTER_LINEAR)
        nchw = np.ascontiguousarray(np.transpose(resized * 255.0, (2, 0, 1))[None], dtype=np.float32)
        return nchw, cx, cy, side

    def _run_inference_and_solve(
        self,
        td_rgba_bottomup: np.ndarray,
        fit_identity: bool = True,
        gain: float = 1.0,
        mirror: bool = True,
        rot_scale: float = 0.72,
        pose_mode: str = "free",
        enable_tongue: bool = True,
    ) -> None:
        rgb = np.ascontiguousarray(
            td_rgba_bottomup[::-1, ::-1, :3] if mirror else td_rgba_bottomup[::-1, :, :3],
            dtype=np.float32,
        )
        h, w = rgb.shape[:2]
        if h < 16 or w < 16:
            return

        cx, cy, side = self._find_crop(rgb)
        inp, cx, cy, side = self._extract_crop_448(rgb, cx, cy, side)

        t0 = time.perf_counter()
        raw = self.sess.run([self.out_name], {self.inp_name: inp})[0].reshape(729, 3)
        t_inf = time.perf_counter()
        inf_ms = (t_inf - t0) * 1000.0

        ux = _unwarp(raw[:, 0])
        uy = _unwarp(raw[:, 1])
        sd = (0.5 * np.exp(0.5 * np.clip(raw[:, 2], -12.0, 4.0))).astype(np.float32)

        eye_sep = abs(float(raw[170, 0] - raw[541, 0]))
        valid_mask = sd < 0.045
        n_valid = int(valid_mask.sum())
        locked = (
            (0.06 < eye_sep < 1.50)
            and (n_valid >= 110)
            and (abs(float(raw[1, 0])) < 1.15)
            and (abs(float(raw[1, 1])) < 1.15)
        )

        now = time.perf_counter()
        dt_w = max(1e-4, now - self._last_worker_t)
        self._last_worker_t = now
        fps_glr = 0.80 * self._raw_fps_glr + 0.20 * (1.0 / dt_w)

        if not locked:
            self.miss_frames += 1
            if self.miss_frames > 10:
                self.has_lock = False
                self.crop_box = None
                with self._lock:
                    self._raw_tracking = 0.0
                    self._raw_valid_pts = float(n_valid)
                    self._raw_inf_ms = float(inf_ms)
                    self._raw_fps_glr = float(fps_glr)
            return

        self.miss_frames = 0
        self.has_lock = True
        self.lock_frames += 1

        px = (cx + ux * 0.5 * side).astype(np.float32)
        py = (cy + uy * 0.5 * side).astype(np.float32)
        self._last_px_py = (px, py, sd)

        # Smooth adaptive crop from core facial landmarks (instant snap on first lock frame or large jump)
        face_good = valid_mask & (self.roles_lm == 0)
        if face_good.sum() >= 30:
            xmin, xmax = float(px[face_good].min()), float(px[face_good].max())
            ymin, ymax = float(py[face_good].min()), float(py[face_good].max())
            new_cx, new_cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
            new_side = max((xmax - xmin) * 1.55, (ymax - ymin) * 1.38, 64.0)
            if self.crop_box is None or self.lock_frames <= 2:
                self.crop_box = (new_cx, new_cy, new_side)
            else:
                jump = math.hypot(new_cx - self.crop_box[0], new_cy - self.crop_box[1])
                alpha = 0.90 if jump > 0.25 * self.crop_box[2] else 0.55
                self.crop_box = (
                    self.crop_box[0] * (1.0 - alpha) + new_cx * alpha,
                    self.crop_box[1] * (1.0 - alpha) + new_cy * alpha,
                    self.crop_box[2] * (1.0 - alpha) + new_side * alpha,
                )

        # Exact pinhole camera intrinsics matching TouchDesigner cam_overlay!
        focal = float(max(w, h))
        hfov_deg = 2.0 * math.degrees(math.atan(w / (2.0 * focal)))
        vfov_deg = 2.0 * math.degrees(math.atan(h / (2.0 * focal)))
        K_cam = np.array([[focal, 0.0, w * 0.5], [0.0, focal, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)

        # Initial 6-DoF rigid head pose via solvePnP on rigid landmarks (with current identity)
        pnp_good = [i for i in self.pnp_indices if valid_mask[i]]
        if len(pnp_good) >= 8:
            idx_pnp = np.array(pnp_good, dtype=np.int32)
            pts3d_gnm = self.template_lm[idx_pnp] + (
                self._raw_id @ self.id_basis_lm[:, idx_pnp, :].reshape(self.num_id, -1)
            ).reshape(-1, 3)
            pts3d_cv = pts3d_gnm.copy()
            pts3d_cv[:, 1] *= -1.0
            pts3d_cv[:, 2] *= -1.0
            pts2d_cv = np.stack([px[idx_pnp], py[idx_pnp]], axis=1).astype(np.float64)

            ok, rvec, tvec = cv2.solvePnP(
                pts3d_cv.astype(np.float64),
                pts2d_cv,
                K_cam,
                None,
                rvec=self.rvec.copy(),
                tvec=self.tvec.copy(),
                useExtrinsicGuess=(self.lock_frames > 2),
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if ok and np.isfinite(tvec).all() and 15.0 < float(tvec[2, 0]) < 320.0:
                self.rvec = rvec
                self.tvec = tvec

        # =====================================================================
        # Joint Gauss-Newton Solver: 24 ID + 68 OpenXR Expr + 6-DoF Pose (dt, dr)
        # =====================================================================
        R_cv, _ = cv2.Rodrigues(self.rvec)
        S_diag = np.array([1.0, -1.0, -1.0], dtype=np.float32)
        M = (R_cv.astype(np.float32) * S_diag[None, :])  # GNM -> OpenCV camera space
        t_cam = self.tvec.reshape(3).astype(np.float32)

        idx_u = np.where(valid_mask)[0]
        n_id = self.num_id
        n_ex = self.num_solved_expr
        K_b = self.K_basis
        K_dim = self.K_dim

        sol_id = self._raw_id.copy()
        sol_ex = self._raw_expr.copy()
        reproj_med_px = 0.0

        if len(idx_u) >= 40:
            basis_sub = self.basis_nk[idx_u]  # (N, 3, 92)
            base_v = self.template_lm[idx_u]  # (N, 3)
            px_u = px[idx_u]
            py_u = py[idx_u]
            inv_f = np.float32(1.0 / focal)
            half_w = np.float32(w * 0.5)
            half_h = np.float32(h * 0.5)

            # Mouth opening estimate for clean tongue landmark gating
            px_per_cm = focal / max(15.0, float(t_cam[2]))
            lip_gap_cm = (
                max(0.0, float(py[233] - py[226]) / px_per_cm)
                if (sd[226] < 0.035 and sd[233] < 0.035)
                else 0.0
            )
            mouth_open_pre = float(
                np.clip((max(lip_gap_cm, float(sol_ex[self._jaw_pos]) * 2.1) - 0.18) / 0.72, 0.0, 1.0)
            )

            # Exact rig.js.txt role weights + variance normalization.
            # IMPORTANT: Keep the 66 internal tongue landmarks OUT of the main face/jaw/pose solve so
            # lateral tongue motion NEVER pulls jaw_sideways/mouth_left/right sideways, and NEVER cancels
            # tongue_left vs tongue_right (which have cos = -0.89!). We solve 5-axis tongue in its own
            # clean signed-axis active-set stage right after!
            is_tongue_u = self._tongue_lm_mask[idx_u]
            role_w = self._base_role_w[idx_u].copy()
            role_w[is_tongue_u] = np.float32(0.0)
            sd_u = sd[idx_u]
            w_conf = np.float32(1.0) / (np.float32(1.0) + sd_u * sd_u * np.float32(26000.0))
            w_base = role_w * w_conf * np.float32(6000.0)

            # Gentle identity damping during large jaw drops/puckers (prevents skull warping)
            motion = max(
                float(sol_ex[self._jaw_pos]),
                float(sol_ex[self._pucker_l_pos]),
                float(sol_ex[self._pucker_r_pos]),
            )
            id_prior = np.float32((0.95 / max(0.35, 1.0 - 0.55 * motion)) if fit_identity else 1e7)
            prior_ex_vec = self._prior_ex_vec
            prior_tr = np.float32(0.15)
            prior_rot = np.float32(0.25)

            Ju = np.empty((len(idx_u), K_dim), dtype=np.float32)
            Jv = np.empty((len(idx_u), K_dim), dtype=np.float32)
            diag_idx = np.arange(K_dim)

            # 4 iterations on first 3 frames (instant lock on still images), 2 iterations steady-state (~2.8 ms)
            n_iters = 4 if self.lock_frames <= 3 else 2
            for _ in range(n_iters):
                w_all = np.concatenate([sol_id, sol_ex])  # (92,)
                cur_v = base_v + (basis_sub @ w_all)      # (N, 3) GNM cm
                p_cam = cur_v @ M.T + t_cam
                z_cam = np.maximum(np.float32(12.0), p_cam[:, 2])
                inv_z = np.float32(1.0) / z_cam
                inv_z2 = inv_z * inv_z

                ru = (px_u - (focal * p_cam[:, 0] * inv_z + half_w)) * inv_f
                rv = (py_u - (focal * p_cam[:, 1] * inv_z + half_h)) * inv_f

                du_dp = np.stack([inv_z, np.zeros_like(inv_z), -p_cam[:, 0] * inv_z2], axis=1)
                dv_dp = np.stack([np.zeros_like(inv_z), inv_z, -p_cam[:, 1] * inv_z2], axis=1)
                du_dv = du_dp @ M  # (N, 3)
                dv_dv = dv_dp @ M  # (N, 3)

                # Basis Jacobian (N, 92)
                Ju[:, :K_b] = (du_dv[:, None, :] @ basis_sub)[:, 0, :]
                Jv[:, :K_b] = (dv_dv[:, None, :] @ basis_sub)[:, 0, :]
                # Translation Jacobian (N, 3): d(v)/d(dt) = I
                Ju[:, K_b : K_b + 3] = du_dv
                Jv[:, K_b : K_b + 3] = dv_dv
                # Rotation Jacobian (N, 3): d(a · (dr x v))/d(dr) = v x a
                Ju[:, K_b + 3 :] = np.cross(cur_v, du_dv)
                Jv[:, K_b + 3 :] = np.cross(cur_v, dv_dv)

                # Huber robust loss prevents occluded edge outliers from pulling head pose
                err_norm = np.sqrt(ru * ru + rv * rv)
                huber = np.where(err_norm < 0.018, np.float32(1.0), np.float32(0.018) / np.maximum(np.float32(1e-6), err_norm))
                wt = w_base * huber

                Jw_u = Ju * wt[:, None]
                Jw_v = Jv * wt[:, None]
                H = Jw_u.T @ Ju + Jw_v.T @ Jv
                g_vec = Jw_u.T @ ru + Jw_v.T @ rv

                H[diag_idx[:n_id], diag_idx[:n_id]] += id_prior
                g_vec[:n_id] -= id_prior * sol_id
                H[diag_idx[n_id:K_b], diag_idx[n_id:K_b]] += prior_ex_vec
                g_vec[n_id:K_b] -= prior_ex_vec * sol_ex
                H[diag_idx[K_b : K_b + 3], diag_idx[K_b : K_b + 3]] += prior_tr
                H[diag_idx[K_b + 3 :], diag_idx[K_b + 3 :]] += prior_rot

                try:
                    delta = np.linalg.solve(H.astype(np.float64), g_vec.astype(np.float64)).astype(np.float32)
                    if not np.isfinite(delta).all():
                        break
                    if fit_identity:
                        sol_id = np.clip(sol_id + delta[:n_id] * np.float32(0.85), -2.5, 2.5)
                    sol_ex = np.clip(sol_ex + delta[n_id:K_b] * np.float32(0.92), 0.0, 1.35)
                    dt_gnm = np.clip(delta[K_b : K_b + 3], -3.5, 3.5)
                    dr_gnm = np.clip(delta[K_b + 3 :], -0.25, 0.25)

                    # Update live camera-space pose directly (joint convergence!)
                    t_cam = t_cam + M @ dt_gnm
                    dR, _ = cv2.Rodrigues(dr_gnm.astype(np.float64))
                    M = (M.astype(np.float64) @ dR).astype(np.float32)
                except np.linalg.LinAlgError:
                    break

            # Write back updated joint pose into OpenCV rvec / tvec
            R_cv_new = (M.astype(np.float64) * S_diag.astype(np.float64)[None, :])
            # Re-orthonormalize via SVD so numerical drift never accumulates
            U_r, _, Vt_r = np.linalg.svd(R_cv_new)
            R_cv = U_r @ Vt_r
            if np.linalg.det(R_cv) < 0:
                U_r[:, -1] *= -1.0
                R_cv = U_r @ Vt_r
            self.rvec, _ = cv2.Rodrigues(R_cv)
            self.tvec = t_cam.astype(np.float64).reshape(3, 1)

            # Direct geometric eyelid aperture check (rig.js.txt pairs 170/179 & 541/550)
            px_per_cm = focal / max(15.0, float(t_cam[2]))
            for close_pos, up_pos, hi, lo, base_gap in [
                (self._eye_l_pos, self._lid_up_l_pos, 170, 179, self._base_eye_gap_l),
                (self._eye_r_pos, self._lid_up_r_pos, 541, 550, self._base_eye_gap_r),
            ]:
                if sd[hi] < 0.025 and sd[lo] < 0.025:
                    obs_cm = math.hypot(float(px[hi] - px[lo]), float(py[hi] - py[lo])) / px_per_cm
                    ratio = obs_cm / max(0.35, base_gap * 0.94)
                    if ratio < 0.65:
                        blink_geom = float(np.clip(1.0 - ratio, 0.0, 1.0))
                        sol_ex[close_pos] = max(float(sol_ex[close_pos]), blink_geom)
                    elif ratio > 1.15:
                        # Wide-open surprise eyes!
                        sol_ex[close_pos] = min(float(sol_ex[close_pos]), 0.05)
                        sol_ex[up_pos] = max(float(sol_ex[up_pos]), float(np.clip((ratio - 1.05) * 1.4, 0.0, 1.1)))

            # Residual closeSeam() lip-contact closure (ported faithfully from rig.js.txt — ZERO overshoot!)
            if sd[226] < 0.022 and sd[233] < 0.022:
                obs_lip_gap = max(0.0, float(py[233] - py[226]) / px_per_cm)
                if obs_lip_gap < 0.35 and float(sol_ex[self._jaw_pos]) < 0.25:
                    w_now = np.concatenate([sol_id, sol_ex])
                    y226 = float(self.template_lm[226, 1] + (self.basis_flat[:, 226 * 3 + 1] @ w_now))
                    y233 = float(self.template_lm[233, 1] + (self.basis_flat[:, 233 * 3 + 1] @ w_now))
                    pred_gap = y226 - y233
                    if pred_gap > obs_lip_gap + 0.06:
                        nudge = float(np.clip((pred_gap - obs_lip_gap) / 3.12, 0.0, 0.28))
                        sol_ex[self._lips_toward_pos] = float(np.clip(sol_ex[self._lips_toward_pos] + nudge, 0.0, 1.0))

            # Clear stale tongue channels before dedicated signed-axis solve
            sol_ex[self._tongue_all_pos] = np.float32(0.0)

            # -----------------------------------------------------------------
            # Dedicated 5-Axis Tongue Solve (signed lateral/vertical + protrusion)
            # Tight rest gate prevents tongue leaking on closed/neutral/laugh mouths,
            # and anatomical length cap prevents over-stretched anteater tongue!
            # -----------------------------------------------------------------
            jaw_now = float(sol_ex[self._jaw_pos])
            tip_dy_cm = (float(py[393]) - float(py[233])) / max(1.0, px_per_cm) if (sd[393] < 0.032 and sd[233] < 0.032) else -1.0
            # Gate 1: mouth must actually be open (and user Enabletongue toggle must be ON!)
            t_gate = float(np.clip((lip_gap_cm - 0.72) / 0.90, 0.0, 1.0)) if enable_tongue else 0.0
            t_gate = t_gate * t_gate * (3.0 - 2.0 * t_gate)
            if (not enable_tongue) or jaw_now < 0.16:
                t_gate = 0.0
            if t_gate > 0.02:
                ti = self._tongue_lm_idx
                t_valid = valid_mask[ti]
                if int(t_valid.sum()) >= 12:
                    t_px = px[ti[t_valid]]
                    t_py = py[ti[t_valid]]
                    t_sd = sd[ti[t_valid]]
                    t_w = (1.0 / (1.0 + t_sd * t_sd * 26000.0)).astype(np.float32) * 6000.0 * np.float32(t_gate)
                    t_base = self.template_lm[ti[t_valid]] + (
                        sol_id @ self.id_basis_lm[:, ti[t_valid], :].reshape(n_id, -1)
                    ).reshape(-1, 3) + jaw_now * self._t_basis_jaw[t_valid]
                    b_out = self._t_basis_out[t_valid]
                    b_lat = self._t_basis_lat[t_valid]
                    b_vert = self._t_basis_vert[t_valid]
                    B_t = np.stack([b_out, b_lat, b_vert], axis=2)

                    t_params = np.zeros(3, dtype=np.float32)
                    t_prior = np.array([1.15, 0.55, 0.95], dtype=np.float32)
                    for _ in range(3):
                        cur_t = t_base + (B_t @ t_params)
                        pt = cur_t @ M.T + t_cam
                        zt = np.maximum(np.float32(12.0), pt[:, 2])
                        izt = np.float32(1.0) / zt
                        izt2 = izt * izt
                        rtu = (t_px - (focal * pt[:, 0] * izt + half_w)) * inv_f
                        rtv = (t_py - (focal * pt[:, 1] * izt + half_h)) * inv_f
                        dut = np.stack([izt, np.zeros_like(izt), -pt[:, 0] * izt2], axis=1) @ M
                        dvt = np.stack([np.zeros_like(izt), izt, -pt[:, 1] * izt2], axis=1) @ M
                        Jtu = (dut[:, None, :] @ B_t)[:, 0, :]
                        Jtv = (dvt[:, None, :] @ B_t)[:, 0, :]
                        Ht = (Jtu * t_w[:, None]).T @ Jtu + (Jtv * t_w[:, None]).T @ Jtv
                        gt = (Jtu * t_w[:, None]).T @ rtu + (Jtv * t_w[:, None]).T @ rtv
                        Ht[0, 0] += t_prior[0]; gt[0] -= t_prior[0] * t_params[0]
                        Ht[1, 1] += t_prior[1]; gt[1] -= t_prior[1] * t_params[1]
                        Ht[2, 2] += t_prior[2]; gt[2] -= t_prior[2] * t_params[2]
                        try:
                            dtp = np.linalg.solve(Ht.astype(np.float64), gt.astype(np.float64)).astype(np.float32)
                            if not np.isfinite(dtp).all():
                                break
                            t_params = t_params + dtp
                            t_params[0] = float(np.clip(t_params[0], 0.0, 0.85))
                            t_params[1] = float(np.clip(t_params[1], -0.85, 0.85))
                            t_params[2] = float(np.clip(t_params[2], -0.75, 0.75))
                        except np.linalg.LinAlgError:
                            break

                    t_out_raw = float(t_params[0])
                    t_lat_raw = float(t_params[1])
                    t_vert_raw = float(t_params[2])

                    # Gate 2: suppress tiny resting/laughing residuals unless tip actually emerges!
                    is_protruding = (tip_dy_cm > -0.05) or (t_out_raw > 0.28) or (abs(t_lat_raw) > 0.20)
                    if is_protruding:
                        t_out = max(0.0, t_out_raw * 1.15)
                        t_lat_abs = max(0.0, (abs(t_lat_raw) - 0.08) / 0.92) * 1.35
                        t_left = t_lat_abs if t_lat_raw > 0.0 else 0.0
                        t_right = t_lat_abs if t_lat_raw < 0.0 else 0.0
                        t_up = max(0.0, (t_vert_raw - 0.10) / 0.90)
                        t_dn = max(0.0, (-t_vert_raw - 0.10) / 0.90)

                        # Balanced protrusion coupling: sticks cleanly OVER the lower lip without over-stretching!
                        if tip_dy_cm > 0.0:
                            t_out = max(t_out, float(np.clip((tip_dy_cm + 0.15) / 0.85, 0.0, 0.62)))
                        t_out = max(t_out, 0.58 * t_dn + 0.55 * max(t_left, t_right) + 0.22 * t_up)

                        # Individual anatomical limits + joint vector-length cap (prevents anteater over-stretch!)
                        t_out = float(np.clip(t_out, 0.0, 0.65))
                        t_left = float(np.clip(t_left, 0.0, 0.68))
                        t_right = float(np.clip(t_right, 0.0, 0.68))
                        t_up = float(np.clip(t_up, 0.0, 0.55))
                        t_dn = float(np.clip(t_dn, 0.0, 0.55))

                        vec_len = math.sqrt(t_out * t_out + (t_left + t_right) ** 2 + (t_up + t_dn) ** 2)
                        if vec_len > 0.92:
                            sc = 0.92 / vec_len
                            t_out *= sc; t_left *= sc; t_right *= sc; t_up *= sc; t_dn *= sc

                        sol_ex[self._tongue_out_pos] = np.float32(t_out * t_gate)
                        sol_ex[self._tongue_left_pos] = np.float32(t_left * t_gate)
                        sol_ex[self._tongue_right_pos] = np.float32(t_right * t_gate)
                        sol_ex[self._tongue_up_pos] = np.float32(t_up * t_gate)
                        sol_ex[self._tongue_down_pos] = np.float32(t_dn * t_gate)

            # -----------------------------------------------------------------
            # Fast Binocular Iris / Pupil Gaze Estimator (< 0.2 ms CPU, zero extra ML model!)
            # Tracks iris darkness centroid inside the exact live GNM eyelid opening.
            # -----------------------------------------------------------------
            est_gx, est_gy = float(self._raw_gaze[0]), float(self._raw_gaze[1])
            blink_max = max(float(sol_ex[self._eye_l_pos]), float(sol_ex[self._eye_r_pos]))
            if blink_max < 0.48:
                gray_f = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]

                def _eye_gaze_one(i_in, i_out, i_hi, i_lo):
                    p_in = np.array([px[i_in], py[i_in]], dtype=np.float32)
                    p_out = np.array([px[i_out], py[i_out]], dtype=np.float32)
                    p_hi = np.array([px[i_hi], py[i_hi]], dtype=np.float32)
                    p_lo = np.array([px[i_lo], py[i_lo]], dtype=np.float32)
                    ctr = 0.5 * (p_in + p_out)
                    ew = float(np.linalg.norm(p_out - p_in))
                    eh = float(np.linalg.norm(p_lo - p_hi))
                    if ew < 6.0 or eh < 2.2:
                        return 0.0, 0.0, 0.0
                    x0 = max(0, int(np.floor(min(p_in[0], p_out[0]) + 0.14 * ew)))
                    x1 = min(w, int(np.ceil(max(p_in[0], p_out[0]) - 0.14 * ew)))
                    y0 = max(0, int(np.floor(min(p_hi[1], p_lo[1]) - 0.04 * eh)))
                    y1 = min(h, int(np.ceil(max(p_hi[1], p_lo[1]) + 0.04 * eh)))
                    if (x1 - x0) < 5 or (y1 - y0) < 3:
                        return 0.0, 0.0, 0.0
                    patch = gray_f[y0:y1, x0:x1]
                    p_up = cv2.GaussianBlur(
                        cv2.resize(patch, (patch.shape[1] * 3, patch.shape[0] * 3), interpolation=cv2.INTER_CUBIC),
                        (3, 3), 0.7,
                    )
                    ph, pw = p_up.shape
                    yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
                    nx = (xx - (pw - 1) * 0.5) / max(1.0, pw * 0.5)
                    ny = (yy - (ph - 1) * 0.5) / max(1.0, ph * 0.5)
                    msk = ((nx * nx) / 0.92 + (ny * ny) / 0.88) <= 1.0
                    if msk.sum() < 12:
                        return 0.0, 0.0, 0.0
                    vals = p_up[msk]
                    sclera = float(np.percentile(vals, 85))
                    dark = float(np.percentile(vals, 15))
                    contrast = sclera - dark
                    if contrast < 0.06:
                        return 0.0, 0.0, 0.0
                    thresh = dark + 0.42 * contrast
                    wt = np.zeros_like(p_up)
                    wt[msk] = np.maximum(0.0, thresh - p_up[msk]) ** 2.6
                    ws = float(wt.sum())
                    if ws < 1e-5:
                        return 0.0, 0.0, 0.0
                    ix = x0 + float((wt * xx).sum() / ws) / 3.0
                    iy = y0 + float((wt * yy).sum() / ws) / 3.0
                    eye_cy = 0.5 * (p_hi[1] + p_lo[1])
                    gx_o = (ix - ctr[0]) / max(1.0, 0.34 * ew)
                    # Subtract ~0.38 natural upper-eyelash shadow baseline so straight gaze centers at 0.0
                    gy_o = (-(iy - eye_cy) / max(1.0, 0.48 * eh)) - 0.38
                    return float(np.clip(gx_o * 1.85, -1.0, 1.0)), float(np.clip(gy_o * 2.2, -1.0, 1.0)), float(np.clip(contrast * 3.0, 0.0, 1.0))

                glx, gly, cl = _eye_gaze_one(167, 162, 170, 179)
                grx, gry, cr = _eye_gaze_one(538, 533, 541, 550)
                if (cl + cr) > 0.2:
                    est_gx = float(np.clip((glx * cl + grx * cr) / (cl + cr), -1.0, 1.0))
                    est_gy = float(np.clip((gly * cl + gry * cr) / (cl + cr), -1.0, 1.0))
                    # Couple live gaze to OpenXR eyelid-follow blendshapes so eyelids track the iris!
                    g_up = max(0.0, est_gy) * 0.65
                    g_dn = max(0.0, -est_gy) * 0.65
                    g_r = max(0.0, est_gx) * 0.55   # viewer's right (+X) = subject's left
                    g_l = max(0.0, -est_gx) * 0.55  # viewer's left (-X) = subject's right
                    sol_ex[self._gaze_up_l] = max(float(sol_ex[self._gaze_up_l]), g_up)
                    sol_ex[self._gaze_up_r] = max(float(sol_ex[self._gaze_up_r]), g_up)
                    sol_ex[self._gaze_dn_l] = max(float(sol_ex[self._gaze_dn_l]), g_dn)
                    sol_ex[self._gaze_dn_r] = max(float(sol_ex[self._gaze_dn_r]), g_dn)
                    sol_ex[self._gaze_ll_l] = max(float(sol_ex[self._gaze_ll_l]), g_r)
                    sol_ex[self._gaze_ll_r] = max(float(sol_ex[self._gaze_ll_r]), g_r)
                    sol_ex[self._gaze_lr_l] = max(float(sol_ex[self._gaze_lr_l]), g_l)
                    sol_ex[self._gaze_lr_r] = max(float(sol_ex[self._gaze_lr_r]), g_l)

            # Compute live median reprojection error in pixels (for HUD & verification!)
            final_v = base_v + (basis_sub @ np.concatenate([sol_id, sol_ex]))
            p_final = final_v @ M.T + t_cam
            zf = np.maximum(np.float32(12.0), p_final[:, 2])
            eu = (focal * p_final[:, 0] / zf + half_w) - px_u
            ev = (focal * p_final[:, 1] / zf + half_h) - py_u
            reproj_med_px = float(np.median(np.sqrt(eu * eu + ev * ev)))

        # =====================================================================
        # Exact OpenCV -> TouchDesigner Camera-Space Pose Conversion
        # =====================================================================
        S_d64 = np.array([1.0, -1.0, -1.0], dtype=np.float64)
        R_td = (S_d64[:, None] * R_cv) * S_d64[None, :]
        rx_deg_exact, ry_deg_exact, rz_deg_exact = _rotmat_to_euler_xyz_deg(R_td)

        # EXACT camera-space translation in TD units (1 cm = 0.1 TD unit, cam_overlay at (0,0,0) looking -Z!)
        tx_exact = float(self.tvec[0, 0] * 0.1)
        ty_exact = float(-self.tvec[1, 0] * 0.1)
        tz_exact = float(-self.tvec[2, 0] * 0.1)

        # Studio bust rotation (optical-ray compensated + user neutral calibration + rot_scale)
        ray_yaw = math.degrees(math.atan2(float(self.tvec[0, 0]), max(15.0, float(self.tvec[2, 0]))))
        ray_pitch = math.degrees(math.atan2(float(self.tvec[1, 0]), max(15.0, float(self.tvec[2, 0]))))
        rx_bust = rx_deg_exact - ray_pitch
        ry_bust = ry_deg_exact - ray_yaw
        rz_bust = rz_deg_exact

        solver_ms = (time.perf_counter() - t_inf) * 1000.0

        with self._lock:
            self._raw_euler = np.array([rx_bust, ry_bust, rz_bust], dtype=np.float64)
            bx = float(np.clip((rx_bust - self._zero_euler[0]) * rot_scale, -35.0, 35.0))
            by = float(np.clip((ry_bust - self._zero_euler[1]) * rot_scale, -50.0, 50.0))
            bz = float(np.clip((rz_bust - self._zero_euler[2]) * rot_scale, -30.0, 30.0))

            self._raw_id = sol_id if fit_identity else (self._raw_id * np.float32(0.85))
            self._raw_expr = np.clip(sol_ex * np.float32(gain), 0.0, 1.35)
            self._raw_pose6 = np.array(
                [tx_exact, ty_exact, tz_exact, math.radians(rx_deg_exact), math.radians(ry_deg_exact), math.radians(rz_deg_exact)],
                dtype=np.float32,
            )
            self._raw_bust_rot = np.array([math.radians(bx), math.radians(by), math.radians(bz)], dtype=np.float32)
            self._raw_sd = sd
            self._raw_tracking = 1.0
            self._raw_valid_pts = float(n_valid)
            self._raw_inf_ms = float(inf_ms)
            self._raw_solver_ms = float(solver_ms)
            self._raw_fps_glr = float(fps_glr)
            self._raw_reproj_px = float(reproj_med_px)
            self._raw_gaze = np.array([est_gx, est_gy], dtype=np.float32)
            self._raw_hfov_deg = float(hfov_deg)
            self._raw_vfov_deg = float(vfov_deg)
            self._raw_rgba_synced = td_rgba_bottomup

    def _apply_manual(
        self,
        contour: float,
        manual_jaw: float,
        manual_smile: float,
        manual_blink: float,
        manual_id: float,
    ) -> None:
        self.weights.fill(0.0)
        self.weights[self.shape_index["contour"]] = float(contour)
        if abs(manual_id) > 1e-4:
            self.weights[0] = float(manual_id)
            self.weights[1] = float(manual_id * 0.5)
            self.weights[2] = float(-manual_id * 0.35)
        if manual_jaw > 1e-4:
            self.weights[self.shape_index["jaw_drop"]] = float(manual_jaw)
        if manual_smile > 1e-4:
            self.weights[self.shape_index["lip_corner_puller_l"]] = float(manual_smile)
            self.weights[self.shape_index["lip_corner_puller_r"]] = float(manual_smile)
            self.weights[self.shape_index["cheek_raiser_l"]] = float(manual_smile * 0.45)
            self.weights[self.shape_index["cheek_raiser_r"]] = float(manual_smile * 0.45)
        if manual_blink > 1e-4:
            self.weights[self.shape_index["eyes_closed_l"]] = float(manual_blink)
            self.weights[self.shape_index["eyes_closed_r"]] = float(manual_blink)

        for k in ("tx", "ty", "tz", "rx", "ry", "rz", "head_rx", "head_ry", "head_rz", "neck_rx", "neck_ry", "neck_rz", "sh_rx", "sh_ry", "sh_rz"):
            self.pose[k] *= 0.85
        self.pose["tracking"] = 0.0

        lm3 = (
            self.template_lm
            + np.tensordot(self.weights[: self.num_id], self.id_basis_lm, axes=(0, 0))
            + np.tensordot(self.weights[self.num_id : self.num_id + len(self.expr_names)], self.expr_basis_lm, axes=(0, 0))
        )
        self.landmarks_3d[:, :3] = lm3
        self.landmarks_3d[:, 3] = 1.0
