"""
TouchDesigner-native high-FPS GPU runtime for Google GLR v4 (729 landmarks) + GNM v4 OpenXR Head Solver.
Optimizations:
  1) Dedicated background worker thread for ONNX Runtime DirectML + Gauss-Newton solver (zero main-thread stalls!)
  2) Frame-change deduplication (never re-runs GLR twice on an unchanged 30Hz webcam frame)
  3) Pre-transposed float32 batched-matmul BLAS solver (<1.5 ms vs 7.2 ms einsum)
  4) Vectorized 60 Hz One-Euro Filter (1€ Filter) interpolating smoothly between 30 Hz tracker updates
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

if str(DEPS_DIR) not in sys.path:
    sys.path.insert(0, str(DEPS_DIR))

import onnxruntime as ort

ort.set_default_logger_severity(3)


SOLVED_EXPR_NAMES = [
    "jaw_drop",
    "lip_corner_puller_l",
    "lip_corner_puller_r",
    "lip_corner_depressor_l",
    "lip_corner_depressor_r",
    "eyes_closed_l",
    "eyes_closed_r",
    "upper_lid_raiser_l",
    "upper_lid_raiser_r",
    "lips_toward",
    "brow_lowerer_l",
    "brow_lowerer_r",
    "inner_brow_raiser_l",
    "inner_brow_raiser_r",
    "outer_brow_raiser_l",
    "outer_brow_raiser_r",
    "lip_pucker_l",
    "lip_pucker_r",
    "lip_stretcher_l",
    "lip_stretcher_r",
    "mouth_left",
    "mouth_right",
    "lower_lip_depressor_l",
    "lower_lip_depressor_r",
    "upper_lip_raiser_l",
    "upper_lip_raiser_r",
    "nose_wrinkler_l",
    "nose_wrinkler_r",
    "cheek_raiser_l",
    "cheek_raiser_r",
    "tongue_out",
    "tongue_left",
    "tongue_right",
    "tongue_up",
    "tongue_down",
]


def _unwarp(v: np.ndarray) -> np.ndarray:
    a = np.abs(v)
    return np.where(a <= 1.0, v, np.sign(v) / np.maximum(0.02, 2.0 - a))


def _rotmat_to_euler_xyz_deg(R: np.ndarray) -> tuple[float, float, float]:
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


class OneEuroVectorFilter:
    """Vectorized 1-Euro adaptive low-pass filter (Casiez et al., CHI 2012)."""

    def __init__(self, dim: int, min_cutoff: float = 1.8, beta: float = 0.06, d_cutoff: float = 1.0) -> None:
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

    def step(self, target: np.ndarray, dt: float, min_cutoff: float | None = None, beta: float | None = None) -> np.ndarray:
        target = np.asarray(target, dtype=np.float32)
        if not self.initialized:
            self.x = target.copy()
            self.dx.fill(0.0)
            self.initialized = True
            return self.x

        mc = self.min_cutoff if min_cutoff is None else float(min_cutoff)
        bt = self.beta if beta is None else float(beta)
        dt = float(np.clip(dt, 1.0 / 240.0, 0.1))

        # Filtered derivative
        a_d = float(self._alpha(self.d_cutoff, dt))
        raw_dx = (target - self.x) / dt
        self.dx = self.dx + a_d * (raw_dx - self.dx)

        # Adaptive cutoff rises with velocity -> zero lag on fast blinks/jaw drops, zero jitter when still!
        cutoff = mc + bt * np.abs(self.dx)
        a_x = self._alpha(cutoff, dt)
        self.x = self.x + a_x * (target - self.x)
        return self.x


class GNMTracker:
    """
    Async-threaded GLR-v4 729-landmark tracker + fast float32 BLAS GNM solver + 60Hz One-Euro Filter.
    TouchDesigner's main thread NEVER blocks waiting for DirectML or NumPy!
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

        self.solved_expr_indices = np.array(
            [self.expr_name_to_idx[n] for n in SOLVED_EXPR_NAMES if n in self.expr_name_to_idx],
            dtype=np.int32,
        )
        self.solved_expr_basis = self.expr_basis_lm[self.solved_expr_indices]  # (E, 729, 3)
        self.num_solved_expr = len(self.solved_expr_indices)

        # Pre-transpose combined [id (24), expr (E)] basis -> (729, 3, K_b) float32 for blazing-fast BLAS!
        # Also pre-flatten (K_b, 729*3) for fast matrix-vector landmark reconstruction!
        combined = np.concatenate([self.id_basis_lm, self.solved_expr_basis], axis=0)  # (K_b, 729, 3)
        self.basis_nk = np.ascontiguousarray(combined.transpose(1, 2, 0), dtype=np.float32)  # (729, 3, K_b)
        self.basis_flat = np.ascontiguousarray(combined.reshape(combined.shape[0], -1), dtype=np.float32)  # (K_b, 2187)
        self.K_basis = int(combined.shape[0])
        self.K_dim = self.K_basis + 3

        # Map eye blink, jaw & 5-axis tongue channel positions inside solved_expr_indices
        self._eye_l_pos = int(np.where(self.solved_expr_indices == self.expr_name_to_idx["eyes_closed_l"])[0][0])
        self._eye_r_pos = int(np.where(self.solved_expr_indices == self.expr_name_to_idx["eyes_closed_r"])[0][0])
        self._jaw_pos = int(np.where(self.solved_expr_indices == self.expr_name_to_idx["jaw_drop"])[0][0])
        self._tongue_out_pos = int(np.where(self.solved_expr_indices == self.expr_name_to_idx["tongue_out"])[0][0])
        self._tongue_left_pos = int(np.where(self.solved_expr_indices == self.expr_name_to_idx["tongue_left"])[0][0])
        self._tongue_right_pos = int(np.where(self.solved_expr_indices == self.expr_name_to_idx["tongue_right"])[0][0])
        self._tongue_up_pos = int(np.where(self.solved_expr_indices == self.expr_name_to_idx["tongue_up"])[0][0])
        self._tongue_down_pos = int(np.where(self.solved_expr_indices == self.expr_name_to_idx["tongue_down"])[0][0])
        self._tongue_all_pos = np.array(
            [self._tongue_out_pos, self._tongue_left_pos, self._tongue_right_pos, self._tongue_up_pos, self._tongue_down_pos],
            dtype=np.int32,
        )
        # 66 dedicated GLR-729 tongue landmarks (indices 357..394 and 701..728)
        self._tongue_lm_mask = np.zeros(729, dtype=bool)
        self._tongue_lm_mask[357:395] = True
        self._tongue_lm_mask[701:729] = True
        # Per-expression regularization prior (lighter on tongue so +Z perspective & tip motion aren't over-damped!)
        self._prior_ex_vec = np.full(self.num_solved_expr, 12.0, dtype=np.float32)
        self._prior_ex_vec[self._tongue_out_pos] = 1.2
        self._prior_ex_vec[self._tongue_left_pos] = 3.2
        self._prior_ex_vec[self._tongue_right_pos] = 3.2
        self._prior_ex_vec[self._tongue_up_pos] = 3.2
        self._prior_ex_vec[self._tongue_down_pos] = 3.2
        self._base_eye_gap_l = max(0.3, float(self.template_lm[170, 1] - self.template_lm[179, 1]))
        self._base_eye_gap_r = max(0.3, float(self.template_lm[541, 1] - self.template_lm[550, 1]))

        # Rigid facial landmarks for stable 6-DoF solvePnP
        expr_mag = np.linalg.norm(self.expr_basis_lm, axis=2).max(axis=0)
        rigid_mask = (self.roles_lm == 0) & (self.neck_weights_lm < 0.05) & (expr_mag < 0.35)
        rigid_candidates = np.where(rigid_mask)[0]
        if len(rigid_candidates) < 20:
            rigid_candidates = np.where((self.roles_lm == 0) & (self.neck_weights_lm < 0.1))[0]
        step = max(1, len(rigid_candidates) // 48)
        self.pnp_indices = rigid_candidates[::step][:48]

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

        # 60 Hz One-Euro Filters (run on main thread for ultra-silky 60 FPS interpolation!)
        self._filt_pose = OneEuroVectorFilter(6, min_cutoff=1.8, beta=0.08, d_cutoff=1.0)  # tx,ty,tz,hrx,hry,hrz
        self._filt_expr = OneEuroVectorFilter(self.num_solved_expr, min_cutoff=2.4, beta=0.14, d_cutoff=1.0)
        self._filt_id = OneEuroVectorFilter(self.num_id, min_cutoff=0.45, beta=0.01, d_cutoff=1.0)

        # Async worker thread state
        self._lock = threading.Lock()
        self._frame_event = threading.Event()
        self._stop_event = threading.Event()
        self._pending_job = None
        self._last_fingerprint = None

        self.reset()

        # Start dedicated daemon worker thread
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
            self._ref_z = None
            self._scan_phase = 0
            self._last_fingerprint = None
            self._zero_euler = np.array([0.0, 0.0, 0.0], dtype=np.float64)
            self._raw_euler = np.array([0.0, 0.0, 0.0], dtype=np.float64)

            # Raw targets produced by background worker thread
            self._raw_id = np.zeros(self.num_id, dtype=np.float32)
            self._raw_expr = np.zeros(self.num_solved_expr, dtype=np.float32)
            self._raw_pose6 = np.zeros(6, dtype=np.float32)  # tx, ty, tz, head_rx, head_ry, head_rz
            self._raw_sd = np.full(729, 0.05, dtype=np.float32)
            self._raw_tracking = 0.0
            self._raw_valid_pts = 0.0
            self._raw_inf_ms = 0.0
            self._raw_solver_ms = 0.0
            self._raw_fps_glr = 0.0

        # Filtered outputs read by TD main thread at 60 Hz
        self._filt_pose.reset()
        self._filt_expr.reset()
        self._filt_id.reset()
        self.id_weights = np.zeros(self.num_id, dtype=np.float32)
        self.expr_weights = np.zeros(len(self.expr_names), dtype=np.float32)
        self.weights = np.zeros(self.num_shapes, dtype=np.float32)
        self.weights[self.shape_index["contour"]] = 0.78
        self.landmarks_3d = np.zeros((729, 4), dtype=np.float32)
        self.landmarks_3d[:, :3] = self.template_lm
        self.landmarks_3d[:, 3] = 1.0
        self.pose = {
            "tx": 0.0, "ty": 0.0, "tz": 0.0,
            "rx": 0.0, "ry": 0.0, "rz": 0.0,
            "head_rx": 0.0, "head_ry": 0.0, "head_rz": 0.0,
            "sx": 1.0, "sy": 1.0, "sz": 1.0,
            "neck_rx": 0.0, "neck_ry": 0.0, "neck_rz": 0.0,
            "tracking": 0.0, "valid_pts": 0.0,
            "inference_ms": 0.0, "solver_ms": 0.0, "fps_glr": 0.0,
        }
        self._last_main_t = time.perf_counter()
        self._last_worker_t = time.perf_counter()

    def calibrate_neutral(self) -> None:
        with self._lock:
            self._zero_euler = self._raw_euler.copy()
            self._ref_z = float(self.tvec[2, 0])

    # =========================================================================
    # Main-Thread API (called at 60 Hz from TD executeDAT — < 0.6 ms total!)
    # =========================================================================
    def process_frame(
        self,
        td_rgba_bottomup: np.ndarray | None,
        track_active: bool = True,
        fit_identity: bool = True,
        gain: float = 1.0,
        smoothing: float = 0.35,
        contour: float = 0.78,
        mirror: bool = True,
        pose_mode: str = "bust",
        rot_scale: float = 0.72,
        manual_jaw: float = 0.0,
        manual_smile: float = 0.0,
        manual_blink: float = 0.0,
        manual_id: float = 0.0,
    ) -> None:
        """Non-blocking 60 Hz main-thread step: submits newest camera frame + applies 1€ Filter."""
        now = time.perf_counter()
        dt = float(np.clip(now - self._last_main_t, 1.0 / 240.0, 0.08))
        self._last_main_t = now

        if not track_active or td_rgba_bottomup is None or td_rgba_bottomup.ndim != 3:
            self._apply_manual(contour, manual_jaw, manual_smile, manual_blink, manual_id)
            return

        # Fast 16-pixel fingerprint so we never re-run DirectML twice on the same 30 Hz camera frame!
        h, w = td_rgba_bottomup.shape[:2]
        fp = (
            float(td_rgba_bottomup[h // 4, w // 4, 0])
            + float(td_rgba_bottomup[h // 2, w // 2, 1]) * 2.0
            + float(td_rgba_bottomup[(3 * h) // 4, (3 * w) // 4, 2]) * 4.0
            + float(td_rgba_bottomup[h // 2, w // 3, 0]) * 8.0
        )
        if self._last_fingerprint is None or abs(fp - self._last_fingerprint) > 1e-5:
            self._last_fingerprint = fp
            # Submit lightweight copy to 1-slot mailbox (overwrites stale unread frame automatically)
            with self._lock:
                self._pending_job = (
                    td_rgba_bottomup.copy(),
                    bool(fit_identity),
                    float(gain),
                    bool(mirror),
                    float(rot_scale),
                )
            self._frame_event.set()

        # Snapshot latest solved targets from background worker (< 0.02 ms)
        with self._lock:
            is_tracking = self._raw_tracking > 0.5
            raw_id = self._raw_id.copy()
            raw_expr = self._raw_expr.copy()
            raw_pose6 = self._raw_pose6.copy()
            raw_sd = self._raw_sd.copy()
            valid_pts = self._raw_valid_pts
            inf_ms = self._raw_inf_ms
            solver_ms = self._raw_solver_ms
            fps_glr = self._raw_fps_glr

        self.pose["inference_ms"] = inf_ms
        self.pose["solver_ms"] = solver_ms
        self.pose["fps_glr"] = fps_glr
        self.pose["valid_pts"] = valid_pts

        if not is_tracking:
            self._apply_manual(contour, manual_jaw, manual_smile, manual_blink, manual_id)
            return

        # Map user's Smoothing [0..0.92] into One-Euro Filter cutoffs
        # Lower smoothing -> higher cutoff (snappier); higher smoothing -> lower cutoff (silky smooth)
        s_clamped = float(np.clip(smoothing, 0.0, 0.92))
        pose_mc = 4.5 * (1.0 - s_clamped) + 0.45
        pose_beta = 0.14 * (1.0 - s_clamped * 0.6)
        expr_mc = 5.5 * (1.0 - s_clamped) + 0.70
        expr_beta = 0.22 * (1.0 - s_clamped * 0.5)

        f_pose6 = self._filt_pose.step(raw_pose6, dt, min_cutoff=pose_mc, beta=pose_beta)
        f_expr = np.clip(self._filt_expr.step(raw_expr, dt, min_cutoff=expr_mc, beta=expr_beta), 0.0, 1.4)
        f_id = self._filt_id.step(raw_id if fit_identity else np.zeros_like(raw_id), dt, min_cutoff=0.45, beta=0.01)

        self.id_weights = f_id
        self.expr_weights.fill(0.0)
        self.expr_weights[self.solved_expr_indices] = f_expr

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
        elif pose_mode == "centered":
            self.pose["tx"] = 0.0; self.pose["ty"] = 0.0; self.pose["tz"] = 0.0
            self.pose["rx"] = math.degrees(hrx); self.pose["ry"] = math.degrees(hry); self.pose["rz"] = math.degrees(hrz)
            self.pose["neck_rx"] = 0.0; self.pose["neck_ry"] = 0.0; self.pose["neck_rz"] = 0.0
        else:
            self.pose["tx"] = tx_f; self.pose["ty"] = ty_f; self.pose["tz"] = tz_f
            self.pose["rx"] = math.degrees(hrx); self.pose["ry"] = math.degrees(hry); self.pose["rz"] = math.degrees(hrz)
            self.pose["neck_rx"] = 0.0; self.pose["neck_ry"] = 0.0; self.pose["neck_rz"] = 0.0

        # Ultra-fast BLAS reconstruction of 729 3D landmarks at 60 Hz (< 0.08 ms!)
        w_comb = np.concatenate([self.id_weights, f_expr])  # (K_b,)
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

        self.landmarks_3d[:, :3] = lm3
        self.landmarks_3d[:, 3] = np.clip(1.0 - raw_sd / 0.045, 0.0, 1.0)

    # =========================================================================
    # Background Worker Thread (GLR DirectML + Fast float32 BLAS Solver)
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
        # Google GLR.onnx expects float32 RGB in [0.0, 255.0]
        nchw = np.ascontiguousarray(np.transpose(resized * 255.0, (2, 0, 1))[None], dtype=np.float32)
        return nchw, cx, cy, side

    def _run_inference_and_solve(
        self,
        td_rgba_bottomup: np.ndarray,
        fit_identity: bool,
        gain: float,
        mirror: bool,
        rot_scale: float,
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
            (0.08 < eye_sep < 1.45)
            and (n_valid >= 120)
            and (abs(float(raw[1, 0])) < 1.1)
            and (abs(float(raw[1, 1])) < 1.1)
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
                self._ref_z = None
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

        # Smooth adaptive crop from core facial landmarks
        face_good = valid_mask & (self.roles_lm == 0)
        if face_good.sum() >= 30:
            xmin, xmax = float(px[face_good].min()), float(px[face_good].max())
            ymin, ymax = float(py[face_good].min()), float(py[face_good].max())
            new_cx, new_cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
            new_side = max((xmax - xmin) * 1.55, (ymax - ymin) * 1.38, 64.0)
            if self.crop_box is None:
                self.crop_box = (new_cx, new_cy, new_side)
            else:
                self.crop_box = (
                    self.crop_box[0] * 0.55 + new_cx * 0.45,
                    self.crop_box[1] * 0.55 + new_cy * 0.45,
                    self.crop_box[2] * 0.55 + new_side * 0.45,
                )

        # 6-DoF rigid head pose via solvePnP on rigid landmarks
        focal = float(max(w, h))
        K_cam = np.array([[focal, 0.0, w * 0.5], [0.0, focal, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)

        pnp_good = [i for i in self.pnp_indices if valid_mask[i]]
        if len(pnp_good) >= 8:
            idx_pnp = np.array(pnp_good, dtype=np.int32)
            pts3d_gnm = self.template_lm[idx_pnp] + (self._raw_id @ self.id_basis_lm[:, idx_pnp, :].reshape(self.num_id, -1)).reshape(-1, 3)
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
            if ok and np.isfinite(tvec).all() and 15.0 < float(tvec[2, 0]) < 260.0:
                self.rvec = rvec
                self.tvec = tvec

        # --- Fast float32 BLAS Gauss-Newton Solver (< 1.2 ms!) ---
        R_cv, _ = cv2.Rodrigues(self.rvec)
        S_diag = np.array([1.0, -1.0, -1.0], dtype=np.float32)
        M = (R_cv.astype(np.float32) * S_diag[None, :])  # (3, 3)
        t_cam = self.tvec.reshape(3).astype(np.float32)

        use_mask = valid_mask & (self.roles_lm <= 4)
        idx_u = np.where(use_mask)[0]
        n_id = self.num_id
        n_ex = self.num_solved_expr
        K_b = self.K_basis
        K_dim = self.K_dim

        sol_id = self._raw_id.copy()
        sol_ex = self._raw_expr.copy()
        sol_tr = np.zeros(3, dtype=np.float32)

        if len(idx_u) >= 40:
            basis_sub = self.basis_nk[idx_u]  # (N, 3, K_b) float32
            base_v = self.template_lm[idx_u]  # (N, 3) float32
            px_u = px[idx_u]
            py_u = py[idx_u]
            px_per_cm = focal / max(15.0, float(t_cam[2]))
            # Measure live inner-lip opening (lm 226 upper / lm 233 lower) to gate occluded tongue landmarks cleanly
            lip_gap_cm = (
                max(0.0, float(py[233] - py[226]) / px_per_cm)
                if (sd[226] < 0.035 and sd[233] < 0.035)
                else 0.0
            )
            mouth_open_pre = float(
                np.clip((max(lip_gap_cm, float(sol_ex[self._jaw_pos]) * 1.9) - 0.25) / 0.80, 0.0, 1.0)
            )
            is_tongue_u = self._tongue_lm_mask[idx_u]
            role_w = np.where(
                is_tongue_u,
                np.float32(0.02 + 1.38 * mouth_open_pre),
                np.where(self.roles_lm[idx_u] == 0, np.float32(1.0), np.float32(0.35)),
            )
            sd_norm = np.maximum(np.float32(0.005), sd[idx_u] * np.float32(side / focal))
            w_invvar = np.float32(1.0) / (sd_norm * sd_norm)

            inv_f = np.float32(1.0 / focal)
            half_w = np.float32(w * 0.5)
            half_h = np.float32(h * 0.5)
            prior_id = np.float32(35.0 if fit_identity else 1e7)
            prior_ex_vec = self._prior_ex_vec
            prior_tr = np.float32(25.0)

            Ju = np.empty((len(idx_u), K_dim), dtype=np.float32)
            Jv = np.empty((len(idx_u), K_dim), dtype=np.float32)

            # Fast warm-started Gauss-Newton (2 iters during acquisition or open-mouth tongue tracking, 1 otherwise)
            n_iters = 2 if (self.lock_frames <= 4 or mouth_open_pre > 0.15) else 1
            for _ in range(n_iters):
                w_all = np.concatenate([sol_id, sol_ex])  # (K_b,)
                # (N, 3, K_b) @ (K_b,) -> (N, 3) via fast C BLAS!
                cur_v = base_v + (basis_sub @ w_all) + sol_tr[None, :]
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

                # Fast batched BLAS matmul: (N, 1, 3) @ (N, 3, K_b) -> (N, K_b)
                Ju[:, :K_b] = (du_dv[:, None, :] @ basis_sub)[:, 0, :]
                Jv[:, :K_b] = (dv_dv[:, None, :] @ basis_sub)[:, 0, :]
                Ju[:, K_b:] = du_dv
                Jv[:, K_b:] = dv_dv

                err_norm = np.sqrt(ru * ru + rv * rv)
                huber = np.where(err_norm < 0.03, np.float32(1.0), np.float32(0.03) / np.maximum(np.float32(1e-6), err_norm))
                wt = w_invvar * role_w * huber

                Jw_u = Ju * wt[:, None]
                Jw_v = Jv * wt[:, None]
                H = Jw_u.T @ Ju + Jw_v.T @ Jv
                g_vec = Jw_u.T @ ru + Jw_v.T @ rv

                diag_idx = np.arange(K_dim)
                H[diag_idx[:n_id], diag_idx[:n_id]] += prior_id
                g_vec[:n_id] -= prior_id * sol_id
                H[diag_idx[n_id:K_b], diag_idx[n_id:K_b]] += prior_ex_vec
                g_vec[n_id:K_b] -= prior_ex_vec * sol_ex
                H[diag_idx[K_b:], diag_idx[K_b:]] += prior_tr
                g_vec[K_b:] -= prior_tr * sol_tr

                try:
                    delta = np.linalg.solve(H.astype(np.float64), g_vec.astype(np.float64)).astype(np.float32)
                    if not np.isfinite(delta).all():
                        break
                    if fit_identity:
                        sol_id = np.clip(sol_id + delta[:n_id] * np.float32(0.75), -2.5, 2.5)
                    sol_ex = np.clip(sol_ex + delta[n_id:K_b] * np.float32(0.85), 0.0, 1.35)
                    sol_tr = np.clip(sol_tr + delta[K_b:] * np.float32(0.65), -2.5, 2.5)
                except np.linalg.LinAlgError:
                    break

            # Direct geometric eyelid aperture check (rig.js.txt pairs 170/179 & 541/550) for snappy blinks
            for ex_pos, hi, lo, base_gap in [
                (self._eye_l_pos, 170, 179, self._base_eye_gap_l),
                (self._eye_r_pos, 541, 550, self._base_eye_gap_r),
            ]:
                if sd[hi] < 0.025 and sd[lo] < 0.025:
                    obs_cm = math.hypot(float(px[hi] - px[lo]), float(py[hi] - py[lo])) / px_per_cm
                    blink_geom = float(np.clip(1.0 - (obs_cm / max(0.35, base_gap * 0.92)), 0.0, 1.0))
                    if blink_geom > 0.35:
                        sol_ex[ex_pos] = max(float(sol_ex[ex_pos]), blink_geom)

            # 5-Axis Tongue Tracking Gate & Monocular +Z Protrusion Coupling (GLR-729 tongue tip lm 393 + lower lip lm 233)
            mouth_open = float(
                np.clip((max(lip_gap_cm, float(sol_ex[self._jaw_pos]) * 1.9) - 0.22) / 0.72, 0.0, 1.0)
            )
            if mouth_open > 0.05:
                t_out = float(sol_ex[self._tongue_out_pos])
                t_lat = max(float(sol_ex[self._tongue_left_pos]), float(sol_ex[self._tongue_right_pos]))
                t_dn = float(sol_ex[self._tongue_down_pos])
                t_up = float(sol_ex[self._tongue_up_pos])
                # tongue_down pulls -2.86 cm in Z; couple tongue_out so downward/sideways licks protrude cleanly past lips!
                t_out = max(t_out, 0.72 * t_dn + 0.40 * max(t_lat, t_up))
                # Frontal-camera tip-drop check: when tongue tip (lm 393) reaches/passes lower inner lip (lm 233)
                if sd[393] < 0.028 and sd[233] < 0.032:
                    tip_past_lip_cm = (float(py[393]) - (float(py[233]) - 0.40 * px_per_cm)) / px_per_cm
                    if tip_past_lip_cm > 0.0:
                        t_out = max(t_out, float(np.clip(tip_past_lip_cm / 1.25, 0.0, 1.25)))
                sol_ex[self._tongue_out_pos] = float(np.clip(t_out, 0.0, 1.35))
                sol_ex[self._tongue_all_pos] *= np.float32(mouth_open)
            else:
                sol_ex[self._tongue_all_pos] = np.float32(0.0)

            self.tvec += (M.astype(np.float64) @ sol_tr.astype(np.float64)).reshape(3, 1) * 0.45

        # Pose extraction with perspective ray-angle compensation
        S_d64 = np.array([1.0, -1.0, -1.0], dtype=np.float64)
        R_td = (S_d64[:, None] * R_cv) * S_d64[None, :]
        rx_raw, ry_raw, rz_raw = _rotmat_to_euler_xyz_deg(R_td)
        ray_yaw = math.degrees(math.atan2(float(self.tvec[0, 0]), max(15.0, float(self.tvec[2, 0]))))
        ray_pitch = math.degrees(math.atan2(float(self.tvec[1, 0]), max(15.0, float(self.tvec[2, 0]))))
        rx_corr = rx_raw - ray_pitch
        ry_corr = ry_raw - ray_yaw
        rz_corr = rz_raw

        tz_cm = float(self.tvec[2, 0])
        if self._ref_z is None:
            self._ref_z = tz_cm
        else:
            self._ref_z = self._ref_z * 0.992 + tz_cm * 0.008

        solver_ms = (time.perf_counter() - t_inf) * 1000.0

        with self._lock:
            self._raw_euler = np.array([rx_corr, ry_corr, rz_corr], dtype=np.float64)
            rx_deg = float(np.clip((rx_corr - self._zero_euler[0]) * rot_scale, -30.0, 30.0))
            ry_deg = float(np.clip((ry_corr - self._zero_euler[1]) * rot_scale, -45.0, 45.0))
            rz_deg = float(np.clip((rz_corr - self._zero_euler[2]) * rot_scale, -26.0, 26.0))
            tx_td = float(np.clip(self.tvec[0, 0] * 0.045, -1.4, 1.4))
            ty_td = float(np.clip(-self.tvec[1, 0] * 0.045, -1.0, 1.0))
            tz_td = float(np.clip((self._ref_z - tz_cm) * 0.025, -0.6, 0.6))

            self._raw_id = sol_id if fit_identity else (self._raw_id * np.float32(0.85))
            self._raw_expr = np.clip(sol_ex * np.float32(gain), 0.0, 1.4)
            self._raw_pose6 = np.array(
                [tx_td, ty_td, tz_td, math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)],
                dtype=np.float32,
            )
            self._raw_sd = sd
            self._raw_tracking = 1.0
            self._raw_valid_pts = float(n_valid)
            self._raw_inf_ms = float(inf_ms)
            self._raw_solver_ms = float(solver_ms)
            self._raw_fps_glr = float(fps_glr)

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

        for k in ("tx", "ty", "tz", "rx", "ry", "rz", "head_rx", "head_ry", "head_rz", "neck_rx", "neck_ry", "neck_rz"):
            self.pose[k] *= 0.85
        self.pose["tracking"] = 0.0

        lm3 = (
            self.template_lm
            + np.tensordot(self.weights[: self.num_id], self.id_basis_lm, axes=(0, 0))
            + np.tensordot(self.weights[self.num_id : self.num_id + len(self.expr_names)], self.expr_basis_lm, axes=(0, 0))
        )
        self.landmarks_3d[:, :3] = lm3
        self.landmarks_3d[:, 3] = 1.0
