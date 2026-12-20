"""
TouchDesigner-native GPU runtime for Google GLR v4 (729 landmarks) + GNM v4 OpenXR Head Solver.
Runs ONNX Runtime DirectML on GPU (~3.5 ms on RTX 4090) and solves 24 identity modes,
30 OpenXR expressions, 6-DoF head pose, and neck counter-rotation in vectorized NumPy (<0.6 ms).
"""

import json
import math
import sys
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


# Active OpenXR expression channels solved directly from the 729 GLR landmarks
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
]


def _unwarp(v: np.ndarray) -> np.ndarray:
    a = np.abs(v)
    return np.where(a <= 1.0, v, np.sign(v) / np.maximum(0.02, 2.0 - a))


def _rotmat_to_euler_xyz_deg(R: np.ndarray) -> tuple[float, float, float]:
    """Extract TouchDesigner XYZ Euler angles (degrees) from a 3x3 right-handed rotation matrix R = Rz @ Ry @ Rx."""
    sy = math.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
    if sy > 1e-6:
        rx = math.atan2(R[2, 1], R[2, 2])
        ry = math.atan2(-R[2, 0], sy)
        rz = math.atan2(R[1, 0], R[0, 0])
    else:
        rx = math.atan2(-R[1, 2], R[1, 1])
        ry = math.atan2(-R[2, 0], sy)
        rz = 0.0
    return (math.degrees(rx), math.degrees(ry), math.degrees(rz))


class GNMTracker:
    """Real-time GLR-v4 729-landmark tracker + GNM v4 OpenXR Cholesky solver."""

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

        # Indices of active expressions solved directly from GLR landmarks
        self.solved_expr_indices = np.array(
            [self.expr_name_to_idx[n] for n in SOLVED_EXPR_NAMES if n in self.expr_name_to_idx],
            dtype=np.int32,
        )
        self.solved_expr_basis = self.expr_basis_lm[self.solved_expr_indices]  # (E, 729, 3)
        self.num_solved_expr = len(self.solved_expr_indices)

        # Rigid facial landmarks for stable 6-DoF solvePnP
        expr_mag = np.linalg.norm(self.expr_basis_lm, axis=2).max(axis=0)
        rigid_mask = (self.roles_lm == 0) & (self.neck_weights_lm < 0.05) & (expr_mag < 0.35)
        rigid_candidates = np.where(rigid_mask)[0]
        if len(rigid_candidates) < 20:
            rigid_candidates = np.where((self.roles_lm == 0) & (self.neck_weights_lm < 0.1))[0]
        step = max(1, len(rigid_candidates) // 48)
        self.pnp_indices = rigid_candidates[::step][:48]

        # Template reference eye aperture (cm) for crisp blink detection (matching rig.js.txt: 170/179, 541/550)
        self._base_eye_gap_l = max(0.3, float(self.template_lm[170, 1] - self.template_lm[179, 1]))
        self._base_eye_gap_r = max(0.3, float(self.template_lm[541, 1] - self.template_lm[550, 1]))

        # Initialize ONNX Runtime DirectML session on GPU
        providers = ort.get_available_providers()
        use_providers = ["DmlExecutionProvider", "CPUExecutionProvider"] if "DmlExecutionProvider" in providers else ["CPUExecutionProvider"]
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.sess = ort.InferenceSession(str(MODEL_PATH), sess_options=opts, providers=use_providers)
        self.active_provider = self.sess.get_providers()[0]
        self.inp_name = self.sess.get_inputs()[0].name
        self.out_name = self.sess.get_outputs()[0].name

        # Fast YuNet ONNX face detector (230 KB) for instant 1-frame full-frame face lock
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

        # Optional Haar cascade fallback
        self.face_cascade = None
        if self.yunet is None and hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            try:
                cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                cc = cv2.CascadeClassifier(cascade_path)
                if not cc.empty():
                    self.face_cascade = cc
            except Exception:
                self.face_cascade = None
        self._scan_phase = 0

        self.reset()

    def reset(self) -> None:
        self.has_lock = False
        self.lock_frames = 0
        self.miss_frames = 0
        self.crop_box = None
        self.rvec = np.array([[0.0], [0.0], [0.0]], dtype=np.float64)
        self.tvec = np.array([[0.0], [0.0], [65.0]], dtype=np.float64)
        self._ref_z = None
        self.id_weights = np.zeros(self.num_id, dtype=np.float32)
        self.expr_weights = np.zeros(len(self.expr_names), dtype=np.float32)
        self.weights = np.zeros(self.num_shapes, dtype=np.float32)
        self.weights[self.shape_index["contour"]] = 0.78
        self.landmarks_2d = np.zeros((729, 3), dtype=np.float32)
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
            "inference_ms": 0.0, "fps_glr": 0.0,
        }
        self._zero_euler = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        self._raw_euler = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        self._last_t = time.perf_counter()

    def calibrate_neutral(self) -> None:
        """Capture current head orientation as the neutral (0, 0, 0) center pose."""
        self._zero_euler = self._raw_euler.copy()
        self._ref_z = float(self.tvec[2, 0])

    def _find_crop(self, rgb_topdown: np.ndarray) -> tuple[float, float, float]:
        h, w = rgb_topdown.shape[:2]
        if self.has_lock and self.crop_box is not None:
            return self.crop_box

        # Fast YuNet face detector (runs only when acquiring initial lock!)
        if self.yunet is not None:
            try:
                if self._yunet_size != (w, h):
                    self.yunet.setInputSize((w, h))
                    self._yunet_size = (w, h)
                bgr_u8 = np.ascontiguousarray(np.clip(rgb_topdown[:, :, ::-1] * 255.0, 0.0, 255.0), dtype=np.uint8)
                _, faces = self.yunet.detect(bgr_u8)
                if faces is not None and len(faces) > 0:
                    # Pick largest / highest-confidence face
                    best = max(faces, key=lambda r: float(r[2] * r[3]) * float(r[-1]))
                    fx, fy, fw, fh = float(best[0]), float(best[1]), float(best[2]), float(best[3])
                    cx = fx + 0.5 * fw
                    cy = fy + 0.48 * fh
                    side = max(fw, fh) * 1.80
                    return (cx, cy, side)
            except Exception:
                pass

        if self.face_cascade is not None:
            scale = 320.0 / max(w, h)
            small = cv2.resize(
                rgb_topdown,
                (max(32, int(w * scale)), max(32, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
            gray = cv2.cvtColor((small * 255.0).astype(np.uint8), cv2.COLOR_RGB2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4, minSize=(30, 30))
            if len(faces) > 0:
                fx, fy, fw, fh = max(faces, key=lambda r: r[2] * r[3])
                cx = (fx + 0.5 * fw) / scale
                cy = (fy + 0.52 * fh) / scale
                side = max(fw, fh) * 1.75 / scale
                return (cx, cy, side)

        presets = [
            (0.50, 0.48, 0.78),
            (0.50, 0.46, 1.00),
            (0.50, 0.45, 0.55),
            (0.35, 0.48, 0.65),
            (0.65, 0.48, 0.65),
        ]
        px_f, py_f, s_f = presets[self._scan_phase % len(presets)]
        self._scan_phase += 1
        return (w * px_f, h * py_f, min(w, h) * s_f)

    def _extract_crop_448(self, rgb_topdown: np.ndarray, cx: float, cy: float, side: float) -> tuple[np.ndarray, float, float, float]:
        h, w = rgb_topdown.shape[:2]
        side = max(48.0, float(side))
        half = 0.5 * side
        x0, y0 = int(round(cx - half)), int(round(cy - half))
        x1, y1 = int(round(cx + half)), int(round(cy + half))

        pad_l = max(0, -x0)
        pad_t = max(0, -y0)
        pad_r = max(0, x1 - w)
        pad_b = max(0, y1 - h)

        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(w, x1), min(h, y1)
        patch = rgb_topdown[sy0:sy1, sx0:sx1]
        if pad_l or pad_t or pad_r or pad_b:
            patch = cv2.copyMakeBorder(
                patch, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(0.0, 0.0, 0.0)
            )
        if patch.size == 0:
            patch = np.zeros((448, 448, 3), dtype=np.float32)
        resized = cv2.resize(patch, (448, 448), interpolation=cv2.INTER_LINEAR)
        # IMPORTANT: Google GLR.onnx expects float32 RGB in [0.0, 255.0] (SnapML scale=1.0 on 8-bit texture)!
        nchw = np.ascontiguousarray(np.transpose(resized * 255.0, (2, 0, 1))[None], dtype=np.float32)
        return nchw, cx, cy, side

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
        """Run one tracking + GNM solve step and update weights, pose, and 3D landmarks."""
        contour_idx = self.shape_index["contour"]

        if not track_active or td_rgba_bottomup is None or td_rgba_bottomup.ndim != 3:
            self._apply_manual(contour, manual_jaw, manual_smile, manual_blink, manual_id)
            return

        # Convert TD bottom-up RGBA float32 [0,1] -> top-down RGB float32 [0,1]
        # Mirror horizontally when mirror=True so webcam behaves like a natural mirror!
        if mirror:
            rgb = np.ascontiguousarray(td_rgba_bottomup[::-1, ::-1, :3], dtype=np.float32)
        else:
            rgb = np.ascontiguousarray(td_rgba_bottomup[::-1, :, :3], dtype=np.float32)

        h, w = rgb.shape[:2]
        if h < 16 or w < 16:
            self._apply_manual(contour, manual_jaw, manual_smile, manual_blink, manual_id)
            return

        cx, cy, side = self._find_crop(rgb)
        inp, cx, cy, side = self._extract_crop_448(rgb, cx, cy, side)

        t0 = time.perf_counter()
        raw = self.sess.run([self.out_name], {self.inp_name: inp})[0].reshape(729, 3)
        inf_ms = (time.perf_counter() - t0) * 1000.0

        # Decode landmarks exactly as in Conversion/rig.js.txt
        ux = _unwarp(raw[:, 0])
        uy = _unwarp(raw[:, 1])
        sd = 0.5 * np.exp(0.5 * np.clip(raw[:, 2], -12.0, 4.0))

        eye_sep = abs(float(raw[170, 0] - raw[541, 0]))
        valid_mask = sd < 0.045
        n_valid = int(valid_mask.sum())
        locked = (
            (0.08 < eye_sep < 1.45)
            and (n_valid >= 120)
            and (abs(float(raw[1, 0])) < 1.1)
            and (abs(float(raw[1, 1])) < 1.1)
        )

        self.pose["inference_ms"] = float(inf_ms)
        now = time.perf_counter()
        dt = max(1e-4, now - self._last_t)
        self._last_t = now
        self.pose["fps_glr"] = float(0.85 * self.pose["fps_glr"] + 0.15 * (1.0 / dt))

        if not locked:
            self.miss_frames += 1
            if self.miss_frames > 12:
                self.has_lock = False
                self.crop_box = None
                self._ref_z = None
                self.pose["tracking"] = 0.0
                self.pose["valid_pts"] = float(n_valid)
                self._apply_manual(contour, manual_jaw, manual_smile, manual_blink, manual_id)
            return

        self.miss_frames = 0
        self.has_lock = True
        self.lock_frames += 1

        # Pixel coordinates in full image (x right, y down)
        px = cx + ux * 0.5 * side
        py = cy + uy * 0.5 * side
        self.landmarks_2d[:, 0] = px / float(w)
        self.landmarks_2d[:, 1] = py / float(h)
        self.landmarks_2d[:, 2] = sd

        # Adaptive smooth face crop driven by confident core face landmarks
        face_good = valid_mask & (self.roles_lm == 0)
        if face_good.sum() >= 30:
            xmin, xmax = float(px[face_good].min()), float(px[face_good].max())
            ymin, ymax = float(py[face_good].min()), float(py[face_good].max())
            new_cx = 0.5 * (xmin + xmax)
            new_cy = 0.5 * (ymin + ymax)
            new_side = max((xmax - xmin) * 1.55, (ymax - ymin) * 1.38, 64.0)
            if self.crop_box is None:
                self.crop_box = (new_cx, new_cy, new_side)
            else:
                a_crop = 0.45
                self.crop_box = (
                    self.crop_box[0] * (1.0 - a_crop) + new_cx * a_crop,
                    self.crop_box[1] * (1.0 - a_crop) + new_cy * a_crop,
                    self.crop_box[2] * (1.0 - a_crop) + new_side * a_crop,
                )

        # --- 3D Head Pose via OpenCV solvePnP on rigid facial landmarks ---
        # S = diag(1, -1, -1) maps GNM (+X right, +Y up, +Z toward camera)
        # into OpenCV camera object space (+X right, +Y down, +Z away from camera).
        focal = float(max(w, h)) * 1.0
        K_cam = np.array([[focal, 0.0, w * 0.5], [0.0, focal, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)

        pnp_good = [i for i in self.pnp_indices if valid_mask[i]]
        if len(pnp_good) >= 8:
            idx_pnp = np.array(pnp_good, dtype=np.int32)
            pts3d_gnm = self.template_lm[idx_pnp] + np.tensordot(self.id_weights, self.id_basis_lm[:, idx_pnp, :], axes=(0, 0))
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

        # --- 2-Iteration Vectorized Full-729-Landmark Gauss-Newton GNM Solver ---
        R_cv, _ = cv2.Rodrigues(self.rvec)
        S_diag = np.array([1.0, -1.0, -1.0], dtype=np.float64)
        M = (R_cv * S_diag[None, :]).astype(np.float64)  # p_cam = M @ v_gnm + t_cam
        t_cam = self.tvec.reshape(3).astype(np.float64)

        use_mask = valid_mask & (self.roles_lm <= 4)
        idx_u = np.where(use_mask)[0]
        if len(idx_u) >= 40:
            n_id = self.num_id
            n_ex = self.num_solved_expr
            K_dim = n_id + n_ex + 3

            id_sub = self.id_basis_lm[:, idx_u, :].astype(np.float64)
            ex_sub = self.solved_expr_basis[:, idx_u, :].astype(np.float64)
            base_v = self.template_lm[idx_u].astype(np.float64)
            role_w = np.where(self.roles_lm[idx_u] == 0, 1.0, 0.35)
            # Proper inverse-variance weights in normalized focal units (matching rig.js.txt scale!)
            sd_norm = np.maximum(0.005, sd[idx_u].astype(np.float64) * (side / focal))
            w_invvar = 1.0 / (sd_norm * sd_norm)

            sol_id = self.id_weights.astype(np.float64).copy()
            sol_ex = self.expr_weights[self.solved_expr_indices].astype(np.float64).copy()
            sol_tr = np.zeros(3, dtype=np.float64)

            for _gn_iter in range(2):
                cur_v = (
                    base_v
                    + np.tensordot(sol_id, id_sub, axes=(0, 0))
                    + np.tensordot(sol_ex, ex_sub, axes=(0, 0))
                    + sol_tr[None, :]
                )
                p_cam = cur_v @ M.T + t_cam
                z_cam = np.maximum(12.0, p_cam[:, 2])
                inv_z = 1.0 / z_cam
                u_pred = focal * p_cam[:, 0] * inv_z + w * 0.5
                v_pred = focal * p_cam[:, 1] * inv_z + h * 0.5

                ru = (px[idx_u] - u_pred) / focal
                rv = (py[idx_u] - v_pred) / focal

                du_dp = np.stack([inv_z, np.zeros_like(inv_z), -p_cam[:, 0] * inv_z * inv_z], axis=1)
                dv_dp = np.stack([np.zeros_like(inv_z), inv_z, -p_cam[:, 1] * inv_z * inv_z], axis=1)
                du_dv = du_dp @ M
                dv_dv = dv_dp @ M

                Ju = np.empty((len(idx_u), K_dim), dtype=np.float64)
                Jv = np.empty((len(idx_u), K_dim), dtype=np.float64)
                Ju[:, :n_id] = np.einsum("kni,ni->nk", id_sub, du_dv)
                Jv[:, :n_id] = np.einsum("kni,ni->nk", id_sub, dv_dv)
                Ju[:, n_id : n_id + n_ex] = np.einsum("kni,ni->nk", ex_sub, du_dv)
                Jv[:, n_id : n_id + n_ex] = np.einsum("kni,ni->nk", ex_sub, dv_dv)
                Ju[:, n_id + n_ex :] = du_dv
                Jv[:, n_id + n_ex :] = dv_dv

                err_norm = np.sqrt(ru * ru + rv * rv)
                huber = np.where(err_norm < 0.03, 1.0, 0.03 / np.maximum(1e-6, err_norm))
                wt = w_invvar * role_w * huber

                Jw_u = Ju * wt[:, None]
                Jw_v = Jv * wt[:, None]
                H = Jw_u.T @ Ju + Jw_v.T @ Jv
                g_vec = Jw_u.T @ ru + Jw_v.T @ rv

                # Properly scaled Gaussian MAP priors (calibrated to inverse-variance units!)
                prior_id = 35.0 if fit_identity else 1e9
                prior_ex = 12.0
                prior_tr = 25.0
                for k in range(n_id):
                    H[k, k] += prior_id
                    g_vec[k] -= prior_id * sol_id[k]
                for k in range(n_ex):
                    H[n_id + k, n_id + k] += prior_ex
                    g_vec[n_id + k] -= prior_ex * sol_ex[k]
                for k in range(3):
                    H[n_id + n_ex + k, n_id + n_ex + k] += prior_tr
                    g_vec[n_id + n_ex + k] -= prior_tr * sol_tr[k]

                try:
                    delta = np.linalg.solve(H, g_vec)
                    if not np.isfinite(delta).all():
                        break
                    if fit_identity:
                        sol_id = np.clip(sol_id + delta[:n_id] * 0.75, -2.5, 2.5)
                    sol_ex = np.clip(sol_ex + delta[n_id : n_id + n_ex] * 0.85, 0.0, 1.35)
                    sol_tr = np.clip(sol_tr + delta[n_id + n_ex :] * 0.65, -2.5, 2.5)
                except np.linalg.LinAlgError:
                    break

            # Direct geometric eyelid aperture check (rig.js.txt pairs 170/179 & 541/550) for crisp blinks
            z_head = max(15.0, float(t_cam[2]))
            px_per_cm = focal / z_head
            for side_ch, hi, lo, base_gap in [
                ("eyes_closed_l", 170, 179, self._base_eye_gap_l),
                ("eyes_closed_r", 541, 550, self._base_eye_gap_r),
            ]:
                if sd[hi] < 0.025 and sd[lo] < 0.025 and side_ch in self.expr_name_to_idx:
                    obs_cm = math.hypot(float(px[hi] - px[lo]), float(py[hi] - py[lo])) / px_per_cm
                    blink_geom = float(np.clip(1.0 - (obs_cm / max(0.35, base_gap * 0.92)), 0.0, 1.0))
                    # Boost blink smoothly when eyelids visibly close
                    ex_pos = int(np.where(self.solved_expr_indices == self.expr_name_to_idx[side_ch])[0][0])
                    if blink_geom > 0.35:
                        sol_ex[ex_pos] = max(sol_ex[ex_pos], blink_geom)

            # Temporal smoothing
            alpha_ex = float(np.clip(1.0 - smoothing, 0.12, 0.95))
            alpha_id = 0.16 if self.lock_frames > 6 else 0.40

            if fit_identity:
                self.id_weights = (self.id_weights * (1.0 - alpha_id) + sol_id.astype(np.float32) * alpha_id)
            else:
                self.id_weights *= 0.85

            scaled_ex = np.clip(sol_ex * gain, 0.0, 1.4).astype(np.float32)
            cur_ex = self.expr_weights[self.solved_expr_indices]
            self.expr_weights[self.solved_expr_indices] = cur_ex * (1.0 - alpha_ex) + scaled_ex * alpha_ex

            # Fold residual translation back into tvec
            self.tvec += (M @ sol_tr).reshape(3, 1) * 0.45

        # Assemble 93-weight vector for GPU glslPOP
        self.weights[: self.num_id] = self.id_weights
        self.weights[self.num_id : self.num_id + len(self.expr_names)] = self.expr_weights
        self.weights[contour_idx] = float(contour)

        # --- Exact TouchDesigner Right-Handed 3D Head Rotation: R_td = S @ R_cv @ S ---
        # Compensate perspective off-axis viewing angle from webcam position so looking straight
        # at the camera reads ~0° pitch/yaw instead of biased by screen position.
        R_td = (S_diag[:, None] * R_cv) * S_diag[None, :]
        rx_raw, ry_raw, rz_raw = _rotmat_to_euler_xyz_deg(R_td)
        # Subtract off-axis perspective ray angle (when face sits below/left of optical center)
        ray_yaw = math.degrees(math.atan2(float(self.tvec[0, 0]), max(15.0, float(self.tvec[2, 0]))))
        ray_pitch = math.degrees(math.atan2(float(self.tvec[1, 0]), max(15.0, float(self.tvec[2, 0]))))
        rx_corr = rx_raw - ray_pitch
        ry_corr = ry_raw - ray_yaw
        rz_corr = rz_raw
        self._raw_euler = np.array([rx_corr, ry_corr, rz_corr], dtype=np.float64)

        # Apply user neutral calibration + comfortable anatomical limits
        rx_deg = float(np.clip((rx_corr - self._zero_euler[0]) * rot_scale, -30.0, 30.0))
        ry_deg = float(np.clip((ry_corr - self._zero_euler[1]) * rot_scale, -45.0, 45.0))
        rz_deg = float(np.clip((rz_corr - self._zero_euler[2]) * rot_scale, -26.0, 26.0))

        tz_cm = float(self.tvec[2, 0])
        if self._ref_z is None:
            self._ref_z = tz_cm
        else:
            self._ref_z = self._ref_z * 0.992 + tz_cm * 0.008

        a_pose = float(np.clip(1.0 - smoothing, 0.12, 0.90))

        # Smooth head rotation in radians (used for anatomical neck-pivot skinning!)
        self.pose["head_rx"] = self.pose["head_rx"] * (1.0 - a_pose) + math.radians(rx_deg) * a_pose
        self.pose["head_ry"] = self.pose["head_ry"] * (1.0 - a_pose) + math.radians(ry_deg) * a_pose
        self.pose["head_rz"] = self.pose["head_rz"] * (1.0 - a_pose) + math.radians(rz_deg) * a_pose

        if pose_mode == "bust":
            # Fixed-camera studio bust: shoulders & torso stay 100% anchored,
            # head pivots anatomically on the neck joint inside glsl_gnm_deform!
            for k in ("tx", "ty", "tz", "rx", "ry", "rz"):
                self.pose[k] = self.pose[k] * 0.80
            self.pose["neck_rx"] = self.pose["head_rx"]
            self.pose["neck_ry"] = self.pose["head_ry"]
            self.pose["neck_rz"] = self.pose["head_rz"]
        elif pose_mode == "centered":
            # Fixed center position (no floating tx/ty/tz), gentle rigid head rotation + subtle neck counter-turn
            for k in ("tx", "ty", "tz"):
                self.pose[k] = self.pose[k] * 0.80
            self.pose["rx"] = math.degrees(self.pose["head_rx"])
            self.pose["ry"] = math.degrees(self.pose["head_ry"])
            self.pose["rz"] = math.degrees(self.pose["head_rz"])
            self.pose["neck_rx"] = 0.0
            self.pose["neck_ry"] = 0.0
            self.pose["neck_rz"] = 0.0
        else:
            # Free 6-DoF mode (for AR camera overlay)
            tx_td = float(np.clip(self.tvec[0, 0] * 0.045, -1.4, 1.4))
            ty_td = float(np.clip(-self.tvec[1, 0] * 0.045, -1.0, 1.0))
            tz_td = float(np.clip((self._ref_z - tz_cm) * 0.025, -0.6, 0.6))
            self.pose["tx"] = self.pose["tx"] * (1.0 - a_pose) + tx_td * a_pose
            self.pose["ty"] = self.pose["ty"] * (1.0 - a_pose) + ty_td * a_pose
            self.pose["tz"] = self.pose["tz"] * (1.0 - a_pose) + tz_td * a_pose
            self.pose["rx"] = math.degrees(self.pose["head_rx"])
            self.pose["ry"] = math.degrees(self.pose["head_ry"])
            self.pose["rz"] = math.degrees(self.pose["head_rz"])
            self.pose["neck_rx"] = 0.0
            self.pose["neck_ry"] = 0.0
            self.pose["neck_rz"] = 0.0

        self.pose["tracking"] = 1.0
        self.pose["valid_pts"] = float(n_valid)

        # Update live 729 3D landmark positions (cm) with exact same anatomical neck-pivot skinning!
        lm3 = (
            self.template_lm
            + np.tensordot(self.id_weights, self.id_basis_lm, axes=(0, 0))
            + np.tensordot(self.expr_weights, self.expr_basis_lm, axes=(0, 0))
        )
        if pose_mode == "bust":
            hrx, hry, hrz = self.pose["head_rx"], self.pose["head_ry"], self.pose["head_rz"]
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
        self.landmarks_3d[:, 3] = np.clip(1.0 - sd / 0.045, 0.0, 1.0)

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
            self.pose[k] *= 0.88
        self.pose["tracking"] = 0.0

        lm3 = (
            self.template_lm
            + np.tensordot(self.weights[: self.num_id], self.id_basis_lm, axes=(0, 0))
            + np.tensordot(self.weights[self.num_id : self.num_id + len(self.expr_names)], self.expr_basis_lm, axes=(0, 0))
        )
        self.landmarks_3d[:, :3] = lm3
        self.landmarks_3d[:, 3] = 1.0
