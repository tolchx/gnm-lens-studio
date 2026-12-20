"""
Build TouchDesigner POP-ready GPU assets from Google GNM v4 OpenXR Head & GLR v4 metadata.
Outputs into ./gnm_assets/:
  - gnm_base.ply        : Base head mesh (eye-centered, cm) with exact vertex ordering 0..N-1
  - gnm_morphs.npy      : 32-bit float RGBA array (1024x1581) packing 93 morph targets (24 id + 68 expr + 1 contour)
  - gnm_meta.npy        : 32-bit float RGBA array (1024x17) packing neck weight, region code, neck fade, exterior mask
  - gnm_solver_data.npz : Pre-indexed 729-landmark bases for real-time GPU/NumPy Cholesky fitting
  - gnm_manifest.json   : Exact dimensions, shape names, and pivot metadata for TD shaders & scripts
"""

import json
from pathlib import Path
import numpy as np


TD_DIR = Path(__file__).resolve().parent
REPO_ROOT = TD_DIR.parent
OUT_DIR = TD_DIR / "gnm_assets"
NUM_ID_MODES = 24
TEX_WIDTH = 1024


def compute_normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    a, b, c = verts[tris].transpose(1, 0, 2)
    n = np.zeros_like(verts, dtype=np.float32)
    area = np.cross(b - a, c - a)
    for col in tris.T:
        np.add.at(n, col, area)
    norms = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.maximum(1e-8, norms)


def write_binary_ply(path: Path, verts: np.ndarray, normals: np.ndarray, uvs: np.ndarray, tris: np.ndarray) -> None:
    """Write binary little-endian PLY preserving exact 0..N-1 vertex order."""
    n_verts = len(verts)
    n_faces = len(tris)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n_verts}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float nx\n"
        "property float ny\n"
        "property float nz\n"
        "property float s\n"
        "property float t\n"
        f"element face {n_faces}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    ).encode("ascii")

    v_dtype = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
        ("s", "<f4"), ("t", "<f4"),
    ])
    v_buf = np.empty(n_verts, dtype=v_dtype)
    v_buf["x"], v_buf["y"], v_buf["z"] = verts[:, 0], verts[:, 1], verts[:, 2]
    v_buf["nx"], v_buf["ny"], v_buf["nz"] = normals[:, 0], normals[:, 1], normals[:, 2]
    v_buf["s"], v_buf["t"] = uvs[:, 0], uvs[:, 1]

    f_dtype = np.dtype([("cnt", "u1"), ("i0", "<i4"), ("i1", "<i4"), ("i2", "<i4")])
    f_buf = np.empty(n_faces, dtype=f_dtype)
    f_buf["cnt"] = 3
    f_buf["i0"], f_buf["i1"], f_buf["i2"] = tris[:, 0], tris[:, 1], tris[:, 2]

    with open(path, "wb") as f:
        f.write(header)
        f.write(v_buf.tobytes())
        f.write(f_buf.tobytes())


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    xr_path = REPO_ROOT / "Conversion/weights/gnm-v4/v4_0/gnm_openxr_head.npz"
    meta_path = REPO_ROOT / "Conversion/weights/glr-v4/v4_0/tflite/glr_head_small/metadata.json"

    if not xr_path.exists():
        raise FileNotFoundError(f"Missing GNM weights: {xr_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing GLR metadata: {meta_path}")

    d = np.load(xr_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    lm_indices = np.array(
        meta["signatures"][0]["tasks"][0]["landmarks"]["landmark_indices"],
        dtype=np.int32,
    )
    assert len(lm_indices) == 729

    # Eye-centered coordinates in cm (matches Conversion/export.py & rig.js.txt)
    center = d["template_joint_positions"][2:].mean(0)
    v_full = ((d["template_vertex_positions"] - center) * 100.0).astype(np.float32)
    pivot = ((d["template_joint_positions"][1] - center) * 100.0).astype(np.float32)
    g = dict(zip([str(x) for x in d["vertex_group_names"]], d["vertex_groups"]))

    # Remove eye_interiors quads (same as export.py)
    q = d["quads"]
    q = q[(g["eye_interiors"][q] < 0.5).all(1)]
    idx, q_inv = np.unique(q.ravel(), return_inverse=True)
    q_local = q_inv.reshape(-1, 4)
    tris = np.vstack([q_local[:, :3], q_local[:, [2, 3, 0]]]).astype(np.int32)

    v = v_full[idx]
    n_verts = len(v)
    normals = compute_normals(v, tris)

    # Region encoding (same scheme as export.py)
    w_neck_full = d["skinning_weights"][0].astype(np.float32)
    a = np.clip((d["skinning_weights"][1:].sum(0) - 0.01) / 0.27, 0.0, 1.0)
    fade_full = (a * a * (3.0 - 2.0 * a)).astype(np.float32)

    uv_full = np.zeros((len(v_full), 2), dtype=np.float32)
    uv_full[:, 0] = 0.035 + 0.18 * np.clip((v_full[:, 1] - 2.5) / 7.5, 0.0, 1.0)
    uv_full[:, 1] = 0.02 + 0.46 * fade_full
    for side, eye_joint in [("left_eye", 2), ("right_eye", 3)]:
        take = g[side] > 0.5
        xy = (v_full[take] - (d["template_joint_positions"][eye_joint] - center) * 100.0)[:, :2]
        uv_full[take, 0] = 0.5 + xy[:, 0] * 0.07
        uv_full[take, 1] = 0.2 + xy[:, 1] * 0.07
    uv_full[g["upper_lip"] > 0.5, 0] = 0.006
    uv_full[g["lower_lip"] > 0.5, 0] = 0.014
    uv_full[g["mouth_sock"] > 0.5, 0] = -0.25
    uv_full[g["gums"] > 0.5, 0] = 0.705
    uv_full[g["tongue"] > 0.5, 0] = 0.79
    uv_full[g["teeth"] > 0.5, 0] = 0.91

    uv = uv_full[idx]

    write_binary_ply(OUT_DIR / "gnm_base.ply", v, normals, uv, tris)

    # Build morph bank: 24 identity + 68 OpenXR expressions + 1 contour = 93 shapes
    shape_names = []
    shape_deltas = []

    id_basis_full = (
        d["vertex_identity_basis"][:NUM_ID_MODES]
        - d["joint_identity_basis"][:NUM_ID_MODES, 2:].mean(1)[:, None]
    ) * 100.0
    for i in range(NUM_ID_MODES):
        shape_names.append(f"id{i:02d}")
        shape_deltas.append(id_basis_full[i, idx].astype(np.float32))

    expr_names = [str(k) for k in d["expression_names"]]
    expr_basis_full = (d["expression_basis"] * 100.0).astype(np.float32)
    for i, name in enumerate(expr_names):
        shape_names.append(name)
        shape_deltas.append(expr_basis_full[i, idx])

    # Contour silhouette allowance (from export.py)
    x, y, z = v_full.T
    side = np.clip((np.abs(x) - 4.8) / 2.3, 0.0, 1.0)
    outer = g["skin_exterior"]
    cover = np.zeros_like(v_full)
    cover[:, 0] = outer * x * (0.009 * side + 0.035 * g["ears"] + 0.052 * w_neck_full)
    cover[:, 1] = outer * (0.085 * g["ears"] - 0.055 * g["chin_region"])
    cover[:, 2] = outer * (
        0.15 * np.clip((y - 1.0) / 3.0, 0.0, 1.0) + 0.145 * g["nose_region"] + 0.055 * side
    )
    shape_names.append("contour")
    shape_deltas.append(cover[idx].astype(np.float32))

    num_shapes = len(shape_names)
    rows_per_shape = (n_verts + TEX_WIDTH - 1) // TEX_WIDTH

    morph_tex = np.zeros((num_shapes * rows_per_shape, TEX_WIDTH, 4), dtype=np.float32)
    for k, delta in enumerate(shape_deltas):
        flat = np.zeros((rows_per_shape * TEX_WIDTH, 4), dtype=np.float32)
        flat[:n_verts, :3] = delta
        morph_tex[k * rows_per_shape : (k + 1) * rows_per_shape] = flat.reshape(rows_per_shape, TEX_WIDTH, 4)

    meta_flat = np.zeros((rows_per_shape * TEX_WIDTH, 4), dtype=np.float32)
    meta_flat[:n_verts, 0] = w_neck_full[idx]
    meta_flat[:n_verts, 1] = uv[:, 0]
    meta_flat[:n_verts, 2] = fade_full[idx]
    meta_flat[:n_verts, 3] = g["skin_exterior"][idx]
    meta_tex = meta_flat.reshape(rows_per_shape, TEX_WIDTH, 4)

    np.save(OUT_DIR / "gnm_morphs.npy", morph_tex)
    np.save(OUT_DIR / "gnm_meta.npy", meta_tex)

    # Pre-indexed 729-landmark solver data
    roles = np.zeros(729, dtype=np.int32)
    for i, j in enumerate(lm_indices):
        if g["ears"][j] > 0.5:
            roles[i] = 1
        elif w_neck_full[j] > 0.3:
            roles[i] = 2
        elif g["skin_exterior"][j] < 0.5:
            roles[i] = 3
        elif abs(v_full[j, 0]) > 5.5 or v_full[j, 1] < -9.5:
            roles[i] = 4
        elif v_full[j, 2] < -5.0:
            roles[i] = 5

    inv_map = np.full(len(v_full), -1, dtype=np.int32)
    inv_map[idx] = np.arange(n_verts, dtype=np.int32)
    lm_mesh_indices = inv_map[lm_indices]

    np.savez_compressed(
        OUT_DIR / "gnm_solver_data.npz",
        landmark_indices=lm_indices,
        landmark_mesh_indices=lm_mesh_indices,
        template_lm=v_full[lm_indices],
        id_basis_lm=id_basis_full[:, lm_indices, :].astype(np.float32),
        expr_basis_lm=expr_basis_full[:, lm_indices, :].astype(np.float32),
        expr_names=np.array(expr_names),
        neck_weights_lm=w_neck_full[lm_indices],
        roles_lm=roles,
        neck_pivot=pivot,
        eye_left_pos=((d["template_joint_positions"][2] - center) * 100.0).astype(np.float32),
        eye_right_pos=((d["template_joint_positions"][3] - center) * 100.0).astype(np.float32),
    )

    manifest = {
        "num_vertices": int(n_verts),
        "num_triangles": int(len(tris)),
        "num_shapes": int(num_shapes),
        "num_id_modes": int(NUM_ID_MODES),
        "num_expressions": int(len(expr_names)),
        "tex_width": int(TEX_WIDTH),
        "rows_per_shape": int(rows_per_shape),
        "morph_tex_height": int(num_shapes * rows_per_shape),
        "neck_pivot": [float(x) for x in pivot],
        "shape_names": shape_names,
    }
    (OUT_DIR / "gnm_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(
        f"Built TouchDesigner POP assets in {OUT_DIR}: "
        f"verts={n_verts}, tris={len(tris)}, shapes={num_shapes}, "
        f"morph_tex={TEX_WIDTH}x{num_shapes * rows_per_shape}"
    )


if __name__ == "__main__":
    main()
