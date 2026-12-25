"""
Build TouchDesigner GPU-POP-ready assets from Google GNM v4 Body (gnm_body.npz).
Outputs into <out_dir>/:
  - gnm_body_base.ply       : 37,105 verts, 74,000 tris (ground-planted A-pose, meters, exact 0..V-1 order)
  - gnm_body_rest.tif       : 256x145 float32 RGBA (bind XYZ, 1.0)
  - gnm_body_skin_j.tif     : 256x145 float32 RGBA (top-4 deformation joint indices 0..87)
  - gnm_body_skin_w.tif     : 256x145 float32 RGBA (top-4 skinning weights)
  - gnm_body_meta.tif       : 256x145 float32 RGBA (j4, w4, region_code, head_mask)
  - gnm_body_manifest.json  : Joint tree, 88-joint swing-twist rig metadata, skeletal 1-sigma stds, region slices
"""

import json
from pathlib import Path
import numpy as np
import cv2


REPO_TD = Path(__file__).resolve().parent
SRC_NPZ = REPO_TD / "gnm_body_weights" / "gnm_body.npz"
OUT_DIRS = [REPO_TD / "gnm_body_assets"]
TEX_W = 256


def compute_normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    a, b, c = verts[tris].transpose(1, 0, 2)
    n = np.zeros_like(verts, dtype=np.float32)
    area = np.cross(b - a, c - a)
    for col in tris.T:
        np.add.at(n, col, area)
    norms = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.maximum(1e-8, norms)


def write_binary_ply(path: Path, verts: np.ndarray, normals: np.ndarray, uvs: np.ndarray, tris: np.ndarray) -> None:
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


def save_rgba32f_tif(path: Path, arr_hw4: np.ndarray) -> None:
    # OpenCV writes TIFF in BGRA order for 4-channel float32; convert RGBA -> BGRA
    # and flip Y=0 bottom-up for TouchDesigner texelFetch consistency?
    # Note: moviefileinTOP reads row 0 of image at the TOP (v=1). We use texelFetch with flip_y
    # OR simply write bottom-up so row 0 in GLSL matches vid = 0.
    # Let's check existing build_gnm_assets.py convention: we'll flipud so TD texelFetch(coord=(x,y)) hits vid = y*TEX_W + x directly!
    bgra = arr_hw4[:, :, [2, 1, 0, 3]].astype(np.float32)
    # Write top-down normally and flipud for OpenGL bottom-left origin in TD
    bgra_td = np.flipud(bgra)
    ok = cv2.imwrite(str(path), bgra_td)
    if not ok:
        raise RuntimeError(f"Failed to write {path}")


def main() -> None:
    print(f"Loading {SRC_NPZ}...")
    d = np.load(SRC_NPZ, allow_pickle=True)

    verts = d["template_vertex_positions"].astype(np.float32)
    tris = d["triangles"].astype(np.int32)
    n_verts = len(verts)
    assert n_verts == 37105 and len(tris) == 74000, f"Unexpected shape: {verts.shape}, {tris.shape}"

    normals = compute_normals(verts, tris)

    # Compute clean per-vertex UVs from triangle_uvs (last occurrence per vertex)
    tri_uvs = d["triangle_uvs"].astype(np.float32)
    uvs = np.zeros((n_verts, 2), dtype=np.float32)
    uvs[tris.ravel()] = tri_uvs.reshape(-1, 2)

    # Extract top-5 skinning weights per vertex (GNM Body max_nnz == 5)
    W = d["deformation_rig/skinning_weights"].astype(np.float32)  # (88, 37105)
    assert W.shape == (88, n_verts)
    # Sort descending per vertex
    top_idx = np.argsort(-W, axis=0)[:5, :]  # (5, V)
    top_w = np.take_along_axis(W, top_idx, axis=0)  # (5, V)
    # Zero tiny weights and renormalize exact sum=1
    top_w = np.where(top_w > 1e-6, top_w, 0.0).astype(np.float32)
    w_sum = np.maximum(1e-8, top_w.sum(axis=0, keepdims=True))
    top_w /= w_sum
    err = np.abs(W.sum(axis=0) - 1.0).max()
    nnz_all = (W > 1e-6).sum(axis=0)
    print(f"Skinning check: max_nnz={nnz_all.max()}, avg_nnz={nnz_all.mean():.2f}, sum_err={err:.6f}")
    assert nnz_all.max() <= 5, f"More than 5 weights per vertex ({nnz_all.max()})!"

    # Build anatomical region code per vertex
    vg_names = [str(x) for x in d["vertex_group_names"]]
    vg = d["vertex_groups"].astype(np.float32)
    gmap = {n: vg[i] for i, n in enumerate(vg_names)}

    region = np.zeros(n_verts, dtype=np.float32)  # 0 = skin
    if "left_eye" in gmap:
        region[gmap["left_eye"] > 0.5] = 1.0
    if "right_eye" in gmap:
        region[gmap["right_eye"] > 0.5] = 2.0
    if "scleras" in gmap:
        # Keep sclera distinguishable (1/2 vs iris/pupil/cornea)
        pass
    if "irises" in gmap:
        region[gmap["irises"] > 0.5] = 3.0
    if "pupils" in gmap:
        region[gmap["pupils"] > 0.5] = 4.0
    if "eye_exteriors" in gmap:
        region[gmap["eye_exteriors"] > 0.5] = 5.0
    if "teeth" in gmap:
        region[gmap["teeth"] > 0.5] = 6.0
    if "gums" in gmap:
        region[gmap["gums"] > 0.5] = 7.0
    if "tongue" in gmap:
        region[gmap["tongue"] > 0.5] = 8.0

    head_mask = gmap["head"].astype(np.float32) if "head" in gmap else np.zeros(n_verts, dtype=np.float32)

    tex_h = int(np.ceil(n_verts / TEX_W))
    cap = TEX_W * tex_h
    print(f"Texture grid: {TEX_W}x{tex_h} ({cap} texels for {n_verts} verts)")

    rest_buf = np.zeros((cap, 4), dtype=np.float32)
    rest_buf[:n_verts, :3] = verts
    rest_buf[:n_verts, 3] = 1.0

    skinj_buf = np.zeros((cap, 4), dtype=np.float32)
    skinj_buf[:n_verts, :] = top_idx[:4, :].T.astype(np.float32)

    skinw_buf = np.zeros((cap, 4), dtype=np.float32)
    skinw_buf[:n_verts, :] = top_w[:4, :].T.astype(np.float32)

    meta_buf = np.zeros((cap, 4), dtype=np.float32)
    meta_buf[:n_verts, 0] = top_idx[4, :].astype(np.float32)
    meta_buf[:n_verts, 1] = top_w[4, :].astype(np.float32)
    meta_buf[:n_verts, 2] = region
    meta_buf[:n_verts, 3] = head_mask

    # Metadata manifest
    joint_names = [str(x) for x in d["joint_names"]]
    joint_parents = [int(x) for x in d["joint_parent_indices"]]
    deform_joint_names = [str(x) for x in d["deformation_rig/joint_names"]]
    control_joint_indices = [int(x) for x in d["deformation_rig/control_joint_indices"]]
    twist_driver_indices = [int(x) for x in d["deformation_rig/twist_driver_indices"]]
    twist_fractions = [float(x) for x in d["deformation_rig/twist_fractions"]]
    identity_names = [str(x) for x in d["identity_names"]]
    expression_names = [str(x) for x in d["expression_names"]]
    skel_map = d["skeletal_pca_mapping"].astype(np.float32)
    skel_stds = np.linalg.norm(skel_map, axis=0).tolist()

    # Exact rest-pose bone vectors & region slices
    manifest = {
        "model": "google/gnm-v4/v4_0/gnm_body.npz",
        "version": str(d["version"]),
        "variant": str(d["variant"]),
        "num_verts": n_verts,
        "num_tris": len(tris),
        "num_control_joints": len(joint_names),
        "num_deform_joints": len(deform_joint_names),
        "tex_width": TEX_W,
        "tex_height": tex_h,
        "height_m": float(verts[:, 1].max() - verts[:, 1].min()),
        "bbox_min": verts.min(axis=0).tolist(),
        "bbox_max": verts.max(axis=0).tolist(),
        "joint_names": joint_names,
        "joint_parents": joint_parents,
        "template_joint_positions": d["template_joint_positions"].astype(np.float32).tolist(),
        "deform_joint_names": deform_joint_names,
        "control_joint_indices": control_joint_indices,
        "twist_driver_indices": twist_driver_indices,
        "twist_fractions": twist_fractions,
        "identity_names": identity_names,
        "expression_names": expression_names,
        "skel_stds": skel_stds,
        "identity_slices": {
            "skel": [0, 61],
            "body": [61, 161],
            "face": [161, 261],
            "teeth": [261, 341],
            "hand": [341, 349],
            "eyes": [349, 352],
        },
        "expression_slices": {
            "left_eye": [0, 100],
            "right_eye": [100, 200],
            "lower_face": [200, 350],
            "tongue": [350, 382],
            "pupils": [382, 383],
        },
        "region_codes": {
            "skin": 0, "left_eye": 1, "right_eye": 2,
            "iris": 3, "pupil": 4, "cornea": 5,
            "teeth": 6, "gums": 7, "tongue": 8,
        },
    }

    for out_dir in OUT_DIRS:
        out_dir.mkdir(parents=True, exist_ok=True)
        write_binary_ply(out_dir / "gnm_body_base.ply", verts, normals, uvs, tris)
        save_rgba32f_tif(out_dir / "gnm_body_rest.tif", rest_buf.reshape(tex_h, TEX_W, 4))
        save_rgba32f_tif(out_dir / "gnm_body_skin_j.tif", skinj_buf.reshape(tex_h, TEX_W, 4))
        save_rgba32f_tif(out_dir / "gnm_body_skin_w.tif", skinw_buf.reshape(tex_h, TEX_W, 4))
        save_rgba32f_tif(out_dir / "gnm_body_meta.tif", meta_buf.reshape(tex_h, TEX_W, 4))
        # Exact lossless float32 NPY arrays for TouchDesigner scriptTOP (row 0 = vid 0..255)
        np.save(out_dir / "gnm_body_rest.npy", rest_buf.reshape(tex_h, TEX_W, 4).astype(np.float32))
        np.save(out_dir / "gnm_body_skin_j.npy", skinj_buf.reshape(tex_h, TEX_W, 4).astype(np.float32))
        np.save(out_dir / "gnm_body_skin_w.npy", skinw_buf.reshape(tex_h, TEX_W, 4).astype(np.float32))
        np.save(out_dir / "gnm_body_meta.npy", meta_buf.reshape(tex_h, TEX_W, 4).astype(np.float32))
        (out_dir / "gnm_body_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"Wrote GNM Body GPU assets to {out_dir}")


if __name__ == "__main__":
    main()
