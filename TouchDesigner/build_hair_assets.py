"""
Generate anatomical GPU hair root & grooming tables for Google GNM v4 OpenXR Head in TouchDesigner POPs.
Samples 14,400 area-weighted hair strands across the exact GNM skull scalp (avoiding face, brows, ears, neck)
with natural layered haircut lengths, coherent spatial clumping, and live head-collision anchor indices.
"""

import json
from pathlib import Path
import numpy as np


TD_DIR = Path(__file__).resolve().parent
REPO_ROOT = TD_DIR.parent / "gnm-lens-studio"
if not (REPO_ROOT / "Conversion/weights").exists():
    REPO_ROOT = TD_DIR.parent
ASSETS_DIR = TD_DIR / "gnm_assets"

NUM_STRANDS = 14400
SEGMENTS = 12
TEX_W = 128
TEX_H = 128  # 128*128 = 16384 >= 14400
NUM_CLUMPS = 220


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    xr_path = REPO_ROOT / "Conversion/weights/gnm-v4/v4_0/gnm_openxr_head.npz"
    d = np.load(xr_path)

    center = d["template_joint_positions"][2:].mean(0)
    v_full = ((d["template_vertex_positions"] - center) * 100.0).astype(np.float32)
    g = dict(zip([str(x) for x in d["vertex_group_names"]], d["vertex_groups"]))
    w_neck = d["skinning_weights"][0].astype(np.float32)

    # Exact same vertex filter & triangulation as build_gnm_assets.py so vertex indices match gnm_base.ply 1:1!
    q = d["quads"]
    q = q[(g["eye_interiors"][q] < 0.5).all(1)]
    idx, q_inv = np.unique(q.ravel(), return_inverse=True)
    q_local = q_inv.reshape(-1, 4)
    tris = np.vstack([q_local[:, :3], q_local[:, [2, 3, 0]]]).astype(np.int32)

    v = v_full[idx]
    ext = g["skin_exterior"][idx]
    ears = g["ears"][idx]
    forehead = g["forehead_region"][idx]
    neck_w = w_neck[idx]

    # Compute triangle centroids and anatomical scalp mask
    tri_pts = v[tris]  # (T, 3, 3)
    tc = tri_pts.mean(axis=1)  # (T, 3)
    tx, ty, tz = tc[:, 0], tc[:, 1], tc[:, 2]

    tri_ext = ext[tris].mean(axis=1)
    tri_ears = ears[tris].max(axis=1)
    tri_fore = forehead[tris].mean(axis=1)
    tri_neck = neck_w[tris].mean(axis=1)

    # Broad candidate scalp mask (slightly wider near hairline, then feathered per-strand for organic edge!)
    hairline_coarse = 3.85 - 0.16 * (np.abs(tx) / 6.0) ** 2
    in_crown_front = (tz > -4.8) & (ty > hairline_coarse)
    in_temples = (tz <= -4.8) & (tz > -9.2) & (ty > -1.0 + 0.22 * (tz + 9.2))
    nape_y = -6.8 + 0.085 * (tx ** 2)
    in_back = (tz <= -9.2) & (ty > nape_y) & (tri_neck < 0.42)

    scalp_mask = (tri_ext > 0.85) & (tri_ears < 0.15) & (in_crown_front | in_temples | in_back)
    scalp_tris = np.where(scalp_mask)[0]
    assert len(scalp_tris) > 500, f"Too few scalp triangles: {len(scalp_tris)}"

    # Oversample and apply per-strand smooth organic hairline feathering (eliminates polygonal zig-zag hairline!)
    a, b, c = tri_pts[scalp_tris, 0], tri_pts[scalp_tris, 1], tri_pts[scalp_tris, 2]
    areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    crown_boost = np.where(ty[scalp_tris] > 4.5, 1.65, 1.0)
    weights = areas * crown_boost
    probs = weights / weights.sum()

    rng = np.random.default_rng(2026)
    oversample = int(NUM_STRANDS * 2.2)
    cand_idx = rng.choice(len(scalp_tris), size=oversample, replace=True, p=probs)
    cand_tris = scalp_tris[cand_idx]

    r1 = np.sqrt(rng.random(oversample, dtype=np.float32))
    r2 = rng.random(oversample, dtype=np.float32)
    b0_c = 1.0 - r1
    b1_c = r1 * (1.0 - r2)
    b2_c = r1 * r2

    v0_c, v1_c, v2_c = tris[cand_tris, 0], tris[cand_tris, 1], tris[cand_tris, 2]
    rp_c = b0_c[:, None] * v[v0_c] + b1_c[:, None] * v[v1_c] + b2_c[:, None] * v[v2_c]
    px_c, py_c, pz_c = rp_c[:, 0], rp_c[:, 1], rp_c[:, 2]

    # Clean anatomical hairline with tight subtle feathering (no stray hairs on forehead!)
    exact_hl = 5.45 - 0.18 * (np.abs(px_c) / 5.5) ** 2 + 0.12 * np.cos(px_c * 0.50) + rng.normal(0.0, 0.12, oversample)
    # Clean temple curve sweeping naturally around ears
    temple_hl = -0.15 + 0.22 * (pz_c + 9.0) + rng.normal(0.0, 0.12, oversample)
    keep = np.where(
        pz_c > -4.6,
        py_c > exact_hl,
        np.where(pz_c > -9.2, py_c > temple_hl, True),
    )
    valid_ids = np.where(keep)[0]
    assert len(valid_ids) >= NUM_STRANDS, f"Need {NUM_STRANDS}, got {len(valid_ids)}"
    sel = valid_ids[:NUM_STRANDS]

    v0, v1, v2 = v0_c[sel], v1_c[sel], v2_c[sel]
    b0, b1, b2 = b0_c[sel], b1_c[sel], b2_c[sel]
    root_pos = rp_c[sel]

    # Natural layered haircut length factor (in cm total strand length, scaled live by Hairlength slider)
    # Soft organic bangs framing the forehead, full natural volume on crown & sides, flowing back
    rx, ry, rz = root_pos[:, 0], root_pos[:, 1], root_pos[:, 2]
    front_factor = np.clip((rz + 4.0) / 8.0, 0.0, 1.0)
    nape_factor = np.clip((-ry - 3.0) / 4.5, 0.0, 1.0)
    base_len_cm = 17.5 - 4.2 * front_factor - 4.0 * nape_factor + rng.normal(0.0, 1.8, NUM_STRANDS)
    base_len_cm = np.clip(base_len_cm, 8.5, 24.5).astype(np.float32)
    # Convert to TD units (* 0.1) per segment length (11 edges for 12 vertices)
    seg_len_td = (base_len_cm * 0.1) / float(SEGMENTS - 1)

    # Spatial clumping: pick NUM_CLUMPS guide roots across scalp so nearby strands share curl & sway coherence!
    clump_centers = root_pos[rng.choice(NUM_STRANDS, size=NUM_CLUMPS, replace=False)]
    dists = np.linalg.norm(root_pos[:, None, :] - clump_centers[None, :, :], axis=2)
    nearest_clump = np.argmin(dists, axis=1)
    clump_hash = ((nearest_clump.astype(np.float32) + 0.5) / float(NUM_CLUMPS)).astype(np.float32)
    strand_seed = rng.random(NUM_STRANDS, dtype=np.float32)

    # Pack into 128x128 rgba32float textures for zero-latency texelFetch in glslPOP
    tex_a = np.zeros((TEX_H * TEX_W, 4), dtype=np.float32)
    tex_a[:NUM_STRANDS, 0] = v0.astype(np.float32)
    tex_a[:NUM_STRANDS, 1] = v1.astype(np.float32)
    tex_a[:NUM_STRANDS, 2] = v2.astype(np.float32)
    tex_a[:NUM_STRANDS, 3] = b0.astype(np.float32)

    tex_b = np.zeros((TEX_H * TEX_W, 4), dtype=np.float32)
    tex_b[:NUM_STRANDS, 0] = b1.astype(np.float32)
    tex_b[:NUM_STRANDS, 1] = seg_len_td.astype(np.float32)
    tex_b[:NUM_STRANDS, 2] = clump_hash
    tex_b[:NUM_STRANDS, 3] = strand_seed

    np.save(ASSETS_DIR / "gnm_hair_roots_a.npy", tex_a.reshape(TEX_H, TEX_W, 4))
    np.save(ASSETS_DIR / "gnm_hair_roots_b.npy", tex_b.reshape(TEX_H, TEX_W, 4))

    # Find exact live reference vertices on gnm_base.ply for dynamic head/face/neck collision ellipsoids!
    def nearest_vert(target_xyz):
        return int(np.argmin(np.linalg.norm(v - np.array(target_xyz, dtype=np.float32), axis=1)))

    anchors = {
        "crown": nearest_vert([0.0, 10.2, -8.5]),
        "occiput": nearest_vert([0.0, 1.0, -18.8]),
        "forehead": nearest_vert([0.0, 4.0, 2.2]),
        "chin": nearest_vert([0.0, -11.5, 2.0]),
        "left_ear": nearest_vert([8.2, -2.5, -8.0]),
        "right_ear": nearest_vert([-8.2, -2.5, -8.0]),
        "neck_back": nearest_vert([0.0, -14.5, -11.5]),
    }

    manifest = {
        "num_strands": NUM_STRANDS,
        "segments": SEGMENTS,
        "tex_w": TEX_W,
        "tex_h": TEX_H,
        "scalp_triangles": int(len(scalp_tris)),
        "collision_anchors": anchors,
    }
    (ASSETS_DIR / "gnm_hair_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Generated {NUM_STRANDS} realistic hair strands ({NUM_STRANDS*SEGMENTS} GPU vertices) over {len(scalp_tris)} scalp tris!")
    print("Collision anchors:", anchors)


if __name__ == "__main__":
    main()
