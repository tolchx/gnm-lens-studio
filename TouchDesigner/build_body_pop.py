"""
Build /project1/GNM_Body_Studio inside TouchDesigner 2025.32460.

Standalone, modular full-body GPU POP system using:
  - Google GNM v4 Body (37,105 verts, 74,000 tris, 64 control joints, 88-joint swing-twist LBS)
  - GPU glslPOP 5-weight Linear Blend Skinning driven by an 88x3 RGBA32F skinning matrix TOP
  - Real-time BlazePose Full ONNX DirectML tracker (Apache 2.0) for webcam / video / image input
  - Detailed custom parameter pages: Body Controls, Skeleton Scale, Identity Shape, Body Pose, Expressions
  - Automatic lineMAT -> phongMAT fallbacks for Dome/360 render modes (fisheye180, dualparaboloid, cubemap)
  - Clean annotateCOMP boxes separating every sub-module visually
"""

from __future__ import annotations

import json
from pathlib import Path


def _set_pos(o, x: int, y: int) -> None:
    o.nodeX = x
    o.nodeY = y


def _conn(src_comp, out_name: str, dst_comp, in_name: str) -> None:
    src_c = next(c for c in src_comp.outputConnectors if c.outOP.name == out_name)
    dst_c = next(c for c in dst_comp.inputConnectors if c.inOP.name == in_name)
    src_c.connect(dst_c)


def _add_annot(parent, name: str, comment: str, x: int, y: int, w: int, h: int, color: tuple[float, float, float]):
    old = parent.op(name)
    if old is not None:
        old.destroy()
    ann = parent.create("annotateCOMP", name)
    ann.nodeX = x
    ann.nodeY = y
    ann.nodeWidth = w
    ann.nodeHeight = h
    for pnm, val in [
        ("Titletext", comment),
        ("titletext", comment),
        ("Bodytext", ""),
        ("Backcolorr", color[0]),
        ("Backcolorg", color[1]),
        ("Backcolorb", color[2]),
        ("Opacity", 0.25),
        ("Titlefontsize", 16),
    ]:
        p = getattr(ann.par, pnm, None)
        if p is not None:
            p.val = val
    return ann


GLSL_BODY_LBS = """// GNM v4 Body — GPU 5-weight Linear Blend Skinning (88 swing-twist joints)
// Reads bind-pose positions (256x145 RGBA32F), top-5 skin indices/weights,
// anatomical region codes, and live 88x3 RGBA32F affine skinning matrices.

const int TEX_W = 256;

vec3 skinPoint(vec3 p, int j, float w) {
    if (w <= 0.0) return vec3(0.0);
    // sSkinMats is 88x3 RGBA32F (x=joint 0..87, y=row 0..2)
    vec4 r0 = texelFetch(sSkinMats, ivec2(j, 0), 0);
    vec4 r1 = texelFetch(sSkinMats, ivec2(j, 1), 0);
    vec4 r2 = texelFetch(sSkinMats, ivec2(j, 2), 0);
    vec4 hp = vec4(p, 1.0);
    return w * vec3(dot(r0, hp), dot(r1, hp), dot(r2, hp));
}

void main() {
    uint vid = TDIndex();
    if (vid >= TDNumElements()) return;

    ivec2 uv = ivec2(int(vid) % TEX_W, int(vid) / TEX_W);

    vec3 pBind = texelFetch(sBind, uv, 0).xyz;
    vec4 sj = texelFetch(sSkinJ, uv, 0);
    vec4 sw = texelFetch(sSkinW, uv, 0);
    vec4 mt = texelFetch(sMeta, uv, 0);

    vec3 pSkinned =
        skinPoint(pBind, int(round(sj.x)), sw.x) +
        skinPoint(pBind, int(round(sj.y)), sw.y) +
        skinPoint(pBind, int(round(sj.z)), sw.z) +
        skinPoint(pBind, int(round(sj.w)), sw.w) +
        skinPoint(pBind, int(round(mt.x)), mt.y);

    P[vid] = pSkinned;

    int rc = int(round(mt.z));
    int cm = int(round(uColorMode));
    vec4 col = vec4(0.18, 0.56, 0.90, 1.0);
    if (cm == 1) {
        // Anatomical clay / studio neutral
        col = vec4(0.76, 0.72, 0.69, 1.0);
        if (rc == 1 || rc == 2) col = vec4(0.94, 0.94, 0.93, 1.0);
        else if (rc == 3) col = vec4(0.24, 0.42, 0.62, 1.0);
        else if (rc == 4) col = vec4(0.04, 0.04, 0.05, 1.0);
        else if (rc == 5) col = vec4(0.95, 0.97, 1.0, 0.35);
        else if (rc == 6) col = vec4(0.95, 0.92, 0.86, 1.0);
        else if (rc == 7) col = vec4(0.78, 0.38, 0.42, 1.0);
        else if (rc == 8) col = vec4(0.84, 0.34, 0.40, 1.0);
    } else if (cm == 2) {
        col = vec4(0.86, 0.90, 0.96, 1.0);
    } else {
        if (rc == 1 || rc == 2) col = vec4(0.90, 0.94, 0.98, 1.0);
        else if (rc == 3) col = vec4(0.12, 0.78, 0.98, 1.0);
        else if (rc == 4) col = vec4(0.03, 0.05, 0.09, 1.0);
        else if (rc == 5) col = vec4(0.85, 0.95, 1.0, 0.35);
        else if (rc == 6) col = vec4(0.92, 0.94, 0.97, 1.0);
        else if (rc == 7) col = vec4(0.68, 0.28, 0.42, 1.0);
        else if (rc == 8) col = vec4(0.88, 0.32, 0.46, 1.0);
        col.rgb = mix(col.rgb, col.rgb + vec3(0.04, 0.07, 0.10), mt.w * 0.35);
    }
    Color[vid] = col;
}
"""


BODY_DRIVER_PY = '''# Live runtime controller for /project1/GNM_Body_Studio
import math
import os
import sys
import time
import numpy as np
import cv2

pf = project.folder
if pf not in sys.path:
    sys.path.insert(0, pf)
deps = os.path.join(pf, "py311_deps")
if os.path.isdir(deps) and deps not in sys.path:
    sys.path.insert(0, deps)

import gnm_body_runtime as gbr

_STATE = {
    "engine": None,
    "tracker": None,
    "tracker_err": None,
    "frame_idx": 0,
    "last_rot": np.zeros((64, 3), dtype=np.float32),
    "last_score": 0.0,
    "last_ms": 0.0,
    "last_status": "INIT",
    "last_lm2d": None,
    "last_img_shape": (720, 1280),
}

def _get_engine():
    eng = _STATE["engine"]
    if eng is None:
        wpath = os.path.join(project.folder, "gnm_body_weights", "gnm_body.npz")
        adir = os.path.join(project.folder, "gnm_body_assets")
        eng = gbr.GNMBodyEngine(wpath, adir)
        _STATE["engine"] = eng
    return eng

def _get_tracker():
    if _STATE["tracker"] is not None:
        return _STATE["tracker"]
    if _STATE["tracker_err"] is not None:
        return None
    try:
        wdir = os.path.join(project.folder, "gnm_body_weights")
        deps_dir = os.path.join(project.folder, "py311_deps")
        trk = gbr.BlazePoseTracker(wdir, deps_dir)
        _STATE["tracker"] = trk
        return trk
    except Exception as e:
        _STATE["tracker_err"] = str(e)
        print("[GNM_Body] BlazePose init failed:", e)
        return None

def _read_pars(comp):
    keys = [
        "Heightscale", "Torsoheight", "Armlength", "Leglength", "Shoulderwidth",
        "Headscale", "Handscale", "Footscale",
        "Skelpca0", "Skelpca1", "Skelpca2", "Skelpca3", "Skelpca4", "Skelpca5",
        "Bodyid0", "Bodyid1", "Bodyid2", "Bodyid3", "Bodyid4", "Bodyid5",
        "Faceid0", "Faceid1", "Faceid2", "Faceid3",
        "Handid0", "Handid1", "Teethid0", "Eyesid0",
    ]
    out = {}
    for k in keys:
        p = comp.par[k]
        if p is not None:
            out[k] = float(p.eval())
    return out

def _manual_rotations(eng, comp):
    rot = np.zeros((eng.num_joints, 3), dtype=np.float32)
    j = eng.joint_idx

    def set_eul(name, rx, ry, rz):
        R = gbr.euler_deg_to_rotmat(rx, ry, rz)
        rot[j[name]] = gbr.rotmat_to_axis_angle(R)

    preset = comp.par.Posepreset.eval()
    if preset == "tpose":
        set_eul("left_arm", 0, 0, 44)
        set_eul("right_arm", 0, 0, -44)
    elif preset == "wave":
        set_eul("right_arm", -10, 12, -88)
        set_eul("right_elbow", -15, 0, -72)
        set_eul("left_arm", 0, 0, -18)
        set_eul("left_elbow", 0, 0, 28)
        set_eul("spine_2", 0, -6, 5)
        set_eul("head", -4, 8, -4)
    elif preset == "contrapposto":
        set_eul("hips", 0, 10, -6)
        set_eul("spine_1", 0, -4, 4)
        set_eul("spine_2", 0, -5, 4)
        set_eul("head", -3, -6, -3)
        set_eul("left_arm", 6, 0, -16)
        set_eul("left_elbow", -18, 0, 12)
        set_eul("right_arm", -8, 0, 18)
        set_eul("right_elbow", -24, 0, -16)
        set_eul("left_leg", -6, 6, 4)
        set_eul("right_leg", 14, -8, -4)
        set_eul("right_knee", -26, 0, 0)
    elif preset == "squat":
        set_eul("spine_1", 12, 0, 0)
        set_eul("spine_2", 12, 0, 0)
        set_eul("left_leg", -52, 8, 12)
        set_eul("right_leg", -52, -8, -12)
        set_eul("left_knee", 88, 0, 0)
        set_eul("right_knee", 88, 0, 0)
        set_eul("left_foot", -36, 0, 0)
        set_eul("right_foot", -36, 0, 0)
        set_eul("left_arm", -38, 10, 18)
        set_eul("right_arm", -38, -10, -18)
        set_eul("left_elbow", -14, 0, 22)
        set_eul("right_elbow", -14, 0, -22)

    # Additive manual sliders from Body Pose page
    def add_eul(name, rx, ry, rz):
        if abs(rx) + abs(ry) + abs(rz) < 1e-4:
            return
        R0 = gbr.axis_angle_to_rotmat(rot[j[name]])
        R1 = gbr.euler_deg_to_rotmat(rx, ry, rz)
        rot[j[name]] = gbr.rotmat_to_axis_angle(R0 @ R1)

    add_eul("hips", comp.par.Hipsrotx.eval(), comp.par.Hipsroty.eval(), comp.par.Hipsrotz.eval())
    sp = (comp.par.Spinerotx.eval(), comp.par.Spineroty.eval(), comp.par.Spinerotz.eval())
    for sn in ("spine_1", "spine_2", "spine_3"):
        add_eul(sn, sp[0] / 3.0, sp[1] / 3.0, sp[2] / 3.0)
    add_eul("neck", comp.par.Neckrotx.eval(), comp.par.Neckroty.eval(), comp.par.Neckrotz.eval())
    add_eul("head", comp.par.Headrotx.eval(), comp.par.Headroty.eval(), comp.par.Headrotz.eval())
    add_eul("left_arm", comp.par.Larmrotx.eval(), comp.par.Larmroty.eval(), comp.par.Larmrotz.eval())
    add_eul("right_arm", comp.par.Rarmrotx.eval(), comp.par.Rarmroty.eval(), comp.par.Rarmrotz.eval())
    add_eul("left_elbow", 0.0, comp.par.Lelbowbend.eval(), 0.0)
    add_eul("right_elbow", 0.0, -comp.par.Relbowbend.eval(), 0.0)
    add_eul("left_hand", comp.par.Lhandrotx.eval(), comp.par.Lhandroty.eval(), comp.par.Lhandrotz.eval())
    add_eul("right_hand", comp.par.Rhandrotx.eval(), comp.par.Rhandroty.eval(), comp.par.Rhandrotz.eval())
    add_eul("left_leg", comp.par.Llegrotx.eval(), comp.par.Llegroty.eval(), comp.par.Llegrotz.eval())
    add_eul("right_leg", comp.par.Rlegrotx.eval(), comp.par.Rlegroty.eval(), comp.par.Rlegrotz.eval())
    add_eul("left_knee", comp.par.Lkneebend.eval(), 0.0, 0.0)
    add_eul("right_knee", comp.par.Rkneebend.eval(), 0.0, 0.0)
    add_eul("left_foot", comp.par.Lfootpitch.eval(), 0.0, 0.0)
    add_eul("right_foot", comp.par.Rfootpitch.eval(), 0.0, 0.0)
    return rot

def _apply_hand_curl(eng, rot, l_curl, r_curl):
    j = eng.joint_idx
    for side, curl in (("left", l_curl), ("right", r_curl)):
        if abs(curl) < 1e-4:
            continue
        sgn = -1.0 if side == "left" else 1.0
        for finger in ("index", "middle", "ring", "pinky"):
            for k, w in ((1, 0.75), (2, 0.95), (3, 0.75)):
                nm = f"{side}_hand_{finger}_{k}"
                R0 = gbr.axis_angle_to_rotmat(rot[j[nm]])
                R1 = gbr.euler_deg_to_rotmat(0.0, 0.0, sgn * curl * 75.0 * w)
                rot[j[nm]] = gbr.rotmat_to_axis_angle(R0 @ R1)
        # Thumb gentler curl
        for k, w in ((2, 0.55), (3, 0.6)):
            nm = f"{side}_hand_thumb_{k}"
            R0 = gbr.axis_angle_to_rotmat(rot[j[nm]])
            R1 = gbr.euler_deg_to_rotmat(sgn * curl * 40.0 * w, 0.0, 0.0)
            rot[j[nm]] = gbr.rotmat_to_axis_angle(R0 @ R1)

def _build_expression(eng, comp):
    expr = np.zeros(len(eng.expr_names), dtype=np.float32)
    gain = float(comp.par.Exprgain.eval())
    jaw = float(comp.par.Jawexpr.eval()) * gain
    smile = float(comp.par.Smileexpr.eval()) * gain
    blink = float(comp.par.Blinkexpr.eval()) * gain
    tongue = float(comp.par.Tongueexpr.eval()) * gain
    pupil = float(comp.par.Pupilsize.eval())
    # Leading PCA modes give expressive visual preview without needing 383 sliders
    if abs(jaw) > 1e-4:
        expr[200] += jaw * 2.2
        expr[201] += jaw * 0.8
    if abs(smile) > 1e-4:
        expr[202] += smile * 1.8
    if abs(blink) > 1e-4:
        expr[0] += blink * 1.6
        expr[100] += blink * 1.6
    if abs(tongue) > 1e-4:
        expr[350] += tongue * 1.2
        expr[351] += tongue * 1.0
    expr[382] = pupil
    return expr

def step():
    comp = parent.BodyStudio
    if not comp.par.Enablebody.eval():
        return
    eng = _get_engine()

    # 1. Shape & Expression (dirty-flagged!)
    id_vec = eng.build_identity_vector(_read_pars(comp))
    expr_vec = _build_expression(eng, comp)
    eng.update_bind_pose(id_vec, expr_vec)

    # 2. Pose Source
    tsrc = comp.par.Tracksource.eval()
    stride = max(1, int(comp.par.Trackstride.eval()))
    _STATE["frame_idx"] += 1
    rot = None

    if tsrc == "blazepose":
        if (_STATE["frame_idx"] % stride) == 0 or _STATE["last_score"] <= 0.0:
            vtop = comp.op("Body_VideoIn/null_video")
            if vtop is not None:
                arr = vtop.numpyArray(delayed=False)
                if arr is not None and arr.size > 0:
                    # TD numpyArray is bottom-up RGBA float32 [0..1]
                    rgb = np.clip(arr[::-1, :, :3] * 255.0, 0, 255).astype(np.uint8)
                    _STATE["last_img_shape"] = rgb.shape[:2]
                    trk = _get_tracker()
                    if trk is not None:
                        t0 = time.perf_counter()
                        lm2d, world, score = trk.track(rgb, mirror=bool(comp.par.Mirror.eval()))
                        ms = (time.perf_counter() - t0) * 1000.0
                        _STATE["last_ms"] = ms
                        _STATE["last_score"] = float(score)
                        _STATE["last_lm2d"] = lm2d
                        if world is not None:
                            rot = trk.retarget_to_gnm(eng, world, trk.last_vis, smoothing=float(comp.par.Smoothing.eval()))
                            _STATE["last_rot"] = rot
                            _STATE["last_status"] = f"BLAZEPOSE DML ({trk.provider})"
                        else:
                            _STATE["last_status"] = "NO BODY DETECTED"
                    else:
                        _STATE["last_status"] = "TRACKER UNAVAILABLE"
        if rot is None:
            rot = _STATE["last_rot"].copy()
    elif tsrc == "external":
        ex = comp.op("Body_Tracker/in_ext_pose")
        rot = np.zeros((eng.num_joints, 3), dtype=np.float32)
        if ex is not None and ex.numChans >= 3:
            for ji in range(min(eng.num_joints, ex.numChans // 3)):
                rot[ji, 0] = float(ex[ji * 3][0])
                rot[ji, 1] = float(ex[ji * 3 + 1][0])
                rot[ji, 2] = float(ex[ji * 3 + 2][0])
        _STATE["last_status"] = "EXTERNAL CHOP"
        _STATE["last_score"] = 1.0 if (ex is not None and ex.numChans >= 3) else 0.0
    else:
        rot = _manual_rotations(eng, comp)
        _STATE["last_status"] = f"MANUAL ({comp.par.Posepreset.eval().upper()})"
        _STATE["last_score"] = 1.0
        _STATE["last_ms"] = 0.0

    # Optional head rotation coupling from GNM_POP_Studio/GLR_Tracker
    if comp.par.Coupleglrhead.eval():
        glr_pose = op("/project1/GNM_POP_Studio/GLR_Tracker/out_pose")
        if glr_pose is not None:
            try:
                rx = math.radians(float(glr_pose["rx"][0]))
                ry = math.radians(float(glr_pose["ry"][0]))
                rz = math.radians(float(glr_pose["rz"][0]))
                hi = eng.joint_idx["head"]
                ni = eng.joint_idx["neck"]
                rot[ni] = np.array([rx * 0.35, ry * 0.35, rz * 0.35], dtype=np.float32)
                rot[hi] = np.array([rx * 0.65, ry * 0.65, rz * 0.65], dtype=np.float32)
                _STATE["last_status"] += " + GLR HEAD"
            except Exception:
                pass

    _apply_hand_curl(eng, rot, float(comp.par.Lhandcurl.eval()), float(comp.par.Rhandcurl.eval()))

    t_root = np.array([
        float(comp.par.Roottx.eval()),
        float(comp.par.Rootty.eval()),
        float(comp.par.Roottz.eval()),
    ], dtype=np.float32)

    t_fk = time.perf_counter()
    eng.compute_skin_transforms(rot, t_root, ground_plant=bool(comp.par.Groundplant.eval()))
    fk_ms = (time.perf_counter() - t_fk) * 1000.0
    _STATE["fk_ms"] = fk_ms

    # Force refresh of downstream script TOPs/CHOPs
    for rel in ("Body_Tracker/tex_bind", "Body_Tracker/tex_skinmats", "Body_Tracker/ch_telemetry"):
        o = comp.op(rel)
        if o is not None:
            o.cook(force=True)
    rig_sop = comp.op("Body_Rig_POP/rig_script")
    if rig_sop is not None and comp.par.Showrig.eval():
        rig_sop.cook(force=True)

def randomize_body():
    _get_engine().randomize_identity(seed=None, strength=0.9)

def reset_random_body():
    _get_engine().clear_random_identity()
'''


def build_gnm_body_studio():
    import td
    op = td.op
    root = op("/project1")
    old = root.op("GNM_Body_Studio")
    if old is not None:
        old.destroy()

    studio = root.create("baseCOMP", "GNM_Body_Studio")
    _set_pos(studio, 200, -420)
    studio.par.parentshortcut = "BodyStudio"
    studio.color = (0.14, 0.62, 0.56)

    # =========================================================
    # CUSTOM PARAMETERS (5 DETAILED PAGES)
    # =========================================================
    p_ctrl = studio.appendCustomPage("Body Controls")

    p = p_ctrl.appendToggle("Enablebody", label="Enable GNM Body")[0]
    p.default, p.val = True, True

    p = p_ctrl.appendMenu("Tracksource", label="Body Tracking Source")[0]
    p.menuNames = ["blazepose", "manual", "external"]
    p.menuLabels = [
        "BlazePose Full (ONNX DirectML)",
        "Manual / Pose Presets",
        "External CHOP / OSC Skeleton",
    ]
    p.default, p.val = "blazepose", "blazepose"

    p = p_ctrl.appendMenu("Videosource", label="Video Source")[0]
    p.menuNames = ["movie", "webcam"]
    p.menuLabels = ["Movie / Synthetic Image", "Webcam (Live)"]
    p.default, p.val = "movie", "movie"

    p = p_ctrl.appendStr("Camdevice", label="Camera Device")[0]
    p.default, p.val = "USB Camera", "USB Camera"

    p = p_ctrl.appendFile("Mediafile", label="Body Video / Image")[0]
    p.default, p.val = "test_media/body_02_wave.jpg", "test_media/body_02_wave.jpg"

    p = p_ctrl.appendToggle("Mirror", label="Mirror Input")[0]
    p.default, p.val = False, False

    p = p_ctrl.appendFloat("Smoothing", label="Pose Smoothing")[0]
    p.min, p.max, p.normMin, p.normMax, p.default, p.val = 0.0, 0.92, 0.0, 0.9, 0.25, 0.25

    p = p_ctrl.appendInt("Trackstride", label="Track Every N Frames")[0]
    p.min, p.max, p.normMin, p.normMax, p.default, p.val = 1, 6, 1, 4, 2, 2

    p = p_ctrl.appendToggle("Groundplant", label="Ground-Plant Feet (y=0)")[0]
    p.default, p.val = True, True

    p = p_ctrl.appendToggle("Showrig", label="Show 64-Joint Skeleton")[0]
    p.default, p.val = True, True

    p = p_ctrl.appendToggle("Showmesh", label="Show Body Mesh (37k)")[0]
    p.default, p.val = True, True

    p = p_ctrl.appendMenu("Viewmode", label="View Mode")[0]
    p.menuNames = ["cerulean", "clay", "chrome", "wireframe", "points", "overlay"]
    p.menuLabels = [
        "Cerulean GNM Body (Studio)",
        "Anatomical Clay (Eyes/Teeth/Tongue)",
        "Reflective Chrome Sculpt",
        "Topological Wireframe (74k Tris)",
        "Point Cloud (37.1k POP)",
        "Camera + Body + Rig Overlay",
    ]
    p.default, p.val = "cerulean", "cerulean"

    p = p_ctrl.appendMenu("Rendermode", label="Render Mode (Dome / 360)")[0]
    p.menuNames = ["render2d", "fisheye180", "dualparaboloid", "cubemap"]
    p.menuLabels = ["Standard 2D", "Fish-Eye (180° Dome)", "Dual Paraboloid (360°)", "Cube Map (360°)"]
    p.default, p.val = "render2d", "render2d"

    p = p_ctrl.appendFloat("Overlayblend", label="Overlay 3D Opacity")[0]
    p.min, p.max, p.normMin, p.normMax, p.default, p.val = 0.0, 1.0, 0.0, 1.0, 0.88, 0.88

    p = p_ctrl.appendFloat("Orbitcam", label="Camera Orbit (deg)")[0]
    p.min, p.max, p.normMin, p.normMax, p.default, p.val = -180.0, 180.0, -180.0, 180.0, 0.0, 0.0

    p = p_ctrl.appendFloat("Camdist", label="Camera Distance (m)")[0]
    p.min, p.max, p.normMin, p.normMax, p.default, p.val = 1.2, 7.0, 2.0, 5.5, 4.75, 4.75

    p = p_ctrl.appendFloat("Camheight", label="Camera Height (m)")[0]
    p.min, p.max, p.normMin, p.normMax, p.default, p.val = 0.2, 2.4, 0.4, 2.0, 1.02, 1.02

    p_ctrl.appendPulse("Resetpose", label="Reset Pose & Camera")

    # Page 2: Skeleton Scale (61 skeletal modes + correlated PCA latents)
    p_skel = studio.appendCustomPage("Skeleton Scale")
    for nm, lbl in [
        ("Heightscale", "Overall Height Delta"),
        ("Torsoheight", "Torso / Spine Length"),
        ("Armlength", "Arm Length (Both)"),
        ("Leglength", "Leg Length (Both)"),
        ("Shoulderwidth", "Shoulder Width"),
        ("Headscale", "Head Scale"),
        ("Handscale", "Hands & Fingers Scale"),
        ("Footscale", "Feet & Toes Scale"),
    ]:
        p = p_skel.appendFloat(nm, label=lbl)[0]
        p.min, p.max, p.normMin, p.normMax, p.default, p.val = -0.45, 0.55, -0.30, 0.30, 0.0, 0.0

    for k in range(6):
        p = p_skel.appendFloat(f"Skelpca{k}", label=f"Correlated Skeleton PCA {k}")[0]
        p.min, p.max, p.normMin, p.normMax, p.default, p.val = -3.0, 3.0, -2.5, 2.5, 0.0, 0.0
    p_skel.appendPulse("Resetskeleton", label="Reset Skeleton")

    # Page 3: Identity Shape (291 soft-tissue/part modes)
    p_id = studio.appendCustomPage("Identity Shape")
    for k in range(6):
        p = p_id.appendFloat(f"Bodyid{k}", label=f"Body Soft-Tissue {k}")[0]
        p.min, p.max, p.normMin, p.normMax, p.default, p.val = -3.0, 3.0, -2.5, 2.5, 0.0, 0.0
    for k in range(4):
        p = p_id.appendFloat(f"Faceid{k}", label=f"Face Residual {k}")[0]
        p.min, p.max, p.normMin, p.normMax, p.default, p.val = -3.0, 3.0, -2.5, 2.5, 0.0, 0.0
    for k in range(2):
        p = p_id.appendFloat(f"Handid{k}", label=f"Hand Shape {k}")[0]
        p.min, p.max, p.normMin, p.normMax, p.default, p.val = -3.0, 3.0, -2.5, 2.5, 0.0, 0.0
    for nm, lbl in [("Teethid0", "Teeth & Gums Shape 0"), ("Eyesid0", "Eyeball Shape 0")]:
        p = p_id.appendFloat(nm, label=lbl)[0]
        p.min, p.max, p.normMin, p.normMax, p.default, p.val = -3.0, 3.0, -2.5, 2.5, 0.0, 0.0
    p_id.appendPulse("Randomizebody", label="Randomize Full Body (352D)")
    p_id.appendPulse("Resetshape", label="Reset Identity Shape")

    # Page 4: Body Pose (64 control joints)
    p_pose = studio.appendCustomPage("Body Pose")
    p = p_pose.appendMenu("Posepreset", label="Manual Pose Preset")[0]
    p.menuNames = ["apose", "tpose", "wave", "contrapposto", "squat"]
    p.menuLabels = ["A-Pose (Template)", "T-Pose", "Wave Hello", "Contrapposto", "Athletic Squat"]
    p.default, p.val = "apose", "apose"

    for nm, lbl in [("Roottx", "Root X (m)"), ("Rootty", "Root Y (m)"), ("Roottz", "Root Z (m)")]:
        p = p_pose.appendFloat(nm, label=lbl)[0]
        p.min, p.max, p.normMin, p.normMax, p.default, p.val = -2.0, 2.0, -1.0, 1.0, 0.0, 0.0

    for nm, lbl in [
        ("Hipsrot", "Hips Rot (deg)"),
        ("Spinerot", "Spine Total Rot (deg)"),
        ("Neckrot", "Neck Rot (deg)"),
        ("Headrot", "Head Rot (deg)"),
        ("Larmrot", "Left Arm Rot (deg)"),
        ("Rarmrot", "Right Arm Rot (deg)"),
        ("Lhandrot", "Left Hand Rot (deg)"),
        ("Rhandrot", "Right Hand Rot (deg)"),
        ("Llegrot", "Left Leg Rot (deg)"),
        ("Rlegrot", "Right Leg Rot (deg)"),
    ]:
        pg = p_pose.appendXYZ(nm, label=lbl)
        for ch in pg:
            ch.min, ch.max, ch.normMin, ch.normMax, ch.default, ch.val = -135.0, 135.0, -90.0, 90.0, 0.0, 0.0

    for nm, lbl, lo, hi in [
        ("Lelbowbend", "Left Elbow Bend (deg)", -145.0, 15.0),
        ("Relbowbend", "Right Elbow Bend (deg)", -145.0, 15.0),
        ("Lkneebend", "Left Knee Bend (deg)", -15.0, 145.0),
        ("Rkneebend", "Right Knee Bend (deg)", -15.0, 145.0),
        ("Lfootpitch", "Left Foot Pitch (deg)", -60.0, 60.0),
        ("Rfootpitch", "Right Foot Pitch (deg)", -60.0, 60.0),
    ]:
        p = p_pose.appendFloat(nm, label=lbl)[0]
        p.min, p.max, p.normMin, p.normMax, p.default, p.val = lo, hi, lo, hi, 0.0, 0.0

    for nm, lbl in [("Lhandcurl", "Left Hand Fist Curl"), ("Rhandcurl", "Right Hand Fist Curl")]:
        p = p_pose.appendFloat(nm, label=lbl)[0]
        p.min, p.max, p.normMin, p.normMax, p.default, p.val = 0.0, 1.0, 0.0, 1.0, 0.0, 0.0

    # Page 5: Expressions (383-dim GNM Head compatible)
    p_ex = studio.appendCustomPage("Expressions")
    p = p_ex.appendToggle("Coupleglrhead", label="Couple Head from GNM_POP_Studio")[0]
    p.default, p.val = False, False
    p = p_ex.appendFloat("Exprgain", label="Expression Gain")[0]
    p.min, p.max, p.normMin, p.normMax, p.default, p.val = 0.0, 2.5, 0.0, 2.0, 1.0, 1.0
    for nm, lbl, lo, hi in [
        ("Jawexpr", "Jaw / Mouth Open", 0.0, 3.0),
        ("Smileexpr", "Smile / Lower Face", -2.5, 3.0),
        ("Blinkexpr", "Eye Blink / Squint", 0.0, 3.0),
        ("Tongueexpr", "Tongue Extension", 0.0, 3.0),
        ("Pupilsize", "Pupil Dilation", -2.0, 2.0),
    ]:
        p = p_ex.appendFloat(nm, label=lbl)[0]
        p.min, p.max, p.normMin, p.normMax, p.default, p.val = lo, hi, lo, hi, 0.0, 0.0
    p_ex.appendPulse("Resetexpr", label="Reset Expressions")

    # =========================================================
    # SUB-MODULE 1: Body_VideoIn
    # =========================================================
    vin = studio.create("baseCOMP", "Body_VideoIn")
    _set_pos(vin, 0, 220)
    m_in = vin.create("moviefileinTOP", "movie_in")
    _set_pos(m_in, 0, 120)
    m_in.par.file.expr = "project.folder + '/' + parent.BodyStudio.par.Mediafile.eval() if not (':' in parent.BodyStudio.par.Mediafile.eval() or parent.BodyStudio.par.Mediafile.eval().startswith('/')) else parent.BodyStudio.par.Mediafile.eval()"
    m_in.par.play = True
    m_in.par.reloadpulse.pulse()

    c_in = vin.create("videodeviceinTOP", "webcam_in")
    _set_pos(c_in, 0, -40)
    c_in.par.active.expr = "1 if parent.BodyStudio.par.Videosource.eval() == 'webcam' else 0"
    c_in.par.device.expr = "parent.BodyStudio.par.Camdevice.eval()"

    sw_in = vin.create("switchTOP", "sw_src")
    _set_pos(sw_in, 200, 40)
    sw_in.inputConnectors[0].connect(m_in)
    sw_in.inputConnectors[1].connect(c_in)
    sw_in.par.index.expr = "1 if parent.BodyStudio.par.Videosource.eval() == 'webcam' else 0"

    fit = vin.create("fitTOP", "fit_body")
    _set_pos(fit, 380, 40)
    fit.par.outputresolution = "custom"
    fit.par.resolutionw = 1280
    fit.par.resolutionh = 720
    fit.par.fit = "fitbest"
    fit.inputConnectors[0].connect(sw_in)

    n_vid = vin.create("nullTOP", "null_video")
    _set_pos(n_vid, 560, 40)
    n_vid.inputConnectors[0].connect(fit)
    out_vid = vin.create("outTOP", "out_video")
    _set_pos(out_vid, 740, 40)
    out_vid.inputConnectors[0].connect(n_vid)

    # =========================================================
    # SUB-MODULE 2: Body_Assets (Lossless RGBA32F GPU textures)
    # =========================================================
    assets = studio.create("baseCOMP", "Body_Assets")
    _set_pos(assets, 0, -40)
    for idx, (nm, fn) in enumerate([
        ("tex_skin_j", "gnm_body_assets/gnm_body_skin_j.npy"),
        ("tex_skin_w", "gnm_body_assets/gnm_body_skin_w.npy"),
        ("tex_meta", "gnm_body_assets/gnm_body_meta.npy"),
    ]):
        t = assets.create("scriptTOP", nm)
        _set_pos(t, 0, 160 - idx * 140)
        cb = assets.create("textDAT", f"{nm}_callbacks")
        _set_pos(cb, -200, 160 - idx * 140)
        cb.text = (
            "import os, numpy as np\n"
            f"_PATH = '{fn}'\n"
            "_CACHE = None\n"
            "def onCook(scriptOp):\n"
            "    global _CACHE\n"
            "    if _CACHE is None:\n"
            "        _CACHE = np.ascontiguousarray(np.load(os.path.join(project.folder, _PATH)).astype(np.float32))\n"
            "    scriptOp.copyNumpyArray(_CACHE)\n"
        )
        t.par.callbacks = cb
        t.par.outputresolution = "custom"
        t.par.resolutionw = 256
        t.par.resolutionh = 145
        t.par.format = "rgba32float"
        t.cook(force=True)
        o = assets.create("outTOP", f"out_{nm}")
        _set_pos(o, 220, 160 - idx * 140)
        o.inputConnectors[0].connect(t)

    # =========================================================
    # SUB-MODULE 3: Body_Tracker (GNM Engine + BlazePose DML)
    # =========================================================
    trk = studio.create("baseCOMP", "Body_Tracker")
    _set_pos(trk, 280, 100)

    in_vid = trk.create("inTOP", "in_video")
    _set_pos(in_vid, 0, 220)
    in_ext = trk.create("inCHOP", "in_ext_pose")
    _set_pos(in_ext, 0, 80)

    drv = trk.create("textDAT", "body_driver")
    _set_pos(drv, 0, -60)
    drv.text = BODY_DRIVER_PY

    exec_d = trk.create("executeDAT", "exec_body")
    _set_pos(exec_d, 200, -60)
    exec_d.par.framestart = True
    exec_d.par.create = True
    exec_d.text = (
        "def onCreate():\n"
        "    op('body_driver').module.step()\n\n"
        "def onFrameStart(frame):\n"
        "    op('body_driver').module.step()\n"
    )

    pex = trk.create("parameterexecuteDAT", "parexec_body")
    _set_pos(pex, 400, -60)
    pex.par.op = "../.."
    pex.par.pars = "*"
    pex.par.onpulse = True
    pex.text = (
        "def onPulse(par):\n"
        "    c = parent.BodyStudio\n"
        "    m = op('body_driver').module\n"
        "    if par.name == 'Randomizebody':\n"
        "        m.randomize_body()\n"
        "    elif par.name == 'Resetshape':\n"
        "        m.reset_random_body()\n"
        "        for p in c.customPages[2].pars:\n"
        "            if not p.isPulse: p.val = p.default\n"
        "    elif par.name == 'Resetskeleton':\n"
        "        for p in c.customPages[1].pars:\n"
        "            if not p.isPulse: p.val = p.default\n"
        "    elif par.name == 'Resetpose':\n"
        "        for nm in ['Orbitcam','Camdist','Camheight','Roottx','Rootty','Roottz','Lelbowbend','Relbowbend','Lkneebend','Rkneebend','Lfootpitch','Rfootpitch','Lhandcurl','Rhandcurl']:\n"
        "            c.par[nm].val = c.par[nm].default\n"
        "        for nm in ['Hipsrot','Spinerot','Neckrot','Headrot','Larmrot','Rarmrot','Lhandrot','Rhandrot','Llegrot','Rlegrot']:\n"
        "            for ax in ('x','y','z'):\n"
        "                c.par[nm+ax].val = 0.0\n"
        "        c.par.Posepreset.val = 'apose'\n"
        "    elif par.name == 'Resetexpr':\n"
        "        for p in c.customPages[4].pars:\n"
        "            if not p.isPulse and not p.isToggle: p.val = p.default\n"
        "    m.step()\n"
    )

    # scriptTOP: bind positions (256x145 RGBA32F)
    t_bind = trk.create("scriptTOP", "tex_bind")
    _set_pos(t_bind, 200, 220)
    t_bind_cb = trk.create("textDAT", "tex_bind_callbacks")
    _set_pos(t_bind_cb, 200, 320)
    t_bind_cb.text = (
        "def onCook(scriptOp):\n"
        "    eng = op('body_driver').module._get_engine()\n"
        "    if eng is not None:\n"
        "        scriptOp.copyNumpyArray(eng.bind_tex)\n"
        "        eng.bind_tex_dirty = False\n"
    )
    t_bind.par.callbacks = t_bind_cb
    t_bind.par.outputresolution = "custom"
    t_bind.par.resolutionw = 256
    t_bind.par.resolutionh = 145
    t_bind.par.format = "rgba32float"

    # scriptTOP: 88x3 affine skinning matrices RGBA32F
    t_mats = trk.create("scriptTOP", "tex_skinmats")
    _set_pos(t_mats, 400, 220)
    t_mats_cb = trk.create("textDAT", "tex_skinmats_callbacks")
    _set_pos(t_mats_cb, 400, 320)
    t_mats_cb.text = (
        "def onCook(scriptOp):\n"
        "    eng = op('body_driver').module._get_engine()\n"
        "    if eng is not None:\n"
        "        scriptOp.copyNumpyArray(eng.skin_mat_tex)\n"
    )
    t_mats.par.callbacks = t_mats_cb
    t_mats.par.outputresolution = "custom"
    t_mats.par.resolutionw = 88
    t_mats.par.resolutionh = 3
    t_mats.par.format = "rgba32float"

    # scriptCHOP: telemetry
    ch_tel = trk.create("scriptCHOP", "ch_telemetry")
    _set_pos(ch_tel, 600, 220)
    ch_tel_cb = trk.create("textDAT", "ch_telemetry_callbacks")
    _set_pos(ch_tel_cb, 600, 320)
    ch_tel_cb.text = (
        "def onCook(scriptOp):\n"
        "    scriptOp.clear()\n"
        "    st = op('body_driver').module._STATE\n"
        "    scriptOp.appendChan('score')[0] = float(st.get('last_score', 0.0))\n"
        "    scriptOp.appendChan('track_ms')[0] = float(st.get('last_ms', 0.0))\n"
        "    scriptOp.appendChan('fk_ms')[0] = float(st.get('fk_ms', 0.0))\n"
    )
    ch_tel.par.callbacks = ch_tel_cb

    out_bind = trk.create("outTOP", "out_bind")
    _set_pos(out_bind, 800, 220)
    out_bind.inputConnectors[0].connect(t_bind)
    out_mats = trk.create("outTOP", "out_skinmats")
    _set_pos(out_mats, 800, 100)
    out_mats.inputConnectors[0].connect(t_mats)

    _conn(vin, "out_video", trk, "in_video")

    # =========================================================
    # SUB-MODULE 4: Body_POP_Deformer (100% GPU glslPOP LBS)
    # =========================================================
    deform = studio.create("baseCOMP", "Body_POP_Deformer")
    _set_pos(deform, 560, 60)

    in_b = deform.create("inTOP", "in_bind")
    _set_pos(in_b, 0, 320)
    in_j = deform.create("inTOP", "in_skin_j")
    _set_pos(in_j, 0, 220)
    in_w = deform.create("inTOP", "in_skin_w")
    _set_pos(in_w, 0, 120)
    in_m = deform.create("inTOP", "in_meta")
    _set_pos(in_m, 0, 20)
    in_sm = deform.create("inTOP", "in_skinmats")
    _set_pos(in_sm, 0, -80)

    fin = deform.create("fileinPOP", "filein_body")
    _set_pos(fin, 120, -180)
    fin.par.file.expr = "project.folder + '/gnm_body_assets/gnm_body_base.ply'"

    # Initialize Color attribute so glslPOP can write Color[vid] natively
    attr_init = deform.create("attributePOP", "attr_init")
    _set_pos(attr_init, 280, -180)
    attr_init.inputConnectors[0].connect(fin)
    attr_init.par.attrclass = "point"
    attr_init.par.overrideifexists = True
    attr_init.par.attr0name = "color"
    attr_init.par.attr0type = "color"
    attr_init.par.attr0value0 = 1.0
    attr_init.par.attr0value1 = 1.0
    attr_init.par.attr0value2 = 1.0
    attr_init.par.attr0value3 = 1.0

    gl = deform.create("glslPOP", "glsl_body_lbs")
    _set_pos(gl, 440, -180)
    gl.inputConnectors[0].connect(attr_init)

    # Compute shader DAT
    gl_dat = deform.create("textDAT", "glsl_body_lbs_compute")
    _set_pos(gl_dat, 420, -20)
    gl_dat.text = GLSL_BODY_LBS
    gl.par.computedat = gl_dat
    gl.par.attrclass = "point"
    gl.par.initoutputattrs = True
    gl.par.outputattrs = "P Color"

    # Bind 5 TOP samplers to glslPOP (TD 2025.32460 seq API)
    sampler_defs = [
        ("sBind", "in_bind"),
        ("sSkinJ", "in_skin_j"),
        ("sSkinW", "in_skin_w"),
        ("sMeta", "in_meta"),
        ("sSkinMats", "in_skinmats"),
    ]
    gl.seq.sampler.numBlocks = len(sampler_defs)
    for i, (sname, stop) in enumerate(sampler_defs):
        gl.par[f"sampler{i}name"] = sname
        gl.par[f"sampler{i}top"] = stop
        gl.par[f"sampler{i}extendu"] = "hold"
        gl.par[f"sampler{i}extendv"] = "hold"
        gl.par[f"sampler{i}extendw"] = "hold"
        gl.par[f"sampler{i}filter"] = "nearest"

    # Uniform for color mode
    gl.seq.vec.numBlocks = 1
    gl.par.vec0name = "uColorMode"
    gl.par.vec0type = "float"
    gl.par.vec0valuex.expr = "1.0 if parent.BodyStudio.par.Viewmode.eval() == 'clay' else (2.0 if parent.BodyStudio.par.Viewmode.eval() == 'chrome' else 0.0)"

    nrm = deform.create("normalPOP", "normal_body")
    _set_pos(nrm, 640, -180)
    nrm.inputConnectors[0].connect(gl)

    null_m = deform.create("nullPOP", "null_mesh")
    _set_pos(null_m, 860, -180)
    null_m.inputConnectors[0].connect(nrm)
    out_m = deform.create("outPOP", "out_mesh")
    _set_pos(out_m, 1060, -180)
    out_m.inputConnectors[0].connect(null_m)

    c_wire = deform.create("convertPOP", "convert_wire")
    _set_pos(c_wire, 860, -320)
    c_wire.par.convert = "touniquelines"
    c_wire.inputConnectors[0].connect(nrm)
    out_w = deform.create("outPOP", "out_wire")
    _set_pos(out_w, 1060, -320)
    out_w.inputConnectors[0].connect(c_wire)

    c_pts = deform.create("convertPOP", "convert_points")
    _set_pos(c_pts, 860, -460)
    c_pts.par.convert = "topointprims"
    c_pts.inputConnectors[0].connect(nrm)
    out_p = deform.create("outPOP", "out_points")
    _set_pos(out_p, 1060, -460)
    out_p.inputConnectors[0].connect(c_pts)

    # Wire TOP inputs into Body_POP_Deformer (by exact in/out name)
    _conn(trk, "out_bind", deform, "in_bind")
    _conn(assets, "out_tex_skin_j", deform, "in_skin_j")
    _conn(assets, "out_tex_skin_w", deform, "in_skin_w")
    _conn(assets, "out_tex_meta", deform, "in_meta")
    _conn(trk, "out_skinmats", deform, "in_skinmats")

    # =========================================================
    # SUB-MODULE 5: Body_Rig_POP (Live 64-Joint Skeleton Lines)
    # =========================================================
    rig = studio.create("baseCOMP", "Body_Rig_POP")
    _set_pos(rig, 560, -220)

    r_sop = rig.create("scriptSOP", "rig_script")
    _set_pos(r_sop, 0, 0)
    r_cb = rig.create("textDAT", "rig_script_callbacks")
    _set_pos(r_cb, 0, 120)
    r_cb.text = (
        "def onCook(scriptOp):\n"
        "    scriptOp.clear()\n"
        "    drv = parent.BodyStudio.op('Body_Tracker/body_driver')\n"
        "    if drv is None:\n"
        "        return\n"
        "    eng = drv.module._get_engine()\n"
        "    pts = eng.world_joints\n"
        "    pars = eng.joint_parents\n"
        "    for ji in range(1, len(pars)):\n"
        "        pi = pars[ji]\n"
        "        if pi < 0:\n"
        "            continue\n"
        "        poly = scriptOp.appendPoly(2, closed=False, addPoints=True)\n"
        "        poly[0].point.P = (float(pts[pi,0]), float(pts[pi,1]), float(pts[pi,2]))\n"
        "        poly[1].point.P = (float(pts[ji,0]), float(pts[ji,1]), float(pts[ji,2]))\n"
    )
    r_sop.par.callbacks = r_cb

    r_pop = rig.create("soptoPOP", "sopto_rig")
    _set_pos(r_pop, 220, 0)
    r_pop.par.sop = r_sop
    null_r = rig.create("nullPOP", "null_rig")
    _set_pos(null_r, 420, 0)
    null_r.inputConnectors[0].connect(r_pop)
    out_r = rig.create("outPOP", "out_rig")
    _set_pos(out_r, 620, 0)
    out_r.inputConnectors[0].connect(null_r)

    # =========================================================
    # SUB-MODULE 6: Body_Render_Stage (Studio + Dome/360)
    # =========================================================
    rnd = studio.create("baseCOMP", "Body_Render_Stage")
    _set_pos(rnd, 900, 40)

    in_rm = rnd.create("inPOP", "in_mesh")
    _set_pos(in_rm, 0, 260)
    in_rw = rnd.create("inPOP", "in_wire")
    _set_pos(in_rw, 0, 140)
    in_rp = rnd.create("inPOP", "in_points")
    _set_pos(in_rp, 0, 20)
    in_rr = rnd.create("inPOP", "in_rig")
    _set_pos(in_rr, 0, -100)
    in_rv = rnd.create("inTOP", "in_video")
    _set_pos(in_rv, 0, -240)

    # Orbit camera aimed at (0, 0.90, 0)
    cam = rnd.create("cameraCOMP", "cam_body")
    _set_pos(cam, 260, 420)
    cam.par.tx.expr = "math.sin(math.radians(parent.BodyStudio.par.Orbitcam.eval())) * parent.BodyStudio.par.Camdist.eval()"
    cam.par.tz.expr = "math.cos(math.radians(parent.BodyStudio.par.Orbitcam.eval())) * parent.BodyStudio.par.Camdist.eval()"
    cam.par.ty.expr = "parent.BodyStudio.par.Camheight.eval()"
    cam.par.ry.expr = "parent.BodyStudio.par.Orbitcam.eval()"
    cam.par.near = 0.05
    cam.par.far = 40.0
    cam.par.fov = 52.0

    # 3-point lighting (balanced for cerulean & clay shaders)
    lk = rnd.create("lightCOMP", "light_key")
    _set_pos(lk, 460, 420)
    lk.par.tx, lk.par.ty, lk.par.tz = 2.4, 3.0, 3.2
    lk.par.dimmer = 0.95
    lk.par.cr, lk.par.cg, lk.par.cb = 1.0, 0.98, 0.95

    lf = rnd.create("lightCOMP", "light_fill")
    _set_pos(lf, 640, 420)
    lf.par.tx, lf.par.ty, lf.par.tz = -2.6, 1.4, 2.2
    lf.par.dimmer = 0.45
    lf.par.cr, lf.par.cg, lf.par.cb = 0.65, 0.80, 1.0

    lr = rnd.create("lightCOMP", "light_rim")
    _set_pos(lr, 820, 420)
    lr.par.tx, lr.par.ty, lr.par.tz = 0.0, 2.2, -3.0
    lr.par.dimmer = 1.15
    lr.par.cr, lr.par.cg, lr.par.cb = 0.35, 0.85, 1.0

    # Materials
    mat_body = rnd.create("phongMAT", "mat_body")
    _set_pos(mat_body, 260, 260)
    mat_body.par.diffr, mat_body.par.diffg, mat_body.par.diffb = 0.88, 0.90, 0.94
    mat_body.par.specr, mat_body.par.specg, mat_body.par.specb = 0.35, 0.38, 0.42
    mat_body.par.shininess = 28.0
    mat_body.par.ambr, mat_body.par.ambg, mat_body.par.ambb = 0.14, 0.16, 0.20

    mat_chrome = rnd.create("phongMAT", "mat_chrome")
    _set_pos(mat_chrome, 440, 260)
    mat_chrome.par.diffr, mat_chrome.par.diffg, mat_chrome.par.diffb = 0.25, 0.28, 0.32
    mat_chrome.par.specr, mat_chrome.par.specg, mat_chrome.par.specb = 1.0, 1.0, 1.0
    mat_chrome.par.shininess = 180.0

    mat_wire = rnd.create("lineMAT", "mat_wire")
    _set_pos(mat_wire, 260, 140)
    mat_wire.par.linenearcolorr, mat_wire.par.linenearcolorg, mat_wire.par.linenearcolorb = 0.18, 0.85, 1.0
    mat_wire.par.widthnear = 1.2

    mat_wire_dome = rnd.create("phongMAT", "mat_wire_dome")
    _set_pos(mat_wire_dome, 440, 140)
    mat_wire_dome.par.emitr, mat_wire_dome.par.emitg, mat_wire_dome.par.emitb = 0.18, 0.85, 1.0

    mat_pts = rnd.create("pointspriteMAT", "mat_pts")
    _set_pos(mat_pts, 260, 20)
    if hasattr(mat_pts.par, "constantpointscale"):
        mat_pts.par.constantpointscale = 2.6
    elif hasattr(mat_pts.par, "pointsize"):
        mat_pts.par.pointsize = 2.6

    mat_rig = rnd.create("lineMAT", "mat_rig")
    _set_pos(mat_rig, 260, -100)
    mat_rig.par.linenearcolorr, mat_rig.par.linenearcolorg, mat_rig.par.linenearcolorb = 1.0, 0.72, 0.18
    mat_rig.par.widthnear = 2.6

    mat_rig_dome = rnd.create("phongMAT", "mat_rig_dome")
    _set_pos(mat_rig_dome, 440, -100)
    mat_rig_dome.par.emitr, mat_rig_dome.par.emitg, mat_rig_dome.par.emitb = 1.0, 0.72, 0.18

    def _make_pop_geo(name: str, src_pop, x: int, y: int):
        g = rnd.create("geometryCOMP", name)
        _set_pos(g, x, y)
        for c in list(g.children):
            c.destroy()
        sel = g.create("selectPOP", "sel_pop")
        sel.par.pop = src_pop
        out_n = g.create("nullPOP", "null_geo")
        out_n.nodeX = 200
        out_n.inputConnectors[0].connect(sel)
        out_n.display = True
        out_n.render = True
        return g

    # Geometries (TD 2025 geometryCOMP reads POPs via internal selectPOP)
    g_body = _make_pop_geo("geo_body", in_rm, 660, 260)
    g_body.par.material.expr = "op('mat_chrome') if parent.BodyStudio.par.Viewmode.eval() == 'chrome' else op('mat_body')"
    g_body.par.display.expr = "1 if (parent.BodyStudio.par.Showmesh.eval() and parent.BodyStudio.par.Viewmode.eval() in ('cerulean','clay','chrome','overlay')) else 0"
    g_body.par.render.expr = g_body.par.display.expr

    g_wire = _make_pop_geo("geo_wire", in_rw, 660, 140)
    g_wire.par.material.expr = "op('mat_wire') if parent.BodyStudio.par.Rendermode.eval() == 'render2d' else op('mat_wire_dome')"
    g_wire.par.display.expr = "1 if parent.BodyStudio.par.Viewmode.eval() == 'wireframe' else 0"
    g_wire.par.render.expr = g_wire.par.display.expr

    g_pts = _make_pop_geo("geo_points", in_rp, 660, 20)
    g_pts.par.material = mat_pts
    g_pts.par.display.expr = "1 if parent.BodyStudio.par.Viewmode.eval() == 'points' else 0"
    g_pts.par.render.expr = g_pts.par.display.expr

    g_rig = _make_pop_geo("geo_rig", in_rr, 660, -100)
    g_rig.par.material.expr = "op('mat_rig') if parent.BodyStudio.par.Rendermode.eval() == 'render2d' else op('mat_rig_dome')"
    g_rig.par.display.expr = "1 if parent.BodyStudio.par.Showrig.eval() else 0"
    g_rig.par.render.expr = g_rig.par.display.expr

    # Subtle GPU-native ground grid at y = 0 (XY gridPOP rotated -90 on X)
    g_floor = rnd.create("geometryCOMP", "geo_floor")
    _set_pos(g_floor, 660, -240)
    g_floor.par.rx = -90
    for c in list(g_floor.children):
        c.destroy()
    fg = g_floor.create("gridPOP", "grid_floor")
    fg.par.sizex = 4.0
    fg.par.sizey = 4.0
    fg.par.cols = 17
    fg.par.rows = 17
    fg.par.slices = 1
    fg_ln = g_floor.create("convertPOP", "conv_floor")
    fg_ln.nodeX = 200
    fg_ln.par.convert = "touniquelines"
    fg_ln.inputConnectors[0].connect(fg)
    fg_ln.display = True
    fg_ln.render = True
    mat_fl = rnd.create("phongMAT", "mat_floor")
    _set_pos(mat_fl, 440, -240)
    mat_fl.par.emitr, mat_fl.par.emitg, mat_fl.par.emitb = 0.08, 0.24, 0.30
    mat_fl.par.blending = True
    mat_fl_line = rnd.create("lineMAT", "mat_floor_line")
    _set_pos(mat_fl_line, 260, -240)
    mat_fl_line.par.linenearcolorr, mat_fl_line.par.linenearcolorg, mat_fl_line.par.linenearcolorb = 0.20, 0.52, 0.65
    mat_fl_line.par.widthnear = 1.2
    # Clean floor grid visibility on render2d (gridSOP -> soptoPOP uses lineMAT)
    g_floor.par.material.expr = "op('mat_floor_line') if parent.BodyStudio.par.Rendermode.eval() == 'render2d' else op('mat_floor')"
    # Internal annotate boxes are applied by separate_modules() via MCP/TD annotation API

    # Render TOP (linked to Rendermode dome/360)
    rtop = rnd.create("renderTOP", "render_body")
    _set_pos(rtop, 920, 120)
    rtop.par.camera = cam
    rtop.par.geometry = "geo_body geo_wire geo_points geo_rig geo_floor"
    rtop.par.lights = "light_key light_fill light_rim"
    rtop.par.resolutionw = 1280
    rtop.par.resolutionh = 720
    rtop.par.antialias = 4
    rtop.par.rendermode.expr = "parent.BodyStudio.par.Rendermode.eval()"

    # Dark studio background
    bg = rnd.create("constantTOP", "bg_dark")
    _set_pos(bg, 920, -40)
    bg.par.resolutionw, bg.par.resolutionh = 1280, 720
    bg.par.colorr, bg.par.colorg, bg.par.colorb, bg.par.alpha = 0.03, 0.045, 0.07, 1.0

    # Switch background (dark studio vs live video)
    sw_bg = rnd.create("switchTOP", "sw_bg")
    _set_pos(sw_bg, 1120, -140)
    sw_bg.inputConnectors[0].connect(bg)
    sw_bg.inputConnectors[1].connect(in_rv)
    sw_bg.par.index.expr = "1 if parent.BodyStudio.par.Viewmode.eval() == 'overlay' else 0"

    # Level opacity for overlay blend
    lvl = rnd.create("levelTOP", "lvl_body_alpha")
    _set_pos(lvl, 1120, 120)
    lvl.inputConnectors[0].connect(rtop)
    lvl.par.opacity.expr = "parent.BodyStudio.par.Overlayblend.eval() if parent.BodyStudio.par.Viewmode.eval() == 'overlay' else 1.0"

    comp_out = rnd.create("overTOP", "comp_over_bg")
    _set_pos(comp_out, 1320, 60)
    comp_out.inputConnectors[0].connect(lvl)
    comp_out.inputConnectors[1].connect(sw_bg)

    # Corner PiP of input video in non-overlay modes
    pip_fit = rnd.create("fitTOP", "pip_fit")
    _set_pos(pip_fit, 1120, -300)
    pip_fit.par.outputresolution = "custom"
    pip_fit.par.resolutionw = 220
    pip_fit.par.resolutionh = 220
    pip_fit.par.fit = "fitbest"
    pip_fit.inputConnectors[0].connect(in_rv)

    pip_ov = rnd.create("overTOP", "comp_pip")
    _set_pos(pip_ov, 1520, 60)
    pip_ov.inputConnectors[0].connect(pip_fit)
    pip_ov.inputConnectors[1].connect(comp_out)
    pip_ov.par.prefit = "nativeres"
    pip_ov.par.extend = "zero"
    pip_ov.par.tx = 0.40
    pip_ov.par.ty = -0.32

    # Clean HUD Text TOP
    hud = rnd.create("textTOP", "hud_body")
    _set_pos(hud, 1520, 220)
    hud.par.outputresolution = "custom"
    hud.par.resolutionw = 1280
    hud.par.resolutionh = 720
    hud.par.font = "Consolas"
    hud.par.fontsizex = 11
    hud.par.fontcolorr, hud.par.fontcolorg, hud.par.fontcolorb = 0.72, 0.94, 0.98
    hud.par.alignx = "left"
    hud.par.aligny = "top"
    hud.par.positionx = 18
    hud.par.positiony = -16
    hud.par.bgalpha = 0.0
    hud.par.text.expr = (
        "'GNM Body v4 | 37.1k verts | 88 LBS swing-twist | ' + "
        "parent.BodyStudio.op('Body_Tracker/body_driver').module._STATE.get('last_status','INIT') + "
        "' | score ' + f\"{parent.BodyStudio.op('Body_Tracker/body_driver').module._STATE.get('last_score',0.0):.2f}\" + "
        "' | track ' + f\"{parent.BodyStudio.op('Body_Tracker/body_driver').module._STATE.get('last_ms',0.0):.1f} ms\" + "
        "' | FK ' + f\"{parent.BodyStudio.op('Body_Tracker/body_driver').module._STATE.get('fk_ms',0.0):.2f} ms\""
    )

    final_ov = rnd.create("overTOP", "comp_hud")
    _set_pos(final_ov, 1720, 60)
    final_ov.inputConnectors[0].connect(hud)
    final_ov.inputConnectors[1].connect(pip_ov)

    out_rnd = rnd.create("outTOP", "out_render")
    _set_pos(out_rnd, 1920, 60)
    out_rnd.inputConnectors[0].connect(final_ov)

    # Wire into Body_Render_Stage (by exact in/out name)
    _conn(deform, "out_mesh", rnd, "in_mesh")
    _conn(deform, "out_wire", rnd, "in_wire")
    _conn(deform, "out_points", rnd, "in_points")
    _conn(rig, "out_rig", rnd, "in_rig")
    _conn(vin, "out_video", rnd, "in_video")

    # Studio output
    n_out = studio.create("nullTOP", "null_body_output")
    _set_pos(n_out, 1180, 40)
    n_out.inputConnectors[0].connect(rnd.outputConnectors[0])
    o_st = studio.create("outTOP", "out_body_studio")
    _set_pos(o_st, 1380, 40)
    o_st.inputConnectors[0].connect(n_out)

    # Preview in /project1
    prev = root.op("null_body_preview")
    if prev is not None:
        prev.destroy()
    prev = root.create("nullTOP", "null_body_preview")
    _set_pos(prev, 460, -420)
    studio.outputConnectors[0].connect(prev.inputConnectors[0])

    # Note: titled color-coded annotateCOMP boxes are created cleanly via MCP annotation tool
    # First cook
    trk.op("body_driver").module.step()
    print("[GNM_Body_Studio] Built successfully!")
    return studio
