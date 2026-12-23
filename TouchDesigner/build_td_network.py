"""
Build /project1/GNM_POP_Studio inside TouchDesigner 2025.32460.
100% GPU-native POP architecture for Google GNM v4 OpenXR Head + GLR v4 729-Landmark DirectML Tracker.
"""

import json
from pathlib import Path

TD_DIR = Path(__file__).resolve().parent
ASSETS_DIR = TD_DIR / "gnm_assets"
MANIFEST = json.loads((ASSETS_DIR / "gnm_manifest.json").read_text(encoding="utf-8"))

JAW_DROP_INDEX = MANIFEST["shape_names"].index("jaw_drop")
NUM_SHAPES = int(MANIFEST["num_shapes"])
ROWS_PER_SHAPE = int(MANIFEST["rows_per_shape"])
PIVOT = MANIFEST["neck_pivot"]


def _set_pos(o, x, y):
    o.nodeX = x
    o.nodeY = y


def _clear_children(comp):
    for c in list(comp.children):
        c.destroy()


def build_gnm_pop_studio():
    root = op("/project1")
    existing = root.op("GNM_POP_Studio")
    if existing is not None:
        existing.destroy()

    studio = root.create("baseCOMP", "GNM_POP_Studio")
    _set_pos(studio, 200, -50)
    studio.par.parentshortcut = "GnmStudio"

    # --- Custom Parameters on /project1/GNM_POP_Studio ---
    p_ctrl = studio.appendCustomPage("GNM Controls")
    p = p_ctrl.appendMenu("Source", label="Video Source")[0]
    p.menuNames = ["webcam", "movie"]
    p.menuLabels = ["Webcam (Live)", "Movie / Image"]
    p.default = "webcam"
    p.val = "webcam"

    p = p_ctrl.appendStr("Camdevice", label="Camera Device")[0]
    p.default = "USB Camera"
    p.val = "USB Camera"

    p = p_ctrl.appendToggle("Trackactive", label="GLR 729 Tracking")[0]
    p.default = True
    p.val = True

    p = p_ctrl.appendToggle("Fitidentity", label="Fit Identity (24 PCA)")[0]
    p.default = True
    p.val = True

    p = p_ctrl.appendToggle("Enabletongue", label="Tongue Tracking (5-Axis)")[0]
    p.default = True
    p.val = True

    p = p_ctrl.appendToggle("Mirror", label="Mirror Webcam")[0]
    p.default = True
    p.val = True

    p = p_ctrl.appendMenu("Posemode", label="Camera / Pose Mode")[0]
    p.menuNames = ["bust", "centered", "free"]
    p.menuLabels = [
        "Fixed Bust (Anchored Shoulders)",
        "Fixed Camera (Centered Head)",
        "Free 6-DoF (AR Overlay)",
    ]
    p.default = "bust"
    p.val = "bust"

    p = p_ctrl.appendFloat("Rotscale", label="Head Rotation Scale")[0]
    p.min, p.max, p.normMin, p.normMax, p.default, p.val = 0.0, 1.5, 0.0, 1.2, 0.72, 0.72

    p_ctrl.appendPulse("Calibratepose", label="Zero / Center Pose")

    p = p_ctrl.appendFloat("Gain", label="Expression Gain")[0]
    p.min, p.max, p.normMin, p.normMax, p.default, p.val = 0.0, 2.5, 0.0, 2.0, 1.0, 1.0

    p = p_ctrl.appendFloat("Smoothing", label="Smoothing")[0]
    p.min, p.max, p.normMin, p.normMax, p.default, p.val = 0.0, 0.92, 0.0, 0.9, 0.15, 0.15

    p = p_ctrl.appendMenu("Syncmode", label="RGB <-> 3D Sync Mode")[0]
    p.menuNames = ["synced", "async"]
    p.menuLabels = ["Frame-Locked (0-Lag Overlay)", "Async Worker (60 FPS Studio)"]
    p.default = "synced"
    p.val = "synced"

    p = p_ctrl.appendFile("Mediafile", label="Test Video / Image")[0]
    p.default = str(TD_DIR / "test_media" / "test_faces_demo.mp4")
    p.val = str(TD_DIR / "test_media" / "test_faces_demo.mp4")

    p = p_ctrl.appendFloat("Overlayblend", label="Overlay 3D Opacity")[0]
    p.min, p.max, p.normMin, p.normMax, p.default, p.val = 0.0, 1.0, 0.0, 1.0, 0.78, 0.78

    p = p_ctrl.appendFloat("Contour", label="Contour Allowance")[0]
    p.min, p.max, p.normMin, p.normMax, p.default, p.val = 0.0, 1.5, 0.0, 1.2, 0.78, 0.78

    p = p_ctrl.appendInt("Trackstride", label="Track Every N Frames")[0]
    p.min, p.max, p.normMin, p.normMax, p.default, p.val = 1, 4, 1, 4, 1, 1

    p_ctrl.appendPulse("Resetfit", label="Reset Fit")

    p_vis = studio.appendCustomPage("POP Visuals")
    p = p_vis.appendMenu("Viewmode", label="View Mode")[0]
    p.menuNames = ["cerulean", "chrome", "particles", "pointcloud", "wireframe", "landmarks", "overlay"]
    p.menuLabels = [
        "Cerulean GNM + Particles (POP)",
        "Reflective Chrome + Particles (PBR)",
        "Pure Face Particles & Trails (POP)",
        "Point Cloud (17k POP)",
        "Topological Wireframe (POP)",
        "729 GLR Landmarks (POP)",
        "Camera + GNM + Particles Overlay",
    ]
    p.default = "cerulean"
    p.val = "cerulean"

    p = p_vis.appendToggle("Showlandmarks", label="Show 729 Landmarks POP")[0]
    p.default = True
    p.val = True

    p = p_vis.appendFloat("Pointscale", label="POP Point Size")[0]
    p.min, p.max, p.normMin, p.normMax, p.default, p.val = 0.5, 14.0, 1.0, 10.0, 4.0, 4.0

    p = p_vis.appendFloat("Noiseamp", label="POP Sculpt Noise")[0]
    p.min, p.max, p.normMin, p.normMax, p.default, p.val = 0.0, 2.0, 0.0, 1.5, 0.0, 0.0

    p = p_vis.appendToggle("Showhud", label="Show Telemetry HUD")[0]
    p.default = True
    p.val = True

    p = p_vis.appendToggle("Showpip", label="Show Webcam PiP")[0]
    p.default = True
    p.val = True

    p = p_vis.appendMenu("Rendermode", label="Render Mode (Dome / 360)")[0]
    p.menuNames = ["render2d", "fisheye180", "dualparaboloid", "cubemap"]
    p.menuLabels = [
        "2D Perspective (Standard)",
        "Fish-Eye 180 (Fulldome)",
        "Dual Paraboloid (360)",
        "Cube Map (360)",
    ]
    p.default = "render2d"
    p.val = "render2d"

    p_part = studio.appendCustomPage("POP Particles")
    p = p_part.appendToggle("Enableparticles", label="Enable Face Particles & Trails")[0]
    p.default = True
    p.val = True

    p = p_part.appendMenu("Emitfrom", label="Emit Source")[0]
    p.menuNames = ["points", "mesh"]
    p.menuLabels = ["out_points (17k Face Verts)", "out_mesh (Sprinkle Surface)"]
    p.default = "points"
    p.val = "points"

    for pname, plabel, lo, hi, dv in [
        ("Particlerate", "Birth Rate (pts/s)", 0.0, 18000.0, 4000.0),
        ("Particlelife", "Particle Life (s)", 0.2, 4.5, 1.5),
        ("Emitvel", "Face Normal Emit Vel", 0.0, 4.0, 0.85),
        ("Swirlforce", "Vortex Swirl Force", -6.0, 6.0, 2.4),
        ("Radialforce", "Radial Outward Force", -3.0, 4.0, 0.75),
        ("Updraft", "Upward Buoyancy", -3.0, 3.0, 0.45),
        ("Curlamp", "Turbulence Amp", 0.0, 2.0, 0.35),
        ("Traillength", "Trail Length (s)", 0.05, 1.2, 0.45),
        ("Trailwidth", "Trail Width (px)", 0.4, 5.0, 2.0),
        ("Exprburst", "Expression Burst Gain", 0.0, 5.0, 2.2),
    ]:
        pp = p_part.appendFloat(pname, label=plabel)[0]
        pp.min, pp.max, pp.normMin, pp.normMax, pp.default, pp.val = lo, hi, lo, hi, dv, dv

    p_part.appendPulse("Resetparticles", label="Reset Particles & Trails")

    p_fx = studio.appendCustomPage("POP Mesh FX")
    p = p_fx.appendMenu("Meshfx", label="Mesh POP Effect")[0]
    p.menuNames = ["none", "shatter", "crystal", "plexus", "voxels", "liquid"]
    p.menuLabels = [
        "None (Clean GNM Head)",
        "Polygonal Shatter & Spin (facetPOP)",
        "Crystalline Spikes (extrudePOP)",
        "Neural Plexus Web (proximityPOP)",
        "3D Prism Armor Mask (copyPOP)",
        "Liquid Twist & Wave (twistPOP)",
    ]
    p.default = "none"
    p.val = "none"

    p = p_fx.appendMenu("Fxshader", label="Surface Material")[0]
    p.menuNames = ["auto", "hologram", "chrome", "cerulean", "wireframe"]
    p.menuLabels = [
        "Auto (Best per FX)",
        "Iridescent Hologram (GLSL)",
        "Liquid Chrome (PBR)",
        "Cerulean Anatomical (GLSL)",
        "Electric Wireframe (Line)",
    ]
    p.default = "auto"
    p.val = "auto"

    for pname, plabel, lo, hi, dv in [
        ("Fxamount", "FX Intensity", 0.0, 2.0, 0.85),
        ("Fxspeed", "FX Wave Speed", 0.0, 3.0, 0.85),
        ("Fxexprreact", "Expression Reactivity", 0.0, 3.0, 1.6),
        ("Plexusdist", "Plexus Connect Radius", 0.08, 0.55, 0.24),
    ]:
        pf = p_fx.appendFloat(pname, label=plabel)[0]
        pf.min, pf.max, pf.normMin, pf.normMax, pf.default, pf.val = lo, hi, lo, hi, dv, dv

    p_man = studio.appendCustomPage("Manual Test")
    for pname, plabel, lo, hi, dv in [
        ("Manualjaw", "Manual Jaw Drop", 0.0, 1.0, 0.0),
        ("Manualsmile", "Manual Smile", 0.0, 1.0, 0.0),
        ("Manualblink", "Manual Blink", 0.0, 1.0, 0.0),
        ("Manualid", "Manual Identity Morph", -2.0, 2.0, 0.0),
    ]:
        pm = p_man.appendFloat(pname, label=plabel)[0]
        pm.min, pm.max, pm.normMin, pm.normMax, pm.default, pm.val = lo, hi, lo, hi, dv, dv

    # =========================================================================
    # 1. VideoIn (baseCOMP)
    # =========================================================================
    vid = studio.create("baseCOMP", "VideoIn")
    _set_pos(vid, 0, 200)
    vid.par.parentshortcut = "VideoIn"

    cam_in = vid.create("videodeviceinTOP", "cam_in")
    _set_pos(cam_in, 0, 100)
    cam_in.par.active.expr = "parent.GnmStudio.par.Source == 'webcam'"
    # Pick first real camera if USB Camera exists
    avail = list(cam_in.par.device.menuLabels)
    chosen_cam = "USB Camera" if "USB Camera" in avail else ("Camera (NVIDIA Broadcast)" if "Camera (NVIDIA Broadcast)" in avail else (avail[0] if avail else ""))
    if chosen_cam:
        cam_in.par.device = chosen_cam
        studio.par.Camdevice = chosen_cam
        # Force 30Hz/60Hz capture format (avoids USB YUY2 defaulting to 5Hz!)
        fmt_names = list(cam_in.par.signalformat.menuNames)
        for pref in ("f1280x720p-60.00hz", "f1280x720p-30.00hz", "f640x360p-30.00hz", "f640x480p-30.00hz", "f1920x1080p-30.00hz"):
            if pref in fmt_names:
                cam_in.par.signalformat = pref
                break

    movie_in = vid.create("moviefileinTOP", "movie_in")
    _set_pos(movie_in, 0, -50)
    movie_in.par.file.expr = "parent.GnmStudio.par.Mediafile"
    movie_in.par.play = True

    sw_vid = vid.create("switchTOP", "switch_source")
    _set_pos(sw_vid, 200, 25)
    sw_vid.inputConnectors[0].connect(cam_in)
    sw_vid.inputConnectors[1].connect(movie_in)
    sw_vid.par.index.expr = "0 if parent.GnmStudio.par.Source == 'webcam' else 1"

    # Single unified 16:9 aspect fit (shared identically by GLR tracking AND RGB overlay!)
    fit_master = vid.create("fitTOP", "fit_master")
    _set_pos(fit_master, 380, 25)
    fit_master.inputConnectors[0].connect(sw_vid)
    fit_master.par.outputresolution = "custom"
    fit_master.par.resolutionw = 1280
    fit_master.par.resolutionh = 720
    fit_master.par.fit = "fitbest"

    fit_track = vid.create("fitTOP", "fit_track")
    _set_pos(fit_track, 560, 120)
    fit_track.inputConnectors[0].connect(fit_master)
    fit_track.par.outputresolution = "custom"
    fit_track.par.resolutionw = 640
    fit_track.par.resolutionh = 360
    fit_track.par.fit = "fitbest"

    null_vid = vid.create("nullTOP", "null_video")
    _set_pos(null_vid, 740, 120)
    null_vid.inputConnectors[0].connect(fit_track)

    out_vid = vid.create("outTOP", "out_video")
    _set_pos(out_vid, 920, 120)
    out_vid.inputConnectors[0].connect(null_vid)

    null_vid_hd = vid.create("nullTOP", "null_video_hd")
    _set_pos(null_vid_hd, 740, -40)
    null_vid_hd.inputConnectors[0].connect(fit_master)

    out_vid_hd = vid.create("outTOP", "out_video_hd")
    _set_pos(out_vid_hd, 920, -40)
    out_vid_hd.inputConnectors[0].connect(null_vid_hd)

    # =========================================================================
    # 2. GNM_Assets (baseCOMP) - Float32 GPU Morph & Meta Texture Banks
    # =========================================================================
    assets = studio.create("baseCOMP", "GNM_Assets")
    _set_pos(assets, 0, -50)
    assets.par.parentshortcut = "GnmAssets"

    st_morph = assets.create("scriptTOP", "script_morphs")
    _set_pos(st_morph, 0, 80)
    cb_m = op(st_morph.par.callbacks.eval())
    cb_m.par.language = "python"
    cb_m.text = f"""import numpy as np
_CACHE = None
def onCook(scriptOp):
    global _CACHE
    if _CACHE is None:
        _CACHE = np.ascontiguousarray(np.load(r"{ASSETS_DIR / 'gnm_morphs.npy'}"), dtype=np.float32)
    scriptOp.copyNumpyArray(_CACHE)
"""
    null_m = assets.create("nullTOP", "null_morphs")
    _set_pos(null_m, 200, 80)
    null_m.inputConnectors[0].connect(st_morph)
    out_m = assets.create("outTOP", "out_morphs")
    _set_pos(out_m, 400, 80)
    out_m.inputConnectors[0].connect(null_m)

    st_meta = assets.create("scriptTOP", "script_meta")
    _set_pos(st_meta, 0, -80)
    cb_meta = op(st_meta.par.callbacks.eval())
    cb_meta.par.language = "python"
    cb_meta.text = f"""import numpy as np
_CACHE = None
def onCook(scriptOp):
    global _CACHE
    if _CACHE is None:
        _CACHE = np.ascontiguousarray(np.load(r"{ASSETS_DIR / 'gnm_meta.npy'}"), dtype=np.float32)
    scriptOp.copyNumpyArray(_CACHE)
"""
    null_meta = assets.create("nullTOP", "null_meta")
    _set_pos(null_meta, 200, -80)
    null_meta.inputConnectors[0].connect(st_meta)
    out_meta = assets.create("outTOP", "out_meta")
    _set_pos(out_meta, 400, -80)
    out_meta.inputConnectors[0].connect(null_meta)

    st_morph.cook(force=True)
    st_meta.cook(force=True)

    # =========================================================================
    # 3. GLR_Tracker (baseCOMP) - DirectML GLR-v4 729-Landmark & GNM Solver
    # =========================================================================
    trk = studio.create("baseCOMP", "GLR_Tracker")
    _set_pos(trk, 250, 200)
    trk.par.parentshortcut = "GlrTracker"

    in_trk_vid = trk.create("inTOP", "in_video")
    _set_pos(in_trk_vid, 0, 120)

    ext_dat = trk.create("textDAT", "GLRTrackerEXT")
    _set_pos(ext_dat, 0, -140)
    ext_dat.par.language = "python"
    ext_dat.text = f"""import sys
TD_DIR = r"{TD_DIR}"
if TD_DIR not in sys.path:
    sys.path.insert(0, TD_DIR)
import gnm_runtime


class GLRTrackerEXT:
    def __init__(self, ownerComp):
        self.ownerComp = ownerComp
        self.tracker = None
        self._frame_counter = 0
        self._init_error = ""
        self._ensure_tracker()

    def _ensure_tracker(self):
        if self.tracker is not None:
            return True
        try:
            self.tracker = gnm_runtime.GNMTracker()
            self._init_error = ""
            return True
        except Exception as e:
            self._init_error = str(e)
            print("[GNM] Tracker init error:", e)
            return False

    @property
    def Tracker(self):
        return self.tracker

    def onDestroyTD(self):
        if self.tracker is not None and hasattr(self.tracker, "shutdown"):
            self.tracker.shutdown()

    def ResetFit(self):
        if self.tracker is not None:
            self.tracker.reset()

    def CalibratePose(self):
        if self.tracker is not None:
            self.tracker.calibrate_neutral()

    def StepFrame(self):
        if not self._ensure_tracker():
            return
        studio = parent.GnmStudio
        if studio is None:
            return
        self._frame_counter += 1
        stride = max(1, int(studio.par.Trackstride.eval()))
        if self._frame_counter % stride != 0 and self.tracker.lock_frames > 0:
            return

        track_active = bool(studio.par.Trackactive.eval())
        arr = None
        if track_active:
            vid = self.ownerComp.op("in_video")
            if vid is not None and vid.width > 16 and vid.height > 16:
                arr = vid.numpyArray(delayed=True)

        # In 'overlay' view mode, automatically use exact camera-space 'free' pose for sub-pixel RGB-3D alignment!
        eff_pose_mode = "free" if str(studio.par.Viewmode.eval()) == "overlay" else str(studio.par.Posemode.eval())
        self.tracker.process_frame(
            arr,
            track_active=track_active,
            fit_identity=bool(studio.par.Fitidentity.eval()),
            gain=float(studio.par.Gain.eval()),
            smoothing=float(studio.par.Smoothing.eval()),
            contour=float(studio.par.Contour.eval()),
            mirror=bool(studio.par.Mirror.eval()),
            pose_mode=eff_pose_mode,
            rot_scale=float(studio.par.Rotscale.eval()),
            sync_mode=str(studio.par.Syncmode.eval()),
            enable_tongue=bool(studio.par.Enabletongue.eval()) if hasattr(studio.par, "Enabletongue") else True,
            manual_jaw=float(studio.par.Manualjaw.eval()),
            manual_smile=float(studio.par.Manualsmile.eval()),
            manual_blink=float(studio.par.Manualblink.eval()),
            manual_id=float(studio.par.Manualid.eval()),
        )

        # Force-cook the 3 scriptCHOP outputs with freshly solved data
        for name in ("script_weights", "script_pose", "script_lm729"):
            sop = self.ownerComp.op(name)
            if sop is not None:
                sop.cook(force=True)
"""

    trk.par.ext0object = "me.mod('GLRTrackerEXT').GLRTrackerEXT(me)"
    trk.par.ext0promote = True
    trk.par.reinitextensions.pulse()

    # Frame executeDAT
    exec_f = trk.create("executeDAT", "exec_frame")
    _set_pos(exec_f, 200, -140)
    exec_f.par.framestart = True
    exec_f.text = """def onFrameStart(frame):
    parent.GlrTracker.StepFrame()
    return
"""

    # Parameter executeDAT for Resetfit & Calibratepose pulses on parent.GnmStudio
    pexec = trk.create("parameterexecuteDAT", "parexec_reset")
    _set_pos(pexec, 400, -140)
    pexec.par.op = "../.."
    pexec.par.pars = "Resetfit Calibratepose"
    pexec.par.builtin = False
    pexec.par.onpulse = True
    pexec.text = """def onPulse(par):
    if par.name == 'Resetfit':
        parent.GlrTracker.ResetFit()
    elif par.name == 'Calibratepose':
        parent.GlrTracker.CalibratePose()
    return
"""

    # Output 1: script_weights (1 channel, 93 samples for glslPOP array0chop)
    sc_w = trk.create("scriptCHOP", "script_weights")
    _set_pos(sc_w, 200, 120)
    cb_w = op(sc_w.par.callbacks.eval())
    cb_w.par.language = "python"
    cb_w.text = f"""import numpy as np
def onCook(scriptOp):
    scriptOp.clear()
    ext = parent.GlrTracker
    tr = ext.Tracker if ext else None
    vals = tr.weights if tr is not None else np.zeros({NUM_SHAPES}, dtype=np.float32)
    scriptOp.numSamples = len(vals)
    ch = scriptOp.appendChan('w')
    ch.vals = vals
"""
    null_w = trk.create("nullCHOP", "null_weights")
    _set_pos(null_w, 400, 120)
    null_w.inputConnectors[0].connect(sc_w)
    out_w = trk.create("outCHOP", "out_weights")
    _set_pos(out_w, 600, 120)
    out_w.inputConnectors[0].connect(null_w)

    # Output 2: script_pose (named channels)
    sc_p = trk.create("scriptCHOP", "script_pose")
    _set_pos(sc_p, 200, 0)
    cb_p = op(sc_p.par.callbacks.eval())
    cb_p.par.language = "python"
    cb_p.text = """POSE_KEYS = [
    'tx','ty','tz','rx','ry','rz','sx','sy','sz',
    'neck_rx','neck_ry','neck_rz','sh_rx','sh_ry','sh_rz','tracking','valid_pts','inference_ms','solver_ms','fps_glr','reproj_px','gaze_x','gaze_y','hfov','vfov'
]
def onCook(scriptOp):
    scriptOp.clear()
    scriptOp.numSamples = 1
    ext = parent.GlrTracker
    tr = ext.Tracker if ext else None
    pose = tr.pose if tr is not None else {}
    for k in POSE_KEYS:
        c = scriptOp.appendChan(k)
        c[0] = float(pose.get(k, 1.0 if k in ('sx','sy','sz') else 0.0))
    # Also expose key OpenXR expressions as readable CHOP channels
    if tr is not None:
        for ek in ('jaw_drop', 'lip_corner_puller_l', 'lip_corner_puller_r', 'eyes_closed_l', 'eyes_closed_r'):
            c = scriptOp.appendChan(ek)
            c[0] = float(tr.weights[tr.shape_index[ek]])
"""
    null_p = trk.create("nullCHOP", "null_pose")
    _set_pos(null_p, 400, 0)
    null_p.inputConnectors[0].connect(sc_p)
    out_p = trk.create("outCHOP", "out_pose")
    _set_pos(out_p, 600, 0)
    out_p.inputConnectors[0].connect(null_p)

    # Output 3: script_lm729 (729 samples x 4 channels: px, py, pz, conf)
    sc_lm = trk.create("scriptCHOP", "script_lm729")
    _set_pos(sc_lm, 200, -60)
    cb_lm = op(sc_lm.par.callbacks.eval())
    cb_lm.par.language = "python"
    cb_lm.text = """import numpy as np
def onCook(scriptOp):
    scriptOp.clear()
    ext = parent.GlrTracker
    tr = ext.Tracker if ext else None
    pts = tr.landmarks_3d if tr is not None else np.zeros((729, 4), dtype=np.float32)
    scriptOp.numSamples = pts.shape[0]
    for i, cname in enumerate(('px', 'py', 'pz', 'conf')):
        ch = scriptOp.appendChan(cname)
        ch.vals = pts[:, i]
"""
    null_lm = trk.create("nullCHOP", "null_lm729")
    _set_pos(null_lm, 400, -60)
    null_lm.inputConnectors[0].connect(sc_lm)
    out_lm = trk.create("outCHOP", "out_lm729")
    _set_pos(out_lm, 600, -60)
    out_lm.inputConnectors[0].connect(null_lm)

    # =========================================================================
    # 4. GNM_POP_Deformer (baseCOMP) - 100% GPU POP Morph + LBS + Normals + FX
    # =========================================================================
    defm = studio.create("baseCOMP", "GNM_POP_Deformer")
    _set_pos(defm, 500, 50)
    defm.par.parentshortcut = "GnmDeformer"

    in_d_morphs = defm.create("inTOP", "in_morphs")
    _set_pos(in_d_morphs, 0, 260)
    in_d_meta = defm.create("inTOP", "in_meta")
    _set_pos(in_d_meta, 0, 160)
    in_d_weights = defm.create("inCHOP", "in_weights")
    _set_pos(in_d_weights, 0, 60)
    in_d_pose = defm.create("inCHOP", "in_pose")
    _set_pos(in_d_pose, 0, -40)

    filein = defm.create("fileinPOP", "filein_base")
    _set_pos(filein, 0, -180)
    filein.par.file = str(ASSETS_DIR / "gnm_base.ply")

    # Add point Color + Tex attributes so glslPOP writes anatomical metadata (Color) & exact iris/pupil UVs (Tex)
    attr_init = defm.create("attributePOP", "attr_init")
    _set_pos(attr_init, 180, -180)
    attr_init.inputConnectors[0].connect(filein)
    attr_init.par.attr.sequence.numBlocks = 2
    attr_init.par.attr0name = "color"
    attr_init.par.attr0type = "color"
    attr_init.par.attr1name = "tex"
    attr_init.par.attr1type = "float"
    attr_init.par.attr1numcomps = 3

    # GPU Compute Shader POP: 93 GNM Morph Targets + Neck LBS
    glsl_def = defm.create("glslPOP", "glsl_gnm_deform")
    _set_pos(glsl_def, 380, -180)
    glsl_def.inputConnectors[0].connect(attr_init)
    glsl_def.par.outputattrs = "P Color Tex"
    glsl_def.par.sampler.sequence.numBlocks = 2
    glsl_def.par.sampler0name = "sMorphs"
    glsl_def.par.sampler0top = "in_morphs"
    glsl_def.par.sampler0filter = "nearest"
    glsl_def.par.sampler1name = "sMeta"
    glsl_def.par.sampler1top = "in_meta"
    glsl_def.par.sampler1filter = "nearest"

    glsl_def.par.array.sequence.numBlocks = 1
    glsl_def.par.array0name = "uWeights"
    glsl_def.par.array0type = "float"
    glsl_def.par.array0chop = "in_weights"
    glsl_def.par.array0arraytype = "uniformarray"

    glsl_def.par.vec.sequence.numBlocks = 4
    glsl_def.par.vec0name = "uNeckRot"
    glsl_def.par.vec0type = "vec3"
    glsl_def.par.vec0valuex.expr = "op('in_pose')['neck_rx']"
    glsl_def.par.vec0valuey.expr = "op('in_pose')['neck_ry']"
    glsl_def.par.vec0valuez.expr = "op('in_pose')['neck_rz']"

    glsl_def.par.vec1name = "uPivot"
    glsl_def.par.vec1type = "vec3"
    glsl_def.par.vec1valuex = float(PIVOT[0])
    glsl_def.par.vec1valuey = float(PIVOT[1])
    glsl_def.par.vec1valuez = float(PIVOT[2])

    glsl_def.par.vec2name = "uGaze"
    glsl_def.par.vec2type = "vec3"
    glsl_def.par.vec2valuex.expr = "float(op('in_pose')['gaze_x'])"
    glsl_def.par.vec2valuey.expr = "float(op('in_pose')['gaze_y'])"
    glsl_def.par.vec2valuez = 0.0

    glsl_def.par.vec3name = "uShCounter"
    glsl_def.par.vec3type = "vec3"
    glsl_def.par.vec3valuex.expr = "float(op('in_pose')['sh_rx'])"
    glsl_def.par.vec3valuey.expr = "float(op('in_pose')['sh_ry'])"
    glsl_def.par.vec3valuez.expr = "float(op('in_pose')['sh_rz'])"

    comp_dat = op(glsl_def.par.computedat.eval())
    comp_dat.par.language = "glsl"
    comp_dat.text = f"""mat3 rotXYZ(vec3 r) {{
    vec3 c = cos(r);
    vec3 s = sin(r);
    // GLSL mat3 constructor takes COLUMNS (transpose of row-major math notation)
    mat3 rx = mat3(1.0, 0.0, 0.0,   0.0, c.x, s.x,   0.0, -s.x, c.x);
    mat3 ry = mat3(c.y, 0.0, -s.y,  0.0, 1.0, 0.0,   s.y, 0.0, c.y);
    mat3 rz = mat3(c.z, s.z, 0.0,  -s.z, c.z, 0.0,   0.0, 0.0, 1.0);
    return rz * ry * rx;
}}

void main() {{
    const uint id = TDIndex();
    if (id >= TDNumElements()) return;

    vec3 p = TDIn_P(0, id);
    int vx = int(id) & 1023;
    int vy = int(id) >> 10;

    // GPU evaluation of all {NUM_SHAPES} GNM v4 OpenXR morph targets
    // (0..23 = identity PCA, 24..91 = OpenXR expressions, 92 = contour)
    for (int k = 0; k < {NUM_SHAPES}; k++) {{
        float w = uWeights[k];
        if (abs(w) > 0.0001) {{
            p += w * texelFetch(sMorphs, ivec2(vx, k * {ROWS_PER_SHAPE} + vy), 0).rgb;
        }}
    }}

    // Per-vertex anatomical metadata: R=neck_weight, G=region, B=neck_fade, A=exterior
    vec4 meta = texelFetch(sMeta, ivec2(vx, vy), 0);

    // Smooth C1 Tongue <-> Lower-Lip Clearance (zero jagged clipping, zero kinks!)
    float jawW = clamp(uWeights[{JAW_DROP_INDEX}], 0.0, 1.35);
    if (meta.g > 0.75 && meta.g < 0.85 && jawW > 0.16) {{
        // Exact lower-lip outer crest measured from gnm_openxr_head.npz (lm 233 moves -2.186*jaw in Y, -0.71*jaw in Z)
        float x2 = p.x * p.x;
        float lipY = -7.03 - 2.35 * jawW + 0.22 * x2;
        float lipZ = 3.23 - 0.55 * jawW - 0.205 * x2;
        // Soft continuous bell over the lower-lip region (no hard threshold kinks!)
        float xMask = 1.0 - smoothstep(1.9, 2.7, abs(p.x));
        float zFront = smoothstep(lipZ - 1.45, lipZ + 0.20, p.z);
        float belowCrest = smoothstep(lipY + 0.85, lipY - 0.15, p.y);
        float wCol = xMask * zFront * belowCrest;
        // Push gently UP & FORWARD smoothly over the lip crest so tongue rides cleanly on top of the lower lip!
        float dzNeeded = max(0.0, (lipZ + 0.36) - p.z);
        float dyNeeded = max(0.0, (lipY + 0.32) - p.y);
        p.z += dzNeeded * wCol * 0.85;
        p.y += dyNeeded * xMask * smoothstep(lipZ - 1.25, lipZ - 0.10, p.z) * (1.0 - smoothstep(lipZ + 0.20, lipZ + 1.05, p.z)) * 0.75;
    }}

    // Anatomical 2-joint neck-pivot skinning:
    // meta.r is neck/torso weight (0 on head, 1 on shoulders/chest).
    // - In 'bust' mode (uNeckRot != 0): rotates head (1 - meta.r) around uPivot while shoulders stay anchored.
    // - In 'overlay'/'free'/'centered' mode (uShCounter != 0): counter-rotates shoulders (meta.r) around uPivot
    //   by EXACT transpose(rotXYZ(uShCounter)) = R_head^-1 so head stays 100% locked to RGB face while shoulders stay LEVEL!
    float headW = 1.0 - meta.r;
    if (headW > 0.0001 && dot(uNeckRot, uNeckRot) > 1e-8) {{
        mat3 R = rotXYZ(uNeckRot);
        vec3 rel = p - uPivot;
        p += headW * ((R * rel) - rel);
    }}
    if (meta.r > 0.0001 && dot(uShCounter, uShCounter) > 1e-8) {{
        mat3 Rinv = transpose(rotXYZ(uShCounter));
        vec3 rel = p - uPivot;
        p += meta.r * ((Rinv * rel) - rel);
    }}

    vec3 restP = TDIn_P(0, id);
    bool isEye = (meta.g > 0.35 && meta.g < 0.65);
    vec3 eyeC = (restP.x >= 0.0) ? vec3(3.085263, 0.002575, -0.004525) : vec3(-3.085263, -0.002575, 0.004525);
    float eyeU = 0.5 + (restP.x - eyeC.x) * 0.07 - uGaze.x * 0.026;
    float eyeV = 0.2 + (restP.y - eyeC.y) * 0.07 - uGaze.y * 0.020;
    P[id] = p;
    Color[id] = isEye
        ? vec4(meta.g, eyeU, eyeV, clamp(uWeights[{JAW_DROP_INDEX}], 0.0, 1.0))
        : vec4(meta.g, meta.b, meta.a, clamp(uWeights[{JAW_DROP_INDEX}], 0.0, 1.0));
    Tex[id] = vec3(eyeU, eyeV, 0.0);
}}
"""

    # GPU smooth normals (no tangents needed without normal map -> zero warnings)
    norm_pop = defm.create("normalPOP", "normal_gnm")
    _set_pos(norm_pop, 560, -180)
    norm_pop.inputConnectors[0].connect(glsl_def)
    norm_pop.par.nml = "alwayscompute"
    norm_pop.par.tang = "noaction"

    # Optional creative GPU POP noise displacement
    lfo_n = defm.create("speedCHOP", "speed_noise")
    _set_pos(lfo_n, 740, -40)
    const_spd = defm.create("constantCHOP", "const_spd")
    _set_pos(const_spd, 560, -40)
    const_spd.par.const0name = "rate"
    const_spd.par.const0value = 0.45
    lfo_n.inputConnectors[0].connect(const_spd)

    noise_fx = defm.create("noisePOP", "noise_fx")
    _set_pos(noise_fx, 740, -180)
    noise_fx.inputConnectors[0].connect(norm_pop)
    noise_fx.par.amp.expr = "parent.GnmStudio.par.Noiseamp"
    noise_fx.par.period = 6.5
    noise_fx.par.harmon = 2
    noise_fx.par.t4d.expr = "op('speed_noise')[0]"
    noise_fx.par.combineop = "add"
    noise_fx.par.combineattrscope = "P"
    noise_fx.par.outputattrscope = "P"
    noise_fx.par.bypass.expr = "parent.GnmStudio.par.Noiseamp < 0.001"

    # Apply live 3D head pose + cm->TD scale (0.1) on GPU
    xform = defm.create("transformPOP", "xform_pose")
    _set_pos(xform, 920, -180)
    xform.inputConnectors[0].connect(noise_fx)
    xform.par.scale = 0.1
    xform.par.tx.expr = "op('in_pose')['tx']"
    xform.par.ty.expr = "op('in_pose')['ty']"
    xform.par.tz.expr = "op('in_pose')['tz']"
    xform.par.rx.expr = "op('in_pose')['rx']"
    xform.par.ry.expr = "op('in_pose')['ry']"
    xform.par.rz.expr = "op('in_pose')['rz']"

    # Branch 1: Full deformed GNM POP triangle mesh
    null_mesh = defm.create("nullPOP", "null_mesh")
    _set_pos(null_mesh, 1120, -80)
    null_mesh.inputConnectors[0].connect(xform)
    out_mesh = defm.create("outPOP", "out_mesh")
    _set_pos(out_mesh, 1300, -80)
    out_mesh.inputConnectors[0].connect(null_mesh)

    # Branch 2: 17k GPU Point Cloud POP
    conv_pts = defm.create("convertPOP", "convert_points")
    _set_pos(conv_pts, 1120, -200)
    conv_pts.inputConnectors[0].connect(xform)
    conv_pts.par.convert = "topointprims"
    null_pts = defm.create("nullPOP", "null_points")
    _set_pos(null_pts, 1300, -200)
    null_pts.inputConnectors[0].connect(conv_pts)
    out_pts = defm.create("outPOP", "out_points")
    _set_pos(out_pts, 1480, -200)
    out_pts.inputConnectors[0].connect(null_pts)

    # Branch 3: Topological Wireframe POP (unique edges)
    conv_wire = defm.create("convertPOP", "convert_wire")
    _set_pos(conv_wire, 1120, -320)
    conv_wire.inputConnectors[0].connect(xform)
    conv_wire.par.convert = "touniquelines"
    null_wire = defm.create("nullPOP", "null_wire")
    _set_pos(null_wire, 1300, -320)
    null_wire.inputConnectors[0].connect(conv_wire)
    out_wire = defm.create("outPOP", "out_wire")
    _set_pos(out_wire, 1480, -320)
    out_wire.inputConnectors[0].connect(null_wire)

    # =========================================================================
    # 5. GNM_Landmarks_POP (baseCOMP) - Live 729 GLR Landmarks as GPU POP
    # =========================================================================
    lmp = studio.create("baseCOMP", "GNM_Landmarks_POP")
    _set_pos(lmp, 500, 260)
    lmp.par.parentshortcut = "GnmLandmarks"

    in_lm_c = lmp.create("inCHOP", "in_lm729")
    _set_pos(in_lm_c, 0, 60)
    in_lm_p = lmp.create("inCHOP", "in_pose")
    _set_pos(in_lm_p, 0, -60)

    c2p = lmp.create("choptoPOP", "chopto_lm729")
    _set_pos(c2p, 200, 60)
    c2p.par.chop = "in_lm729"
    c2p.par.surftype = "points"
    c2p.par.chanscope = "px py pz"
    c2p.par.attrscope = "P"

    attr_lm = lmp.create("attributePOP", "attr_lm_color")
    _set_pos(attr_lm, 380, 60)
    attr_lm.inputConnectors[0].connect(c2p)
    attr_lm.par.attr.sequence.numBlocks = 1
    attr_lm.par.attr0name = "color"
    attr_lm.par.attr0type = "color"
    attr_lm.par.attr0value0 = 0.22
    attr_lm.par.attr0value1 = 0.96
    attr_lm.par.attr0value2 = 1.0
    attr_lm.par.attr0value3 = 0.95

    xf_lm = lmp.create("transformPOP", "xform_lm")
    _set_pos(xf_lm, 560, 60)
    xf_lm.inputConnectors[0].connect(attr_lm)
    xf_lm.par.scale = 0.1
    xf_lm.par.tx.expr = "op('in_pose')['tx']"
    xf_lm.par.ty.expr = "op('in_pose')['ty']"
    xf_lm.par.tz.expr = "op('in_pose')['tz']"
    xf_lm.par.rx.expr = "op('in_pose')['rx']"
    xf_lm.par.ry.expr = "op('in_pose')['ry']"
    xf_lm.par.rz.expr = "op('in_pose')['rz']"

    null_lmp = lmp.create("nullPOP", "null_lm_pop")
    _set_pos(null_lmp, 740, 60)
    null_lmp.inputConnectors[0].connect(xf_lm)
    out_lmp = lmp.create("outPOP", "out_lm_pop")
    _set_pos(out_lmp, 920, 60)
    out_lmp.inputConnectors[0].connect(null_lmp)

    # =========================================================================
    # 5b. GNM_Particles_POP (baseCOMP) - Live Face-Emitted Particles + Vortex + Trails
    # =========================================================================
    prt = studio.create("baseCOMP", "GNM_Particles_POP")
    _set_pos(prt, 680, -140)
    prt.par.parentshortcut = "GnmParticles"

    in_p_pts = prt.create("inPOP", "in_points")
    _set_pos(in_p_pts, 0, 120)
    in_p_mesh = prt.create("inPOP", "in_mesh")
    _set_pos(in_p_mesh, 0, 0)
    in_p_pose = prt.create("inCHOP", "in_pose")
    _set_pos(in_p_pose, 0, -140)

    spr = prt.create("sprinklePOP", "sprinkle_mesh")
    _set_pos(spr, 180, 0)
    spr.inputConnectors[0].connect(in_p_mesh)
    spr.par.numpoints = 4096
    spr.par.createpointprim = True

    sw_emit = prt.create("switchPOP", "switch_emit")
    _set_pos(sw_emit, 360, 60)
    sw_emit.inputConnectors[0].connect(in_p_pts)
    sw_emit.inputConnectors[1].connect(spr)
    sw_emit.par.index.expr = "1 if parent.GnmStudio.par.Emitfrom == 'mesh' else 0"

    # Main GPU Particle Emitter bound to live GNM face vertices/surface
    part_op = prt.create("particlePOP", "particle_face")
    _set_pos(part_op, 560, 60)
    part_op.inputConnectors[0].connect(sw_emit)
    part_op.par.createpointprim = True
    part_op.par.maxparticles = 9000
    part_op.par.rndinputpts = True
    part_op.par.birthrate.expr = (
        "parent.GnmStudio.par.Particlerate * (1.0 + parent.GnmStudio.par.Exprburst * "
        "(float(op('in_pose')['jaw_drop']) + 0.5 * (float(op('in_pose')['lip_corner_puller_l']) + "
        "float(op('in_pose')['lip_corner_puller_r'])))) "
        "if (parent.GnmStudio.par.Enableparticles or parent.GnmStudio.par.Viewmode == 'particles') else 0.0"
    )
    part_op.par.life.expr = "parent.GnmStudio.par.Particlelife"
    part_op.par.lifevariance = 0.35
    part_op.par.damping = 0.04
    part_op.par.initdrag = 0.05
    part_op.par.attrs = "N Color"
    part_op.par.initvelocityx.expr = "parent.GnmStudio.par.Emitvel"
    part_op.par.initvelocityy.expr = "parent.GnmStudio.par.Emitvel"
    part_op.par.initvelocityz.expr = "parent.GnmStudio.par.Emitvel"
    part_op.par.map.sequence.numBlocks = 1
    part_op.par.map0op = "switch_emit"
    part_op.par.map0element = "N"
    part_op.par.map0parm = "initvelocity"
    part_op.par.map0combineop = "mult"

    # Radial + Spiral Vortex Force centered on tracked 3D head
    frad = prt.create("forceradialPOP", "force_vortex")
    _set_pos(frad, 760, 60)
    frad.inputConnectors[0].connect(part_op)
    frad.par.posx.expr = "float(op('in_pose')['tx'])"
    frad.par.posy.expr = "float(op('in_pose')['ty']) - 0.35"
    frad.par.posz.expr = "float(op('in_pose')['tz'])"
    frad.par.radial = True
    frad.par.radialstrength.expr = "parent.GnmStudio.par.Radialforce"
    frad.par.spiral = True
    frad.par.spiralrx = 16.0
    frad.par.spiralrz = 10.0
    frad.par.spiralstrength.expr = "parent.GnmStudio.par.Swirlforce * (1.0 + 0.65 * float(op('in_pose')['jaw_drop']))"
    frad.par.falloff = "scurve"
    frad.par.falloffradius = 3.8
    frad.par.globforcey.expr = "parent.GnmStudio.par.Updraft"
    frad.par.globforcemult = 1.0

    # Organic GPU Turbulence driving PartVel
    c_spd = prt.create("constantCHOP", "const_curl_spd")
    _set_pos(c_spd, 760, -140)
    c_spd.par.const0name = "rate"
    c_spd.par.const0value = 0.55
    spd_c = prt.create("speedCHOP", "speed_curl")
    _set_pos(spd_c, 960, -140)
    spd_c.inputConnectors[0].connect(c_spd)

    n_curl = prt.create("noisePOP", "noise_curl")
    _set_pos(n_curl, 960, 60)
    n_curl.inputConnectors[0].connect(frad)
    n_curl.par.amp.expr = "parent.GnmStudio.par.Curlamp"
    n_curl.par.period = 1.65
    n_curl.par.harmon = 2
    n_curl.par.t4d.expr = "op('speed_curl')[0]"
    n_curl.par.combineop = "add"
    n_curl.par.combineattrscope = "PartVel"
    n_curl.par.outputattrscope = "PartVel"

    # Feedback loop closure for particlePOP
    null_loop = prt.create("nullPOP", "null_part_loop")
    _set_pos(null_loop, 1160, 60)
    null_loop.inputConnectors[0].connect(n_curl)
    part_op.par.targetpop = "null_part_loop"

    # GPU Age/Velocity Gradient Coloring (ice-cyan -> electric cerulean -> violet-magenta)
    glsl_col = prt.create("glslPOP", "glsl_part_color")
    _set_pos(glsl_col, 1360, 60)
    glsl_col.inputConnectors[0].connect(null_loop)
    glsl_col.par.outputattrs = "Color"
    col_dat = op(glsl_col.par.computedat.eval())
    col_dat.par.language = "glsl"
    col_dat.text = """void main() {
    const uint id = TDIndex();
    if (id >= TDNumElements()) return;

    float age = TDIn_PartAge(0, id);
    float life = max(TDIn_PartLifeSpan(0, id), 0.01);
    float t = clamp(age / life, 0.0, 1.0);
    float spd = length(TDIn_PartVel(0, id));

    vec3 cBirth = vec3(0.42, 0.96, 1.00);   // Ice cyan on face skin
    vec3 cMid   = vec3(0.16, 0.54, 1.00);   // Electric cerulean
    vec3 cEnd   = vec3(0.68, 0.22, 0.98);   // Luminous violet-magenta

    vec3 rgb = (t < 0.45)
        ? mix(cBirth, cMid, t / 0.45)
        : mix(cMid, cEnd, (t - 0.45) / 0.55);

    rgb *= (0.85 + 0.45 * clamp(spd, 0.0, 1.5));
    float alpha = smoothstep(0.0, 0.08, t) * (1.0 - smoothstep(0.65, 1.0, t));
    Color[id] = vec4(rgb, alpha * 0.92);
}
"""

    # Output 1: Live GPU Particles
    null_parts = prt.create("nullPOP", "null_particles")
    _set_pos(null_parts, 1560, 140)
    null_parts.inputConnectors[0].connect(glsl_col)
    out_parts = prt.create("outPOP", "out_particles")
    _set_pos(out_parts, 1740, 140)
    out_parts.inputConnectors[0].connect(null_parts)

    # Output 2: Matched-ID GPU Particle Trails (trailPOP)
    trail_op = prt.create("trailPOP", "trail_face")
    _set_pos(trail_op, 1560, -20)
    trail_op.inputConnectors[0].connect(glsl_col)
    trail_op.par.active.expr = "parent.GnmStudio.par.Enableparticles or parent.GnmStudio.par.Viewmode == 'particles'"
    trail_op.par.alwayscook = True
    trail_op.par.length.expr = "parent.GnmStudio.par.Traillength"
    trail_op.par.surftype = "rows"
    trail_op.par.attrmatch = True
    trail_op.par.attrname = "PartId"
    trail_op.par.maxls = 9000

    null_trails = prt.create("nullPOP", "null_trails")
    _set_pos(null_trails, 1740, -20)
    null_trails.inputConnectors[0].connect(trail_op)
    out_trails = prt.create("outPOP", "out_trails")
    _set_pos(out_trails, 1920, -20)
    out_trails.inputConnectors[0].connect(null_trails)

    # Reset pulse handler for particles & trails
    pexec_prt = prt.create("parameterexecuteDAT", "parexec_reset_part")
    _set_pos(pexec_prt, 560, -140)
    pexec_prt.par.op = "../.."
    pexec_prt.par.pars = "Resetparticles"
    pexec_prt.par.builtin = False
    pexec_prt.par.onpulse = True
    pexec_prt.text = """def onPulse(par):
    if par.name == 'Resetparticles':
        p = parent.GnmParticles.op('particle_face')
        t = parent.GnmParticles.op('trail_face')
        if p:
            p.par.initializepulse.pulse()
            p.par.startpulse.pulse()
            p.par.play = True
        if t:
            t.par.reset = True
            run("args[0].par.reset = False", t, delayFrames=2)
    return
"""

    # =========================================================================
    # 5c. GNM_Mesh_FX_POP (baseCOMP) - 5 Live GPU Mesh Effects on GNM Face POP
    # =========================================================================
    mfx = studio.create("baseCOMP", "GNM_Mesh_FX_POP")
    _set_pos(mfx, 680, 60)
    mfx.par.parentshortcut = "GnmMeshFx"

    in_fx_mesh = mfx.create("inPOP", "in_mesh")
    _set_pos(in_fx_mesh, 0, 120)
    in_fx_pose = mfx.create("inCHOP", "in_pose")
    _set_pos(in_fx_pose, 0, -120)

    # Shared animation clock (speedCHOP — never absTime.seconds!)
    fx_spd_c = mfx.create("constantCHOP", "const_fx_spd")
    _set_pos(fx_spd_c, 0, -260)
    fx_spd_c.par.const0name = "rate"
    fx_spd_c.par.const0value.expr = "parent.GnmStudio.par.Fxspeed"
    fx_clock = mfx.create("speedCHOP", "speed_fx_time")
    _set_pos(fx_clock, 180, -260)
    fx_clock.inputConnectors[0].connect(fx_spd_c)

    # --- FX 1: Polygonal Shatter & Spin (facetPOP unique + glslPOP per-triangle shard) ---
    fac = mfx.create("facetPOP", "facet_shatter")
    _set_pos(fac, 220, 340)
    fac.inputConnectors[0].connect(in_fx_mesh)
    fac.par.operation = "unique"
    fac.par.computenormals = True
    fac.par.bypass.expr = "parent.GnmStudio.par.Meshfx != 'shatter'"

    g_shat = mfx.create("glslPOP", "glsl_shatter")
    _set_pos(g_shat, 420, 340)
    g_shat.inputConnectors[0].connect(fac)
    g_shat.par.outputattrs = "P N"
    g_shat.par.bypass.expr = "parent.GnmStudio.par.Meshfx != 'shatter'"
    g_shat.par.vec.sequence.numBlocks = 3
    g_shat.par.vec0name = "uAmount"; g_shat.par.vec0type = "float"
    g_shat.par.vec0valuex.expr = "parent.GnmStudio.par.Fxamount"
    g_shat.par.vec1name = "uTime"; g_shat.par.vec1type = "float"
    g_shat.par.vec1valuex.expr = "op('speed_fx_time')[0]"
    g_shat.par.vec2name = "uExpr"; g_shat.par.vec2type = "float"
    g_shat.par.vec2valuex.expr = "parent.GnmStudio.par.Fxexprreact * (float(op('in_pose')['jaw_drop']) + 0.5*(float(op('in_pose')['lip_corner_puller_l']) + float(op('in_pose')['lip_corner_puller_r'])))"
    shat_dat = op(g_shat.par.computedat.eval())
    shat_dat.par.language = "glsl"
    shat_dat.text = """vec3 rotAxisAngle(vec3 v, vec3 axis, float a) {
    float c = cos(a), s = sin(a);
    return v * c + cross(axis, v) * s + axis * dot(axis, v) * (1.0 - c);
}

void main() {
    const uint id = TDIndex();
    if (id >= TDNumElements()) return;

    uint triId = id / 3u;
    uint base = triId * 3u;
    if (base + 2u >= TDNumElements()) {
        P[id] = TDIn_P(0, id);
        N[id] = TDIn_N(0, id);
        return;
    }

    vec3 p0 = TDIn_P(0, base);
    vec3 p1 = TDIn_P(0, base + 1u);
    vec3 p2 = TDIn_P(0, base + 2u);
    vec3 triCenter = (p0 + p1 + p2) * (1.0 / 3.0);
    vec3 fN = cross(p1 - p0, p2 - p0);
    float fLen = length(fN);
    fN = (fLen > 1e-6) ? (fN / fLen) : vec3(0.0, 0.0, 1.0);

    // Deterministic per-triangle hash & traveling wave across the face
    float h1 = fract(sin(float(triId) * 12.9898 + 78.233) * 43758.5453);
    float h2 = fract(sin(float(triId) * 39.3468 + 11.135) * 24634.6345);
    float h3 = fract(sin(float(triId) * 73.1561 + 52.235) * 19283.4217);

    float wave = 0.5 + 0.5 * sin(triCenter.y * 2.6 - uTime * 2.4 + triCenter.x * 1.4 + h1 * 1.8);
    float burst = smoothstep(0.28, 0.98, wave) * (0.45 + 0.55 * h2);
    float amt = uAmount * (burst + 0.45 * uExpr * (0.4 + 0.6 * h1));

    // Explode shard along normal + spin around random axis + slight shrink
    vec3 spinAxis = normalize(vec3(h1 - 0.5, h2 - 0.5, h3 - 0.5) + vec3(0.001));
    vec3 pLocal = TDIn_P(0, id) - triCenter;
    float shrink = mix(1.0, 0.72, clamp(amt * 0.6, 0.0, 1.0));
    vec3 pRot = rotAxisAngle(pLocal * shrink, spinAxis, amt * 2.8 * (h3 > 0.5 ? 1.0 : -1.0));
    vec3 nRot = normalize(rotAxisAngle(TDIn_N(0, id), spinAxis, amt * 2.8 * (h3 > 0.5 ? 1.0 : -1.0)));

    vec3 drift = fN * (amt * 0.42) + vec3(0.0, amt * 0.14 * h2, 0.0);
    P[id] = triCenter + drift + pRot;
    N[id] = nRot;
}
"""

    # --- FX 2: Crystalline Spikes (glslPOP field -> extrudePOP taper -> normalPOP) ---
    attr_ext = mfx.create("attributePOP", "attr_ext_dist")
    _set_pos(attr_ext, 220, 180)
    attr_ext.inputConnectors[0].connect(in_fx_mesh)
    attr_ext.par.attr.sequence.numBlocks = 1
    attr_ext.par.attr0name = "custom"
    attr_ext.par.attr0customname = "extDist"
    attr_ext.par.attr0type = "float"
    attr_ext.par.attr0value0 = 0.0
    attr_ext.par.bypass.expr = "parent.GnmStudio.par.Meshfx != 'crystal'"

    g_crys = mfx.create("glslPOP", "glsl_crystal_field")
    _set_pos(g_crys, 420, 180)
    g_crys.inputConnectors[0].connect(attr_ext)
    g_crys.par.outputattrs = "extDist"
    g_crys.par.bypass.expr = "parent.GnmStudio.par.Meshfx != 'crystal'"
    g_crys.par.vec.sequence.numBlocks = 3
    g_crys.par.vec0name = "uAmount"; g_crys.par.vec0type = "float"
    g_crys.par.vec0valuex.expr = "parent.GnmStudio.par.Fxamount"
    g_crys.par.vec1name = "uTime"; g_crys.par.vec1type = "float"
    g_crys.par.vec1valuex.expr = "op('speed_fx_time')[0]"
    g_crys.par.vec2name = "uExpr"; g_crys.par.vec2type = "float"
    g_crys.par.vec2valuex.expr = "parent.GnmStudio.par.Fxexprreact * (float(op('in_pose')['jaw_drop']) + 0.5*(float(op('in_pose')['lip_corner_puller_l']) + float(op('in_pose')['lip_corner_puller_r'])))"
    crys_dat = op(g_crys.par.computedat.eval())
    crys_dat.par.language = "glsl"
    crys_dat.text = """void main() {
    const uint id = TDIndex();
    if (id >= TDNumElements()) return;

    vec3 p = TDIn_P(0, id);
    float h = fract(sin(float(id) * 19.193 + 7.13) * 43758.5453);
    float ridge = pow(0.5 + 0.5 * sin(p.y * 5.2 - uTime * 2.2 + cos(p.x * 4.5 + uTime)), 2.5);
    float spikes = (0.12 + 0.88 * ridge * (0.4 + 0.6 * h)) * (1.0 + 0.7 * uExpr);
    // Keep eyes cleaner while crown, cheekbones, jaw and temples erupt into crystals
    float faceClear = smoothstep(0.25, 0.85, length(vec2(p.x, p.y - 0.05)));
    extDist[id] = uAmount * 0.24 * spikes * (0.35 + 0.65 * faceClear);
}
"""

    ext_pop = mfx.create("extrudePOP", "extrude_crystal")
    _set_pos(ext_pop, 620, 180)
    ext_pop.inputConnectors[0].connect(g_crys)
    ext_pop.par.distance = 1.0
    ext_pop.par.taper = 0.78
    ext_pop.par.peredge = False
    ext_pop.par.map.sequence.numBlocks = 1
    ext_pop.par.map0op = "glsl_crystal_field"
    ext_pop.par.map0element = "extDist"
    ext_pop.par.map0parm = "distance"
    ext_pop.par.map0combineop = "mult"
    ext_pop.par.bypass.expr = "parent.GnmStudio.par.Meshfx != 'crystal'"

    norm_crys = mfx.create("normalPOP", "normal_crystal")
    _set_pos(norm_crys, 820, 180)
    norm_crys.inputConnectors[0].connect(ext_pop)
    norm_crys.par.nml = "alwayscompute"
    norm_crys.par.tang = "noaction"
    norm_crys.par.bypass.expr = "parent.GnmStudio.par.Meshfx != 'crystal'"

    # --- FX 3: Neural Plexus Web (sprinklePOP -> proximityPOP -> glslPOP color) ---
    spr_plx = mfx.create("sprinklePOP", "sprinkle_plexus")
    _set_pos(spr_plx, 220, 20)
    spr_plx.inputConnectors[0].connect(in_fx_mesh)
    spr_plx.par.numpoints = 1600
    spr_plx.par.createpointprim = True
    spr_plx.par.bypass.expr = "parent.GnmStudio.par.Meshfx != 'plexus'"

    prox = mfx.create("proximityPOP", "proximity_plexus")
    _set_pos(prox, 420, 20)
    prox.inputConnectors[0].connect(spr_plx)
    prox.par.maxdist.expr = "parent.GnmStudio.par.Plexusdist * (0.65 + 0.55 * parent.GnmStudio.par.Fxamount)"
    prox.par.mindist = 0.02
    prox.par.maxlinesperpoint = 6
    prox.par.duplines = "avoid"
    prox.par.output = "lines"
    prox.par.bypass.expr = "parent.GnmStudio.par.Meshfx != 'plexus'"

    g_plx = mfx.create("glslPOP", "glsl_plexus_color")
    _set_pos(g_plx, 620, 20)
    g_plx.inputConnectors[0].connect(prox)
    g_plx.par.outputattrs = "Color"
    g_plx.par.bypass.expr = "parent.GnmStudio.par.Meshfx != 'plexus'"
    g_plx.par.vec.sequence.numBlocks = 1
    g_plx.par.vec0name = "uTime"; g_plx.par.vec0type = "float"
    g_plx.par.vec0valuex.expr = "op('speed_fx_time')[0]"
    plx_dat = op(g_plx.par.computedat.eval())
    plx_dat.par.language = "glsl"
    plx_dat.text = """void main() {
    const uint id = TDIndex();
    if (id >= TDNumElements()) return;
    vec3 p = TDIn_P(0, id);
    float pulse = 0.5 + 0.5 * sin(p.y * 4.0 - uTime * 3.0 + p.x * 2.5);
    vec3 col = mix(vec3(0.18, 0.88, 1.0), vec3(0.75, 0.25, 1.0), pulse);
    Color[id] = vec4(col, 0.92);
}
"""

    # --- FX 4: Oriented 3D Prism Armor Mask (sprinklePOP + glslPOP vScale + boxPOP -> copyPOP) ---
    spr_vox = mfx.create("sprinklePOP", "sprinkle_voxels")
    _set_pos(spr_vox, 220, -140)
    spr_vox.inputConnectors[0].connect(in_fx_mesh)
    spr_vox.par.numpoints = 2200
    spr_vox.par.createpointprim = True
    spr_vox.par.bypass.expr = "parent.GnmStudio.par.Meshfx != 'voxels'"

    attr_vs = mfx.create("attributePOP", "attr_voxel_scale")
    _set_pos(attr_vs, 400, -140)
    attr_vs.inputConnectors[0].connect(spr_vox)
    attr_vs.par.attr.sequence.numBlocks = 1
    attr_vs.par.attr0name = "custom"
    attr_vs.par.attr0customname = "vScale"
    attr_vs.par.attr0type = "float"
    attr_vs.par.attr0numcomps = 3
    attr_vs.par.attr0value0 = 1.0
    attr_vs.par.attr0value1 = 1.0
    attr_vs.par.attr0value2 = 1.0
    attr_vs.par.bypass.expr = "parent.GnmStudio.par.Meshfx != 'voxels'"

    g_vox = mfx.create("glslPOP", "glsl_voxel_wave")
    _set_pos(g_vox, 580, -140)
    g_vox.inputConnectors[0].connect(attr_vs)
    g_vox.par.outputattrs = "vScale Color"
    g_vox.par.bypass.expr = "parent.GnmStudio.par.Meshfx != 'voxels'"
    g_vox.par.vec.sequence.numBlocks = 3
    g_vox.par.vec0name = "uAmount"; g_vox.par.vec0type = "float"
    g_vox.par.vec0valuex.expr = "parent.GnmStudio.par.Fxamount"
    g_vox.par.vec1name = "uTime"; g_vox.par.vec1type = "float"
    g_vox.par.vec1valuex.expr = "op('speed_fx_time')[0]"
    g_vox.par.vec2name = "uExpr"; g_vox.par.vec2type = "float"
    g_vox.par.vec2valuex.expr = "parent.GnmStudio.par.Fxexprreact * (float(op('in_pose')['jaw_drop']) + 0.5*(float(op('in_pose')['lip_corner_puller_l']) + float(op('in_pose')['lip_corner_puller_r'])))"
    vox_dat = op(g_vox.par.computedat.eval())
    vox_dat.par.language = "glsl"
    vox_dat.text = """void main() {
    const uint id = TDIndex();
    if (id >= TDNumElements()) return;
    vec3 p = TDIn_P(0, id);
    float wave = 0.5 + 0.5 * sin(p.y * 5.0 - uTime * 2.8 + length(p.xz) * 3.0);
    float zLen = 0.45 + uAmount * (1.85 * wave + 1.1 * uExpr);
    float xy = 0.65 + 0.55 * wave;
    vScale[id] = vec3(xy, xy, zLen);
    Color[id] = vec4(mix(0.05, 0.22, wave), 1.0, 1.0, wave);
}
"""

    box_src = mfx.create("boxPOP", "box_prism")
    _set_pos(box_src, 580, -280)
    box_src.par.sizex = 0.048
    box_src.par.sizey = 0.048
    box_src.par.sizez = 0.09
    box_src.par.depth = 1
    box_src.par.normal = "pointNormals"

    cp_vox = mfx.create("copyPOP", "copy_voxels")
    _set_pos(cp_vox, 780, -140)
    cp_vox.inputConnectors[0].connect(box_src)
    cp_vox.inputConnectors[1].connect(g_vox)
    cp_vox.par.dotemplatetranslate = True
    cp_vox.par.dotemplaterotateto = True
    cp_vox.par.vecattr = "N"
    cp_vox.par.instanceforward = "posz"
    cp_vox.par.dotemplatescale = True
    cp_vox.par.scaleattrib = "vScale"
    cp_vox.par.doattr = True
    cp_vox.par.templateattr.sequence.numBlocks = 1
    cp_vox.par.templateattr0op = "copy"
    cp_vox.par.templateattr0dest = "point"
    cp_vox.par.templateattr0names = "Color"
    cp_vox.par.bypass.expr = "parent.GnmStudio.par.Meshfx != 'voxels'"

    # --- FX 5: Liquid Twist & Mercury Wave (twistPOP + glslPOP + normalPOP) ---
    tw_pop = mfx.create("twistPOP", "twist_liquid")
    _set_pos(tw_pop, 220, -340)
    tw_pop.inputConnectors[0].connect(in_fx_mesh)
    tw_pop.par.op = "twist"
    tw_pop.par.paxis = "y"
    tw_pop.par.strength.expr = "parent.GnmStudio.par.Fxamount * 28.0 * math.sin(op('speed_fx_time')[0] * 1.1) * (1.0 + 0.5 * float(op('in_pose')['jaw_drop']))"
    tw_pop.par.bypass.expr = "parent.GnmStudio.par.Meshfx != 'liquid'"

    g_liq = mfx.create("glslPOP", "glsl_liquid_wave")
    _set_pos(g_liq, 420, -340)
    g_liq.inputConnectors[0].connect(tw_pop)
    g_liq.par.outputattrs = "P"
    g_liq.par.bypass.expr = "parent.GnmStudio.par.Meshfx != 'liquid'"
    g_liq.par.vec.sequence.numBlocks = 3
    g_liq.par.vec0name = "uAmount"; g_liq.par.vec0type = "float"
    g_liq.par.vec0valuex.expr = "parent.GnmStudio.par.Fxamount"
    g_liq.par.vec1name = "uTime"; g_liq.par.vec1type = "float"
    g_liq.par.vec1valuex.expr = "op('speed_fx_time')[0]"
    g_liq.par.vec2name = "uExpr"; g_liq.par.vec2type = "float"
    g_liq.par.vec2valuex.expr = "parent.GnmStudio.par.Fxexprreact * (float(op('in_pose')['jaw_drop']) + 0.5*(float(op('in_pose')['lip_corner_puller_l']) + float(op('in_pose')['lip_corner_puller_r'])))"
    liq_dat = op(g_liq.par.computedat.eval())
    liq_dat.par.language = "glsl"
    liq_dat.text = """void main() {
    const uint id = TDIndex();
    if (id >= TDNumElements()) return;
    vec3 p = TDIn_P(0, id);
    vec3 n = TDIn_N(0, id);
    float r = length(p.xy);
    float w1 = sin(p.y * 9.0 - uTime * 3.8 + sin(p.x * 4.5));
    float w2 = cos(r * 11.0 - uTime * 4.5) * 0.55;
    float disp = (w1 + w2) * 0.055 * uAmount * (1.0 + 0.75 * uExpr);
    P[id] = p + n * disp;
}
"""

    norm_liq = mfx.create("normalPOP", "normal_liquid")
    _set_pos(norm_liq, 620, -340)
    norm_liq.inputConnectors[0].connect(g_liq)
    norm_liq.par.nml = "alwayscompute"
    norm_liq.par.tang = "noaction"
    norm_liq.par.bypass.expr = "parent.GnmStudio.par.Meshfx != 'liquid'"

    # Switch between clean GNM mesh and the 5 live GPU POP Mesh FX
    sw_fx = mfx.create("switchPOP", "switch_mesh_fx")
    _set_pos(sw_fx, 1040, 20)
    sw_fx.inputConnectors[0].connect(in_fx_mesh)
    sw_fx.inputConnectors[1].connect(g_shat)
    sw_fx.inputConnectors[2].connect(norm_crys)
    sw_fx.inputConnectors[3].connect(g_plx)
    sw_fx.inputConnectors[4].connect(cp_vox)
    sw_fx.inputConnectors[5].connect(norm_liq)
    sw_fx.par.index.expr = "['none','shatter','crystal','plexus','voxels','liquid'].index(parent.GnmStudio.par.Meshfx.eval())"

    null_fx = mfx.create("nullPOP", "null_fx_mesh")
    _set_pos(null_fx, 1220, 20)
    null_fx.inputConnectors[0].connect(sw_fx)
    out_fx = mfx.create("outPOP", "out_fx_mesh")
    _set_pos(out_fx, 1400, 20)
    out_fx.inputConnectors[0].connect(null_fx)

    # =========================================================================
    # 6. Render_Stage (baseCOMP) - Cerulean GLSL, Chrome PBR, Hologram, Particles, Trails, HUD
    # =========================================================================
    stg = studio.create("baseCOMP", "Render_Stage")
    _set_pos(stg, 1020, 80)
    stg.par.parentshortcut = "RenderStage"

    in_r_mesh = stg.create("inPOP", "in_mesh")
    _set_pos(in_r_mesh, 0, 260)
    in_r_pts = stg.create("inPOP", "in_points")
    _set_pos(in_r_pts, 0, 140)
    in_r_wire = stg.create("inPOP", "in_wire")
    _set_pos(in_r_wire, 0, 20)
    in_r_lm = stg.create("inPOP", "in_lm_pop")
    _set_pos(in_r_lm, 0, -100)
    in_r_part = stg.create("inPOP", "in_particles")
    _set_pos(in_r_part, 0, -220)
    in_r_trails = stg.create("inPOP", "in_trails")
    _set_pos(in_r_trails, 0, -340)
    in_r_vid = stg.create("inTOP", "in_video")
    _set_pos(in_r_vid, 0, -460)
    in_r_pose = stg.create("inCHOP", "in_pose")
    _set_pos(in_r_pose, 0, -580)

    # Procedural Studio HDR Environment Map for Chrome PBR
    ramp_env = stg.create("rampTOP", "ramp_env")
    _set_pos(ramp_env, 200, -340)
    ramp_env.par.outputresolution = "custom"
    ramp_env.par.resolutionw = 512
    ramp_env.par.resolutionh = 256
    ramp_env.par.format = "rgba16float"
    ramp_env.par.type = "vertical"
    env_dat = op(ramp_env.par.dat.eval())
    env_dat.clear()
    env_dat.appendRow(["pos", "r", "g", "b", "a"])
    env_dat.appendRow([0.0, 0.04, 0.06, 0.11, 1.0])
    env_dat.appendRow([0.38, 0.12, 0.18, 0.30, 1.0])
    env_dat.appendRow([0.50, 1.4, 1.5, 1.7, 1.0])
    env_dat.appendRow([0.62, 0.15, 0.22, 0.35, 1.0])
    env_dat.appendRow([0.85, 2.2, 2.35, 2.6, 1.0])
    env_dat.appendRow([1.0, 0.35, 0.50, 0.75, 1.0])

    null_env = stg.create("nullTOP", "null_env")
    _set_pos(null_env, 380, -340)
    null_env.inputConnectors[0].connect(ramp_env)

    # Materials inside Render_Stage
    # 1) Cerulean GNM GLSL MAT (anatomical region shading + studio lighting + Fresnel)
    mat_cer = stg.create("glslMAT", "mat_cerulean")
    _set_pos(mat_cer, 220, 260)
    mat_cer.par.cullface = "neither"
    vdat = op(mat_cer.par.vdat.eval())
    pdat = op(mat_cer.par.pdat.eval())
    vdat.par.language = "glsl"
    pdat.par.language = "glsl"
    vdat.text = """out Vertex {
    vec3 worldPos;
    vec3 worldNorm;
    vec3 camPos;
    vec4 regionData;
    vec2 uv0;
} oVert;

void main() {
    vec3 pos = TDPos();
    vec4 worldSpacePos = TDDeform(pos);
    oVert.worldPos = worldSpacePos.xyz;
    oVert.worldNorm = normalize(TDDeformNorm(TDNormal()));
    oVert.camPos = uTDMats[TDCameraIndex()].camInverse[3].xyz;
    oVert.regionData = TDColor();
    oVert.uv0 = TDTexCoord(0).xy;
    gl_Position = TDWorldToProj(worldSpacePos);
}
"""
    pdat.text = """in Vertex {
    vec3 worldPos;
    vec3 worldNorm;
    vec3 camPos;
    vec4 regionData;
    vec2 uv0;
} iVert;

out vec4 fragColor;

void main() {
    vec3 N = normalize(iVert.worldNorm);
    if (!gl_FrontFacing) N = -N;
    vec3 V = normalize(iVert.camPos - iVert.worldPos);
    float region = iVert.regionData.r;
    float neckFade = iVert.regionData.g;
    float exterior = iVert.regionData.b;
    float jawOpen = iVert.regionData.a;

    // Anatomical palette matched to Cerulean.graphShader (with crisp sclera/iris/pupil!)
    vec3 col = vec3(0.18, 0.44, 0.86);
    float specPow = 36.0;
    float specAmt = 0.36;

    if (region < -0.1) {
        // Mouth interior cavity
        col = vec3(0.03, 0.015, 0.025) * (0.25 + 0.75 * jawOpen);
        specAmt = 0.04;
    } else if (region > 0.85) {
        // Teeth
        col = vec3(0.92, 0.93, 0.95) * (0.40 + 0.60 * jawOpen);
        specPow = 96.0;
        specAmt = 0.82;
    } else if (region > 0.75) {
        // Tongue
        col = vec3(0.72, 0.27, 0.39) * (0.35 + 0.65 * jawOpen);
        specPow = 42.0;
        specAmt = 0.35;
    } else if (region > 0.66) {
        // Gums
        col = vec3(0.55, 0.20, 0.30) * (0.35 + 0.65 * jawOpen);
        specAmt = 0.22;
    } else if (region > 0.35 && region < 0.65) {
        // Eyeball: exact iris/pupil UVs carried cleanly in Color.gb (never broken by POP attribute binding!)
        vec2 iris = vec2(iVert.regionData.g - 0.5, iVert.regionData.b - 0.2);
        float r = length(iris);
        vec3 irisCol = mix(vec3(0.055, 0.14, 0.20), vec3(0.22, 0.42, 0.56), smoothstep(0.016, 0.032, r));
        irisCol *= 0.50 + 0.50 * (1.0 - smoothstep(0.031, 0.040, r));
        irisCol = mix(vec3(0.015, 0.028, 0.052), irisCol, smoothstep(0.012, 0.017, r));
        col = mix(irisCol, vec3(0.84, 0.88, 0.92), smoothstep(0.031, 0.035, r));
        col += vec3(0.90, 0.95, 1.0) * (1.0 - smoothstep(0.002, 0.008, length(iris - vec2(0.010, 0.010))));
        neckFade = 1.0;
        specPow = 128.0;
        specAmt = 0.85;
    } else if (region < 0.025) {
        // Lips
        col = vec3(0.24, 0.52, 0.92);
        specPow = 54.0;
        specAmt = 0.46;
    } else if (region > 0.14) {
        // Scalp region subtle tint
        col = mix(vec3(0.18, 0.44, 0.86), vec3(0.10, 0.25, 0.58), clamp((region - 0.14) * 9.0, 0.0, 1.0));
    }

    // 3-point studio lighting + Fresnel rim
    vec3 L1 = normalize(vec3(0.55, 0.65, 0.80));
    vec3 L2 = normalize(vec3(-0.70, 0.25, 0.40));
    vec3 L3 = normalize(vec3(0.0, 0.45, -0.90));

    float d1 = max(dot(N, L1), 0.0);
    float d2 = max(dot(N, L2), 0.0);
    float d3 = max(dot(N, L3), 0.0);

    vec3 H1 = normalize(L1 + V);
    float s1 = pow(max(dot(N, H1), 0.0), specPow) * specAmt;
    float fres = pow(1.0 - max(dot(N, V), 0.0), 3.0);

    vec3 lit = col * (0.18 + 0.78 * d1 + 0.26 * d2)
             + vec3(0.85, 0.93, 1.0) * s1
             + vec3(0.28, 0.78, 1.0) * (fres * 0.52 + d3 * 0.22);

    lit *= (0.45 + 0.55 * neckFade);
    fragColor = TDOutputSwizzle(vec4(lit, 1.0));
}
"""

    # 2) Reflective Chrome PBR MAT
    mat_chr = stg.create("pbrMAT", "mat_chrome")
    _set_pos(mat_chr, 220, 140)
    mat_chr.par.cullface = "neither"
    mat_chr.par.applypointcolor = False
    mat_chr.par.basecolorr = 0.92
    mat_chr.par.basecolorg = 0.95
    mat_chr.par.basecolorb = 1.0
    mat_chr.par.metallic = 1.0
    mat_chr.par.roughness = 0.06

    # 3) Point Cloud Sprite MAT (17k GNM POP points)
    mat_pts = stg.create("pointspriteMAT", "mat_points")
    _set_pos(mat_pts, 220, 20)
    mat_pts.par.colorr = 0.28
    mat_pts.par.colorg = 0.78
    mat_pts.par.colorb = 1.0
    mat_pts.par.pointsize.expr = "parent.GnmStudio.par.Pointscale"

    # 4) Topological Wireframe / Neural Plexus Line MAT
    mat_wire = stg.create("lineMAT", "mat_wire")
    _set_pos(mat_wire, 220, -100)
    mat_wire.par.widthnear = 1.45
    mat_wire.par.widthfar = 0.55
    mat_wire.par.linenearcolorr = 0.95
    mat_wire.par.linenearcolorg = 0.98
    mat_wire.par.linenearcolorb = 1.0
    mat_wire.par.pointcoloratt = "Color"
    mat_wire.par.drawpoints = False
    mat_wire.par.blending = True
    mat_wire.par.srcblend = "sa"
    mat_wire.par.destblend = "one"
    mat_wire.par.depthwriting = False

    # 4a-dome) Fulldome / Fish-Eye compatible Phong Wireframe MAT (Line MAT is incompatible with Fish-Eye / Dual Paraboloid!)
    mat_wire_dome = stg.create("phongMAT", "mat_wire_dome")
    _set_pos(mat_wire_dome, 340, -100)
    mat_wire_dome.par.applypointcolor = True
    mat_wire_dome.par.ambdiff = True
    mat_wire_dome.par.diffr = 0.85
    mat_wire_dome.par.diffg = 0.85
    mat_wire_dome.par.diffb = 0.85
    mat_wire_dome.par.blending = True
    mat_wire_dome.par.srcblend = "sa"
    mat_wire_dome.par.destblend = "one"
    mat_wire_dome.par.depthwriting = False

    # 4b) Iridescent Hologram / Thin-Film GLSL MAT (amazing for Shatter, Crystal, Voxels, Liquid!)
    mat_holo = stg.create("glslMAT", "mat_hologram")
    _set_pos(mat_holo, 220, 380)
    mat_holo.par.cullface = "neither"
    hvdat = op(mat_holo.par.vdat.eval())
    hpdat = op(mat_holo.par.pdat.eval())
    hvdat.par.language = "glsl"
    hpdat.par.language = "glsl"
    hvdat.text = """out Vertex {
    vec3 worldPos;
    vec3 worldNorm;
    vec3 camPos;
} oVert;

void main() {
    vec3 pos = TDPos();
    vec4 worldSpacePos = TDDeform(pos);
    oVert.worldPos = worldSpacePos.xyz;
    oVert.worldNorm = normalize(TDDeformNorm(TDNormal()));
    oVert.camPos = uTDMats[TDCameraIndex()].camInverse[3].xyz;
    gl_Position = TDWorldToProj(worldSpacePos);
}
"""
    hpdat.text = """in Vertex {
    vec3 worldPos;
    vec3 worldNorm;
    vec3 camPos;
} iVert;

out vec4 fragColor;

vec3 spectrum(float t) {
    // Iridescent thin-film palette: electric cyan -> cobalt -> violet -> magenta -> ice gold
    vec3 a = vec3(0.45, 0.52, 0.65);
    vec3 b = vec3(0.45, 0.44, 0.42);
    vec3 c = vec3(1.0, 1.0, 1.0);
    vec3 d = vec3(0.55, 0.72, 0.92);
    return clamp(a + b * cos(6.28318 * (c * t + d)), 0.0, 1.0);
}

void main() {
    vec3 N = normalize(iVert.worldNorm);
    if (!gl_FrontFacing) N = -N;
    vec3 V = normalize(iVert.camPos - iVert.worldPos);
    float ndv = clamp(dot(N, V), 0.0, 1.0);
    float fres = pow(1.0 - ndv, 2.2);

    vec3 L1 = normalize(vec3(0.6, 0.7, 0.75));
    vec3 L2 = normalize(vec3(-0.7, 0.3, 0.4));
    vec3 H1 = normalize(L1 + V);

    float diff = max(dot(N, L1), 0.0) * 0.75 + max(dot(N, L2), 0.0) * 0.35;
    float spec = pow(max(dot(N, H1), 0.0), 72.0);

    float phase = (1.0 - ndv) * 1.15 + iVert.worldPos.y * 0.22 + N.x * 0.18;
    vec3 irid = spectrum(phase);
    float scan = 0.90 + 0.10 * sin(iVert.worldPos.y * 42.0);

    vec3 col = (irid * (0.22 + diff * 0.85) + vec3(0.92, 0.96, 1.0) * spec * 1.15 + irid * fres * 0.95) * scan;
    fragColor = TDOutputSwizzle(vec4(col, 1.0));
}
"""

    # 5) 729 Landmarks Point Sprite MAT
    mat_lm = stg.create("pointspriteMAT", "mat_landmarks")
    _set_pos(mat_lm, 220, -220)
    mat_lm.par.colorr = 0.20
    mat_lm.par.colorg = 1.0
    mat_lm.par.colorb = 0.88
    mat_lm.par.pointsize.expr = "parent.GnmStudio.par.Pointscale * 1.65"

    # 6) Face Particle Sprites MAT (additive glowing POP particles)
    mat_part = stg.create("pointspriteMAT", "mat_part_sprites")
    _set_pos(mat_part, 220, -440)
    mat_part.par.colorr = 1.0
    mat_part.par.colorg = 1.0
    mat_part.par.colorb = 1.0
    mat_part.par.pointsize.expr = "parent.GnmStudio.par.Pointscale * 0.9"
    mat_part.par.blending = True
    mat_part.par.srcblend = "sa"
    mat_part.par.destblend = "one"
    mat_part.par.depthwriting = False

    # 7) Particle Trails Line MAT (additive glowing POP trails with per-point age Color)
    mat_tr = stg.create("lineMAT", "mat_trails")
    _set_pos(mat_tr, 220, -560)
    mat_tr.par.widthnear.expr = "parent.GnmStudio.par.Trailwidth"
    mat_tr.par.widthfar = 0.35
    mat_tr.par.linenearcolorr = 1.0
    mat_tr.par.linenearcolorg = 1.0
    mat_tr.par.linenearcolorb = 1.0
    mat_tr.par.linenearalpha = 0.78
    mat_tr.par.pointcoloratt = "Color"
    mat_tr.par.drawpoints = False
    mat_tr.par.blending = True
    mat_tr.par.srcblend = "sa"
    mat_tr.par.destblend = "one"
    mat_tr.par.depthwriting = False

    # 7-dome) Fulldome / Fish-Eye compatible Phong Trails MAT
    mat_tr_dome = stg.create("phongMAT", "mat_trails_dome")
    _set_pos(mat_tr_dome, 340, -560)
    mat_tr_dome.par.applypointcolor = True
    mat_tr_dome.par.ambdiff = True
    mat_tr_dome.par.diffr = 0.85
    mat_tr_dome.par.diffg = 0.85
    mat_tr_dome.par.diffb = 0.85
    mat_tr_dome.par.blending = True
    mat_tr_dome.par.srcblend = "sa"
    mat_tr_dome.par.destblend = "one"
    mat_tr_dome.par.depthwriting = False

    # Geometry COMP 1: GNM Head POP
    geo_head = stg.create("geometryCOMP", "geo_head")
    _set_pos(geo_head, 480, 200)
    _clear_children(geo_head)  # Delete default torus!

    g_in_m = geo_head.create("inPOP", "in_mesh")
    _set_pos(g_in_m, 0, 120)
    g_in_p = geo_head.create("inPOP", "in_points")
    _set_pos(g_in_p, 0, 0)
    g_in_w = geo_head.create("inPOP", "in_wire")
    _set_pos(g_in_w, 0, -120)

    g_sw = geo_head.create("switchPOP", "switch_geo")
    _set_pos(g_sw, 220, 0)
    g_sw.inputConnectors[0].connect(g_in_m)
    g_sw.inputConnectors[1].connect(g_in_p)
    g_sw.inputConnectors[2].connect(g_in_w)
    g_sw.par.index.expr = "1 if parent.GnmStudio.par.Viewmode == 'pointcloud' else (2 if parent.GnmStudio.par.Viewmode == 'wireframe' else 0)"

    g_null = geo_head.create("nullPOP", "null_render")
    _set_pos(g_null, 420, 0)
    g_null.inputConnectors[0].connect(g_sw)
    g_null.display = True
    g_null.render = True

    geo_head.inputConnectors[0].connect(in_r_mesh)
    geo_head.inputConnectors[1].connect(in_r_pts)
    geo_head.inputConnectors[2].connect(in_r_wire)
    geo_head.par.render.expr = "parent.GnmStudio.par.Viewmode not in ('landmarks', 'particles') or parent.GnmStudio.par.Meshfx != 'none'"
    geo_head.par.material.expr = (
        "'mat_points' if parent.GnmStudio.par.Viewmode == 'pointcloud' else "
        "(('mat_wire_dome' if (op('render_main').par.rendermode.eval() in ('fisheye180', 'dualparaboloid', 'cubemap', 'cubemapods') or parent.GnmStudio.par.Rendermode.eval() != 'render2d') else 'mat_wire') "
        "if (parent.GnmStudio.par.Meshfx == 'plexus' or parent.GnmStudio.par.Fxshader == 'wireframe' or parent.GnmStudio.par.Viewmode == 'wireframe') else "
        "('mat_hologram' if (parent.GnmStudio.par.Fxshader == 'hologram' or (parent.GnmStudio.par.Fxshader == 'auto' and parent.GnmStudio.par.Meshfx in ('shatter', 'crystal', 'voxels'))) else "
        "('mat_chrome' if (parent.GnmStudio.par.Fxshader == 'chrome' or (parent.GnmStudio.par.Fxshader == 'auto' and (parent.GnmStudio.par.Meshfx == 'liquid' or parent.GnmStudio.par.Viewmode == 'chrome'))) else 'mat_cerulean')))"
    )

    # Geometry COMP 2: 729 GLR Landmarks POP
    geo_lm = stg.create("geometryCOMP", "geo_landmarks")
    _set_pos(geo_lm, 480, 20)
    _clear_children(geo_lm)  # Delete default torus!

    lm_in = geo_lm.create("inPOP", "in_lm")
    _set_pos(lm_in, 0, 0)
    lm_null = geo_lm.create("nullPOP", "null_lm_render")
    _set_pos(lm_null, 200, 0)
    lm_null.inputConnectors[0].connect(lm_in)
    lm_null.display = True
    lm_null.render = True

    geo_lm.inputConnectors[0].connect(in_r_lm)
    geo_lm.par.material = "mat_landmarks"
    geo_lm.par.render.expr = "parent.GnmStudio.par.Showlandmarks or parent.GnmStudio.par.Viewmode == 'landmarks'"

    # Geometry COMP 3: Live Face-Emitted Particles POP
    geo_part = stg.create("geometryCOMP", "geo_particles")
    _set_pos(geo_part, 480, -440)
    _clear_children(geo_part)  # Delete default torus!

    p_in = geo_part.create("inPOP", "in_part")
    _set_pos(p_in, 0, 0)
    p_null = geo_part.create("nullPOP", "null_part_render")
    _set_pos(p_null, 200, 0)
    p_null.inputConnectors[0].connect(p_in)
    p_null.display = True
    p_null.render = True

    geo_part.inputConnectors[0].connect(in_r_part)
    geo_part.par.material = "mat_part_sprites"
    geo_part.par.render.expr = "parent.GnmStudio.par.Enableparticles or parent.GnmStudio.par.Viewmode == 'particles'"

    # Geometry COMP 4: Swirling Particle Trails POP
    geo_tr = stg.create("geometryCOMP", "geo_trails")
    _set_pos(geo_tr, 480, -560)
    _clear_children(geo_tr)  # Delete default torus!

    t_in = geo_tr.create("inPOP", "in_trails")
    _set_pos(t_in, 0, 0)
    t_null = geo_tr.create("nullPOP", "null_trails_render")
    _set_pos(t_null, 200, 0)
    t_null.inputConnectors[0].connect(t_in)
    t_null.display = True
    t_null.render = True

    geo_tr.inputConnectors[0].connect(in_r_trails)
    geo_tr.par.material.expr = "'mat_trails_dome' if (op('render_main').par.rendermode.eval() in ('fisheye180', 'dualparaboloid', 'cubemap', 'cubemapods') or parent.GnmStudio.par.Rendermode.eval() != 'render2d') else 'mat_trails'"
    geo_tr.par.render.expr = "parent.GnmStudio.par.Enableparticles or parent.GnmStudio.par.Viewmode == 'particles'"

    # Camera 1: fixed studio bust camera
    cam = stg.create("cameraCOMP", "cam_main")
    _set_pos(cam, 480, -140)
    cam.par.tx = 0.0
    cam.par.ty = -0.55
    cam.par.tz = 5.95

    # Camera 2: exact pinhole RGB-matched overlay camera (sits at origin looking -Z, matches solvePnP FOV 1:1!)
    cam_ov = stg.create("cameraCOMP", "cam_overlay")
    _set_pos(cam_ov, 480, -260)
    cam_ov.par.tx = 0.0
    cam_ov.par.ty = 0.0
    cam_ov.par.tz = 0.0
    cam_ov.par.rx = 0.0
    cam_ov.par.ry = 0.0
    cam_ov.par.rz = 0.0
    cam_ov.par.near = 0.2
    cam_ov.par.far = 100.0
    cam_ov.par.viewanglemethod = "horzfov"
    cam_ov.par.fov.expr = "float(op('in_pose')['hfov']) if float(op('in_pose')['hfov']) > 10.0 else 53.130102"

    l_key = stg.create("lightCOMP", "light_key")
    _set_pos(l_key, 660, -140)
    l_key.par.tx = 4.0
    l_key.par.ty = 4.5
    l_key.par.tz = 5.5
    l_key.par.dimmer = 1.4

    l_rim = stg.create("lightCOMP", "light_rim")
    _set_pos(l_rim, 660, -260)
    l_rim.par.tx = -4.5
    l_rim.par.ty = 2.0
    l_rim.par.tz = -3.0
    l_rim.par.cr = 0.35
    l_rim.par.cg = 0.80
    l_rim.par.cb = 1.0
    l_rim.par.dimmer = 1.2

    env_l = stg.create("environmentlightCOMP", "env_studio")
    _set_pos(env_l, 560, -340)
    env_l.par.envlightmap = "null_env"
    env_l.par.dimmer = 1.5

    # Render TOP (auto-selects exact pinhole cam_overlay in overlay/free mode!)
    ren = stg.create("renderTOP", "render_main")
    _set_pos(ren, 820, 120)
    ren.par.camera.expr = "'cam_overlay' if (parent.GnmStudio.par.Viewmode == 'overlay' or parent.GnmStudio.par.Posemode == 'free') else 'cam_main'"
    ren.par.rendermode.expr = "parent.GnmStudio.par.Rendermode.eval()"
    ren.par.geometry = "geo_head geo_landmarks geo_particles geo_trails"
    ren.par.lights = "light_key light_rim env_studio"
    ren.par.resolutionw = 1280
    ren.par.resolutionh = 720
    ren.par.format = "rgba16float"
    ren.par.antialias = "4x"
    ren.par.bgcolora = 0.0

    # Studio Background (dark circular vignette or live webcam in overlay mode)
    bg_ramp = stg.create("rampTOP", "bg_studio")
    _set_pos(bg_ramp, 660, -20)
    bg_ramp.par.outputresolution = "custom"
    bg_ramp.par.resolutionw = 1280
    bg_ramp.par.resolutionh = 720
    bg_ramp.par.type = "circular"
    bg_dat = op(bg_ramp.par.dat.eval())
    bg_dat.clear()
    bg_dat.appendRow(["pos", "r", "g", "b", "a"])
    bg_dat.appendRow([0.0, 0.045, 0.065, 0.11, 1.0])
    bg_dat.appendRow([1.0, 0.012, 0.016, 0.028, 1.0])

    fit_bg_vid = stg.create("fitTOP", "fit_bg_vid")
    _set_pos(fit_bg_vid, 660, -220)
    fit_bg_vid.inputConnectors[0].connect(in_r_vid)
    fit_bg_vid.par.outputresolution = "custom"
    fit_bg_vid.par.resolutionw = 1280
    fit_bg_vid.par.resolutionh = 720
    # Match VideoIn/fit_master EXACTLY ('fitbest') so RGB pixels & 3D projection never diverge on non-16:9 inputs!
    fit_bg_vid.par.fit = "fitbest"

    flip_vid = stg.create("flipTOP", "flip_bg_vid")
    _set_pos(flip_vid, 740, -220)
    flip_vid.inputConnectors[0].connect(fit_bg_vid)
    flip_vid.par.flipx.expr = "parent.GnmStudio.par.Mirror"

    sw_bg = stg.create("switchTOP", "switch_bg")
    _set_pos(sw_bg, 820, -60)
    sw_bg.inputConnectors[0].connect(bg_ramp)
    sw_bg.inputConnectors[1].connect(flip_vid)
    sw_bg.par.index.expr = "1 if parent.GnmStudio.par.Viewmode == 'overlay' else 0"

    lvl_ov = stg.create("levelTOP", "level_overlay_alpha")
    _set_pos(lvl_ov, 920, 120)
    lvl_ov.inputConnectors[0].connect(ren)
    lvl_ov.par.opacity.expr = "parent.GnmStudio.par.Overlayblend if parent.GnmStudio.par.Viewmode == 'overlay' else 1.0"

    comp_bg = stg.create("compositeTOP", "comp_over_bg")
    _set_pos(comp_bg, 1040, 80)
    comp_bg.inputConnectors[0].connect(lvl_ov)
    comp_bg.inputConnectors[1].connect(sw_bg)
    comp_bg.par.operand = "over"

    # Telemetry HUD
    hud = stg.create("textTOP", "hud_telemetry")
    _set_pos(hud, 1020, -100)
    hud.par.resolutionw = 1280
    hud.par.resolutionh = 720
    hud.par.fontsizex = 11
    hud.par.fontsizey = 11
    hud.par.alignx = "left"
    hud.par.aligny = "top"
    hud.par.positionx = 18
    hud.par.positiony = -14
    hud.par.fontcolorr = 0.78
    hud.par.fontcolorg = 0.94
    hud.par.fontcolorb = 1.0
    hud.par.fontcolora.expr = "1.0 if parent.GnmStudio.par.Showhud else 0.0"
    hud.par.bgalpha = 0.0
    hud.par.text.expr = (
        "f\"GNM v4 POPs (17k pts / 93 morphs / 68 expr)   |   "
        "FX: {parent.GnmStudio.par.Meshfx.eval().upper()}   |   "
        "View: {parent.GnmStudio.par.Viewmode.eval().upper()}   |   "
        "GLR 729: {'LOCKED' if float(op('in_pose')['tracking']) > 0.5 else 'MANUAL/IDLE'} "
        "({int(float(op('in_pose')['valid_pts']))}/729, err {float(op('in_pose')['reproj_px']):.1f}px, "
        "{float(op('in_pose')['inference_ms']):.1f}+{float(op('in_pose')['solver_ms']):.1f}ms, {parent.GnmStudio.par.Syncmode.eval().upper()})\""
    )

    comp_hud = stg.create("compositeTOP", "comp_hud")
    _set_pos(comp_hud, 1220, 80)
    comp_hud.inputConnectors[0].connect(hud)
    comp_hud.inputConnectors[1].connect(comp_bg)
    comp_hud.par.operand = "over"

    # Bottom-right Webcam PiP monitor (mirrored to match 3D GNM head)
    pip_xf = stg.create("transformTOP", "pip_transform")
    _set_pos(pip_xf, 1020, -260)
    pip_xf.inputConnectors[0].connect(flip_vid)
    pip_xf.par.sx = 0.20
    pip_xf.par.sy = 0.20
    pip_xf.par.tx = 0.38
    pip_xf.par.ty = -0.37
    pip_xf.par.extend = "zero"

    comp_pip = stg.create("compositeTOP", "comp_pip")
    _set_pos(comp_pip, 1340, 80)
    comp_pip.inputConnectors[0].connect(pip_xf)
    comp_pip.inputConnectors[1].connect(comp_hud)
    comp_pip.par.operand = "over"

    sw_pip = stg.create("switchTOP", "switch_pip")
    _set_pos(sw_pip, 1460, 80)
    sw_pip.inputConnectors[0].connect(comp_hud)
    sw_pip.inputConnectors[1].connect(comp_pip)
    sw_pip.par.index.expr = "1 if (parent.GnmStudio.par.Showpip and parent.GnmStudio.par.Viewmode != 'overlay') else 0"

    null_final = stg.create("nullTOP", "null_final")
    _set_pos(null_final, 1600, 80)
    null_final.inputConnectors[0].connect(sw_pip)
    out_final = stg.create("outTOP", "out_final")
    _set_pos(out_final, 1780, 80)
    out_final.inputConnectors[0].connect(null_final)

    # =========================================================================
    # Wire top-level sub-COMPs inside /project1/GNM_POP_Studio by exact port name
    # =========================================================================
    def _wire_port(src_comp, out_name, dst_comp, in_name):
        out_c = next(c for c in src_comp.outputConnectors if c.outOP.name == out_name)
        in_c = next(c for c in dst_comp.inputConnectors if c.inOP.name == in_name)
        in_c.connect(out_c)

    _wire_port(vid, "out_video", trk, "in_video")

    _wire_port(assets, "out_morphs", defm, "in_morphs")
    _wire_port(assets, "out_meta", defm, "in_meta")
    _wire_port(trk, "out_weights", defm, "in_weights")
    _wire_port(trk, "out_pose", defm, "in_pose")

    _wire_port(trk, "out_lm729", lmp, "in_lm729")
    _wire_port(trk, "out_pose", lmp, "in_pose")

    _wire_port(defm, "out_points", prt, "in_points")
    _wire_port(defm, "out_mesh", prt, "in_mesh")
    _wire_port(trk, "out_pose", prt, "in_pose")

    _wire_port(defm, "out_mesh", mfx, "in_mesh")
    _wire_port(trk, "out_pose", mfx, "in_pose")

    _wire_port(mfx, "out_fx_mesh", stg, "in_mesh")
    _wire_port(defm, "out_points", stg, "in_points")
    _wire_port(defm, "out_wire", stg, "in_wire")
    _wire_port(lmp, "out_lm_pop", stg, "in_lm_pop")
    _wire_port(prt, "out_particles", stg, "in_particles")
    _wire_port(prt, "out_trails", stg, "in_trails")
    _wire_port(vid, "out_video_hd", stg, "in_video")
    _wire_port(trk, "out_pose", stg, "in_pose")

    # Final studio output null + out
    null_out = studio.create("nullTOP", "null_output")
    _set_pos(null_out, 1260, 80)
    null_out.inputConnectors[0].connect(stg.outputConnectors[0])
    out_studio = studio.create("outTOP", "out_studio")
    _set_pos(out_studio, 1440, 80)
    out_studio.inputConnectors[0].connect(null_out)

    # Preview nullTOP at /project1 level so it's immediately visible in /project1
    prev = root.op("null_gnm_preview")
    if prev is not None:
        prev.destroy()
    prev = root.create("nullTOP", "null_gnm_preview")
    _set_pos(prev, 460, -50)
    prev.inputConnectors[0].connect(studio.outputConnectors[0])
    prev.viewer = True

    # Initialize tracker and start GPU particle simulation!
    trk.StepFrame()
    part_op.par.initializepulse.pulse()
    part_op.par.startpulse.pulse()
    part_op.par.play = True
    print("BUILT /project1/GNM_POP_Studio with GNM_Particles_POP successfully!")


build_gnm_pop_studio()
