# GNM v4 OpenXR + GLR 729 Landmarks — TouchDesigner 2025 Native POPs

![GNM v4 OpenXR running natively on GPU POPs in TouchDesigner 2025: Cerulean + 729 Landmarks, Polygonal Shatter Hologram, and Neural Plexus Web](docs/td_preview.png)

Real-time **Google GNM v4 OpenXR** parametric 3D head tracking, GPU morph deformation, face-emitted particles, and sculptural mesh FX running **100% natively inside TouchDesigner 2025+** using **POPs (GPU Point Operators)** and **ONNX Runtime DirectML** — no external servers, no OSC/Spout bridges, no SnapML or NVIDIA AR SDK required.

Adapted from [boona13/GNM-Lens-Studio](https://github.com/boona13/GNM-Lens-Studio) to take full advantage of TouchDesigner 2025's GPU POP compute architecture. The original Lens Studio project (`GNM Adaptive.esproj`, `Assets/`, `Conversion/`) remains intact in this repository.

---

## Highlights

- **100% In-Process 60 FPS GPU Pipeline:** Runs `Assets/GLR.onnx` (**Google GLR Head Small v4**, 729 facial landmarks) via `onnxruntime-directml` with **frame-locked `0-lag` sync mode** (`~2.8 ms` DirectML inference + `~3.4–6.2 ms` solver on RTX 4090) or **async 60 FPS worker mode** with a vectorized One-Euro Filter — zero CUDA DLL conflicts.
- **Zero-SDK Face Acquisition:** Uses OpenCV's lightweight **YuNet ONNX** (`230 KB`) to acquire full-frame faces at any distance on frame 1, then hands off to a smooth self-tracking crop driven directly by the 729 GLR landmarks.
- **Joint 6-DoF + 24 Identity + All 68 OpenXR Expressions Solver:** Single float32 BLAS Gauss-Newton solver simultaneously optimizes **24 GNM PCA identity modes**, **all 68 OpenXR facial, gaze & tongue expressions** (jaw drop/sideways/thrust, smile/frown, brows, eyelid blink/squint/open, lip pucker/funnel/suck/pressor/tightener, cheek puff/suck, chin raiser, dimpler, nose wrinkler, gaze eyelid follow, plus **5-axis tongue tracking**: `tongue_out/left/right/up/down`), and **exact 6-DoF camera-space pose `(dt, dr)`** with `rig.js.txt` role weights, Huber robust loss, geometric eyelid aperture refinement, and residual `closeSeam()` lip sealing.
- **Sub-Pixel RGB ↔ 3D Overlay (`cam_overlay`):** Uses exact pinhole projection (`viewanglemethod = 'horzfov'`, `hfov = 2 * atan(w / (2 * focal))`) and a single unified `fit_master` (`1280×720`, `fitbest`) shared by both tracking and RGB overlay — eliminating aspect-ratio cropping mismatches and temporal drift (**`0.93–1.32 px`** median error across all 729 landmarks).
- **GPU POP Morph Bank (`glslPOP`) + Crisp Cerulean Iris/Pupil Shader:** All **93 float32 morph targets** across `17,051` vertices / `33,836` triangles are evaluated inside a single `glslPOP` compute shader + `normalPOP`, rendered with procedural sclera, slate-blue iris, pupil, catchlight, teeth, gums, and tongue.
- **Realistic 14,400-Strand GPU POP Hair with RTX Raytraced Real-Mesh Collision (`GNM_Hair_POP`):** `14,400` strands × `12` segments (`172,800` GPU vertices) attached via barycentric scalp coordinates, simulated with an 8-pass `feedbackPOP` + `glslPOP` Verlet & Red-Black constraint solver + `linesmoothPOP` spline smoothing, **native TD 2025 hardware raytraced collision (`colpop` / `rayQueryEXT`) directly against the live 33,836-triangle GNM head mesh** (`~0.87 ms` GPU), Kajiya-Kay dual-lobe anisotropic hair shading, 8x MSAA Alpha-to-Coverage depth occlusion, 5 style presets, and 6 color palettes.
- **Fixed-Camera Studio Bust Kinematics:** By default (`Fixed Bust — Anchored Shoulders`), shoulders and torso remain rock-solid in front of a fixed studio camera while the head rotates anatomically around the GNM neck joint (`headW = 1.0 - neck_weight`) with optical-ray pitch/yaw compensation and one-click neutral pose calibration.
- **Live Face-Emitted POP Particles & Trails (`GNM_Particles_POP`):** `particlePOP` + `forceradialPOP` + `noisePOP` + `trailPOP` (`PartId`-matched continuous line strips) launched along live face normals `N` and dynamically amplified by jaw opening & smiles.
- **5 Sculptural GPU POP Mesh FX (`GNM_Mesh_FX_POP`):** Polygonal Shatter (`facetPOP`), Crystalline Spikes (`extrudePOP`), Neural Plexus Web (`proximityPOP`), 3D Prism Armor Mask (`copyPOP`), and Liquid Twist & Wave (`twistPOP`), paired with Cerulean GLSL, Liquid Chrome PBR, and Iridescent Thin-Film Hologram shaders.

---

## Synthetic Calibration & Validation (Zero Webcam Required)

All validation images and demo media in this repository use **100% synthetic calibration faces** (`TouchDesigner/test_media/`) — no personal webcam photos are stored or published.

![Synthetic RGB inputs, live TouchDesigner 0-lag overlay with 729 landmarks, and 100% 3D GNM Cerulean renders across 5 expressions](docs/td_synthetic_validation.jpg)

### RGB ↔ 3D Alignment: Before (v1) vs After (v2.0 Joint 6-DoF + `cam_overlay`)

- **Before vs After RGB ↔ 3D Alignment:**

![Before vs After RGB to 3D alignment comparison on Laugh and 3/4 Head Turn](docs/td_before_after_alignment.jpg)

### Binocular Iris / Pupil Gaze Tracking (`< 0.2 ms`)

![Live TouchDesigner binocular iris and pupil gaze tracking across Center, Left, Right, Up, and Side Glance](docs/td_eye_gaze_tracking.jpg)

Real-time dark-iris centroid tracking inside the live GLR eyelid aperture (`167/162/170/179` & `538/533/541/550`), driving both GPU eyeball UV shift (`uGaze`) in `glsl_gnm_deform` and the 8 OpenXR `eyes_look_*` eyelid-follow blendshapes (auto-freezing during blinks).

### Anchored Shoulders in Overlay / Free Mode (Inverse GPU Counter-Rotation)

![Before vs After shoulder stabilization on a 27.5 degree synthetic head tilt](docs/td_shoulder_stabilization.jpg)

When tilting or rotating the head in `overlay` / `free` mode, `glsl_gnm_deform` counter-rotates shoulder/torso vertices (`meta.r`) and neck landmarks around `uPivot` by `transpose(rotXYZ(uShCounter))` (= $R_{\text{head}}^{-1}$), keeping the shoulders level and anchored while the head stays pixel-locked to the face.

### Signed-Axis 5-DoF Tongue Tracking & Lip Anti-Clipping

- Separates the 66 GLR tongue landmarks into a dedicated signed-axis solve (`out`, `lat = L - R`, `vert = U - D`) so `tongue_left`/`tongue_right` never cancel each other (`cos = -0.89`) or pull `jaw_sideways` sideways.
- Double-gated rest suppression (`lip_gap > 0.72 cm`, `jaw_drop > 0.16`, tip protrusion check) keeps the tongue strictly `0.000` at rest, smiling, or lightly parted.
- Joint vector-length cap prevents over-stretching, and smooth $C^1$ parabolic clearance in `glsl_gnm_deform` keeps the tongue cleanly above and outside the lower lip crest without clipping.

| Synthetic Test Image | BEFORE v1 (`med` / `lip` / `eye` / `brow`) | AFTER v2.0 (`med` / `lip` / `eye` / `brow`) | Improvement |
| :--- | :---: | :---: | :---: |
| `01_neutral.jpg` | `14.04` / `6.26` / `18.69` / `21.81` px | **`0.90` / `0.44` / `0.67` / `0.54` px** | **15.6×** |
| `02_laugh.jpg` | `14.20` / `5.68` / `18.29` / `22.56` px | **`1.15` / `2.98` / `0.70` / `0.77` px** | **12.3×** |
| `03_surprised.jpg` | `13.43` / `4.88` / `17.62` / `19.71` px | **`1.22` / `1.58` / `1.33` / `2.02` px** | **11.0×** |
| `04_headturn.jpg` | `17.99` / `12.68` / `20.17` / `22.95` px | **`1.17` / `1.34` / `0.46` / `0.46` px** | **15.4×** |
| `05_tongue.jpg` | `13.78` / `5.45` / `17.81` / `21.11` px | **`1.26` / `3.02` / `0.87` / `0.48` px** | **10.9×** |

To test immediately without a webcam, set **`Video Source` → `Movie / Image`** and **`View Mode` → `Camera + GNM + Particles Overlay`**: `Mediafile` defaults to `TouchDesigner/test_media/test_faces_demo.mp4` (and the 5 individual portraits `01_neutral.jpg`..`05_tongue.jpg` are included right alongside it).

---

## Architecture (`TouchDesigner/`)

```
VideoIn (videodeviceinTOP / moviefileinTOP)
   │
   ▼
GLR_Tracker (GLRTrackerEXT — Python 3.11 + DirectML)
   ├── YuNet ONNX (230 KB) ──► Adaptive 448×448 RGB [0..255] crop
   ├── Google GLR v4 (Assets/GLR.onnx) ──► 729 2D landmarks + log-variance
   ├── OpenCV solvePnP + 2-iter Gauss-Newton Cholesky Solver
   └── Outputs:
        ├── out_weights (93 float32 morph weights)
        ├── out_pose    (tx/ty/tz, rx/ry/rz, neck_rx/ry/rz, expressions, telemetry)
        └── out_lm729   (729 × [px, py, pz, conf] in 3D GNM space)
   │
   ├──► GNM_Assets (rgba32float scriptTOP banks: gnm_morphs.npy + gnm_meta.npy)
   │         │
   │         ▼
   ├──► GNM_POP_Deformer (100% GPU POPs)
   │     fileinPOP (gnm_base.ply, 17,051 pts / 33,836 tris)
   │       └─► glslPOP (93 morphs + 2-joint anatomical neck-pivot skinning)
   │             └─► normalPOP (GPU normals) ─► noisePOP ─► transformPOP
   │                   ├──► out_mesh   ──► GNM_Mesh_FX_POP (Shatter / Crystal / Plexus / Voxels / Liquid)
   │                   ├──► out_mesh   ──► GNM_Hair_POP (14.4k strands, 8-pass Verlet + RTX rayQueryEXT mesh collision)
   │                   ├──► out_points ──► GNM_Particles_POP (particlePOP + forceradialPOP + trailPOP)
   │                   └──► out_wire   ──► Topological Wireframe POP
   │
   ├──► GNM_Landmarks_POP (choptoPOP ──► 729 live 3D GLR landmarks as POP points)
   │
   └──► Render_Stage (Cerulean GLSL, Chrome PBR + HDR Env, Hologram GLSL, Line/Sprite MATs, HUD + PiP)
```

---

## Quick Start (TouchDesigner 2025+ on Windows)

### Requirements
- **Windows 10 / 11** with a DirectX 12 GPU (tested on **NVIDIA RTX 4090**)
- **TouchDesigner 2025.30000+** (tested on **2025.32460**, POP family required)
- Python 3.11+ with `pip` available to run the one-time setup script

### 1. Clone the repository
```powershell
git clone https://github.com/tolchx/gnm-lens-studio.git
cd gnm-lens-studio
```

### 2. Run the one-step TouchDesigner setup
```powershell
powershell -ExecutionPolicy Bypass -File .\TouchDesigner\setup_td.ps1
```
This script:
1. Installs `onnxruntime-directml` cleanly into `TouchDesigner/py311_deps` (isolated for TD's Python 3.11 — zero conflicts with TouchDesigner's bundled CUDA DLLs).
2. Ensures `TouchDesigner/gnm_assets/yunet.onnx` (`230 KB`) is present.
3. Runs [TouchDesigner/build_gnm_assets.py](TouchDesigner/build_gnm_assets.py) against the included `Conversion/weights/gnm-v4/v4_0/gnm_openxr_head.npz` and `glr_head_small/metadata.json` to generate `gnm_morphs.npy` (`1024 × 1581` float32), `gnm_meta.npy`, `gnm_base.ply`, `gnm_solver_data.npz`, and `gnm_manifest.json`.

### 3. Open the Ready-to-Run `.toe` (with embedded TDMCP v1.2.0) — OR build from scratch
- **Fastest (recommended):** Open **`TouchDesigner/GNM_POP_Studio_v1.2.toe`** directly in **TouchDesigner 2025+**. It includes `/project1/GNM_POP_Studio`, `GNM_Hair_POP`, binocular iris tracking, shoulder counter-rotation, gated 5-axis tongue tracking with lip anti-clipping, synthetic test media (`test_media/test_faces_demo.mp4`), and **TDMCP `v1.2.0`** pre-installed (all paths relative via `project.folder`).
- **Or build programmatically** from the Textport (`Alt + T`):
```python
exec(open(r"<path-to-repo>\TouchDesigner\build_td_network.py", encoding="utf-8").read())
# Optional: add 14,400-strand GPU POP hair with RTX real-mesh collision
exec(open(r"<path-to-repo>\TouchDesigner\build_hair_pop.py", encoding="utf-8").read())
```
This builds the entire modular network inside **`/project1/GNM_POP_Studio`**, connects a preview null at **`/project1/null_gnm_preview`**, initializes DirectML GPU inference, and starts both the GPU POP hair and particle simulations immediately.

---

## Custom Parameter Reference (`/project1/GNM_POP_Studio`)

Select `/project1/GNM_POP_Studio` to control the entire system from 6 parameter pages:

### 1. `GNM Controls`
| Parameter | Description |
| :--- | :--- |
| **Video Source** (`Source`) | Switch between live `Webcam` (`videodeviceinTOP`) and `Movie / Image` (`moviefileinTOP`). |
| **Test Video / Image** (`Mediafile`) | File picker for offline testing with any `.mp4`/`.mov`/`.jpg`/`.png` (defaults to synthetic `test_faces_demo.mp4`). |
| **RGB <-> 3D Sync Mode** (`Syncmode`) | `Frame-Locked (0-Lag Overlay)` *(default — exact same frame)* or `Async Worker (60 FPS Studio)`. |
| **Overlay 3D Opacity** (`Overlayblend`) | Adjust 3D head opacity (`0..1`) over the RGB feed in `Overlay` mode to inspect alignment. |
| **GLR 729 Tracking** (`Trackactive`) | Toggle real-time DirectML 729-landmark tracking on/off. |
| **Fit Identity (24 PCA)** (`Fitidentity`) | Adapt the 24 GNM identity shape modes to match your facial proportions. |
| **Tongue Tracking (5-Axis)** (`Enabletongue`) | Enable/disable the dedicated 5-axis GLR tongue sub-solver (`out/left/right/up/down`, zeroing all tongue channels when off without affecting `jaw_drop`). |
| **Mirror Webcam** (`Mirror`) | Horizontal mirror for natural self-view tracking (also mirrors PiP and camera overlay). |
| **Camera / Pose Mode** (`Posemode`) | `Fixed Bust (Anchored Shoulders)` *(default)*, `Fixed Camera (Centered Head)`, or `Free 6-DoF (AR Overlay)`. |
| **Head Rotation Scale** (`Rotscale`) | Scales head pitch/yaw/roll amplitude (default `0.72`). |
| **Zero / Center Pose** (`Calibratepose`) | Captures your current posture as neutral `(0°, 0°, 0°)` to eliminate webcam angle offset. |
| **Expression Gain / Smoothing / Contour** | Tune expression strength, temporal damping, and silhouette contour allowance. |
| **Track Every N Frames** (`Trackstride`) | Run GLR every frame (`1`) or stride (`2–4`) while POP rendering continues at 60 FPS. |

### 2. `POP Visuals`
| Parameter | Description |
| :--- | :--- |
| **View Mode** (`Viewmode`) | `Cerulean GNM`, `Reflective Chrome PBR`, `Pure Face Particles & Trails`, `Point Cloud (17k POP)`, `Topological Wireframe`, `729 GLR Landmarks`, or `Camera Overlay`. |
| **Show 729 Landmarks POP** | Overlay the 729 tracked Google GLR landmarks as 3D cyan POP points glued to the mesh. |
| **POP Sculpt Noise** (`Noiseamp`) | Live GPU `noisePOP` sculptural displacement directly on top of the tracked face. |
| **Show Telemetry HUD / Webcam PiP** | Toggle top telemetry bar (`LOCKED`, valid landmark count, ms) and bottom-right mirrored webcam monitor. |
| **Render Mode (Dome / 360)** (`Rendermode`) | Switch between `2D Perspective (Standard)`, `Fish-Eye 180 (Fulldome)`, `Dual Paraboloid (360)`, and `Cube Map (360)`. Automatically swaps all `lineMAT` materials (`mat_wire`, `mat_trails`, `mat_hair`) to dome-compatible `phongMAT` equivalents (`mat_wire_dome`, `mat_trails_dome`, `mat_hair_dome`) with zero warnings — whether changed here or directly on `Render_Stage/render_main`. |

### 3. `POP Particles` (`GNM_Particles_POP`)
- **Emit Source**: `out_points` (`17,051` deformed vertices) or `out_mesh` (`sprinklePOP` surface distribution).
- **Physics & Style**: `Birth Rate`, `Particle Life`, `Face Normal Emit Vel`, `Vortex Swirl Force` (centered dynamically on the tracked head), `Radial Outward Force`, `Upward Buoyancy`, `Turbulence Amp`, `Trail Length`, `Trail Width`, `Expression Burst Gain`, and `Reset Particles & Trails`.

### 4. `POP Mesh FX` (`GNM_Mesh_FX_POP`)
Inactive branches are automatically bypassed on GPU so only the selected effect cooks:
- **`Polygonal Shatter & Spin`** (`facetPOP unique` + `glslPOP`): splits all `33,836` triangles into independent rotating shards driven by a traveling wave + jaw/smile burst.
- **`Crystalline Spikes`** (`glslPOP` + `extrudePOP` tapered + `normalPOP`): extrudes live face triangles into `135,344` faceted crystal prisms.
- **`Neural Plexus Web`** (`sprinklePOP` + `proximityPOP`): dynamic GPU spatial-hash filament web spanning the live tracked face.
- **`3D Prism Armor Mask`** (`sprinklePOP` + `boxPOP` + `copyPOP`): `2,200` 3D micro-prisms aligned to live surface normals `N`, pulsing with wave & expressions.
- **`Liquid Twist & Wave`** (`twistPOP` + `glslPOP` + `normalPOP`): torsional liquid mercury warp across the live face.
- **Surface Material** (`Fxshader`): `Auto`, `Iridescent Hologram (GLSL)`, `Liquid Chrome (PBR)`, `Cerulean Anatomical (GLSL)`, or `Electric Wireframe`.

### 5. `POP Hair` (`GNM_Hair_POP`)
- **Presets & Color**: `Hair Style Preset` (`Natural Medium`, `Long Flowing`, `Short Textured`, `Wavy Curly`, `Cyber Long`) and `Hair Color` (`Dark Espresso`, `Warm Chestnut`, `Platinum Blonde`, `Copper Auburn`, `Jet Black`, `Cyber Cyan`).
- **Physics & Grooming**: `Hair Length`, `Gravity`, `Root Volume / Stiffness`, `Air Damping`, `Breeze / Wind`, `Wave & Curl`, `Part Offset (-L / +R)`, `Strand Width (px)`, and `Reset Hair Physics`.
- Collides directly against the live deformed 33,836-triangle GNM head/face/ear/neck/shoulder mesh using TouchDesigner 2025's hardware raytraced `glslPOP` acceleration structure (`colpop` + `rayQueryEXT`).

### 6. `Manual Test`
Disable `GLR 729 Tracking` to test GPU POP morphs without a camera using `Manual Jaw Drop` (reveals teeth & tongue), `Manual Smile`, `Manual Blink`, and `Manual Identity Morph`.

---

## Implementation Notes

- **Fulldome / 360° Compatibility:** TouchDesigner's `lineMAT` is incompatible with `Fish-Eye (180)` and `Dual Paraboloid` render modes. `Render_Stage` keeps `lineMAT` for crisp thick lines in 2D mode and automatically swaps `geo_head`, `geo_trails`, and `geo_hair` to `phongMAT` (`mat_*_dome`) whenever a dome/360 mode is selected (from `POP Visuals → Render Mode` or directly on `render_main`). For Fulldome projection, set `render_main` to a square resolution (e.g. `1024×1024` or `2048×2048`).
- **GLR Input Scale:** `Assets/GLR.onnx` expects `float32` RGB values in **`[0.0, 255.0]`** (matching SnapML's `scale=1.0` on 8-bit textures after `Conversion/onnx_export.py` removes the TFLite uint8 cast). Feeding `[0.0, 1.0]` drops landmark confidence to zero.
- **Privacy:** All face detection, landmark inference, and shape fitting run 100% locally in memory. No images, landmarks, or face profiles are recorded or transmitted.
- **Original Lens Studio Project:** To open the original Lens Studio project (`GNM Adaptive.esproj`) or rebuild the source assets with `Conversion/rebuild.py`, see [docs/BUILD.md](docs/BUILD.md).

---

## Attribution

- TouchDesigner 2025 POPs native adaptation, DirectML runtime, particle/trail simulation, and GPU POP mesh FX by **tolchx**.
- Original Lens Studio port (`GNM Adaptive`) by **Ibrahim Boona** ([boona13/GNM-Lens-Studio](https://github.com/boona13/GNM-Lens-Studio)).
- Built with [Google GNM](https://github.com/google/GNM), [GNM v4](https://huggingface.co/google/gnm-v4), [GLR v4](https://huggingface.co/google/glr-v4), and [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet). See [LICENSE](LICENSE) and [NOTICE](NOTICE) for licensing and attribution details.
