# GNM TouchDesigner Studio — Google GNM v4 Head + Body Native GPU POPs

![GNM v4 OpenXR running natively on GPU POPs in TouchDesigner 2025: Cerulean + 729 Landmarks, Polygonal Shatter Hologram, and Neural Plexus Web](docs/td_preview.png)

Real-time **Google GNM v4 Head (OpenXR 729-LM)** and **Google GNM v4 Body (37,105 verts / 88-Joint Swing-Twist Rig)** running **100% natively inside TouchDesigner 2025+** using **GPU POPs (Point Operators)** and **ONNX Runtime DirectML** — no external servers, no OSC/Spout bridges, no SnapML or NVIDIA AR SDK required.

> **Tutorials on tolchx.com:**
> - **Part 1 — GNM Head + 729-LM + RTX Hair + Particles + Mesh FX:** [tolchx.com/blog/gnm-lens-studio-touchdesigner-pops](https://tolchx.com/blog/gnm-lens-studio-touchdesigner-pops)
> - **Part 2 (v2) — GNM Body v4 + 88-Joint GPU POP LBS + BlazePose DirectML + 2-Bone Pole-Plane IK:** [tolchx.com/blog/gnm-body-v4-touchdesigner-pops-v2](https://tolchx.com/blog/gnm-body-v4-touchdesigner-pops-v2)

Adapted from [boona13/GNM-Lens-Studio](https://github.com/boona13/GNM-Lens-Studio) and extended with Google's official [GNM Body v4](https://google.github.io/GNM/body/index.html) (`gnm_body.npz`, Apache 2.0) to take full advantage of TouchDesigner 2025's GPU POP compute architecture. The original Lens Studio project (`GNM Adaptive.esproj`, `Assets/`, `Conversion/`) remains intact in this repository.

---

## What's New in v2 — Google GNM Body v4 (`GNM_Body_Studio`)

![Synchronized TouchDesigner GNM Body v4 verification on 3/4 T-Pose, Running Stride, and Deep 3/4 Squat at 3.9–4.8 ms DirectML tracking](docs/td_body_poses_verification.jpg)

> **Transparency on Body Tracking:** Google's `google/gnm-v4` release currently ships **GNM Body** (`gnm_body.npz`, Apache 2.0) as a purely linear, differentiable **3D parametric body shape & 88-joint rig model** without an official Google body landmark detector. To deliver **live full-body tracking** (webcam, video, or image) out of the box in TouchDesigner, `/project1/GNM_Body_Studio` pairs Google's exact `37,105`-vertex mesh and `88`-joint procedural swing-twist rig with **MediaPipe BlazePose Full ONNX** (Apache 2.0) running locally on GPU via `onnxruntime-directml` (`DmlExecutionProvider`).

### GNM Body Highlights
- **Dedicated Modular Container (`/project1/GNM_Body_Studio`):** Fully separated from `/project1/GNM_POP_Studio` (Head) with color-coded **`annotateCOMP`** network boxes across `/project1`, `GNM_POP_Studio`, and `GNM_Body_Studio`.
- **100% GPU 5-Weight Linear Blend Skinning (`glslPOP`):** Evaluates all **`37,105` vertices / `74,000` triangles** in a single `glslPOP` compute shader (`glsl_body_lbs` + `normalPOP`) using lossless `rgba32float` `scriptTOP` skinning tables (`max_nnz = 5`, `sum_err = 0.000000`) driven by an `88 × 3 RGBA32F` affine skinning matrix texture.
- **Exact Google 88-Joint Swing-Twist Rig (`0.52 ms` FK):** Implements `gnm_xnp.py` & `gnm_deformation_rig.py` (`64` bone-aligned control joints + `24` procedural limb twist helpers preventing LBS candy-wrapper collapse), full `352`-dim decoupled identity (`61` skeletal scale modes via `skeletal_pca_mapping` + `100` body + `100` face + `80` teeth + `8` hand + `3` eyes), and `383`-dim GNM Head-compatible expressions with optional live head coupling from `GNM_POP_Studio/GLR_Tracker`.
- **Biomechanical 2-Bone Pole-Plane IK & Motion Coherence (`2.09 ms` CPU):**
  - **Temporal Landmark-Derived ROI + Scene-Cut Auto-Reset:** Tracks directly from smoothed 2D landmarks once locked (`score >= 0.65`), cutting detector jitter and halving GPU latency.
  - **Monocular Pitch/Z Calibration + 2D-XY Fusion:** Corrects BlazePose's systematic `-5.5°` shin/torso pitch bias (`z_scale = 0.90`) and blends sharp 2D screen bone vectors on non-foreshortened limbs.
  - **True 1-DoF Anatomical Knees (`0°..148°`) & Plane-Aligned Elbows:** Aligns femur and humerus axial roll to the `(proximal × distal)` bending plane using Google's exact `bone_orientations[:, :, 1]` hinge axes, with natural clavicle elevation (~22%) on raised arms, visibility-weighted anti-occlusion gating, and ground-leveled stance feet (`Groundplant` at `y = 0`).
  - **Per-Joint Quaternion One-Euro Filter (`NLERP`):** Velocity-adaptive cutoff in unit quaternion space (shortest hemisphere) — zero idle tremor and near-zero phase lag during fast waves, sprints, and kicks.
- **Fulldome & 360° Projection Ready (`Rendermode`):** Both `GNM_POP_Studio` and `GNM_Body_Studio` support `render2d`, `fisheye180`, `dualparaboloid`, and `cubemap` with automatic `lineMAT` → `phongMAT` dome fallbacks (**0 errors / 0 warnings** across all modes).

### Synthetic Body Demos & Closed-Loop Benchmarks (Zero Webcam Required)

All body test images, reels, and motion benchmarks live in **`TouchDesigner/test_media/`** using **100% synthetic studio avatars** (zero personal photos):

| Asset (`TouchDesigner/test_media/`) | Contents | Use |
| :--- | :--- | :--- |
| `body_01_apose.jpg` .. `body_07_squat_side.jpg` | 7 synthetic studio shots: Frontal A-Pose, Asymmetric Wave, 3/4 T-Pose, Frontal Star V, Dance Reach, 3/4 Running Stride, Deep 3/4 Side Squat | Single-frame multi-angle verification |
| `body_synthetic_shots_demo.mp4` (`14.0 s`, 420f, 30 fps) | Animated H.264 showcase reel cycling all 7 synthetic studio shots with subtle camera motion & crossfades | Default live playback demo in `GNM_Body_Studio` |
| `motion_01_simple.mp4` + `_gt.npz` (`6.0 s`, 180f) | Continuous synthetic simple motions (Arm Raises, Alternating Waves, Deep 3/4 Squats, Torso Yaw Twists) with exact 64-joint GT | Closed-loop accuracy & smoothness benchmark |
| `motion_02_complex.mp4` + `_gt.npz` (`8.0 s`, 240f) | Continuous synthetic complex motions (`±65°` Walk Yaw Sweep, High-Knee Sprint, Front Kick + Guard, Dance Reach + Lunge) with exact 64-joint GT | Complex occlusion & fast-motion stress test |

![Side-by-side synthetic body shots 1–4: Frontal A-Pose, 3/4 T-Pose, Star V, and Dance Reach](docs/td_body_shots_1_4.jpg)

![Closed-loop benchmark on motion_01_simple.mp4: Ground-Truth synthetic video vs upgraded BlazePose DirectML + 2-Bone Pole-Plane IK + Quaternion One-Euro](docs/td_body_motion_simple.jpg)

![Closed-loop benchmark on motion_02_complex.mp4: Walk Yaw Sweep, High-Knee Sprint, Front Kick, and Dance Reach + Lunge](docs/td_body_motion_complex.jpg)

#### Quantitative Benchmark Results (420 Continuous Video Frames + 7 Studio Poses)

| Metric | Baseline (Shortest-Arc + EMA) | Upgraded (2-Bone Pole-Plane IK + 1-Euro Quat + ROI) | Improvement |
| :--- | :---: | :---: | :---: |
| **`motion_01_simple` (180f) — 3D Mean / P95 Error** | `12.82°` / `18.3°` | **`11.73°` / `15.2°`** | **`-1.09°` / `-3.1°`** |
| **`motion_01_simple` — 2D XY / Torso / Shins (L, R)** | `4.45°` / `5.3°` / `15.6°, 13.8°` | **`4.07°` / `3.3°` / `10.5°, 8.8°`** | **`-35%` shin error** |
| **`Alternating Waves` — Peak Max Error** | `27.9°` | **`22.4°`** | **`-5.5°` peak drop** |
| **`motion_02_complex` (240f) — 3D Mean / P95 Error** | `15.34°` / `24.0°` | **`15.07°` / `22.5°`** | **`-1.5°` P95** |
| **Detection Rate (Simple + Complex)** | `420 / 420` | **`420 / 420 (100.0%)`** | Zero dropped frames |
| **CPU Retarget + 88-Joint Swing-Twist FK** | `8.56 ms` | **`2.61 ms`** (`2.09` + `0.52 ms`) | **`3.3×` faster** |
| **Pose 6 (`body_07_squat_side`) — Hip Yaw & Knee Symmetry** | `-20.9°` (under-turned) | **`-37.8°` vs `-37.3°` (`0.5°` err) · Knees `105.5° / 106.2°`** | Exact 3/4 side squat |

---

## GNM Head Highlights (`/project1/GNM_POP_Studio`)

- **100% In-Process 60 FPS GPU Pipeline:** Runs `Assets/GLR.onnx` (**Google GLR Head Small v4**, 729 facial landmarks) via `onnxruntime-directml` with **frame-locked `0-lag` sync mode** (`~2.8 ms` DirectML inference + `~3.4–6.2 ms` solver) or **async 60 FPS worker mode** with a vectorized One-Euro Filter — zero CUDA DLL conflicts.
- **Zero-SDK Face Acquisition:** Uses OpenCV's lightweight **YuNet ONNX** (`230 KB`) on frame 1, then hands off to a smooth self-tracking crop driven directly by the 729 GLR landmarks.
- **Joint 6-DoF + 24 Identity + All 68 OpenXR Expressions Solver:** Single float32 BLAS Gauss-Newton solver simultaneously optimizes **24 GNM PCA identity modes**, **all 68 OpenXR expressions** (including binocular dark-iris gaze tracking `< 0.2 ms` and **signed-axis 5-DoF tongue tracking** with double-gated rest suppression, lip anti-clipping, and a live `Enabletongue` toggle), and exact **6-DoF camera pose** (**`0.90–1.26 px`** median alignment error).
- **GPU POP Morph Bank (`glslPOP`) + Iris/Pupil Shader:** All **93 float32 morph targets** across `17,051` vertices / `33,836` triangles evaluated inside a single `glslPOP` compute shader + `normalPOP`.
- **Realistic 14,400-Strand GPU POP Hair with RTX Raytraced Real-Mesh Collision (`GNM_Hair_POP`):** `14,400` strands × `12` segments (`172,800` GPU vertices), 8-pass Verlet & Red-Black solver, hardware raytraced `colpop` / `rayQueryEXT` collision against the live 33,836-triangle GNM head mesh (`~0.87 ms` GPU), Kajiya-Kay shading, 5 style presets, and 6 color palettes.
- **Live Face-Emitted POP Particles (`GNM_Particles_POP`) & 5 Sculptural Mesh FX (`GNM_Mesh_FX_POP`):** Polygonal Shatter (`facetPOP`), Crystalline Spikes (`extrudePOP`), Neural Plexus Web (`proximityPOP`), 3D Prism Armor Mask (`copyPOP`), and Liquid Twist (`twistPOP`).

### Synthetic Facial Validation (Zero Webcam Required)

![Synthetic RGB inputs, live TouchDesigner 0-lag overlay with 729 landmarks, and 100% 3D GNM Cerulean renders across 5 expressions](docs/td_synthetic_validation.jpg)

![Before vs After RGB to 3D alignment comparison on Laugh and 3/4 Head Turn](docs/td_before_after_alignment.jpg)

![Live TouchDesigner binocular iris and pupil gaze tracking across Center, Left, Right, Up, and Side Glance](docs/td_eye_gaze_tracking.jpg)

![Before vs After shoulder stabilization on a 27.5 degree synthetic head tilt](docs/td_shoulder_stabilization.jpg)

| Synthetic Face Image | BEFORE v1 (`med` / `lip` / `eye` / `brow`) | AFTER v2.0 (`med` / `lip` / `eye` / `brow`) | Improvement |
| :--- | :---: | :---: | :---: |
| `01_neutral.jpg` | `14.04` / `6.26` / `18.69` / `21.81` px | **`0.90` / `0.44` / `0.67` / `0.54` px** | **15.6×** |
| `02_laugh.jpg` | `14.20` / `5.68` / `18.29` / `22.56` px | **`1.15` / `2.98` / `0.70` / `0.77` px** | **12.3×** |
| `03_surprised.jpg` | `13.43` / `4.88` / `17.62` / `19.71` px | **`1.22` / `1.58` / `1.33` / `2.02` px** | **11.0×** |
| `04_headturn.jpg` | `17.99` / `12.68` / `20.17` / `22.95` px | **`1.17` / `1.34` / `0.46` / `0.46` px** | **15.4×** |
| `05_tongue.jpg` | `13.78` / `5.45` / `17.81` / `21.11` px | **`1.26` / `3.02` / `0.87` / `0.48` px** | **10.9×** |

---

## Modular Architecture (`/project1` — Separated via `annotateCOMP`)

```
/project1
 ├── [AMBER]  TDMCP v1.2.0 (:13316/mcp) ──► Live AI control (Antigravity / Claude / Cursor / Hermes)
 │
 ├── [BLUE]   GNM_POP_Studio (Head · 17k verts / 93 morphs / 729-LM / 14.4k Hair / Particles / 5 FX)
 │     ├── VideoIn ──► GLR_Tracker (YuNet + GLR.onnx DirectML + Joint GN Solver + Iris + 5-Axis Tongue)
 │     ├── GNM_Assets (rgba32float scriptTOP banks)
 │     ├── GNM_POP_Deformer (glslPOP 93 morphs + neck skinning + normalPOP)
 │     ├── GNM_Landmarks_POP / GNM_Particles_POP / GNM_Mesh_FX_POP / GNM_Hair_POP (RTX rayQueryEXT)
 │     └── Render_Stage (2D + Fisheye 180 / Dual Paraboloid / Cubemap) ──► /project1/null_gnm_preview
 │
 └── [TEAL]   GNM_Body_Studio (Full Body · 37.1k verts / 88-Joint Swing-Twist / BlazePose DirectML)
       ├── Body_VideoIn (moviefileinTOP / videodeviceinTOP -> 1280x720 fit)
       ├── Body_Assets (lossless rgba32float scriptTOP: skin_j, skin_w, meta)
       ├── Body_Tracker (GNMBodyEngine + BlazePose Full DML + 2-Bone Pole-Plane IK + Quat 1-Euro)
       │     ├── out_bind (256x145 rgba32float dirty-cached identity+expression bind mesh)
       │     └── out_skinmats (88x3 rgba32float live swing-twist affine matrices)
       ├── Body_POP_Deformer (fileinPOP 37.1k -> attributePOP -> glslPOP 5-weight LBS -> normalPOP)
       ├── Body_Rig_POP (live 64-joint 3D skeleton overlay POP)
       └── Body_Render_Stage (Cerulean / Clay / Chrome / Wire / Points / Overlay + Dome/360) ──► /project1/null_body_preview
```

---

## Quick Start (TouchDesigner 2025+ on Windows)

### Requirements
- **Windows 10 / 11** with a DirectX 12 GPU (tested on **NVIDIA RTX 4090**)
- **TouchDesigner 2025.30000+** (tested on **2025.32460**, POP family required)
- Python 3.11+ with `pip` available to run the one-time setup script

### 1. Clone the repository
```powershell
git clone https://github.com/tolchx/gnm-touchdesigner-studio.git
cd gnm-touchdesigner-studio
```

### 2. Run the one-step TouchDesigner setup (Head + Hair + Body)
```powershell
powershell -ExecutionPolicy Bypass -File .\TouchDesigner\setup_td.ps1
```
This script automatically:
1. Installs `onnxruntime-directml` cleanly into `TouchDesigner/py311_deps` (isolated for TD's Python 3.11 — zero conflicts with TouchDesigner's bundled CUDA DLLs).
2. Downloads `yunet.onnx` (`230 KB`) and generates the GPU POP Head morph bank + 14,400-strand Hair tables.
3. Downloads **Google GNM Body v4** (`gnm_body.npz`, Apache 2.0) and **MediaPipe BlazePose Full ONNX** (`pose_detection.onnx`, `pose_landmarks_detector_full.onnx`, `anchors.csv`, Apache 2.0) into `TouchDesigner/gnm_body_weights/`.
4. Runs [TouchDesigner/build_gnm_body_assets.py](TouchDesigner/build_gnm_body_assets.py) to generate `gnm_body_base.ply` (`37,105` verts / `74,000` tris) and lossless float32 skinning/meta textures in `TouchDesigner/gnm_body_assets/`.

### 3. Open the Ready-to-Run `.toe` — OR build programmatically
- **Fastest (recommended):** Open **`TouchDesigner/GNM_POP_Studio_v1.7.toe`** directly in **TouchDesigner 2025+**. Both `/project1/GNM_POP_Studio` (Head) and `/project1/GNM_Body_Studio` (Body) start running immediately on synthetic demo media with **TDMCP `v1.2.0`** pre-installed and all paths portable via `project.folder`.
- **Or rebuild modules from Textport (`Alt + T`):**
```python
exec(open(r"<path-to-repo>\TouchDesigner\build_td_network.py", encoding="utf-8").read())
exec(open(r"<path-to-repo>\TouchDesigner\build_hair_pop.py", encoding="utf-8").read())

import sys; sys.path.insert(0, r"<path-to-repo>\TouchDesigner")
import build_body_pop; build_body_pop.build_gnm_body_studio()
```

---

## Custom Parameter Reference

### `/project1/GNM_Body_Studio` (5 Pages)
1. **`Body Controls`**: `Enablebody`, `Tracksource` (`BlazePose Full DirectML` / `Manual / Pose Presets` / `External CHOP / OSC`), `Videosource` (`Movie / Synthetic Image` / `Webcam Live`), `Camdevice`, `Mediafile` (defaults to `test_media/body_synthetic_shots_demo.mp4`), `Mirror`, `Smoothing` (Quaternion One-Euro Filter), `Trackstride`, `Groundplant` (`y = 0`), `Showrig` (64-joint 3D skeleton POP), `Showmesh`, `Viewmode` (`cerulean`, `clay`, `chrome`, `wireframe`, `points`, `overlay`), `Rendermode` (`render2d`, `fisheye180`, `dualparaboloid`, `cubemap`), `Overlayblend`, `Orbitcam`, `Camdist`, `Camheight`, `Resetpose`.
2. **`Skeleton Scale` (61 `skel_*` modes)**: `Heightscale`, `Torsoheight`, `Armlength`, `Leglength`, `Shoulderwidth`, `Headscale`, `Handscale`, `Footscale`, plus correlated `Skelpca0..5` via Google's `skeletal_pca_mapping` (`61×61`) and `Resetskeleton`.
3. **`Identity Shape` (291 soft-tissue/part modes)**: `Bodyid0..5`, `Faceid0..3`, `Handid0..1`, `Teethid0`, `Eyesid0`, `Randomizebody` (full 352D correlated sampling), `Resetshape`.
4. **`Body Pose` (64 control joints)**: `Posepreset` (`apose`, `tpose`, `wave`, `contrapposto`, `squat`), root `Roottx/y/z`, XYZ rotations for `Hips`, `Spine`, `Neck`, `Head`, `L/R Arm`, `L/R Hand`, `L/R Leg`, flexion for `L/R Elbow`, `L/R Knee`, `L/R Foot`, and `L/R Hand Fist Curl`.
5. **`Expressions` (383-dim GNM Head compatible)**: `Coupleglrhead` (pulls live head rotation from `GNM_POP_Studio/GLR_Tracker`), `Exprgain`, `Jawexpr`, `Smileexpr`, `Blinkexpr`, `Tongueexpr`, `Pupilsize`, `Resetexpr`.

### `/project1/GNM_POP_Studio` (6 Pages)
- **`GNM Controls`**: `Source`, `Mediafile` (`test_faces_demo.mp4`), `Syncmode` (`synced` / `async`), `Overlayblend`, `Trackactive`, `Fitidentity`, `Enabletongue` (live 5-axis tongue switch), `Mirror`, `Posemode`, `Rotscale`, `Calibratepose`, `Gain`, `Smoothing`, `Contour`, `Trackstride`, `Resetfit`.
- **`POP Visuals`**: `Viewmode`, `Show 729 Landmarks POP`, `Noiseamp`, `HUD / PiP`, and **`Rendermode` (`render2d`, `fisheye180`, `dualparaboloid`, `cubemap`)** with automatic dome material fallbacks.
- **`POP Particles`**, **`POP Mesh FX`**, **`POP Hair`**, and **`Manual Test`**: Full GPU particle trails, 5 sculptural Mesh FX, 14,400-strand RTX raytraced hair, and manual blendshape testing.

---

## Implementation Notes & Privacy

- **Fulldome / 360° Compatibility:** `lineMAT` is incompatible with `Fish-Eye (180)` and `Dual Paraboloid` render modes. Both `Render_Stage` and `Body_Render_Stage` automatically swap all `lineMAT` references to `phongMAT` dome equivalents with zero warnings.
- **GLR Input Scale:** `Assets/GLR.onnx` expects `float32` RGB in `[0.0, 255.0]`, while BlazePose `pose_detection.onnx` expects `[-1.0, 1.0]` (`224×224`) and `pose_landmarks_detector_full.onnx` expects `[0.0, 1.0]` (`256×256`).
- **Privacy:** All face and body inference runs 100% locally in memory. Zero personal webcam photos or personal file paths exist in this repository.
- **Original Lens Studio Project:** See [docs/BUILD.md](docs/BUILD.md) for rebuilding Lens Studio source assets.

---

## Attribution

- TouchDesigner 2025+ native POPs architecture (Head + Body + RTX Hair + Particles + Mesh FX + DirectML IK runtime) by **tolchx** ([tolchx.com](https://tolchx.com)).
- Original Lens Studio port (`GNM Adaptive`) by **Ibrahim Boona** ([boona13/GNM-Lens-Studio](https://github.com/boona13/GNM-Lens-Studio)).
- Built with [Google GNM & GNM Body v4](https://google.github.io/GNM/body/index.html) (`google/gnm-v4`, Apache 2.0), [Google GLR v4](https://huggingface.co/google/glr-v4), [MediaPipe BlazePose ONNX](https://huggingface.co/unity/inference-engine-blaze-pose) (Apache 2.0), and [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet). See [LICENSE](LICENSE) and [NOTICE](NOTICE).
