# GNM v4 OpenXR + GLR 729 Landmarks — TouchDesigner 2025 Native POPs

![GNM v4 OpenXR running natively on GPU POPs in TouchDesigner 2025: Cerulean + 729 Landmarks, Polygonal Shatter Hologram, and Neural Plexus Web](docs/td_preview.png)

Real-time **Google GNM v4 OpenXR** parametric 3D head tracking, GPU morph deformation, face-emitted particles, and sculptural mesh FX running **100% natively inside TouchDesigner 2025+** using **POPs (GPU Point Operators)** and **ONNX Runtime DirectML** — no external servers, no OSC/Spout bridges, no SnapML or NVIDIA AR SDK required.

Adapted from [boona13/GNM-Lens-Studio](https://github.com/boona13/GNM-Lens-Studio) to take full advantage of TouchDesigner 2025's GPU POP compute architecture. The original Lens Studio project (`GNM Adaptive.esproj`, `Assets/`, `Conversion/`) remains intact in this repository.

---

## Highlights

- **100% In-Process 60 FPS GPU Pipeline:** Runs `Assets/GLR.onnx` (**Google GLR Head Small v4**, 729 facial landmarks) via `onnxruntime-directml` on a dedicated background worker thread (`~3.5–5 ms` DirectML inference on RTX 4090) with frame-change deduplication, pre-transposed float32 BLAS Gauss-Newton solving (`< 1.2 ms`), and a **60 Hz vectorized One-Euro Filter** on the main thread (`< 0.7 ms`, locked **60.0 FPS**) — zero CUDA DLL conflicts.
- **Zero-SDK Face Acquisition:** Uses OpenCV's lightweight **YuNet ONNX** (`230 KB`) to acquire full-frame faces at any distance on frame 1, then hands off to a smooth self-tracking crop driven directly by the 729 GLR landmarks.
- **Full-729-Landmark + 5-Axis Tongue Solver:** Estimates **24 GNM PCA identity modes**, **35 OpenXR facial & tongue expressions** (jaw drop, smile, frown, brow raise/lower, lip pucker/stretch, cheek raise, eyelid blinks, plus **5-axis tongue tracking**: `tongue_out`, `tongue_left`, `tongue_right`, `tongue_up`, `tongue_down` driven by GLR's 66 tongue landmarks with mouth-open gating), and **6-DoF head pose**.
- **GPU POP Morph Bank (`glslPOP`):** All **93 float32 morph targets** (`24` identity + `68` OpenXR expressions + `1` contour allowance) across `17,051` vertices / `33,836` triangles are packed into a lossless `rgba32float` GPU texture (`1024 × 1581`) and evaluated in parallel inside a single `glslPOP` compute shader + `normalPOP`.
- **Realistic 14,400-Strand GPU POP Hair with RTX Raytraced Real-Mesh Collision (`GNM_Hair_POP`):** `14,400` strands × `12` segments (`172,800` GPU vertices) attached via barycentric scalp coordinates, simulated with an 8-pass `feedbackPOP` + `glslPOP` Verlet & Red-Black constraint solver + `linesmoothPOP` spline smoothing, **native TD 2025 hardware raytraced collision (`colpop` / `rayQueryEXT`) directly against the live 33,836-triangle GNM head mesh** (`~0.87 ms` GPU), Kajiya-Kay dual-lobe anisotropic hair shading, 8x MSAA Alpha-to-Coverage depth occlusion, 5 style presets, and 6 color palettes.
- **Fixed-Camera Studio Bust Kinematics:** By default (`Fixed Bust — Anchored Shoulders`), shoulders and torso remain rock-solid in front of a fixed studio camera while the head rotates anatomically around the GNM neck joint (`headW = 1.0 - neck_weight`) with optical-ray pitch/yaw compensation and one-click neutral pose calibration.
- **Live Face-Emitted POP Particles & Trails (`GNM_Particles_POP`):** `particlePOP` + `forceradialPOP` + `noisePOP` + `trailPOP` (`PartId`-matched continuous line strips) launched along live face normals `N` and dynamically amplified by jaw opening & smiles.
- **5 Sculptural GPU POP Mesh FX (`GNM_Mesh_FX_POP`):** Polygonal Shatter (`facetPOP`), Crystalline Spikes (`extrudePOP`), Neural Plexus Web (`proximityPOP`), 3D Prism Armor Mask (`copyPOP`), and Liquid Twist & Wave (`twistPOP`), paired with Cerulean GLSL, Liquid Chrome PBR, and Iridescent Thin-Film Hologram shaders.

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

### 3. Build `/project1/GNM_POP_Studio` inside TouchDesigner
Open **TouchDesigner 2025+**, open the Textport (`Alt + T`), and run:
```python
exec(open(r"<path-to-repo>\TouchDesigner\build_td_network.py", encoding="utf-8").read())
# Optional: add 14,400-strand GPU POP hair with RTX real-mesh collision
exec(open(r"<path-to-repo>\TouchDesigner\build_hair_pop.py", encoding="utf-8").read())
```
This builds the entire modular network inside **`/project1/GNM_POP_Studio`**, connects a preview null at **`/project1/null_gnm_preview`**, initializes async DirectML GPU inference (60 FPS), and starts both the GPU POP hair and particle simulations immediately.

---

## Custom Parameter Reference (`/project1/GNM_POP_Studio`)

Select `/project1/GNM_POP_Studio` to control the entire system from 6 parameter pages:

### 1. `GNM Controls`
| Parameter | Description |
| :--- | :--- |
| **Video Source** (`Source`) | Switch between live `Webcam` (`videodeviceinTOP`) and `Movie / Image` (`moviefileinTOP`). |
| **GLR 729 Tracking** (`Trackactive`) | Toggle real-time DirectML 729-landmark tracking on/off. |
| **Fit Identity (24 PCA)** (`Fitidentity`) | Adapt the 24 GNM identity shape modes to match your facial proportions. |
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

- **GLR Input Scale:** `Assets/GLR.onnx` expects `float32` RGB values in **`[0.0, 255.0]`** (matching SnapML's `scale=1.0` on 8-bit textures after `Conversion/onnx_export.py` removes the TFLite uint8 cast). Feeding `[0.0, 1.0]` drops landmark confidence to zero.
- **Privacy:** All face detection, landmark inference, and shape fitting run 100% locally in memory. No images, landmarks, or face profiles are recorded or transmitted.
- **Original Lens Studio Project:** To open the original Lens Studio project (`GNM Adaptive.esproj`) or rebuild the source assets with `Conversion/rebuild.py`, see [docs/BUILD.md](docs/BUILD.md).

---

## Attribution

- TouchDesigner 2025 POPs native adaptation, DirectML runtime, particle/trail simulation, and GPU POP mesh FX by **tolchx**.
- Original Lens Studio port (`GNM Adaptive`) by **Ibrahim Boona** ([boona13/GNM-Lens-Studio](https://github.com/boona13/GNM-Lens-Studio)).
- Built with [Google GNM](https://github.com/google/GNM), [GNM v4](https://huggingface.co/google/gnm-v4), [GLR v4](https://huggingface.co/google/glr-v4), and [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet). See [LICENSE](LICENSE) and [NOTICE](NOTICE) for licensing and attribution details.
