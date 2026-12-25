# One-step setup for TouchDesigner 2025+ (Windows / Python 3.11)
# 1) Installs onnxruntime-directml into ./py311_deps (no conflict with TD's bundled CUDA)
# 2) Downloads YuNet face detector (230 KB) if missing
# 3) Builds GPU POP Head assets (gnm_base.ply, gnm_morphs.npy, gnm_meta.npy, gnm_solver_data.npz)
# 4) Builds 14,400-strand GPU POP Hair root & clumping tables
# 5) Downloads Google GNM Body v4 weights (gnm_body.npz) + MediaPipe BlazePose Full ONNX (Apache 2.0)
# 6) Builds GPU POP Body assets (gnm_body_base.ply, lossless float32 skinning & meta tables)

param(
    [string]$PythonExe = ""
)

$ErrorActionPreference = "Stop"
$TdDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$DepsDir = Join-Path $TdDir "py311_deps"
$AssetsDir = Join-Path $TdDir "gnm_assets"
$BodyWeightsDir = Join-Path $TdDir "gnm_body_weights"

if (-not $PythonExe) {
    $tdInstalls = Get-ChildItem "C:\Program Files\Derivative\TouchDesigner.2025*" -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending
    if ($tdInstalls) {
        $cand = Join-Path $tdInstalls[0].FullName "bin\python.exe"
        if (Test-Path $cand) { $PythonExe = $cand }
    }
}
if (-not $PythonExe) {
    $PythonExe = (Get-Command python -ErrorAction Stop).Source
}

Write-Host "[1/6] Installing onnxruntime-directml for Python 3.11 into $DepsDir ..."
New-Item -ItemType Directory -Force -Path $DepsDir | Out-Null
$pipPy = (Get-Command python -ErrorAction SilentlyContinue)
$pipCmd = if ($pipPy) { $pipPy.Source } else { $PythonExe }
& $pipCmd -m pip install --only-binary=:all: --python-version 3.11 --platform win_amd64 --target $DepsDir --no-deps `
    onnxruntime-directml protobuf flatbuffers sympy coloredlogs humanfriendly pyreadline3 packaging mpmath

Write-Host "[2/6] Ensuring YuNet ONNX face detector in $AssetsDir ..."
New-Item -ItemType Directory -Force -Path $AssetsDir | Out-Null
$yunetPath = Join-Path $AssetsDir "yunet.onnx"
if (-not (Test-Path $yunetPath)) {
    Invoke-WebRequest -Uri "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx" -OutFile $yunetPath
}

Write-Host "[3/6] Generating TouchDesigner POP GPU Head assets from GNM v4 OpenXR weights ..."
& $PythonExe (Join-Path $TdDir "build_gnm_assets.py")

Write-Host "[4/6] Generating 14,400-strand GPU POP hair root & clumping tables ..."
& $PythonExe (Join-Path $TdDir "build_hair_assets.py")

Write-Host "[5/6] Ensuring Google GNM Body v4 (gnm_body.npz) + BlazePose Full ONNX (Apache 2.0) in $BodyWeightsDir ..."
New-Item -ItemType Directory -Force -Path $BodyWeightsDir | Out-Null
$bodyDownloads = @(
    @{ Name = "gnm_body.npz"; Url = "https://huggingface.co/google/gnm-v4/resolve/main/v4_0/gnm_body.npz" },
    @{ Name = "pose_detection.onnx"; Url = "https://huggingface.co/unity/inference-engine-blaze-pose/resolve/main/models/pose_detection.onnx" },
    @{ Name = "pose_landmarks_detector_full.onnx"; Url = "https://huggingface.co/unity/inference-engine-blaze-pose/resolve/main/models/pose_landmarks_detector_full.onnx" },
    @{ Name = "anchors.csv"; Url = "https://huggingface.co/unity/inference-engine-blaze-pose/resolve/main/data/anchors.csv" }
)
foreach ($item in $bodyDownloads) {
    $dest = Join-Path $BodyWeightsDir $item.Name
    if (-not (Test-Path $dest)) {
        Write-Host "  Downloading $($item.Name) ..."
        Invoke-WebRequest -Uri $item.Url -OutFile $dest
    }
}

Write-Host "[6/6] Generating TouchDesigner POP GPU Body assets (37,105 verts / 88-joint swing-twist rig) ..."
& $PythonExe (Join-Path $TdDir "build_gnm_body_assets.py")

Write-Host ""
Write-Host "Setup complete! Open TouchDesigner/GNM_POP_Studio_v1.7.toe in TouchDesigner 2025+ (includes GNM Head + GNM Body + Hair + Particles + TDMCP v1.2.0)."
