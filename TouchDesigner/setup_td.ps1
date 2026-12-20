# One-step setup for TouchDesigner 2025+ (Windows / Python 3.11)
# 1) Installs onnxruntime-directml into ./py311_deps (no conflict with TD's bundled CUDA)
# 2) Downloads YuNet face detector (230 KB) if missing
# 3) Builds GPU POP assets (gnm_base.ply, gnm_morphs.npy, gnm_meta.npy, gnm_solver_data.npz)

param(
    [string]$PythonExe = ""
)

$ErrorActionPreference = "Stop"
$TdDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$DepsDir = Join-Path $TdDir "py311_deps"
$AssetsDir = Join-Path $TdDir "gnm_assets"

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

Write-Host "[1/3] Installing onnxruntime-directml for Python 3.11 into $DepsDir ..."
New-Item -ItemType Directory -Force -Path $DepsDir | Out-Null
$pipPy = (Get-Command python -ErrorAction SilentlyContinue)
$pipCmd = if ($pipPy) { $pipPy.Source } else { $PythonExe }
& $pipCmd -m pip install --only-binary=:all: --python-version 3.11 --platform win_amd64 --target $DepsDir --no-deps `
    onnxruntime-directml protobuf flatbuffers sympy coloredlogs humanfriendly pyreadline3 packaging mpmath

Write-Host "[2/3] Ensuring YuNet ONNX face detector in $AssetsDir ..."
New-Item -ItemType Directory -Force -Path $AssetsDir | Out-Null
$yunetPath = Join-Path $AssetsDir "yunet.onnx"
if (-not (Test-Path $yunetPath)) {
    Invoke-WebRequest -Uri "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx" -OutFile $yunetPath
}

Write-Host "[3/4] Generating TouchDesigner POP GPU assets from GNM v4 OpenXR weights ..."
& $PythonExe (Join-Path $TdDir "build_gnm_assets.py")

Write-Host "[4/4] Generating 14,400-strand GPU POP hair root & clumping tables ..."
& $PythonExe (Join-Path $TdDir "build_hair_assets.py")

Write-Host ""
Write-Host "Setup complete! Open TouchDesigner 2025+ and run TouchDesigner/build_td_network.py (and TouchDesigner/build_hair_pop.py for realistic GPU POP hair)."
