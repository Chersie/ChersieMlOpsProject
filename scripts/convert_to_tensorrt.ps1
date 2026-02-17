# Convert ONNX model to TensorRT engine (PowerShell)
# Requires: TensorRT installed

param(
    [string]$OnnxModel = "artifacts/onnx/model.onnx",
    [string]$OutputDir = "artifacts/tensorrt",
    [string]$Precision = "fp16"
)

if (-not (Test-Path $OnnxModel)) {
    Write-Host "Error: ONNX model not found: $OnnxModel" -ForegroundColor Red
    Write-Host "Usage: .\convert_to_tensorrt.ps1 -OnnxModel <path> -OutputDir <dir> -Precision <fp32|fp16|int8>"
    exit 1
}

New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null

Write-Host "Converting $OnnxModel to TensorRT ($Precision)..." -ForegroundColor Green

# Check if trtexec is available
$trtexec = Get-Command trtexec -ErrorAction SilentlyContinue
if ($trtexec) {
    $enginePath = Join-Path $OutputDir "model.engine"

    if ($Precision -eq "fp16") {
        & trtexec --onnx=$OnnxModel --saveEngine=$enginePath --fp16 --workspace=4096 --verbose
    } elseif ($Precision -eq "fp32") {
        & trtexec --onnx=$OnnxModel --saveEngine=$enginePath --workspace=4096 --verbose
    } else {
        Write-Host "Warning: int8 precision requires calibration. Using fp16 instead." -ForegroundColor Yellow
        & trtexec --onnx=$OnnxModel --saveEngine=$enginePath --fp16 --workspace=4096 --verbose
    }

    Write-Host "TensorRT engine saved to: $enginePath" -ForegroundColor Green
} else {
    Write-Host "Error: trtexec not found. Please install TensorRT." -ForegroundColor Red
    Write-Host "Alternative: Use Python API with tensorrt package"
    exit 1
}
