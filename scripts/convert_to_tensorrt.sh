#!/bin/bash
# Convert ONNX model to TensorRT engine
# Requires: TensorRT installed and onnx-tensorrt or trtexec

set -e

ONNX_MODEL="${1:-artifacts/onnx/model.onnx}"
OUTPUT_DIR="${2:-artifacts/tensorrt}"
PRECISION="${3:-fp16}"  # fp32, fp16, or int8

if [ ! -f "$ONNX_MODEL" ]; then
    echo "Error: ONNX model not found: $ONNX_MODEL"
    echo "Usage: $0 <onnx_model_path> [output_dir] [precision]"
    exit 1
fi

mkdir -p "$OUTPUT_DIR"

echo "Converting $ONNX_MODEL to TensorRT ($PRECISION)..."

# Using trtexec (TensorRT command-line tool)
if command -v trtexec &> /dev/null; then
    trtexec \
        --onnx="$ONNX_MODEL" \
        --saveEngine="$OUTPUT_DIR/model.engine" \
        --fp16 \
        --workspace=4096 \
        --verbose
    echo "TensorRT engine saved to: $OUTPUT_DIR/model.engine"
else
    echo "Error: trtexec not found. Please install TensorRT."
    echo "Alternative: Use Python API with tensorrt package"
    exit 1
fi
