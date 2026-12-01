#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

INPUT_PATH="${1:-inputimage}"
PROMPT="${2:-Locate all the instances that matches the following description: cardboard box</c>can.}"
OUTPUT_DIR="${3:-outputimage}"

export RKNN3_DEVICE_ID="${RKNN3_DEVICE_ID:-0003:31:00.0}"
export LD_LIBRARY_PATH="$PROJECT_ROOT/rknn_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

mkdir -p -- "$OUTPUT_DIR"

exec ./build/rknn_locate_anything_demo \
    model/vision/locateanything-3b-vision.rknn \
    model/vision/locateanything-3b-vision.weight \
    model/llm/locateanything-3b-llm.rknn \
    model/llm/locateanything-3b-llm.weight \
    model/llm/locateanything-3b-llm.tokenizer.gguf \
    model/llm/locateanything-3b-llm.embed.bin \
    0xff 0xff \
    "$INPUT_PATH" \
    "$PROMPT" \
    448 448 \
    "$OUTPUT_DIR"
