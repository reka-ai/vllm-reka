#!/bin/bash
# ABOUTME: Launch a Qwen3-VL vLLM server tuned for NVIDIA Jetson Thor (aarch64, Blackwell sm_110, JetPack 7.x / CUDA 13).
# ABOUTME: Qwen3-VL is supported natively by vLLM (no plugin), so this is a plain `vllm serve` plus Thor-specific fixes.
#
# Usage:
#   bash ./serve_thor.sh [model-path-or-id] [extra vllm serve args...]
#
# Defaults assume the model has been downloaded to ../models/Qwen3-VL-8B-Instruct
# (relative to this repo, i.e. shared across worktrees). You can also pass a
# HuggingFace repo id (e.g. Qwen/Qwen3-VL-8B-Instruct) to let vLLM download it.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 1) Activate a venv. Qwen3-VL needs the same Thor vLLM stack as the Reka Edge
#    Jetson deployment (vLLM 0.20.0 / torch 2.11 cu130 / triton 3.6). Resolution
#    order: $VENV  >  ./.venv  >  the sibling jetson-thor-deploy/.venv (reka).
#    See QWEN3_VL_THOR.md for how to build a dedicated venv from scratch.
VENV="${VENV:-}"
if [[ -z "$VENV" ]]; then
    if [[ -f "$SCRIPT_DIR/.venv/bin/activate" ]]; then
        VENV="$SCRIPT_DIR/.venv"
    elif [[ -f "$SCRIPT_DIR/../jetson-thor-deploy/.venv/bin/activate" ]]; then
        VENV="$SCRIPT_DIR/../jetson-thor-deploy/.venv"
    fi
fi
if [[ -z "${VIRTUAL_ENV:-}" && -n "$VENV" && -f "$VENV/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "$VENV/bin/activate"
fi

# 2) Resolve the model path. Arg 1 is the model ONLY if it isn't a flag
#    (anything starting with "-" is treated as a passthrough vllm arg instead),
#    otherwise fall back to $MODEL_PATH then the default download location.
if [[ $# -gt 0 && "$1" != -* ]]; then
    MODEL_PATH="$1"
    shift
else
    MODEL_PATH="${MODEL_PATH:-$SCRIPT_DIR/../models/Qwen3-VL-8B-Instruct}"
fi

# 3) Server / model config (override via environment).
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen3-vl-8b-instruct}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
DTYPE="${DTYPE:-bfloat16}"
GPU_MEM="${GPU_MEM:-0.8}"
# Qwen3-VL's native context is 256k, far larger than the KV cache can hold here;
# cap it explicitly or vLLM refuses to start.
MAX_LEN="${MAX_LEN:-16384}"
MAX_BATCH_TOKENS="${MAX_BATCH_TOKENS:-16384}"
MAX_IMAGES="${MAX_IMAGES:-6}"
MAX_VIDEOS="${MAX_VIDEOS:-3}"
VIDEO_NUM_FRAMES="${VIDEO_NUM_FRAMES:-16}"

# KV cache size in bytes. On Jetson's unified memory, vLLM's auto memory
# profiler counts reclaimable page cache as "used GPU memory" and can compute a
# negative KV cache size ("No available memory for the cache blocks"). Setting
# an explicit size bypasses that broken auto-profiling. Default 16 GiB is ample
# for an 8B model at 16k context; lower it if memory is tight (e.g. when another
# server is already running).
KV_CACHE_BYTES="${KV_CACHE_BYTES:-17179869184}"  # 16 GiB

# Tool calling (Qwen3 uses the hermes-style parser). Set TOOL_PARSER="" to disable.
TOOL_PARSER="${TOOL_PARSER:-hermes}"

# Triton 3.6.0 bundles a CUDA 12.9 ptxas that does NOT know Thor's sm_110a target
# (only up to sm_103a), so torch.compile/Triton codegen fails with:
#   ptxas fatal: Value 'sm_110a' is not defined for option 'gpu-name'
# The torch cu130 wheel ships a CUDA 13.0 ptxas that supports sm_110a/sm_110f.
# For Blackwell (arch >= sm_100) Triton uses a separate "ptxas-blackwell" binary,
# overridden by TRITON_PTXAS_BLACKWELL_PATH (we set both to be safe).
TORCH_PTXAS="$(python -c 'import os,torch;print(os.path.join(os.path.dirname(torch.__file__),"bin","ptxas"))' 2>/dev/null || true)"
if [[ -x "${TORCH_PTXAS:-}" ]]; then
    export TRITON_PTXAS_BLACKWELL_PATH="${TRITON_PTXAS_BLACKWELL_PATH:-$TORCH_PTXAS}"
    export TRITON_PTXAS_PATH="${TRITON_PTXAS_PATH:-$TORCH_PTXAS}"
    echo "[serve_thor] ptxas  : $TORCH_PTXAS (CUDA 13, sm_110a-capable)"
fi

# FastAPI >=0.137 breaks the prometheus metrics middleware on this vLLM build
# (every request 500s). The Thor venv should pin fastapi<0.137.
export VLLM_HTTP_TIMEOUT_KEEP_ALIVE="${VLLM_HTTP_TIMEOUT_KEEP_ALIVE:-300}"

echo "[serve_thor] python : $(command -v python)"
echo "[serve_thor] model  : $MODEL_PATH"
echo "[serve_thor] name   : $SERVED_MODEL_NAME"
echo "[serve_thor] host   : $HOST:$PORT"
echo "[serve_thor] dtype  : $DTYPE  (full precision, no quantization)"
echo "[serve_thor] gpu_mem: $GPU_MEM   kv_mem: $KV_CACHE_BYTES bytes   max_len: $MAX_LEN"
echo "[serve_thor] tools  : ${TOOL_PARSER:-<disabled>}"

TOOL_ARGS=()
if [[ -n "$TOOL_PARSER" ]]; then
    TOOL_ARGS=(--enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER")
fi

exec vllm serve "$MODEL_PATH" \
    --served-model-name "$SERVED_MODEL_NAME" \
    --host "$HOST" \
    --port "$PORT" \
    --dtype "$DTYPE" \
    --gpu-memory-utilization "$GPU_MEM" \
    --kv-cache-memory-bytes "$KV_CACHE_BYTES" \
    --max-model-len "$MAX_LEN" \
    --max-num-batched-tokens "$MAX_BATCH_TOKENS" \
    --limit-mm-per-prompt "{\"image\": $MAX_IMAGES, \"video\": $MAX_VIDEOS}" \
    --media-io-kwargs "{\"video\": {\"num_frames\": $VIDEO_NUM_FRAMES}}" \
    --trust-remote-code \
    "${TOOL_ARGS[@]}" \
    "$@"
