#!/bin/bash
# ABOUTME: Launch the Reka Edge vLLM server tuned for NVIDIA Jetson Thor (aarch64, Blackwell sm_110, JetPack 7.x / CUDA 13).
# ABOUTME: Wraps serve.sh with Thor-specific defaults: full bf16 (no bitsandbytes), FlashInfer attention, unified-memory-aware GPU fraction.
#
# Usage:
#   bash ./serve_thor.sh [model-path] [extra vllm serve args...]
#
# Defaults assume the venv created during deployment is at ./.venv and the
# model lives at ../models/reka-edge-2603 (override with $MODEL_PATH or arg 1).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 1) Activate the deployment venv if present and not already active.
if [[ -z "${VIRTUAL_ENV:-}" && -f "$SCRIPT_DIR/.venv/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "$SCRIPT_DIR/.venv/bin/activate"
fi

# 2) Resolve the model path (arg 1 > $MODEL_PATH > default download location).
MODEL_PATH="${1:-${MODEL_PATH:-$SCRIPT_DIR/../models/reka-edge-2603}}"
if [[ $# -gt 0 ]]; then shift; fi

# 3) Thor-specific defaults (override via environment).
#    - Full precision bf16: Thor has 122 GB unified memory, so we skip
#      bitsandbytes 4-bit quantization entirely (also avoids an aarch64 build).
#    - FlashInfer: this Jetson vLLM build ships flashinfer, not vllm_flash_attn,
#      so we do NOT force VLLM_FLASH_ATTN_VERSION=3 (FA3 is experimental on sm_110).
#    - GPU_MEM 0.8: "GPU memory" on Jetson is the shared system RAM, so leave
#      headroom for the OS. Lower this if you see OOM or memory-availability errors.
export QUANTIZATION="${QUANTIZATION-}"          # empty => full precision
export DTYPE="${DTYPE:-bfloat16}"
export GPU_MEM="${GPU_MEM:-0.8}"
export MAX_LEN="${MAX_LEN:-16384}"
export HOST="${HOST:-0.0.0.0}"
export PORT="${PORT:-8000}"

# KV cache size, in bytes. On Jetson's unified memory, vLLM's automatic memory
# profiler counts reclaimable page cache as "used GPU memory" and computes a
# negative KV cache size ("No available memory for the cache blocks"). Setting
# an explicit size bypasses that broken auto-profiling. Default 32 GiB is ample
# for a 7B model; lower it if you reduce available memory.
KV_CACHE_BYTES="${KV_CACHE_BYTES:-34359738368}"  # 32 GiB

# Let vLLM auto-select the attention backend (FlashInfer on Blackwell).
# VLLM_FLASH_ATTN_VERSION / VLLM_ATTENTION_BACKEND are no longer recognized
# env vars in vLLM 0.20.0 and only produce harmless "Unknown env var" warnings.

# Triton 3.6.0 bundles a CUDA 12.9 ptxas that does NOT know Thor's sm_110a target
# (only up to sm_103a), so torch.compile/Triton codegen fails with:
#   ptxas fatal: Value 'sm_110a' is not defined for option 'gpu-name'
# The torch cu130 wheel ships a CUDA 13.0 ptxas that supports sm_110a/sm_110f.
# Point Triton at it so JIT/Inductor codegen works on Thor.
# Note: for Blackwell targets (arch >= sm_100) Triton uses a separate
# "ptxas-blackwell" binary, overridden by TRITON_PTXAS_BLACKWELL_PATH (not
# TRITON_PTXAS_PATH). We set both to be safe.
TORCH_PTXAS="$(python -c 'import os,torch;print(os.path.join(os.path.dirname(torch.__file__),"bin","ptxas"))' 2>/dev/null || true)"
if [[ -x "${TORCH_PTXAS:-}" ]]; then
    export TRITON_PTXAS_BLACKWELL_PATH="${TRITON_PTXAS_BLACKWELL_PATH:-$TORCH_PTXAS}"
    export TRITON_PTXAS_PATH="${TRITON_PTXAS_PATH:-$TORCH_PTXAS}"
    echo "[serve_thor] ptxas  : $TORCH_PTXAS (CUDA 13, sm_110a-capable)"
fi

echo "[serve_thor] python : $(command -v python)"
echo "[serve_thor] model  : $MODEL_PATH"
echo "[serve_thor] quant  : ${QUANTIZATION:-<full precision bf16>}"
echo "[serve_thor] gpu_mem: $GPU_MEM"
echo "[serve_thor] kv_mem : $KV_CACHE_BYTES bytes"

# Reka Edge ends each turn with the <sep> token (id 100290) rather than EOS
# (100257). Without this, generation runs past the answer and hallucinates
# extra "human:/assistant:" turns. vLLM derives stop tokens from the model's
# generation_config (NOT from --override-generation-config, which only affects
# sampling params), so we point --generation-config at a small config dir whose
# eos_token_id includes <sep>. Override with $GENERATION_CONFIG if needed.
GENERATION_CONFIG="${GENERATION_CONFIG:-$SCRIPT_DIR/thor_generation_config}"

exec bash "$SCRIPT_DIR/serve.sh" "$MODEL_PATH" \
    --kv-cache-memory-bytes "$KV_CACHE_BYTES" \
    --generation-config "$GENERATION_CONFIG" \
    "$@"
