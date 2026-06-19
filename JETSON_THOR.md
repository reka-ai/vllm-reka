# Deploying Reka Edge (vllm-reka) on NVIDIA Jetson Thor

A self-contained guide for serving **Reka Edge** (`RekaAI/reka-edge-2603`, 7B
multimodal) via the `vllm-reka` vLLM plugin on an **NVIDIA Jetson Thor** edge
device.

The upstream plugin and `serve.sh` are written/tested for x86_64 Linux GPU
servers. Thor is `aarch64` + Blackwell (`sm_110`) on JetPack 7 / CUDA 13, which
needs a different software stack and a handful of compatibility fixes. This
document captures the full, working procedure plus the wrapper script
`serve_thor.sh` that encapsulates the Thor-specific settings.

> All the code changes referenced here are already committed on the
> `zy/jetson-thor-deploy` branch. If you deploy from that branch, the fixes are
> applied automatically — this doc explains *what* they are and *why*.

---

## 1. Target device

Validated on:

| Item | Value |
|---|---|
| Device | NVIDIA Jetson **Thor** |
| Arch | `aarch64` |
| OS | Ubuntu 24.04 |
| JetPack / L4T | 7.x / R38.4 |
| GPU driver | 580.x, **CUDA 13.0** |
| Compute capability | **`sm_110`** (11.0) |
| Memory | 122 GB **unified** (CPU+GPU shared) |

Check yours:

```bash
uname -m                      # aarch64
nvidia-smi                    # driver / CUDA version, "NVIDIA Thor"
cat /etc/nv_tegra_release     # L4T release
free -h                       # total memory
```

---

## 2. Why this is different from x86

| Concern | x86 server | Jetson Thor | What we do |
|---|---|---|---|
| PyTorch / vLLM wheels | PyPI `cu12x` | need `aarch64` + `cu130` | install from the **jetson-ai-lab** index |
| Quantization | bitsandbytes 4-bit to fit 24 GB GPUs | 122 GB unified RAM, bnb build is painful | run **full bf16**, no bitsandbytes |
| Triton `ptxas` | knows your arch | bundled `ptxas` (CUDA 12.9) doesn't know `sm_110a` | point Triton at torch's **CUDA-13 `ptxas`** |
| KV cache sizing | auto-profiler works | unified-memory profiler returns **negative** KV | set KV cache size **explicitly** |
| Python dev headers | usually present | system Python lacks `Python.h` → Triton JIT fails | use uv's **managed** Python (ships headers) |

---

## 3. Prerequisites

- JetPack 7 flashed; `nvidia-smi` works and shows CUDA 13.0.
- Network access to GitHub, Hugging Face, and `pypi.jetson-ai-lab.io`.
- ~40 GB free disk (model is ~14 GB; wheels/venv add more).
- `git` and `curl` (preinstalled on JetPack).
- **No `sudo`/Docker required** — everything runs in userspace.

> Docker would also work via `ghcr.io/nvidia-ai-iot/vllm:latest-jetson-thor`,
> but requires being in the `docker` group. This guide uses a native venv so it
> needs no elevated privileges.

---

## 4. One-time setup

### 4.1 Install `uv`

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"   # add to ~/.bashrc to persist
uv --version
```

### 4.2 Get the plugin (with Thor fixes)

```bash
mkdir -p ~/cursor-workspace/vllm-reka
git clone https://github.com/reka-ai/vllm-reka ~/cursor-workspace/vllm-reka/main
cd ~/cursor-workspace/vllm-reka/main
git worktree add ../jetson-thor-deploy zy/jetson-thor-deploy   # branch with the fixes
cd ~/cursor-workspace/vllm-reka/jetson-thor-deploy
```

### 4.3 Create the environment (managed Python 3.12)

The Jetson wheels are built for CPython 3.12 (`cp312`). We use uv's **managed**
Python rather than the system one because it bundles the dev headers that
Triton needs to JIT-compile kernels.

```bash
uv python install 3.12
uv venv .venv --python 3.12 --python-preference only-managed --seed
source .venv/bin/activate
```

### 4.4 Install vLLM + the plugin

```bash
# vLLM 0.20.0 (+ torch 2.11) for aarch64 / CUDA 13, from the jetson-ai-lab index;
# PyPI is the fallback for pure-Python deps.
uv pip install "vllm==0.20.0" \
  --index-url https://pypi.jetson-ai-lab.io/sbsa/cu130/+simple/ \
  --extra-index-url https://pypi.org/simple/

# Install the plugin WITHOUT pulling its deps (so it can't overwrite the
# Jetson torch/vLLM), then add the few extra runtime deps it needs.
uv pip install -e . --no-deps
uv pip install opencv-python-headless huggingface_hub --extra-index-url https://pypi.org/simple/

# FastAPI >=0.137 breaks the prometheus metrics middleware (every request 500s),
# so pin just below it. This does not change starlette or other deps.
uv pip install "fastapi<0.137"
```

Confirmed working versions:

```
vllm 0.20.0          torch 2.11.0+cu130     triton 3.6.0
transformers 5.12.1  fastapi 0.136.3        starlette 1.3.1
```

Sanity check:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"
# True NVIDIA Thor (11, 0)
```

### 4.5 Download the model (~14 GB)

```bash
hf download RekaAI/reka-edge-2603 \
  --local-dir ~/cursor-workspace/vllm-reka/models/reka-edge-2603
```

---

## 5. Serving

Use the Thor wrapper, which applies all device-specific settings:

```bash
cd ~/cursor-workspace/vllm-reka/jetson-thor-deploy
bash ./serve_thor.sh
```

It serves an OpenAI-compatible API on `http://0.0.0.0:8000`. Startup takes a
few minutes the first time (Triton compile + CUDA graph capture); subsequent
starts are faster thanks to the compile cache.

### What `serve_thor.sh` sets (and why)

- **`TRITON_PTXAS_BLACKWELL_PATH`** → torch's CUDA-13 `ptxas`. Triton 3.6.0
  ships a CUDA-12.9 `ptxas` that only knows up to `sm_103a`; on Thor it fails
  with `ptxas fatal: Value 'sm_110a' is not defined`. The torch `cu130` wheel
  bundles a CUDA-13 `ptxas` that supports `sm_110a`.
- **Full bf16** (`QUANTIZATION=""`) — no bitsandbytes; the 7B fits easily in
  unified memory.
- **`--kv-cache-memory-bytes`** (default 32 GiB) — bypasses the auto memory
  profiler, which on Jetson's unified memory miscounts page cache as "used GPU
  memory" and computes a negative KV size (`No available memory for the cache
  blocks`).
- **`--generation-config thor_generation_config/`** — adds the `<sep>` token
  (id 100290) to `eos_token_id`. Reka Edge ends each turn with `<sep>`, not the
  default EOS, so without this the model overruns the answer and hallucinates
  extra `human:/assistant:` turns. (Note: `--override-generation-config` does
  NOT fix this — vLLM derives stop tokens from `generation_config`, not the
  override, which only affects sampling params.)
- Attention backend is left on auto (FlashInfer/FlashAttn). `VLLM_FLASH_ATTN_VERSION`
  and `VLLM_ATTENTION_BACKEND` are no longer recognized env vars in vLLM 0.20.0.

### Configuration knobs (environment variables)

| Variable | Default | Notes |
|---|---|---|
| `MODEL_PATH` (or arg 1) | `../models/reka-edge-2603` | path to the downloaded model |
| `HOST` / `PORT` | `0.0.0.0` / `8000` | bind address / port |
| `GPU_MEM` | `0.8` | fraction of unified memory vLLM may use; lower if memory is tight |
| `KV_CACHE_BYTES` | `34359738368` (32 GiB) | explicit KV cache size |
| `MAX_LEN` | `16384` | max context length |
| `DTYPE` | `bfloat16` | — |
| `GENERATION_CONFIG` | `./thor_generation_config` | dir whose `generation_config.json` sets the stop tokens |

Examples:

```bash
# Conservative memory (e.g. if free memory is reduced):
GPU_MEM=0.3 KV_CACHE_BYTES=8589934592 bash ./serve_thor.sh

# Different port + extra vllm flags pass straight through:
PORT=9000 bash ./serve_thor.sh --max-num-seqs 16
```

---

## 6. Verify

```bash
# List models
curl -s http://localhost:8000/v1/models

# Text
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"reka-edge-2603","messages":[{"role":"user","content":"What is a Jetson Thor in one sentence?"}],"max_tokens":80}'
```

Image (vision) — encode a local file as a base64 data URL to avoid hotlink
restrictions:

```bash
python - <<'PY'
import base64, json, os, urllib.request
img = os.path.expanduser("~/cursor-workspace/vllm-reka/models/reka-edge-2603/media/hamburger.jpg")
b64 = base64.b64encode(open(img, "rb").read()).decode()
payload = {"model": "reka-edge-2603", "max_tokens": 64,
    "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        {"type": "text", "text": "Describe this image in one sentence."}]}]}
req = urllib.request.Request("http://localhost:8000/v1/chat/completions",
        data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
print(json.load(urllib.request.urlopen(req))["choices"][0]["message"]["content"])
PY
```

Expected: a clean one-sentence answer (`finish_reason: stop`) and a correct
image description.

---

## 7. Memory notes (important on Jetson)

On Jetson, "GPU memory" **is** system RAM (unified). Two practical consequences:

1. **The running server does not leak.** Its footprint (model weights + KV
   cache + activations) is a fixed allocation and stays flat while serving.

2. **Hard-killing CUDA processes can strand memory.** If a vLLM process is
   killed with `kill -9` (or crashes during startup — vLLM `kill -9`s its own
   workers on a failed start), the Tegra driver may not reclaim its GPU
   allocations. That memory becomes ownerless (no process holds it, `nvidia-smi`
   shows no app) and is only freed by a **reboot**.

**Do:**
- Stop the server **gracefully**: `Ctrl+C`, or `kill -INT <pid>` / `kill -TERM <pid>`.
- If memory looks stranded after crashes, `sudo reboot`, then relaunch with the
  defaults (`bash ./serve_thor.sh`, `GPU_MEM=0.8`, 32 GiB KV).

**Don't:**
- `kill -9` the server or its workers.
- Leave many failed launches accumulating — fix the launch first.

Check whether memory is actually leaking (vs. just allocated): sample free
memory while idle; a leak grows monotonically, a healthy server stays flat.

```bash
for i in 1 2 3; do grep -E "MemFree|MemAvailable" /proc/meminfo | tr '\n' ' '; echo "@ $(date +%T)"; sleep 20; done
```

---

## 8. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `ptxas fatal: Value 'sm_110a' is not defined` | Triton's bundled CUDA-12.9 `ptxas` | ensure `TRITON_PTXAS_BLACKWELL_PATH` points at torch's CUDA-13 `ptxas` (handled by `serve_thor.sh`) |
| `Python.h: No such file or directory` during Triton JIT | system Python without dev headers | recreate venv with `uv venv --python-preference only-managed` |
| `No available memory for the cache blocks` | unified-memory profiler returns negative KV | set `--kv-cache-memory-bytes` (handled); lower it if memory is reduced |
| `Free memory ... is less than desired GPU memory utilization` | stranded memory from earlier crashes | reboot; or lower `GPU_MEM` |
| Every request 500s: `'_IncludedRouter' object has no attribute 'path'` | FastAPI ≥0.137 vs prometheus instrumentator | `uv pip install "fastapi<0.137"` |
| `YasaTokenizer has no attribute max_chars_per_token` | vLLM 0.20.0 renderer needs it | included in the branch's `tokenizer.py` |
| `ImportError: cannot import name 'MultiModalDataDict' from 'vllm.multimodal'` | moved in vLLM 0.20.0 | included in the branch (`from vllm.inputs import MultiModalDataDict`) |
| Responses run on with `<sep>human:` turns | `<sep>` not treated as a stop token | use `--generation-config thor_generation_config/` (handled) |
| `bitsandbytes` import error | default quantization on x86 | not used on Thor; `serve_thor.sh` runs full bf16 |

---

## 9. Notes & follow-ups

- **Performance:** initial measurement was ~12.5 tok/s decode for a single
  stream in a memory-constrained config. This is a working baseline, not a
  tuned one — attention backend choice, batch sizes, and a clean-boot
  full-memory run are worth exploring to improve throughput.
- **Version pinning:** these instructions target `vllm==0.20.0`. The plugin
  tracks vLLM's fast-moving API; a different vLLM version may need different
  fixes.
- **Reproducibility:** the Thor-specific code changes live on
  `zy/jetson-thor-deploy` (`edge_model.py`, `multimodal_model.py`,
  `tokenizer.py`, `serve.sh`) along with `serve_thor.sh` and
  `thor_generation_config/`.
