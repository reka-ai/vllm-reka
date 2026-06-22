# Deploying Qwen3-VL on NVIDIA Jetson Thor

A self-contained guide for serving **Qwen3-VL-8B-Instruct** (~8.8B multimodal)
via **vLLM** on an **NVIDIA Jetson Thor** edge device.

Qwen3-VL is the dense Qwen vision-language size closest to Reka Edge's 7B, and —
unlike Reka Edge, which needs the `vllm-reka` plugin to register a custom
architecture/tokenizer — **Qwen3-VL is supported natively by vLLM**. There is no
plugin to install: serving is a plain `vllm serve`. The only Thor-specific work
is the *environment* (aarch64 + Blackwell + CUDA 13) and a couple of runtime
flags, all wrapped by [`serve_thor.sh`](./serve_thor.sh).

> All scripts referenced here live on the `zy/qwen3-vl-thor` branch.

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

## 2. Why Qwen3-VL-8B-Instruct?

Qwen3-VL ships in dense `2B / 4B / 8B / 32B` and MoE `30B-A3B / 235B-A22B` sizes,
each with `Instruct` and `Thinking` editions plus `FP8` checkpoints. The **8B
Instruct** dense model is Qwen's recommended "balanced" tier and the closest
analogue to Reka Edge 7B. It supports image + video understanding, 32-language
OCR, 2D/3D spatial grounding, GUI/agent control, and tool use, with a 256k native
context (extendable to 1M with YaRN).

To use a different one, just change the model path/id passed to `serve_thor.sh`
(e.g. `Qwen/Qwen3-VL-4B-Instruct` for a lighter footprint).

---

## 3. One-time setup

### 3.1 Get the plugin repo + this branch

```bash
mkdir -p ~/cursor-workspace/vllm-reka
git clone https://github.com/reka-ai/vllm-reka ~/cursor-workspace/vllm-reka/main
cd ~/cursor-workspace/vllm-reka/main
git worktree add ../qwen-deploy zy/qwen3-vl-thor
cd ~/cursor-workspace/vllm-reka/qwen-deploy
```

### 3.2 Environment

Qwen3-VL needs the same Thor software stack used for the Reka Edge Jetson
deployment:

```
vllm 0.20.0   torch 2.11.0+cu130   triton 3.6.0
transformers 5.12.1   fastapi 0.136.3 (pinned <0.137)
```

That stack supports `Qwen3VLForConditionalGeneration` out of the box (any
`vllm >= 0.11` does), so **no plugin install is needed**.

**Option A — reuse the Reka Thor venv (if you already deployed Reka Edge).**
`serve_thor.sh` auto-detects the sibling `../jetson-thor-deploy/.venv` and uses
it. Nothing to do.

**Option B — a dedicated venv.** Build one with uv (the Jetson wheels are built
for CPython 3.12; uv's *managed* Python ships the dev headers Triton needs):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

uv python install 3.12
uv venv .venv --python 3.12 --python-preference only-managed --seed
source .venv/bin/activate

# vLLM 0.20.0 (+ torch 2.11) for aarch64 / CUDA 13 from the jetson-ai-lab index
uv pip install "vllm==0.20.0" \
  --index-url https://pypi.jetson-ai-lab.io/sbsa/cu130/+simple/ \
  --extra-index-url https://pypi.org/simple/
uv pip install opencv-python-headless huggingface_hub --extra-index-url https://pypi.org/simple/
# FastAPI >=0.137 breaks the prometheus metrics middleware (every request 500s)
uv pip install "fastapi<0.137"
```

Sanity check:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"
# True NVIDIA Thor (11, 0)
python -c "from vllm.model_executor.models.registry import ModelRegistry as M; print('Qwen3VLForConditionalGeneration' in M.get_supported_archs())"
# True
```

> `serve_thor.sh` activates `$VENV` if set, else `./.venv`, else the sibling
> `../jetson-thor-deploy/.venv`. Set `VENV=/path/to/venv` to point elsewhere.

### 3.3 Download the model (~18 GB)

```bash
hf download Qwen/Qwen3-VL-8B-Instruct \
  --local-dir ~/cursor-workspace/vllm-reka/models/Qwen3-VL-8B-Instruct
```

(Or skip this and pass the repo id `Qwen/Qwen3-VL-8B-Instruct` to
`serve_thor.sh`; vLLM downloads it on first launch.)

---

## 4. Serving

```bash
cd ~/cursor-workspace/vllm-reka/qwen-deploy
bash ./serve_thor.sh
```

Serves an OpenAI-compatible API on `http://0.0.0.0:8000` as
`qwen3-vl-8b-instruct`. First start takes a few minutes (Triton compile + CUDA
graph capture); later starts are faster thanks to the compile cache.

### What `serve_thor.sh` sets (and why)

- **`TRITON_PTXAS_BLACKWELL_PATH`** → torch's CUDA-13 `ptxas`. Triton 3.6.0
  ships a CUDA-12.9 `ptxas` that only knows up to `sm_103a`; on Thor it fails
  with `ptxas fatal: Value 'sm_110a' is not defined`. The torch `cu130` wheel
  bundles a CUDA-13 `ptxas` that supports `sm_110a`.
- **Full bf16** (no quantization) — the 8B fits easily in 122 GB unified memory,
  and bitsandbytes is painful to build on aarch64. (Use the `FP8` checkpoint if
  you specifically want lower memory.)
- **`--kv-cache-memory-bytes`** (default 16 GiB) — bypasses the auto memory
  profiler, which on Jetson's unified memory miscounts page cache as "used GPU
  memory" and can compute a negative KV size (`No available memory for the cache
  blocks`).
- **`--max-model-len 16384`** — Qwen3-VL's native context is 256k, far larger
  than the KV cache here; vLLM refuses to start unless you cap it.
- **`--limit-mm-per-prompt` / `--media-io-kwargs`** — image/video caps and the
  number of frames sampled per video.
- Tool calling on by default (`--enable-auto-tool-choice --tool-call-parser
  hermes`); set `TOOL_PARSER=""` to disable.
- Attention backend is left on auto (FlashInfer on Blackwell).

Unlike the Reka deployment, **no `--tokenizer-mode`, no `--generation-config`
fix, and no plugin** are needed — Qwen3-VL uses a standard chat template with
proper end-of-turn tokens.

### Configuration knobs (environment variables)

| Variable | Default | Notes |
|---|---|---|
| `MODEL_PATH` (or arg 1) | `../models/Qwen3-VL-8B-Instruct` | local path or HF repo id |
| `SERVED_MODEL_NAME` | `qwen3-vl-8b-instruct` | name exposed via the API |
| `VENV` | `./.venv` or sibling reka venv | path to the venv to activate |
| `HOST` / `PORT` | `0.0.0.0` / `8000` | bind address / port |
| `GPU_MEM` | `0.8` | fraction of unified memory vLLM may use |
| `KV_CACHE_BYTES` | `17179869184` (16 GiB) | explicit KV cache size |
| `MAX_LEN` | `16384` | max context length |
| `MAX_IMAGES` / `MAX_VIDEOS` | `6` / `3` | per-prompt media caps |
| `VIDEO_NUM_FRAMES` | `16` | frames sampled per video |
| `TOOL_PARSER` | `hermes` | tool-call parser; `""` disables tool use |

Examples:

```bash
# Serve directly from the Hub (no pre-download):
bash ./serve_thor.sh Qwen/Qwen3-VL-8B-Instruct

# Lighter variant:
SERVED_MODEL_NAME=qwen3-vl-4b bash ./serve_thor.sh Qwen/Qwen3-VL-4B-Instruct

# Conservative memory (e.g. running next to another server on a different port):
PORT=8001 GPU_MEM=0.25 KV_CACHE_BYTES=4294967296 MAX_LEN=8192 \
  bash ./serve_thor.sh --enforce-eager
```

> `GPU_MEM` must request *less than the currently free* unified memory, or vLLM
> aborts on startup with `Free memory ... is less than desired GPU memory
> utilization`. This is a clean abort (before any allocation), so nothing is
> stranded — just lower `GPU_MEM`. `--enforce-eager` skips CUDA-graph capture for
> lower memory and faster startup; drop it for best steady-state latency.

---

## 5. Verify

A ready-made smoke test (text + image vision) is in
[`verify_qwen.py`](./verify_qwen.py):

```bash
cd ~/cursor-workspace/vllm-reka/qwen-deploy
python verify_qwen.py
# or against a non-default port / image:
BASE_URL=http://localhost:8001 python verify_qwen.py --image /path/to/pic.jpg
```

Manual equivalents:

```bash
# List models
curl -s http://localhost:8000/v1/models

# Text
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3-vl-8b-instruct","messages":[{"role":"user","content":"What is a Jetson Thor in one sentence?"}],"max_tokens":80}'
```

Image (vision) — encode a local file as a base64 data URL:

```bash
python - <<'PY'
import base64, json, urllib.request
img = "/path/to/image.jpg"
b64 = base64.b64encode(open(img, "rb").read()).decode()
payload = {"model": "qwen3-vl-8b-instruct", "max_tokens": 64,
    "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        {"type": "text", "text": "Describe this image in one sentence."}]}]}
req = urllib.request.Request("http://localhost:8000/v1/chat/completions",
        data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
print(json.load(urllib.request.urlopen(req))["choices"][0]["message"]["content"])
PY
```

Expected: a clean answer with `finish_reason: stop` and a correct image
description.

---

## 6. Memory notes (important on Jetson)

On Jetson, "GPU memory" **is** system RAM (unified). Two practical consequences:

1. **A healthy running server does not leak** — its footprint (weights + KV
   cache + activations) is a fixed allocation and stays flat while serving.
2. **Hard-killing CUDA processes can strand memory.** If a vLLM process is
   `kill -9`'d (or crashes during startup — vLLM `kill -9`s its own workers on a
   failed start), the Tegra driver may not reclaim its allocations until a
   **reboot**.

**Do:** stop gracefully with `Ctrl+C` / `kill -INT` / `kill -TERM`. Fix a failed
launch before retrying so you don't accumulate stranded memory.

**Don't:** `kill -9` the server or pile up failed launches.

---

## 7. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `ptxas fatal: Value 'sm_110a' is not defined` | Triton's bundled CUDA-12.9 `ptxas` | ensure `TRITON_PTXAS_BLACKWELL_PATH` points at torch's CUDA-13 `ptxas` (handled by `serve_thor.sh`) |
| `No available memory for the cache blocks` | unified-memory profiler returns negative KV | set `--kv-cache-memory-bytes` (handled); lower it if memory is tight |
| `Free memory ... is less than desired GPU memory utilization` | requested `GPU_MEM` exceeds free memory (or stranded memory from earlier crashes) | lower `GPU_MEM`/`KV_CACHE_BYTES`, or reboot |
| `max seq len (256000) is larger than ... KV cache` | context not capped | pass `--max-model-len` (handled, default 16384) |
| Every request 500s: `'_IncludedRouter' object has no attribute 'path'` | FastAPI ≥0.137 vs prometheus instrumentator | `uv pip install "fastapi<0.137"` |
| `Address already in use` on `:8000` | another server is on 8000 | run with a different `PORT` |
| `Python.h: No such file or directory` during Triton JIT | system Python without dev headers | use uv's managed Python (`--python-preference only-managed`) |

---

## 8. Notes

- **Native support**: no plugin/monkey-patches, unlike `vllm-reka`. If you bump
  vLLM, just confirm `Qwen3VLForConditionalGeneration` is still in the registry.
- **Variants worth trying**: `Qwen3-VL-4B-Instruct` (lighter), the `Thinking`
  edition (reasoning; much slower/longer outputs), or the `FP8` checkpoint
  (lower memory). All are drop-in via the model id.
