#!/usr/bin/env python
# ABOUTME: End-to-end smoke test for a running Qwen3-VL vLLM server (text + image vision).
# ABOUTME: Hits the OpenAI-compatible /v1 API; encodes a local image as a base64 data URL.
"""
Verify a running Qwen3-VL vLLM server.

Usage:
    python verify_qwen.py                       # uses defaults below
    BASE_URL=http://localhost:8000 MODEL=qwen3-vl-8b-instruct python verify_qwen.py
    python verify_qwen.py --image /path/to/pic.jpg

Checks:
    1. GET /v1/models lists the served model.
    2. A text-only chat completion returns a sane answer.
    3. An image (vision) chat completion describes a local image, proving the
       multimodal path works end-to-end.
"""
import argparse
import base64
import json
import mimetypes
import os
import sys
import urllib.request

BASE_URL = os.environ.get("BASE_URL", "http://localhost:8000").rstrip("/")
MODEL = os.environ.get("MODEL", "qwen3-vl-8b-instruct")


def _post(path: str, payload: dict, timeout: int = 600) -> dict:
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def _get(path: str, timeout: int = 30) -> dict:
    with urllib.request.urlopen(f"{BASE_URL}{path}", timeout=timeout) as r:
        return json.load(r)


def check_models() -> None:
    print(f"[1/3] GET {BASE_URL}/v1/models")
    data = _get("/v1/models")
    ids = [m["id"] for m in data.get("data", [])]
    print(f"      served models: {ids}")
    if MODEL not in ids:
        print(f"      WARNING: '{MODEL}' not in served models; continuing anyway.")


def check_text() -> None:
    print("[2/3] text chat completion")
    out = _post(
        "/v1/chat/completions",
        {
            "model": MODEL,
            "max_tokens": 80,
            "temperature": 0.0,
            "messages": [
                {"role": "user", "content": "In one sentence, what is an NVIDIA Jetson Thor?"}
            ],
        },
    )
    msg = out["choices"][0]["message"]["content"].strip()
    finish = out["choices"][0].get("finish_reason")
    print(f"      finish_reason={finish}")
    print(f"      answer: {msg}")
    assert msg, "empty text answer"


def _image_data_url(path: str) -> str:
    mime = mimetypes.guess_type(path)[0] or "image/jpeg"
    b64 = base64.b64encode(open(path, "rb").read()).decode()
    return f"data:{mime};base64,{b64}"


def check_image(image_path: str) -> None:
    print(f"[3/3] image (vision) chat completion  [{image_path}]")
    out = _post(
        "/v1/chat/completions",
        {
            "model": MODEL,
            "max_tokens": 96,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": _image_data_url(image_path)}},
                        {"type": "text", "text": "Describe this image in one sentence."},
                    ],
                }
            ],
        },
    )
    msg = out["choices"][0]["message"]["content"].strip()
    finish = out["choices"][0].get("finish_reason")
    print(f"      finish_reason={finish}")
    print(f"      answer: {msg}")
    assert msg, "empty image answer"


def _default_image() -> str:
    # Reuse the sample image bundled with the reka-edge model download if present.
    candidates = [
        os.path.expanduser(
            "~/cursor-workspace/vllm-reka/models/reka-edge-2603/media/hamburger.jpg"
        ),
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=_default_image(), help="local image to test vision with")
    ap.add_argument("--skip-image", action="store_true")
    args = ap.parse_args()

    check_models()
    check_text()
    if args.skip_image:
        print("[3/3] image check skipped (--skip-image)")
    elif not args.image:
        print("[3/3] image check skipped: no local image found; pass --image PATH")
    else:
        check_image(args.image)

    print("\nOK: Qwen3-VL server responded to all checks.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # noqa: BLE001
        print(f"\nFAILED: {e}", file=sys.stderr)
        sys.exit(1)
