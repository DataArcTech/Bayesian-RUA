"""Pure-PyTorch OpenAI-compatible chat/completions server for Vision-Language Models.

Designed for any PyTorch-capable accelerator (e.g. CUDA-compatible GPUs or non-NVIDIA
accelerators) where vLLM/Triton kernels may be unavailable. Exposes POST /v1/chat/completions
and GET /v1/models and /health so any OpenAI-compatible agent harness can talk to it.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import threading
import time
import uuid
from typing import Any

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor


TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
FUNC_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.DOTALL)
PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.DOTALL)
THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def decode_data_url(url: str) -> Image.Image:
    if url.startswith("data:"):
        _, b64 = url.split(",", 1)
        raw = base64.b64decode(b64)
        return Image.open(io.BytesIO(raw)).convert("RGB")
    raise ValueError(f"Unsupported image_url scheme (expected data: URI): {url[:40]!r}")


def normalize_messages(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[Image.Image]]:
    """Convert OpenAI chat messages (with data: image_url & stringified tool arguments)
    into the structure expected by Qwen3.5's chat_template.jinja + AutoProcessor."""
    norm: list[dict[str, Any]] = []
    images: list[Image.Image] = []

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content")
        out_msg: dict[str, Any] = {"role": role}

        if isinstance(content, list):
            parts = []
            for item in content:
                if not isinstance(item, dict):
                    parts.append({"type": "text", "text": str(item)})
                    continue
                itype = item.get("type")
                if itype == "image_url":
                    url = item.get("image_url", {})
                    if isinstance(url, dict):
                        url = url.get("url", "")
                    img = decode_data_url(url)
                    images.append(img)
                    parts.append({"type": "image", "image": img})
                elif itype == "image" and "image" in item:
                    img = item["image"]
                    if isinstance(img, str):
                        img = decode_data_url(img)
                    images.append(img)
                    parts.append({"type": "image", "image": img})
                elif itype == "text" or "text" in item:
                    parts.append({"type": "text", "text": str(item.get("text", ""))})
                else:
                    parts.append({"type": "text", "text": json.dumps(item, ensure_ascii=False)})
            out_msg["content"] = parts
        elif content is None:
            out_msg["content"] = ""
        else:
            out_msg["content"] = str(content)

        if role == "assistant":
            if msg.get("reasoning") or msg.get("reasoning_content"):
                out_msg["reasoning_content"] = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
            raw_calls = msg.get("tool_calls")
            if raw_calls:
                norm_calls = []
                for tc in raw_calls:
                    fn = tc.get("function") or tc
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args) if args.strip() else {}
                        except json.JSONDecodeError:
                            args = {"raw": args}
                    if not isinstance(args, dict):
                        args = {"value": args}
                    norm_calls.append({
                        "type": "function",
                        "function": {"name": str(fn.get("name", "")), "arguments": args},
                    })
                out_msg["tool_calls"] = norm_calls

        norm.append(out_msg)
    return norm, images


def parse_qwen_response(raw_text: str) -> tuple[str, str, list[dict[str, Any]]]:
    """Parse Qwen3.5 output into (visible_text, reasoning_text, openai_tool_calls)."""
    text = raw_text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
    reasoning = ""
    m_think = THINK_RE.search(text)
    if m_think:
        reasoning = m_think.group(1).strip()
        text = THINK_RE.sub("", text, count=1).lstrip()
    elif "</think>" in text:
        # When enable_thinking=True, add_generation_prompt already ends with "<think>\n",
        # so the generated completion starts inside the thinking block and closes with "</think>".
        head, tail = text.split("</think>", 1)
        reasoning = head.replace("<think>", "").strip()
        text = tail.lstrip()

    tool_calls: list[dict[str, Any]] = []
    for idx, m_tc in enumerate(TOOL_CALL_RE.finditer(text)):
        block = m_tc.group(1)
        m_fn = FUNC_RE.search(block)
        if m_fn:
            fn_name = m_fn.group(1).strip()
            body = m_fn.group(2)
            params: dict[str, Any] = {}
            for m_p in PARAM_RE.finditer(body):
                key = m_p.group(1).strip()
                val = m_p.group(2)
                params[key] = val
            tool_calls.append({
                "id": f"call_{uuid.uuid4().hex[:12]}_{idx}",
                "type": "function",
                "function": {
                    "name": fn_name,
                    "arguments": json.dumps(params, ensure_ascii=False),
                },
            })
        else:
            # Fallback for JSON-formatted tool_call blocks if ever emitted
            try:
                obj = json.loads(block)
                fn_name = str(obj.get("name", ""))
                args = obj.get("arguments", {})
                if not isinstance(args, str):
                    args = json.dumps(args, ensure_ascii=False)
                if fn_name:
                    tool_calls.append({
                        "id": f"call_{uuid.uuid4().hex[:12]}_{idx}",
                        "type": "function",
                        "function": {"name": fn_name, "arguments": args},
                    })
            except Exception:
                pass

    visible = TOOL_CALL_RE.sub("", text).strip()
    return visible, reasoning, tool_calls


def create_app(
    model_path: str,
    served_model_name: str,
    device: str,
    max_model_len: int,
    default_enable_thinking: bool = False,
) -> FastAPI:
    os.environ["HF_HUB_OFFLINE"] = "1"
    t0 = time.time()
    print(f"[serve_torch_vlm] Loading {model_path} on {device} ...", flush=True)
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map={"": device},
        local_files_only=True,
        use_kernels=False,
    ).eval()
    mem_gb = torch.cuda.memory_allocated(device) / 1e9 if torch.cuda.is_available() else 0.0
    print(f"[serve_torch_vlm] Loaded in {time.time() - t0:.1f}s ({mem_gb:.2f} GB VRAM)", flush=True)

    infer_lock = threading.Lock()
    app = FastAPI(title="Generic Pure-PyTorch VLM Server")

    @app.get("/health")
    def health():
        return {"ok": True, "model": served_model_name, "device": device}

    @app.get("/v1/models")
    def list_models():
        return {"object": "list", "data": [{"id": served_model_name, "object": "model"}]}

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.json()
        messages = body.get("messages") or []
        tools = body.get("tools")
        temperature = float(body.get("temperature", 0.0) or 0.0)
        top_p = float(body.get("top_p", 1.0) or 1.0)
        top_k = body.get("top_k")
        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 2048)
        ct_kwargs = body.get("chat_template_kwargs") or {}
        enable_thinking = bool(ct_kwargs.get("enable_thinking", default_enable_thinking))

        try:
            norm_msgs, images = normalize_messages(messages)
            prompt = processor.apply_chat_template(
                norm_msgs,
                tools=tools if tools else None,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Template/message error: {exc}") from exc

        t_req = time.perf_counter()
        with infer_lock:
            proc_kwargs: dict[str, Any] = {"text": [prompt], "return_tensors": "pt"}
            if images:
                proc_kwargs["images"] = images
            inputs = processor(**proc_kwargs).to(device)
            prompt_len = int(inputs["input_ids"].shape[1])
            if prompt_len > max_model_len:
                raise HTTPException(
                    status_code=400,
                    detail=f"Prompt length {prompt_len} exceeds max_model_len {max_model_len}",
                )

            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": min(max_tokens, max(64, max_model_len - prompt_len)),
                "do_sample": temperature > 1e-5,
            }
            if temperature > 1e-5:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = top_p
                if top_k is not None:
                    gen_kwargs["top_k"] = int(top_k)

            with torch.inference_mode():
                out_ids = model.generate(**inputs, **gen_kwargs)

            new_ids = out_ids[0, prompt_len:].detach().cpu()
            completion_len = int(new_ids.shape[0])
            raw_text = processor.decode(new_ids, skip_special_tokens=False)
            del inputs, out_ids
            if torch.cuda.is_available() and torch.cuda.memory_reserved(device) > 30_000_000_000:
                torch.cuda.empty_cache()

        elapsed = time.perf_counter() - t_req
        visible, reasoning, tool_calls = parse_qwen_response(raw_text)
        finish_reason = "tool_calls" if tool_calls else ("length" if completion_len >= gen_kwargs["max_new_tokens"] else "stop")
        msg_payload: dict[str, Any] = {"role": "assistant", "content": visible}
        if tool_calls:
            msg_payload["tool_calls"] = tool_calls
        if reasoning:
            msg_payload["reasoning_content"] = reasoning

        print(
            f"[serve_torch_vlm] prompt={prompt_len} comp={completion_len} imgs={len(images)} "
            f"calls={len(tool_calls)} {elapsed:.2f}s",
            flush=True,
        )
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": served_model_name,
            "choices": [{
                "index": 0,
                "message": msg_payload,
                "finish_reason": finish_reason,
            }],
            "usage": {
                "prompt_tokens": prompt_len,
                "completion_tokens": completion_len,
                "total_tokens": prompt_len + completion_len,
            },
        }

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--served-model-name", default="local-vlm")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--default-enable-thinking", action="store_true", default=False)
    args = ap.parse_args()

    app = create_app(
        args.model,
        args.served_model_name,
        args.device,
        args.max_model_len,
        default_enable_thinking=args.default_enable_thinking,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
