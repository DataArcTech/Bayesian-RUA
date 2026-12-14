"""Standalone pure-PyTorch HTTP server for open-weight RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT.

Zero JAX / Flax / Orbax dependency: imports only ``openpi.models_pytorch`` directly and loads
``model.safetensors`` + ``physical-intelligence/libero/norm_stats.json`` + ``paligemma_tokenizer.model``.
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import io
import json
import os
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import sentencepiece
import torch
import uvicorn
from fastapi import FastAPI, Request
from PIL import Image
from safetensors.torch import load_file


def _install_openpi_lightweight_shims(openpi_src: str) -> None:
    """Expose openpi.models_pytorch without pulling in JAX/Flax."""
    if openpi_src not in sys.path:
        sys.path.insert(0, openpi_src)

    # Ensure transformers 5.x compatibility for openpi's bundled GemmaRotaryEmbedding
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
    if "default" not in ROPE_INIT_FUNCTIONS:
        def _default_rope(config, device=None, **kwargs):
            base = getattr(config, "rope_theta", 10000.0)
            dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
            inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).float().to(device) / dim))
            return inv_freq, 1.0
        ROPE_INIT_FUNCTIONS["default"] = _default_rope

    # Stub pytest (only referenced in an unused type annotation in gemma_pytorch.py)
    if "pytest" not in sys.modules:
        pt_mod = types.ModuleType("pytest")
        pt_mod.Cache = Any  # type: ignore[attr-defined]
        sys.modules["pytest"] = pt_mod

    # Lightweight openpi.models.gemma (pure Python dataclasses, zero JAX/Flax)
    openpi_pkg = types.ModuleType("openpi")
    openpi_pkg.__path__ = [str(Path(openpi_src) / "openpi")]
    sys.modules["openpi"] = openpi_pkg

    models_pkg = types.ModuleType("openpi.models")
    models_pkg.__path__ = [str(Path(openpi_src) / "openpi" / "models")]
    sys.modules["openpi.models"] = models_pkg

    shared_pkg = types.ModuleType("openpi.shared")
    shared_pkg.__path__ = [str(Path(openpi_src) / "openpi" / "shared")]
    sys.modules["openpi.shared"] = shared_pkg

    gemma_mod = types.ModuleType("openpi.models.gemma")

    @dataclasses.dataclass
    class Config:
        width: int
        depth: int
        mlp_dim: int
        num_heads: int
        num_kv_heads: int
        head_dim: int
        lora_configs: dict[str, Any] = dataclasses.field(default_factory=dict)

    def get_config(variant: str) -> Config:
        if variant == "gemma_2b":
            return Config(width=2048, depth=18, mlp_dim=16_384, num_heads=8, num_kv_heads=1, head_dim=256)
        if variant == "gemma_300m":
            return Config(width=1024, depth=18, mlp_dim=4096, num_heads=8, num_kv_heads=1, head_dim=256)
        raise ValueError(f"Unsupported gemma variant: {variant}")

    gemma_mod.Config = Config  # type: ignore[attr-defined]
    gemma_mod.get_config = get_config  # type: ignore[attr-defined]
    sys.modules["openpi.models.gemma"] = gemma_mod

    # Lightweight openpi.shared.image_tools (pure torch/PIL)
    img_mod = types.ModuleType("openpi.shared.image_tools")

    def resize_with_pad_torch(images: torch.Tensor, height: int, width: int, mode: str = "bilinear") -> torch.Tensor:
        # images: [..., H, W, C]
        orig_shape = images.shape
        h, w, c = orig_shape[-3], orig_shape[-2], orig_shape[-1]
        if h == height and w == width:
            return images
        flat = images.reshape(-1, h, w, c).permute(0, 3, 1, 2)
        ratio = max(w / width, h / height)
        nh = max(1, int(round(h / ratio)))
        nw = max(1, int(round(w / ratio)))
        resized = torch.nn.functional.interpolate(flat, size=(nh, nw), mode=mode, align_corners=False)
        pad_h = height - nh
        pad_w = width - nw
        top = pad_h // 2
        bottom = pad_h - top
        left = pad_w // 2
        right = pad_w - left
        pad_val = -1.0 if images.is_floating_point() else 0
        padded = torch.nn.functional.pad(resized, (left, right, top, bottom), mode="constant", value=pad_val)
        return padded.permute(0, 2, 3, 1).reshape(*orig_shape[:-3], height, width, c)

    img_mod.resize_with_pad_torch = resize_with_pad_torch  # type: ignore[attr-defined]
    sys.modules["openpi.shared.image_tools"] = img_mod


@dataclasses.dataclass
class _Pi05Config:
    pi05: bool = True
    paligemma_variant: str = "gemma_2b"
    action_expert_variant: str = "gemma_300m"
    action_dim: int = 32
    action_horizon: int = 10
    max_token_len: int = 200
    dtype: str = "bfloat16"


@dataclasses.dataclass
class _Observation:
    images: dict[str, torch.Tensor]
    image_masks: dict[str, torch.Tensor]
    state: torch.Tensor
    tokenized_prompt: torch.Tensor
    tokenized_prompt_mask: torch.Tensor
    token_ar_mask: torch.Tensor | None = None
    token_loss_mask: torch.Tensor | None = None


def _decode_png_b64(b64: str) -> np.ndarray:
    raw = base64.b64decode(b64)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    if img.size != (224, 224):
        img = img.resize((224, 224), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


class Pi05Engine:
    def __init__(self, checkpoint_dir: str, openpi_src: str, device: str = "cuda:0") -> None:
        _install_openpi_lightweight_shims(openpi_src)
        from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

        ckpt = Path(checkpoint_dir)
        self.device = torch.device(device)
        self.cfg = _Pi05Config()

        # Load norm_stats
        ns_path = ckpt / "physical-intelligence" / "libero" / "norm_stats.json"
        ns = json.loads(ns_path.read_text(encoding="utf-8"))["norm_stats"]
        self.state_q01 = np.asarray(ns["state"]["q01"], dtype=np.float32)
        self.state_q99 = np.asarray(ns["state"]["q99"], dtype=np.float32)
        self.act_q01 = np.asarray(ns["actions"]["q01"], dtype=np.float32)
        self.act_q99 = np.asarray(ns["actions"]["q99"], dtype=np.float32)
        self.act_mean = np.asarray(ns["actions"]["mean"], dtype=np.float32)
        self.act_std = np.asarray(ns["actions"]["std"], dtype=np.float32)

        # Load PaliGemma SentencePiece tokenizer
        tok_path = ckpt / "paligemma_tokenizer.model"
        self.sp = sentencepiece.SentencePieceProcessor(model_proto=tok_path.read_bytes())

        # Disable torch.compile inside PI0Pytorch.__init__ for clean eager execution
        os.environ["TORCH_COMPILE_DISABLE"] = "1"
        t0 = time.time()
        print(f"[pi05_server] Building PI0Pytorch and loading {ckpt / 'model.safetensors'} ...", flush=True)
        model = PI0Pytorch(self.cfg)
        sd = load_file(str(ckpt / "model.safetensors"), device="cpu")
        # Safetensors deduplicates tied weights (embed_tokens.weight <-> lm_head.weight).
        emb_key = "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
        lm_key = "paligemma_with_expert.paligemma.lm_head.weight"
        if emb_key not in sd and lm_key in sd:
            sd[emb_key] = sd[lm_key]
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(
            f"[pi05_server] Loaded state_dict: missing={len(missing)} unexpected={len(unexpected)} "
            f"(sample missing={missing[:3]})",
            flush=True,
        )
        self.model = model.to(self.device).eval()
        self.lock = threading.Lock()
        mem_gb = torch.cuda.memory_allocated(self.device) / 1e9 if torch.cuda.is_available() else 0.0
        print(f"[pi05_server] Ready in {time.time() - t0:.1f}s ({mem_gb:.2f} GB VRAM)", flush=True)

    def _tokenize(self, prompt: str, norm_state: np.ndarray | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        cleaned = prompt.strip().replace("_", " ").replace("\n", " ")
        if norm_state is not None:
            bins = np.linspace(-1.0, 1.0, 256 + 1)[:-1]
            disc = np.digitize(norm_state[:8], bins=bins) - 1
            full = f"Task: {cleaned}, State: {' '.join(map(str, disc))};\nAction: "
            ids = self.sp.encode(full, add_bos=True)
        else:
            ids = self.sp.encode(cleaned, add_bos=True) + self.sp.encode("\n")
        max_len = self.cfg.max_token_len
        if len(ids) < max_len:
            mask = [True] * len(ids) + [False] * (max_len - len(ids))
            ids = ids + [0] * (max_len - len(ids))
        else:
            ids = ids[:max_len]
            mask = [True] * max_len
        return (
            torch.tensor([ids], dtype=torch.long, device=self.device),
            torch.tensor([mask], dtype=torch.bool, device=self.device),
        )

    def predict(
        self,
        *,
        main_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        state: np.ndarray,
        prompt: str,
        num_steps: int = 5,
        use_quantiles: bool = True,
        discrete_state_input: bool = False,
        apply_absolute_actions: bool = False,
    ) -> np.ndarray:
        st_raw = np.zeros(32, dtype=np.float32)
        st_in = np.asarray(state, dtype=np.float32).reshape(-1)
        st_raw[: len(st_in)] = st_in
        st_norm = (st_raw - self.state_q01) / (self.state_q99 - self.state_q01 + 1e-6) * 2.0 - 1.0
        st_norm[len(st_in) :] = 0.0

        def _img_t(arr: np.ndarray) -> torch.Tensor:
            t = torch.from_numpy(np.ascontiguousarray(arr)).to(self.device, dtype=torch.float32)
            # NCHW [1, 3, 224, 224] in [-1, 1]
            return (t / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0)

        base_t = _img_t(main_rgb)
        wrist_t = _img_t(wrist_rgb)
        zero_t = torch.zeros_like(base_t)
        lang_ids, lang_mask = self._tokenize(prompt, st_norm if discrete_state_input else None)

        obs = _Observation(
            images={"base_0_rgb": base_t, "left_wrist_0_rgb": wrist_t, "right_wrist_0_rgb": zero_t},
            image_masks={
                "base_0_rgb": torch.tensor([True], dtype=torch.bool, device=self.device),
                "left_wrist_0_rgb": torch.tensor([True], dtype=torch.bool, device=self.device),
                "right_wrist_0_rgb": torch.tensor([False], dtype=torch.bool, device=self.device),
            },
            state=torch.from_numpy(st_norm).unsqueeze(0).to(self.device),
            tokenized_prompt=lang_ids,
            tokenized_prompt_mask=lang_mask,
        )

        with self.lock, torch.inference_mode():
            acts = self.model.sample_actions(self.device, obs, num_steps=int(num_steps))
            acts_np = acts[0].float().cpu().numpy()  # [horizon, 32]

        acts7 = acts_np[:, :7]
        if use_quantiles:
            q01, q99 = self.act_q01[:7], self.act_q99[:7]
            acts7 = (acts7 + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01
        else:
            acts7 = acts7 * (self.act_std[:7] + 1e-6) + self.act_mean[:7]

        if apply_absolute_actions:
            acts7[:, :6] = acts7[:, :6] + st_in[:6]
        return acts7.astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--openpi-src", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18310)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    engine = Pi05Engine(args.checkpoint, args.openpi_src, args.device)
    app = FastAPI(title="Standalone Pure-PyTorch Pi0.5 Server")

    @app.get("/health")
    def health():
        return {"ok": True, "device": args.device, "checkpoint": args.checkpoint}

    @app.post("/predict")
    async def predict(request: Request):
        body = await request.json()
        main_rgb = _decode_png_b64(body["main_image_b64"])
        wrist_rgb = _decode_png_b64(body["wrist_image_b64"])
        state = np.asarray(body["state"], dtype=np.float32)
        prompt = str(body["prompt"])
        num_steps = int(body.get("num_steps", 5))
        use_quantiles = bool(body.get("use_quantiles", True))
        discrete_state = bool(body.get("discrete_state_input", False))
        apply_abs = bool(body.get("apply_absolute_actions", False))
        t0 = time.perf_counter()
        acts = engine.predict(
            main_rgb=main_rgb,
            wrist_rgb=wrist_rgb,
            state=state,
            prompt=prompt,
            num_steps=num_steps,
            use_quantiles=use_quantiles,
            discrete_state_input=discrete_state,
            apply_absolute_actions=apply_abs,
        )
        return {"actions": acts.tolist(), "ms": round(1000.0 * (time.perf_counter() - t0), 1)}

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
