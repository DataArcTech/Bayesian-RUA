#!/usr/bin/env python3
"""Phase-2 Bayesian-RUA Trainer: KL-Regularized Advantage-Weighted Policy Optimization (B-AWR)
with LoRA + Exact Reference KL via adapter toggling + automatic merged HF checkpoint export.

Supports multi-GPU torchrun DDP on Qwen3.5-4B / Qwen3.5-9B (`Fast-RUA-4B-SFT` / `Fast-RUA-9B-SFT`),
preserving Fast-RUA's exact final-assistant-turn selective supervision (`logits_to_keep=positions`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("USE_HUB_KERNELS", "0")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
from pathlib import Path
import random
import sys
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from transformers import AutoModelForImageTextToText, AutoProcessor, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model

# Reuses Fast-RUA's multimodal Decisions dataset builder. Set FAST_RUA_SFT_DIR to
# Fast-RUA's `sft/` directory when running from this standalone repository.
SFT_DIR = Path(os.environ.get("FAST_RUA_SFT_DIR", Path(__file__).resolve().parent))
sys.path.insert(0, str(SFT_DIR))
from data import Decisions  # noqa: E402


class WeightedDecisions(Dataset):
    """Wraps Fast-RUA's official Decisions dataset with B-AWR weight & is_neg metadata."""

    def __init__(self, path: Path, processor, max_length: int = 32768):
        self.base = Decisions(path, processor, max_length=max_length)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> dict:
        row = self.base.row(idx)
        item = self.base[idx]
        item["weight"] = float(row.get("weight", 1.0))
        item["is_neg"] = bool(row.get("is_neg", False))
        return item


def single_collate(batch: list[dict]) -> dict:
    assert len(batch) == 1
    return batch[0]


def setup_dist(rank: int, world: int, rdzv_file: str) -> tuple[int, int, int]:
    torch.cuda.set_device(rank)
    if world > 1:
        dist.init_process_group(backend="nccl", init_method=f"file://{rdzv_file}", rank=rank, world_size=world)
    return rank, world, rank


def compute_bawr_step(
    model,
    raw_model,
    batch: dict,
    device: torch.device,
    *,
    beta_kl: float,
    lambda_neg: float,
    neg_margin: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    weight = float(batch.pop("weight", 1.0))
    is_neg = bool(batch.pop("is_neg", False))
    labels = batch.pop("labels").to(device)[0, 1:]
    inputs = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}

    positions = torch.nonzero(labels != -100, as_tuple=False).flatten()
    targets = labels[positions]

    # 1) Exact reference policy logits FIRST via LoRA adapter disable so its transient
    # activations are freed before the training forward pass builds the autograd graph!
    with torch.no_grad(), raw_model.disable_adapter():
        ref_out = raw_model(**inputs, use_cache=False, logits_to_keep=positions)
        ref_log_probs = F.log_softmax(ref_out.logits[0].float(), dim=-1)
        del ref_out

    # 2) Policy forward pass with gradient checkpointing
    outputs = model(**inputs, use_cache=False, logits_to_keep=positions)
    logits = outputs.logits[0].float()  # [T_sup, V]
    log_probs = F.log_softmax(logits, dim=-1)

    if not is_neg:
        ce = F.nll_loss(log_probs, targets, reduction="mean")
        # Exact forward KL(pi_theta || pi_ref) on supervised action tokens
        kl = F.kl_div(ref_log_probs, log_probs, log_target=True, reduction="batchmean")
        loss = weight * ce + beta_kl * kl
        metrics = {
            "ce": float(ce.detach().item()),
            "kl": float(kl.detach().item()),
            "neg_loss": 0.0,
            "n_tok": float(len(targets)),
            "is_neg": 0.0,
        }
    else:
        # Bounded hinge margin penalty on repeated empty-grasp / blocked loop turns
        tok_logp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1).mean()
        tok_ref = ref_log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1).mean()
        neg_loss = F.relu(tok_logp - tok_ref + neg_margin)
        kl = F.kl_div(ref_log_probs, log_probs, log_target=True, reduction="batchmean")
        loss = lambda_neg * neg_loss + beta_kl * kl
        metrics = {
            "ce": 0.0,
            "kl": float(kl.detach().item()),
            "neg_loss": float(neg_loss.detach().item()),
            "n_tok": float(len(targets)),
            "is_neg": 1.0,
        }
    return loss, metrics


@torch.no_grad()
def evaluate(model, raw_model, loader: DataLoader, device: torch.device, world: int) -> dict[str, float]:
    model.eval()
    tot_nll = 0.0
    tot_kl = 0.0
    tot_tok = 0.0
    for batch in loader:
        b = dict(batch)
        b.pop("weight", None)
        b.pop("is_neg", None)
        labels = b.pop("labels").to(device)[0, 1:]
        inputs = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
        positions = torch.nonzero(labels != -100, as_tuple=False).flatten()
        targets = labels[positions]
        out = raw_model(**inputs, use_cache=False, logits_to_keep=positions)
        lp = F.log_softmax(out.logits[0].float(), dim=-1)
        with raw_model.disable_adapter():
            ref = raw_model(**inputs, use_cache=False, logits_to_keep=positions)
            rlp = F.log_softmax(ref.logits[0].float(), dim=-1)
        nll = F.nll_loss(lp, targets, reduction="sum").item()
        kl = F.kl_div(rlp, lp, log_target=True, reduction="sum").item()
        tot_nll += nll
        tot_kl += kl
        tot_tok += len(targets)
    t = torch.tensor([tot_nll, tot_kl, tot_tok], dtype=torch.float64, device=device)
    if world > 1:
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    denom = max(t[2].item(), 1.0)
    model.train()
    return {"val_nll": round(t[0].item() / denom, 5), "val_kl": round(t[1].item() / denom, 5), "val_tokens": int(t[2].item())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Base Fast-RUA SFT checkpoint path")
    ap.add_argument("--data-dir", type=Path, required=True, help="Dir containing train.jsonl & val.jsonl")
    ap.add_argument("--output-dir", type=Path, required=True, help="Logs & adapter output dir")
    ap.add_argument("--merged-output", type=Path, required=True, help="Merged ready-to-serve HF checkpoint dir")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument(
        "--target-modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        help="Comma-separated LoRA target linear modules (use q_proj,k_proj,v_proj,o_proj for 27B+ low-VRAM)",
    )
    ap.add_argument("--beta-kl", type=float, default=0.05)
    ap.add_argument("--lambda-neg", type=float, default=0.15)
    ap.add_argument("--neg-margin", type=float, default=0.5)
    ap.add_argument("--max-length", type=int, default=32768)
    ap.add_argument("--nproc", type=int, default=1, help="Number of local GPUs for mp.spawn NCCL DDP")
    ap.add_argument("--keep-adapter", action="store_true", help="Keep intermediate LoRA adapter ckpt alongside merged safetensors")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rdzv_file = f"/tmp/bawr_rdzv_{os.getpid()}"
    if os.path.exists(rdzv_file):
        os.remove(rdzv_file)
    if args.nproc > 1:
        mp.spawn(train_worker, args=(args.nproc, rdzv_file, args), nprocs=args.nproc, join=True)
    else:
        train_worker(0, 1, rdzv_file, args)
    if os.path.exists(rdzv_file):
        os.remove(rdzv_file)


def train_worker(rank: int, world: int, rdzv_file: str, args: argparse.Namespace) -> None:
    rank, world, local_rank = setup_dist(rank, world, rdzv_file)
    device = torch.device(f"cuda:{local_rank}")
    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)

    if rank == 0:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        print(f"[B-AWR] Starting Phase 2 training: model={args.model} world={world} epochs={args.epochs} lr={args.lr} kl={args.beta_kl}", flush=True)

    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    base_model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
    )
    base_model.config.use_cache = False
    # Freeze vision encoder (aligned with official Fast-RUA SFT)
    for n, p in base_model.named_parameters():
        if "visual" in n:
            p.requires_grad = False

    target_modules = [m.strip() for m in args.target_modules.split(",") if m.strip()]
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    raw_model = get_peft_model(base_model, lora_cfg).to(device)
    raw_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    raw_model.enable_input_require_grads()
    raw_model.train()
    if rank == 0:
        raw_model.print_trainable_parameters()

    model = DDP(raw_model, device_ids=[local_rank], find_unused_parameters=False) if world > 1 else raw_model

    train_ds = WeightedDecisions(args.data_dir / "train.jsonl", processor, max_length=args.max_length)
    val_ds = WeightedDecisions(args.data_dir / "val.jsonl", processor, max_length=args.max_length)

    train_sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank, shuffle=True, seed=args.seed) if world > 1 else None
    val_sampler = DistributedSampler(val_ds, num_replicas=world, rank=rank, shuffle=False) if world > 1 else None

    train_loader = DataLoader(train_ds, batch_size=1, sampler=train_sampler, shuffle=(train_sampler is None),
                              collate_fn=single_collate, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=1, sampler=val_sampler, shuffle=False,
                            collate_fn=single_collate, num_workers=1)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    steps_per_epoch = max(1, math.ceil(len(train_loader) / args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(2, int(0.08 * total_steps))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    # Initial baseline validation before training
    init_val = evaluate(model, raw_model, val_loader, device, world)
    if rank == 0:
        print(f"[B-AWR] Step 0 (Init) {init_val}", flush=True)
        with (args.output_dir / "metrics.jsonl").open("w", encoding="utf-8") as mf:
            mf.write(json.dumps({"step": 0, "epoch": 0.0, **init_val}) + "\n")

    global_step = 0
    t0 = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        acc_ce, acc_kl, acc_neg, acc_pos_n, acc_neg_n = 0.0, 0.0, 0.0, 0, 0

        for step_idx, batch in enumerate(train_loader, start=1):
            sync_now = (step_idx % args.grad_accum == 0) or (step_idx == len(train_loader))
            ctx = model.no_sync() if (world > 1 and not sync_now) else torch.enable_grad()
            with ctx:
                loss, m = compute_bawr_step(
                    model, raw_model, batch, device,
                    beta_kl=args.beta_kl, lambda_neg=args.lambda_neg, neg_margin=args.neg_margin,
                )
                (loss / args.grad_accum).backward()
            if m["is_neg"] > 0.5:
                acc_neg += m["neg_loss"]
                acc_neg_n += 1
            else:
                acc_ce += m["ce"]
                acc_pos_n += 1
            acc_kl += m["kl"]

            if sync_now:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % 5 == 0:
                    torch.cuda.empty_cache()

                if rank == 0 and (global_step % 5 == 0 or global_step == total_steps):
                    rec = {
                        "step": global_step,
                        "epoch": round(epoch - 1 + step_idx / len(train_loader), 3),
                        "lr": round(scheduler.get_last_lr()[0], 8),
                        "ce": round(acc_ce / max(acc_pos_n, 1), 4),
                        "kl": round(acc_kl / max(acc_pos_n + acc_neg_n, 1), 5),
                        "neg_loss": round(acc_neg / max(acc_neg_n, 1), 4) if acc_neg_n else 0.0,
                        "grad_norm": round(grad_norm, 3),
                        "elapsed_s": round(time.monotonic() - t0, 1),
                    }
                    print(f"[B-AWR] {rec}", flush=True)
                    with (args.output_dir / "metrics.jsonl").open("a", encoding="utf-8") as mf:
                        mf.write(json.dumps(rec) + "\n")
                acc_ce, acc_kl, acc_neg, acc_pos_n, acc_neg_n = 0.0, 0.0, 0.0, 0, 0

        val_res = evaluate(model, raw_model, val_loader, device, world)
        if rank == 0:
            rec = {"step": global_step, "epoch": float(epoch), **val_res, "elapsed_s": round(time.monotonic() - t0, 1)}
            print(f"[B-AWR] Epoch {epoch} Val: {rec}", flush=True)
            with (args.output_dir / "metrics.jsonl").open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")

    if world > 1:
        dist.barrier()

    # Free DDP & optimizer GPU buffers before CPU merge (prevents OOM on 27B+)
    del model, optimizer, scheduler
    torch.cuda.empty_cache()

    if rank == 0:
        if args.keep_adapter:
            print(f"[B-AWR] Saving LoRA adapter -> {args.output_dir / 'adapter'}", flush=True)
            raw_model.save_pretrained(args.output_dir / "adapter")
        print(f"[B-AWR] Merging LoRA on CPU into bf16 HF checkpoint -> {args.merged_output}", flush=True)
        raw_model = raw_model.to("cpu")
        torch.cuda.empty_cache()
        args.merged_output.mkdir(parents=True, exist_ok=True)
        merged = raw_model.merge_and_unload()
        merged.save_pretrained(args.merged_output, safe_serialization=True, max_shard_size="10GB")
        processor.save_pretrained(args.merged_output)
        print(f"[B-AWR] DONE in {time.monotonic() - t0:.1f}s! Merged checkpoint ready at {args.merged_output}", flush=True)

    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
