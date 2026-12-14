#!/usr/bin/env python3
"""Export Phase-2 Bayesian-RUA online rollouts into an Advantage-Weighted RL (B-AWR) dataset.

Strictly enforces train/test seed isolation (never touches held-out evaluation seeds 0, 1, 2),
reuses Fast-RUA's exact multimodal tool-call SFT schema, computes group-relative GRPO/ReST-EM
advantage weights per (task, regime), and optionally extracts bounded negative-contrast loop turns
from failed episodes.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import random
import sys

# Reuses Fast-RUA's multimodal SFT exporter. Point FAST_RUA_ROOT at a Fast-RUA checkout
# (defaults to the directory containing this script if vendored inside Fast-RUA/sft).
ROOT = Path(__file__).resolve().parents[1]
FAST_RUA_ROOT = Path(os.environ.get("FAST_RUA_ROOT", ROOT))
sys.path.insert(0, str(FAST_RUA_ROOT / "sft" / "scripts"))
from export_episodes_to_sft import ImageStore, export_episode  # noqa: E402


def count_empty_grasps(ep_dir: Path) -> int:
    cells_path = ep_dir / "cells.jsonl"
    if not cells_path.is_file():
        return 0
    cnt = 0
    for line in cells_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        c = json.loads(line)
        out = (c.get("output") or c.get("stdout") or "").lower()
        if "closed fully (empty" in out:
            cnt += 1
    return cnt


def is_repeated_failure_turn(row: dict) -> bool:
    """Identify turns immediately following an empty grasp / blocked move / M-open alert."""
    msgs = row.get("messages") or []
    if len(msgs) < 4:
        return False
    prev = msgs[-2]
    if prev.get("role") != "tool":
        return False
    content = prev.get("content")
    if isinstance(content, list):
        txt = " ".join(str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text")
    else:
        txt = str(content or "")
    low = txt.lower()
    return (
        "closed fully (empty" in low
        or "move: blocked" in low
        or "m-open" in low
        or "fail_streak=2" in low
        or "fail_streak=3" in low
    )


def discover_episodes(roots: list[Path], forbid_seeds: set[int]) -> list[tuple[str, Path, dict]]:
    found: list[tuple[str, Path, dict]] = []
    for root in roots:
        for res_path in sorted(root.rglob("result.json")):
            ep_dir = res_path.parent
            try:
                res = json.loads(res_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            seed = int(res.get("seed", -1))
            if seed in forbid_seeds:
                raise RuntimeError(f"LEAKAGE GUARD TRIGGERED: found forbidden eval seed {seed} at {ep_dir}")
            # Infer regime from path (e.g. .../noisy/bayesian/<ep>)
            parts = ep_dir.parts
            regime = "unknown"
            for cand in ("clean", "noisy", "neg_drift", "hard_drift", "bias_only"):
                if cand in parts:
                    regime = cand
                    break
            found.append((regime, ep_dir, res))
    return found


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes-dir", type=Path, action="append", required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--forbid-seeds", default="0,1,2", help="Held-out eval seeds strictly excluded")
    ap.add_argument("--val-ratio", type=float, default=0.08)
    ap.add_argument("--tau", type=float, default=1.0, help="AWR temperature for exp(A / tau)")
    ap.add_argument("--max-neg-ratio", type=float, default=0.12, help="Max fraction of negative loop contrast turns")
    ap.add_argument("--images-max", type=int, default=20)
    ap.add_argument("--images-low", type=int, default=14)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    forbid = {int(s.strip()) for s in args.forbid_seeds.split(",") if s.strip()}
    eps = discover_episodes(args.episodes_dir, forbid)
    if not eps:
        raise SystemExit("No episodes found!")

    # Compute GRPO / ReST-EM episode rewards grouped by (task, regime)
    group_rewards: dict[tuple[str, str], list[float]] = defaultdict(list)
    ep_rewards: dict[Path, float] = {}
    for regime, ep_dir, res in eps:
        task = str(res.get("task", "unknown"))
        succ = bool(res.get("success", False))
        step = float(res.get("step") or 0)
        limit = max(float(res.get("step_limit") or 300), 1.0)
        empties = count_empty_grasps(ep_dir)
        r = (1.0 + 0.35 * max(0.0, 1.0 - step / limit)) if succ else 0.0
        r -= 0.12 * min(empties, 5)
        ep_rewards[ep_dir] = r
        group_rewards[(task, regime)].append(r)

    group_stats: dict[tuple[str, str], tuple[float, float]] = {}
    for k, vals in group_rewards.items():
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / max(len(vals), 1)
        group_stats[k] = (mean, math.sqrt(var))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    store = ImageStore(args.output_dir)
    export_stats: Counter = Counter()

    pos_by_ep: list[tuple[str, list[dict]]] = []
    neg_rows: list[dict] = []
    regime_counts: Counter = Counter()

    for idx, (regime, ep_dir, res) in enumerate(eps):
        task = str(res.get("task", "unknown"))
        succ = bool(res.get("success", False))
        mean_r, std_r = group_stats[(task, regime)]
        adv = (ep_rewards[ep_dir] - mean_r) / (std_r + 0.05)

        if succ:
            ep_id, rows = export_episode(
                ep_dir, idx, store,
                include_failed=False,
                keep_action_errors=False,
                images_max=args.images_max,
                images_low=args.images_low,
                stats=export_stats,
            )
            if not rows:
                continue
            # Advantage-weighted ReST-EM weight; boost degraded regimes slightly to strengthen robustness
            regime_boost = 1.25 if regime in ("noisy", "neg_drift", "hard_drift") else 1.0
            w = max(0.6, min(2.5, math.exp(adv / max(args.tau, 1e-3)) * regime_boost))
            for r in rows:
                r["weight"] = round(w, 4)
                r["is_neg"] = False
                r["regime"] = regime
                r["advantage"] = round(adv, 4)
                r["reward"] = round(ep_rewards[ep_dir], 4)
            pos_by_ep.append((ep_id, rows))
            regime_counts[f"pos_ep_{regime}"] += 1
            regime_counts[f"pos_turns_{regime}"] += len(rows)
        else:
            # Extract ONLY repeated failure / loop turns from failed episodes for bounded hinge contrast
            _, rows = export_episode(
                ep_dir, idx, store,
                include_failed=True,
                keep_action_errors=True,
                images_max=args.images_max,
                images_low=args.images_low,
                stats=export_stats,
            )
            loop_turns = [r for ti, r in enumerate(rows) if ti >= 3 and is_repeated_failure_turn(r)]
            for r in loop_turns[:2]:  # cap at 2 loop turns per failed episode
                r["weight"] = 1.0
                r["is_neg"] = True
                r["regime"] = regime
                r["advantage"] = round(adv, 4)
                r["reward"] = round(ep_rewards[ep_dir], 4)
                neg_rows.append(r)

    rng = random.Random(args.seed)
    rng.shuffle(pos_by_ep)
    n_val_ep = max(1, int(round(len(pos_by_ep) * args.val_ratio)))
    val_eps = pos_by_ep[:n_val_ep]
    train_eps = pos_by_ep[n_val_ep:]

    train_pos = [r for _, rows in train_eps for r in rows]
    val_rows = [r for _, rows in val_eps for r in rows]

    # Cap negative contrast rows cleanly
    rng.shuffle(neg_rows)
    max_neg = int(len(train_pos) * args.max_neg_ratio)
    train_neg = neg_rows[:max_neg]
    train_rows = train_pos + train_neg
    rng.shuffle(train_rows)

    def write_jsonl(path: Path, rows: list[dict]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    write_jsonl(args.output_dir / "train.jsonl", train_rows)
    write_jsonl(args.output_dir / "val.jsonl", val_rows)

    summary = {
        "total_episodes_scanned": len(eps),
        "successful_episodes_exported": len(pos_by_ep),
        "train_episodes": len(train_eps),
        "val_episodes": len(val_eps),
        "train_pos_turns": len(train_pos),
        "train_neg_loop_turns": len(train_neg),
        "train_total_turns": len(train_rows),
        "val_turns": len(val_rows),
        "unique_images": len(store.seen),
        "forbidden_eval_seeds": sorted(forbid),
        "regime_counts": dict(sorted(regime_counts.items())),
        "export_stats": dict(sorted(export_stats.items())),
    }
    (args.output_dir / "dataset_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
