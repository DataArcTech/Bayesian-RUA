"""Paired evaluation runner for PyRUA-Lean (official main-branch cells harness) vs.
Bayesian-PyRUA-Lean (zero-training Phase 1 plug-in) using open-weight PyRUA-Lean-Coder-v0.1-4B.

Runs official ``LiberoRobot``, ``ArmToolkit``, ``build_prompt(..., primitives="no-vla")``,
and ``run_openai_agent`` over our standalone ``DirectLiberoBackend`` with identical seeded
``PerceptionPerturber`` presets (clean / noisy / hard_drift).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

# Ensure PyRUA-Lean and the Bayesian-RUA core package are importable.
#   - Install PyRUA-Lean or set PYRUA_LEAN_SRC to its `src/` directory.
#   - Install Bayesian-RUA (`pip install -e .`) or set BAYESIAN_RUA_ROOT.
for _cand in (
    os.environ.get("PYRUA_LEAN_SRC"),
    os.environ.get("BAYESIAN_RUA_ROOT"),
    str(Path(__file__).resolve().parents[1] / "src"),
    str(Path(__file__).resolve().parents[1]),
    str(Path(__file__).resolve().parents[2]),
):
    if _cand and os.path.isdir(_cand) and _cand not in sys.path:
        sys.path.insert(0, _cand)

from pyrualean._backend import Ledger
from pyrualean.arms import ArmToolkit
from pyrualean.hosts.direct_libero import PERTURBATION_PRESETS, DirectLiberoBackend
from pyrualean.libero import LiberoRobot
from pyrualean.openai_runtime import run_openai_agent
from pyrualean.play import build_prompt
from pyrualean.robots import get_adapter
from bayesian_rua.mda import PerceptionPerturber


def run_one_episode(
    *,
    suite: str,
    task_index: int,
    seed: int,
    mode: str,
    preset: str,
    base_url: str,
    model: str,
    sam3_url: str,
    pi05_url: str | None,
    out_dir: Path,
    max_turns: int = 25,
    budget_s: float = 600.0,
    temperature: float = 0.7,
    max_tokens: int = 2048,
    high_res: int = 512,
    primitives: str = "full",
    enable_thinking: bool = True,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    workspace = out_dir / "workspace"
    if workspace.exists():
        shutil.rmtree(workspace)
    workspace.mkdir(parents=True, exist_ok=True)

    depth_bias_m, depth_noise_m, sam3_drop_prob = PERTURBATION_PRESETS[preset]
    if preset.endswith("_signed"):
        # Deterministic symmetric sign assignment across (task_index, seed): half +bias, half -bias
        sign = 1.0 if ((task_index + seed) % 2 == 0) else -1.0
        depth_bias_m = sign * abs(depth_bias_m)
    perturber = PerceptionPerturber(
        depth_bias_m=depth_bias_m,
        depth_noise_m=depth_noise_m,
        sam3_drop_prob=sam3_drop_prob,
        episode_seed=seed,
        task_name=f"{suite}:{task_index}",
    )

    started = time.perf_counter()
    prev_cwd = os.getcwd()
    ledger = Ledger()
    backend: DirectLiberoBackend | None = None
    record: dict[str, Any] = {
        "suite": suite,
        "task_index": task_index,
        "seed": seed,
        "mode": mode,
        "preset": preset,
        "model": model,
        "primitives": primitives,
        "success": False,
        "status": "error",
        "error": None,
        "tool_turns": 0,
        "calls": 0,
        "stateful_calls": 0,
        "env_steps": 0,
        "wall_s": 0.0,
        "bayesian": {},
    }

    try:
        backend = DirectLiberoBackend(
            suite=suite,
            task_index=task_index,
            seed=seed,
            sam3_url=sam3_url,
            pi05_url=pi05_url,
            high_res=high_res,
            perturber=perturber,
            bayesian_enabled=(mode == "bayesian"),
            out_dir=out_dir,
        )
        card = backend.dump_card(out_dir)
        record["task_language"] = card.task_language

        adapter = get_adapter("libero")
        robo = LiberoRobot(backend, ledger=ledger, primitives=primitives)
        arm_toolkit = ArmToolkit(
            robo,
            arm="cells",
            workspace=workspace,
            max_programs=None,
            program_timeout_s=budget_s,
            images="on-demand",
            feedback="pure",
            max_turns=max_turns,
        )
        prompt = build_prompt(
            "cells",
            card,
            budget_s=int(budget_s),
            max_programs=None,
            images="on-demand",
            feedback="pure",
            guides=False,
            budget_mode="calls",
            adapter=adapter,
            primitives=primitives,
        )
        # Note actual high_res if different from docstring's 1024 so pixel indices stay consistent
        if high_res != 1024:
            prompt = prompt.replace("1024x1024", f"{high_res}x{high_res}")
        if primitives == "no-vla":
            prompt += (
                "\n\n## Scripted grasp checklist (no-VLA mode)\n"
                "- To pick an object without a VLA skill: (1) approach above it with `gripper=-1` (open), "
                "e.g. `[x, y, z + 0.12]`; (2) descend onto the object with `gripper=-1` (keep gripper OPEN while descending!); "
                "(3) call `robo.set_gripper(+1, steps=10)` to close on the object; "
                "(4) lift vertically to `[x, y, z + 0.15]` with `gripper=+1` and check `robo.state().gripper_opening` "
                "(0.01–0.05 means grasped, <0.006 means missed — re-open and retry).\n"
                "- For wide bowls/mugs, grasp the rim (offset ~4.5 cm from center) rather than the empty interior.\n"
                "- Never close the gripper before descending onto the object; keep Python cells concise and use `max_steps=40` for `move_to`.\n"
            )
        (out_dir / "prompt.txt").write_text(prompt, encoding="utf-8")

        os.chdir(workspace)
        gen = run_openai_agent(
            prompt,
            list(card.images.values()),
            arm_toolkit,
            model=model,
            base_url=base_url,
            api_key="none",
            max_turns=max_turns,
            budget_s=budget_s,
            out_dir=out_dir,
            arm="cells",
            temperature=temperature,
            max_tokens=max_tokens,
            extra_body={
                "top_p": 0.95,
                "top_k": 20,
                "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
            },
            tool_choice="required",
            image_max_side=0,
            nudges=2,
            retries=3,
            request_timeout_s=300.0,
            on_timeout=lambda: robo._stop_episode("timeout"),
            should_stop=lambda: backend.solved(),
        )
        record["generation"] = gen
        record["status"] = str(gen.get("status", "completed"))
        record["success"] = bool(backend.solved())
        record["tool_turns"] = len(arm_toolkit.turns)
        record["calls"] = len(ledger)
        record["stateful_calls"] = int(ledger.stateful_calls())
        record["env_steps"] = int(backend.env_steps() or 0)
        record["bayesian"] = backend.bayesian_trace
        record["finish"] = getattr(arm_toolkit, "finish_payload", None) or getattr(arm_toolkit, "finished", None)
    except BaseException as exc:  # noqa: BLE001
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["status"] = "error"
    finally:
        os.chdir(prev_cwd)
        record["wall_s"] = round(time.perf_counter() - started, 2)
        ledger.write_jsonl(out_dir / "calls.jsonl")
        (out_dir / "result.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        if backend is not None:
            (out_dir / "bayesian_trace.json").write_text(
                json.dumps(backend.bayesian_trace, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            backend.close()

    return record


def parse_tasks_spec(spec: str) -> list[tuple[str, int]]:
    """Parse 'libero_spatial:0,1,2,3;libero_object:0,1,2,3' into [(suite, task_idx), ...]."""
    out: list[tuple[str, int]] = []
    for chunk in spec.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        suite, idxs = chunk.split(":", 1)
        for idx in idxs.split(","):
            idx = idx.strip()
            if idx:
                out.append((suite.strip(), int(idx)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", required=True, help="e.g. 'libero_spatial:0,1,2,3;libero_object:0,1,2,3'")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--modes", default="baseline,bayesian")
    ap.add_argument("--preset", choices=sorted(PERTURBATION_PRESETS), default="clean")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", default="pyrua-lean-coder-4b")
    ap.add_argument("--sam3-url", default="http://127.0.0.1:18300")
    ap.add_argument("--pi05-url", default="http://127.0.0.1:18310")
    ap.add_argument("--primitives", choices=["full", "no-vla"], default="full")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-turns", type=int, default=25)
    ap.add_argument("--budget-s", type=float, default=600.0)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--high-res", type=int, default=512)
    ap.add_argument("--enable-thinking", action="store_true", default=False)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--resume", action="store_true", default=True)
    args = ap.parse_args()

    task_list = parse_tasks_spec(args.tasks)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    # Build paired job list: keep (suite, task, seed) pairs adjacent
    jobs: list[tuple[str, int, int, str]] = []
    for suite, tidx in task_list:
        for seed in seeds:
            for mode in modes:
                jobs.append((suite, tidx, seed, mode))

    my_jobs = [j for i, j in enumerate(jobs) if i % args.num_shards == args.shard_idx]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[eval_bayesian_pyrua] shard {args.shard_idx}/{args.num_shards}: "
        f"{len(my_jobs)}/{len(jobs)} episodes (preset={args.preset})",
        flush=True,
    )

    for suite, tidx, seed, mode in my_jobs:
        ep_tag = f"{suite}_t{tidx}_s{seed}_{mode}"
        ep_dir = args.out_dir / ep_tag
        res_file = ep_dir / "result.json"
        if args.resume and res_file.exists():
            try:
                prev = json.loads(res_file.read_text(encoding="utf-8"))
                if prev.get("status") != "error":
                    print(
                        f"[SKIP] {ep_tag}: success={prev.get('success')} turns={prev.get('tool_turns')}",
                        flush=True,
                    )
                    continue
            except Exception:
                pass

        print(f"[RUN]  {ep_tag} (preset={args.preset}) ...", flush=True)
        rec = run_one_episode(
            suite=suite,
            task_index=tidx,
            seed=seed,
            mode=mode,
            preset=args.preset,
            base_url=args.base_url,
            model=args.model,
            sam3_url=args.sam3_url,
            pi05_url=args.pi05_url if args.primitives == "full" else None,
            out_dir=ep_dir,
            max_turns=args.max_turns,
            budget_s=args.budget_s,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            high_res=args.high_res,
            primitives=args.primitives,
            enable_thinking=args.enable_thinking,
        )
        b = rec.get("bayesian") or {}
        print(
            f"[DONE] {ep_tag}: success={rec['success']} status={rec['status']} "
            f"turns={rec['tool_turns']} calls={rec['calls']} wall={rec['wall_s']}s "
            f"bias_est={b.get('depth_bias_est_cm', 0.0)}cm err={rec.get('error')}",
            flush=True,
        )


if __name__ == "__main__":
    main()
