#!/usr/bin/env python3
"""Parallel paired evaluator for Fast-RUA (Baseline) vs Bayesian-RUA on LIBERO-PRO.

Schedules 1 episode per Fast-RUA-4B server endpoint concurrently so pure-PyTorch replicas
run with zero contention, ensures identical (task, seed, perception perturbation) pairs
across methods, supports resume, and writes paired summary JSON + Markdown tables.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from queue import Queue
from typing import Any

PRESETS: dict[str, list[str]] = {
    "smoke": [
        "libero_spatial_swap_t0",
    ],
    "core8": [
        "libero_spatial_swap_t0",
        "libero_spatial_swap_t1",
        "libero_object_swap_t0",
        "libero_object_swap_t1",
        "libero_goal_task_t0",
        "libero_goal_task_t1",
        "libero_10_task_t0",
        "libero_10_task_t1",
    ],
    "core16": [
        "libero_spatial_swap_t0",
        "libero_spatial_swap_t1",
        "libero_spatial_swap_t2",
        "libero_spatial_swap_t3",
        "libero_object_swap_t0",
        "libero_object_swap_t1",
        "libero_object_swap_t2",
        "libero_object_swap_t3",
        "libero_goal_task_t0",
        "libero_goal_task_t1",
        "libero_goal_task_t2",
        "libero_goal_task_t3",
        "libero_10_task_t0",
        "libero_10_task_t1",
        "libero_10_task_t3",
        "libero_10_task_t4",
    ],
    "robocasa_smoke": [
        "PickPlaceCounterToStove",
    ],
    "robocasa_core8": [
        "PickPlaceCounterToCabinet",
        "PickPlaceCounterToStove",
        "PickPlaceSinkToCounter",
        "PickPlaceDrawerToCounter",
        "CloseBlenderLid",
        "CloseToasterOvenDoor",
        "TurnOnMicrowave",
        "TurnOnSinkFaucet",
    ],
}

REGIMES: dict[str, dict[str, float]] = {
    "clean": {"depth_bias_m": 0.0, "depth_noise_m": 0.0, "sam3_drop_prob": 0.0},
    "noisy": {"depth_bias_m": 0.035, "depth_noise_m": 0.008, "sam3_drop_prob": 0.25},
    "hard_drift": {"depth_bias_m": 0.060, "depth_noise_m": 0.010, "sam3_drop_prob": 0.30},
    "neg_drift": {"depth_bias_m": -0.045, "depth_noise_m": 0.008, "sam3_drop_prob": 0.20},
    "bias_only": {"depth_bias_m": 0.040, "depth_noise_m": 0.005, "sam3_drop_prob": 0.0},
}


def find_result_path(run_root: Path, regime: str, method: str, task: str, seed: int) -> Path | None:
    base = run_root / regime / method
    if not base.exists():
        return None
    prefix = f"{task}_s{seed}"
    matches = sorted(
        path for path in base.glob(f"{prefix}*/result.json")
        if path.parent.name == prefix or path.parent.name.startswith((f"{prefix}-", f"{prefix}_"))
    )
    return matches[-1] if matches else None


def run_one_episode(
    *,
    bench: str,
    split: str,
    serve_py: str,
    bench_py: str,
    bench_env: str,
    harness_src: str,
    sam3_url: str,
    model: str,
    endpoint_queue: Queue,
    run_root: Path,
    regime: str,
    regime_cfg: dict[str, float],
    method: str,
    task: str,
    seed: int,
    max_turns: int,
    budget_s: int,
    force: bool,
    emit_state: bool = False,
) -> dict[str, Any]:
    rpath = find_result_path(run_root, regime, method, task, seed)
    if rpath is not None and rpath.exists() and not force:
        try:
            data = json.loads(rpath.read_text(encoding="utf-8"))
            if "success" in data and data.get("end") != "error":
                return {"regime": regime, "method": method, "task": task, "seed": seed, "cached": True, **data}
        except Exception:
            pass

    out_dir = run_root / regime / method
    out_dir.mkdir(parents=True, exist_ok=True)
    endpoint = endpoint_queue.get()
    t0 = time.monotonic()
    try:
        cmd = [
            serve_py, "-u", "-m", "rua_harness.benches.run",
            "--bench", bench,
            "--task", task,
            "--seed", str(seed),
            "--python", bench_py,
            "--env-file", bench_env,
            "--egl", "",
            "--out", str(out_dir),
            "--set", "api=openai",
            "--set", f"api_base={endpoint}",
            "--set", f"model={model}",
            "--set", f"sam3_url={sam3_url}",
            "--set", "responses=false",
            "--set", "stream=false",
            "--set", "reasoning_effort=",
            "--set", "depth=true",
            "--set", f"max_turns={max_turns}",
            "--set", f"budget_s={budget_s}",
            "--set", "images_max=20",
            "--set", "images_low=14",
            "--set", f"depth_bias_m={regime_cfg['depth_bias_m']}",
            "--set", f"depth_noise_m={regime_cfg['depth_noise_m']}",
            "--set", f"sam3_drop_prob={regime_cfg['sam3_drop_prob']}",
        ]
        if bench == "libero":
            cmd += ["--profile", "libero"]
        elif bench == "robocasa" and split:
            cmd += ["--split", split]
        if method == "bayesian":
            cmd += ["--set", "bayesian_rua=true", "--set", "bayesian_active_probe=true"]
            if emit_state:
                cmd += ["--set", "bayesian_emit_state=true"]
        elif method == "bayesian_no_probe":
            cmd += ["--set", "bayesian_rua=true", "--set", "bayesian_active_probe=false"]
            if emit_state:
                cmd += ["--set", "bayesian_emit_state=true"]
        else:
            cmd += ["--set", "bayesian_rua=false"]

        env = os.environ.copy()
        env["PYTHONPATH"] = harness_src
        env["OPENAI_API_KEY"] = env.get("OPENAI_API_KEY", "local-eval")
        env["NO_PROXY"] = "*"
        env["no_proxy"] = "*"

        log_file = out_dir / f"{task}_s{seed}.runner.log"
        with log_file.open("w", encoding="utf-8") as lf:
            proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, timeout=budget_s + 180)
        wall_s = round(time.monotonic() - t0, 1)

        rpath = find_result_path(run_root, regime, method, task, seed)
        if rpath is not None and rpath.exists():
            data = json.loads(rpath.read_text(encoding="utf-8"))
            return {"regime": regime, "method": method, "task": task, "seed": seed, "cached": False,
                    "rc": proc.returncode, "wall_s": wall_s, **data}
        return {"regime": regime, "method": method, "task": task, "seed": seed, "cached": False,
                "rc": proc.returncode, "wall_s": wall_s, "success": False, "end": "missing_result"}
    finally:
        endpoint_queue.put(endpoint)


def summarize(records: list[dict[str, Any]], regimes: list[str], methods: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {"by_regime": {}}
    for reg in regimes:
        reg_recs = [r for r in records if r["regime"] == reg]
        reg_summary: dict[str, Any] = {"methods": {}, "paired": {}}
        for m in methods:
            m_recs = [r for r in reg_recs if r["method"] == m]
            n = len(m_recs)
            succ = sum(1 for r in m_recs if r.get("success"))
            turns = [float(r.get("turns", 0)) for r in m_recs]
            steps = [float(r.get("step") or 0) for r in m_recs]
            secs = [float(r.get("seconds") or r.get("wall_s") or 0) for r in m_recs]
            probes = [int((r.get("bayesian") or {}).get("active_probes_used", 0)) for r in m_recs]
            m_opens = [int((r.get("bayesian") or {}).get("m_open_triggers", 0)) for r in m_recs]
            bias_ests = [
                float(((r.get("bayesian") or {}).get("calibrator") or {}).get("global_mu_cm", 0.0))
                for r in m_recs
                if int(((r.get("bayesian") or {}).get("calibrator") or {}).get("global_n", 0)) > 0
            ]
            reg_summary["methods"][m] = {
                "n": n,
                "successes": succ,
                "sr": round(100.0 * succ / max(n, 1), 1),
                "mean_turns": round(sum(turns) / max(n, 1), 2),
                "mean_steps": round(sum(steps) / max(n, 1), 1),
                "mean_s": round(sum(secs) / max(n, 1), 1),
                "mean_active_probes": round(sum(probes) / max(n, 1), 2),
                "total_m_open": sum(m_opens),
                "calibrated_episodes": len(bias_ests),
                "mean_est_bias_cm": round(sum(bias_ests) / len(bias_ests), 2) if bias_ests else None,
            }
        if "baseline" in methods and "bayesian" in methods:
            b_map = {(r["task"], r["seed"]): bool(r.get("success")) for r in reg_recs if r["method"] == "baseline"}
            y_map = {(r["task"], r["seed"]): bool(r.get("success")) for r in reg_recs if r["method"] == "bayesian"}
            keys = sorted(set(b_map) & set(y_map))
            both_pass = [k for k in keys if b_map[k] and y_map[k]]
            bayes_only = [k for k in keys if (not b_map[k]) and y_map[k]]
            base_only = [k for k in keys if b_map[k] and (not y_map[k])]
            both_fail = [k for k in keys if (not b_map[k]) and (not y_map[k])]
            reg_summary["paired"] = {
                "n_pairs": len(keys),
                "both_pass": len(both_pass),
                "bayesian_only_win": len(bayes_only),
                "baseline_only_win": len(base_only),
                "both_fail": len(both_fail),
                "delta_sr_pp": round(100.0 * (len(bayes_only) - len(base_only)) / max(len(keys), 1), 1),
                "bayesian_win_cases": [f"{t}_s{s}" for t, s in bayes_only],
                "baseline_win_cases": [f"{t}_s{s}" for t, s in base_only],
            }
        out["by_regime"][reg] = reg_summary
    return out


def format_markdown(summary: dict[str, Any], records: list[dict[str, Any]]) -> str:
    lines = ["# Paired Evaluation Summary: Fast-RUA vs Bayesian-RUA", ""]
    for reg, data in summary["by_regime"].items():
        lines.append(f"## Regime: `{reg}` ({REGIMES.get(reg, {})})")
        lines.append("")
        lines.append("| Method | N | Success | SR (%) | Mean Turns | Mean Steps | Mean Time (s) | Active Probes | Est. Bias (cm) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m, st in data["methods"].items():
            bias_str = f"{st['mean_est_bias_cm']:+.2f} (n={st['calibrated_episodes']})" if st["mean_est_bias_cm"] is not None else "—"
            lines.append(
                f"| `{m}` | {st['n']} | {st['successes']} | **{st['sr']:.1f}%** | {st['mean_turns']:.2f} | "
                f"{st['mean_steps']:.1f} | {st['mean_s']:.1f} | {st['mean_active_probes']:.2f} | {bias_str} |"
            )
        if data.get("paired"):
            p = data["paired"]
            lines.append("")
            lines.append(
                f"- **Paired ({p['n_pairs']} pairs)**: Both Pass={p['both_pass']}, "
                f"**Bayesian-only Win={p['bayesian_only_win']}** (`{p['bayesian_win_cases']}`), "
                f"Baseline-only Win={p['baseline_only_win']} (`{p['baseline_win_cases']}`), "
                f"Both Fail={p['both_fail']}, **ΔSR = {p['delta_sr_pp']:+.1f} pp**"
            )
        lines.append("")
    lines.append("## Per-Episode Breakdown")
    lines.append("")
    lines.append("| Regime | Task | Seed | Method | Success | End | Turns | Steps | Time (s) | Probes | Bias Est (cm) |")
    lines.append("|---|---|---:|---|---|---|---:|---:|---:|---:|---:|")
    for r in sorted(records, key=lambda x: (x["regime"], x["task"], x["seed"], x["method"])):
        b = r.get("bayesian") or {}
        cal = b.get("calibrator") or {}
        bias = f"{cal.get('global_mu_cm', 0.0):+.2f}" if cal.get("global_n", 0) > 0 else "—"
        lines.append(
            f"| {r['regime']} | {r['task']} | {r['seed']} | {r['method']} | "
            f"{'PASS' if r.get('success') else 'FAIL'} | {r.get('end')} | {r.get('turns', 0)} | "
            f"{r.get('step', 0)} | {r.get('seconds', r.get('wall_s', 0))} | {b.get('active_probes_used', 0)} | {bias} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="libero", choices=("libero", "robocasa"))
    ap.add_argument("--split", default="pretrain50", help="RoboCasa split (pretrain50 or pretrain)")
    ap.add_argument("--preset", default="core8", choices=sorted(PRESETS))
    ap.add_argument("--tasks", default="", help="Comma-separated override task list")
    ap.add_argument("--seeds", default="0", help="Comma-separated seeds")
    ap.add_argument("--regimes", default="clean,noisy", help="Comma-separated regimes")
    ap.add_argument("--methods", default="baseline,bayesian", help="Comma-separated methods")
    ap.add_argument("--endpoints", default="http://127.0.0.1:18080/v1,http://127.0.0.1:18081/v1,http://127.0.0.1:18082/v1,http://127.0.0.1:18083/v1")
    ap.add_argument("--sam3-url", default="http://127.0.0.1:18300")
    ap.add_argument("--model", default="fast-rua-4b")
    ap.add_argument("--serve-py", default="python3", help="Python interpreter inside the Fast-RUA harness environment")
    ap.add_argument("--libero-py", default="python3", help="Python interpreter for the LIBERO-PRO benchmark environment")
    ap.add_argument("--libero-env", default="./envs/libero-pro/env.sh", help="Environment setup script for LIBERO-PRO")
    ap.add_argument("--robocasa-py", default="python3", help="Python interpreter for the RoboCasa benchmark environment")
    ap.add_argument("--robocasa-env", default="./envs/robocasa/bench-env.sh", help="Environment setup script for RoboCasa")
    ap.add_argument("--harness-src", default="./external/Fast-RUA/harness/src", help="Path to Fast-RUA harness/src")
    ap.add_argument("--out-dir", default="./runs/paired_eval", help="Output directory for paired episode results")
    ap.add_argument("--max-turns", type=int, default=35)
    ap.add_argument("--budget-s", type=int, default=900)
    ap.add_argument("--emit-state", action="store_true", help="Emit [BayesState] posterior telemetry every turn (Phase 2)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    bench_py = args.robocasa_py if args.bench == "robocasa" else args.libero_py
    bench_env = args.robocasa_env if args.bench == "robocasa" else args.libero_env

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else PRESETS[args.preset]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    regimes = [r.strip() for r in args.regimes.split(",") if r.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    endpoints = [e.strip() for e in args.endpoints.split(",") if e.strip()]

    run_root = Path(args.out_dir)
    run_root.mkdir(parents=True, exist_ok=True)

    q: Queue = Queue()
    for ep in endpoints:
        q.put(ep)

    jobs = []
    for reg in regimes:
        for task in tasks:
            for seed in seeds:
                for method in methods:
                    jobs.append((reg, method, task, seed))

    print(f"Launching {len(jobs)} episodes across {len(endpoints)} endpoints -> {run_root}", flush=True)
    records: list[dict[str, Any]] = []
    t_start = time.monotonic()

    with ThreadPoolExecutor(max_workers=len(endpoints)) as ex:
        fut_map = {
            ex.submit(
                run_one_episode,
                bench=args.bench,
                split=args.split,
                serve_py=args.serve_py,
                bench_py=bench_py,
                bench_env=bench_env,
                harness_src=args.harness_src,
                sam3_url=args.sam3_url,
                model=args.model,
                endpoint_queue=q,
                run_root=run_root,
                regime=reg,
                regime_cfg=REGIMES[reg],
                method=method,
                task=task,
                seed=seed,
                max_turns=args.max_turns,
                budget_s=args.budget_s,
                force=args.force,
                emit_state=args.emit_state,
            ): (reg, method, task, seed)
            for reg, method, task, seed in jobs
        }
        done = 0
        for fut in as_completed(fut_map):
            done += 1
            rec = fut.result()
            records.append(rec)
            status = "PASS" if rec.get("success") else "FAIL"
            b = rec.get("bayesian") or {}
            cal = b.get("calibrator") or {}
            extra = f" probes={b.get('active_probes_used',0)} bias={cal.get('global_mu_cm',0.0):+.1f}cm(n={cal.get('global_n',0)})" if b else ""
            print(
                f"[{done}/{len(jobs)} | {time.monotonic()-t_start:.0f}s] {rec['regime']:5s} | {rec['method']:9s} | "
                f"{rec['task']} s{rec['seed']} -> {status} (end={rec.get('end')}, turns={rec.get('turns',0)}, "
                f"steps={rec.get('step',0)}, s={rec.get('seconds',rec.get('wall_s',0))}{extra})",
                flush=True,
            )
            # Incrementally persist summary after every completed episode
            summ = summarize(records, regimes, methods)
            (run_root / "summary.json").write_text(json.dumps({"summary": summ, "records": records}, indent=2), encoding="utf-8")
            (run_root / "summary.md").write_text(format_markdown(summ, records), encoding="utf-8")

    print("\n" + format_markdown(summarize(records, regimes, methods), records), flush=True)


if __name__ == "__main__":
    main()
