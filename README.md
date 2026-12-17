# Bayesian-RUA: Posterior-Guided Epistemic Control Across Robot-Use Agents

**A harness-agnostic, plug-and-play Bayesian epistemic control layer that makes Robot-Use Agents robust to RGB-D depth drift, occlusion, grasp offset, and model mismatch—without retraining, simulator ground truth, or episode resets.**

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Open-Weight Reproducible](https://img.shields.io/badge/Open--Weight-Reproducible-2ea44f)](pyproject.toml)
[![Cross-Harness](https://img.shields.io/badge/Cross--Harness-Fast--RUA%20%7C%20PyRUA--Lean-orange)](#-cross-harness-zero-training-generality-pyrua-lean)

---

## 🎬 Visual Comparison: Fast-RUA vs. Bayesian-RUA

Side-by-side rollouts on the **same task, seed, and deterministic sensor perturbation** under **Hard-Drift (`+6.0 cm` depth bias, `1.0 cm` depth noise, `30%` mask dropout)** with a **Fast-RUA-27B-RL** backbone. Left: Fast-RUA point-estimate baseline. Right: Bayesian-RUA with the zero-training Phase 1 plug-in.

| Demo | Benchmark / Task | Condition | Fast-RUA (Baseline) | Bayesian-RUA | Result |
|---|---|---|---|---|---|
| **1** | LIBERO-Goal: Put the plate on the stove | Hard-Drift `+6.0 cm` | `19 turns / 300 steps` — **FAIL** | `4 turns / 133 steps` — **PASS** | **4.8× fewer turns** |
| **2** | LIBERO-Spatial: Black bowl between plate & ramekin → plate | Hard-Drift `+6.0 cm` | `26 turns / 220 steps` — **FAIL** | `6 turns / 131 steps` — **PASS** | **4.3× fewer turns** |
| **3** | LIBERO-10 Long-Horizon: Put alphabet soup & butter in basket | Hard-Drift `+6.0 cm` | `28 turns / 520 steps` — **FAIL** | `12 turns / 312 steps` — **PASS** | **2.3× fewer turns** |

### Demo 1 — LIBERO-Goal: Put the plate on the stove

<p align="center">
  <img src="assets/gifs/demo1_libero_goal_plate_on_stove.gif" width="638" alt="Fast-RUA vs Bayesian-RUA on LIBERO-Goal plate on stove under +6.0 cm depth drift">
</p>

> **Hard-Drift (`+6.0 cm` depth bias, `1.0 cm` noise, `30%` mask dropout).** Fast-RUA loops for `19 turns / 300 steps` without recovering; Bayesian-RUA calibrates the depth bias at Step 0 and finishes in `4 turns / 133 steps`.

### Demo 2 — LIBERO-Spatial: Black bowl between plate & ramekin → plate

<p align="center">
  <img src="assets/gifs/demo2_libero_spatial_bowl_on_plate.gif" width="638" alt="Fast-RUA vs Bayesian-RUA on LIBERO-Spatial bowl on plate under +6.0 cm depth drift">
</p>

> **Hard-Drift (`+6.0 cm` depth bias, `1.0 cm` noise, `30%` mask dropout).** Fast-RUA exhausts all `26 turns / 220 steps`; Bayesian-RUA completes the pick-and-place in `6 turns / 131 steps`.

### Demo 3 — LIBERO-10 Long-Horizon: Put alphabet soup & butter in basket

<p align="center">
  <img src="assets/gifs/demo3_libero10_soup_and_butter.gif" width="638" alt="Fast-RUA vs Bayesian-RUA on LIBERO-10 soup and butter under +6.0 cm depth drift">
</p>

> **Hard-Drift (`+6.0 cm` depth bias, `1.0 cm` noise, `30%` mask dropout).** Fast-RUA stalls for `28 turns / 520 steps`; Bayesian-RUA recovers and succeeds in `12 turns / 312 steps`.

---

## Overview: A Two-Stage Epistemic Control Framework

Existing Robot-Use Agents (Fast-RUA, PyRUA-Lean / PyRUA-Coder, PEAR, OpenRUA) treat 3D perception
outputs (`robot.measure`, `robo.locate`, `back_project`) and execution feedback as deterministic
point estimates. Under realistic systematic depth drift (`+3.5–6.0 cm`), stale state, occlusion, or
grasp offset, even RL-trained flagships collapse into empty-grasp and table-jamming loops.

**Bayesian-RUA** is not another monolithic RUA architecture. It is an orthogonal, model-agnostic
posterior-guided epistemic control layer that attaches behind a thin harness adapter. It decomposes
total suboptimality into three terms—geometric calibration error, epistemic diagnosis/anti-loop
regret, and policy belief–action mismatch—and targets them in two stages:

### Stage 1 — Zero-Training Epistemic Control (Plug-and-Play)

No weight updates, no simulator ground truth, no episode resets. The adapter intercepts basic
perception and action boundaries and runs four orthogonal Bayesian primitives:

- **Step-0 1D Mixture Depth Calibration** — solves a 1D inlier–outlier mixture posterior over an
  81-point depth-bias grid using depth-free two-view geometry (automatically selecting
  `agentview ↔ wrist` or RoboCasa wide-baseline `left ↔ right`). Runs in **~40 ms**, consumes
  **0 simulation steps**, with **0.7–2.1 mm MAE** across benchmarks.
- **MDA Belief Tracking + Failure-Gated BED Active Perception** — maintains the posterior over five
  physical failure modes `P(nominal, depth_bias, occlusion, grasp_offset, blocked)`. A unified
  objective $\mathbb{E}[\Delta R] + \lambda I(H; Y_a \mid P_t) - \gamma C(a)$ selects interventions
  (active wrist-view triangulation, offset probe, kinematic escape, M-open replan). **Failure-gated
  probing** resolves the Model-Capacity × Active-Probe trade-off: aggressive probing helps small
  backbones (4B), while gating probes on failure evidence preserves Clean zero-regression for strong
  backbones (9B / 27B-RL).
- **GP-UCB Local Grasp Offset Optimization** — an RBF Gaussian Process + UCB over local 3D offsets
  `(dx, dy, dz)` with a `5 mm` failure-repulsion radius, breaking empty-grasp loops on thin rims.
- **M-Open PPC Escalation** — posterior predictive checks trigger replanning when repeated physical
  contact feedback violates the current world-model assumptions.

### Stage 2 — KL-Anchored B-AWR Post-Training (Optional)

For fine-tunable open-weight backbones, Stage 2 internalizes posterior-conditioned decision-making:

- **Native `[BayesState]` telemetry** — appends one compact structured line per turn (depth-bias
  mean ± std, failure posterior, Shannon entropy, consecutive failure count) to the tool/code
  feedback stream.
- **Exact reverse-KL anchoring** — $\beta_{\mathrm{KL}} D_{\mathrm{KL}}(\pi_\theta \| \pi_{\mathrm{ref}})$
  is computed exactly on supervised tokens with **LoRA adapter toggling** (`disable_adapter()`),
  costing zero extra model memory.
- **B-AWR + bounded hinge loop contrast** — group-relative advantage-weighted regression over
  positive trajectories on strictly disjoint training seeds (`10, 11, 12` vs. held-out `0, 1, 2`),
  plus a ReLU-hinge penalty against repeated empty-grasp / blocked loop turns that cannot collapse
  the language prior.

### Theory Snapshot

The theoretical analysis establishes, under explicit non-degeneracy assumptions:
**(1)** exponential posterior concentration and bounded-influence outlier robustness for Step-0
mixture depth calibration; **(2)** linear-rate MDA failure identification, finite-time automatic
stopping of BED active probing, and a monotone capacity threshold $p_{\mathrm{crit}}$ explaining
when failure-gating is optimal; **(3)** sublinear GP-UCB local regret and a deterministic anti-loop
bound; **(4)** a variational closed-form exponentially tilted B-AWR optimum with bidirectional KL
projection (mode-covering positive update × mode-seeking exact reverse-KL anchor), and a
performance-difference/Pinsker **safe non-degradation bound** explaining Clean zero-regression under
tight KL anchoring, plus an anti-collapse guarantee for the bounded hinge term.

**Lineage.** Bayesian-RUA extends the posterior-guided philosophy of
[**Bayesian-Agent**](https://arxiv.org/abs/2606.08348) (*Posterior-Guided Skill Evolution Across
LLM Agent Harnesses*) from discrete digital-skill reliability to continuous 3D geometric
calibration, occlusion, grasp bias, and model-mismatch uncertainty in embodied robot-use agents,
upgrading from naive Beta–Bernoulli updates to MDA belief tracking.

---

## 📊 Main Experimental Results (**1,992 Evaluated Episodes, 0 Errors**)

All evaluations are strictly paired over identical `(task, seed, perturbation)` tuples with
deterministic sensor noise/bias/dropout seeding. Zero simulator ground truth and zero episode resets
are used anywhere in Bayesian-RUA. Total: **1,776 Fast-RUA episodes + 216 PyRUA-Lean episodes = 1,992
episodes**, 0 errors.

### Fast-RUA Harness — LIBERO-PRO 3-Seed Progression (`4B / 9B / 27B-RL`)

Held-out evaluation seeds `0, 1, 2`; Phase 2 training rollouts use strictly disjoint seeds
`10, 11, 12`.

| Backbone | Regime | Pairs | Baseline (%) | Phase 1 (%) | **Phase 2 (%)** | ΔP2 vs Base | W / L | McNemar $p$ | Turns (B → P2) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **4B** | Clean (`0.0 cm`) | 48 | 58.3 ± 7.2 | 58.3 ± 3.6 | **70.8 ± 7.2** | **+12.5 pp** | 7 / 1 | 0.070 | 11.7 → 10.8 |
| **4B** | Noisy (`+3.5 cm`) | 48 | 45.8 ± 9.6 | 54.2 ± 9.6 | **68.8 ± 6.2** | **+22.9 pp** | 13 / 2 | **0.0074** | 13.2 → 10.3 |
| **4B** | Hard-Drift (`+6.0 cm`) | 24 | 25.0 ± 12.5 | 66.7 ± 19.1 | **70.8 ± 7.2** | **+45.8 pp** | 11 / 0 | **0.0010** | 14.5 → 10.8 |
| **4B** | *Degraded (Pooled)* | 72 | 38.9 | 58.3 | **69.4** | **+30.6 pp** | 24 / 2 | **< 0.001** | — |
| **9B** | Clean (`0.0 cm`) | 48 | 68.8 ± 0.0 | 68.8 ± 0.0 | **72.9 ± 3.6** | **+4.2 pp** | 2 / 0 | 0.500 | 10.1 → 10.3 |
| **9B** | Noisy (`+3.5 cm`) | 48 | 58.3 ± 3.6 | 52.1 ± 7.2 | 56.2 ± 6.2 | −2.1 pp | 5 / 6 | 1.000 | 13.3 → 11.1 |
| **9B** | Hard-Drift (`+6.0 cm`) | 24 | 54.2 ± 19.1 | 62.5 ± 0.0 | **66.7 ± 7.2** | **+12.5 pp** | 6 / 3 | 0.508 | 13.4 → 10.5 |
| **9B** | *Degraded (Pooled)* | 72 | 56.9 | 55.6 | **59.7** | **+2.8 pp** | 11 / 9 | 0.824 | — |
| **27B-RL** | Clean (`0.0 cm`) | 48 | 70.8 ± 3.6 | 68.8 ± 6.2 | **70.8 ± 3.6** | +0.0 pp | **0 / 0** | 1.000 | 10.6 → 10.7 |
| **27B-RL** | Noisy (`+3.5 cm`) | 48 | 64.6 ± 3.6 | 68.8 ± 0.0 | **70.8 ± 7.2** | **+6.2 pp** | 4 / 1 | 0.375 | 13.2 → 11.1 |
| **27B-RL** | Hard-Drift (`+6.0 cm`) | 24 | 45.8 ± 14.4 | 70.8 ± 7.2 | **79.2 ± 7.2** | **+33.3 pp** | **9 / 1** | **0.0215** | 16.4 → 10.4 |
| **27B-RL** | *Degraded (Pooled)* | 72 | 58.3 | 69.4 | **73.6** | **+15.3 pp** | 13 / 2 | **0.0074** | — |

**Highlights**

- **27B-RL Hard-Drift: `45.8% → 70.8% → 79.2%` (`+33.3 pp`)**—an all-time record on the hardest
  regime—while **Clean stays at `70.8%` with `0W/0L` strict zero regression** and Hard-Drift turns
  drop `-36.6%` (wall time `-36.4%`).
- **4B Phase 2 Hard-Drift: `25.0% → 70.8%` (`+45.8 pp`)**, matching the unmodified 6.75× larger
  `Fast-RUA-27B-RL` Clean baseline (`70.8%`) and lifting 4B degraded pooled score to `69.4%`
  (`+11.1 pp` above 27B-RL baseline).
- **Model-Capacity × Active-Probe scaling**: speculative Turn-1 probing (`v3`) degraded 9B Clean by
  `-8.3 pp`, whereas failure-gated probing (`v3.1`) restores `68.8%` Clean parity and lifts
  Hard-Drift by `+12.5 pp` over `v3`.

<p align="center">
  <img src="assets/figures/fig4_phase2_progression.png" width="920" alt="Phase 1 to Phase 2 progression across 4B, 9B, and 27B-RL on LIBERO-PRO">
</p>

### 🔁 Cross-Harness Zero-Training Generality (PyRUA-Lean)

The identical non-privileged Phase 1 core is dropped into the official **PyRUA-Lean** stateful
Python-cell harness using a **100% open-weight stack**: `PyRUA-Lean-Coder-v0.1-4B` +
`RLinf-Pi05-LIBERO-130-fullshot-SFT` + `SAM3`. **216 episodes / 108 strictly paired trials**, 3
held-out seeds, 0 errors.

| Regime | Pairs | PyRUA-Lean Base SR | **+Bayesian-RUA P1 SR** | ΔSR | W / L | Exact $p$ | Turns (B → P1) | Wall Time (B → P1) | Step-0 Bias MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean (`0.0 cm`) | 36 | 30.6% (11/36) | **41.7% (15/36)** | **+11.1 pp** | 5 / 1 | 0.2188 | 5.92 → 6.17 | 391.6s → 367.4s | 0.11 cm (36/36) |
| Noisy (`±3.5 cm`) | 36 | 25.0% (9/36) | **33.3% (12/36)** | **+8.3 pp** | 6 / 3 | 0.5078 | 6.17 → **5.58** | 432.4s → **407.4s** | 0.15 cm (36/36) |
| Hard-Drift (`±6.0 cm`) | 36 | 22.2% (8/36) | **30.6% (11/36)** | **+8.3 pp** | 7 / 4 | 0.5488 | 6.44 → **5.58** | 443.9s → **405.5s** | 0.14 cm (36/36) |
| *Degraded Pooled (4 Suites)* | 72 | 23.6% (17/72) | **31.9% (23/72)** | **+8.3 pp** | 13 / 7 | 0.2632 | 6.31 → **5.58** | 438.2s → **406.5s** | 0.14 cm (72/72) |
| **All-Regime Pooled (4 Suites)** | 108 | 25.9% (28/108) | **35.2% (38/108)** | **+9.3 pp** | **18 / 8** | 0.0755 | 6.18 → **5.78** | 422.6s → **393.4s** | **0.13 cm (108/108)** |
| **3D Pick-Place (`spatial` + `object`)** | 54 | 44.4% (24/54) | **64.8% (35/54)** | **+20.4 pp** | **17 / 6** | **0.0347** | 5.83 → **5.39** | 372.4s → **319.4s** | 0.13 cm (54/54) |

- **108/108 (100%)** bidirectional Step-0 calibration convergence with **0.13 cm** overall MAE.
- On 3D-perception pick-and-place suites (`libero_spatial_swap` + `libero_object_swap`), success
  rises `44.4% → 64.8%` (`+20.4 pp`, exact two-sided McNemar `p = 0.0347`), with degraded-regime
  turns `-11.6%` (`6.31 → 5.58`) and wall time `-7.2%` pooled across all regimes.
- Strictly zero side-effects on the 4B `libero_10_swap` suite and pure-RGB `pi0_doubled` drawer
  tasks where the underlying 4B stack starts at 0%.

<p align="center">
  <img src="assets/figures/fig5_cross_harness_pyrua.png" width="920" alt="Cross-harness PyRUA-Lean results and bidirectional Step-0 depth calibration accuracy">
</p>

### 🏠 RoboCasa 365 Zero-Shot Unseen Kitchens (96 Episodes)

Evaluated with zero RoboCasa-specific fine-tuning on official `pretrain50` test seeds `20–22`
across 8 `atomic_seen` kitchen tasks, 3-camera `PandaOmron` mobile manipulator, zero-skill
`Fast-RUA-9B`. Wide-baseline `left ↔ right` Step-0 mixture calibration generalizes zero-shot to all
unseen kitchens.

| Regime | Pairs | Calib Rate | Est. Mean | Bias MAE | Fast-RUA-9B | Bayesian-RUA-9B | `PickPlaceCounterToStove` (Base → Bayes) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clean (`0.0 cm`) | 24 | **24/24 (100%)** | −0.01 cm | **0.07 cm** | 12.5% (3/24) | 8.3% (2/24) | 66.7% → 66.7% |
| Hard-Drift (`+6.0 cm`) | 24 | **24/24 (100%)** | +5.95 cm | **0.13 cm** | 8.3% (2/24) | 8.3% (2/24) | **33.3% → 66.7% (+33.3 pp)** |

- **48/48 (100%)** Step-0 calibration across unseen kitchens with **0.07–0.13 cm MAE**.
- On the reachable pick-and-place family (`PickPlaceCounterToStove`), Bayesian-RUA holds `66.7%`
  under `+6.0 cm` drift where the baseline collapses `66.7% → 33.3%`; residual failures are dominated
  by zero-skill mobile-base reachability and articulated fixtures, noted as a limitation.

### Step-0 Calibration Accuracy (`n = 408` Bayesian Episodes)

| Benchmark / Camera Pair | Clean MAE | Noisy MAE | Hard-Drift MAE | Runtime / Cost |
|---|---:|---:|---:|---|
| LIBERO-PRO (`agentview ↔ wrist`, `n = 360`) | 0.11 cm (1.1 mm) | 0.16 cm (1.6 mm) | 0.21 cm (2.1 mm) | **~40 ms, 0 sim steps** |
| RoboCasa 365 (`left ↔ right`, `n = 48`) | 0.07 cm (0.7 mm) | — | 0.13 cm (1.3 mm) | **~40 ms, 0 sim steps** |

<p align="center">
  <img src="assets/figures/fig3_calibration_accuracy.png" width="820" alt="Step-0 Bayesian mixture depth calibration accuracy across LIBERO-PRO and RoboCasa 365">
</p>

Additional quantitative artifacts (including the 9B scaling ablation figure
`assets/figures/fig2_scaling_4b_vs_9b.png`, all 5 LaTeX tables, and raw summary JSONs) are
available under [`results/`](results/) and [`assets/figures/`](assets/figures/).

---

## 📦 Phase-2 Training Data (Open)

The two offline B-AWR datasets used to train all Phase 2 checkpoints are included in this
repository under [`data/phase2/`](data/phase2/) (≈211 MB; full schema, weighting rules and
recipes in [`data/phase2/README.md`](data/phase2/README.md)):

| Dataset | Source rollouts | Used to train | Rows (train / val) | Images |
|---|---|---|---:|---:|
| [`bawr_9b_teacher`](data/phase2/bawr_9b_teacher/) | `Fast-RUA-9B-SFT` + Phase 1, 133 successful episodes (seeds 10–12) | 4B & 9B Phase 2 | 1,027 / 79 | 978 |
| [`bawr_27b_rl`](data/phase2/bawr_27b_rl/) | `Fast-RUA-27B-RL` + Phase 1, 142 successful episodes (seeds 10–12) | 27B-RL Phase 2 | 1,110 / 89 | 1,119 |

All turns come from LIBERO-PRO simulation on training seeds `10, 11, 12` (held-out evaluation
seeds `0, 1, 2` are strictly excluded), covering the `clean / noisy / neg_drift / hard_drift`
perception regimes. Each row carries the multimodal Fast-RUA decision transcript plus B-AWR
metadata (`weight`, `is_neg`, `regime`, `advantage`, `reward`). SHA-256 checksums are in
[`data/phase2/SHA256SUMS`](data/phase2/SHA256SUMS).

---

## 📁 Repository Structure

```text
Bayesian-RUA/
├── README.md
├── pyproject.toml                  # Installable `bayesian-rua` package (Apache-2.0, Python >=3.10)
├── LICENSE
├── bayesian_rua/
│   ├── __init__.py                 # Public exports
│   ├── mda.py                      # Phase 1 core: PerceptionPerturber, BayesianDepthCalibrator,
│   │                               #   BayesianGraspOffsetOptimizer, BayesianMDAController, CellEvidence
│   ├── geometry.py                 # Self-contained pinhole Camera + two-view triangulate
│   ├── depth_view.py               # Lightweight DepthView container for calibration/tests
│   └── sam3_client.py              # Minimal SAM3 HTTP client used by the PyRUA-Lean adapter
├── adapters/
│   ├── fast_rua/
│   │   ├── README.md               # How to apply the patch and enable Phase 1/2 flags
│   │   └── fast_rua_bayesian.patch # Clean diff against Fast-RUA (4 harness files)
│   └── pyrua_lean/
│       ├── README.md               # Drop-in instructions for the open-weight PyRUA-Lean stack
│       ├── direct_libero.py        # LIBERO-PRO backend + Phase 1 middleware
│       ├── pi05_server.py          # Pure-PyTorch Pi0.5 HTTP skill server
│       └── eval_bayesian_pyrua.py  # Paired PyRUA-Lean evaluation runner
├── training/
│   ├── export_bayesian_phase2_dataset.py  # B-AWR dataset export (strict train/test seed isolation)
│   └── train_bayesian_phase2.py           # KL-anchored B-AWR LoRA trainer + merged HF export
├── eval/
│   └── run_paired_eval.py          # Parallel paired Fast-RUA Baseline vs. Bayesian-RUA evaluator
├── serving/
│   └── serve_torch_vlm.py          # Generic pure-PyTorch OpenAI-compatible VLM server
├── tests/
│   └── test_bayesian_mda.py        # Unit tests for calibrator, GP-UCB, MDA/BED, perturber, DepthView
├── assets/
│   ├── gifs/                       # 3 side-by-side Fast-RUA vs. Bayesian-RUA comparison GIFs
│   └── figures/                    # fig2–fig5 quantitative PNG figures
├── results/
│   ├── tables/                     # table1–table5 LaTeX summaries
│   └── data/                       # stats_summary.json, pyrua_3seed_v2_summary.json,
│                                   #   robocasa_9b_core8_summary.json
└── data/
    └── phase2/                     # Open Phase-2 B-AWR training datasets (README + SHA256SUMS)
        ├── bawr_9b_teacher/        #   9B Phase 1 teacher rollouts → 4B & 9B Phase 2
        └── bawr_27b_rl/            #   27B-RL Phase 1 own-policy rollouts → 27B-RL Phase 2
```

---

## 🚀 Quick Start

### 1. Install

```bash
git clone https://github.com/DataArcTech/Bayesian-RUA.git
cd Bayesian-RUA
python -m venv .venv && source .venv/bin/activate
pip install -e .
# Optional, for the generic VLM server and tests:
pip install pytest fastapi uvicorn transformers
```

### 2. Run Unit Tests

```bash
pytest -q tests/test_bayesian_mda.py
```

### 3. Stage 1 Plug-in on Fast-RUA

```bash
# From the Fast-RUA repository root:
git apply /path/to/Bayesian-RUA/adapters/fast_rua/fast_rua_bayesian.patch
mkdir -p harness/src/rua_harness/bayesian
cp /path/to/Bayesian-RUA/bayesian_rua/{__init__.py,mda.py,geometry.py,depth_view.py} \
   harness/src/rua_harness/bayesian/

# Start the VLM endpoint (example):
python /path/to/Bayesian-RUA/serving/serve_torch_vlm.py \
  --model ./models/Fast-RUA-4B-SFT \
  --served-model-name fast-rua-4b \
  --host 127.0.0.1 --port 18080

# Run paired Baseline vs. Bayesian-RUA evaluation:
python /path/to/Bayesian-RUA/eval/run_paired_eval.py \
  --bench libero --preset core8 --seeds 0,1,2 \
  --regimes clean,noisy,hard_drift \
  --endpoints http://127.0.0.1:18080/v1 \
  --serve-py python3 --libero-py python3 \
  --libero-env ./envs/libero-pro/env.sh \
  --harness-src ./external/Fast-RUA/harness/src \
  --out-dir ./runs/paired_eval
```

See [`adapters/fast_rua/README.md`](adapters/fast_rua/README.md) for the exact harness flags
(`bayesian_rua`, `bayesian_active_probe`, `bayesian_emit_state`, `depth_bias_m`, `depth_noise_m`,
`sam3_drop_prob`).

### 4. Stage 1 Plug-in on PyRUA-Lean (100% Open-Weight Stack)

```bash
pip install -e /path/to/Bayesian-RUA

# Copy the adapter files into a PyRUA-Lean checkout:
cp adapters/pyrua_lean/direct_libero.py   /path/to/PyRUA-Lean/src/pyrualean/hosts/direct_libero.py
cp adapters/pyrua_lean/pi05_server.py     /path/to/PyRUA-Lean/scripts/pi05_server.py
cp adapters/pyrua_lean/eval_bayesian_pyrua.py /path/to/PyRUA-Lean/scripts/eval_bayesian_pyrua.py

# Serve the open-weight VLM and Pi0.5 skill policy:
python serving/serve_torch_vlm.py \
  --model ./models/PyRUA-Lean-Coder-v0.1-4B \
  --served-model-name pyrua-lean-coder-4b --port 18080

python adapters/pyrua_lean/pi05_server.py \
  --checkpoint ./models/RLinf-Pi05-LIBERO-130-fullshot-SFT \
  --openpi-src ./external/openpi --port 18310

# Run strictly paired evaluations (requires SAM3 service on 127.0.0.1:18300):
python adapters/pyrua_lean/eval_bayesian_pyrua.py \
  --tasks 'libero_spatial_swap:0,1,2,3;libero_object_swap:0,1,2,3;libero_goal_swap:0,1,2,3;libero_10_swap:0,1,2,3' \
  --seeds 0,1,2 --modes baseline,bayesian \
  --preset hard_drift_signed \
  --base-url http://127.0.0.1:18080/v1 --model pyrua-lean-coder-4b \
  --out-dir ./runs/pyrua_hard_drift
```

### 5. Stage 2 — KL-Anchored B-AWR Post-Training

Ready-to-use exported datasets are shipped in [`data/phase2/`](data/phase2/) (`bawr_9b_teacher/`
for 4B/9B, `bawr_27b_rl/` for 27B-RL) — pass them directly to step 2 via `--data-dir`.

```bash
# 1) Export Phase-1 rollouts from disjoint training seeds (10, 11, 12) into a B-AWR dataset.
#    Reuses Fast-RUA's sft/scripts/export_episodes_to_sft.py exporter.
FAST_RUA_ROOT=/path/to/Fast-RUA python training/export_bayesian_phase2_dataset.py \
  --episodes-dir ./runs/train_episodes/clean \
  --episodes-dir ./runs/train_episodes/noisy \
  --episodes-dir ./runs/train_episodes/hard_drift \
  --forbid-seeds 0,1,2 \
  --output-dir ./runs/phase2_dataset_4b

# 2) Train with KL-anchored B-AWR + LoRA (exact reverse-KL via adapter toggling).
#    Reuses Fast-RUA's sft/data.py Decisions dataset.
FAST_RUA_SFT_DIR=/path/to/Fast-RUA/sft python training/train_bayesian_phase2.py \
  --model ./models/Fast-RUA-4B-SFT \
  --data-dir ./runs/phase2_dataset_4b \
  --output-dir ./runs/phase2_4b \
  --merged-output ./models/Bayesian-RUA-4B \
  --epochs 2 --lora-r 32 --lora-alpha 64 --beta-kl 0.05

# 27B-RL recipe: gentle attention-only LoRA, 1 epoch, strong KL anchor
#   --target-modules q_proj,k_proj,v_proj,o_proj --lora-r 16 --lora-alpha 32 \
#   --epochs 1 --beta-kl 0.12
```

---

## 📝 Citation

```bibtex
@article{bayesian_rua_2026,
  title   = {Bayesian-RUA: Posterior-Guided Epistemic Control Across Robot-Use Agents},
  author  = {{Bayesian-RUA Team}},
  journal = {arXiv preprint},
  year    = {2026},
  note    = {Preprint; arXiv identifier to be added}
}
```

### Related Work

- **Bayesian-Agent**: *Posterior-Guided Skill Evolution Across LLM Agent Harnesses* — [arXiv:2606.08348](https://arxiv.org/abs/2606.08348)
- **Fast-RUA** — arXiv:2612.06021
- **PyRUA-Coder 1.0** — arXiv:2612.17172; **PyRUA-Lean** — arXiv:2610.01939

## License

Released under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for attribution to the
upstream Fast-RUA and PyRUA-Lean projects.
