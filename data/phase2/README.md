# Bayesian-RUA Phase 2 Training Data (B-AWR)

Offline **Bayesian Advantage-Weighted Regression (B-AWR)** datasets used to train the Phase 2
checkpoints (`Bayesian-RUA-4B-Phase2`, `Bayesian-RUA-9B-Phase2`, `Bayesian-RUA-27B-RL-Phase2`)
on top of the Fast-RUA harness. Every training row is a single decision turn sampled from a
**Phase 1 Bayesian-RUA rollout** (`BayesianMDAController` + `[BayesState]` telemetry) collected in
the **LIBERO-PRO** MuJoCo simulator on strictly disjoint training seeds `10, 11, 12`.

- Held-out evaluation seeds `0, 1, 2` are **never** present (the exporter enforces a hard leakage
  guard — see `training/export_bayesian_phase2_dataset.py::discover_episodes`).
- No RoboCasa, PyRUA-Lean, or real-robot data is used for Phase 2.
- No simulator ground-truth state is exposed to the policy inside the exported turns.

## Datasets

| Directory | Teacher / source rollouts | Used to train | Rows (`train` / `val`) | Turns |
|---|---|---|---:|---|
| [`bawr_9b_teacher/`](bawr_9b_teacher/) | `Fast-RUA-9B-SFT` + Phase 1 (`Bayesian-RUA v3.1`), 133 successful episodes (122 train + 11 val) | **4B** and **9B** Phase 2 | 1,027 / 79 | 999 positive + 28 negative-loop train turns; 79 val turns |
| [`bawr_27b_rl/`](bawr_27b_rl/) | `Fast-RUA-27B-RL` + Phase 1, own-policy rollouts, 142 successful episodes (131 train + 11 val) | **27B-RL** Phase 2 | 1,110 / 89 | 1,077 positive + 33 negative-loop train turns; 89 val turns |

Per-dataset file layout:

```text
bawr_9b_teacher/                     # or bawr_27b_rl/
├── train.jsonl                      # weighted multimodal B-AWR decision turns
├── val.jsonl                        # held-out episodes from the same training seeds
├── dataset_stats.json               # original export statistics (unmodified)
├── packaging_stats.json             # exact per-split counts for this release
└── images/
    └── <sha256>.jpg                 # observation images, referenced relatively by `images`
```

`SHA256SUMS` (at this directory) lists the SHA-256 of every shipped training file.

### Episode / turn counts

| Split | 9B-teacher rows (pos / neg) | 9B-teacher unique episodes | 27B-RL rows (pos / neg) | 27B-RL unique episodes |
|---|---:|---:|---:|---:|
| train | 1,027 (999 / 28) | 142 (122 successful + 20 failed contributing negative loop turns) | 1,110 (1,077 / 33) | 155 (131 successful + 24 failed contributing negative loop turns) |
| val | 79 (79 / 0) | 11 | 89 (89 / 0) | 11 |

Rows cover 15 distinct LIBERO-PRO tasks (`bawr_9b_teacher`) and 16 (`bawr_27b_rl`) across the four
core suites (`libero_spatial_swap`, `libero_object_swap`, `libero_goal_task`, `libero_10_task`),
split over seeds `10, 11, 12` and four perception regimes:

| Regime | Depth bias | Depth noise σ | SAM3 mask dropout |
|---|---:|---:|---:|
| `clean` | 0 cm | 0 | 0% |
| `noisy` | +3.5 cm | 0.8 cm | 25% |
| `neg_drift` | −4.5 cm | 0.8 cm | 20% |
| `hard_drift` | +6.0 cm | 1.0 cm | 30% |

## Row schema (`train.jsonl` / `val.jsonl`, one JSON object per line)

| Field | Type | Description |
|---|---|---|
| `id` | str | `libero/<task>/ep<episode>/t<turn>` unique decision-turn ID |
| `images` | list[str] | Observation image paths, relative to the dataset directory (`images/<sha256>.jpg`) |
| `tools` | list | OpenAI-style tool schema (single `python(code)` tool in the persistent robot session) |
| `messages` | list | Multimodal chat transcript: `system`, `user` (task card + images), `assistant` (`tool_calls`) and `tool` (execution output) turns |
| `meta` | dict | `{benchmark, suite, task, seed, episode, turn_index, episode_success}` |
| `weight` | float | B-AWR advantage weight, clipped to `[0.6, 2.5]` |
| `is_neg` | bool | `true` for bounded negative loop-contrast turns (from failed episodes); always `false` in `val.jsonl` |
| `regime` | str | One of `clean`, `noisy`, `neg_drift`, `hard_drift` |
| `advantage` | float | Group-relative advantage within `(task, regime)` |
| `reward` | float | Episode reward used to compute the advantage |

### Weighting and negative contrast

Implemented in `training/export_bayesian_phase2_dataset.py`:

- Episode reward for a successful episode:
  `r = 1.0 + 0.35 · (1 − step / step_limit)`, minus `0.12 · min(#empty_grasps, 5)`; failed
  episodes get `r = −0.12 · min(#empty_grasps, 5)`.
- Group-relative advantage per `(task, regime)`:
  `A = (r − mean_group) / (std_group + 0.05)`.
- Positive-turn weight:
  `w = clip(exp(A / τ) · regime_boost, 0.6, 2.5)` with `τ = 1.0` and `regime_boost = 1.25` for
  `noisy` / `neg_drift` / `hard_drift` (`1.0` for `clean`). The same weight is applied to every
  turn of that episode.
- Negative loop-contrast turns (`is_neg = true`, `weight = 1.0`): up to 2 turns per failed episode
  selected from turns that immediately follow repeated-failure evidence (`closed fully (empty`,
  `move: blocked`, `M-open`, `fail_streak ≥ 2`), capped at 12% of the positive turns. They are
  optimized with the bounded ReLU hinge margin loss (see `training/train_bayesian_phase2.py`).

## Training recipes used in the paper

All Phase 2 runs use exact reverse-KL anchoring via LoRA adapter toggling (`disable_adapter()`):

| Backbone | Init checkpoint | Dataset | LoRA | Epochs / steps | β_KL |
|---|---|---|---|---|---:|
| 4B | `Fast-RUA-4B-SFT` | `bawr_9b_teacher` | `r=32, α=64` | 2 / 66 | 0.05 |
| 9B | `Fast-RUA-9B-SFT` | `bawr_9b_teacher` | `r=32, α=64` | 2 / 66 | 0.06 |
| 27B-RL | `Fast-RUA-27B-RL` | `bawr_27b_rl` | attention-only (`q,k,v,o`), `r=16, α=32` | 1 / 35 | 0.12 |

```bash
# Training example (from the repository root; see README "Stage 2" for full instructions):
FAST_RUA_SFT_DIR=/path/to/Fast-RUA/sft python training/train_bayesian_phase2.py \
  --model ./models/Fast-RUA-4B-SFT \
  --data-dir ./data/phase2/bawr_9b_teacher \
  --output-dir ./runs/phase2_4b \
  --merged-output ./models/Bayesian-RUA-4B-Phase2 \
  --epochs 2 --lora-r 32 --lora-alpha 64 --beta-kl 0.05
```

To regenerate the datasets from raw Phase 1 rollouts on training seeds `10, 11, 12`:

```bash
FAST_RUA_ROOT=/path/to/Fast-RUA python training/export_bayesian_phase2_dataset.py \
  --episodes-dir ./runs/train_episodes/clean \
  --episodes-dir ./runs/train_episodes/noisy \
  --episodes-dir ./runs/train_episodes/hard_drift \
  --forbid-seeds 0,1,2 \
  --output-dir ./runs/phase2_dataset_4b
```

## Notes on packaging

- The original `dataset_stats.json` files are preserved verbatim from the training cluster. Their
  `unique_images` field counts every image the exporter wrote to disk while scanning all episodes
  (`1,519` for 9B-teacher, `1,506` for 27B-RL), including frames from episodes that were not
  exported into `train.jsonl` / `val.jsonl`.
- During packaging, unreferenced image files (541 and 387 respectively) were pruned. `images/` ships
  exactly the images referenced by `train.jsonl` / `val.jsonl`: **978** (9B-teacher) and **1,119**
  (27B-RL). `packaging_stats.json` records the exact row, episode, seed and regime counts of this
  release.
- All shipped JSONL text was audited to contain no internal hostnames, IPs, absolute paths,
  usernames, or cluster identifiers; images contain no EXIF metadata.

## License and attribution

Released under the repository's **Apache License 2.0**. Rendered observation images come from the
LIBERO-PRO simulator (LIBERO / robosuite / MuJoCo assets); see the repository `NOTICE` for
upstream attribution. The trajectory text follows Fast-RUA's tool-call SFT schema.

## Citation

```bibtex
@article{bayesian_rua_2026,
  title   = {Bayesian-RUA: Posterior-Guided Epistemic Control Across Robot-Use Agents},
  author  = {{Bayesian-RUA Team}},
  journal = {arXiv preprint},
  year    = {2026}
}
```
