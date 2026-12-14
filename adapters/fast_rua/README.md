# Fast-RUA Adapter (Stage 1 Plug-in + Phase 2 Telemetry)

`fast_rua_bayesian.patch` is the clean diff against upstream Fast-RUA that wires the
Bayesian-RUA core into the Fast-RUA tool-calling harness. It modifies four files:

| File | Change |
|---|---|
| `harness/src/rua_harness/benches/armhost.py` | Adds `perturber` / `depth_calibrator` hooks and `invalidate_views()`; stores calibrated depth plus `raw_depth` on every `DepthView`. |
| `harness/src/rua_harness/benches/egl.py` | Avoids GPU pinning when rendering with headless OSMesa (`MUJOCO_GL=osmesa`). |
| `harness/src/rua_harness/runtime/episode.py` | Adds `Settings` flags (`bayesian_rua`, `bayesian_active_probe`, `bayesian_max_probes`, `bayesian_emit_state`, `depth_bias_m`, `depth_noise_m`, `sam3_drop_prob`), constructs `BayesianMDAController` / `PerceptionPerturber`, runs Step-0 calibration, calls the post-cell Bayesian hook, and records `bayesian` summary + `[BayesState]` telemetry. |
| `harness/src/rua_harness/vision/rgbd.py` | Stores `DepthView.raw_depth`, adds `raw_depth_at()` (prevents double bias subtraction), and applies deterministic SAM3 dropout filtering in `DepthScene`. |

## Apply

Run the following from the root of a clean Fast-RUA checkout (requires `git`):

```bash
# 1) Apply the harness patch
git apply /path/to/Bayesian-RUA/adapters/fast_rua/fast_rua_bayesian.patch

# 2) Drop the harness-agnostic Bayesian core into Fast-RUA's rua_harness package
mkdir -p harness/src/rua_harness/bayesian
cp /path/to/Bayesian-RUA/bayesian_rua/{__init__.py,mda.py,geometry.py,depth_view.py} \
   harness/src/rua_harness/bayesian/
```

Notes:

- `bayesian_rua/mda.py` imports `triangulate` from the self-contained `geometry.py`, so the
  copied package has no dependency on the rest of the Bayesian-RUA repository.
- The patch has no code changes outside the four files listed above.

## Use

Enable the plug-and-play Bayesian-RUA Phase 1 core directly through Fast-RUA's `--set` flags:

```bash
# Phase 1 (zero-training epistemic control)
--set bayesian_rua=true \
--set bayesian_active_probe=true \
--set bayesian_max_probes=3

# Deterministic perception stress-test regimes (identical for Baseline and Bayesian-RUA)
# Clean:      depth_bias_m=0.0  depth_noise_m=0.0   sam3_drop_prob=0.0
# Noisy:      depth_bias_m=0.035 depth_noise_m=0.008 sam3_drop_prob=0.25
# Hard-Drift: depth_bias_m=0.060 depth_noise_m=0.010 sam3_drop_prob=0.30

# Phase 2: emit compact [BayesState] telemetry every turn for B-AWR post-training
--set bayesian_emit_state=true
```

Or run paired Baseline vs. Bayesian-RUA evaluations through
[`eval/run_paired_eval.py`](../../eval/run_paired_eval.py), passing
`--harness-src <Fast-RUA>/harness/src`.
