# PyRUA-Lean Adapter (Zero-Training Phase 1 on the Open-Weight Stack)

This adapter drops the identical Bayesian-RUA Phase 1 core into the official
**PyRUA-Lean** stateful Python-cell harness, using a 100% open-weight stack:
`PyRUA-Lean-Coder-v0.1-4B` (VLM) + `RLinf-Pi05-LIBERO-130-fullshot-SFT` (VLA skill)
+ `SAM3` (segmentation service).

| File | Destination in PyRUA-Lean | Role |
|---|---|---|
| `direct_libero.py` | `src/pyrualean/hosts/direct_libero.py` | Standalone LIBERO-PRO backend implementing the `pyrualean` backend contract, plus Bayesian-RUA Step-0 two-view depth calibration, failure-gated MDA/BED segment fallback, and grasp-miss monitoring. |
| `pi05_server.py` | `scripts/pi05_server.py` | Pure-PyTorch HTTP server for the open-weight Pi0.5 LIBERO checkpoint (`POST /predict`, `GET /health`). |
| `eval_bayesian_pyrua.py` | `scripts/eval_bayesian_pyrua.py` | Strictly paired Baseline vs. Bayesian-RUA evaluation runner over LIBERO-PRO `_swap` suites and Clean / Noisy / Hard-Drift presets. |

## Setup

1. Install Bayesian-RUA in editable mode so `bayesian_rua` is importable:

   ```bash
   pip install -e /path/to/Bayesian-RUA
   ```

   (Alternatively set `BAYESIAN_RUA_ROOT=/path/to/Bayesian-RUA`.)

2. Install PyRUA-Lean and its LIBERO-PRO dependencies, then copy the adapter files:

   ```bash
   cp adapters/pyrua_lean/direct_libero.py /path/to/PyRUA-Lean/src/pyrualean/hosts/direct_libero.py
   cp adapters/pyrua_lean/pi05_server.py /path/to/PyRUA-Lean/scripts/pi05_server.py
   cp adapters/pyrua_lean/eval_bayesian_pyrua.py /path/to/PyRUA-Lean/scripts/eval_bayesian_pyrua.py
   ```

   If PyRUA-Lean is not installed as a package, set `PYRUA_LEAN_SRC=/path/to/PyRUA-Lean/src`.

3. Start the three local services (example localhost ports):

   ```bash
   # SAM3 segmentation service (external; default expected at http://127.0.0.1:18300)

   # Open-weight VLM (OpenAI-compatible endpoint at http://127.0.0.1:18080/v1)
   python serving/serve_torch_vlm.py \
     --model ./models/PyRUA-Lean-Coder-v0.1-4B \
     --served-model-name pyrua-lean-coder-4b \
     --host 127.0.0.1 --port 18080

   # Open-weight Pi0.5 LIBERO skill server (http://127.0.0.1:18310)
   python adapters/pyrua_lean/pi05_server.py \
     --checkpoint ./models/RLinf-Pi05-LIBERO-130-fullshot-SFT \
     --openpi-src ./external/openpi \
     --host 127.0.0.1 --port 18310
   ```

## Run Paired Evaluation

```bash
python adapters/pyrua_lean/eval_bayesian_pyrua.py \
  --tasks 'libero_spatial_swap:0,1,2,3;libero_object_swap:0,1,2,3;libero_goal_swap:0,1,2,3;libero_10_swap:0,1,2,3' \
  --seeds 0,1,2 \
  --modes baseline,bayesian \
  --preset hard_drift_signed \
  --base-url http://127.0.0.1:18080/v1 \
  --model pyrua-lean-coder-4b \
  --sam3-url http://127.0.0.1:18300 \
  --pi05-url http://127.0.0.1:18310 \
  --primitives full \
  --out-dir ./runs/pyrua_hard_drift
```

Adjust the LIBERO-PRO suite names to match the installed benchmark registry. Presets are defined
in `direct_libero.py`: `clean`, `noisy`, `noisy_neg`, `hard_drift`, `hard_drift_neg`,
`noisy_signed`, and `hard_drift_signed` (the last assigns deterministic ± sign across task/seed
for symmetric drift). Use `--primitives no-vla` to disable the Pi0.5 skill server and run pure
RGB-D tool-calling.
