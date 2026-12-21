import json
import subprocess
import sys
from pathlib import Path


def test_resume_distinguishes_seeds_with_a_shared_prefix(tmp_path):
    task = "libero_spatial_swap_t0"
    for seed in (1, 10):
        episode = tmp_path / "clean" / "baseline" / f"{task}_s{seed}-20260101T010203"
        episode.mkdir(parents=True)
        result = {"success": seed == 1, "end": "done"}
        (episode / "result.json").write_text(json.dumps(result), encoding="utf-8")

    script = Path(__file__).resolve().parents[1] / "eval" / "run_paired_eval.py"
    subprocess.run(
        [
            sys.executable, str(script), "--out-dir", str(tmp_path), "--tasks", task,
            "--regimes", "clean", "--methods", "baseline", "--seeds", "1,10",
            "--serve-py", str(tmp_path / "unused-runner"),
        ],
        check=True,
    )

    report = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert all(record["cached"] for record in report["records"])
    assert {record["seed"]: record["success"] for record in report["records"]} == {1: True, 10: False}
