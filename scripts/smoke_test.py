#!/usr/bin/env python3
"""Plumbing test that needs no internet and no dataset.

Replaces the Hugging Face dataset with synthetic noise images, then runs the real evaluation and
robustness code paths against the bundled TFLite model. It checks that the scripts run end to end and write
well-formed files. It says NOTHING about accuracy: the images are random noise.

    python scripts/smoke_test.py
"""
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402

N = 12


class FakeDataset:
    def __getitem__(self, i):
        rng = np.random.default_rng(int(i))
        return {"image": Image.fromarray(rng.integers(0, 255, (300, 400, 3), dtype=np.uint8))}


def run(script, extra):
    code = (
        "import sys, runpy; sys.path.insert(0, %r); import common, smoke_test; "
        "common.load_hf_dataset = lambda: smoke_test.FakeDataset(); "
        "sys.argv = [%r] + %r; runpy.run_path(%r, run_name='__main__')"
    ) % (str(HERE), script, extra, str(HERE / script))
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=common.ROOT)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        out1, out2 = pathlib.Path(tmp) / "pred.csv", pathlib.Path(tmp) / "rob.csv"
        r = run("evaluate_model.py", ["--limit", str(N), "--no-check", "--out", str(out1)])
        assert r.returncode == 0, r.stdout + r.stderr
        df = pd.read_csv(out1)
        assert len(df) == N and list(df.columns) == list(pd.read_csv(common.DEFAULT_REFERENCE).columns), df.columns
        assert np.allclose(df[["prob_Healthy", "prob_MLN", "prob_MSV"]].sum(axis=1), 1, atol=1e-4)

        r = run("robustness_rerun.py", ["--limit", str(N), "--out", str(out2)])
        assert r.returncode == 0, r.stdout + r.stderr
        rob = pd.read_csv(out2)
        assert len(rob) == 8 and rob["condition"].iloc[0] == "Clean"
    print("smoke test passed: scripts run end to end on synthetic images (accuracy is meaningless here).")


if __name__ == "__main__":
    main()
