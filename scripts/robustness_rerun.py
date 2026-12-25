#!/usr/bin/env python3
"""Robustness stress test with DOCUMENTED perturbation parameters (a re-implementation).

IMPORTANT: this is NOT the original code behind data/robustness_final_model.csv. That code and the exact
parameters of the original composite perturbation were not archived (see README, "Known gaps"). The numbers
this script produces are therefore expected to differ from the paper's Table 7 and must not be presented as
reproductions of it. They are a new, fully specified stress test of the same model.

Every perturbation is applied to the 224 x 224 image after resizing (float32, 0-255), one at a time:
  Clean          no change
  Dark 0.70x     pixels * 0.70, clipped to [0, 255]
  Bright 1.30x   pixels * 1.30, clipped to [0, 255]
  Blur 0.8       Gaussian blur, sigma = 0.8 px (spatial axes only)
  Blur 1.5       Gaussian blur, sigma = 1.5 px
  JPEG Q70       real JPEG encode/decode with Pillow, quality 70
  JPEG Q40       real JPEG encode/decode with Pillow, quality 40
  Composite-v2   brightness 0.80x, then blur sigma 0.8, then real JPEG quality 50 (in that order)

(The paper's "JPEG-style" rows used image-domain quantisation, not a real JPEG codec, and the original blur
may have been applied at a different resolution; both can shift the numbers.)

Usage (from the repository root):
    python scripts/robustness_rerun.py                       # final model, TFLite
    python scripts/robustness_rerun.py --model path/to/model.keras --limit 100
"""
import argparse
import io
import json
import pathlib
import sys

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import common  # noqa: E402


def brightness(x, f):
    return np.clip(x * f, 0.0, 255.0)


def blur(x, sigma):
    return gaussian_filter(x, sigma=(sigma, sigma, 0))


def jpeg(x, quality):
    buf = io.BytesIO()
    Image.fromarray(np.clip(np.rint(x), 0, 255).astype(np.uint8)).save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32)


CONDITIONS = {
    "Clean": lambda x: x,
    "Dark (0.70x)": lambda x: brightness(x, 0.70),
    "Bright (1.30x)": lambda x: brightness(x, 1.30),
    "Blur sigma=0.8": lambda x: blur(x, 0.8),
    "Blur sigma=1.5": lambda x: blur(x, 1.5),
    "JPEG Q70": lambda x: jpeg(x, 70),
    "JPEG Q40": lambda x: jpeg(x, 40),
    "Composite-v2 (0.80x, blur 0.8, JPEG Q50)": lambda x: jpeg(blur(brightness(x, 0.80), 0.8), 50),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(common.DEFAULT_MODEL))
    ap.add_argument("--manifest", default=str(common.DEFAULT_MANIFEST))
    ap.add_argument("--out", default=str(common.ROOT / "results" / "robustness_rerun.csv"))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    test = common.load_test_manifest(args.manifest)
    if args.limit:
        test = test.iloc[: args.limit]
    idx = test["dataset_index"].to_numpy()
    y = test["label_id"].to_numpy().astype(int)

    ds = common.load_hf_dataset()
    pred = common.Predictor(args.model)

    # Decode and resize each image once; perturb copies of it.
    base = np.stack([common.preprocess(ds[int(i)]["image"]) for i in idx])
    rows = []
    for name, fn in CONDITIONS.items():
        probs = []
        for s in range(0, len(base), args.batch_size):
            probs.append(pred.predict(np.stack([fn(b) for b in base[s : s + args.batch_size]])))
        probs = np.concatenate(probs)
        p = probs.argmax(1)
        row = {
            "condition": name,
            "accuracy_pct": 100 * float((p == y).mean()),
            "mean_confidence_pct": 100 * float(probs.max(1).mean()),
        }
        for c, cname in enumerate(common.CLASS_NAMES):
            row[f"recall_{cname.lower()}_pct"] = 100 * float((p[y == c] == c).mean())
        rows.append(row)
        print(f"{name:42s} acc {row['accuracy_pct']:6.2f}%  conf {row['mean_confidence_pct']:6.2f}%")

    df = pd.DataFrame(rows)
    df.insert(2, "delta_pp", df["accuracy_pct"] - df["accuracy_pct"].iloc[0])
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.round(2).to_csv(out, index=False)
    out.with_suffix(".json").write_text(
        json.dumps({"n_images": int(len(idx)), "model": args.model, "note": "re-implementation, not the original recipe"}, indent=1)
    )
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
