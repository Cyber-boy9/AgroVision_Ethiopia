#!/usr/bin/env python3
"""Re-run the clean test-set evaluation of a saved model and compare it with the published predictions.

Examples (from the repository root):
    # final model exported to TFLite (included in this repository)
    python scripts/evaluate_model.py

    # a Keras checkpoint from your Drive (02_Models/checkpoints/...)
    python scripts/evaluate_model.py --model primary_mobilenetv3large_finetuning_no_augmentation_v1_best.keras

    # quick plumbing check on 50 images
    python scripts/evaluate_model.py --limit 50 --no-check

The images are NOT in this repository. They are downloaded from Hugging Face
(Project-AgML/maize_disease_classification, several GB) and selected with data/split_manifest.csv,
which maps each `dataset_index` to train / validation / test.

Expected outcome for the final model (C): 1337 / 1407 correct = 95.02 %. Small differences in a handful of
images are possible across TensorFlow versions and CPUs; the script reports them instead of hiding them.
"""
import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import common  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(common.DEFAULT_MODEL), help=".keras checkpoint or .tflite file")
    ap.add_argument("--manifest", default=str(common.DEFAULT_MANIFEST))
    ap.add_argument("--reference", default=str(common.DEFAULT_REFERENCE), help="published per-image predictions")
    ap.add_argument("--out", default=str(common.ROOT / "results" / "rerun_predictions.csv"))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="only the first N test images (smoke test)")
    ap.add_argument("--no-check", action="store_true", help="skip the comparison with the reference file")
    ap.add_argument("--accuracy-tolerance", type=float, default=0.5, help="allowed |difference| in accuracy, in points")
    args = ap.parse_args()

    test = common.load_test_manifest(args.manifest)
    if args.limit:
        test = test.iloc[: args.limit]
    print(f"Test images: {len(test)}  model: {args.model}")

    ds = common.load_hf_dataset()
    pred = common.Predictor(args.model)

    idx = test["dataset_index"].to_numpy()
    y = test["label_id"].to_numpy().astype(int)
    probs = []
    for start in range(0, len(idx), args.batch_size):
        chunk = idx[start : start + args.batch_size]
        batch = np.stack([common.preprocess(ds[int(i)]["image"]) for i in chunk])
        probs.append(pred.predict(batch))
        print(f"  {min(start + args.batch_size, len(idx))}/{len(idx)}", end="\r")
    probs = np.concatenate(probs)
    print()

    df = common.predictions_frame(idx, y, probs)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Accuracy: {100 * df['correct'].mean():.2f}%  ({int(df['correct'].sum())}/{len(df)})")
    print(f"Wrote {out}")

    if args.no_check:
        return 0
    cmp = common.compare_with_reference(df, args.reference)
    print(json.dumps(cmp, indent=2))
    ok = abs(cmp["accuracy_now_pct"] - cmp["accuracy_reference_pct"]) <= args.accuracy_tolerance
    print("MATCHES the published predictions within tolerance." if ok else "DIFFERS from the published predictions.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
