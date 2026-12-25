"""Shared helpers for the AgroVision evaluation scripts.

Preprocessing mirrors the training notebook (training_and_configs/AgroVision_Ethiopia.ipynb, cell 9):
RGB -> float32 -> bilinear resize to 224x224 -> clip to [0, 255]. The MobileNetV3 backbone was built
with include_preprocessing=True, so the network itself expects raw 0-255 pixel values.
"""
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
CLASS_NAMES = ["Healthy", "MLN", "MSV"]
IMG_SIZE = 224
HF_DATASET_ID = "Project-AgML/maize_disease_classification"
DEFAULT_MANIFEST = ROOT / "data" / "split_manifest.csv"
DEFAULT_MODEL = ROOT / "training_and_configs" / "AgroVision_mobilenetv3large.tflite"
DEFAULT_REFERENCE = ROOT / "data" / "predictions" / "C_finetuned_no_augmentation_test_predictions.csv"


def load_test_manifest(path=DEFAULT_MANIFEST, split="test"):
    """Rows of the split manifest for one partition, sorted by dataset_index."""
    m = pd.read_csv(path)
    return m[m["split"] == split].sort_values("dataset_index").reset_index(drop=True)


def load_hf_dataset():
    """The Hugging Face dataset exactly as the notebook used it (indices refer to its 'train' split)."""
    from datasets import load_dataset  # imported here so the other helpers work without it

    return load_dataset(HF_DATASET_ID)["train"]


def preprocess(pil_image):
    """PIL image -> float32 array (224, 224, 3) in [0, 255], same as the notebook."""
    import tensorflow as tf

    arr = np.asarray(pil_image.convert("RGB"))
    t = tf.image.resize(tf.convert_to_tensor(arr, dtype=tf.float32), [IMG_SIZE, IMG_SIZE], method="bilinear")
    return tf.clip_by_value(t, 0.0, 255.0).numpy()


class Predictor:
    """Wraps a .keras model or a .tflite file behind predict(batch) -> softmax probabilities."""

    def __init__(self, model_path):
        self.path = str(model_path)
        if self.path.endswith(".tflite"):
            try:
                from ai_edge_litert.interpreter import Interpreter
            except ImportError:
                import tensorflow as tf

                Interpreter = tf.lite.Interpreter
            self.interp = Interpreter(model_path=self.path)
            self.interp.allocate_tensors()
            self.inp = self.interp.get_input_details()[0]
            self.out = self.interp.get_output_details()[0]
            self.kind = "tflite"
        else:
            import tensorflow as tf

            self.model = tf.keras.models.load_model(self.path, compile=False)
            self.kind = "keras"

    def predict(self, batch):
        batch = np.asarray(batch, dtype=np.float32)
        if self.kind == "keras":
            return self.model.predict(batch, verbose=0)
        probs = []
        for x in batch:  # the exported TFLite model has a fixed batch size of 1
            self.interp.set_tensor(self.inp["index"], x[None])
            self.interp.invoke()
            probs.append(self.interp.get_tensor(self.out["index"])[0].copy())
        return np.stack(probs)


def predictions_frame(indices, y_true, probs):
    """Same columns as data/predictions/C_*.csv."""
    pred = probs.argmax(1)
    return pd.DataFrame(
        {
            "dataset_index": indices,
            "true_label_id": y_true,
            "true_class": [CLASS_NAMES[i] for i in y_true],
            "predicted_label_id": pred,
            "predicted_class": [CLASS_NAMES[i] for i in pred],
            "confidence": probs.max(1),
            "correct": pred == y_true,
            "prob_Healthy": probs[:, 0],
            "prob_MLN": probs[:, 1],
            "prob_MSV": probs[:, 2],
        }
    )


def compare_with_reference(df, reference_path):
    """Compare fresh predictions with a published per-image prediction file. Returns a dict."""
    ref = pd.read_csv(reference_path)
    ref.columns = [c.lower() for c in ref.columns]
    ref = ref.sort_values("dataset_index").reset_index(drop=True)
    cur = df.sort_values("dataset_index").reset_index(drop=True)
    cur.columns = [c.lower() for c in cur.columns]
    common = cur.merge(ref, on="dataset_index", suffixes=("", "_ref"))
    p = common[["prob_healthy", "prob_mln", "prob_msv"]].values
    pr = common[["prob_healthy_ref", "prob_mln_ref", "prob_msv_ref"]].values
    return {
        "n_compared": int(len(common)),
        "accuracy_now_pct": 100 * float(common["correct"].mean()),
        "accuracy_reference_pct": 100 * float(common["correct_ref"].mean()),
        "label_disagreements": int((common["predicted_label_id"] != common["predicted_label_id_ref"]).sum()),
        "max_abs_prob_diff": float(np.abs(p - pr).max()),
    }
