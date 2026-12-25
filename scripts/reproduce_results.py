#!/usr/bin/env python3
"""Recompute the paper's test-set statistics and figures from per-image predictions.

Run from the repository root:  python scripts/reproduce_results.py
Outputs: results/results.json, results/tables.md, figures/*.png
Every headline number is asserted against the value printed in the paper, so the
script fails loudly if the data and the paper ever disagree.
"""
import json, pathlib
import numpy as np, pandas as pd
from scipy.stats import binomtest
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
PRED = ROOT / "data" / "predictions"
FILES = {
    "A": PRED / "A_head_only_test_predictions.csv",
    "B": PRED / "B_finetuned_augmented_test_predictions.csv",
    "C": PRED / "C_finetuned_no_augmentation_test_predictions.csv",
}
NAMES = ["Healthy", "MLN", "MSV"]
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def load(key):
    d = pd.read_csv(FILES[key])
    d.columns = [c.lower() for c in d.columns]
    ycol = "true_label_id" if "true_label_id" in d.columns else "true_label"
    d = d.sort_values("dataset_index").reset_index(drop=True)
    p = d[["prob_healthy", "prob_mln", "prob_msv"]].values
    return d.dataset_index.values, d[ycol].values.astype(int), p


def wilson(k, n, z=1.96):
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return 100 * (c - h), 100 * (c + h)


def ece(conf, corr, nb=15):
    edges = np.linspace(0, 1, nb + 1)
    total = 0.0
    for i in range(nb):
        lo, hi = edges[i], edges[i + 1]
        m = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        if m.sum():
            total += m.sum() / len(conf) * abs(corr[m].mean() - conf[m].mean())
    return total


data, res = {}, {}
for k in FILES:
    idx, y, p = load(k)
    pred, conf = p.argmax(1), p.max(1)
    corr = pred == y
    cm = np.zeros((3, 3), int)
    for a, b in zip(y, pred):
        cm[a, b] += 1
    prec = np.diag(cm) / cm.sum(0)
    rec = np.diag(cm) / cm.sum(1)
    f1 = 2 * prec * rec / (prec + rec)
    data[k] = dict(idx=idx, y=y, p=p, pred=pred, conf=conf, corr=corr, cm=cm)
    res[k] = dict(
        n=int(len(y)), correct=int(corr.sum()), accuracy=100 * corr.mean(),
        wilson95=wilson(int(corr.sum()), len(y)),
        macro_precision=100 * prec.mean(), macro_recall=100 * rec.mean(), macro_f1=100 * f1.mean(),
        mean_confidence=100 * conf.mean(), errors=int((~corr).sum()),
        ece15=ece(conf, corr), brier=float(((p - np.eye(3)[y]) ** 2).sum(1).mean()),
        log_loss=float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean()),
        errors_conf_ge_095=int(((~corr) & (conf >= .95)).sum()), n_conf_ge_095=int((conf >= .95).sum()),
        acc_conf_ge_090=100 * corr[conf >= .90].mean(), coverage_conf_ge_090=100 * (conf >= .90).mean(),
        acc_conf_ge_095=100 * corr[conf >= .95].mean(), coverage_conf_ge_095=100 * (conf >= .95).mean(),
        confusion=cm.tolist(), recall_per_class=(100 * rec).tolist(),
    )
assert all((data["A"]["idx"] == data[k]["idx"]).all() for k in "BC"), "test sets differ"

# ---- paired tests (X vs Y): exact McNemar + paired bootstrap, seed 42 ----
def paired(x, y_):
    a, b = data[x]["corr"], data[y_]["corr"]
    only_x, only_y = int((a & ~b).sum()), int((~a & b).sum())
    d = a.astype(int) - b.astype(int)
    rng = np.random.default_rng(42)
    bs = [d[rng.integers(0, len(d), len(d))].mean() * 100 for _ in range(10000)]
    return dict(only_x=only_x, only_y=only_y, delta_pp=100 * d.mean(),
                mcnemar_p=binomtest(min(only_x, only_y), only_x + only_y, 0.5).pvalue,
                ci95_pp=[float(v) for v in np.percentile(bs, [2.5, 97.5])])
res["paired"] = {"B_vs_A": paired("B", "A"), "C_vs_B": paired("C", "B"), "C_vs_A": paired("C", "A")}

# ---- checks against the paper ----
c = res
assert (c["A"]["correct"], c["B"]["correct"], c["C"]["correct"]) == (1317, 1322, 1337)
assert round(c["C"]["macro_f1"], 2) == 95.03 and round(c["A"]["macro_f1"], 2) == 93.61
assert c["C"]["confusion"] == [[460, 2, 0], [4, 456, 26], [6, 32, 421]]
for k, e, b in (("A", .0093, .0954), ("B", .0170, .0900), ("C", .0159, .0784)):
    assert abs(c[k]["ece15"] - e) < 6e-5 and abs(c[k]["brier"] - b) < 6e-5, k
assert (c["C"]["errors_conf_ge_095"], c["C"]["n_conf_ge_095"]) == (17, 1132)
p = c["paired"]
assert (p["C_vs_B"]["only_x"], p["C_vs_B"]["only_y"]) == (25, 10) and abs(p["C_vs_B"]["mcnemar_p"] - .0167) < 5e-5
assert (p["C_vs_A"]["only_x"], p["C_vs_A"]["only_y"]) == (35, 15) and abs(p["C_vs_A"]["mcnemar_p"] - .0066) < 5e-5
assert abs(p["B_vs_A"]["mcnemar_p"] - .5966) < 5e-5
print("All paper numbers reproduced.")

(ROOT / "results").mkdir(exist_ok=True)
json.dump(res, open(ROOT / "results" / "results.json", "w"), indent=1, default=float)
with open(ROOT / "results" / "tables.md", "w") as f:
    f.write("| Config | Acc % | Wilson 95% CI | Macro-F1 | Mean conf % | ECE15 | Brier | Log loss | Errors |\n|---|---|---|---|---|---|---|---|---|\n")
    for k in "ABC":
        r = res[k]
        f.write(f"| {k} | {r['accuracy']:.2f} | {r['wilson95'][0]:.1f}-{r['wilson95'][1]:.1f} | {r['macro_f1']:.2f} | {r['mean_confidence']:.2f} | {r['ece15']:.4f} | {r['brier']:.4f} | {r['log_loss']:.3f} | {r['errors']} |\n")
    f.write("\n| Comparison | Only X | Only Y | Delta pp | McNemar p | 95% CI pp |\n|---|---|---|---|---|---|\n")
    for name, r in res["paired"].items():
        f.write(f"| {name} | {r['only_x']} | {r['only_y']} | {r['delta_pp']:+.2f} | {r['mcnemar_p']:.4f} | {r['ci95_pp'][0]:+.2f} to {r['ci95_pp'][1]:+.2f} |\n")

# ---- figures ----
FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)

fig, ax = plt.subplots(figsize=(7, 4.6)); cols = ["#7f7f7f", "#1f77b4", "#d95f02"]
labels = ["Head-only\n(augmentation on)", "Fine-tuned\n+ augmentation", "Fine-tuned\nno augmentation"]
for i, k in enumerate("ABC"):
    a = res[k]["accuracy"]; lo, hi = res[k]["wilson95"]
    ax.errorbar(i, a, yerr=[[a - lo], [hi - a]], fmt="o", color=cols[i], capsize=6, ms=9, lw=2)
    ax.text(i + .12, a, f"{a:.2f}%", va="center")
ax.set_xticks(range(3)); ax.set_xticklabels(labels); ax.set_xlim(-.5, 2.6); ax.set_ylim(90, 98)
ax.set_ylabel("Test accuracy (%)  [n = 1,407]"); ax.set_title("Test accuracy with 95% Wilson intervals", fontsize=12); ax.grid(axis="y", alpha=.3)
fig.text(.01, .005, "Intervals are per-model (unpaired) and overlap; paired comparisons are in the paper. The y-axis starts at 90%.", fontsize=7.5, color="#444")
fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(FIG / "fig_model_comparison.png", dpi=300); plt.close()

cm = np.array(res["C"]["confusion"]); rn = cm / cm.sum(1, keepdims=True) * 100
fig, ax = plt.subplots(figsize=(5.6, 4.8)); im = ax.imshow(rn, cmap="Blues", vmin=0, vmax=100)
for i in range(3):
    for j in range(3):
        ax.text(j, i, f"{cm[i, j]}\n({rn[i, j]:.1f}%)", ha="center", va="center", fontsize=12, color="white" if rn[i, j] > 55 else "black")
ax.set_xticks(range(3)); ax.set_yticks(range(3)); ax.set_xticklabels(NAMES); ax.set_yticklabels(NAMES)
ax.set_xlabel("Predicted class"); ax.set_ylabel("True class"); ax.set_title("Final model (C): confusion matrix (test, n = 1,407)", fontsize=11)
fig.colorbar(im, ax=ax, fraction=.046).set_label("% of true class")
for s in ax.spines.values(): s.set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "fig_confusion.png", dpi=300); plt.close()

conf, corr = data["C"]["conf"], data["C"]["corr"]
bins = [0, .5, .6, .7, .8, .9, .95, 1.0001]; lab = ["<0.50", "0.50-\n0.59", "0.60-\n0.69", "0.70-\n0.79", "0.80-\n0.89", "0.90-\n0.94", ">=0.95"]
ns, es = [], []
for i in range(7):
    m = (conf >= bins[i]) & (conf < bins[i + 1]); ns.append(int(m.sum())); es.append(int((~corr[m]).sum()))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.25, 1]})
a1.bar(range(7), [100 * e / n for e, n in zip(es, ns)], color="#d95f02", width=.7)
for i, (e, n) in enumerate(zip(es, ns)): a1.text(i, 100 * e / n + 1, f"{e}/{n}", ha="center", fontsize=9)
a1.set_xticks(range(7)); a1.set_xticklabels(lab, fontsize=9); a1.set_ylim(0, 55)
a1.set_xlabel("Prediction confidence (max softmax probability)"); a1.set_ylabel("Error rate (%)")
a1.set_title("(a) Error rate by confidence bin\n(labels: errors / images in bin)", fontsize=11)
ts = np.linspace(.34, .995, 200)
a2.plot([100 * (conf >= t).mean() for t in ts], [100 * corr[conf >= t].mean() for t in ts], color="#1f77b4", lw=2)
for t, (fx, fy) in ((.9, (.55, .30)), (.95, (.55, .12))):
    m = conf >= t; a2.scatter(100 * m.mean(), 100 * corr[m].mean(), color="k", zorder=3)
    a2.annotate(f"confidence >= {t}: {100 * corr[m].mean():.1f}% accuracy,\n{100 * m.mean():.1f}% of images answered", (100 * m.mean(), 100 * corr[m].mean()),
                xytext=(fx, fy), textcoords="axes fraction", fontsize=8.5, arrowprops=dict(arrowstyle="->", color="#666"), ha="center")
a2.set_xlabel("Coverage: % of test images answered"); a2.set_ylabel("Accuracy on answered images (%)"); a2.set_ylim(94, 100.3); a2.invert_xaxis(); a2.grid(alpha=.3)
a2.set_title("(b) Accuracy vs. coverage if low-confidence\npredictions are deferred to an expert", fontsize=11)
fig.text(.01, .005, "Final model (C), 1,407 test images. Thresholds are descriptive and were not tuned on separate validation data.", fontsize=7.5, color="#444")
fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(FIG / "fig_confidence.png", dpi=300); plt.close()

rb = pd.read_csv(ROOT / "data" / "robustness_final_model.csv")
cond = ["Clean", "Dark\n(0.70x)", "Bright\n(1.30x)", "Blur\nsigma=0.8", "Blur\nsigma=1.5", "JPEG-style\nQ70", "JPEG-style\nQ40", "Composite*\n(recipe not\narchived)"]
fig, ax = plt.subplots(figsize=(8.8, 4.7)); acc = rb.accuracy_pct.values
ax.bar(range(8), acc, color=["#7f7f7f"] + ["#1f77b4"] * 6 + ["#d95f02"], width=.68)
for i, a in enumerate(acc): ax.text(i, a + .8, f"{a:.2f}", ha="center", fontsize=9.5)
ax.axhline(acc[0], color="#7f7f7f", ls="--", lw=1)
ax.set_xticks(range(8)); ax.set_xticklabels(cond, fontsize=8.5); ax.set_ylim(60, 100); ax.set_ylabel("Test accuracy (%)"); ax.grid(axis="y", alpha=.3)
ax.set_title("Final model (C) under synthetic image degradation (n = 1,407)", fontsize=11.5)
fig.text(.01, .005, "Dashed line: clean accuracy. y-axis starts at 60%. *The composite's exact parameters were not archived, so it cannot be reproduced exactly.", fontsize=7.5, color="#444")
fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(FIG / "fig_robustness.png", dpi=300); plt.close()
print("Figures written to", FIG)
