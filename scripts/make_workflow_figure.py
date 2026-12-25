#!/usr/bin/env python3
"""Draw the experimental-workflow figure (Figure 1)."""
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = pathlib.Path(__file__).resolve().parents[1]
fig, ax = plt.subplots(figsize=(10.5, 7.0)); ax.set_xlim(0, 100); ax.set_ylim(-1.5, 70); ax.axis("off")

def box(x, y, w, h, title, body="", fc="#eef3f9", ec="#2f5f8f", ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=1.6, ls=ls))
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=11.5, fontweight="bold", color="#1b2f45")
    if body: ax.text(x + w / 2, y + h - 6.0, body, ha="center", va="top", fontsize=9.6, color="#222", linespacing=1.35)

def arrow(x1, y1, x2, y2, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16, lw=1.6, color="#444", ls=ls))

box(25, 57, 50, 12, "Dataset", "9,356 smartphone photos of maize leaves (Tanzania)\nclasses: Healthy / MLN / MSV")
arrow(50, 56.4, 50, 54.6)
box(25, 46, 50, 8.2, "Stratified split (seed 42)", "6,548 train  |  1,401 validation  |  1,407 test")
arrow(50, 45.4, 50, 43.6)
box(2, 28, 29, 15, "A: head-only", "frozen backbone\nlr 1e-4, augmentation on")
box(35.5, 28, 29, 15, "B: fine-tune + aug.", "last 30 layers, lr 1e-5\nup to 10 epochs (best: 10)\nGrad-CAM (appendix): B only")
box(69, 28, 29, 15, "C: fine-tune, no aug. (final)", "last 30 layers, lr 1e-5\nstopped at 7 epochs (GPU limit)", fc="#fdf1e6", ec="#b85c1a")
arrow(31.4, 35.5, 35.1, 35.5)
ax.plot([16.5, 16.5, 83.5], [27.4, 25.4, 25.4], ls="--", lw=1.6, color="#444")
arrow(83.5, 25.4, 83.5, 27.2, ls="--")
ax.text(52, 24.9, "C: starting checkpoint was not logged", ha="left", va="top", fontsize=8.3, color="#7a3a0e", style="italic")
arrow(50, 27.4, 50, 22.8)
box(15, 14, 70, 8.2, "Test-set evaluation (1,407 images; used post hoc)", "accuracy, macro-F1, exact McNemar + paired bootstrap, calibration and deferral")
for x in (17.5, 50, 82.5): arrow(50, 13.7, x, 12.6)
box(2, 0, 31, 12, "Calibration and deferral", "models A, B, C\nECE, Brier, log loss", fc="#eef6ee", ec="#3b7a3b")
box(35.5, 0, 29, 12, "Robustness stress tests", "model C only\nsynthetic perturbations", fc="#eef6ee", ec="#3b7a3b")
box(67, 0, 31, 12, "TFLite export", "model C only\nsize, CPU latency (Colab)", fc="#eef6ee", ec="#3b7a3b")
fig.savefig(ROOT / "figures" / "fig_workflow.png", dpi=300, bbox_inches="tight"); print("ok")
