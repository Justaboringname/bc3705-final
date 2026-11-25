"""Training-loss curves of six trained runs for the midterm report (Section 4).

Reads checkpoints/<run>/checkpoint-<last step>/trainer_state.json (lab PC; checkpoints are gitignored) and plots
the per-step training loss, smoothed by a trailing moving average over 20% of an epoch, against epochs.
N100 runs (39 steps) are left out. Writes results/figures/loss_curves.{png,pdf}. Needs matplotlib.

    python analysis/plot_loss_curves.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RUNS = [("N1k-s0", 375, 125), ("C1k-s0", 375, 125), ("H1k-s0", 375, 125),
        ("N3k-s0", 1125, 375), ("N300-s0", 114, 38), ("E1-s0", 125, 125)]  # (run, last step, steps per epoch)
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]  # categorical slots 1-6, fixed order


def main():
    fig, ax = plt.subplots(figsize=(3.3, 2.3), dpi=300)  # one ACL column
    for (run, last, spe), color in zip(RUNS, COLORS):
        state = json.loads((ROOT / f"checkpoints/{run}/checkpoint-{last}/trainer_state.json").read_text())
        hist = [x for x in state["log_history"] if "loss" in x]
        loss = [x["loss"] for x in hist]
        w = max(5, round(spe * 0.2))
        smooth = [sum(loss[max(0, i - w + 1):i + 1]) / len(loss[max(0, i - w + 1):i + 1]) for i in range(len(loss))]
        ax.plot([x["step"] / spe for x in hist], smooth, color=color, lw=1.2, label=run)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color("#b9b8b2")
    ax.grid(axis="y", color="#e6e5e0", lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=6, colors="#52514e", length=0)
    ax.set_xlabel("Epoch", fontsize=7, color="#52514e")
    ax.set_ylabel("Training loss (smoothed)", fontsize=7, color="#52514e")
    ax.set_xlim(0, 3)
    ax.set_xticks([0, 1, 2, 3])
    ax.legend(fontsize=5.5, frameon=False, ncol=2, loc="upper right", handlelength=1.5)
    fig.tight_layout(pad=0.3)
    out = ROOT / "results/figures"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"loss_curves.{ext}")


if __name__ == "__main__":
    main()
