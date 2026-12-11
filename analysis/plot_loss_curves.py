"""Training-loss curves of all ten trained runs for the final report (Figure 1).

Reads checkpoints/<run>/checkpoint-<last step>/trainer_state.json (lab PC; checkpoints are gitignored) and plots
the per-step training loss, smoothed by a trailing moving average over 20% of an epoch (at least 5 steps),
against epochs.

Two panels share both axes, because ten curves in one panel cannot be told apart:
  (a) number of training problems: N100 (s0, s1, d1), N300 (s0, s1), N3k;
  (b) the same 1,000 problems: E1 (one epoch), C1k (corrupted), H1k (failed problems).
N1k-s0 is the reference in both panels, drawn in neutral grey. Replicates keep the hue of the run they repeat and
differ by line style: seed 1 dashed, the different 100 problems (d1) dotted. Each panel uses three hues that pass
the colour checks (all pairs, light mode) of the dataviz skill's validator.

Writes results/figures/loss_curves_10runs.{png,pdf}; the midterm figure (loss_curves.{png,pdf}) is left as it is.
Needs matplotlib.

    python analysis/plot_loss_curves.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42  # TrueType in the PDF, not Type 3
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
REF = ("N1k-s0", 375, 125, "#6b6a66", "-")  # reference run, in both panels
# (run, last step, steps per epoch, colour, line style); legend order follows each list
PANELS = [
    ("(a) Number of training problems", [
        ("N100-s0", 39, 13, "#257de0", "-"),
        ("N100-s1", 39, 13, "#257de0", "--"),
        ("N100-d1", 39, 13, "#257de0", ":"),
        ("N300-s0", 114, 38, "#f47230", "-"),
        ("N300-s1", 114, 38, "#f47230", "--"),
        ("N3k-s0", 1125, 375, "#00b894", "-"),
    ]),
    ("(b) Same 1,000 problems", [
        ("E1-s0", 125, 125, "#008a17", "-"),
        ("C1k-s0", 375, 125, "#6a4ce2", "-"),
        ("H1k-s0", 375, 125, "#f2a600", "-"),
    ]),
]
INK = "#52514e"
FS = 7  # the smallest text, as in analysis/figures.py; the figure is not scaled in the paper


def smoothed(run, last, spe):
    path = ROOT / f"checkpoints/{run}/checkpoint-{last}/trainer_state.json"
    hist = [x for x in json.loads(path.read_text())["log_history"] if "loss" in x]
    loss = [x["loss"] for x in hist]
    w = max(5, round(spe * 0.2))
    sm = [sum(loss[max(0, i - w + 1):i + 1]) / len(loss[max(0, i - w + 1):i + 1]) for i in range(len(loss))]
    return [x["step"] / spe for x in hist], sm


def main():
    fig, axes = plt.subplots(2, 1, figsize=(3.03, 4.2), dpi=300, sharex=True, sharey=True)  # one ACL column, as in analysis/figures.py
    ref_x, ref_y = smoothed(*REF[:3])
    for ax, (title, runs) in zip(axes, PANELS):
        ax.plot(ref_x, ref_y, color=REF[3], ls=REF[4], lw=1.1, label=f"{REF[0]} (ref.)")
        for run, last, spe, color, ls in runs:
            x, y = smoothed(run, last, spe)
            ax.plot(x, y, color=color, ls=ls, lw=1.1, label=run)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.spines["bottom"].set_visible(True)
        ax.spines["bottom"].set_color("#b9b8b2")
        ax.grid(axis="y", color="#e6e5e0", lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=FS, colors=INK, length=0)
        ax.set_title(title, fontsize=FS + 0.5, color=INK, loc="left", pad=3)
        ax.set_ylabel("Training loss (smoothed)", fontsize=FS + 0.5, color=INK)
        ax.legend(fontsize=FS, frameon=False, ncol=2, loc="upper right", handlelength=2.2, columnspacing=1.0,
                  borderaxespad=0.1, labelcolor=INK)
    axes[-1].set_xlabel("Epoch", fontsize=FS + 0.5, color=INK)
    axes[-1].set_xlim(0, 3)
    axes[-1].set_xticks([0, 1, 2, 3])
    fig.tight_layout(pad=0.3, h_pad=0.6)
    out = ROOT / "results/figures"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"loss_curves_10runs.{ext}")
    print("wrote", out / "loss_curves_10runs.png")


if __name__ == "__main__":
    main()
