"""Main figure of the final report: MATH-500 accuracy against the number of distilled problems N.

Reads results/summary/stats.json only (written by analysis/stats.py) and computes nothing new from the scores.
Writes results/figures/accuracy_vs_n.{pdf,png} and accuracy_vs_n.json. The JSON holds every plotted value, the run
ids and the commits (protocol §11: a figure names its run ids and commit).

What is drawn:
  - the seed-0 runs N100-s0, N300-s0, N1k-s0 (the pre-registered grid, §6.4) as a solid line;
  - N3k-s0 joined to N1k-s0 by a dashed line: it extends the curve descriptively and is not on the grid (change 23);
  - the replicates N100-s1, N300-s1 (training seed 1) and N100-d1 (another 100 problems), to the right of their N;
  - B0 (4-shot) and B0z (0-shot), the base model with no distilled problems, as points at N = 0 and as horizontal
    lines across the plot. The x-axis is logarithmic, so N = 0 sits one step left of N = 100, after an axis break.
The runs trained on 1,000 problems under another condition (E1, C1k, H1k) are in the results table, not here.

Intervals: acc ± z_0.975 × se_clt, with acc and se_clt as stats.json gives them (§7.2: sqrt(var(ddof=1) / n) over the
500 problems). This is the interval of one run's accuracy. It is not paired, so two intervals that overlap say nothing
about a paired difference; the paired differences and their tests are in results/summary/stats.md.

matplotlib is not in requirements-prep.lock. It needs its own environment, for example:

    python3 -m venv ~/venvs/bc3705-fig && ~/venvs/bc3705-fig/bin/pip install matplotlib
    ~/venvs/bc3705-fig/bin/python analysis/figures.py
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from statistics import NormalDist

ROOT = Path(__file__).resolve().parents[1]
STATS = ROOT / "results/summary/stats.json"
OUT_DIR = ROOT / "results/figures"
NAME = "accuracy_vs_n"
Z975 = NormalDist().inv_cdf(0.975)

GRID = [(100, "N100-s0"), (300, "N300-s0"), (1000, "N1k-s0")]  # §6.4: the P3 grid, training seed 0
EXTENSION = [(3000, "N3k-s0")]  # change 23: descriptive, not on the grid
REPLICATES = [(100, "N100-s1", "seed"), (300, "N300-s1", "seed"), (100, "N100-d1", "data")]  # §7.6
BASELINES = [("B0", "4-shot"), ("B0z", "0-shot")]  # §2: the primary and the second anchor
OFFSET = {"seed": 1.16, "data": 1.16 ** 2}  # replicates sit to the right of their N on the log axis
ZERO_X = 100 / 3  # where N = 0 is drawn: one step of the grid (a factor of 3) left of N = 100

BLUE, INK, MUTED, RULE, GRID_GREY = "#2a78d6", "#52514e", "#8a8983", "#b9b8b2", "#e6e5e0"  # as in plot_loss_curves.py


def _point(stats: dict, run: str) -> dict:
    """Accuracy and its 95% interval in points, from the two numbers stats.json holds for the run."""
    a = stats["accuracy"][run]
    acc, se = 100.0 * a["acc"], 100.0 * a["se_clt"]
    return {"run": run, "acc": acc, "se": se, "lo": acc - Z975 * se, "hi": acc + Z975 * se}


def accuracy_points(stats: dict) -> dict:
    """The values the figure shows. Grid runs and baselines must be there; N3k and the replicates may be cut."""
    have = stats["accuracy"]
    missing = [r for _, r in GRID if r not in have] + [r for r, _ in BASELINES if r not in have]
    if missing:
        raise SystemExit(f"stats.json has no accuracy for {missing}: the figure needs the grid runs and both anchors")
    if stats.get("k") != 1:
        raise SystemExit(f"stats.json has k = {stats.get('k')}; this figure was written for k = 1")
    runs = [r for _, r in GRID + EXTENSION if r in have] + [r for _, r, _ in REPLICATES if r in have] + [r for r, _ in BASELINES]
    meta = stats.get("meta", {})
    return {
        "figure": NAME,
        "source": "results/summary/stats.json",
        "dataset": meta.get("dataset"),
        "k": stats.get("k"),
        "n": stats.get("n"),
        "interval": "acc ± z_0.975 × se_clt, in points; acc and se_clt as in stats.json (§7.2); not paired",
        "z": Z975,
        "grid": [dict(_point(stats, r), N=n) for n, r in GRID],
        "extension": [dict(_point(stats, r), N=n) for n, r in EXTENSION if r in have],
        "replicates": [dict(_point(stats, r), N=n, kind=kind) for n, r, kind in REPLICATES if r in have],
        "baselines": [dict(_point(stats, r), N=0, prompt=prompt) for r, prompt in BASELINES],
        "not_drawn": [r for _, r in EXTENSION if r not in have] + [r for _, r, _ in REPLICATES if r not in have],
        "run_ids": runs,
        "stats_commit": meta.get("stats_commit"),
        "score_commits": {r: meta.get("score_commits", {}).get(r) for r in runs},
    }


def draw(points: dict, out_dir: Path) -> list[Path]:
    """Draw the figure at one ACL column and save it as PDF and PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(3.3, 2.4), dpi=300)
    ax.set_xscale("log")
    x_lo, x_hi = ZERO_X / 1.45, 4300

    def bars(p, x, color, **marker):
        ax.errorbar([x], [p["acc"]], yerr=[[p["acc"] - p["lo"]], [p["hi"] - p["acc"]]], fmt="none", ecolor=color,
                    elinewidth=0.8, capsize=1.8, capthick=0.8, zorder=2)
        ax.plot([x], [p["acc"]], ls="none", color=color, zorder=4, **marker)

    def value(p, x, color, dx, dy, ha, va):
        ax.annotate(f"{p['acc']:.1f}", (x, p["acc"]), xytext=(dx, dy), textcoords="offset points", fontsize=5.5,
                    color=color, ha=ha, va=va, zorder=5)

    base = {"B0": dict(ls="-", mfc=INK, x=ZERO_X / 1.09), "B0z": dict(ls=(0, (4, 2)), mfc="white", x=ZERO_X * 1.09)}
    for b in points["baselines"]:
        ax.axhline(b["acc"], color=INK, lw=0.7, ls=base[b["run"]]["ls"], zorder=1)
        bars(b, base[b["run"]]["x"], INK, marker="s", ms=3.2, mfc=base[b["run"]]["mfc"], mec=INK, mew=0.8)
        value(b, base[b["run"]]["x"], INK, 3.5, 2.0, "left", "bottom")
        ax.annotate(f"{b['run']} ({b['prompt']})", (560, b["acc"]), xytext=(0, -2.0), textcoords="offset points",
                    fontsize=5.5, color=INK, ha="center", va="top", zorder=5)

    grid, ext = points["grid"], points["extension"]
    ax.plot([p["N"] for p in grid], [p["acc"] for p in grid], color=BLUE, lw=1.2, zorder=3)
    if ext:
        ax.plot([grid[-1]["N"], ext[0]["N"]], [grid[-1]["acc"], ext[0]["acc"]], color=BLUE, lw=1.2, ls=(0, (3, 2)),
                zorder=3)
    line = grid + ext
    for i, p in enumerate(line):
        bars(p, p["N"], BLUE, marker="o", ms=3.6, mfc=BLUE, mec=BLUE)
        if i == 0:  # no segment comes in: the label goes straight to the left
            value(p, p["N"], BLUE, -4.0, 0.0, "right", "center")
        elif p["acc"] >= line[i - 1]["acc"]:  # the segment comes in from below: the label goes above it
            value(p, p["N"], BLUE, -3.5, 2.5, "right", "bottom")
        else:  # the segment comes in from above: the label goes below it
            value(p, p["N"], BLUE, -3.5, -2.5, "right", "top")
    marker = {"seed": dict(marker="o", ms=3.3), "data": dict(marker="D", ms=2.9)}
    for p in points["replicates"]:
        bars(p, p["N"] * OFFSET[p["kind"]], MUTED, mfc="white", mec=INK, mew=0.8, **marker[p["kind"]])

    handles = [Line2D([], [], color=BLUE, lw=1.2, marker="o", ms=3.6, label="Training seed 0")]
    kinds = {p["kind"] for p in points["replicates"]}
    if "seed" in kinds:
        handles.append(Line2D([], [], ls="none", mfc="white", mec=INK, mew=0.8, label="Training seed 1", **marker["seed"]))
    if "data" in kinds:
        handles.append(Line2D([], [], ls="none", mfc="white", mec=INK, mew=0.8, label="Other 100 problems", **marker["data"]))
    ax.legend(handles=handles, fontsize=5.5, frameon=False, loc="lower right", handlelength=1.6, borderaxespad=0.2,
              labelcolor=INK)

    for s in ax.spines.values():
        s.set_visible(False)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(RULE)
    ax.grid(axis="y", color=GRID_GREY, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=6, colors=INK, length=0)
    ax.tick_params(which="minor", length=0)
    ax.set_xlim(x_lo, x_hi)
    ticks = [p["N"] for p in line]
    ax.set_xticks([ZERO_X] + ticks)
    ax.set_xticklabels(["0"] + [f"{n:,}" for n in ticks])
    ax.set_xticks([], minor=True)
    groups = [p for g in ("grid", "extension", "replicates", "baselines") for p in points[g]]
    ax.set_ylim(5 * (min(p["lo"] for p in groups) // 5), 5 * (max(p["hi"] for p in groups) // 5) + 5)
    # the axis break between N = 0 and N = 100
    xb, t = (ZERO_X * 100) ** 0.5, ax.get_xaxis_transform()
    ax.plot([xb / 1.05, xb * 1.05], [0, 0], transform=t, color="white", lw=2.5, clip_on=False, zorder=6,
            solid_capstyle="butt")
    for x in (xb / 1.05, xb * 1.05):
        ax.plot([x / 1.025, x * 1.025], [-0.022, 0.022], transform=t, color=RULE, lw=0.8, clip_on=False, zorder=7)
    ax.set_xlabel("Distilled problems N (log scale)", fontsize=7, color=INK)
    ax.set_ylabel("MATH-500 accuracy (%)", fontsize=7, color=INK)
    fig.tight_layout(pad=0.3)

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{NAME}.{ext_}" for ext_ in ("pdf", "png")]
    for path in paths:
        fig.savefig(path, metadata={"CreationDate": None} if path.suffix == ".pdf" else None)
    plt.close(fig)
    return paths


def _git_head() -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stats", type=Path, default=STATS)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args(argv)

    points = accuracy_points(json.loads(args.stats.read_text()))
    paths = draw(points, args.out_dir)
    import matplotlib
    points["figures_commit"] = _git_head()
    points["matplotlib"] = matplotlib.__version__
    record = args.out_dir / f"{NAME}.json"
    record.write_text(json.dumps(points, indent=2, ensure_ascii=False) + "\n")
    for path in paths + [record]:
        print(path)


if __name__ == "__main__":
    main()
