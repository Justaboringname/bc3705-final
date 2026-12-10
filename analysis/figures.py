"""Main figure of the final report: MATH-500 accuracy against the number of distilled problems N.

Reads results/summary/stats.json only (written by analysis/stats.py) and computes nothing new from the scores.
Writes results/figures/accuracy_vs_n.{pdf,png} and accuracy_vs_n.json. The JSON holds every plotted value, the run
ids and the commits (protocol §11: a figure names its run ids and commit).

What is drawn:
  - the seed-0 runs N100-s0, N300-s0, N1k-s0 (the pre-registered grid, §6.4) as a solid line;
  - N3k-s0 as a hollow marker joined to N1k-s0 by a dashed line: it extends the curve descriptively and is not on
    the grid (change 23);
  - the replicates N100-s1, N300-s1 (training seed 1) and N100-d1 (another 100 problems), to the right of their N;
  - B0 (4-shot) and B0z (0-shot), the base model with no distilled problems, as points at N = 0 and as horizontal
    lines across the plot. The x-axis is logarithmic, so N = 0 sits one step left of N = 100, after an axis break.
The runs trained on 1,000 problems under another condition (E1, C1k, H1k) are in the results table, not here.

Intervals: acc ± z_0.975 × se_clt, with acc and se_clt as stats.json gives them (§7.2: sqrt(var(ddof=1) / n) over the
500 problems). This is the interval of one run's accuracy. It is not paired, so two intervals that overlap say nothing
about a paired difference; the paired differences and their tests are in results/summary/stats.md.

The figure is 3.03 in wide, one column of the ACL style (7.7 cm), so that it goes in at \\columnwidth without
scaling; no text is under 7 pt.

matplotlib is not in requirements-prep.lock. It needs its own environment (analysis/requirements-fig.txt):

    python3 -m venv ~/venvs/bc3705-fig && ~/venvs/bc3705-fig/bin/pip install -r analysis/requirements-fig.txt
    ~/venvs/bc3705-fig/bin/python analysis/figures.py
"""
from __future__ import annotations

import argparse
import hashlib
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
    meta = stats.get("meta", {})
    if stats.get("n") != 500 or meta.get("dataset") != "math500" or meta.get("subset") != "all":
        raise SystemExit(f"the figure is labelled MATH-500 and needs all 500 problems; stats.json has n = "
                         f"{stats.get('n')}, dataset = {meta.get('dataset')}, subset = {meta.get('subset')}")
    runs = [r for _, r in GRID + EXTENSION if r in have] + [r for _, r, _ in REPLICATES if r in have] + [r for r, _ in BASELINES]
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
        "manifest_sha256": meta.get("manifest_sha256"),
        "score_commits": {r: meta.get("score_commits", {}).get(r) for r in runs},
    }


def draw(points: dict, out_dir: Path) -> list[Path]:
    """Draw the figure at one ACL column and save it as PDF and PNG."""
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42  # TrueType in the PDF, not Type 3
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fs = 7  # the smallest text; the figure is not scaled in the paper
    fig, ax = plt.subplots(figsize=(3.03, 2.5), dpi=300)
    ax.set_xscale("log")
    grid, ext = points["grid"], points["extension"]
    line = grid + ext
    x_lo, x_hi = ZERO_X / 1.45, line[-1]["N"] * 1.43

    def bars(p, x, color, **marker):
        ax.errorbar([x], [p["acc"]], yerr=[[p["acc"] - p["lo"]], [p["hi"] - p["acc"]]], fmt="none", ecolor=color,
                    elinewidth=0.8, capsize=1.8, capthick=0.8, zorder=2)
        ax.plot([x], [p["acc"]], ls="none", color=color, zorder=4, **marker)

    def value(p, x, color, dx, dy, ha, va):
        ax.annotate(f"{p['acc']:.1f}", (x, p["acc"]), xytext=(dx, dy), textcoords="offset points", fontsize=fs,
                    color=color, ha=ha, va=va, zorder=5)

    # the base model at N = 0: a point with its interval, a line across the plot, and its name beyond the interval
    base = {"B0": dict(ls="-", mfc=INK, x=ZERO_X / 1.09, end="hi", dy=2.5, va="bottom"),
            "B0z": dict(ls=(0, (0.8, 1.6)), mfc="white", x=ZERO_X * 1.09, end="lo", dy=-2.5, va="top")}
    for b in points["baselines"]:
        s = base[b["run"]]
        ax.axhline(b["acc"], color=INK, lw=0.7, ls=s["ls"], zorder=1)
        bars(b, s["x"], INK, marker="s", ms=3.2, mfc=s["mfc"], mec=INK, mew=0.8)
        value(b, s["x"], INK, 3.5, 2.0, "left", "bottom")
        ax.annotate(f"{b['run']} ({b['prompt']})", (x_lo, b[s["end"]]), xytext=(1.5, s["dy"]),
                    textcoords="offset points", fontsize=fs, color=INK, ha="left", va=s["va"], zorder=5)

    ax.plot([p["N"] for p in grid], [p["acc"] for p in grid], color=BLUE, lw=1.2, zorder=3)
    if ext:
        ax.plot([grid[-1]["N"], ext[0]["N"]], [grid[-1]["acc"], ext[0]["acc"]], color=BLUE, lw=1.2, ls=(0, (3, 2)),
                zorder=3)
    for i, p in enumerate(line):
        bars(p, p["N"], BLUE, marker="o", ms=3.6, mfc=BLUE if p in grid else "white", mec=BLUE, mew=1.0)
        if i == 0:  # no segment comes in: the label goes straight to the left
            value(p, p["N"], BLUE, -4.0, 0.0, "right", "center")
        elif p["acc"] >= line[i - 1]["acc"]:  # the segment comes in from below: the label goes above it
            value(p, p["N"], BLUE, -3.5, 2.5, "right", "bottom")
        else:  # the segment comes in from above: the label goes below it
            value(p, p["N"], BLUE, -3.5, -2.5, "right", "top")
    marker = {"seed": dict(marker="o", ms=3.3), "data": dict(marker="D", ms=2.9)}
    for p in points["replicates"]:
        bars(p, p["N"] * OFFSET[p["kind"]], MUTED, mfc="white", mec=INK, mew=0.8, **marker[p["kind"]])

    hollow = dict(ls="none", mfc="white", mec=INK, mew=0.8)
    handles = [Line2D([], [], color=BLUE, lw=1.2, marker="o", ms=3.6, label="Main runs (seed 0)")]
    if ext:
        handles.append(Line2D([], [], color=BLUE, lw=1.2, ls=(0, (3, 2)), marker="o", ms=3.6, mfc="white", mew=1.0,
                              label=f"{ext[0]['N']:,} problems (descriptive)"))
    kinds = {p["kind"] for p in points["replicates"]}
    if "seed" in kinds:
        handles.append(Line2D([], [], label="Seed 1, same problems", **hollow, **marker["seed"]))
    if "data" in kinds:
        handles.append(Line2D([], [], label="Seed 0, other 100 problems", **hollow, **marker["data"]))
    ax.legend(handles=handles, fontsize=fs, frameon=False, loc="lower right", handlelength=2.2, borderaxespad=0.1,
              labelspacing=0.3, handletextpad=0.5, labelcolor=INK)

    for s in ax.spines.values():
        s.set_visible(False)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(RULE)
    ax.grid(axis="y", color=GRID_GREY, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=fs, colors=INK, length=0)
    ax.tick_params(which="minor", length=0)
    ax.set_xlim(x_lo, x_hi)
    ticks = [p["N"] for p in line]
    ax.set_xticks([ZERO_X] + ticks)
    ax.set_xticklabels(["0"] + [f"{n:,}" for n in ticks])
    ax.set_xticks([], minor=True)
    groups = [p for g in ("grid", "extension", "replicates", "baselines") for p in points[g]]
    # one more step of 5 below the lowest interval, for the legend
    ax.set_ylim(5 * (min(p["lo"] for p in groups) // 5) - 5, 5 * (max(p["hi"] for p in groups) // 5) + 5)
    # the axis break between N = 0 and N = 100
    xb, t = (ZERO_X * 100) ** 0.5, ax.get_xaxis_transform()
    ax.plot([xb / 1.05, xb * 1.05], [0, 0], transform=t, color="white", lw=2.5, clip_on=False, zorder=6,
            solid_capstyle="butt")
    for x in (xb / 1.05, xb * 1.05):
        ax.plot([x / 1.025, x * 1.025], [-0.022, 0.022], transform=t, color=RULE, lw=0.8, clip_on=False, zorder=7)
    ax.set_xlabel("Distilled problems N (log scale)", fontsize=fs + 0.5, color=INK)
    ax.set_ylabel("MATH-500 accuracy (%)", fontsize=fs + 0.5, color=INK)
    fig.tight_layout(pad=0.3)

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{NAME}.{ext_}" for ext_ in ("pdf", "png")]
    for path in paths:
        fig.savefig(path, metadata={"CreationDate": None} if path.suffix == ".pdf" else None)
    plt.close(fig)
    return paths


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stats", type=Path, default=STATS)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args(argv)

    raw = args.stats.read_bytes()
    points = accuracy_points(json.loads(raw))
    paths = draw(points, args.out_dir)
    import matplotlib
    tracked = _git("status", "--porcelain", "--untracked-files=no")
    points["stats_sha256"] = hashlib.sha256(raw).hexdigest()
    points["figures_commit"] = _git("rev-parse", "HEAD")
    points["tracked_files_clean"] = None if tracked is None else tracked == ""  # False: HEAD is not the code that ran
    points["matplotlib"] = matplotlib.__version__
    record = args.out_dir / f"{NAME}.json"
    record.write_text(json.dumps(points, indent=2, ensure_ascii=False) + "\n")
    for path in paths + [record]:
        print(path)


if __name__ == "__main__":
    main()
