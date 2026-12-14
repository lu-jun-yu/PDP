#!/usr/bin/env python
"""Plot class-prior intervention results for DAPO and GSPO.

Usage:
    python visual/plot_rq3_class_prior_intervention.py

Outputs:
    paper/figures/rq3_class_prior_intervention.pdf
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIRS = {
    "DAPO": ROOT / "results" / "RQ3",
    "GSPO": ROOT / "results" / "RQ3_GSPO",
}
RUN_DIR_OVERRIDES = {
    ("GSPO", "Balanced"): RESULT_DIRS["GSPO"]
    / "RQ3_GSPO_Qwen3-8B_balanced_seed2_original_original_test_r8_20261012_025223",
}
BASELINE_DIR = ROOT / "results" / "RQ2_2" / "Qwen3-8B_original_test_r8_20261011_211420"
GSPO_BASELINE_DIR = ROOT / "results" / "RQ2_2" / "Qwen3-8B_original_test_r8_20261011_211420"
OUT_DIR = ROOT / "paper" / "figures"
OUTPUT_PATH = OUT_DIR / "rq3_class_prior_intervention.pdf"

CLASSES = ["IENP", "SNP", "DNP", "P"]
TARGETS = ["IENP", "SNP", "DNP"]
BASELINE_X = 10
BASELINE_SPLIT_X = 17.5
RATIOS = [BASELINE_X, 25, 40, 55]
RATIO_LABELS = ["no train", "25%", "40%", "55%"]
METRICS = ["F1", "Precision", "Recall"]

METRIC_COLORS = {
    "F1": "#2B303A",
    "Precision": "#336FAE",
    "Recall": "#E0902F",
}
METRIC_MARKERS = {
    "F1": "o",
    "Precision": "s",
    "Recall": "^",
}

mpl.rcParams.update(
    {
        "figure.dpi": 160,
        "savefig.dpi": 600,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold",
        "axes.linewidth": 0.8,
        "axes.edgecolor": "#1F2933",
        "axes.labelsize": 8.8,
        "axes.titlesize": 9.4,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 8.0,
    }
)


@dataclass(frozen=True)
class RunMetrics:
    group: str
    target: str | None
    ratio: int
    metrics: dict[str, dict[str, float]]


def parse_group_name(name: str) -> tuple[str, str | None, int]:
    if "_balanced_" in name:
        return "Balanced", None, 25

    match = re.search(r"_(IENP|SNP|DNP)_(40|55)_", name)
    if not match:
        raise ValueError(f"Cannot infer RQ3 intervention group from directory name: {name}")

    target = match.group(1)
    ratio = int(match.group(2))
    return f"{target}-{ratio}", target, ratio


def parse_level2_metrics(metrics_path: Path) -> dict[str, dict[str, float]]:
    lines = metrics_path.read_text(encoding="utf-8", errors="replace").splitlines()
    start = None
    for idx, line in enumerate(lines):
        if line.lstrip().startswith("### Level2"):
            start = idx
            break
    if start is None:
        raise ValueError(f"Cannot find Level2 table in {metrics_path}")

    rows: list[list[str]] = []
    for line in lines[start + 1 :]:
        stripped = line.strip()
        if not stripped:
            if rows:
                break
            continue
        if not stripped.startswith("|"):
            if rows:
                break
            continue
        if "---" in stripped or "Precision" in stripped or "Count" in stripped:
            continue

        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if len(cells) >= 4:
            rows.append(cells)
        if len(rows) == 4:
            break

    if len(rows) != 4:
        raise ValueError(f"Expected four Level2 class rows in {metrics_path}, got {len(rows)}")

    # metrics.md emits Level2 rows in the canonical order IENP, SNP, DNP, P.
    return {
        label: {
            "Precision": _parse_metric_cell(row[1]),
            "Recall": _parse_metric_cell(row[2]),
            "F1": _parse_metric_cell(row[3]),
        }
        for label, row in zip(CLASSES, rows)
    }


def _parse_metric_cell(cell: str) -> float:
    return float(cell.split("±", maxsplit=1)[0].strip())


def load_baseline_metrics() -> dict[str, dict[str, float]]:
    metrics_path = BASELINE_DIR / "metrics.md"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Baseline metrics file not found: {metrics_path}")
    return parse_level2_metrics(metrics_path)


def load_metrics(algorithm: str, result_dir: Path) -> list[RunMetrics]:
    if not result_dir.is_dir():
        raise FileNotFoundError(f"Result directory not found: {result_dir}")

    runs: list[RunMetrics] = []
    for run_dir in sorted(path for path in result_dir.iterdir() if path.is_dir()):
        if not run_dir.name.startswith(f"RQ3_{algorithm}_"):
            continue
        metrics_path = run_dir / "metrics.md"
        if not metrics_path.exists():
            continue
        group, target, ratio = parse_group_name(run_dir.name)
        override_dir = RUN_DIR_OVERRIDES.get((algorithm, group))
        if override_dir is not None and run_dir != override_dir:
            continue
        runs.append(
            RunMetrics(
                group=group,
                target=target,
                ratio=ratio,
                metrics=parse_level2_metrics(metrics_path),
            )
        )

    expected = {"Balanced"} | {f"{target}-{ratio}" for target in TARGETS for ratio in (40, 55)}
    observed = {run.group for run in runs}
    missing = sorted(expected - observed)
    extra = sorted(observed - expected)
    if missing or extra:
        raise FileNotFoundError(
            f"Unexpected RQ3 groups under {result_dir}: missing={missing}, extra={extra}"
        )
    if len(runs) != len(expected):
        raise ValueError(f"Duplicate RQ3 groups under {result_dir}")
    return runs


def build_panel_data(
    runs: list[RunMetrics],
    baseline_metrics: dict[str, dict[str, float]],
    target: str,
    metric: str,
) -> dict[str, list[float]]:
    balanced = next(run for run in runs if run.group == "Balanced")
    by_ratio = {run.ratio: run for run in runs if run.target == target}
    return {
        cls: [
            baseline_metrics[cls][metric],
            balanced.metrics[cls][metric],
            by_ratio[40].metrics[cls][metric],
            by_ratio[55].metrics[cls][metric],
        ]
        for cls in CLASSES
    }


def build_target_metric_series(
    runs: list[RunMetrics],
    baseline_metrics: dict[str, dict[str, float]],
    target: str,
) -> dict[str, list[float]]:
    return {metric: build_panel_data(runs, baseline_metrics, target, metric)[target] for metric in METRICS}


def plot(
    runs_by_algorithm: dict[str, list[RunMetrics]],
    baseline_metrics: dict[str, dict[str, float]],
    gspo_baseline_metrics: dict[str, dict[str, float]] | None = None,
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    algorithms = list(RESULT_DIRS)
    fig, axes = plt.subplots(2, 3, figsize=(7.05, 2.50), sharex=True, sharey=True)

    for row, algorithm in enumerate(algorithms):
        runs = runs_by_algorithm[algorithm]
        for column, target in enumerate(TARGETS):
            ax = axes[row, column]
            # Training-result points are unchanged; both rows use the updated baseline.
            panel_baseline = (
                gspo_baseline_metrics
                if algorithm == "GSPO" and gspo_baseline_metrics is not None
                else baseline_metrics
            )
            panel_data = build_target_metric_series(runs, panel_baseline, target)
            for metric in METRICS:
                ax.plot(
                    RATIOS,
                    panel_data[metric],
                    color=METRIC_COLORS[metric],
                    linestyle="-",
                    linewidth=1.45,
                    marker=METRIC_MARKERS[metric],
                    markersize=3.3,
                    markerfacecolor="white",
                    markeredgewidth=0.9,
                    alpha=0.95,
                    label=metric,
                    zorder=3,
                )

            ax.axvline(
                BASELINE_SPLIT_X,
                color="#C5CBD3",
                linewidth=0.7,
                linestyle=(0, (2, 2)),
                zorder=1,
            )

            if row == 0:
                ax.set_title(target, fontweight="bold", pad=3)
            ax.set_xticks(RATIOS)
            ax.set_xticklabels(RATIO_LABELS)
            ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
            ax.grid(axis="y", color="#E6E9ED", linewidth=0.55)
            ax.grid(axis="x", color="#F2F4F7", linewidth=0.35)
            ax.set_axisbelow(True)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
            ax.spines["left"].set_linewidth(0.75)
            ax.spines["bottom"].set_linewidth(0.75)
            ax.tick_params(
                length=2.0,
                width=0.65,
                color="#52606D",
                pad=1.8,
                labelbottom=row == len(algorithms) - 1,
            )
            ax.set_xlim(7, 58)
            ax.set_ylim(0.0, 1.0)

        axes[row, 0].annotate(
            algorithm,
            xy=(-0.18, 0.5),
            xycoords="axes fraction",
            ha="center",
            va="center",
            rotation=90,
            fontweight="bold",
            fontsize=9.0,
            annotation_clip=False,
        )

    fig.text(0.030, 0.50, "Target-class score", ha="center", va="center", rotation=90)
    fig.text(0.54, 0.060, "Target-class training ratio", ha="center", va="center")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.995),
        ncol=3,
        frameon=False,
        columnspacing=1.0,
        handlelength=1.8,
        handletextpad=0.35,
    )
    fig.subplots_adjust(left=0.105, right=0.995, bottom=0.15, top=0.86, hspace=0.20, wspace=0.13)

    fig.savefig(
        OUTPUT_PATH,
        bbox_inches="tight",
        pad_inches=0.01,
        dpi=600,
    )
    plt.close(fig)


def main() -> None:
    baseline_metrics = load_baseline_metrics()
    runs_by_algorithm = {
        algorithm: load_metrics(algorithm, result_dir)
        for algorithm, result_dir in RESULT_DIRS.items()
    }
    gspo_baseline_metrics = parse_level2_metrics(GSPO_BASELINE_DIR / "metrics.md")
    plot(runs_by_algorithm, baseline_metrics, gspo_baseline_metrics)
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
