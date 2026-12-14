"""Compare historical and updated GSPO evaluations without changing paper figures."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import plot_rq3_class_prior_intervention as original

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/figures/rq3_gspo_old_vs_new"


def load_version(directory, baseline_directory):
    balanced = list(directory.glob("RQ3_GSPO_Qwen3-8B_balanced_seed2_original_original_test_r8_*"))
    if len(balanced) != 1:
        raise ValueError(f"Ambiguous balanced seed2 run: {directory}")
    original.RUN_DIR_OVERRIDES = {("GSPO", "Balanced"): balanced[0]}
    runs = original.load_metrics("GSPO", directory)
    baseline = original.parse_level2_metrics(baseline_directory / "metrics.md")
    return runs, baseline


def main():
    old_dir = ROOT / "results_v1/RQ3_GSPO"
    new_dir = ROOT / "results/RQ3_GSPO"
    old_baseline = ROOT / "results_v1/RQ2_2/Qwen3-8B_original_test_r8_20260512_121605"
    new_baseline = ROOT / "results/RQ2_2/Qwen3-8B_original_test_r8_20261011_211420"
    versions = {"Old": load_version(old_dir, old_baseline),
                "New": load_version(new_dir, new_baseline)}
    data = {version: {target: original.build_target_metric_series(runs, baseline, target)
                      for target in original.TARGETS}
            for version, (runs, baseline) in versions.items()}
    fig, axes = plt.subplots(3, 3, figsize=(9.2, 6.9), sharex=True, sharey=True)
    for row, metric in enumerate(original.METRICS):
        for column, target in enumerate(original.TARGETS):
            ax = axes[row, column]
            for version in ("Old", "New"):
                old = version == "Old"
                color = "#929AA4" if old else original.METRIC_COLORS[metric]
                ax.plot(original.RATIOS, data[version][target][metric], color=color,
                        linestyle="--" if old else "-", linewidth=1.8,
                        marker="o", markersize=4.5,
                        markerfacecolor="white" if old else color,
                        markeredgewidth=1, zorder=2 if old else 3)
            ax.axvline(original.BASELINE_SPLIT_X, color="#C5CBD3", linewidth=0.7, linestyle=":")
            ax.set_xlim(7, 58)
            ax.set_ylim(-0.02, 1.03)
            ax.set_xticks(original.RATIOS, original.RATIO_LABELS)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
            ax.grid(axis="y", color="#E6E9ED", linewidth=0.6)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=9, labelbottom=row == 2, labelleft=column == 0)
            if row == 0:
                ax.set_title(target, fontsize=12, fontweight="bold", pad=8)
            if column == 0:
                ax.set_ylabel(metric, fontsize=11, labelpad=10)
    fig.suptitle("GSPO: historical vs. updated PDP-Bench", fontsize=14, y=0.99)
    legend = [Line2D([0], [0], color="#929AA4", linestyle="--", marker="o", markerfacecolor="white",
                     label="Old: 4,630 cases"),
              Line2D([0], [0], color="#2B303A", linestyle="-", marker="o", label="New: 3,950 cases")]
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.53, 0.952),
               ncol=2, frameon=False, fontsize=10)
    fig.text(0.53, 0.06, "Target-class training ratio", ha="center", fontsize=11)
    fig.text(0.53, 0.021, "Each version uses its own no-train baseline; balanced checkpoint is unchanged (seed2).",
             ha="center", fontsize=9, color="#52606D")
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.13, top=0.85, hspace=0.16, wspace=0.13)
    for suffix in (".pdf", ".png"):
        fig.savefig(OUT.with_suffix(suffix), dpi=220, facecolor="white")
    plt.close(fig)
    report = ROOT / "data/public_sources/Expand/reports/rq3_gspo_download_20261012/plot_comparison.json"
    report.write_text(json.dumps(dict(old_results=str(old_dir), new_results=str(new_dir),
                                     old_baseline=str(old_baseline), new_baseline=str(new_baseline),
                                     target_class_series=data), ensure_ascii=False, indent=2), encoding="utf-8")
    print(OUT.with_suffix(".pdf"))
    print(OUT.with_suffix(".png"))


if __name__ == "__main__":
    main()
