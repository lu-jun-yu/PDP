"""Render the aligned RQ3 preview from verified server runs."""

import re

try:
    import rq3_two_row_style as prior
except ModuleNotFoundError as exc:
    if exc.name != "rq3_two_row_style":
        raise
    import plot_rq3_class_prior_intervention as prior


def main():
    root = prior.ROOT / "results"
    aligned = root / "RQ3_aligned_updated_20261207"
    sources = {
        "DAPO": sorted(aligned.glob("DAPO_*/*/metrics.md")),
        "GSPO": sorted((root / "RQ3_GSPO_updated_20261012").glob("RQ3_GSPO_*_seed42_*/metrics.md"))
        + list(aligned.glob("GSPO_balanced/*/metrics.md")),
    }
    baseline = root / "RQ2_2_full_20261012/Qwen3-8B_original_test_r8_20261011_211420/metrics.md"
    # Precision and recall can be plain values; F1 cells may also include SE.
    prior._parse_metric_cell = lambda cell: float(cell.split("\u00b1", 1)[0].strip())
    prior.mpl.rcParams["font.serif"] = ["Times New Roman", "Liberation Serif", "DejaVu Serif"]
    expected = {"Balanced"} | {f"{cls}-{ratio}" for cls in prior.TARGETS for ratio in (40, 55)}
    series = {}
    for algorithm, files in sources.items():
        runs = []
        for file in files:
            contents = file.read_text(encoding="utf-8")
            if "- num_samples: `31600`" not in contents or "- base_seed: `42`" not in contents:
                raise ValueError(f"Unexpected evaluation settings: {file}")
            group, target, ratio = prior.parse_group_name(file.parent.name)
            runs.append(prior.RunMetrics(group, target, ratio, prior.parse_level2_metrics(file)))
            score = re.search(r"\| Level2 Macro-F1 \| ([0-9.]+)", contents)
            print(algorithm, group, score[1] if score else "n/a", file.parent.name)
        if len(runs) != 7 or {run.group for run in runs} != expected:
            raise ValueError(f"Missing or duplicate {algorithm} groups")
        series[algorithm] = runs
    if "- num_samples: `31600`" not in baseline.read_text(encoding="utf-8"):
        raise ValueError(f"Unexpected baseline size: {baseline}")
    prior.OUT_DIR = aligned / "preview"
    prior.OUTPUT_PATH = prior.OUT_DIR / "rq3_class_prior_aligned_preview.pdf"
    prior.plot(series, prior.parse_level2_metrics(baseline))
    print(prior.OUTPUT_PATH)


if __name__ == "__main__":
    main()
