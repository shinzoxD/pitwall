"""Validation-only comparisons and reproducible static research figures."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def paired_race_bootstrap(predictions: pd.DataFrame, repetitions: int = 5000,
                          seed: int = 571) -> dict:
    """Paired mean-error difference, resampling whole races rather than laps.

    Negative differences favor the learned prediction. This interval describes
    this finite race sample; it is not a universal generalization guarantee.
    """
    columns = ["session_key", "target_lap_time", "prediction", "prior_clean_median_5"]
    frame = predictions[columns].dropna().copy()
    frame["delta"] = (frame["prediction"] - frame["target_lap_time"]).abs() - (
        frame["prior_clean_median_5"] - frame["target_lap_time"]).abs()
    aggregate = frame.groupby("session_key")["delta"].agg(["sum", "count", "mean"])
    if len(aggregate) < 2:
        raise ValueError("At least two race groups required for a race bootstrap")
    rng = np.random.default_rng(seed)
    index = rng.integers(len(aggregate), size=(repetitions, len(aggregate)))
    samples = aggregate["sum"].to_numpy()[index].sum(1) / aggregate["count"].to_numpy()[index].sum(1)
    return {"races": len(aggregate), "laps": len(frame),
            "paired_mae_difference_s": float(frame["delta"].mean()),
            "race_balanced_difference_s": float(aggregate["mean"].mean()),
            "bootstrap_95_interval_s": np.quantile(samples, [.025, .975]).tolist(),
            "bootstrap_seed": seed, "bootstrap_repetitions": repetitions,
            "interpretation": "paired within-race comparison; whole-race resampling; small/nonrandom race sample limitations apply"}


def compare_validation_runs(run_dirs: list[str | Path], output_dir: str | Path) -> pd.DataFrame:
    """Reject mismatched rows/labels rather than comparing incompatible runs."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    reference = None
    dataset_hash = None
    summaries = []
    per_race = []
    for directory in map(Path, run_dirs):
        metadata = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
        file = directory / ("validation_predictions.parquet" if metadata.get("kind") == "neural_pace" else "predictions.parquet")
        predictions = pd.read_parquet(file)
        if "split" in predictions:
            predictions = predictions[predictions["split"] == "validation"]
        predictions = predictions.sort_values("row_id").reset_index(drop=True)
        identity = predictions[["row_id", "session_key", "target_lap_time", "prior_clean_median_5"]]
        if reference is None:
            reference, dataset_hash = identity, metadata["dataset_sha256"]
        elif metadata["dataset_sha256"] != dataset_hash or not identity.equals(reference):
            raise ValueError(f"Incomparable data/target/feature baseline identity: {directory}")
        errors = (predictions["prediction"] - predictions["target_lap_time"]).abs()
        baseline = (predictions["prior_clean_median_5"] - predictions["target_lap_time"]).abs()
        bootstrap = paired_race_bootstrap(predictions)
        label = directory.name
        summaries.append({"run": label, "directory": str(directory), "mae_s": float(errors.mean()),
                          "rmse_s": float(np.sqrt(((predictions["prediction"] - predictions["target_lap_time"]) ** 2).mean())),
                          "median_error_s": float(errors.median()), "p90_error_s": float(errors.quantile(.9)),
                          "baseline_mae_s": float(baseline.mean()), **bootstrap})
        for session, group in predictions.groupby("session_key"):
            per_race.append({"run": label, "session_key": int(session), "laps": len(group),
                             "mae_s": float((group["prediction"] - group["target_lap_time"]).abs().mean()),
                             "baseline_mae_s": float((group["prior_clean_median_5"] - group["target_lap_time"]).abs().mean())})
    if not summaries:
        raise ValueError("No completed runs supplied")
    table = pd.DataFrame(summaries).sort_values("mae_s").reset_index(drop=True)
    table.to_csv(output / "validation_leaderboard.csv", index=False)
    pd.DataFrame(per_race).to_csv(output / "per_race_validation.csv", index=False)
    (output / "comparison.json").write_text(json.dumps({"dataset_sha256": dataset_hash,
        "selection_criterion": "validation lap-weighted MAE only", "final_test_evaluated": False,
        "runs": summaries}, indent=2), encoding="utf-8")
    return table


def plot_pace_run(model_dir: str | Path, output_dir: str | Path | None = None) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = Path(model_dir)
    output = Path(output_dir) if output_dir else directory
    output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    file = directory / ("validation_predictions.parquet" if metadata.get("kind") == "neural_pace" else "predictions.parquet")
    frame = pd.read_parquet(file)
    if "split" in frame:
        frame = frame[frame["split"] == "validation"]
    target = frame["target_lap_time"]
    prediction = frame["prediction"]
    baseline = frame["prior_clean_median_5"]
    error = (prediction - target).abs()
    base_error = (baseline - target).abs()
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    names = ["MAE", "Median AE", "90th percentile AE"]
    indexes = np.arange(3)
    axes[0, 0].bar(indexes - .18, [base_error.mean(), base_error.median(), base_error.quantile(.9)], .36, label="Recent-lap median", color="#a6abb3")
    axes[0, 0].bar(indexes + .18, [error.mean(), error.median(), error.quantile(.9)], .36, label="Selected predictor", color="#276fbf")
    axes[0, 0].set_xticks(indexes, names)
    axes[0, 0].set_ylabel("Absolute error (seconds)")
    axes[0, 0].legend(frameon=False)
    axes[0, 0].set_title("Validation error: report the full trade-off")
    compare = frame.assign(model_error=error, baseline_error=base_error).groupby("session_key")[["model_error", "baseline_error"]].mean()
    indexes = np.arange(len(compare))
    axes[0, 1].barh(indexes - .18, compare.baseline_error, .36, color="#a6abb3", label="Baseline")
    axes[0, 1].barh(indexes + .18, compare.model_error, .36, color="#276fbf", label="Model")
    axes[0, 1].set_yticks(indexes, compare.index.astype(str))
    axes[0, 1].set_xlabel("Mean absolute error (seconds)")
    axes[0, 1].set_ylabel("Race session key")
    axes[0, 1].set_title("Race-level variation")
    axes[1, 0].hist(base_error.clip(upper=5), bins=50, alpha=.5, label="Baseline", color="#a6abb3")
    axes[1, 0].hist(error.clip(upper=5), bins=50, alpha=.5, label="Model", color="#276fbf")
    axes[1, 0].set_xlabel("Absolute error (seconds; values >5 clipped for display)")
    axes[1, 0].set_ylabel("Laps")
    axes[1, 0].set_title("Error distribution")
    sample = frame.sample(n=min(3000, len(frame)), random_state=42)
    axes[1, 1].scatter(sample["target_lap_time"], sample["prediction"], s=6, alpha=.2, color="#276fbf")
    limits = [float(target.min()), float(target.max())]
    axes[1, 1].plot(limits, limits, color="#666666", lw=1)
    axes[1, 1].set_xlabel("Observed lap time (seconds)")
    axes[1, 1].set_ylabel("Forecast lap time (seconds)")
    axes[1, 1].set_title("Validation forecasts")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
    fig.suptitle(f"Pitwall Bench · {directory.name}\nValidation only · {frame.session_key.nunique()} races · {len(frame):,} clean laps", fontsize=14)
    path = output / "pace_validation.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    table = compare_validation_runs(args.run, args.output)
    for run in args.run:
        plot_pace_run(run)
    print(table[["run", "mae_s", "baseline_mae_s", "paired_mae_difference_s"]].to_json(orient="records", indent=2))


if __name__ == "__main__":
    main()
