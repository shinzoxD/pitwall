"""Validation-only stress test of delayed publication of completed lap times.

The fitted predictor is never updated. Weather/gap availability and target
quality definitions stay as recorded, so this isolates lap-result feed delay.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import forecast
from .analysis import paired_race_bootstrap
from .forecast import FEATURES, CausalBaselineResidual, assign_splits, build_features, metrics
from .learned_rollout import load_verified_context

DEFAULT_DELAYS = (0., 2., 10., 30., 60., 120.)


def delay_lap_publication(laps: pd.DataFrame, additional_seconds: float) -> pd.DataFrame:
    """Add delay after existing publication time, never after lap start."""
    if not np.isfinite(additional_seconds) or additional_seconds < 0:
        raise ValueError("Additional publication delay must be finite and nonnegative")
    result = laps.copy(deep=True)
    start = pd.to_datetime(result["date_start"], utc=True, errors="coerce")
    computed_end = start + pd.to_timedelta(pd.to_numeric(result["lap_duration"], errors="coerce"), unit="s")
    end = pd.to_datetime(result.get("lap_end_time", computed_end), utc=True, errors="coerce").fillna(computed_end)
    available = pd.to_datetime(result.get("available_at", end), utc=True, errors="coerce").fillna(end)
    if (available < end).any():
        raise ValueError("Recorded publication precedes lap completion")
    result["available_at"] = available + pd.to_timedelta(additional_seconds, unit="s")
    return result


def validation_laps(laps: pd.DataFrame) -> pd.DataFrame:
    """Use only catalog identities/dates to select the existing validation fold."""
    catalog = laps[["session_key", "session_date"]].drop_duplicates()
    assigned = assign_splits(catalog, catalog)
    keys = assigned.loc[assigned.split.eq("validation"), "session_key"]
    return laps.loc[laps.session_key.isin(keys)].copy()


def stress_predictions(bundle: dict, validation: pd.DataFrame, delays=DEFAULT_DELAYS) -> pd.DataFrame:
    """Reconstruct each delayed history; every reference uses that same history."""
    delays = tuple(float(delay) for delay in delays)
    if not delays or delays[0] != 0. or len(set(delays)) != len(delays):
        raise ValueError("Delays must be distinct and start with zero")
    tables = []
    for delay in delays:
        frame = build_features(delay_lap_publication(validation, delay))
        frame = frame.loc[frame.target_eligible].copy()
        if frame.empty:
            raise ValueError(f"No supported validation targets at delay {delay}")
        base = frame.prior_clean_median_5.to_numpy(float)
        point = bundle.get("point")
        saved = frame[["row_id", "session_key", "driver_number", "lap_number", "target_lap_time",
                       "prior_clean_median_5", "prior_clean_last", "laps_since_clean", "clean_history_count"]].copy()
        saved["prediction"] = base if point is None else base + point.predict(frame[FEATURES])
        saved["drift_prediction"] = base + CausalBaselineResidual("drift").predict(frame[FEATURES])
        saved["additional_lap_delay_s"] = delay
        if not np.isfinite(saved[["prediction", "target_lap_time", "drift_prediction"]].to_numpy(float)).all():
            raise ValueError("Nonfinite stress predictions/labels")
        tables.append(saved)
    result = pd.concat(tables, ignore_index=True)
    if result.duplicated(["row_id", "additional_lap_delay_s"]).any():
        raise ValueError("Duplicate stress observation identity")
    # Changing history availability cannot change the target on an overlapping row.
    if result.groupby("row_id").target_lap_time.nunique().gt(1).any():
        raise ValueError("Targets changed across delay conditions")
    common = result.groupby("row_id").size().eq(len(delays))
    result["common_across_all_delays"] = result.row_id.isin(common.index[common])
    return result


def summarize_stress(predictions: pd.DataFrame, bootstrap_repetitions: int = 2000) -> dict:
    zero = predictions.loc[predictions.additional_lap_delay_s.eq(0.)]
    if zero.empty or not predictions.common_across_all_delays.any():
        raise ValueError("Zero-delay reference and common supported targets required")
    output = {"zero_delay_supported_targets": len(zero),
              "common_supported_targets": int(zero.common_across_all_delays.sum()), "delays": []}
    for delay, frame in predictions.groupby("additional_lap_delay_s", sort=True):
        common = frame.loc[frame.common_across_all_delays]
        def score(part):
            target = part.target_lap_time.to_numpy(float)
            return {name: metrics(target, part[column].to_numpy(float)) for name, column in {
                "model": "prediction", "last_clean": "prior_clean_last", "median5": "prior_clean_median_5",
                "clipped_drift": "drift_prediction"}.items()}
        # Reuse the race-cluster bootstrap with an explicitly substituted reference.
        comparison = common.assign(prior_clean_median_5=common.prior_clean_last)
        paired = paired_race_bootstrap(comparison, repetitions=bootstrap_repetitions)
        per_race = [{"session_key": int(session), "targets": len(part), **score(part)}
                    for session, part in common.groupby("session_key")]
        output["delays"].append({"additional_lap_delay_s": float(delay), "supported_targets": len(frame),
            "retained_fraction_of_zero_delay": len(frame) / len(zero), "all_supported": score(frame),
            "common_targets": score(common), "model_minus_last_clean_common": paired,
            "common_mean_laps_since_clean": float(common.laps_since_clean.mean()), "per_race_common": per_race})
    return output


def run_stress(model_dir: str | Path, data_path: str | Path, output_dir: str | Path,
               delays=DEFAULT_DELAYS) -> dict:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ["protocol.json", "report.json", "predictions.parquet"]):
        raise FileExistsError("Use a new feed-stress output directory")
    context = load_verified_context(model_dir, data_path)
    source_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    protocol = {"model_sha256": context.model_sha256, "dataset_sha256": context.dataset_sha256,
        "source_sha256": source_hash, "forecast_source_sha256": hashlib.sha256(Path(forecast.__file__).read_bytes()).hexdigest(),
        "additional_lap_publication_delays_s": list(delays), "partition": "validation only",
        "predictor_update": "none; frozen fitted point predictor", "selection": "no model or delay selected",
        "scope": "Delay added to existing completed-lap publication time; weather/gaps unchanged as recorded",
        "limitations": ["Retrospective archive, not a live-arrival recording",
            "Target eligibility is conditional on clean dry green non-pit outcomes",
            "Post-selection validation robustness diagnostic, not a new independent test",
            "Calibration/final-test predictions and interval claims are excluded"]}
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    validation = validation_laps(context.laps)
    predictions = stress_predictions(context.bundle, validation, delays)
    predictions.to_parquet(output / "predictions.parquet", index=False)
    report = {**protocol, "validation_sessions": sorted(int(key) for key in validation.session_key.unique()),
              "predictions_sha256": hashlib.sha256((output / "predictions.parquet").read_bytes()).hexdigest(),
              **summarize_stress(predictions)}
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != source_hash:
        raise ValueError("Stress implementation changed while running")
    # Recheck source/model/dataset identities before accepting the completed report.
    load_verified_context(model_dir, data_path)
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    plot_stress(report, output / "feed_delay.png")
    return report


def plot_stress(report: dict, destination: str | Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = report["delays"]
    delay = [row["additional_lap_delay_s"] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for key, label in [("model", "Frozen pace model"), ("last_clean", "Last clean lap"),
                       ("median5", "Median of five"), ("clipped_drift", "Clipped drift")]:
        axes[0].plot(delay, [row["common_targets"][key]["mae_s"] for row in rows], "o-", label=label)
    axes[0].set(xlabel="Additional lap-publication delay (seconds)", ylabel="MAE (seconds)",
                title=f"Same {report['common_supported_targets']:,} targets at every delay")
    axes[0].legend(frameon=False)
    axes[1].plot(delay, [row["retained_fraction_of_zero_delay"] * 100 for row in rows], "o-", color="#276fbf")
    axes[1].set(xlabel="Additional lap-publication delay (seconds)", ylabel="Supported targets (% of zero delay)",
                title="Three received clean laps required", ylim=(0, 102))
    fig.suptitle("Validation development diagnostic: lap-result latency only")
    fig.savefig(destination, dpi=160)
    fig.savefig(Path(destination).with_suffix(".svg"))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=2):
        report = run_stress(args.model_dir, args.data, args.output)
    print(json.dumps({"common_supported_targets": report["common_supported_targets"], "delays": [
        {"delay_s": row["additional_lap_delay_s"], "model_mae_s": row["common_targets"]["model"]["mae_s"],
         "last_clean_mae_s": row["common_targets"]["last_clean"]["mae_s"],
         "retained_fraction": row["retained_fraction_of_zero_delay"]} for row in report["delays"]]}, indent=2))


if __name__ == "__main__":
    main()
