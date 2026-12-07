"""Validation-only replay through the actual public new-race prediction API.

Each call receives completed, published driver history plus a current context
whose duration is missing. Its result is compared with independently batched
features on exactly the same target. No fitting or final-test scoring occurs.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import forecast, predictors, feed_stress

KNOWN_STATE = [
    "session_key",
    "session_date",
    "year",
    "country_name",
    "circuit_short_name",
    "driver_number",
    "lap_number",
    "date_start",
    "compound",
    "tyre_age",
    "stint_number",
    "track_temperature",
    "air_temperature",
    "rainfall",
    "interval",
    "gap_to_leader",
    "weather_observed_at",
    "weather_available_at",
    "interval_observed_at",
    "interval_available_at",
]


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def incoming_observations(
    driver_laps: pd.DataFrame, session: int, driver: int, lap: int
):
    """Build the received-history input without passing current/future outcomes."""
    selected = driver_laps.loc[
        driver_laps.session_key.eq(session)
        & pd.to_numeric(driver_laps.driver_number).eq(driver)
    ]
    target = selected.loc[selected.lap_number.eq(lap)]
    if len(target) != 1:
        raise ValueError("Replay target identity must exist exactly once")
    current = target.iloc[0]
    cutoff = pd.Timestamp(current.date_start)
    visible = selected.loc[
        selected.lap_number.lt(lap)
        & selected.date_start.lt(cutoff)
        & selected.available_at.le(cutoff)
    ].copy()
    if visible.empty or not visible.lap_end_time.le(cutoff).all():
        raise ValueError("Replay history must be completed and received by the cutoff")
    context = {key: current[key] for key in KNOWN_STATE if key in current.index}
    context.update(lap_duration=np.nan, lap_end_time=pd.NaT, available_at=pd.NaT)
    observations = pd.concat([visible, pd.DataFrame([context])], ignore_index=True)
    return observations, {
        "received_history_rows": len(visible),
        "cutoff": cutoff.isoformat(),
        "latest_received_at": visible.available_at.max().isoformat(),
        "current_duration_missing": bool(pd.isna(observations.iloc[-1].lap_duration)),
    }


def run_audit(
    data_path: str | Path,
    model_dir: str | Path,
    output_dir: str | Path,
    delays: tuple[float, ...] = (0.0, 120.0),
    tolerance_s: float = 1e-6,
) -> dict:
    data_path, model_dir, output = map(Path, (data_path, model_dir, output_dir))
    if output.exists():
        raise FileExistsError("Public API replay destination must be new")
    if delays != (0.0, 120.0) or tolerance_s != 1e-6:
        raise ValueError(
            "This declared audit fixes zero/120-second delays and 1e-6-second parity tolerance"
        )
    predictor = predictors.load_predictor(model_dir)
    dataset_hash = _sha(data_path)
    if dataset_hash != predictor.metadata["dataset_sha256"]:
        raise ValueError(
            "Replay must use the fitted historical corpus, not an external or remapped dataset"
        )
    metadata_path = model_dir / "metrics.json"
    metadata_hash = _sha(metadata_path)
    model_path = model_dir / (
        "point_model.cbm"
        if predictor.metadata.get("kind") == "native_catboost_pace"
        else "pace_bundle.joblib"
    )
    model_hash = _sha(model_path)
    if model_hash != predictor.metadata["model_sha256"]:
        raise ValueError("Loaded point identity differs from current model bytes")
    names = [
        "__init__.py",
        "analysis.py",
        "forecast.py",
        "inference.py",
        "point_features.py",
        "learned_rollout.py",
        "pace_artifacts.py",
        "predictors.py",
        "boosting.py",
        "ensemble.py",
        "neural.py",
        "feed_stress.py",
        "latency_training.py",
        "replay_api_audit.py",
    ]
    sources = {name: _sha(Path(__file__).with_name(name)) for name in names}
    raw = pd.read_parquet(data_path)
    validation = feed_stress.validation_laps(raw)
    prepared = {}
    cohorts = {}
    for delay in delays:
        delayed = feed_stress.delay_lap_publication(validation, delay)
        features = forecast.build_features(delayed)
        features = features.loc[features.target_eligible].sort_values(
            ["prediction_time", "session_key", "driver_number", "lap_number"]
        )
        if features.empty or features.row_id.duplicated().any():
            raise ValueError(
                "Each replay delay requires a nonempty unique target cohort"
            )
        identities = features[
            ["row_id", "session_key", "driver_number", "lap_number", "target_lap_time"]
        ].sort_values("row_id")
        payload = identities.to_csv(
            index=False, float_format="%.17g", lineterminator="\n"
        ).encode()
        cohorts[str(delay)] = {
            "targets": len(features),
            "races": int(features.session_key.nunique()),
            "identities_and_labels_sha256": hashlib.sha256(payload).hexdigest(),
        }
        prepared[delay] = (delayed, features)
    output.mkdir(parents=True)
    for name in sources:
        target = output / "source/pitwall_bench" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(__file__).with_name(name), target)
    plan = {
        "role": "Exhaustive validation public-API/batch parity and received-history replay; no fitting or final scoring",
        "dataset_sha256": dataset_hash,
        "model_sha256": model_hash,
        "metrics_sha256": metadata_hash,
        "source_sha256": sources,
        "additional_lap_delay_seconds": list(delays),
        "tolerance_s": tolerance_s,
        "planned_target_cohorts": cohorts,
        "cohort": "Every eligible target separately in each fixed delay; report common support separately",
        "timing_scope": "Received-input construction plus public one-lap predict; excludes load, batch reference and proof serialization",
        "reference_scope": "Batch causal features from validation-only rows, same delayed publication and frozen point model",
        "versions": {
            name: importlib.metadata.version(name)
            for name in ["numpy", "pandas", "scikit-learn", "torch", "catboost"]
        },
        "limitations": [
            "Corrected archive with assumed publication timing, not an original live feed",
            "Historical clean annotations are archival; current and future target outcomes are absent from API input",
            "Only lap-result publication is delayed; weather/gap channels stay recorded",
            "Validation results are development evidence, not an unbiased final performance claim",
            "All-target supports differ by delay; compare common-target MAEs to assess a delay effect",
            "Torch/numeric pools use two threads; CatBoost retains its library prediction-thread default",
        ],
    }
    (output / "protocol.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    protocol_hash = _sha(output / "protocol.json")
    # Two Torch threads reproduce the existing portable CPU inference contract.
    import torch

    torch.set_num_threads(2)
    records = []
    journal = output / "progress.jsonl"
    with threadpool_limits(limits=2), journal.open("x", encoding="utf-8") as stream:
        for delay in delays:
            delayed, features = prepared[delay]
            base = features.prior_clean_median_5.to_numpy(float)
            point = predictor.bundle.get("point")
            expected = (
                base
                if point is None
                else base + point.predict(features[forecast.FEATURES])
            )
            groups = {
                (int(session), int(driver)): group
                for (session, driver), group in delayed.groupby(
                    ["session_key", "driver_number"]
                )
            }
            for index, (row, reference) in enumerate(
                zip(features.itertuples(), expected, strict=True)
            ):
                session, driver, lap = (
                    int(row.session_key),
                    int(row.driver_number),
                    int(row.lap_number),
                )
                started = time.perf_counter()
                observations, witness = incoming_observations(
                    groups[session, driver], session, driver, lap
                )
                result = predictor.predict(
                    observations, session, driver, lap, horizon=1
                )
                elapsed = (time.perf_counter() - started) * 1000
                identity = {
                    "model_sha256": model_hash,
                    "training_dataset_sha256": dataset_hash,
                    "session_key": session,
                    "driver_number": driver,
                    "start_lap": lap,
                    "horizon": 1,
                }
                forecasts = result.get("forecasts")
                if (
                    any(result.get(key) != value for key, value in identity.items())
                    or not isinstance(forecasts, list)
                    or len(forecasts) != 1
                    or forecasts[0].get("lap_number") != lap
                ):
                    raise ValueError(
                        f"Public API response identity/horizon differs at {row.row_id}"
                    )
                prediction = float(result["forecasts"][0]["predicted_lap_time_s"])
                error = abs(prediction - float(reference))
                record = {
                    "row_id": row.row_id,
                    "session_key": session,
                    "driver_number": driver,
                    "lap_number": lap,
                    "target_lap_time": float(row.target_lap_time),
                    "additional_lap_delay_s": delay,
                    "batch_prediction": float(reference),
                    "public_prediction": prediction,
                    "parity_abs_s": error,
                    "received_input_and_predict_ms": elapsed,
                    **witness,
                }
                records.append(record)
                stream.write(json.dumps(record, allow_nan=False) + "\n")
                if not np.isfinite(prediction) or error > tolerance_s:
                    stream.flush()
                    raise ValueError(
                        f"Public API differs from batch at {row.row_id}, delay={delay}: {error}"
                    )
                if (index + 1) % 250 == 0:
                    stream.flush()
                    print(
                        json.dumps(
                            {
                                "delay_s": delay,
                                "completed": index + 1,
                                "total": len(features),
                                "max_abs_parity_s": max(
                                    item["parity_abs_s"] for item in records
                                ),
                            }
                        ),
                        flush=True,
                    )
    table = pd.DataFrame(records)
    if table.duplicated(["row_id", "additional_lap_delay_s"]).any():
        raise ValueError("Replay produced duplicate target/condition identities")
    common = table.groupby("row_id").size().eq(len(delays))
    table["common_across_all_delays"] = table.row_id.isin(common.index[common])
    summaries = {}
    for delay, group in table.groupby("additional_lap_delay_s"):
        shared = group.loc[group.common_across_all_delays]
        summaries[str(delay)] = {
            "targets": len(group),
            "races": int(group.session_key.nunique()),
            "max_abs_parity_s": float(group.parity_abs_s.max()),
            "mae_s": float(
                (group.public_prediction - group.target_lap_time).abs().mean()
            ),
            "common_targets": len(shared),
            "common_target_mae_s": float(
                (shared.public_prediction - shared.target_lap_time).abs().mean()
            ),
            "latency_p50_ms": float(group.received_input_and_predict_ms.quantile(0.5)),
            "latency_p95_ms": float(group.received_input_and_predict_ms.quantile(0.95)),
        }
    if (
        _sha(data_path) != dataset_hash
        or _sha(metadata_path) != metadata_hash
        or _sha(model_path) != model_hash
        or _sha(output / "protocol.json") != protocol_hash
        or any(
            _sha(Path(__file__).with_name(name)) != digest
            for name, digest in sources.items()
        )
        or any(
            _sha(output / "source/pitwall_bench" / name) != digest
            for name, digest in sources.items()
        )
    ):
        raise ValueError("Public replay source/model/data changed; no completed report")
    table.to_parquet(output / "predictions.parquet", index=False)
    report = {
        **plan,
        "protocol_sha256": protocol_hash,
        "passed": True,
        "public_prediction_calls": len(table),
        "delays": summaries,
        "common_targets": int(common.sum()),
        "all_current_durations_missing": bool(table.current_duration_missing.all()),
        "max_abs_parity_s": float(table.parity_abs_s.max()),
        "predictions_sha256": _sha(output / "predictions.parquet"),
        "journal_sha256": _sha(journal),
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run_audit(args.data, args.model_dir, args.output), indent=2))


if __name__ == "__main__":
    main()
