"""Public prediction API for new, causally observed lap records.

Artifact integrity is verified independently of the incoming observations: a
new race need not have the training dataset's checksum. Historical experiment
evaluation uses the stricter dataset-bound loader in learned_rollout.py.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from . import forecast
from .forecast import FEATURES
from .learned_rollout import recursive_forecast
from .pace_artifacts import verify_pace_dependencies


def evaluate_verified_model(data_path: str | Path, model_dir: str | Path) -> dict:
    """Guarded final evaluation, including optional ensemble dependencies.

    This public entry verifies inference dependencies even before the legacy
    dataset-bound evaluator reuses an existing cached final result.
    """
    PacePredictor.from_directory(model_dir)
    return forecast.evaluate_locked_test(data_path, model_dir)


@dataclass
class PacePredictor:
    bundle: dict[str, Any]
    metadata: dict[str, Any]

    @classmethod
    def from_directory(cls, model_dir: str | Path) -> "PacePredictor":
        directory = Path(model_dir)
        metadata = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
        verify_pace_dependencies(metadata)
        path = directory / "pace_bundle.joblib"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != metadata["model_sha256"]:
            raise ValueError("Pace model artifact checksum mismatch")
        if hashlib.sha256(Path(forecast.__file__).read_bytes()).hexdigest() != metadata["forecast_source_sha256"]:
            raise ValueError("Pace feature implementation differs from fitted experiment")
        bundle = joblib.load(path)
        verify_pace_dependencies(metadata, bundle)
        if bundle["features"] != FEATURES:
            raise ValueError("Pace model feature contract mismatch")
        estimator = getattr(bundle.get("point"), "named_steps", {}).get("model")
        if estimator is not None and hasattr(estimator, "n_jobs"):
            estimator.n_jobs = 1
        return cls(bundle, metadata)

    def predict(self, observations: pd.DataFrame, session_key: int, driver_number: int,
                start_lap: int, horizon: int = 1, compound_plan: dict[int, str] | None = None,
                assumed_pit_loss: float = 0., assumed_outlap_penalty: float = 0.) -> dict[str, Any]:
        """Incoming data includes completed history plus current known tyre state.

        The current target's duration may be empty. Future rows, if present in an
        archive, are discarded at the initial information boundary. Missing
        publication timestamps imply zero extra feed latency, stated in output.
        """
        frame = observations.copy(deep=True)
        required = {"date_start", "lap_duration", "session_key", "driver_number", "lap_number", "compound", "tyre_age"}
        if required - set(frame):
            raise ValueError(f"Prediction observations missing: {sorted(required - set(frame))}")
        frame["date_start"] = pd.to_datetime(frame["date_start"], utc=True, errors="coerce")
        frame["lap_duration"] = pd.to_numeric(frame["lap_duration"], errors="coerce")
        if "lap_end_time" not in frame:
            frame["lap_end_time"] = frame["date_start"] + pd.to_timedelta(frame["lap_duration"], unit="s")
        latency_assumption = "provided publication timestamps"
        if "available_at" not in frame:
            frame["available_at"] = frame["lap_end_time"]
            latency_assumption = "zero additional publication latency where timestamps were absent"
        path = recursive_forecast(self.bundle, frame, session_key, driver_number, start_lap,
                                  horizon, compound_plan, assumed_pit_loss, assumed_outlap_penalty)
        return {"model_sha256": self.metadata["model_sha256"],
                "training_dataset_sha256": self.metadata["dataset_sha256"],
                "prediction_kind": "conditional dry green racing pace with recursively generated future history",
                "session_key": session_key, "driver_number": driver_number, "start_lap": start_lap,
                "horizon": horizon, "forecasts": path.to_dict("records"),
                "assumptions": {"weather_and_gaps": "held at initial known values", "feed_latency": latency_assumption,
                                "historical_quality": "provided clean/pit/neutralization flags where available; absent flags imply no known exclusion",
                                "tyres": "held unchanged except explicit plan", "pit_loss_s": assumed_pit_loss,
                                "outlap_penalty_s": assumed_outlap_penalty},
                "interval_scope": "multistep and cumulative confidence intervals have not been established"}

    def benchmark_latency(self, observations: pd.DataFrame, session_key: int, driver_number: int,
                          start_lap: int, repetitions: int = 30, warmup: int = 3) -> dict:
        """Warm end-to-end one-lap prediction latency; excludes loading from disk."""
        if repetitions < 5 or warmup < 0:
            raise ValueError("At least five repetitions and nonnegative warmup required")
        arguments = (observations, session_key, driver_number, start_lap)
        for _ in range(warmup):
            self.predict(*arguments)
        timings = []
        for _ in range(repetitions):
            start = time.perf_counter()
            self.predict(*arguments)
            timings.append((time.perf_counter() - start) * 1000)
        return {"scope": "warm causal feature construction + one-lap point forecast; excludes artifact/disk load",
                "device": "cpu", "batch_size": 1, "tree_threads": 1,
                "repetitions": repetitions, "warmup": warmup,
                "p50_ms": float(np.quantile(timings, .5)), "p95_ms": float(np.quantile(timings, .95)),
                "model_sha256": self.metadata["model_sha256"]}
