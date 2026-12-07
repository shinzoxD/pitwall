"""Refit the previously selected Extra Trees recipe without a new model screen.

This training-only module exports ordinary sklearn estimators. Forecast feature
and prediction code remains unchanged; its hash and this fitter's frozen source
are recorded separately. Final-test observations never enter feature creation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import platform
import shutil
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from . import forecast
from .forecast import (
    FEATURES,
    CausalBaselineResidual,
    _conformal_quantile,
    assign_splits,
    build_features,
    make_preprocessor,
    metrics,
    predict_bundle,
)


@dataclass(frozen=True)
class FixedTreeConfig:
    seed: int = 73
    n_estimators: int = 250
    max_depth: int = 15
    min_samples_leaf: int = 8
    max_features: float = 0.85
    cpu_threads: int = 2

    def __post_init__(self):
        if asdict(self) != {
            "seed": 73,
            "n_estimators": 250,
            "max_depth": 15,
            "min_samples_leaf": 8,
            "max_features": 0.85,
            "cpu_threads": 2,
        }:
            raise ValueError(
                "This refit fixes the original selected recipe; no hyperparameter screen"
            )


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def train_fixed_tree(data_path: str | Path, output_dir: str | Path) -> dict:
    started = time.perf_counter()
    cfg = FixedTreeConfig()
    source, output = Path(data_path), Path(output_dir)
    if output.exists():
        raise FileExistsError("Fixed recipe output must be a new directory")
    dataset_hash = _sha(source)
    sources = {"forecast.py": _sha(forecast.__file__), "fixed_tree.py": _sha(__file__)}
    raw = pd.read_parquet(source)
    catalog = assign_splits(raw[["session_key", "session_date"]].drop_duplicates(), raw)
    mapping = catalog.set_index("session_key").split.to_dict()
    development = raw.loc[~raw.session_key.map(mapping).eq("test")].copy()
    features = build_features(development)
    features["split"] = features.session_key.map(mapping)
    eligible = features.loc[features.target_eligible].copy()
    parts = {
        name: eligible.loc[eligible.split.eq(name)].copy()
        for name in ["train", "validation", "calibration"]
    }
    if any(len(part) < 20 for part in parts.values()):
        raise ValueError(
            "At least twenty eligible train/validation/calibration rows are required"
        )
    training, validation, calibration = (
        parts[name] for name in ["train", "validation", "calibration"]
    )
    output.mkdir(parents=True)
    for name in sources:
        destination = output / "source/pitwall_bench" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(__file__).with_name(name), destination)
    identity = {
        "dataset_sha256": dataset_hash,
        "source_sha256": sources,
        "config": asdict(cfg),
        "feature_allowlist": FEATURES,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
        },
    }
    protocol = {
        "identity": identity,
        "point_selection": "fixed previously selected Extra Trees seed73 recipe",
        "reference": "fixed previously selected last-clean baseline; no new baseline selection",
        "intervals": "original fixed quantile recipe on training; correction on calibration only",
        "test_status": "locked; final observations excluded before feature construction",
    }
    (output / "protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )
    point = Pipeline(
        [
            ("features", make_preprocessor()),
            (
                "model",
                ExtraTreesRegressor(
                    n_estimators=cfg.n_estimators,
                    max_depth=cfg.max_depth,
                    min_samples_leaf=cfg.min_samples_leaf,
                    max_features=cfg.max_features,
                    n_jobs=cfg.cpu_threads,
                    random_state=cfg.seed,
                ),
            ),
        ]
    )
    xt = training[FEATURES]
    yt = (training.target_lap_time - training.prior_clean_median_5).to_numpy(float)
    quantiles = []
    with threadpool_limits(limits=cfg.cpu_threads):
        point.fit(xt, yt)
        for q in [0.05, 0.95]:
            model = Pipeline(
                [
                    ("features", make_preprocessor()),
                    (
                        "model",
                        HistGradientBoostingRegressor(
                            loss="quantile",
                            quantile=q,
                            max_iter=220,
                            max_leaf_nodes=11,
                            learning_rate=0.06,
                            min_samples_leaf=45,
                            l2_regularization=10.0,
                            early_stopping=False,
                            random_state=cfg.seed,
                        ),
                    ),
                ]
            )
            model.fit(xt, yt)
            quantiles.append(model)
    bundle = {
        "point": point,
        "lower": quantiles[0],
        "upper": quantiles[1],
        "conformal_correction_s": 0.0,
        "selected_model": "extra_trees",
        "best_baseline_name": "baseline_last_clean",
        "best_baseline": CausalBaselineResidual("last_clean"),
        "features": FEATURES,
        "seed": cfg.seed,
        "profile": "standard_fixed_refit",
        "estimand": "clean dry green non-pit lap at lap-start; retrospective archive reconstruction",
    }
    with threadpool_limits(limits=cfg.cpu_threads):
        _, lo, hi = predict_bundle(bundle, calibration)
        y = calibration.target_lap_time.to_numpy(float)
        bundle["conformal_correction_s"] = _conformal_quantile(
            np.maximum(lo - y, y - hi)
        )
        reports, tables = {}, []
        for name in ["validation", "calibration"]:
            frame = parts[name]
            prediction, lower, upper = predict_bundle(bundle, frame)
            y = frame.target_lap_time.to_numpy(float)
            baseline = frame.prior_clean_last.to_numpy(float)
            reports[name] = {
                **metrics(y, prediction),
                "interval_coverage": float(np.mean((y >= lower) & (y <= upper))),
                "mean_interval_width_s": float(np.mean(upper - lower)),
                "baseline": metrics(y, frame.prior_clean_median_5.to_numpy(float)),
                "best_baseline": {
                    "name": "baseline_last_clean",
                    **metrics(y, baseline),
                },
            }
            saved = frame[
                [
                    "row_id",
                    "session_key",
                    "session_date",
                    "driver_number",
                    "lap_number",
                    "split",
                    "target_lap_time",
                    "prior_clean_median_5",
                ]
            ].copy()
            saved["prediction"], saved["lower_90"], saved["upper_90"] = (
                prediction,
                lower,
                upper,
            )
            saved["best_baseline_prediction"] = baseline
            tables.append(saved)
    joblib.dump(bundle, output / "pace_bundle.joblib", compress=3)
    pd.concat(tables).to_parquet(output / "predictions.parquet", index=False)
    split_manifest = {}
    for name in ["train", "validation", "calibration", "test"]:
        assigned = sorted(
            int(key) for key in catalog.loc[catalog.split.eq(name), "session_key"]
        )
        frame = parts.get(name)
        split_manifest[name] = {
            "assigned_sessions": assigned,
            "sessions": assigned
            if frame is None
            else sorted(int(key) for key in frame.session_key.unique()),
            "rows": None if frame is None else len(frame),
            "first_date": str(
                catalog.loc[catalog.split.eq(name), "session_date"].min()
            ),
            "last_date": str(catalog.loc[catalog.split.eq(name), "session_date"].max()),
        }
    report = {
        "kind": "fixed_extra_trees_refit",
        "identity": identity,
        "config": asdict(cfg),
        "dataset_sha256": dataset_hash,
        "model_sha256": _sha(output / "pace_bundle.joblib"),
        "forecast_source_sha256": sources["forecast.py"],
        "training_source_sha256": sources,
        "feature_allowlist": FEATURES,
        "selected_model": "extra_trees",
        "seed": cfg.seed,
        "profile": "standard_fixed_refit",
        "estimand": bundle["estimand"],
        "splits": split_manifest,
        "best_baseline_name": "baseline_last_clean",
        "validation_models": {"extra_trees": reports["validation"]},
        "selection_criterion": "Fixed prior selected point recipe and reference; no new model selection",
        "conformal_correction_s": bundle["conformal_correction_s"],
        "interval_method": "Original fixed 5th/95th quantile recipe plus separate calibration correction",
        "validation_interval_scope": "Retrospective post-calibration diagnostic, not prospective validation-date coverage",
        "test_status": "locked; not evaluated",
        "elapsed_seconds": time.perf_counter() - started,
        **reports,
    }
    if _sha(source) != dataset_hash or any(
        _sha(Path(__file__).with_name(name)) != digest
        for name, digest in sources.items()
    ):
        raise ValueError("Source/data changed during fixed refit; no completed marker")
    (output / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    return report
