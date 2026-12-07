"""Training-only empirical simulator priors with an explicit assumption ledger.

An observed within-stint slope mixes tyre effects, fuel, track evolution and
driver management. An assumed fuel coefficient is required to obtain a useful
effective wear prior. This is not identification of physical tyre dynamics.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .forecast import assign_splits, build_features
from .sim import RaceConfig


def fit_simulator_priors(data_path: str | Path, output_dir: str | Path,
                         assumed_fuel_effect_per_lap: float = -.035) -> dict:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    raw = pd.read_parquet(data_path)
    features = assign_splits(build_features(raw), raw)
    training_sessions = set(features.loc[features["split"] == "train", "session_key"])
    data = raw[raw["session_key"].isin(training_sessions)].copy()
    if "is_clean_target" in data:
        data = data[data["is_clean_target"].fillna(False)]
    else:
        for flag in ["is_pit_in_lap", "is_pit_out_lap", "is_neutralized"]:
            if flag in data:
                data = data[~data[flag].fillna(False)]
    data = data[data["compound"].isin(["MEDIUM", "HARD"]) & data["lap_duration"].between(40, 180)].copy()
    estimates = []
    noise = []
    for keys, stint in data.groupby(["session_key", "driver_number", "stint_number", "compound"]):
        stint = stint.dropna(subset=["tyre_age", "lap_duration"]).sort_values("tyre_age")
        if len(stint) < 6 or np.ptp(stint["tyre_age"]) < 5:
            continue
        age = stint["tyre_age"].to_numpy(float)
        pace = stint["lap_duration"].to_numpy(float)
        # Robust pairwise slopes reduce single-lap disturbances. Pairs at least
        # three laps apart avoid amplifying high-frequency timing noise.
        slopes = [(pace[j] - pace[i]) / (age[j] - age[i])
                  for i in range(len(age)) for j in range(i + 1, len(age)) if age[j] - age[i] >= 3]
        if not slopes:
            continue
        observed_slope = float(np.median(slopes))
        effective_wear = observed_slope - assumed_fuel_effect_per_lap
        intercept = float(np.median(pace - observed_slope * age))
        residual = pace - (intercept + observed_slope * age)
        residual_scale = float(1.4826 * np.median(np.abs(residual - np.median(residual))))
        noise.append(residual_scale)
        estimates.append({"session_key": int(keys[0]), "driver_number": int(keys[1]),
                          "stint_number": float(keys[2]), "compound": keys[3], "laps": len(stint),
                          "observed_net_slope_s_per_lap": observed_slope,
                          "effective_wear_s_per_lap": effective_wear, "residual_scale_s": residual_scale})
    if not estimates:
        raise ValueError("No training stints eligible for effective prior fitting")
    table = pd.DataFrame(estimates)
    values = {}
    for compound in ["MEDIUM", "HARD"]:
        measured = table.loc[table["compound"] == compound, "effective_wear_s_per_lap"].to_numpy(float)
        if len(measured) < 5:
            raise ValueError(f"Fewer than five training stints for {compound}")
        values[compound] = float(np.clip(np.median(measured), .01, .25))
    cfg = RaceConfig(
        base_lap_time=float(data["lap_duration"].median()),
        fuel_effect_per_lap=assumed_fuel_effect_per_lap,
        medium_degradation=values["MEDIUM"], hard_degradation=values["HARD"],
        measurement_noise_std=float(np.clip(np.median(noise), .10, 1.0)),
    )
    config = asdict(cfg)
    report = {
        "dataset_sha256": hashlib.sha256(Path(data_path).read_bytes()).hexdigest(),
        "training_sessions": sorted(int(s) for s in training_sessions), "training_stints": len(table),
        "fitted_quantities": ["median training pace", "effective medium/hard wear priors", "effective residual observation noise"],
        "assumed_fuel_effect_per_lap": assumed_fuel_effect_per_lap,
        "assumed_not_fitted": ["compound offset", "nonlinear wear", "cliff distribution", "pit loss",
                              "process-versus-measurement noise separation", "cross-compound wear correlation"],
        "wear_clip_s_per_lap": [.01, .25],
        "limitations": ["Observed stint slopes confound fuel, tyre, track and driver effects.",
                        "Pooling circuits defines an illustrative average scenario, not a validated circuit-specific car model.",
                        "Exactly-one-stop model cannot express pit-loss-driven changes in stop count."],
        "config": config,
    }
    table.to_csv(output / "training_stint_estimates.csv", index=False)
    (output / "race_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (output / "assumptions.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
