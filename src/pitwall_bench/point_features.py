"""Bounded-history inference optimization with the batch feature contract.

Only the last ten clean laps, last six current-stint clean laps and most recent
received lap can affect any selected feature. The total clean-history count is
preserved explicitly. The original batch builder remains the single formula
implementation, so this helper reduces redundant work rather than redefines it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .forecast import _clean, build_features


def current_features(history: pd.DataFrame, current: dict) -> pd.DataFrame:
    required = {"session_key", "driver_number", "lap_number", "date_start", "lap_duration"}
    if required - set(history):
        raise ValueError("Historical feature records are missing required columns")
    past = history.copy().reset_index(drop=True)
    past["date_start"] = pd.to_datetime(past["date_start"], utc=True, errors="coerce")
    past["lap_duration"] = pd.to_numeric(past["lap_duration"], errors="coerce")
    computed_end = past["date_start"] + pd.to_timedelta(past["lap_duration"], unit="s")
    if "lap_end_time" not in past:
        past["lap_end_time"] = computed_end
    else:
        past["lap_end_time"] = pd.to_datetime(past["lap_end_time"], utc=True, errors="coerce").fillna(computed_end)
    if "available_at" not in past:
        past["available_at"] = past["lap_end_time"]
    else:
        past["available_at"] = pd.to_datetime(past["available_at"], utc=True, errors="coerce").fillna(past["lap_end_time"])
    if (past["available_at"] < past["lap_end_time"]).any():
        raise ValueError("Historical duration was published before completion")
    cutoff = pd.to_datetime(current["date_start"], utc=True)
    past = past[(past["session_key"] == current["session_key"])
                & (pd.to_numeric(past["driver_number"]) == float(current["driver_number"]))
                & (past["lap_number"] < current["lap_number"])
                & (past["date_start"] < cutoff) & (past["available_at"] <= cutoff)]
    past = past.sort_values(["date_start", "lap_number"], kind="stable")
    clean_indices = [index for index, record in zip(past.index, past.to_dict("records"), strict=True) if _clean(record)]
    if len(clean_indices) < 3:
        raise ValueError("At least three completed clean historical laps are required")
    retain = set(clean_indices[-10:])
    # This also preserves unusual source stint-number corrections without
    # assuming current-stint laps are consecutive in the raw archive.
    same_stint = [index for index in clean_indices if past.loc[index].get("stint_number", -1) == current.get("stint_number", -2)]
    retain.update(same_stint[-6:])
    retain.add(past.index[-1])
    reduced = past.loc[sorted(retain)]
    rows = pd.concat([reduced, pd.DataFrame([current])], ignore_index=True)
    built = build_features(rows)
    result = built[(built["session_key"] == current["session_key"])
                   & (pd.to_numeric(built["driver_number"]) == float(current["driver_number"]))
                   & (built["lap_number"] == current["lap_number"])].copy()
    if len(result) != 1:
        raise ValueError("Current feature identity is ambiguous")
    result["clean_history_count"] = min(len(clean_indices), 100)
    return result
