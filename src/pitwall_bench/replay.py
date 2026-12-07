"""A deliberately restrictive archive replay view for strategy observations."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

# Unknown archive columns are excluded by default. Retrospective quality labels,
# sector targets, final stint boundaries and future results never enter this view.
VISIBLE_COLUMNS = (
    "session_key", "year", "country_name", "circuit_short_name", "circuit_key",
    "session_date", "driver_number", "lap_number", "date_start", "lap_end_time",
    "available_at", "lap_duration", "compound", "tyre_age", "stint_number",
    "stint_start_lap", "is_pit_out_lap", "track_temperature", "air_temperature",
    "rainfall", "humidity", "wind_speed", "weather_observed_at", "weather_available_at", "interval",
    "gap_to_leader", "interval_observed_at", "interval_available_at", "source_missing_laps_before",
)


@dataclass(frozen=True)
class ReplaySnapshot:
    timestamp: pd.Timestamp
    completed_laps: pd.DataFrame

    @property
    def latest(self) -> pd.DataFrame:
        """Last completed lap per driver (not a claim of live in-progress state)."""
        return self.completed_laps.sort_values("available_at").groupby("driver_number", as_index=False).tail(1).reset_index(drop=True)

    def as_dict(self) -> dict[str, Any]:
        return {"timestamp": self.timestamp.isoformat(), "completed_laps": self.completed_laps.to_dict("records")}


class ReplayEngine:
    def __init__(self, laps: pd.DataFrame | str | Path, session_key: int | None = None):
        frame = pd.read_parquet(laps) if isinstance(laps, (str, Path)) else laps.copy(deep=True)
        required = {"date_start", "lap_duration", "driver_number", "lap_number"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"Replay missing columns: {sorted(missing)}")
        if session_key is not None:
            frame = frame[frame["session_key"] == session_key].copy()
        elif "session_key" in frame and frame["session_key"].nunique() > 1:
            raise ValueError("Select one session for a replay")
        for column in ("date_start", "lap_end_time", "available_at", "session_date", "weather_observed_at", "interval_observed_at", "weather_available_at", "interval_available_at"):
            if column in frame:
                frame[column] = pd.to_datetime(frame[column], utc=True, errors="coerce", format="mixed")
        if "lap_end_time" not in frame:
            frame["lap_end_time"] = frame["date_start"] + pd.to_timedelta(frame["lap_duration"], unit="s")
        if "available_at" not in frame:
            frame["available_at"] = frame["lap_end_time"]
        if (frame["available_at"] < frame["lap_end_time"]).any():
            raise ValueError("Lap target cannot be available before lap completion")
        for column in ("weather_observed_at", "interval_observed_at", "weather_available_at", "interval_available_at"):
            if column in frame and (frame[column] > frame["date_start"]).any():
                raise ValueError(f"Future observation in {column}")
        self._frame = frame

    def at(self, timestamp: str | pd.Timestamp) -> ReplaySnapshot:
        timestamp = pd.Timestamp(timestamp)
        if timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize("UTC")
        else:
            timestamp = timestamp.tz_convert("UTC")
        columns = [column for column in VISIBLE_COLUMNS if column in self._frame]
        visible_mask = ((self._frame["available_at"] <= timestamp) &
                        (self._frame["date_start"] <= timestamp) &
                        (self._frame["lap_end_time"] >= self._frame["date_start"]))
        visible = self._frame.loc[visible_mask, columns].copy(deep=True)
        visible = visible.sort_values(["available_at", "driver_number", "lap_number"]).reset_index(drop=True)
        return ReplaySnapshot(timestamp, visible)
