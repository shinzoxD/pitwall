"""Cached public OpenF1 ingestion and causal, lap-start feature normalization.

Archive timestamps are event timestamps, not a recording of original publication
times. ``available_at`` therefore uses an explicit configurable latency assumption.
Raw archives and retrospective quality labels are never a policy observation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BASE_URL = "https://api.openf1.org/v1"
ENDPOINTS = ("laps", "stints", "pit", "race_control", "weather", "intervals")
DEFAULT_COUNTRIES = (
    "Bahrain", "Australia", "Spain", "Austria", "United Kingdom", "Hungary",
    "Belgium", "Italy", "Japan", "United Arab Emirates",
)
ASSUMPTIONS = {
    "archive_not_original_live_feed": True,
    "feature_cutoff": "lap start; weather/gaps use backward as-of joins only",
    "target_availability": "approximate lap start + completed duration + configured latency",
    "stint_join": "most recent stint start only; lap_end is ignored",
    "tyre_age": "estimated age at lap START, source initial age plus completed lap offset",
    "pit_labels": "retrospective quality labels from next stint start or pit endpoint; not policy inputs",
    "neutralized_labels": "retrospective overlapping caution intervals; not policy inputs",
    "control_parser": "v3: last announced standing/behind-SC/rolling restart intent activates at SESSION STARTED; pit-exit GREEN does not clear racing cautions",
    "uncertain_release": "rolling/standing release cues are proxies; first two per-driver completed laps after each cue quarantined",
    "pit_lane_time": "not equivalent to incremental pit loss relative to staying on track",
    "source_terms": "https://openf1.org/docs/ ; unofficial historical API; raw data rights separate from code",
}


def _json_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


class OpenF1Client:
    """Sequential, respectful archive client with validated on-disk cache."""

    def __init__(self, data_dir: str | Path, min_interval: float = 1.25,
                 retries: int = 5, timeout: float = 90.0):
        self.data_dir = Path(data_dir)
        self.min_interval = min_interval
        self.retries = retries
        self.timeout = timeout
        self._last_request = 0.0
        self.records: list[dict[str, Any]] = []

    def fetch(self, endpoint: str, params: dict[str, Any], relative: str,
              refresh: bool = False) -> list[dict[str, Any]]:
        url = f"{BASE_URL}/{endpoint}?{urllib.parse.urlencode(params)}"
        path = self.data_dir / "raw" / relative
        meta_path = path.with_suffix(".meta.json")
        if path.exists() and meta_path.exists() and not refresh:
            payload = path.read_bytes()
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            digest = hashlib.sha256(payload).hexdigest()
            if digest != metadata.get("sha256") or metadata.get("url") != url:
                raise ValueError(f"Cache integrity/provenance mismatch: {path}")
            values = json.loads(payload)
            if not isinstance(values, list):
                raise ValueError(f"Expected list in cached response: {path}")
            self.records.append(metadata)
            return values
        failure: Exception | None = None
        for attempt in range(self.retries):
            remaining = self.min_interval - (time.monotonic() - self._last_request)
            if remaining > 0:
                time.sleep(remaining)
            self._last_request = time.monotonic()
            request = urllib.request.Request(
                url, headers={"User-Agent": "PitwallBench/0.1 research archive client", "Accept": "application/json"}
            )
            status = 200
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    payload = response.read()
                    status = response.status
                values = json.loads(payload)
                if not isinstance(values, list):
                    raise ValueError(f"Expected array from {url}")
            except urllib.error.HTTPError as error:
                body = error.read()
                # OpenF1 expresses a legitimate empty query as HTTP404.
                if error.code == 404 and b"No results found" in body:
                    payload, values, status = b"[]", [], 404
                elif error.code in (429, 500, 502, 503, 504):
                    failure = error
                    delay = min(60.0, 2.0 ** (attempt + 1))
                    retry_after = error.headers.get("Retry-After")
                    if retry_after:
                        try:
                            delay = min(120.0, max(delay, float(retry_after)))
                        except ValueError:
                            pass
                    print(f"retry {endpoint} HTTP{error.code} in {delay:.1f}s", flush=True)
                    time.sleep(delay)
                    continue
                else:
                    raise
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
                failure = error
                time.sleep(min(60.0, 2.0 ** (attempt + 1)))
                continue
            metadata = {
                "url": url,
                "retrieved_at": datetime.now(timezone.utc).isoformat(),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "bytes": len(payload), "rows": len(values), "http_status": status,
                "path": str(path.relative_to(self.data_dir)).replace("\\", "/"),
            }
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".json.tmp")
            temporary.write_bytes(payload)
            temporary.replace(path)
            _json_write(meta_path, metadata)
            self.records.append(metadata)
            return values
        raise RuntimeError(f"Failed after {self.retries} attempts: {url}") from failure


def _utc(values: Any) -> Any:
    return pd.to_datetime(values, utc=True, errors="coerce", format="mixed")


def _numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _attach_asof(frame: pd.DataFrame, observations: list[dict[str, Any]],
                 fields: dict[str, str], observed_name: str,
                 by_driver: bool = False, latency_seconds: float = 0.0) -> pd.DataFrame:
    result = frame.copy()
    for output in fields.values():
        result[output] = np.nan
    result[observed_name] = pd.Series(pd.NaT, index=result.index, dtype="datetime64[ns, UTC]")
    available_name = observed_name.replace("observed_at", "available_at")
    result[available_name] = pd.Series(pd.NaT, index=result.index, dtype="datetime64[ns, UTC]")
    if not observations:
        return result
    source = pd.DataFrame(observations)
    source["_observed"] = _utc(source["date"])
    source["_available"] = source["_observed"] + pd.to_timedelta(latency_seconds, unit="s")
    source = source.dropna(subset=["_observed"])
    for driver, index in result.groupby("driver_number").groups.items():
        selected = source[source["driver_number"] == driver] if by_driver else source
        if selected.empty:
            continue
        left = result.loc[index, ["date_start"]].dropna().sort_values("date_start")
        left["_original_index"] = left.index
        right = selected.sort_values("_observed").drop_duplicates("_observed", keep="last")
        columns = ["_observed", "_available", *[name for name in fields if name in right.columns]]
        merged = pd.merge_asof(left, right[columns], left_on="date_start", right_on="_available", direction="backward")
        target_index = merged["_original_index"].to_numpy()
        result.loc[target_index, observed_name] = pd.array(merged["_observed"], dtype="datetime64[ns, UTC]")
        result.loc[target_index, available_name] = pd.array(merged["_available"], dtype="datetime64[ns, UTC]")
        for original, output in fields.items():
            if original in merged:
                result.loc[target_index, output] = _numeric(merged[original]).to_numpy()
    return result


def control_history(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """Shared event-time control parser for lap quality and hazard eligibility.

    Standing/behind-SC/rolling announcements set pending intent, activated at the
    next SESSION STARTED. Announcements never release an existing caution early.
    Pit-exit GREEN is not racing green. Rolling-start cues
    are recorded as uncertain release proxies, not precise physical release.
    """
    active: dict[str, pd.Timestamp] = {}
    intervals: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    states, deployments, starts, ends, yellows, reds, releases = [], [], [], [], [], [], []
    mode, ending, pending_restart = None, False, None
    standing_restart_phase = False
    session_active = False
    last_deployed: dict[str, pd.Timestamp] = {}
    ordered = [(_utc(message.get("date")), index, message) for index, message in enumerate(messages)]
    ordered = sorted((entry for entry in ordered if pd.notna(entry[0])), key=lambda entry: (entry[0], entry[1]))

    def close(keys: list[str], timestamp: pd.Timestamp) -> None:
        nonlocal mode, ending
        for current in keys:
            start = active.pop(current, None)
            if start is not None:
                intervals.append((start, timestamp))
            if current == "safety_car":
                mode, ending = None, False

    for timestamp, _, message in ordered:
        text = str(message.get("message", "")).upper().strip()
        flag = str(message.get("flag", "")).upper()
        scope = str(message.get("scope", ""))
        category = str(message.get("category", ""))
        key = f"flag:{scope}:{message.get('sector')}"
        restart_announcement = re.search(r"\bRACE WILL (?:RESUME|RESTART|START)\b", text)
        if ("BEHIND THE SAFETY CAR" in text and "START" in text) or (
                restart_announcement and "ROLLING START PROCEDURE" in text) or "SAFETY CAR WILL STAY OUT" in text:
            pending_restart = "SC"
        if restart_announcement and re.search(r"\bSTANDING START(?: PROCEDURE)?\b", text):
            # This includes timed announcements such as Interlagos2023. Keep
            # existing SC/red state until the actual restart, not its notice.
            pending_restart = "standing"
        if text in {"STANDING START", "STANDING START PROCEDURE"}:
            # An explicit cue is distinct from a future timed announcement.
            # It can occur after SESSION STARTED during a controlled formation
            # phase; waiting for another session start would never release it.
            # A cue in the already-started phase is a release, not an intent
            # for some later restart. Formation/red-phase cues still cancel
            # an earlier SC-start intention before the next session starts.
            pending_restart = "standing_cue" if not session_active else None
            if "safety_car" in active or standing_restart_phase:
                close(["safety_car"], timestamp)
                releases.append({"date":timestamp,"message":text,"uncertain":True})
            standing_restart_phase = False
        if category == "SessionStatus" and text == "SESSION STARTED":
            session_active = True
            standing_release = pending_restart == "standing" and ("safety_car" in active or "red" in active)
            # Retain the phase after its conservative boundary proxy so that
            # a later explicit cue adds its own quarantine, rather than erasing
            # the old cue-based protection when SC was just closed here.
            standing_restart_phase = standing_release
            starts.append(timestamp)
            # The archive includes pre-session reconnaissance/formation flags.
            # A new session phase resets those local sectors, while SC intent
            # and deployed SC state are handled separately below.
            close([current for current in active if current.startswith("flag:")], timestamp)
            close(["red"], timestamp)
            if pending_restart in {"standing","standing_cue"}:
                close(["safety_car"], timestamp)
                if standing_release:
                    releases.append({"date": timestamp, "message": "SESSION STARTED: ANNOUNCED STANDING START",
                                     "uncertain": True, "release_proxy": "actual_session_restart_after_standing_intent"})
            elif pending_restart == "SC":
                active.setdefault("safety_car", timestamp)
                mode, ending = "SC", False
            pending_restart = None
        if (category == "SessionStatus" and text in {"SESSION FINISHED", "SESSION ENDED"}) or (flag == "CHEQUERED" and scope == "Track"):
            ends.append(timestamp)
            standing_restart_phase = False
            session_active = False
        deployed = re.search(r"\b(?:VIRTUAL\s+SAFETY\s+CAR|SAFETY\s+CAR|VSC)\s+DEPLOYED\b", text)
        if deployed:
            standing_restart_phase = False
            new_mode = "VSC" if "VIRTUAL" in text or text.startswith("VSC") else "SC"
            previous = last_deployed.get(new_mode)
            if mode != new_mode and (previous is None or (timestamp - previous).total_seconds() > 2):
                deployments.append({"date": timestamp, "type": new_mode, "event_id": f"{timestamp.isoformat()}:{new_mode}"})
                last_deployed[new_mode] = timestamp
            if mode is not None and mode != new_mode:
                close(["safety_car"], timestamp)
            active.setdefault("safety_car", timestamp)
            mode, ending = new_mode, False
        if "SAFETY CAR IN THIS LAP" in text or "VIRTUAL SAFETY CAR ENDING" in text:
            ending = True
        if flag in ("YELLOW", "DOUBLE YELLOW"):
            active.setdefault(key, timestamp)
            yellows.append(timestamp)
        if flag == "RED" or (category == "SessionStatus" and text == "SESSION ABORTED"):
            standing_restart_phase = False
            session_active = False
            active.setdefault("red", timestamp)
            if flag == "RED":
                reds.append(timestamp)
        release_proxy = text == "ROLLING START" or text.startswith("SAFETY CAR WILL ENTER PITS: ROLLING START PROCEDURE")
        if release_proxy:
            close(["safety_car"], timestamp)
            pending_restart = None
            releases.append({"date": timestamp, "message": text, "uncertain": True})
        if flag == "GREEN" and scope == "Track" and "PIT EXIT" not in text:
            close(list(active), timestamp)
            standing_restart_phase = False
        elif flag == "CLEAR" or ("TRACK CLEAR" in text and "NOT" not in text):
            if scope == "Track" or "TRACK CLEAR" in text:
                standing_restart_phase = False
                keys = [current for current in active if current.startswith("flag:")]
                if ending:
                    keys.append("safety_car")
            else:
                keys = [key]
            close(keys, timestamp)
        states.append({"date": timestamp, "mode": mode, "suspended": "red" in active,
                       "active_yellow_sectors": sum(current.startswith("flag:") for current in active),
                       "pending_safety_car_start": pending_restart == "SC",
                       "pending_restart_intent": pending_restart,
                       "standing_restart_phase": standing_restart_phase,
                       "session_active": session_active})
    far_future = pd.Timestamp("2100-01-01", tz="UTC")
    intervals.extend((start, far_future) for start in active.values())
    return {"intervals": intervals, "states": states, "deployments": deployments,
            "starts": starts, "ends": ends, "yellow_times": yellows, "red_times": reds,
            "uncertain_releases": releases, "parser_version": "control_v3_pending_standing_rolling_restart_intent"}


def caution_intervals(messages: list[dict[str, Any]]) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    return control_history(messages)["intervals"]


def normalize_session(session: dict[str, Any], raw: dict[str, list[dict[str, Any]]],
                      latency_seconds: float = 0.0) -> pd.DataFrame:
    """One row per completed/recorded lap; retrospective labels are explicit.

    Weather and gap observations are joined at lap START, never at target end.
    No stint ``lap_end`` field is used to construct current tyre features.
    """
    if not np.isfinite(latency_seconds) or latency_seconds < 0:
        raise ValueError("latency_seconds must be finite and nonnegative")
    if not raw.get("laps"):
        return pd.DataFrame()
    frame = pd.DataFrame(raw["laps"])
    wanted = ["session_key", "driver_number", "lap_number", "lap_duration", "date_start", "is_pit_out_lap"]
    for column in wanted:
        if column not in frame:
            frame[column] = np.nan
    frame = frame[wanted].copy()
    frame["date_start"] = _utc(frame["date_start"])
    frame["lap_duration"] = _numeric(frame["lap_duration"])
    frame["lap_number"] = _numeric(frame["lap_number"])
    frame["driver_number"] = _numeric(frame["driver_number"])
    frame = frame.dropna(subset=["driver_number", "lap_number"]).drop_duplicates(["driver_number", "lap_number"], keep="last")
    frame = frame.sort_values(["driver_number", "lap_number"]).reset_index(drop=True)
    frame["driver_number"] = frame["driver_number"].astype(int)
    frame["lap_number"] = frame["lap_number"].astype(int)
    frame["session_key"] = int(session["session_key"])
    for column in ("year", "country_name", "circuit_short_name", "circuit_key", "meeting_key"):
        frame[column] = session.get(column)
    frame["session_date"] = _utc(session["date_start"])
    frame["lap_end_time"] = frame["date_start"] + pd.to_timedelta(frame["lap_duration"], unit="s")
    frame["available_at"] = frame["lap_end_time"] + pd.to_timedelta(latency_seconds, unit="s")
    frame["compound"] = "UNKNOWN"
    frame["tyre_age"] = np.nan
    frame["stint_number"] = np.nan
    frame["stint_start_lap"] = np.nan
    frame["is_pit_in_lap"] = False
    frame["is_pit_out_lap"] = frame["is_pit_out_lap"].fillna(False).astype(bool)
    stints = pd.DataFrame(raw.get("stints", []))
    for driver, index in frame.groupby("driver_number").groups.items():
        if stints.empty or "driver_number" not in stints:
            continue
        selected = stints[stints["driver_number"] == driver].sort_values("lap_start").drop_duplicates("lap_start", keep="last")
        if selected.empty:
            continue
        starts = _numeric(selected["lap_start"]).to_numpy()
        offsets = np.searchsorted(starts, frame.loc[index, "lap_number"].to_numpy(), side="right") - 1
        valid = offsets >= 0
        assigned = selected.iloc[np.maximum(offsets, 0)]
        assignment_index = np.array(list(index))[valid]
        frame.loc[assignment_index, "compound"] = assigned.loc[:, "compound"].to_numpy()[valid]
        frame.loc[assignment_index, "stint_number"] = assigned["stint_number"].to_numpy()[valid]
        frame.loc[assignment_index, "stint_start_lap"] = assigned["lap_start"].to_numpy()[valid]
        ages = _numeric(assigned.get("tyre_age_at_start", pd.Series(np.nan, index=assigned.index))).to_numpy()
        frame.loc[assignment_index, "tyre_age"] = ages[valid] + frame.loc[assignment_index, "lap_number"].to_numpy() - assigned["lap_start"].to_numpy()[valid]
        # These flags are retrospective target-quality annotations ONLY.
        later_starts = set(starts[starts > 1].astype(int))
        frame.loc[index, "is_pit_in_lap"] = frame.loc[index, "lap_number"].isin({lap - 1 for lap in later_starts})
        frame.loc[index, "is_pit_out_lap"] |= frame.loc[index, "lap_number"].isin(later_starts)
    for pit in raw.get("pit", []):
        lap_number = pit.get("lap_number")
        if lap_number is not None:
            frame.loc[(frame["driver_number"] == pit.get("driver_number")) & (frame["lap_number"] == lap_number), "is_pit_in_lap"] = True
    frame = _attach_asof(frame, raw.get("weather", []), {
        "track_temperature": "track_temperature", "air_temperature": "air_temperature", "rainfall": "rainfall",
        "humidity": "humidity", "wind_speed": "wind_speed",
    }, "weather_observed_at", latency_seconds=latency_seconds)
    frame = _attach_asof(frame, raw.get("intervals", []), {
        "interval": "interval", "gap_to_leader": "gap_to_leader",
    }, "interval_observed_at", by_driver=True, latency_seconds=latency_seconds)
    history = control_history(raw.get("race_control", []))
    frame["is_neutralized"] = False
    for start, end in history["intervals"]:
        frame.loc[(frame["date_start"] < end) & (frame["lap_end_time"] > start), "is_neutralized"] = True
    frame["is_control_release_uncertain_lap"] = False
    for release in history["uncertain_releases"]:
        for _, group in frame.groupby("driver_number"):
            index = group.loc[group["lap_end_time"] > release["date"]].sort_values("lap_end_time").head(2).index
            frame.loc[index, "is_control_release_uncertain_lap"] = True
    frame["is_restart_lap"] = False
    restarts = sorted(_utc(message.get("date")) for message in raw.get("race_control", [])
                      if message.get("category") == "SessionStatus" and
                      "SESSION STARTED" in str(message.get("message", "")).upper())
    # Archive lap numbering/start times can become inconsistent around restarts.
    # Exclude the first two recorded starts after each subsequent session start
    # from the conditional green-running task, without rescaling by future pace.
    for restarted_at in restarts[1:]:
        for _, group in frame.groupby("driver_number"):
            index = group.loc[group["date_start"] >= restarted_at].sort_values("date_start").head(2).index
            frame.loc[index, "is_restart_lap"] = True
    frame["is_nonmonotonic_lap_start"] = False
    frame["source_missing_laps_before"] = 0
    for _, group in frame.groupby("driver_number"):
        ordered = group.sort_values("lap_number")
        times = ordered["date_start"]
        gaps = ordered["lap_number"].diff().sub(1).clip(lower=0).fillna(0).astype(int)
        frame.loc[ordered.index, "source_missing_laps_before"] = gaps
        conflict = times.diff().dt.total_seconds().lt(0)
        bad_index = times.index[conflict | conflict.shift(-1, fill_value=False)]
        frame.loc[bad_index, "is_nonmonotonic_lap_start"] = True
    frame["is_valid_duration"] = frame["lap_duration"].between(30.0, 300.0)
    frame["is_dry"] = frame["compound"].isin(["SOFT", "MEDIUM", "HARD"])
    frame["is_clean_target"] = (frame["is_valid_duration"] & frame["is_dry"] &
        ~frame["is_pit_in_lap"] & ~frame["is_pit_out_lap"] & ~frame["is_neutralized"] &
        ~frame["is_restart_lap"] & ~frame["is_nonmonotonic_lap_start"] &
        ~frame["is_control_release_uncertain_lap"] &
        frame["rainfall"].eq(0) & frame["lap_number"].gt(1))
    return frame


def quality_report(frame: pd.DataFrame, sources: list[dict[str, Any]],
                   failures: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "rows": len(frame), "sessions": int(frame["session_key"].nunique()) if not frame.empty else 0,
        "years": sorted(frame["year"].dropna().astype(int).unique().tolist()) if not frame.empty else [],
        "rows_by_year": {str(key): int(value) for key, value in frame.groupby("year").size().items()} if not frame.empty else {},
        "null_counts": {column: int(count) for column, count in frame.isna().sum().items()},
        "clean_target_rows": int(frame["is_clean_target"].sum()) if not frame.empty else 0,
        "pit_in_rows": int(frame["is_pit_in_lap"].sum()) if not frame.empty else 0,
        "neutralized_rows": int(frame["is_neutralized"].sum()) if not frame.empty else 0,
        "restart_rows": int(frame["is_restart_lap"].sum()) if not frame.empty else 0,
        "uncertain_control_release_rows": int(frame["is_control_release_uncertain_lap"].sum()) if not frame.empty else 0,
        "nonmonotonic_start_rows": int(frame["is_nonmonotonic_lap_start"].sum()) if not frame.empty else 0,
        "missing_laps_within_observed_driver_span": int(frame["source_missing_laps_before"].sum()) if not frame.empty else 0,
        "sessions_with_internal_lap_gaps": sorted(frame.loc[frame["source_missing_laps_before"].gt(0), "session_key"].unique().astype(int).tolist()) if not frame.empty else [],
        "duplicate_session_driver_laps": int(frame.duplicated(["session_key", "driver_number", "lap_number"]).sum()) if not frame.empty else 0,
        "source_assets": len(sources),
        "empty_assets": [entry["path"] for entry in sources if not entry["rows"]],
        "failures": failures or [], "assumptions": ASSUMPTIONS,
    }


def write_dataset(frame: pd.DataFrame, data_dir: Path,
                  records: list[dict[str, Any]], failures: list[dict[str, Any]]) -> None:
    if frame.empty:
        return
    frame = frame.sort_values(["session_date", "session_key", "driver_number", "lap_number"]).reset_index(drop=True)
    temporary = data_dir / "laps.parquet.tmp"
    frame.to_parquet(temporary, index=False)
    temporary.replace(data_dir / "laps.parquet")
    _json_write(data_dir / "source_manifest.json", {"sources": records, "assumptions": ASSUMPTIONS})
    _json_write(data_dir / "quality_report.json", quality_report(frame, records, failures))


def write_completion_marker(data_dir: Path, attempted: list[dict[str, Any]],
                            frame: pd.DataFrame, failures: list[dict[str, Any]],
                            latency_seconds: float = 0.0) -> None:
    dataset = data_dir / "laps.parquet"
    successful = sorted(frame["session_key"].unique().astype(int).tolist()) if not frame.empty else []
    _json_write(data_dir / "download_complete.json", {
        "completed_at": datetime.now(timezone.utc).isoformat(), "terminal": True,
        "attempted": len(attempted), "successful": len(successful), "failed": len(failures),
        "attempted_session_keys": [int(session["session_key"]) for session in attempted],
        "successful_session_keys": successful, "failures": failures,
        "rows": len(frame), "latency_seconds": latency_seconds,
        "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest() if dataset.exists() else None,
        "all_selected_sessions_succeeded": len(successful) == len(attempted) and not failures,
    })


def rebuild_from_cache(data_dir: str | Path, latency_seconds: float = 0.0) -> pd.DataFrame:
    """Re-normalize selected sessions offline, verifying every raw cached asset.

    Run after the download process is terminal. Missing assets are reported as
    failures rather than silently replacing incomplete sessions with invented data.
    """
    data_dir = Path(data_dir)
    sessions = json.loads((data_dir / "selected_sessions.json").read_text(encoding="utf-8"))
    records, failures, frames = [], [], []
    for year in sorted({session["year"] for session in sessions}):
        listing_path = data_dir / "raw" / f"sessions_{year}.json"
        metadata = json.loads(listing_path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        if hashlib.sha256(listing_path.read_bytes()).hexdigest() != metadata["sha256"]:
            raise ValueError(f"Session listing cache integrity mismatch: {listing_path}")
        records.append(metadata)
    for session in sessions:
        try:
            raw = {}
            for endpoint in ENDPOINTS:
                path = data_dir / "raw" / str(session["year"]) / str(session["session_key"]) / f"{endpoint}.json"
                metadata = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
                payload = path.read_bytes()
                if hashlib.sha256(payload).hexdigest() != metadata["sha256"]:
                    raise ValueError(f"Cache integrity mismatch: {path}")
                raw[endpoint] = json.loads(payload)
                records.append(metadata)
            frame = normalize_session(session, raw, latency_seconds)
            if frame.empty:
                raise ValueError("No lap rows")
            frames.append(frame)
        except Exception as error:
            failures.append({"session_key": int(session["session_key"]), "exception": type(error).__name__, "message": str(error)})
    frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    write_dataset(frame, data_dir, records, failures)
    write_completion_marker(data_dir, sessions, frame, failures, latency_seconds)
    return frame


def rebuild_quality_version(source_dir: str | Path, output_dir: str | Path,
                            latency_seconds: float = 0.0) -> dict[str, Any]:
    """Create a corrected immutable version without overwriting v1 or raw data."""
    source_dir, output_dir = Path(source_dir).resolve(), Path(output_dir).resolve()
    if source_dir == output_dir or (output_dir / "laps.parquet").exists():
        raise FileExistsError("Quality correction requires a fresh output directory")
    original_path = source_dir / "laps.parquet"
    original_digest = hashlib.sha256(original_path.read_bytes()).hexdigest()
    original_marker = json.loads((source_dir / "download_complete.json").read_text(encoding="utf-8"))
    if original_digest != original_marker.get("dataset_sha256") or not original_marker.get("all_selected_sessions_succeeded"):
        raise ValueError("Parent dataset must match its completed provenance marker")
    sessions = json.loads((source_dir / "selected_sessions.json").read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)
    records, frames = [], []
    for year in sorted({session["year"] for session in sessions}):
        path = source_dir / "raw" / f"sessions_{year}.json"
        meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
            raise ValueError(f"Raw session catalog changed: {path}")
        records.append({**meta, "raw_source_root": str(source_dir), "resolved_path": str(path)})
    for index, session in enumerate(sessions, 1):
        raw = {}
        for endpoint in ENDPOINTS:
            path = source_dir / "raw" / str(session["year"]) / str(session["session_key"]) / f"{endpoint}.json"
            metadata = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
            payload = path.read_bytes()
            if hashlib.sha256(payload).hexdigest() != metadata["sha256"]:
                raise ValueError(f"Raw asset changed: {path}")
            raw[endpoint] = json.loads(payload)
            records.append({**metadata, "raw_source_root": str(source_dir), "resolved_path": str(path)})
        frames.append(normalize_session(session, raw, latency_seconds))
        print(f"quality-v2 {index}/{len(sessions)} session={session['session_key']}", flush=True)
    result = pd.concat(frames, ignore_index=True)
    write_dataset(result, output_dir, records, [])
    (output_dir / "selected_sessions.json").write_bytes((source_dir / "selected_sessions.json").read_bytes())
    write_completion_marker(output_dir, sessions, result, [], latency_seconds)
    original = pd.read_parquet(original_path)
    keys = ["session_key", "driver_number", "lap_number"]
    diff = original[keys + ["is_clean_target", "is_neutralized"]].merge(
        result[keys + ["is_clean_target", "is_neutralized", "is_control_release_uncertain_lap"]],
        on=keys, suffixes=("_v1", "_v2"), validate="one_to_one")
    diff["clean_removed"] = diff["is_clean_target_v1"] & ~diff["is_clean_target_v2"]
    diff["clean_added"] = ~diff["is_clean_target_v1"] & diff["is_clean_target_v2"]
    diff["neutralized_changed"] = diff["is_neutralized_v1"] != diff["is_neutralized_v2"]
    affected = diff[diff["clean_removed"] | diff["clean_added"] | diff["neutralized_changed"] | diff["is_control_release_uncertain_lap"]]
    affected.to_parquet(output_dir / "label_changes.parquet", index=False)
    per_race = []
    for key, group in diff.groupby("session_key"):
        changed = group["clean_removed"] | group["clean_added"] | group["neutralized_changed"] | group["is_control_release_uncertain_lap"]
        if not changed.any():
            continue
        session = next(session for session in sessions if session["session_key"] == key)
        per_race.append({"session_key": int(key), "year": session["year"], "country_name": session["country_name"],
            "rows": len(group), "clean_removed": int(group["clean_removed"].sum()),
            "clean_added": int(group["clean_added"].sum()), "neutralized_changed": int(group["neutralized_changed"].sum()),
            "uncertain_release_quarantined": int(group["is_control_release_uncertain_lap"].sum())})
    report = {"parent_dataset_sha256": original_digest,
        "corrected_dataset_sha256": hashlib.sha256((output_dir / "laps.parquet").read_bytes()).hexdigest(),
        "normalizer_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "rows": len(result), "races": result["session_key"].nunique(), "raw_assets_duplicated": 0,
        "raw_source_root": str(source_dir), "catalog_sha256": hashlib.sha256((source_dir / "selected_sessions.json").read_bytes()).hexdigest(),
        "clean_targets_v1": int(original["is_clean_target"].sum()), "clean_targets_v2": int(result["is_clean_target"].sum()),
        "clean_removed": int(diff["clean_removed"].sum()), "clean_added": int(diff["clean_added"].sum()),
        "affected_races": per_race,
        "rules": ["Announced behind-SC/rolling starts activate at actual SESSION STARTED.",
                  "PIT EXIT OPEN GREEN never terminates active racing SC/VSC/red.",
                  "Rolling-start/SC-enter-pits cues are release proxies with uncertain physical-green timing.",
                  "First TWO per-driver completed laps after uncertain release cues are quarantined.",
                  "All corrected flags remain retrospective target-quality labels, never predictors."],
        "original_unchanged": hashlib.sha256(original_path.read_bytes()).hexdigest() == original_digest,
        "test_policy": "No model scored or selected using final-test results; objective control-state correction only"}
    report["races"] = int(report["races"])
    if not report["original_unchanged"]:
        raise RuntimeError("Parent dataset unexpectedly changed")
    _json_write(output_dir / "quality_diff.json", report)
    return report


def download_dataset(data_dir: str | Path, years: tuple[int, ...] = (2023, 2024, 2025),
                     countries: tuple[str, ...] | None = DEFAULT_COUNTRIES, max_sessions: int | None = None,
                     latency_seconds: float = 0.0, refresh: bool = False) -> pd.DataFrame:
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    marker = data_dir / "download_complete.json"
    if marker.exists():
        marker.unlink()
    client = OpenF1Client(data_dir)
    sessions: list[dict[str, Any]] = []
    for year in years:
        listing = client.fetch("sessions", {"year": year, "session_name": "Race"}, f"sessions_{year}.json", refresh)
        selected = [session for session in listing if (countries is None or session.get("country_name") in countries) and not session.get("is_cancelled")]
        # Italy has two races; select Monza consistently across years.
        if countries is not None:
            selected = [session for session in selected if session.get("country_name") != "Italy" or session.get("circuit_short_name") == "Monza"]
        sessions.extend(selected)
    sessions.sort(key=lambda session: session["date_start"])
    if max_sessions:
        sessions = sessions[:max_sessions]
    _json_write(data_dir / "selected_sessions.json", sessions)
    # Round robin years so a useful temporal train/validation/test slice arrives
    # after the first three races rather than waiting for one entire season.
    year_groups = [[session for session in sessions if session["year"] == year] for year in years]
    sessions = [group[index] for index in range(max(map(len, year_groups), default=0))
                for group in year_groups if index < len(group)]
    frames: list[pd.DataFrame] = []
    failures: list[dict[str, Any]] = []
    for position, session in enumerate(sessions, 1):
        label = f"{session['year']} {session['country_name']} {session['session_key']}"
        print(f"[{position}/{len(sessions)}] {label}", flush=True)
        raw: dict[str, list[dict[str, Any]]] = {}
        try:
            for endpoint in ENDPOINTS:
                raw[endpoint] = client.fetch(endpoint, {"session_key": session["session_key"]}, f"{session['year']}/{session['session_key']}/{endpoint}.json", refresh)
                print(f"  {endpoint}: {len(raw[endpoint])}", flush=True)
            frame = normalize_session(session, raw, latency_seconds)
            if frame.empty:
                raise ValueError("No lap rows returned")
            frames.append(frame)
            current = pd.concat(frames, ignore_index=True)
            write_dataset(current, data_dir, client.records, failures)
            print(f"  checkpoint: {len(current)} laps / {len(frames)} races", flush=True)
        except Exception as error:
            failure = {"session_key": session["session_key"], "label": label,
                       "exception": type(error).__name__, "message": str(error)}
            failures.append(failure)
            print(f"  FAILED: {failure}", flush=True)
            _json_write(data_dir / "download_failures.json", failures)
    result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    write_dataset(result, data_dir, client.records, failures)
    write_completion_marker(data_dir, sessions, result, failures, latency_seconds)
    if result.empty:
        raise RuntimeError("No real race data could be downloaded; see download_failures.json")
    print(f"DONE: {len(result)} real laps, {result['session_key'].nunique()} sessions, {len(failures)} failures", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--years", type=int, nargs="+", default=[2023, 2024, 2025])
    parser.add_argument("--countries", nargs="+", default=list(DEFAULT_COUNTRIES))
    parser.add_argument("--all-races", action="store_true")
    parser.add_argument("--max-sessions", type=int)
    parser.add_argument("--latency-seconds", type=float, default=0.0)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--quality-v2-output", type=Path, help="Fresh correction output; reuses verified raw assets without changing parent dataset")
    args = parser.parse_args()
    if args.quality_v2_output:
        print(json.dumps(rebuild_quality_version(args.data_dir, args.quality_v2_output, args.latency_seconds), indent=2), flush=True)
    elif args.rebuild_cache:
        result = rebuild_from_cache(args.data_dir, args.latency_seconds)
        print(f"Rebuilt {len(result)} laps from validated cache", flush=True)
    else:
        download_dataset(args.data_dir, tuple(args.years), None if args.all_races else tuple(args.countries), args.max_sessions, args.latency_seconds, args.refresh)


if __name__ == "__main__":
    main()
