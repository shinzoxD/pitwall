"""Fetch the OpenF1 `drivers` listing (team per driver) for every race session we use.
Public historical API, 2 s pacing, cached raw responses under artifacts/datasets/drivers-v9/."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4lib as L  # noqa: E402
from pitwall_bench import data  # noqa: E402

TARGET = L.ROOT / "artifacts/datasets/drivers-v9"
LATE = L.ROOT / "artifacts/datasets/season-2026-late-v3/laps.parquet"


def team_map(session_keys, fetch_missing=True) -> pd.DataFrame:
    TARGET.mkdir(parents=True, exist_ok=True)
    client = data.OpenF1Client(TARGET, min_interval=2.0, retries=5, timeout=45.0)
    rows = []
    for sk in sorted({int(k) for k in session_keys}):
        rel = f"{sk}/drivers.json"
        if not (TARGET / "raw" / rel).exists() and not fetch_missing:
            continue
        for d in client.fetch("drivers", {"session_key": sk}, rel):
            rows.append({"session_key": sk, "driver_number": int(d["driver_number"]),
                         "team_name": str(d.get("team_name") or "unknown")})
    return pd.DataFrame(rows).drop_duplicates(["session_key", "driver_number"], keep="last")


if __name__ == "__main__":
    keys = set(pd.read_parquet(L.ORIGINAL, columns=["session_key"]).session_key) | \
        set(pd.read_parquet(L.EXTERNAL, columns=["session_key"]).session_key)
    if LATE.exists():
        keys |= set(pd.read_parquet(LATE, columns=["session_key"]).session_key)
    tm = team_map(keys)
    print(tm.groupby("session_key").team_name.nunique().describe())
    print(tm.team_name.value_counts().head(15))
