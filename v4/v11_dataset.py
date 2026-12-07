"""Normalise the FastF1-converted 2018-2022 races (fastf1_adapter.py) with the UNCHANGED V3 parser into
artifacts/datasets/fastf1-v11/laps.parquet (extra TRAINING history only; never a test race).

    python v4/v11_dataset.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v4lib as L  # noqa: E402
sys.path.insert(0, str(L.ROOT / "src"))
from pitwall_bench import data  # noqa: E402

BASE = L.ROOT / "artifacts/datasets/fastf1-v11"
YEARS = (2018, 2019, 2020, 2021, 2022)


def main():
    frames, bad = [], []
    for y in YEARS:
        for d in sorted((BASE / "raw" / str(y)).glob("*")):
            if not (d / "race_control.json").exists():
                continue
            try:
                sess = json.loads((d / "session.json").read_text(encoding="utf-8"))
                raw = {ep: json.loads((d / f"{ep}.json").read_text(encoding="utf-8")) for ep in data.ENDPOINTS}
                for recs in [*raw.values(), [sess]]:  # uniform timestamp strings (see fastf1_adapter._iso)
                    for r in recs:
                        for k in ("date", "date_start", "date_end"):
                            if r.get(k):
                                r[k] = pd.Timestamp(r[k]).tz_convert("UTC").round("us").strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")
                f = data.normalize_session(sess, raw)
                if f.empty or f.lap_duration.notna().sum() < 200:
                    bad.append((d.name, "too few laps"))
                    continue
                if pd.to_datetime(f.date_start, utc=True, errors="coerce").isna().mean() > 0.01:
                    bad.append((d.name, "lap start times missing (no session clock)"))
                    continue
                frames.append(f)
            except Exception as e:  # noqa: BLE001
                bad.append((d.name, f"{type(e).__name__}: {e}"))
    out = pd.concat(frames, ignore_index=True)
    out.to_parquet(BASE / "laps.parquet", index=False)
    print(f"{out.session_key.nunique()} races, {len(out)} rows, clean targets {int(out.is_clean_target.fillna(False).sum())}")
    for b in bad:
        print("skipped", *b)


if __name__ == "__main__":
    main()
