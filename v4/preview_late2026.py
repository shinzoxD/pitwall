"""UNOFFICIAL early preview of a late-2026 race, before the pre-registered 48 h settle time.

Downloads into a separate folder (v4/preview/<key>/), never into
artifacts/datasets/season-2026-late-v3, and writes scores to v4/late2026_preview/<recipe>/.
The official scorer (score_late2026.py) never reads these files, so the official one-shot
score is still made from a fresh download after 48 h.

    python v4/preview_late2026.py 11420 v4/frozen_recipe_v9e3.json [more recipes...]
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v4lib as L  # noqa: E402
sys.path.insert(0, str(L.ROOT / "src"))
from pitwall_bench import data  # noqa: E402

V3_PARSER_SHA = "12fb1fed18fd8191263f79e755f6bffb6baa1776cb7ce671498ca4a49ef0bd65"


def fetch(key: int) -> Path:
    base = HERE / "preview" / str(key)
    out = base / "laps.parquet"
    if out.exists():
        return out
    if hashlib.sha256((L.ROOT / "src/pitwall_bench/data.py").read_bytes()).hexdigest() != V3_PARSER_SHA:
        raise SystemExit("Parser differs from V3")
    base.mkdir(parents=True, exist_ok=True)
    client = data.OpenF1Client(base, min_interval=2.0, retries=5, timeout=45.0)
    sess = [s for s in client.fetch("sessions", {"session_key": key}, "session.json")]
    if not sess:
        raise SystemExit(f"session {key} not listed on OpenF1")
    raw = {ep: client.fetch(ep, {"session_key": key}, f"2026/{key}/{ep}.json") for ep in data.ENDPOINTS}
    print({ep: len(v) for ep, v in raw.items()}, flush=True)
    frame = data.normalize_session(sess[0], raw)
    if frame.empty:
        raise SystemExit("no normalized laps yet")
    frame.to_parquet(out, index=False)
    return out


def main(key: int, recipes: list[str]):
    path = fetch(key)
    import v6
    v6.RAW_DIRS.append(HERE / "preview" / str(key) / "raw")
    import v5
    import v9
    o = v9.build_v9(L.ORIGINAL, "original")
    x = v9.build_v9(L.EXTERNAL, "external2026")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    n = v9.build_v9(path, f"preview_{key}_{sha}")
    print("rc coverage:", {c: float(n[c].notna().mean()) for c in v9.RC_FEATURES},
          "v6 coverage:", float(n["st_last_vs_med5"].notna().mean()), flush=True)
    feat = v5.add_era_counter(pd.concat([o, x, n], ignore_index=True))
    elig = feat.loc[feat.target_eligible]
    frame = elig.loc[elig.session_key.eq(key)]
    print("targets:", len(frame), flush=True)
    for rp in recipes:
        rf = Path(rp)
        recipe = json.loads(rf.read_text(encoding="utf-8"))
        od = HERE / "late2026_preview" / rf.stem
        od.mkdir(parents=True, exist_ok=True)
        pred = L.walk_forward(elig, [(key, frame)], recipe["config"], seeds=tuple(recipe["seeds"]))
        df = frame[["row_id", "session_key", "driver_number", "lap_number", "target_lap_time"]].merge(
            pred[["row_id", "prediction"]], on="row_id")
        for name, fn in L.REFERENCES.items():
            df[name] = fn(frame)
        res = {"race": key, "UNOFFICIAL_PREVIEW": True, "targets": len(df),
               "recipe_sha256": hashlib.sha256(rf.read_bytes()).hexdigest(),
               "metrics": {m: L.metrics(df.target_lap_time, df[m if m != "model" else "prediction"])
                           for m in ["model", *L.REFERENCES]},
               "scored_utc": pd.Timestamp.now("UTC").isoformat()}
        df.to_parquet(od / f"{key}_predictions.parquet", index=False)
        (od / f"{key}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(rf.stem, {m: round(v["mae"], 4) for m, v in res["metrics"].items()}, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2:])
