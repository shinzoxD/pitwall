"""Train/save/load/predict round trip of the V4/V6E3 predictor on synthetic races (CPU, tiny).

torch is optional (not in requirements.txt): without it the blend runs CatBoost + HGB only and
the MLP-specific checks are skipped.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v4"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import predictor as P  # noqa: E402
from test_v4_features import synthetic  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None
MLP_WEIGHT = 0.2 if HAS_TORCH else 0.0


def two_races():
    a = synthetic()
    b = synthetic().assign(session_key=2, session_date=pd.Timestamp("2026-02-01 12:00", tz="UTC"))
    shift = pd.Timedelta(days=31)
    for c in ["date_start", "lap_end_time", "available_at"]:
        b[c] = pd.to_datetime(b[c], utc=True) + shift
    return pd.concat([a, b], ignore_index=True)


def test_round_trip_blend(tmp_path):
    recipe = {"config": {"v4_features": True, "driver_id": False, "iterations": 20, "device": "CPU",
                         "base": "last", "hgb_weight": 0.3, "mlp_weight": MLP_WEIGHT, "hgb": {"max_iter": 20}},
              "seeds": [17]}
    trained = P.V4Predictor.train([two_races()], recipe, tmp_path / "m")
    loaded = P.V4Predictor.load(tmp_path / "m")
    live = synthetic()
    cut = pd.to_datetime(live.date_start, utc=True).min() + pd.Timedelta(seconds=900)
    start, avail = pd.to_datetime(live.date_start, utc=True), pd.to_datetime(live.available_at, utc=True)
    current = live.loc[(start <= cut) & (avail > cut)].sort_values("lap_number").groupby("driver_number").head(1)
    frame = pd.concat([live.loc[avail <= cut], current.assign(lap_duration=np.nan, available_at=pd.NaT)])
    a, b = trained.predict(frame), loaded.predict(frame)
    assert len(a) == current.driver_number.nunique()
    assert np.isfinite(a.prediction).all()
    np.testing.assert_allclose(a.prediction, b.prediction, rtol=0, atol=1e-6)
    assert a.prediction.between(80, 110).all()


def test_round_trip_v9_race_control(tmp_path):
    import v9
    recipe = {"config": {"v4_features": True, "driver_id": False, "iterations": 20, "device": "CPU",
                         "base": "last", "hgb_weight": 0.3, "mlp_weight": MLP_WEIGHT, "hgb": {"max_iter": 20},
                         "extra_numeric": list(v9.RC_FEATURES), "mlp_drop": list(v9.RC_FEATURES)},
              "seeds": [17]}
    trained = P.V4Predictor.train([two_races()], recipe, tmp_path / "m9")
    loaded = P.V4Predictor.load(tmp_path / "m9")
    assert all(c in trained.columns for c in v9.RC_FEATURES)
    assert len(loaded.mlps) == (1 if HAS_TORCH else 0)
    if HAS_TORCH:
        assert not any(c in loaded.mlps[0].numeric for c in v9.RC_FEATURES)
    live = synthetic()
    cut = pd.to_datetime(live.date_start, utc=True).min() + pd.Timedelta(seconds=900)
    start, avail = pd.to_datetime(live.date_start, utc=True), pd.to_datetime(live.available_at, utc=True)
    current = live.loc[(start <= cut) & (avail > cut)].sort_values("lap_number").groupby("driver_number").head(1)
    frame = pd.concat([live.loc[avail <= cut], current.assign(lap_duration=np.nan, available_at=pd.NaT)])
    rc = {1: [{"date": (cut - pd.Timedelta(seconds=30)).isoformat(), "category": "Flag", "flag": "BLUE",
               "driver_number": 3, "message": "WAVED BLUE FLAG FOR CAR 3"}]}
    a, b = trained.predict(frame, race_control=rc), loaded.predict(frame, race_control=rc)
    assert np.isfinite(a.prediction).all()
    np.testing.assert_allclose(a.prediction, b.prediction, rtol=0, atol=1e-6)
