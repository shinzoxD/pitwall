"""V4 feature causality on a synthetic three-car race."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v4"))
import v4b  # noqa: E402
import v4lib as L  # noqa: E402
import v5  # noqa: E402
import v6  # noqa: E402
import v8  # noqa: E402
from pitwall_bench.forecast import build_features  # noqa: E402

T0 = pd.Timestamp("2026-01-01 12:00", tz="UTC")


def synthetic(perturb_after: pd.Timestamp | None = None, delta: float = 0.0) -> pd.DataFrame:
    rows = []
    for d, offset, pace in ((1, 0.0, 90.0), (2, 1.5, 90.5), (3, 4.0, 91.0)):
        start = T0 + pd.Timedelta(seconds=offset)
        for lap in range(1, 16):
            dur = pace + 0.05 * lap + (0.3 if lap % 4 == 0 else 0.0)
            end = start + pd.Timedelta(seconds=dur)
            if perturb_after is not None and end > perturb_after:
                dur += delta
            rows.append({"duration_sector_1": dur * .3, "duration_sector_2": dur * .4, "duration_sector_3": dur * .3,
                         "st_speed": 300 + lap % 3 + (delta if perturb_after is not None and end > perturb_after else 0),
                         "i1_speed": 280.0, "i2_speed": 290.0,
                         "session_key": 1, "driver_number": d, "lap_number": lap, "lap_duration": dur,
                         "date_start": start, "lap_end_time": end, "available_at": end, "compound": "MEDIUM",
                         "tyre_age": lap, "stint_number": 1, "stint_start_lap": 1, "is_clean_target": True,
                         "is_pit_in_lap": False, "is_pit_out_lap": False, "is_neutralized": False,
                         "rainfall": False, "track_temperature": 40.0, "air_temperature": 25.0,
                         "humidity": 50.0, "wind_speed": 1.0, "interval": offset, "gap_to_leader": offset,
                         "circuit_short_name": "Test", "year": 2026, "session_date": T0})
            start = end
    return pd.DataFrame(rows)


def features(raw):
    feat = build_features(raw).reset_index(drop=True)
    feat = pd.concat([feat, L._field_features(feat), L._extra_features(raw, feat)], axis=1)
    return pd.concat([feat, v4b._ahead(raw, feat), v5._trend(raw, feat), v6._telemetry(raw, feat),
                      v8._fresh(raw, feat)], axis=1)


def test_field_features_ignore_self_and_unpublished_laps():
    feat = features(synthetic())
    row = feat.loc[feat.row_id.eq("1:3:10")].iloc[0]
    cutoff = row.prediction_time
    others = feat.loc[feat.target_eligible & feat.driver_number.ne("3")
                      & (pd.to_datetime(feat.label_available_at, utc=True) <= cutoff)]
    window = others.loc[pd.to_datetime(others.label_available_at, utc=True)
                        >= cutoff - pd.Timedelta(seconds=1.05 * row.prior_clean_median_5)]
    expected = np.median(window.target_lap_time - window.prior_clean_median_5)
    assert row.field_n_w1 == len(window)
    assert row.field_resid_w1 == pytest.approx(expected)


def test_all_v4_features_invariant_to_future_laps():
    cut = T0 + pd.Timedelta(seconds=700)
    a, b = features(synthetic()), features(synthetic(cut, delta=5.0))
    cols = L.V4_NUMERIC + v4b.AHEAD_FEATURES + v5.TREND_FEATURES + v6.TELEMETRY_FEATURES + v8.V8_FEATURES
    early = pd.to_datetime(a.prediction_time, utc=True) <= cut
    np.testing.assert_allclose(a.loc[early, cols].to_numpy(float), b.loc[early, cols].to_numpy(float), equal_nan=True)


def test_car_ahead_is_previous_starter_of_same_lap():
    feat = features(synthetic())
    row = feat.loc[feat.row_id.eq("1:2:8")].iloc[0]
    ahead = feat.loc[feat.row_id.eq("1:1:8")].iloc[0]
    gap = (pd.Timestamp(row.prediction_time) - pd.Timestamp(ahead.prediction_time)).total_seconds()
    assert row.ahead_gap_s == pytest.approx(gap)
    assert row.ahead_pace_delta == pytest.approx(ahead.prior_clean_median_5 - row.prior_clean_median_5)
    first = feat.loc[feat.row_id.eq("1:1:8")].iloc[0]
    assert np.isnan(first.ahead_gap_s)  # race leader on the road has no car ahead


def _msg(sec, **kw):
    return {"date": (T0 + pd.Timedelta(seconds=sec)).isoformat(), "category": "Flag", **kw}


def test_v9_race_control_features_use_only_messages_before_lap_start():
    import v9
    msgs = [_msg(0, category="Drs", message="DRS DISABLED"),
            _msg(300, category="Drs", message="DRS ENABLED"),
            _msg(400, flag="BLUE", scope="Driver", driver_number=3, message="WAVED BLUE FLAG FOR CAR 3"),
            _msg(450, flag="BLUE", scope="Driver", driver_number=3, message="WAVED BLUE FLAG FOR CAR 3"),
            _msg(460, flag="BLUE", scope="Driver", driver_number=2, message="WAVED BLUE FLAG FOR CAR 2"),
            _msg(500, flag="YELLOW", scope="Sector", sector=4, message="YELLOW IN TRACK SECTOR 4"),
            _msg(530, flag="CLEAR", scope="Sector", sector=4, message="CLEAR IN TRACK SECTOR 4"),
            _msg(900, flag="BLUE", scope="Driver", driver_number=3, message="WAVED BLUE FLAG FOR CAR 3")]
    T = lambda s: (T0 + pd.Timedelta(seconds=s) - pd.Timestamp("1970-01-01", tz="UTC")).total_seconds()  # noqa: E731
    cut = np.array([T(200), T(455), T(560), T(560)])
    f = v9.session_rc_features(msgs, np.array([3.0, 3.0, 3.0, 1.0]), cut)
    assert list(f["drs_on"]) == [0.0, 1.0, 1.0, 1.0]
    assert list(f["blue_n_120"]) == [0, 2, 1, 0]          # 400 s flag left the window; 900 s is future
    assert list(f["blue_n_race"]) == [0, 2, 2, 0]
    assert f["since_blue"][1] == pytest.approx(5.0) and np.isnan(f["since_blue"][3])
    assert list(f["field_blue_60"]) == [0, 2, 0, 0]
    assert np.isnan(f["since_caution_end"][1]) and f["since_caution_end"][2] == pytest.approx(30.0)
    # dropping messages after the latest cut changes nothing
    g = v9.session_rc_features([m for m in msgs if pd.Timestamp(m["date"]) <= T0 + pd.Timedelta(seconds=560)],
                               np.array([3.0, 3.0, 3.0, 1.0]), cut)
    for k in v9.RC_FEATURES:
        np.testing.assert_allclose(f[k], g[k], equal_nan=True)
