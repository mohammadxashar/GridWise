"""Logic tests on small synthetic tables built inside the tests (never used by the app)."""
import numpy as np
import pandas as pd
import pytest
import yaml

from app.data import load_races, parse_time
from app.features import STAGES, build_features
from app.model import rank_within_races, per_race_metrics, fit, score


def synth(n_races=14, n_drivers=8, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(n_races):
        skill = np.arange(n_drivers) + rng.normal(0, 2, n_drivers)
        grid = skill.argsort().argsort() + 1
        fin = (skill + rng.normal(0, 2, n_drivers)).argsort().argsort() + 1
        dnf = rng.random(n_drivers) < 0.1
        for d in range(n_drivers):
            q = 80 + grid[d] * 0.1
            rows.append(dict(
                season=2020 + r // 7, round=r % 7 + 1, race_idx=r, race_id=f"R{r:02d}",
                date=pd.Timestamp("2020-03-01") + pd.Timedelta(days=14 * r), grand_prix="gp",
                circuit_id=f"c{r % 3}", course_length=5.0, turns=15, is_sprint=False,
                driver_id=f"d{d}", constructor_id=f"t{d // 2}", rank=int(fin[d]), grid=float(grid[d]),
                dnf=int(dnf[d]), points=float(max(0, 11 - fin[d])), quali_pos=float(grid[d]),
                q1_s=q + 1, q2_s=q + 0.5, q3_s=q, fp1_s=q + 2, fp2_s=q + 1.5, fp3_s=q + 1,
                pit_lane_start=0, n_drivers=n_drivers,
            ))
    return pd.DataFrame(rows)


def feature_cols():
    return sorted(set(sum(STAGES.values(), [])))


def test_features_do_not_use_current_or_future_results():
    base = synth()
    f0 = build_features(base)
    target = base["race_idx"].max() // 2
    mutated = base.copy()
    # Scramble the outcome columns of the target race and every later race.
    m = mutated["race_idx"] >= target
    rng = np.random.default_rng(1)
    mutated.loc[m, "rank"] = rng.integers(1, 9, m.sum())
    mutated.loc[m, "points"] = rng.integers(0, 26, m.sum()).astype(float)
    mutated.loc[m, "dnf"] = rng.integers(0, 2, m.sum())
    f1 = build_features(mutated)
    a = f0[f0["race_idx"] == target].sort_values("driver_id")[feature_cols()].reset_index(drop=True)
    b = f1[f1["race_idx"] == target].sort_values("driver_id")[feature_cols()].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_features_for_earlier_races_unchanged_by_later_data():
    base = synth()
    f0 = build_features(base)
    trunc = build_features(base[base["race_idx"] < 6])
    cols = feature_cols()
    a = f0[f0["race_idx"] < 6].sort_values(["race_idx", "driver_id"])[cols].reset_index(drop=True)
    b = trunc.sort_values(["race_idx", "driver_id"])[cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_first_race_has_no_history():
    f = build_features(synth())
    first = f[f["race_idx"] == 0]
    assert first["drv_rank5"].isna().all() and (first["drv_races"] == 0).all()


def test_predicted_ranking_is_unique_permutation_per_race():
    f = build_features(synth(n_races=20))
    train, test = f[f["race_idx"] < 14], f[f["race_idx"] >= 14].reset_index(drop=True)
    for stage in STAGES:
        for kind in ("ranker", "regressor"):
            sc = score(fit(stage, kind, train), kind, stage, test)
            pr = rank_within_races(test, sc)
            for _, idx in test.groupby("race_idx").indices.items():
                assert sorted(pr[idx]) == list(range(1, len(idx) + 1))
    assert not per_race_metrics(test, pr).isna().any().any()


def test_parse_time():
    assert parse_time("1:29.179") == pytest.approx(89.179)
    assert np.isnan(parse_time(None)) and np.isnan(parse_time("abc"))


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(obj))


def test_loader_target_rank_dns_and_missing_race(tmp_path):
    s = tmp_path / "src/data/seasons/2024/races"
    race = {"round": 1, "date": "2024-03-02", "grandPrixId": "x", "circuitId": "c", "courseLength": 5.0, "turns": 10, "laps": 50}
    res = [
        {"position": 1, "driverId": "a", "constructorId": "t1", "laps": 50, "points": 25, "gridPosition": 2},
        {"position": "DNF", "driverId": "b", "constructorId": "t1", "laps": 10, "points": 0, "gridPosition": 1},
        {"position": "DNF", "driverId": "c", "constructorId": "t2", "laps": 30, "points": 0, "gridPosition": 3},
        {"position": 2, "driverId": "d", "constructorId": "t2", "laps": 50, "points": 18, "gridPosition": 4},
        {"position": "DNS", "driverId": "e", "constructorId": "t3", "laps": 0, "points": 0, "gridPosition": 5},
    ]
    _write(s / "01-x/race.yml", race)
    _write(s / "01-x/race-results.yml", res)
    _write(s / "02-future/race.yml", {**race, "round": 2, "date": "2024-03-09"})  # no results yet
    df = load_races(tmp_path, min_season=2024)
    assert set(df["driver_id"]) == {"a", "b", "c", "d"}  # DNS dropped
    assert df["race_id"].nunique() == 1  # future race without results is skipped, not invented
    order = df.sort_values("rank")["driver_id"].tolist()
    assert order == ["a", "d", "c", "b"]  # finishers, then DNFs by laps completed
