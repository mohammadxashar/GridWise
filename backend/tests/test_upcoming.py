import numpy as np
import pandas as pd
import yaml

from app.data import load_races, load_upcoming
from app.features import STAGES, build_features
from app.model import paired_comparison


def _w(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(obj))


def _tree(tmp_path, with_grid=False):
    root = tmp_path / "src/data/seasons"
    race = lambda rnd, date: {"round": rnd, "date": date, "grandPrixId": f"gp{rnd}", "circuitId": "c", "courseLength": 5.0, "turns": 10, "laps": 50}
    ids = ["a", "b", "c"]
    for rnd, date in ((1, "2024-03-01"), (2, "2024-03-15")):
        d = root / f"2024/races/{rnd:02d}-x"
        _w(d / "race.yml", race(rnd, date))
        _w(d / "race-results.yml", [
            {"position": i + 1, "driverId": x, "constructorId": f"t{i}", "laps": 50, "points": 10 - i, "gridPosition": i + 1}
            for i, x in enumerate(ids)])
    d = root / "2024/races/03-future"
    _w(d / "race.yml", race(3, "2024-03-29"))
    _w(root / "2024/entrants.yml", [{"constructorId": f"t{i}", "drivers": [{"driverId": x}]} for i, x in enumerate(ids + ["rookie"][:0])]
       + [{"constructorId": "t9", "drivers": [{"driverId": "rookie"}]}])
    if with_grid:
        _w(d / "starting-grid-positions.yml", [{"position": i + 1, "driverId": x, "constructorId": f"t{i}"} for i, x in enumerate(["c", "a", "b"])])
    # an earlier-dated race without results must never be picked as "upcoming"
    old = root / "2023/races/01-old"
    _w(old / "race.yml", race(1, "2023-03-01"))
    return tmp_path


def test_upcoming_uses_entry_list_and_invents_nothing(tmp_path):
    root = _tree(tmp_path)
    h = load_races(root, min_season=2023)
    df, info = load_upcoming(root, h)
    assert info["race_id"] == "2024-03" and not info["has_grid"] and info["driver_source"] == "entry list"
    assert set(df["driver_id"]) == {"a", "b", "c", "rookie"}
    assert df["rank"].isna().all() and df["grid"].isna().all() and (df["points"] == 0).all()


def test_upcoming_features_use_only_history_and_flag_unknowns(tmp_path):
    root = _tree(tmp_path)
    h = load_races(root, min_season=2023)
    up, _ = load_upcoming(root, h)
    f = build_features(pd.concat([h, up], ignore_index=True))
    u = f[f["race_id"] == "2024-03"].set_index("driver_id")
    assert u.loc["a", "drv_rank5"] == 1.0 and u.loc["b", "drv_rank5"] == 2.0  # from the two completed races
    assert u.loc["rookie", "drv_races"] == 0 and np.isnan(u.loc["rookie", "drv_rank5"])
    assert u[STAGES["pre_weekend"]].shape[1] == len(STAGES["pre_weekend"])


def test_upcoming_picks_up_starting_grid_when_available(tmp_path):
    root = _tree(tmp_path, with_grid=True)
    h = load_races(root, min_season=2023)
    df, info = load_upcoming(root, h)
    assert info["has_grid"] and info["driver_source"] == "starting grid"
    assert df.set_index("driver_id").loc["c", "grid"] == 1


def test_no_upcoming_race_returns_none(tmp_path):
    root = _tree(tmp_path)
    h = load_races(root, min_season=2023)
    h2 = h.assign(date=pd.Timestamp("2030-01-01"))
    assert load_upcoming(root, h2) is None


def _pm(system, spearman, stage="s"):
    n = 40
    rng = np.random.default_rng(3)
    return pd.DataFrame({"race_id": [f"r{i}" for i in range(n)], "stage": stage, "system": system,
                         "spearman": spearman + rng.normal(0, .05, n), "mean_abs_position_error": 3.0 - spearman,
                         "podium_overlap": .5, "winner_correct": 0.0})


def test_paired_comparison_verdicts():
    better = paired_comparison(pd.concat([_pm("m", .7), _pm("b", .6)]).assign(), "s", "m", "b")
    assert better["spearman"]["verdict"] == "clearly better"
    same = _pm("b", .6)
    same_m = same.assign(system="m")
    assert paired_comparison(pd.concat([same, same_m]), "s", "m", "b")["spearman"]["verdict"] == "no clear difference"
    worse = paired_comparison(pd.concat([_pm("m", .5), _pm("b", .7)]), "s", "m", "b")
    assert worse["spearman"]["verdict"] == "clearly worse"
