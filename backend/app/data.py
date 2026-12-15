"""Load the f1db dataset (https://github.com/f1db/f1db) into one tidy table:
one row per driver per race that started.

Target definition (`rank`): final finishing order 1..N. Classified finishers
keep their official position. Retirements follow, ordered by laps completed
(more laps = better), then disqualified drivers. Drivers who did not start
(DNS) are dropped: they are not on the grid and cannot be predicted from
pre-race information.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

try:
    _Loader = yaml.CSafeLoader
except AttributeError:  # pragma: no cover
    _Loader = yaml.SafeLoader


def _read(path: Path):
    if not path.exists():
        return None
    with open(path) as f:
        return yaml.load(f, Loader=_Loader) or []


def parse_time(v) -> float:
    """'1:29.179' -> 89.179 seconds. Missing/invalid -> NaN."""
    if v is None:
        return np.nan
    if isinstance(v, (int, float)):
        return float(v)
    try:
        parts = str(v).strip().split(":")
        secs = 0.0
        for p in parts:
            secs = secs * 60 + float(p)
        return secs
    except ValueError:
        return np.nan


def _int_or_nan(v) -> float:
    try:
        return float(int(v))
    except (TypeError, ValueError):
        return np.nan


def _weekend(rdir: Path):
    grid = {g["driverId"]: g for g in (_read(rdir / "starting-grid-positions.yml") or [])}
    quali = {q["driverId"]: q for q in (_read(rdir / "qualifying-results.yml") or [])}
    fps = {n: {p["driverId"]: p for p in (_read(rdir / f"free-practice-{n}-results.yml") or [])} for n in (1, 2, 3)}
    return grid, quali, fps


def _row(season, race, rdir, did, cid, grid, quali, fps, **result) -> dict:
    g, q = grid.get(did, {}), quali.get(did, {})
    row = {
        "season": season,
        "round": int(race["round"]),
        "date": pd.Timestamp(race["date"]),
        "grand_prix": race.get("grandPrixId"),
        "circuit_id": race.get("circuitId"),
        "course_length": race.get("courseLength"),
        "turns": race.get("turns"),
        "race_laps": race.get("laps"),
        "is_sprint": any(rdir.glob("sprint*")),
        "driver_id": did,
        "constructor_id": cid,
        "grid_raw": _int_or_nan(g.get("position", result.pop("grid_fallback", None))),
        "quali_pos": _int_or_nan(q.get("position")),
        "q1_s": parse_time(q.get("q1")),
        "q2_s": parse_time(q.get("q2")),
        "q3_s": parse_time(q.get("q3")),
        **result,
    }
    for n in (1, 2, 3):
        row[f"fp{n}_s"] = parse_time(fps[n].get(did, {}).get("time"))
    return row


def load_races(root: Path, min_season: int = 2010) -> pd.DataFrame:
    seasons_dir = Path(root) / "src" / "data" / "seasons"
    rows: list[dict] = []
    for sdir in sorted(seasons_dir.iterdir()):
        if not sdir.name.isdigit() or int(sdir.name) < min_season:
            continue
        season = int(sdir.name)
        for rdir in sorted((sdir / "races").glob("*")):
            race = _read(rdir / "race.yml")
            results = _read(rdir / "race-results.yml")
            if not race or not results:
                continue  # race not run yet / no data: never invent it
            grid, quali, fps = _weekend(rdir)
            for r in results:
                pos = r.get("position")
                rows.append(_row(
                    season, race, rdir, r["driverId"], r["constructorId"], grid, quali, fps,
                    finish_pos=_int_or_nan(pos),
                    status="DNF" if pos == "DNF" else pos if isinstance(pos, str) and not str(pos).isdigit() else "FIN",
                    laps=r.get("laps") or 0, points=float(r.get("points") or 0),
                    grid_fallback=r.get("gridPosition"),
                ))

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"No race results found under {seasons_dir}")
    df = df[~df["status"].isin(["DNS", "DNQ", "DNP"])].copy()  # did not start
    df = df.sort_values(["date", "round", "driver_id"]).reset_index(drop=True)
    df["race_id"] = df["season"].astype(str) + "-" + df["round"].astype(str).str.zfill(2)
    df["race_idx"] = df.groupby("race_id", sort=False).ngroup()
    df["dnf"] = (df["status"] != "FIN").astype(int)

    # Grid: official starting grid. Pit-lane / missing -> behind the last gridded car.
    df["grid"] = df["grid_raw"]
    mx = df.groupby("race_id")["grid"].transform("max").fillna(20)
    df["pit_lane_start"] = df["grid"].isna().astype(int)
    df["grid"] = df["grid"].fillna(mx + 1)

    df["rank"] = _target_rank(df)
    df["n_drivers"] = df.groupby("race_id")["driver_id"].transform("count")
    return df


def load_upcoming(root: Path, history: pd.DataFrame) -> tuple[pd.DataFrame, dict] | None:
    """The next race that has no results yet, as rows ready for feature building.

    Drivers come from the official qualifying/grid files if they exist, otherwise
    from the season's entry list. Nothing about the race result is invented:
    rank/finish/points stay NaN. Returns None if there is no later scheduled race.
    """
    seasons_dir = Path(root) / "src" / "data" / "seasons"
    last = history["date"].max()
    cands = []
    for sdir in sorted(seasons_dir.iterdir()):
        if not sdir.name.isdigit() or int(sdir.name) < int(history["season"].max()):
            continue
        for rdir in sorted((sdir / "races").glob("*")):
            race = _read(rdir / "race.yml")
            if race and not (rdir / "race-results.yml").exists() and pd.Timestamp(race["date"]) > last:
                cands.append((pd.Timestamp(race["date"]), int(sdir.name), rdir, race))
    if not cands:
        return None
    _, season, rdir, race = min(cands, key=lambda c: c[0])
    grid, quali, fps = _weekend(rdir)
    entries = []  # (driver, constructor)
    for src in (_read(rdir / "starting-grid-positions.yml"), _read(rdir / "qualifying-results.yml")):
        if src:
            entries = [(e["driverId"], e["constructorId"]) for e in src]
            break
    entry_source = "starting grid" if grid else "qualifying" if quali else "entry list"
    if not entries:
        for e in _read(seasons_dir / str(season) / "entrants.yml") or []:
            for d in e.get("drivers") or []:
                entries.append((d["driverId"], e["constructorId"]))
    if not entries:
        return None
    rows = [_row(season, race, rdir, did, cid, grid, quali, fps, finish_pos=np.nan, status="UPCOMING", laps=0, points=0.0)
            for did, cid in entries]
    df = pd.DataFrame(rows)
    df["race_id"] = f"{season}-{int(race['round']):02d}"
    df["race_idx"] = int(history["race_idx"].max()) + 1
    df["dnf"] = np.nan
    df["rank"] = np.nan
    has_grid = bool(grid)
    df["grid"] = df["grid_raw"]
    if has_grid:
        df["pit_lane_start"] = df["grid"].isna().astype(int)
        df["grid"] = df["grid"].fillna(df["grid"].max() + 1)
    else:
        df["pit_lane_start"] = 0
    df["n_drivers"] = len(df)
    info = {"race_id": df["race_id"].iloc[0], "season": season, "round": int(race["round"]),
            "grand_prix": race.get("grandPrixId"), "circuit_id": race.get("circuitId"),
            "date": str(pd.Timestamp(race["date"]).date()), "has_grid": has_grid,
            "driver_source": entry_source}
    return df, info


def _target_rank(df: pd.DataFrame) -> pd.Series:
    out = pd.Series(index=df.index, dtype=float)
    for _, g in df.groupby("race_id"):
        fin = g[g["status"] == "FIN"].sort_values("finish_pos")
        dnf = g[g["status"] == "DNF"].sort_values(["laps", "grid"], ascending=[False, True])
        dsq = g[~g["status"].isin(["FIN", "DNF"])].sort_values("grid")
        order = list(fin.index) + list(dnf.index) + list(dsq.index)
        out.loc[order] = np.arange(1, len(order) + 1)
    return out.astype(int)
