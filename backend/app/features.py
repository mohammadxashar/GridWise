"""Leak-free feature construction for race-finish prediction.

Two prediction stages:
  pre_weekend     - history only (all earlier races).
  post_qualifying - history + this weekend's practice, qualifying and the
                    official starting grid (all known before the race starts).

Every history feature for race R is computed only from races strictly before R
(`race_idx < R`). Nothing from race R's own result (finish, laps, points,
status) is ever used as an input.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HISTORY_FEATURES = [
    "drv_rank5", "drv_grid5", "drv_gain10", "drv_dnf10", "drv_pts5", "drv_races",
    "cons_rank5", "cons_grid5", "cons_dnf10",
    "drv_circuit_rank", "drv_circuit_n",
    "drv_season_pts_share", "cons_season_pts_share", "drv_standing", "cons_standing",
    "drv_rank5_rel", "cons_rank5_rel", "drv_grid5_rel", "cons_grid5_rel",
    "course_length", "turns", "is_sprint", "n_drivers",
]
WEEKEND_FEATURES = [
    "grid", "grid_rank", "grid_gap_to_pole_places", "quali_pos", "q1_gap_pct", "qbest_gap_pct",
    "fp_best_gap_pct", "fp_best_rank", "grid_vs_teammate", "quali_to_grid_change", "pit_lane_start",
]
STAGES = {
    "pre_weekend": HISTORY_FEATURES,
    "post_qualifying": HISTORY_FEATURES + WEEKEND_FEATURES,
}


def _tail_mean(df: pd.DataFrame, key: str, col: str, n: int) -> pd.Series:
    return df.groupby(key)[col].apply(lambda s: s.tail(n).mean())


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["race_idx", "driver_id"]).reset_index(drop=True).copy()
    df["gain"] = df["grid"] - df["rank"]  # places gained (history only)

    # Per-constructor-per-race aggregates (history source for team form).
    cons_race = (
        df.groupby(["constructor_id", "race_idx"], sort=True)
        .agg(rank=("rank", "mean"), grid=("grid", "mean"), dnf=("dnf", "mean"))
        .reset_index()
    )

    out_rows = []
    race_starts = df.groupby("race_idx").head(1).index.tolist()
    for cur in df["race_idx"].unique():
        cur_rows = df[df["race_idx"] == cur]
        first = cur_rows.index[0]
        hist = df.iloc[:first]  # strictly earlier races (df is sorted by race_idx)
        season = cur_rows["season"].iloc[0]
        circuit = cur_rows["circuit_id"].iloc[0]
        drivers = cur_rows["driver_id"].tolist()
        cons = cur_rows["constructor_id"].unique().tolist()

        f = cur_rows.copy()
        hd = hist[hist["driver_id"].isin(drivers)]
        f["drv_rank5"] = f["driver_id"].map(_tail_mean(hd, "driver_id", "rank", 5))
        f["drv_grid5"] = f["driver_id"].map(_tail_mean(hd, "driver_id", "grid", 5))
        f["drv_gain10"] = f["driver_id"].map(_tail_mean(hd, "driver_id", "gain", 10))
        f["drv_dnf10"] = f["driver_id"].map(_tail_mean(hd, "driver_id", "dnf", 10))
        f["drv_pts5"] = f["driver_id"].map(_tail_mean(hd, "driver_id", "points", 5))
        f["drv_races"] = f["driver_id"].map(hd.groupby("driver_id").size()).fillna(0)

        cr = cons_race[(cons_race["race_idx"] < cur) & (cons_race["constructor_id"].isin(cons))]
        f["cons_rank5"] = f["constructor_id"].map(_tail_mean(cr, "constructor_id", "rank", 5))
        f["cons_grid5"] = f["constructor_id"].map(_tail_mean(cr, "constructor_id", "grid", 5))
        f["cons_dnf10"] = f["constructor_id"].map(_tail_mean(cr, "constructor_id", "dnf", 10))

        hc = hd[hd["circuit_id"] == circuit]
        f["drv_circuit_rank"] = f["driver_id"].map(_tail_mean(hc, "driver_id", "rank", 5))
        f["drv_circuit_n"] = f["driver_id"].map(hc.groupby("driver_id").size()).fillna(0)

        hs = hist[hist["season"] == season]
        dp = hs.groupby("driver_id")["points"].sum()
        cp = hs.groupby("constructor_id")["points"].sum()
        f["drv_season_pts"] = f["driver_id"].map(dp).fillna(0)
        f["cons_season_pts"] = f["constructor_id"].map(cp).fillna(0)
        f["drv_season_pts_share"] = f["drv_season_pts"] / max(dp.max(), 1) if len(dp) else 0.0
        f["cons_season_pts_share"] = f["cons_season_pts"] / max(cp.max(), 1) if len(cp) else 0.0
        f["drv_standing"] = f["drv_season_pts"].rank(ascending=False, method="min")
        f["cons_standing"] = f["cons_season_pts"].rank(ascending=False, method="min")

        # Form relative to the rest of this field (history only, so no leakage).
        for col in ("drv_rank5", "cons_rank5", "drv_grid5", "cons_grid5"):
            f[f"{col}_rel"] = f[col] - f[col].mean()

        # --- this weekend's information (available before lights out) ---
        f["grid_rank"] = f["grid"].rank(method="first")
        f["grid_gap_to_pole_places"] = f["grid"] - f["grid"].min()
        f["quali_to_grid_change"] = f["grid"] - f["quali_pos"]  # >0 = lost places to penalties
        f["q1_gap_pct"] = f["q1_s"] / f["q1_s"].min() - 1
        best = f[["q1_s", "q2_s", "q3_s"]].min(axis=1)
        f["qbest_gap_pct"] = best / best.min() - 1
        fp_gap = pd.concat(
            [f[c] / f[c].min() - 1 for c in ("fp1_s", "fp2_s", "fp3_s")], axis=1
        )
        f["fp_best_gap_pct"] = fp_gap.min(axis=1)
        f["fp_best_rank"] = f["fp_best_gap_pct"].rank(method="first")
        tm = f.groupby("constructor_id")["grid"].transform(lambda s: (s.sum() - s) / max(len(s) - 1, 1))
        f["grid_vs_teammate"] = np.where(f.groupby("constructor_id")["grid"].transform("count") > 1, f["grid"] - tm, np.nan)

        out_rows.append(f)

    feats = pd.concat(out_rows, ignore_index=True)
    feats["course_length"] = feats["course_length"].astype(float)
    feats["turns"] = feats["turns"].astype(float)
    feats["is_sprint"] = feats["is_sprint"].astype(int)
    return feats
