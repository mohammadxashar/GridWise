"""Predictions for the next race that has no result yet."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from app.features import STAGES
from app.ml.metrics import to_unique_ranking
from app.model import score, top_factors


def _note(row) -> str | None:
    notes = []
    if pd.isna(row["cons_rank5"]):
        notes.append("team has no race history")
    if row["drv_races"] < 10:
        notes.append(f"only {int(row['drv_races'])} career starts in the data")
    return "; ".join(notes) or None


def predict_upcoming(upf: pd.DataFrame, info: dict, final: dict, intervals: dict) -> dict:
    stages = {}
    for stage in STAGES:
        if stage == "post_qualifying" and not info["has_grid"]:
            stages[stage] = {"available": False,
                             "reason": "Qualifying and the starting grid are not in the dataset yet."}
            continue
        kind, mdl = final[stage]
        sc = score(mdl, kind, stage, upf)
        ranks = to_unique_ranking(sc, tiebreak=np.arange(len(upf)))
        factors = top_factors(mdl, kind, stage, upf)
        iv = intervals[stage]
        drivers = []
        for i in np.argsort(ranks):
            r = upf.iloc[i]
            rng = iv.get(int(ranks[i]), {})
            note = _note(r)
            drivers.append({
                "driver_id": r["driver_id"], "constructor_id": r["constructor_id"], "pred_rank": int(ranks[i]),
                "grid": None if pd.isna(r["grid"]) else int(r["grid"]),
                "p10": rng.get("p10"), "p90": rng.get("p90"),
                "factors": json.loads(factors[i]), "limited_history": note is not None, "history_note": note})
        stages[stage] = {"available": True, "model": kind, "drivers": drivers}
    return {"race": info, "stages": stages}
