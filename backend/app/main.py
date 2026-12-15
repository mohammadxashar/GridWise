"""Read-only API over the artifacts produced by `python -m app.pipeline`."""

from __future__ import annotations

import json
import logging
from enum import Enum
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.config import settings

logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("gridwise")

PROCESSED = Path(settings.data_dir) / "processed"
STATIC = Path(__file__).parent / "static"

app = FastAPI(title="GRIDWISE API", version="0.2.0",
              description="Predicts final race finishing positions. All predictions served are out-of-sample.")
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["GET"], allow_headers=["*"])


class Stage(str, Enum):
    pre_weekend = "pre_weekend"
    post_qualifying = "post_qualifying"


class Factor(BaseModel):
    feature: str
    value: float | None
    benefit: float  # >0 pushed the driver toward a better finish


class DriverPrediction(BaseModel):
    driver_id: str
    driver: str
    constructor: str
    grid: int
    actual_rank: int
    pre_weekend_rank: int
    post_qualifying_rank: int
    post_qualifying_p10: int | None
    post_qualifying_p90: int | None
    factors: list[Factor]


class RaceMetrics(BaseModel):
    spearman: float
    mean_abs_position_error: float
    podium_overlap: float
    exact_position_accuracy: float


class RacePrediction(BaseModel):
    race_id: str
    season: int
    round: int
    grand_prix: str
    models: dict[str, str]
    metrics: dict[str, RaceMetrics]
    drivers: list[DriverPrediction]


class RaceInfo(BaseModel):
    race_id: str
    season: int
    round: int
    grand_prix: str


class UpcomingDriver(BaseModel):
    driver_id: str
    driver: str
    constructor: str
    pred_rank: int
    grid: int | None
    p10: int | None
    p90: int | None
    factors: list[Factor]
    limited_history: bool
    history_note: str | None


class UpcomingStage(BaseModel):
    available: bool
    reason: str | None = None
    model: str | None = None
    drivers: list[UpcomingDriver] = []


class UpcomingRace(BaseModel):
    race_id: str
    season: int
    round: int
    grand_prix: str
    date: str
    has_grid: bool
    driver_source: str
    data_through: str
    stages: dict[str, UpcomingStage]


@lru_cache(maxsize=1)
def _store() -> dict:
    needed = ["oos_predictions.parquet", "metrics.json", "names.json"]
    missing = [n for n in needed if not (PROCESSED / n).exists()]
    if missing:
        raise HTTPException(503, f"Model artifacts missing ({', '.join(missing)}). Run: python -m app.pipeline --f1db <path>")
    return {
        "oos": pd.read_parquet(PROCESSED / "oos_predictions.parquet"),
        "metrics": json.loads((PROCESSED / "metrics.json").read_text()),
        "names": json.loads((PROCESSED / "names.json").read_text()),
        "upcoming": json.loads((PROCESSED / "upcoming.json").read_text()) if (PROCESSED / "upcoming.json").exists() else None,
    }


@app.get("/api/health")
def health():
    ready = all((PROCESSED / n).exists() for n in ("oos_predictions.parquet", "metrics.json", "names.json"))
    return {"status": "ok" if ready else "degraded", "artifacts_ready": ready, "version": app.version}


@app.get("/api/races", response_model=list[RaceInfo])
def races():
    s = _store()
    o = s["oos"].drop_duplicates("race_id").sort_values(["season", "round"], ascending=[False, False])
    gp = s["names"]["grands_prix"]
    return [RaceInfo(race_id=r.race_id, season=int(r.season), round=int(r["round"]),
                     grand_prix=gp.get(r.grand_prix, r.grand_prix)) for _, r in o.iterrows()]


def _race_metrics(df: pd.DataFrame, pred_col: str) -> RaceMetrics:
    from app.ml.metrics import ranking_metrics
    m = ranking_metrics(df["rank"], df[pred_col])
    return RaceMetrics(spearman=round(m["spearman"], 3), mean_abs_position_error=round(m["mean_abs_position_error"], 2),
                       podium_overlap=round(m["top3_overlap"], 3), exact_position_accuracy=round(m["exact_position_accuracy"], 3))


@app.get("/api/predictions/{race_id}", response_model=RacePrediction)
def prediction(race_id: str):
    s = _store()
    o, names, sel = s["oos"], s["names"], s["metrics"]["selected_models"]
    race = o[o["race_id"] == race_id]
    if race.empty:
        raise HTTPException(404, f"No out-of-sample prediction for race '{race_id}'. See /api/races.")
    pick = {st: race[(race["stage"] == st) & (race["system"] == sel[st])].set_index("driver_id") for st in sel}
    pre, post = pick["pre_weekend"], pick["post_qualifying"]
    iv = s["metrics"]["rank_intervals"]["post_qualifying"]
    first = post.iloc[0]
    drivers = []
    for did, r in post.sort_values("pred_rank").iterrows():
        rng = iv.get(str(int(r["pred_rank"])), {})
        drivers.append(DriverPrediction(
            driver_id=did, driver=names["drivers"].get(did, did), constructor=names["constructors"].get(r["constructor_id"], r["constructor_id"]),
            grid=int(r["grid"]), actual_rank=int(r["rank"]), pre_weekend_rank=int(pre.loc[did, "pred_rank"]),
            post_qualifying_rank=int(r["pred_rank"]), post_qualifying_p10=rng.get("p10"), post_qualifying_p90=rng.get("p90"),
            factors=[Factor(**f) for f in json.loads(r["top_factors"])]))
    p = pd.DataFrame({"rank": post["rank"], "post": post["pred_rank"], "pre": pre["pred_rank"]})
    return RacePrediction(
        race_id=race_id, season=int(first["season"]), round=int(first["round"]),
        grand_prix=names["grands_prix"].get(first["grand_prix"], first["grand_prix"]), models=sel,
        metrics={"pre_weekend": _race_metrics(p, "pre"), "post_qualifying": _race_metrics(p, "post")}, drivers=drivers)


@app.get("/api/upcoming", response_model=UpcomingRace)
def upcoming():
    """Prediction for the next race with no result yet. Post-qualifying is only
    available once qualifying and the starting grid are in the dataset."""
    s = _store()
    u = s["upcoming"]
    if not u:
        raise HTTPException(404, "No upcoming race found in the dataset.")
    n = s["names"]
    stages = {}
    for st, v in u["stages"].items():
        stages[st] = UpcomingStage(
            available=v["available"], reason=v.get("reason"), model=v.get("model"),
            drivers=[UpcomingDriver(driver=n["drivers"].get(d["driver_id"], d["driver_id"]),
                                    constructor=n["constructors"].get(d["constructor_id"], d["constructor_id"]),
                                    **{k: d[k] for k in ("driver_id", "pred_rank", "grid", "p10", "p90", "factors", "limited_history", "history_note")})
                     for d in v.get("drivers", [])])
    r = u["race"]
    return UpcomingRace(race_id=r["race_id"], season=r["season"], round=r["round"],
                        grand_prix=n["grands_prix"].get(r["grand_prix"], r["grand_prix"]), date=r["date"],
                        has_grid=r["has_grid"], driver_source=r["driver_source"], data_through=u["data_through"], stages=stages)


@app.get("/api/model/calibration")
def calibration(stage: Stage = Stage.post_qualifying):
    """For each predicted finishing position: the mean and 10th-90th percentile of the actual finish
    (out-of-sample, test seasons)."""
    iv = _store()["metrics"]["rank_intervals"][stage.value]
    return [{"predicted_position": int(k), **v} for k, v in sorted(iv.items(), key=lambda kv: int(kv[0]))]


@app.get("/api/model/metrics")
def model_metrics():
    m = dict(_store()["metrics"])
    m.pop("rank_intervals", None)
    return m


@app.get("/api/model/feature-importance")
def feature_importance(stage: Stage = Stage.post_qualifying):
    return _store()["metrics"]["feature_importance"][stage.value]


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")
