"""Training and chronological evaluation of the race-finish models.

Models (per stage):
  ranker     LightGBM LambdaRank, one group per race
  regressor  LightGBM regression on normalised finishing rank
Baselines:
  post_qualifying: starting grid order
  pre_weekend:     recent driver form (mean finish of last 5 races)
Validation: rolling seasons. For each test season Y, train on seasons
[TRAIN_START, Y-1] and predict season Y. No tuning on the test seasons.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from lightgbm import LGBMRanker, LGBMRegressor

from app.features import STAGES
from app.ml.metrics import ranking_metrics, to_unique_ranking

TRAIN_START = 2014  # hybrid era
TEST_SEASONS = [2022, 2023, 2024, 2025, 2026]

COMMON = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=30,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=7, verbose=-1)


def _groups(d: pd.DataFrame) -> list[int]:
    return d.groupby("race_idx", sort=True).size().tolist()


def fit(stage: str, kind: str, train: pd.DataFrame):
    cols = STAGES[stage]
    train = train.sort_values(["race_idx", "driver_id"])
    X = train[cols]
    if kind == "ranker":
        y = (train["n_drivers"] - train["rank"]).astype(int)  # higher = better finish
        # Exponential gain (top finishers weigh more). Chosen over linear gain on
        # 2019-2021 validation seasons, not on the test seasons.
        m = LGBMRanker(objective="lambdarank", label_gain=[2**i - 1 for i in range(31)], **COMMON)
        m.fit(X, y, group=_groups(train))
    elif kind == "regressor":
        y = (train["rank"] - 1) / (train["n_drivers"] - 1)
        m = LGBMRegressor(objective="regression", **COMMON)
        m.fit(X, y)
    else:
        raise ValueError(kind)
    return m


def score(model, kind: str, stage: str, d: pd.DataFrame) -> np.ndarray:
    """Return a score where LOWER = finishes ahead."""
    s = model.predict(d[STAGES[stage]])
    return -s if kind == "ranker" else s


def top_factors(model, kind: str, stage: str, d: pd.DataFrame, k: int = 3) -> list[str]:
    """Per-driver top-k feature contributions (LightGBM exact SHAP values).
    `benefit` > 0 means the feature pushed the driver toward a better finish."""
    cols = STAGES[stage]
    contrib = model.predict(d[cols], pred_contrib=True)[:, :-1]
    benefit = contrib if kind == "ranker" else -contrib
    out = []
    for i in range(len(d)):
        top = np.argsort(-np.abs(benefit[i]))[:k]
        out.append(json.dumps([{"feature": cols[j], "value": None if pd.isna(d[cols[j]].iloc[i]) else round(float(d[cols[j]].iloc[i]), 4),
                                "benefit": round(float(benefit[i][j]), 4)} for j in top]))
    return out


def baseline_scores(stage: str, d: pd.DataFrame) -> dict[str, np.ndarray]:
    form = d["drv_rank5"].fillna(d.groupby("race_idx")["drv_rank5"].transform("mean")).fillna(10.5)
    out = {"baseline_form": form.to_numpy()}
    if stage == "post_qualifying":
        out["baseline_grid"] = d["grid"].to_numpy()
    return out


def rank_within_races(d: pd.DataFrame, scores: np.ndarray, tiebreak_col: str = "grid") -> np.ndarray:
    ranks = np.zeros(len(d), dtype=int)
    for _, idx in d.groupby("race_idx").indices.items():
        ranks[idx] = to_unique_ranking(scores[idx], tiebreak=d[tiebreak_col].to_numpy()[idx])
    return ranks


def per_race_metrics(d: pd.DataFrame, pred_rank: np.ndarray) -> pd.DataFrame:
    rows = []
    for _, idx in d.groupby("race_idx").indices.items():
        actual, pred = d["rank"].to_numpy()[idx], pred_rank[idx]
        m = ranking_metrics(actual, pred)
        m["winner_correct"] = float(pred[np.argmin(actual)] == 1)
        m["podium_overlap"] = m.pop("top3_overlap")
        m["top5_overlap"] = m["top5_overlap"]
        m["race_id"] = d["race_id"].to_numpy()[idx][0]
        m["season"] = int(d["season"].to_numpy()[idx][0])
        rows.append(m)
    return pd.DataFrame(rows)


def rolling_evaluation(feats: pd.DataFrame, stage: str):
    """Returns (oos_predictions, per_race_metrics) for all candidate systems."""
    oos, metrics = [], []
    for year in TEST_SEASONS:
        train = feats[(feats["season"] >= TRAIN_START) & (feats["season"] < year)]
        test = feats[feats["season"] == year].sort_values(["race_idx", "driver_id"]).reset_index(drop=True)
        if test.empty:
            continue
        systems = dict(baseline_scores(stage, test))
        factors = {}
        for kind in ("ranker", "regressor"):
            mdl = fit(stage, kind, train)
            systems[kind] = score(mdl, kind, stage, test)
            factors[kind] = top_factors(mdl, kind, stage, test)
        for name, sc in systems.items():
            pr = rank_within_races(test, sc)
            pm = per_race_metrics(test, pr)
            pm["system"], pm["stage"] = name, stage
            metrics.append(pm)
            o = test[["race_id", "season", "round", "grand_prix", "driver_id", "constructor_id", "grid", "rank"]].copy()
            o["pred_rank"], o["score"], o["system"], o["stage"] = pr, sc, name, stage
            o["top_factors"] = factors.get(name)
            oos.append(o)
    return pd.concat(oos, ignore_index=True), pd.concat(metrics, ignore_index=True)


METRIC_COLS = ["spearman", "kendall_tau", "mean_abs_position_error", "podium_overlap",
               "top5_overlap", "exact_position_accuracy", "winner_correct"]


def summarize(pm: pd.DataFrame) -> dict:
    out = {}
    for (stage, system), g in pm.groupby(["stage", "system"]):
        out.setdefault(stage, {})[system] = {
            "overall": {c: round(float(g[c].mean()), 4) for c in METRIC_COLS} | {"n_races": int(len(g))},
            "by_season": {
                int(y): {c: round(float(gg[c].mean()), 4) for c in METRIC_COLS} | {"n_races": int(len(gg))}
                for y, gg in g.groupby("season")
            },
        }
    return out


def rank_intervals(oos: pd.DataFrame, system: str, lo: float = 0.1, hi: float = 0.9) -> dict:
    """Empirical 80% interval of the actual finishing rank given the predicted
    rank, from out-of-sample predictions only (not a model-internal score)."""
    o = oos[oos["system"] == system]
    res = {}
    for r in range(1, int(o["pred_rank"].max()) + 1):
        near = o[(o["pred_rank"] >= r - 1) & (o["pred_rank"] <= r + 1)]["rank"]
        if len(near) >= 20:
            res[r] = {"p10": int(np.quantile(near, lo)), "p90": int(np.quantile(near, hi)),
                      "mean": round(float(near.mean()), 2), "n": int(len(near))}
    return res


# (metric, higher_is_better)
COMPARED = [("spearman", True), ("mean_abs_position_error", False), ("podium_overlap", True), ("winner_correct", True)]


def paired_comparison(pm: pd.DataFrame, stage: str, system: str, baseline: str, n_boot: int = 4000, seed: int = 7) -> dict:
    """Per-race paired difference (system - baseline) with a bootstrap 95% CI.

    Same races for both, so race difficulty cancels. `verdict` says whether the
    CI excludes zero in the system's favour/disfavour; otherwise the honest
    answer is 'no clear difference'."""
    a = pm[(pm["stage"] == stage) & (pm["system"] == system)].set_index("race_id")
    b = pm[(pm["stage"] == stage) & (pm["system"] == baseline)].set_index("race_id").loc[a.index]
    rng = np.random.default_rng(seed)
    out = {"baseline": baseline, "n_races": int(len(a))}
    for col, high in COMPARED:
        d = (a[col] - b[col]).to_numpy()
        boots = rng.choice(d, size=(n_boot, len(d))).mean(axis=1)
        lo, hi = (float(x) for x in np.quantile(boots, [0.025, 0.975]))
        gain = d if high else -d
        better = (lo > 0) if high else (hi < 0)
        worse = (hi < 0) if high else (lo > 0)
        out[col] = {
            "mean_diff": round(float(d.mean()), 4), "ci95": [round(lo, 4), round(hi, 4)],
            "races_model_better": round(float((gain > 0).mean()), 3), "races_model_worse": round(float((gain < 0).mean()), 3),
            "higher_is_better": high,
            "verdict": "clearly better" if better else "clearly worse" if worse else "no clear difference",
        }
    return out
