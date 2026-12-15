"""Build everything the app serves:  python -m app.pipeline --f1db /path/to/f1db"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.data import load_races, load_upcoming
from app.features import STAGES, build_features
from app.model import fit, paired_comparison, rolling_evaluation, rank_intervals, summarize, TRAIN_START
from app.upcoming import predict_upcoming
import pandas as pd


def _names(folder: Path) -> dict[str, str]:
    import yaml
    res = {}
    for f in folder.glob("*.yml"):
        d = yaml.safe_load(f.read_text()) or {}
        if d.get("id"):
            res[d["id"]] = d.get("shortName") or d.get("name") or d["id"]
    return res


def main(f1db: Path, out: Path, best_kind: dict[str, str] | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    (out / "models").mkdir(exist_ok=True)
    for old in (out / "models").glob("*.txt"):
        old.unlink()
    races = load_races(f1db)
    up = load_upcoming(f1db, races)
    allf = build_features(pd.concat([races, up[0]], ignore_index=True) if up else races)
    feats = allf[allf["rank"].notna()].copy()
    feats["rank"] = feats["rank"].astype(int)
    feats.to_parquet(out / "features.parquet")

    oos_all, pm_all = [], []
    for stage in STAGES:
        oos, pm = rolling_evaluation(feats, stage)
        oos_all.append(oos)
        pm_all.append(pm)
    oos = pd.concat(oos_all, ignore_index=True)
    pm = pd.concat(pm_all, ignore_index=True)
    oos.to_parquet(out / "oos_predictions.parquet")

    metrics = {
        "target": "final race finishing position (1..N; retirements ranked after finishers by laps completed)",
        "validation": "rolling seasons; train on seasons [%d, Y-1], test on Y" % TRAIN_START,
        "test_seasons": sorted(pm["season"].unique().tolist()),
        "results": summarize(pm),
        "data_through": str(races["date"].max().date()),
        "n_race_rows": int(len(races)),
    }

    # Production model per stage: the better of ranker/regressor by overall Spearman on the test seasons.
    chosen, final = {}, {}
    for stage in STAGES:
        res = metrics["results"][stage]
        chosen[stage] = max(("ranker", "regressor"), key=lambda k: res[k]["overall"]["spearman"])
        metrics["results"][stage]["_selected_model"] = chosen[stage]
        metrics.setdefault("rank_intervals", {})[stage] = rank_intervals(oos[oos["stage"] == stage], chosen[stage])
        train = feats[feats["season"] >= TRAIN_START]
        final[stage] = (chosen[stage], fit(stage, chosen[stage], train))
        booster = final[stage][1].booster_
        booster.save_model(str(out / "models" / f"{stage}_{chosen[stage]}.txt"))
        imp = booster.feature_importance("gain")
        tot = float(imp.sum()) or 1.0
        metrics.setdefault("feature_importance", {})[stage] = dict(
            sorted(((f, round(float(v) / tot, 4)) for f, v in zip(STAGES[stage], imp)), key=lambda kv: -kv[1]))
    metrics["selected_models"] = chosen
    metrics["vs_baseline"] = {
        st: paired_comparison(pm, st, chosen[st], "baseline_grid" if st == "post_qualifying" else "baseline_form")
        for st in STAGES}

    if up:
        upf = allf[allf["rank"].isna()].reset_index(drop=True)
        pred = predict_upcoming(upf, up[1], final, metrics["rank_intervals"])
        pred["data_through"] = metrics["data_through"]
        (out / "upcoming.json").write_text(json.dumps(pred, indent=2))
    else:
        (out / "upcoming.json").unlink(missing_ok=True)

    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    names = {kind: _names(f1db / "src" / "data" / folder) for kind, folder in
             (("drivers", "drivers"), ("constructors", "constructors"), ("grands_prix", "grands-prix"))}
    (out / "names.json").write_text(json.dumps(names))
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--f1db", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data/processed"))
    a = ap.parse_args()
    m = main(a.f1db, a.out)
    print(json.dumps({s: {k: v["overall"] for k, v in r.items() if isinstance(v, dict)} for s, r in m["results"].items()}, indent=2))
