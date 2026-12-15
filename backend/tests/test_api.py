import pytest
from fastapi.testclient import TestClient

from app.main import PROCESSED, app

client = TestClient(app)
ready = (PROCESSED / "oos_predictions.parquet").exists()


def test_health_reports_artifact_state():
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["status"] in {"ok", "degraded"}


@pytest.mark.skipif(not ready, reason="run python -m app.pipeline first")
def test_races_and_prediction_are_consistent():
    races = client.get("/api/races").json()
    assert races and races[0]["season"] >= races[-1]["season"]
    p = client.get(f"/api/predictions/{races[0]['race_id']}").json()
    n = len(p["drivers"])
    for key in ("post_qualifying_rank", "pre_weekend_rank", "actual_rank"):
        assert sorted(d[key] for d in p["drivers"]) == list(range(1, n + 1))  # unique P1..PN
    assert all(len(d["factors"]) == 3 for d in p["drivers"])
    assert [d["post_qualifying_rank"] for d in p["drivers"]] == list(range(1, n + 1))


@pytest.mark.skipif(not ready, reason="run python -m app.pipeline first")
def test_errors_and_validation():
    assert client.get("/api/predictions/1999-99").status_code == 404
    assert client.get("/api/model/feature-importance?stage=nope").status_code == 422
    imp = client.get("/api/model/feature-importance?stage=pre_weekend").json()
    assert abs(sum(imp.values()) - 1) < 0.01


@pytest.mark.skipif(not ready, reason="run python -m app.pipeline first")
def test_model_metrics_have_baselines_and_no_future_seasons():
    m = client.get("/api/model/metrics").json()
    assert "baseline_grid" in m["results"]["post_qualifying"]
    assert min(m["test_seasons"]) > 2014 and "rank_intervals" not in m


def test_index_page_served():
    assert client.get("/").status_code == 200


@pytest.mark.skipif(not ready, reason="run python -m app.pipeline first")
def test_upcoming_race_is_a_complete_unique_ranking():
    r = client.get("/api/upcoming")
    if r.status_code == 404:
        pytest.skip("dataset has no upcoming race")
    u = r.json()
    pre = u["stages"]["pre_weekend"]
    assert pre["available"]
    n = len(pre["drivers"])
    assert sorted(d["pred_rank"] for d in pre["drivers"]) == list(range(1, n + 1))
    if not u["has_grid"]:
        assert not u["stages"]["post_qualifying"]["available"] and u["stages"]["post_qualifying"]["reason"]


@pytest.mark.skipif(not ready, reason="run python -m app.pipeline first")
def test_calibration_and_paired_comparison_exposed():
    cal = client.get("/api/model/calibration?stage=post_qualifying").json()
    assert cal[0]["predicted_position"] == 1 and cal[0]["p10"] <= cal[0]["mean"] <= cal[0]["p90"]
    v = client.get("/api/model/metrics").json()["vs_baseline"]
    assert v["post_qualifying"]["baseline"] == "baseline_grid"
    assert v["pre_weekend"]["spearman"]["verdict"] in {"clearly better", "clearly worse", "no clear difference"}
