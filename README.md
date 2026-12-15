# GRIDWISE

Predicts the **final finishing position** of every driver in a Formula 1 race, shows how the prediction changes once practice, qualifying and the starting grid are known, and publishes its own measured accuracy next to simple baselines.

The web page has three parts: the **next race** (predicted now from the entry list, upgraded automatically once qualifying and the grid are in the data), a **race review** of any past test race (predicted vs actual), and a **model metrics** section.

## What it predicts

For each race, a full ranking P1–PN of the drivers who started, at two stages:

| Stage | Inputs |
|---|---|
| **Pre-weekend** | History only: recent driver and team form, circuit record, season points, reliability |
| **Post-qualifying** | The above + this weekend's practice pace, qualifying pace and the **official starting grid** (penalties included) |

Target: classified finishers keep their official position; retirements follow, ordered by laps completed; disqualified drivers last. Drivers who did not start are excluded.

## Data

[f1db](https://github.com/f1db/f1db) (CC BY 4.0): race results, qualifying, practice and official starting grids, 2010 onward (loaded here through the 2026 season). Models train on 2014+ (hybrid era). The F1 live APIs (FastF1, Jolpica, OpenF1) are not used, so nothing is downloaded at runtime.

## Method

- **Features** (`app/features.py`): all history features for race R use only races before R. Test: `tests/test_pipeline_logic.py` scrambles the results of race R and every later race and asserts R's features are unchanged.
- **Models** (`app/model.py`): LightGBM LambdaRank and LightGBM regression, compared per stage; the better by overall Spearman is served. The ranker's top-weighted gain was chosen on 2019–2021 validation seasons, not the test seasons.
- **Validation**: rolling seasons. To score season Y, train on 2014…Y−1, predict Y. Test seasons 2022–2026 (115 races). Every prediction shown in the app is one of these out-of-sample predictions.
- **Explanations**: LightGBM exact SHAP values; the app shows each driver's top three factors for the race.
- **Uncertainty**: the empirical 10th–90th percentile of the actual finish for each predicted position, measured on the out-of-sample predictions. Ranking scores are never presented as probabilities.

## Results (115 races, 2022–2026)

| Stage | System | Rank corr. (Spearman) | Avg position error | Podium overlap | Winner correct |
|---|---|---|---|---|---|
| Post-qualifying | Baseline: grid order | 0.636 | 3.42 | 0.661 | 57% |
| Post-qualifying | **LambdaRank** | **0.675** | **3.28** | 0.652 | 54% |
| Pre-weekend | Baseline: recent form | 0.580 | 3.92 | 0.513 | 40% |
| Pre-weekend | **Regression** | **0.614** | **3.75** | 0.528 | 39% |

Each comparison is paired by race and bootstrapped (95% interval). Result: rank correlation improves **clearly** over its baseline at both stages (post-qualifying +0.039, interval +0.017 to +0.061; pre-weekend +0.034, +0.014 to +0.056). Pre-weekend position error also improves clearly. For post-qualifying position error, podium overlap and winner accuracy there is **no clear difference** from grid order: the model is not demonstrably better than the grid at picking the winner or podium, and with ~115 races the data cannot separate them. Exact-position accuracy is low (~14%) because races contain safety cars, strategy swings and retirements that no pre-race data predicts. Full numbers, including per-season, are in `data/processed/metrics.json` and the app.

## Limitations

- No race-day information (weather, tyre strategy, safety cars). A first-lap collision is unpredictable by construction.
- Regulation changes (2022, 2026) reduce the value of older history; the model has no explicit era handling.
- Practice times are single-lap best times and are not fuel or tyre corrected, so they are noisy.
- Pre-weekend predictions lean on team qualifying form, so they can undervalue a driver who consistently beats his car (e.g. a recent winner who qualifies mid-grid). Post-qualifying predictions correct this once the grid is known.
- Drivers with little history (rookies) or teams with no history are flagged in the app; their predictions are extrapolations.

## Run

```bash
cd backend
pip install -r requirements.txt
git clone --depth 1 https://github.com/f1db/f1db ../../f1db     # data
python -m app.pipeline --f1db ../../f1db                         # features, evaluation, models (~30 s)
uvicorn app.main:app --port 8000                                 # http://localhost:8000
pytest                                                           # 21 tests
```

To update with new races (or once qualifying for the next race is added to f1db): `git pull` in the f1db clone and rerun the pipeline. The next-race prediction switches to post-qualifying automatically when the starting grid appears.

### Deploy

The container includes the precomputed artifacts, so it needs no runtime data access.

For a local container:

```bash
docker build -t gridwise backend
docker run --rm -p 8000:8000 gridwise
```

For Render:

1. Push this repository to GitHub.
2. In Render, choose **New > Blueprint** and connect the repository.
3. Render reads `render.yaml`, builds `backend/Dockerfile`, and deploys the service.
4. Confirm the deployment at `/api/health`; the expected status is `{"status":"ok","artifacts_ready":true,"version":"0.2.0"}`.

GitHub Actions runs the test suite and builds the container for every push to `main` and every pull request.

## API

`GET /api/upcoming` · `GET /api/races` · `GET /api/predictions/{race_id}` (e.g. `2026-23`) · `GET /api/model/metrics` (accuracy, per-season, paired comparison vs baseline) · `GET /api/model/calibration?stage=` · `GET /api/model/feature-importance?stage=` · `GET /api/health`. OpenAPI docs at `/docs`.
