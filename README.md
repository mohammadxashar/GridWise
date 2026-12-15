# GRIDWISE
### Formula 1 Race Prediction & Motorsport Analytics

**Predicting the final finishing positions of Formula 1 drivers using machine learning, historical race data, and explainable analytics.**

<p align="left">
  <a href="https://gridwise-tghs.onrender.com/"><strong>🚀 Live Demo</strong></a> ·
  <a href="https://gridwise-tghs.onrender.com/docs"><strong>API Documentation</strong></a> ·
  <a href="https://gridwise-tghs.onrender.com/api/health"><strong>Health Check</strong></a>
</p>

---

## Overview

GRIDWISE is a Formula 1 predictive analytics platform that forecasts the **final finishing position of every driver in a Grand Prix**, evaluates prediction accuracy, and tracks how predictions evolve as more race-weekend information becomes available.

The platform generates predictions at two stages:

- **Pre-weekend:** Forecasts race outcomes using historical driver and constructor performance.
- **Post-qualifying:** Updates predictions using practice performance, qualifying results, and the official starting grid, including penalties.

GRIDWISE also provides historical race reviews, driver-level explanations, prediction uncertainty, and model performance comparisons against simple baselines.

## Key Features

- **Full-Grid Prediction:** Predicts the finishing order of all race starters, from P1 to PN.
- **Two Prediction Stages:** Generates pre-weekend and post-qualifying predictions.
- **Historical Race Analysis:** Compares predicted finishing positions against actual race results.
- **Driver-Level Explainability:** Uses SHAP to identify the most influential factors behind individual predictions.
- **Prediction Uncertainty:** Displays empirical finishing-position ranges based on historical out-of-sample predictions.
- **Model Evaluation:** Reports ranking correlation, average position error, podium overlap, and winner accuracy.
- **Baseline Comparison:** Evaluates machine learning models against historical-form and grid-order baselines.

## Prediction Methodology

| Prediction Stage | Information Used |
|---|---|
| **Pre-weekend** | Historical driver and constructor performance, recent form, circuit history, championship points, and reliability |
| **Post-qualifying** | Historical features, current-weekend practice performance, qualifying pace, and official starting grid, including penalties |

### Prediction Target

GRIDWISE predicts the final race classification rather than qualifying positions.

The target follows these rules:

- Classified finishers retain their official finishing positions.
- Retired drivers are placed after classified finishers and ordered by laps completed.
- Disqualified drivers are placed last.
- Drivers who did not start are excluded.

## Data Sources

GRIDWISE uses the open-source [f1db dataset](https://github.com/f1db/f1db), distributed under the **CC BY 4.0** license.

The dataset provides:

- Grand Prix race results and classifications
- Qualifying results
- Practice session results
- Official starting grids
- Driver and constructor information
- Historical championship data

| Data Coverage | Model Training | Evaluation |
|---|---|---|
| 2010–2026 | 2014 onward | 2022–2026 |

The platform uses preprocessed historical data and precomputed model artifacts. It does not depend on live F1 APIs or external data downloads when serving predictions.

## Machine Learning Approach

GRIDWISE evaluates two LightGBM-based approaches:

| Model | Approach | Prediction Stage |
|---|---|---|
| LightGBM Regression | Predicts individual finishing positions | Pre-weekend |
| LightGBM LambdaRank | Learns the relative ordering of drivers | Post-qualifying |

Models are evaluated using chronological, season-based validation. For each evaluation season, training uses only preceding seasons to prevent future information from influencing predictions.

The better-performing model for each stage is selected based on overall Spearman rank correlation.

### Explainability & Uncertainty

- **SHAP:** Provides driver-level explanations by identifying the three most influential prediction factors.
- **Prediction Ranges:** Uses empirical 10th–90th percentile finishing-position ranges derived from historical out-of-sample predictions.
- **Ranking Scores:** Model ranking scores are not interpreted or presented as probabilities.

## Model Performance

Evaluation covers **115 races across the 2022–2026 seasons**.

| Prediction Stage | Model / Baseline | Spearman Rank Correlation | Avg. Position Error | Podium Overlap | Winner Correct |
|---|---|---:|---:|---:|---:|
| Post-qualifying | Grid Order Baseline | 0.636 | 3.42 | 0.661 | 57% |
| Post-qualifying | **LambdaRank** | **0.675** | **3.28** | 0.652 | 54% |
| Pre-weekend | Recent Form Baseline | 0.580 | 3.92 | 0.513 | 40% |
| Pre-weekend | **Regression** | **0.614** | **3.75** | 0.528 | 39% |

### Key Findings

- Post-qualifying ranking correlation improves from **0.636 to 0.675** compared with grid order.
- Pre-weekend ranking correlation improves from **0.580 to 0.614** compared with the recent-form baseline.
- Pre-weekend average position error decreases from **3.92 to 3.75 positions**.
- Post-qualifying podium overlap and winner accuracy do not show a clear improvement over grid order.

Paired race-level comparisons with bootstrapped 95% confidence intervals show improvements in ranking correlation at both stages:

| Stage | Improvement | 95% Confidence Interval |
|---|---:|---:|
| Post-qualifying | +0.039 | +0.017 to +0.061 |
| Pre-weekend | +0.034 | +0.014 to +0.056 |

These results indicate that the models improve the overall ordering of drivers. However, the post-qualifying model has not demonstrated a clear advantage over grid order in predicting the winner or podium.

Detailed evaluation results, including per-season metrics, are available in `data/processed/metrics.json` and within the application.

## Limitations

- **Race-day events:** Safety cars, collisions, weather changes, and strategic decisions are not included.
- **Regulation changes:** Historical performance may become less relevant following major technical regulation changes.
- **Practice data:** Best practice lap times are not corrected for fuel load or tyre condition.
- **Driver performance:** Pre-weekend predictions can underestimate drivers who consistently outperform their cars.
- **Limited history:** Predictions for rookies and drivers with limited historical data involve greater uncertainty.

These limitations should be considered when interpreting individual predictions and model performance.

## Technology Stack

| Component | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | LightGBM |
| Model Explainability | SHAP |
| Backend | FastAPI, Uvicorn |
| Testing | Pytest |
| Dataset | f1db |
| Containerization | Docker |
| Deployment | Render |
| CI/CD | GitHub Actions |

## Getting Started

### Prerequisites

- Python 3.10+
- Git
- Docker (optional)

### Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd GRIDWISE
```

Install dependencies:

```bash
cd backend
pip install -r requirements.txt
```

Download the historical dataset:

```bash
git clone --depth 1 https://github.com/f1db/f1db ../../f1db
```

Run the application:

```bash
uvicorn app.main:app --port 8000
```

Access the API documentation:

```text
http://localhost:8000/docs
```

### Docker

Build the container:

```bash
docker build -t gridwise backend
```

Run the application:

```bash
docker run --rm -p 8000:8000 gridwise
```

## Deployment

GRIDWISE is deployed on **Render** using Docker.

The deployment includes precomputed datasets, model artifacts, and application dependencies, allowing predictions to be served without downloading historical data at runtime.

The application exposes a health-check endpoint:

```text
/api/health
```

GitHub Actions automatically runs the test suite and builds the Docker image on pushes to `main` and pull requests.

## API Reference

| Endpoint | Description |
|---|---|
| `GET /api/upcoming` | Retrieves the upcoming Grand Prix and its available prediction |
| `GET /api/races` | Lists available historical races |
| `GET /api/predictions/{race_id}` | Retrieves race predictions |
| `GET /api/model/metrics` | Returns model performance and baseline comparisons |
| `GET /api/model/calibration?stage=` | Returns prediction uncertainty information |
| `GET /api/model/feature-importance?stage=` | Retrieves model feature importance |
| `GET /api/health` | Checks application and artifact availability |

Interactive API documentation is available at `/docs`.

---

## Project Objective

GRIDWISE explores the application of machine learning to motorsport analytics through temporal feature engineering, learning-to-rank algorithms, explainable predictions, and rigorous out-of-sample evaluation.

Rather than presenting predictions without context, the platform measures performance against established baselines and makes the strengths and limitations of its models transparent.

**GRIDWISE — Data-driven insights into Formula 1 race outcomes.**
