# Movie Rating Prediction API

DDM501 - Lab 1: First ML Product

A REST API that predicts the rating (1 to 5) a user would give to a movie. It serves an SVD collaborative filtering model trained on the [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) dataset: 100,000 ratings from 943 users on 1,682 movies.

## Features

- Rating prediction for one user-movie pair, or up to 1,000 pairs in one request
- Input validation with clear error messages
- Health check that reports whether the model is loaded
- Interactive API documentation (Swagger UI)
- Docker image with a built-in health check
- Reproducible training script (fixed random seed)

## Prerequisites

- **With Docker:** Docker with Docker Compose v2
- **Without Docker:** Python 3.10 to 3.12 and a C compiler, because `scikit-surprise` is compiled during installation
  - Ubuntu: `sudo apt install build-essential python3-venv`
  - macOS: `xcode-select --install`
  - Windows: use WSL2 with Ubuntu, or install Microsoft C++ Build Tools

## Quick Start with Docker

The trained model is included in the repository, so no training is needed.

```bash
docker compose up -d --build
docker compose ps        # STATUS shows "healthy" after about 30 seconds
```

Open http://localhost:8000/docs to try the API. To stop it:

```bash
docker compose down
```

## Installation without Docker

```bash
# Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Start the API
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### Retrain the model (optional)

```bash
python scripts/train_model.py
```

The script downloads the dataset to `data/`, runs 5-fold cross-validation, trains on all ratings and saves `models/svd_model.pkl`. Restart the API to load the new model.

| Metric (5-fold cross-validation) | Mean |
|---|---|
| RMSE | 0.9350 |
| MAE | 0.7372 |

## API Usage

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Health status and whether the model is loaded |
| POST | `/predict` | Predict one rating |
| POST | `/predict/batch` | Predict up to 1,000 ratings |
| GET | `/model/info` | Model version, type, dataset and cross-validation metrics |
| GET | `/` | API information |
| GET | `/docs` | Swagger UI |

### Health check

```bash
curl http://localhost:8000/health
```

```json
{"status": "healthy", "model_loaded": true}
```

### Predict one rating

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"user_id": "196", "movie_id": "242"}'
```

```json
{"user_id": "196", "movie_id": "242", "predicted_rating": 3.58, "model_version": "1.0.0"}
```

IDs are strings. Unknown users and movies are accepted: the model falls back to average ratings.

### Predict several ratings

```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"predictions": [{"user_id": "196", "movie_id": "242"}, {"user_id": "186", "movie_id": "302"}]}'
```

```json
{
  "predictions": [
    {"user_id": "196", "movie_id": "242", "predicted_rating": 3.58, "model_version": "1.0.0"},
    {"user_id": "186", "movie_id": "302", "predicted_rating": 3.84, "model_version": "1.0.0"}
  ],
  "total_count": 2
}
```

### Errors

| Status | Meaning |
|---|---|
| 422 | Invalid input: missing field, empty ID, ID over 50 characters, or ID that is not a string |
| 500 | Prediction failed; details are in the server log |
| 503 | The model is not loaded |

### Model information

```bash
curl http://localhost:8000/model/info
```

```json
{
  "model_version": "1.0.0",
  "model_type": "SVD (Collaborative Filtering)",
  "dataset": "MovieLens 100K",
  "metrics": {"rmse": 0.9350, "mae": 0.7372},
  "metadata_loaded": true,
  "is_loaded": true
}
```

The training script writes `models/model_metadata.json` with RMSE/MAE and training parameters.

## Configuration

| Environment variable | Default | Description |
|---|---|---|
| `MODEL_PATH` | `models/svd_model.pkl` | Model file to load |
| `MODEL_METADATA_PATH` | `models/model_metadata.json` | Model metadata file for `/model/info` |
| `MODEL_VERSION` | `1.0.0` | Version returned with each prediction |

## Running Tests

```bash
pytest tests/ -v

# With coverage report in htmlcov/
pytest tests/ -v --cov=app --cov-report=html
```

The tests use `models/svd_model.pkl`, which is included in the repository.

## Latency Check

Measured inside Docker Compose on the API container network:

| Scenario | p50 | p95 |
|---|---|---|
| 100 sequential `/predict` requests | 1.37 ms | 3.30 ms |
| 100 concurrent `/predict` requests | 59.36 ms | 105.89 ms |
| Batch 1,000 predictions | 12.55 ms total | - |

These values are environment-dependent and are evidence of behavior, not a guaranteed SLA.

## Project Structure

```
├── app/
│   ├── main.py           # FastAPI application and endpoints
│   ├── model.py          # Model loading and prediction
│   ├── schemas.py        # Request and response schemas
│   └── config.py         # Configuration
├── models/
│   ├── svd_model.pkl     # Trained model
│   └── model_metadata.json # Dataset, metrics and training parameters
├── scripts/
│   └── train_model.py    # Training script
├── tests/
│   └── test_api.py       # API and model tests
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Notes

- `scikit-surprise` is 1.1.4 instead of the starter's 1.1.3. Version 1.1.4 declares its build dependencies properly, which makes compiling it more reliable.
- Only load model files you trust: Python pickle files can run code when opened.

## Team

| Name | GitHub | Contribution |
|---|---|---|
| Đỗ Hoàng Tỷ Phú | [@dofu18](https://github.com/dofu18) | Model, API, tests, Docker files, README |
| Bùi Đặng Minh Quân | [@quanminhdangbui1](https://github.com/quanminhdangbui1) | Docker build and verification, retraining check on Python 3.10, README walkthrough from a fresh clone |
| Lê Nhựt Thanh Quang | [@quanglenhutthanh](https://github.com/quanglenhutthanh) | Model, API, tests, Docker files, README |
| Nguyễn Xuân Trường | [@truong0204](https://github.com/truong0204) | Docker build and verification, retraining check on Python 3.10, README walkthrough from a fresh clone |

## Data Source

F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4, Article 19. https://doi.org/10.1145/2827872
