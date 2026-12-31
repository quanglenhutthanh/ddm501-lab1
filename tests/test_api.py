"""
Unit tests for Movie Rating Prediction API.

Run tests with:
    pytest tests/ -v
    pytest tests/ -v --cov=app --cov-report=html
"""

import pickle

import pytest
from fastapi.testclient import TestClient

from app import main as main_module
from app.main import app
from app.model import MovieRatingModel
from app.schemas import MAX_BATCH_SIZE

VALID_PAIR = {"user_id": "196", "movie_id": "242"}

# Create test client
client = TestClient(app)


@pytest.fixture(scope="module", autouse=True)
def run_app_startup():
    """Run the app's startup event so the model is loaded, as in production."""
    with client:
        yield


class FailingModel:
    """Stand-in for a loaded model whose predictions always fail."""

    def is_loaded(self):
        return True

    def predict_batch(self, pairs):
        raise ValueError("secret internal detail")


class FakePrediction:
    """Minimal prediction result for testing rating bounds."""

    def __init__(self, estimate):
        self.est = estimate


class FakeEstimateModel:
    """Stand-in model that returns a configured estimate."""

    def __init__(self, estimate):
        self.estimate = estimate

    def predict(self, user_id, movie_id):
        return FakePrediction(self.estimate)


# =============================================================================
# Health Check Tests
# =============================================================================
class TestHealthEndpoint:
    """Tests for the /health endpoint."""

    def test_health_check_returns_200(self):
        """Test that health endpoint returns 200 status code."""
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_check_response_format(self):
        """Test that health response has correct format."""
        response = client.get("/health")
        data = response.json()

        assert "status" in data
        assert "model_loaded" in data
        assert isinstance(data["status"], str)
        assert isinstance(data["model_loaded"], bool)

    def test_health_reports_healthy_when_model_loaded(self):
        """Test that health is reported as healthy once the model is loaded."""
        assert client.get("/health").json() == {"status": "healthy", "model_loaded": True}

    def test_health_reports_unhealthy_without_model(self, monkeypatch):
        """Test that health is reported as unhealthy when there is no model."""
        monkeypatch.setattr(main_module, "model", None)
        assert client.get("/health").json() == {"status": "unhealthy", "model_loaded": False}


# =============================================================================
# Root Endpoint Tests
# =============================================================================
class TestRootEndpoint:
    """Tests for the / endpoint."""

    def test_root_returns_200(self):
        """Test that root endpoint returns 200 status code."""
        response = client.get("/")
        assert response.status_code == 200

    def test_root_contains_api_info(self):
        """Test that root response contains API information."""
        response = client.get("/")
        data = response.json()

        assert "name" in data
        assert "version" in data
        assert "docs" in data
        assert data["health"] == "/health"


# =============================================================================
# Prediction Endpoint Tests
# =============================================================================
class TestPredictEndpoint:
    """Tests for the /predict endpoint."""

    def test_predict_valid_input(self):
        """Test prediction with valid input."""
        response = client.post("/predict", json=VALID_PAIR)
        assert response.status_code == 200
        data = response.json()
        assert "predicted_rating" in data
        assert 1.0 <= data["predicted_rating"] <= 5.0

    def test_predict_response_format(self):
        """Test that prediction response has correct format."""
        data = client.post("/predict", json=VALID_PAIR).json()

        assert set(data) == {"user_id", "movie_id", "predicted_rating", "model_version"}
        assert data["user_id"] == "196"
        assert data["movie_id"] == "242"
        assert isinstance(data["predicted_rating"], float)
        assert isinstance(data["model_version"], str)

    def test_predict_is_personalized(self):
        """Test that different users get different predictions for the same movie."""
        ratings = {
            client.post("/predict", json={"user_id": user, "movie_id": "242"}).json()[
                "predicted_rating"
            ]
            for user in ("1", "50", "196", "405")
        }
        assert len(ratings) > 1

    def test_predict_missing_user_id(self):
        """Test prediction with missing user_id."""
        response = client.post("/predict", json={"movie_id": "242"})
        assert response.status_code == 422
        assert response.json()["detail"][0]["loc"] == ["body", "user_id"]

    def test_predict_missing_movie_id(self):
        """Test prediction with missing movie_id."""
        response = client.post("/predict", json={"user_id": "196"})
        assert response.status_code == 422
        assert response.json()["detail"][0]["loc"] == ["body", "movie_id"]

    def test_predict_empty_body(self):
        """Test prediction with empty request body."""
        response = client.post("/predict", json={})
        assert response.status_code == 422


# =============================================================================
# Edge Case Tests
# =============================================================================
class TestEdgeCases:
    """Edge case tests."""

    @pytest.mark.parametrize(
        "pair",
        [
            {"user_id": "999999", "movie_id": "242"},
            {"user_id": "999999", "movie_id": "999999"},
        ],
    )
    def test_predict_unknown_user(self, pair):
        """Test that an unknown user still gets a valid default rating."""
        response = client.post("/predict", json=pair)
        assert response.status_code == 200
        assert 1.0 <= response.json()["predicted_rating"] <= 5.0

    def test_predict_unknown_movie(self):
        """Test that an unknown movie still gets a valid default rating."""
        response = client.post("/predict", json={"user_id": "196", "movie_id": "999999"})
        assert response.status_code == 200
        assert 1.0 <= response.json()["predicted_rating"] <= 5.0

    @pytest.mark.parametrize("bad_id", ["@#$%", "'; DROP TABLE--", "người dùng", "🎬"])
    def test_predict_special_characters_in_id(self, bad_id):
        """Test that special characters are treated as an unknown ID."""
        response = client.post("/predict", json={"user_id": bad_id, "movie_id": bad_id})
        assert response.status_code == 200
        assert response.json()["user_id"] == bad_id
        assert 1.0 <= response.json()["predicted_rating"] <= 5.0

    @pytest.mark.parametrize("bad_id", ["", "   ", "x" * 51, 196, None, ["196"]])
    @pytest.mark.parametrize("field", ["user_id", "movie_id"])
    def test_predict_invalid_id(self, field, bad_id):
        """Test that empty, too long and non-string IDs are rejected."""
        response = client.post("/predict", json={**VALID_PAIR, field: bad_id})
        assert response.status_code == 422

    def test_predict_strips_spaces(self):
        """Test that spaces around an ID do not change the prediction."""
        response = client.post("/predict", json={"user_id": " 196 ", "movie_id": "242 "})
        assert response.json() == client.post("/predict", json=VALID_PAIR).json()

    def test_predict_malformed_json(self):
        """Test that a body that is not JSON is rejected."""
        response = client.post(
            "/predict", content="not json", headers={"Content-Type": "application/json"}
        )
        assert response.status_code == 422

    def test_predict_wrong_method(self):
        """Test that GET is not allowed on /predict."""
        assert client.get("/predict").status_code == 405


# =============================================================================
# Error Handling Tests
# =============================================================================
class TestErrorHandling:
    """Tests for server-side failures."""

    REQUESTS = [("/predict", VALID_PAIR), ("/predict/batch", {"predictions": [VALID_PAIR]})]

    @pytest.mark.parametrize("path,body", REQUESTS)
    def test_model_not_loaded_returns_503(self, monkeypatch, path, body):
        """Test that predictions return 503 when the model is not loaded."""
        monkeypatch.setattr(main_module, "model", None)
        response = client.post(path, json=body)
        assert response.status_code == 503
        assert response.json() == {"detail": "Model not loaded"}

    @pytest.mark.parametrize("path,body", REQUESTS)
    def test_prediction_failure_returns_500(self, monkeypatch, path, body):
        """Test that a failing model returns 500 without leaking internal details."""
        monkeypatch.setattr(main_module, "model", FailingModel())
        response = client.post(path, json=body)
        assert response.status_code == 500
        assert response.json() == {"detail": "Prediction failed"}

    def test_app_starts_without_model_file(self, monkeypatch):
        """Test that the API still starts, and reports unhealthy, if loading fails."""

        def fail_to_load():
            raise FileNotFoundError("no model file")

        monkeypatch.setattr(main_module, "model", None)
        monkeypatch.setattr(main_module, "MovieRatingModel", fail_to_load)
        with TestClient(app) as other_client:
            assert other_client.get("/health").json()["model_loaded"] is False


# =============================================================================
# Model Info Endpoint Tests
# =============================================================================
class TestModelInfoEndpoint:
    """Tests for the /model/info endpoint."""

    def test_model_info_returns_200(self):
        """Test that model info endpoint returns 200."""
        response = client.get("/model/info")
        assert response.status_code == 200

    def test_model_info_contains_version(self):
        """Test that model info contains the version used in predictions."""
        data = client.get("/model/info").json()
        prediction = client.post("/predict", json=VALID_PAIR).json()
        assert data["model_version"] == prediction["model_version"]
        assert data["is_loaded"] is True
        assert data["dataset"] == "MovieLens 100K"
        assert data["metadata_loaded"] is True
        assert data["metrics"]["rmse"] >= 0.0
        assert data["metrics"]["mae"] >= 0.0


# =============================================================================
# Batch Prediction Tests
# =============================================================================
class TestBatchPredictEndpoint:
    """Tests for the /predict/batch endpoint."""

    def test_batch_predict_multiple_items(self):
        """Test that batch results match single predictions, in the same order."""
        pairs = [VALID_PAIR, {"user_id": "186", "movie_id": "302"}]
        response = client.post("/predict/batch", json={"predictions": pairs})
        assert response.status_code == 200
        data = response.json()
        assert data["total_count"] == 2
        assert data["predictions"] == [client.post("/predict", json=p).json() for p in pairs]

    def test_batch_predict_empty_list(self):
        """Test batch prediction with empty list."""
        response = client.post("/predict/batch", json={"predictions": []})
        assert response.status_code == 200
        assert response.json() == {"predictions": [], "total_count": 0}

    def test_batch_predict_one_invalid_item(self):
        """Test that one invalid item rejects the whole batch."""
        body = {"predictions": [VALID_PAIR, {"user_id": "", "movie_id": "242"}]}
        assert client.post("/predict/batch", json=body).status_code == 422

    def test_batch_predict_too_many_items(self):
        """Test that a batch over the size limit is rejected."""
        body = {"predictions": [VALID_PAIR] * (MAX_BATCH_SIZE + 1)}
        assert client.post("/predict/batch", json=body).status_code == 422


# =============================================================================
# Model Wrapper Tests
# =============================================================================
class TestMovieRatingModel:
    """Tests for loading the model file and predicting without the API."""

    def test_missing_file(self, tmp_path):
        """Test that a missing model file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            MovieRatingModel(str(tmp_path / "missing.pkl"))

    @pytest.mark.parametrize("content", [b"", b"not a pickle", pickle.dumps({"a": 1})])
    def test_bad_file(self, tmp_path, content):
        """Test that an empty, corrupted or unrelated file raises RuntimeError."""
        path = tmp_path / "bad.pkl"
        path.write_bytes(content)
        with pytest.raises(RuntimeError):
            MovieRatingModel(str(path))

    def test_predict_before_loading(self):
        """Test that predicting without a loaded model raises RuntimeError."""
        wrapper = MovieRatingModel()
        wrapper.model = None
        with pytest.raises(RuntimeError):
            wrapper.predict("196", "242")

    def test_predictions_stay_in_range(self):
        """Test that ratings are between 1 and 5 across many users and movies."""
        pairs = [(str(u), str(m)) for u in range(1, 944, 40) for m in range(1, 1683, 40)]
        ratings = MovieRatingModel().predict_batch(pairs)
        assert len(ratings) == len(pairs)
        assert all(1.0 <= rating <= 5.0 for rating in ratings)

    @pytest.mark.parametrize(
        "estimate,expected",
        [
            (0.25, 1.0),
            (5.75, 5.0),
        ],
    )
    def test_predictions_are_clipped_to_rating_range(self, estimate, expected):
        """Test that estimates outside 1-5 are clipped before rounding."""
        wrapper = MovieRatingModel()
        wrapper.model = FakeEstimateModel(estimate)
        assert wrapper.predict("196", "242") == expected


# =============================================================================
# Run tests
# =============================================================================
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
