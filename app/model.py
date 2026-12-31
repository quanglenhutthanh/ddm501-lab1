"""
ML Model wrapper for movie rating prediction.
"""

import pickle
import logging
from typing import List, Tuple, Optional

from app.config import MODEL_PATH

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MovieRatingModel:
    """
    Wrapper class for the movie rating prediction model.
    
    This class handles:
    - Loading the trained model from disk
    - Making single predictions
    - Making batch predictions
    """
    
    def __init__(self, model_path: str = MODEL_PATH):
        """
        Initialize the model wrapper.
        
        Args:
            model_path: Path to the saved model file (.pkl)
        """
        self.model_path = model_path
        self.model = None
        self._load_model()
    
    def _load_model(self) -> None:
        """
        Load the trained model from disk.

        Raises:
            FileNotFoundError: If the model file does not exist
            RuntimeError: If the file is corrupted or is not a prediction model
        """
        try:
            with open(self.model_path, "rb") as f:
                loaded = pickle.load(f)
        except FileNotFoundError:
            logger.error(f"Model file not found: {self.model_path}")
            raise
        except Exception as e:
            # A damaged pickle can raise many different exception types
            logger.error(f"Could not read model file {self.model_path}: {e}")
            raise RuntimeError(f"Could not read model file: {self.model_path}") from e

        if not callable(getattr(loaded, "predict", None)):
            logger.error(f"No prediction model in file: {self.model_path}")
            raise RuntimeError(f"No prediction model in file: {self.model_path}")

        self.model = loaded
        logger.info(f"Model loaded successfully from {self.model_path}")

    def predict(self, user_id: str, movie_id: str) -> float:
        """
        Predict rating for a single user-movie pair.

        Unknown users or movies do not raise an error: SVD falls back to the
        average rating, adjusted by whichever of the two it does know.

        Args:
            user_id: User ID (string)
            movie_id: Movie ID (string)

        Returns:
            Predicted rating (float between 1.0 and 5.0), rounded to 2 decimals

        Raises:
            RuntimeError: If the model is not loaded
        """
        if not self.is_loaded():
            raise RuntimeError("Model is not loaded")

        # IDs are strings in the training data; an int would look like an unknown ID
        prediction = self.model.predict(str(user_id), str(movie_id))
        estimate = max(1.0, min(5.0, float(prediction.est)))
        return round(estimate, 2)

    def predict_batch(self, pairs: List[Tuple[str, str]]) -> List[float]:
        """
        Predict ratings for multiple user-movie pairs.

        Args:
            pairs: List of (user_id, movie_id) tuples

        Returns:
            List of predicted ratings, in the same order as the input
        """
        return [self.predict(user_id, movie_id) for user_id, movie_id in pairs]

    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self.model is not None


# =============================================================================
# Singleton instance (optional pattern)
# =============================================================================
# You can use this pattern to ensure only one model instance exists

_model_instance: Optional[MovieRatingModel] = None

def get_model() -> MovieRatingModel:
    """Get or create the model singleton instance."""
    global _model_instance
    if _model_instance is None:
        _model_instance = MovieRatingModel()
    return _model_instance
