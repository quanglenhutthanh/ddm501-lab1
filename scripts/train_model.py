"""
Script to train and save the movie rating prediction model.

This script:
1. Downloads the MovieLens 100K dataset
2. Trains an SVD model using collaborative filtering
3. Evaluates the model with cross-validation
4. Saves the trained model to disk

Usage:
    python scripts/train_model.py
"""

import pickle
import os
import json
from datetime import datetime, timezone
from pathlib import Path

# Keep the dataset inside the project (data/ is git-ignored).
# Must be set before importing surprise, which reads it at import time.
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
os.environ.setdefault("SURPRISE_DATA_FOLDER", os.path.join(DATA_DIR, ""))

from surprise import Dataset, SVD  # noqa: E402
from surprise.model_selection import KFold, cross_validate  # noqa: E402

# Fixed seed so that every run gives the same model and metrics
RANDOM_STATE = 42


def main():
    """Main function to train and save the model."""
    
    print("=" * 60)
    print("Movie Rating Prediction Model Training")
    print("=" * 60)
    
    # Create models directory if it doesn't exist
    models_dir = Path(__file__).parent.parent / "models"
    models_dir.mkdir(exist_ok=True)
    
    model_path = models_dir / "svd_model.pkl"
    
    # ==========================================================================
    # Step 1: Load data
    # ==========================================================================
    print("\n[1/4] Loading MovieLens 100K dataset...")
    data = Dataset.load_builtin('ml-100k', prompt=False)
    print("      Dataset loaded successfully!")
    print(f"      - This dataset contains 100,000 ratings")
    print(f"      - From 943 users on 1,682 movies")
    
    # ==========================================================================
    # Step 2: Cross-validation
    # ==========================================================================
    print("\n[2/4] Performing cross-validation...")
    
    # Define the SVD model
    model = SVD(
        n_factors=100,      # Number of latent factors
        n_epochs=20,        # Number of training epochs
        lr_all=0.005,       # Learning rate
        reg_all=0.02,       # Regularization term
        random_state=RANDOM_STATE
    )
    
    # Run 5-fold cross-validation
    cv_results = cross_validate(
        model, 
        data, 
        measures=['RMSE', 'MAE'], 
        cv=KFold(n_splits=5, random_state=RANDOM_STATE), 
        verbose=True
    )
    
    print(f"\n      Cross-validation results:")
    print(f"      - Mean RMSE: {cv_results['test_rmse'].mean():.4f}")
    print(f"      - Mean MAE:  {cv_results['test_mae'].mean():.4f}")
    
    # ==========================================================================
    # Step 3: Train on full dataset
    # ==========================================================================
    print("\n[3/4] Training on full dataset...")
    
    trainset = data.build_full_trainset()
    model.fit(trainset)
    
    print("      Training completed!")
    
    # ==========================================================================
    # Step 4: Save model
    # ==========================================================================
    print(f"\n[4/4] Saving model to {model_path}...")
    
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    print("      Model saved successfully!")

    metadata_path = models_dir / "model_metadata.json"
    metadata = {
        "model_version": "1.0.0",
        "model_type": "SVD (Collaborative Filtering)",
        "dataset": "MovieLens 100K",
        "metrics": {
            "rmse": round(float(cv_results['test_rmse'].mean()), 4),
            "mae": round(float(cv_results['test_mae'].mean()), 4),
        },
        "training": {
            "random_state": RANDOM_STATE,
            "n_factors": 100,
            "n_epochs": 20,
            "lr_all": 0.005,
            "reg_all": 0.02,
            "cv_folds": 5,
        },
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2)
        f.write('\n')

    print(f"      Metadata saved to {metadata_path}")
    
    # ==========================================================================
    # Test prediction
    # ==========================================================================
    print("\n" + "=" * 60)
    print("Testing the model...")
    print("=" * 60)
    
    # Test prediction for user 196 and movie 242
    test_user = "196"
    test_movie = "242"
    prediction = model.predict(test_user, test_movie)
    
    print(f"\nSample prediction:")
    print(f"  User ID:           {test_user}")
    print(f"  Movie ID:          {test_movie}")
    print(f"  Predicted Rating:  {prediction.est:.2f}")
    
    print("\n" + "=" * 60)
    print("Training complete! You can now run the API.")
    print("=" * 60)
    print("\nNext steps:")
    print("  1. Start the API: uvicorn app.main:app --reload")
    print("  2. Open docs:     http://localhost:8000/docs")
    print("  3. Test predict:  POST /predict with user_id and movie_id")


if __name__ == "__main__":
    main()
