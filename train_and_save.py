import pickle
import os
from ml_predictor import ValorantMLPredictor

def main():
    print("Initializing Model Persistence Script...")
    predictor = ValorantMLPredictor(data_dir="data")
    
    # 1. Train the model on the full 2.9M symmetric dataset
    # This will invoke the calibrated 5-tier logic with skill-based features
    predictor.train()
    
    # 2. Package the model and critical metadata
    # MODEL_VERSION must be bumped whenever the feature schema changes so app.py
    # can refuse to load an incompatible pickle instead of degrading silently.
    MODEL_VERSION = 3
    FEATURES = ['map_encoded', 'side_encoded', 'team_loadout_value',
                'enemy_loadout_value', 'team_mean_rating']
    model_data = {
        "version": MODEL_VERSION,
        "features": FEATURES,
        "model": predictor.model,
        "loadout_tiers": predictor.loadout_tiers,
        "map_categories": predictor.map_categories,
        "is_trained": True
    }
    
    # 3. Save to disk
    model_path = "vct_model.pkl"
    print(f"Saving calibrated model to {model_path}...")
    with open(model_path, "wb") as f:
        pickle.dump(model_data, f)
    
    file_size = os.path.getsize(model_path) / (1024 * 1024)
    print(f"Success! Model saved ({file_size:.2f} MB).")

if __name__ == "__main__":
    main()
