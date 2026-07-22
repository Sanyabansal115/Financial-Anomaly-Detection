import joblib
import json
from pathlib import Path

class ModelLoader:
    def __init__(self):
        # Get the project root directory (parent of parent of this file)
        base_dir = Path(__file__).parent.parent.parent
        model_path = base_dir / "model" / "isolation_forest.pkl"
        features_path = base_dir / "model" / "feature_columns.json"
        
        # Load model
        self.model = joblib.load(str(model_path))
        
        # Load feature columns
        with open(str(features_path), 'r') as f:
            self.feature_columns = json.load(f)

    def predict(self, data):
        prediction = self.model.predict(data)
        scores = -self.model.score_samples(data)
        return prediction, scores

model_loader = ModelLoader()
