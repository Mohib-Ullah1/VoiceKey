import numpy as np
from sklearn.mixture import GaussianMixture
import pickle
import os
import copy

class SpeakerModel:
    def __init__(self, n_components=128):
        self.n_components = n_components
        self.ubm = None
        self.speaker_models = {}

    def train_ubm(self, features):
        """Trains the Universal Background Model (UBM) using a large feature set."""
        print(f"Training UBM with {len(features)} frames and {self.n_components} components...")
        self.ubm = GaussianMixture(n_components=self.n_components, covariance_type='diag', 
                                   max_iter=100, random_state=42)
        self.ubm.fit(features)
        print("UBM training complete.")

    def adapt_speaker_model(self, speaker_id, features, relevance_factor=16.0):
        """
        Performs exact Maximum A Posteriori (MAP) adaptation of the means 
        from the UBM to create a speaker-specific model.
        """
        if self.ubm is None:
            raise ValueError("UBM must be loaded/trained before speaker adaptation.")

        print(f"Adapting model for speaker: {speaker_id}")
        
        # 1. Compute responsibilities (posterior probabilities) for each frame and component
        resp = self.ubm.predict_proba(features)  # Shape: (n_frames, n_components)
        
        # 2. Compute 0th order statistics (weighting)
        n_k = resp.sum(axis=0) + 1e-10  # Shape: (n_components,)
        
        # 3. Compute 1st order statistics (mean of features per component)
        E_x_k = (resp.T @ features) / n_k[:, np.newaxis]  # Shape: (n_components, n_features)
        
        # 4. Compute adaptation coefficient (alpha)
        alpha_k = n_k / (n_k + relevance_factor)  # Shape: (n_components,)
        
        # 5. Adapt means: interpolation between UBM means and new data means
        new_means = alpha_k[:, np.newaxis] * E_x_k + (1 - alpha_k[:, np.newaxis]) * self.ubm.means_
        
        # 6. Create the adapted GMM by copying the UBM and updating the means
        speaker_gmm = copy.deepcopy(self.ubm)
        speaker_gmm.means_ = new_means
        
        self.speaker_models[speaker_id] = speaker_gmm
        return speaker_gmm

    def save_models(self, path):
        """Saves models to disk. Creates directories if they don't exist."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({
                'ubm': self.ubm,
                'speaker_models': self.speaker_models
            }, f)

    def load_models(self, path):
        """Loads models from disk."""
        if os.path.exists(path):
            try:
                with open(path, 'rb') as f:
                    data = pickle.load(f)
                    self.ubm = data.get('ubm')
                    self.speaker_models = data.get('speaker_models', {})
                return True
            except Exception as e:
                print(f"Error loading models: {e}")
                return False
        return False

if __name__ == "__main__":
    model = SpeakerModel()
    print("SpeakerModel initialized with highly scalable GMM-UBM MAP mean adaptation.")
