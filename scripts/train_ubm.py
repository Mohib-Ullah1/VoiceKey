import os
import sys
import numpy as np

# Add project root to sys.path to resolve 'core' module
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.audio_processor import AudioProcessor
from core.feature_extractor import FeatureExtractor
from core.models import SpeakerModel

def main():
    train_dir = "data/train_ubm"
    model_path = "data/models/speaker_system.pkl"
    n_components = 128
    
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    
    audio_files = [os.path.join(train_dir, f) for f in os.listdir(train_dir) if f.endswith('.wav')]
    
    if not audio_files:
        print(f"No .wav files found in {train_dir}." )
        print("Please add varied multi-speaker audio data to train the UBM.")
        return
        
    processor = AudioProcessor()
    extractor = FeatureExtractor()
    
    all_features = []
    
    print(f"Found {len(audio_files)} audio files. Extracting features...")
    for idx, f in enumerate(audio_files):
        print(f"Processing ({idx+1}/{len(audio_files)}): {os.path.basename(f)}")
        try:
            audio = processor.load_audio(f)
            voiced_audio = processor.apply_vad(audio)
            if len(voiced_audio) > 0:
                features = extractor.extract_mfcc(voiced_audio)
                all_features.append(features)
            else:
                print(f" -> No voice detected in {f}. Skipping.")
        except Exception as e:
            print(f" -> Error processing {f}: {e}")
            
    if not all_features:
        print("No valid features extracted from any file. Aborting.")
        return
        
    # Stack all features
    X = np.concatenate(all_features, axis=0)
    print(f"Total extracted feature frames: {X.shape[0]}")
    
    print("Initializing SpeakerModel and training UBM...")
    system = SpeakerModel(n_components=n_components)
    
    if os.path.exists(model_path):
        print("Existing model found. Loading to preserve existing speaker enrollments...")
        system.load_models(model_path)
        
    system.train_ubm(X)
    
    print(f"Saving system to {model_path}...")
    system.save_models(model_path)
    print("UBM successfully trained and saved!")

if __name__ == "__main__":
    main()
