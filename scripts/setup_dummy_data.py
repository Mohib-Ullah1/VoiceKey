import numpy as np
import soundfile as sf
import os
import warnings

warnings.filterwarnings('ignore')
os.makedirs('data/train_ubm', exist_ok=True)
sr = 16000
duration = 3.0
t = np.linspace(0, duration, int(sr * duration))

# Create synthetic human-like formants
base_audio = (
    np.sin(2 * np.pi * 150 * t) * 0.5 + 
    np.sin(2 * np.pi * 500 * t) * 0.3 + 
    np.sin(2 * np.pi * 1200 * t) * 0.2 +
    np.sin(2 * np.pi * 2500 * t) * 0.1
)
envelope = np.abs(np.sin(2 * np.pi * 2 * t))  # syllable-like bursts
base_audio = base_audio * envelope

print("Generating synthetic variance data for UBM training (bypassing download)...")
for i in range(30):
    noise = np.random.randn(len(base_audio)) * 0.05
    modulation = np.sin(2 * np.pi * (10 + i) * t) * 0.1
    speaker_audio = (base_audio * (1 + modulation)) + noise
    
    # Optional fallback for VAD trickery: ensure peaks are high enough
    speaker_audio = speaker_audio / np.max(np.abs(speaker_audio))
    sf.write(f'data/train_ubm/sample_{i}.wav', speaker_audio, sr)

print("Dummy dataset generated successfully in data/train_ubm/.")
