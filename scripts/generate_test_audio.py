import numpy as np
import soundfile as sf
import os
import warnings
warnings.filterwarnings('ignore')

os.makedirs('test_audio', exist_ok=True)
sr = 16000
t = np.linspace(0, 3.0, int(sr * 3.0))

def generate_speaker(f0, f1, f2, phrase_mod):
    # F0 is pitch, F1/F2 are formants
    audio = (
        np.sin(2 * np.pi * f0 * t) * 0.5 + 
        np.sin(2 * np.pi * f1 * t) * 0.3 + 
        np.sin(2 * np.pi * f2 * t) * 0.2
    )
    # Phrase mod represents the words spoken
    envelope = np.abs(np.sin(2 * np.pi * phrase_mod * t))
    audio = audio * envelope
    # Add slight natural breath/noise
    audio += np.random.randn(len(audio)) * 0.05
    # Normalize
    return audio / np.max(np.abs(audio))

print("Generating synthetic test voice files...")

# Speaker 1 (Deep voice: 120Hz fundamental)
# Enroll: "Phrase A" (mod = 2.0)
s1_enroll = generate_speaker(120, 400, 1100, 2.0)
sf.write('test_audio/speaker1_enroll.wav', s1_enroll, sr)

# Verify: "Phrase B" (mod = 3.5), same physical throat (F0, F1, F2), different words
s1_verify = generate_speaker(120, 400, 1100, 3.5)
sf.write('test_audio/speaker1_verify.wav', s1_verify, sr)

# Speaker 2 (Higher pitch voice: 210Hz fundamental, different throat formants)
# Enroll: "Phrase A" (mod = 2.0)
s2_enroll = generate_speaker(210, 600, 1500, 2.0)
sf.write('test_audio/speaker2.wav', s2_enroll, sr)

print("Test audio successfully generated in test_audio/")
