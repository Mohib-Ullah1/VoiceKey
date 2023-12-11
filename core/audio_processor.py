import librosa
import numpy as np
import soundfile as sf
import os

# Try to import webrtcvad, fall back to simple energy-based VAD if not available
try:
    import webrtcvad
    HAS_WEBRTCVAD = True
except ImportError:
    HAS_WEBRTCVAD = False

class AudioProcessor:
    def __init__(self, sample_rate=16000):
        self.sample_rate = sample_rate
        self.vad = webrtcvad.Vad(3) if HAS_WEBRTCVAD else None  # Aggressiveness mode 3 (highest)

    def load_audio(self, file_path):
        """Loads audio file and resamples to target sample rate."""
        audio, sr = librosa.load(file_path, sr=self.sample_rate)
        return audio

    def apply_vad(self, audio, frame_duration_ms=30):
        """
        Applies Voice Activity Detection to strip silence.
        frame_duration_ms must be 10, 20, or 30.
        Uses webrtcvad if available, otherwise uses simple energy-based detection.
        """
        n = int(self.sample_rate * frame_duration_ms / 1000)
        frames = [audio[i:i + n] for i in range(0, len(audio), n) if len(audio[i:i + n]) == n]
        
        if not frames:
            return np.array([])
        
        voiced_frames = []
        
        if HAS_WEBRTCVAD:
            # Use webrtcvad for speech detection
            for frame in frames:
                pcm_frame = (frame * 32767).astype(np.int16).tobytes()
                if self.vad.is_speech(pcm_frame, self.sample_rate):
                    voiced_frames.append(frame)
        else:
            # Fallback: Use simple energy-based voice activity detection
            threshold = 0.02 * np.max(np.abs(audio))
            for frame in frames:
                energy = np.sqrt(np.mean(frame ** 2))
                if energy > threshold:
                    voiced_frames.append(frame)
        
        if not voiced_frames:
            return np.array([])
            
        return np.concatenate(voiced_frames)

    def apply_cmvn(self, features):
        """Applies Cepstral Mean and Variance Normalization."""
        mu = np.mean(features, axis=0)
        stdev = np.std(features, axis=0)
        return (features - mu) / (stdev + 1e-10)

    def add_noise(self, audio, noise_level=0.005):
        """Adds synthetic White Gaussian Noise for robustness."""
        noise = np.random.randn(len(audio))
        return audio + noise_level * noise

    def save_processed_audio(self, audio, output_path):
        """Saves processed audio to disk."""
        sf.write(output_path, audio, self.sample_rate)

if __name__ == "__main__":
    # Example usage / sanity check
    processor = AudioProcessor()
    print("AudioProcessor initialized with VAD (mode 3) and CMVN capability.")
