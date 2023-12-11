import librosa
import numpy as np
import scipy.io.wavfile as wav
from core.audio_processor import AudioProcessor

class FeatureExtractor:
    def __init__(self, n_mfcc=20, n_fft=2048, hop_length=512):
        self.n_mfcc = n_mfcc
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.processor = AudioProcessor()

    def extract_mfcc(self, audio):
        """
        Extracts MFCCs with Delta and Delta-Delta coefficients.
        Returns normalized features including CMVN.
        """
        # Extract base MFCCs
        mfccs = librosa.feature.mfcc(y=audio, sr=self.processor.sample_rate, 
                                     n_mfcc=self.n_mfcc, n_fft=self.n_fft, 
                                     hop_length=self.hop_length)
        
        # Add Delta and Delta-Delta
        delta_mfccs = librosa.feature.delta(mfccs)
        delta2_mfccs = librosa.feature.delta(mfccs, order=2)
        
        # Concatenate features
        combined_features = np.concatenate((mfccs, delta_mfccs, delta2_mfccs), axis=0)
        
        # Transpose to (n_frames, n_features)
        combined_features = combined_features.T
        
        # Apply CMVN
        normalized_features = self.processor.apply_cmvn(combined_features)
        
        return normalized_features

    def extract_plp(self, audio):
        """
        Extracts Perceptual Linear Prediction (PLP) features.
        Note: Librosa doesn't have native PLP, using a standard approximation via bark scale.
        """
        # Barker scale power spectrogram
        S = np.abs(librosa.stft(audio, n_fft=self.n_fft, hop_length=self.hop_length))**2
        bark_filter = librosa.filters.mel(sr=self.processor.sample_rate, n_fft=self.n_fft, n_mels=self.n_mfcc, fmin=0, fmax=None, htk=True)
        bark_spec = np.dot(bark_filter, S)
        
        # Equal-loudness pre-emphasis and intensity-loudness compression
        # (Simplified approximation)
        bark_spec = np.log(bark_spec + 1e-10)
        
        # DCT to get cepstral coefficients
        plps = librosa.feature.mfcc(S=bark_spec, sr=self.processor.sample_rate, n_mfcc=self.n_mfcc)
        
        return self.processor.apply_cmvn(plps.T)

if __name__ == "__main__":
    extractor = FeatureExtractor()
    print("FeatureExtractor initialized with MFCC (Delta/Delta-Delta) and PLP capability.")
