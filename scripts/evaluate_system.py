import os
import sys
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.audio_processor import AudioProcessor
from core.feature_extractor import FeatureExtractor
from core.models import SpeakerModel
from core.evaluator import Evaluator

def extract_features_from_file(file_path):
    processor = AudioProcessor()
    extractor = FeatureExtractor()
    try:
        audio = processor.load_audio(file_path)
        voiced_audio = processor.apply_vad(audio)
        if len(voiced_audio) == 0:
            return None
        return extractor.extract_mfcc(voiced_audio)
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

def main():
    model_path = "data/models/speaker_system.pkl"
    eval_dir = "data/eval"
    enroll_dir = os.path.join(eval_dir, "enroll")
    test_dir = os.path.join(eval_dir, "test")
    
    os.makedirs(enroll_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)
    
    system = SpeakerModel()
    if not system.load_models(model_path):
        print(f"Model not found at {model_path}. Please run train_ubm.py first.")
        return
        
    if system.ubm is None:
        print("UBM is not trained inside the loaded model.")
        return

    # To evaluate, we need some speakers. We will enroll them on the fly
    # from the `enroll` dir into an ephemeral system model.
    enroll_files = [f for f in os.listdir(enroll_dir) if f.endswith('.wav')]
    if not enroll_files:
        print(f"Please place .wav files in {enroll_dir} (filename = speaker_id.wav) to run evaluation.")
        return
        
    print("Enrolling speakers for evaluation...")
    enrolled_speakers = []
    for f in enroll_files:
        speaker_id = os.path.splitext(f)[0]
        feats = extract_features_from_file(os.path.join(enroll_dir, f))
        if feats is not None:
            system.adapt_speaker_model(speaker_id, feats)
            enrolled_speakers.append(speaker_id)
            print(f" -> Enrolled {speaker_id}")
            
    # Now evaluate on test dir
    test_files = [f for f in os.listdir(test_dir) if f.endswith('.wav')]
    if not test_files:
        print(f"Please place test .wav files in {test_dir} (format: speakerId_utteranceId.wav)")
        return
        
    y_true = []
    y_scores = []
    
    print("Scoring test utterances...")
    for f in test_files:
        # Assume file starts with true speaker id, e.g., "john_01.wav"
        true_speaker = next((s for s in enrolled_speakers if f.startswith(s)), None)
        
        feats = extract_features_from_file(os.path.join(test_dir, f))
        if feats is None:
            continue
            
        ubm_score = system.ubm.score(feats)
        for target_speaker in enrolled_speakers:
            target_gmm = system.speaker_models[target_speaker]
            speaker_score = target_gmm.score(feats)
            llr = speaker_score - ubm_score
            
            y_scores.append(llr)
            y_true.append(1 if target_speaker == true_speaker else 0)
            
    if not y_scores:
        print("No valid scores computed. Check audio files.")
        return
        
    print("Computing metrics...")
    eer, threshold = Evaluator.calculate_eer(y_true, y_scores)
    min_dcf = Evaluator.calculate_min_dcf(y_true, y_scores)
    
    print("-" * 30)
    print(f"Evaluation Results:")
    print(f"Equal Error Rate (EER): {eer*100:.2f}%")
    print(f"MinDCF: {min_dcf:.4f}")
    print(f"Optimal Threshold (EER point): {threshold:.4f}")
    print("-" * 30)
    
    det_plot_path = os.path.join(eval_dir, "det_curve.png")
    Evaluator.plot_det_curve(y_true, y_scores, det_plot_path)
    print(f"DET Curve saved to {det_plot_path}")

if __name__ == "__main__":
    main()
