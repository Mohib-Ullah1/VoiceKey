import pyttsx3
import os
import warnings

warnings.filterwarnings('ignore')

os.makedirs('real_test_audio', exist_ok=True)
engine = pyttsx3.init()
voices = engine.getProperty('voices')

print("Synthesizing clean text-to-speech WAV files offline...")

# Ensure high quality properties
engine.setProperty('rate', 140)
engine.setProperty('volume', 1.0)

if len(voices) > 0:
    engine.setProperty('voice', voices[0].id)

# Speaker 1 Enrollment
engine.save_to_file('This is the official enrollment recording for my biometric identity array.', 'real_test_audio/speaker1_enroll.wav')
engine.runAndWait()

# Speaker 1 Verification (Different text, same voice engine)
engine.save_to_file('Validating my identity using a completely different phrase to test the text independence.', 'real_test_audio/speaker1_verify.wav')
engine.runAndWait()

# Switch voice profile or alter parameters to create an impostor
if len(voices) > 1:
    engine.setProperty('voice', voices[1].id)
else:
    # If no second voice is detected, speed the rate to alter physical formants
    engine.setProperty('rate', 200)

# Impostor Attack
engine.save_to_file('I am an unauthorized user attempting to spoof the biometrics system.', 'real_test_audio/speaker2_impostor.wav')
engine.runAndWait()

print("SUCCESS: 3 standalone .WAV files generated flawlessly inside 'real_test_audio/'!")
