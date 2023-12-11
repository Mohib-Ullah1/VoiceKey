import urllib.request
import os
import soundfile as sf
import warnings
import certifi
import ssl

warnings.filterwarnings('ignore')

os.makedirs('real_test_audio', exist_ok=True)

print("Downloading authentic human speech files...")
# Using 8kHz Harvard sentences from a reliable DSP database
male_url = "https://www.signalogic.com/melp/Eng/m1_am_s.wav"
female_url = "https://www.signalogic.com/melp/Eng/f1_am_s.wav"

# Create unverified context if SSL fails on some machines
context = ssl.create_default_context(cafile=certifi.where())

try:
    req1 = urllib.request.Request(male_url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req1, context=context) as response, open('temp_m.wav', 'wb') as out_file:
        out_file.write(response.read())
        
    req2 = urllib.request.Request(female_url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req2, context=context) as response, open('temp_f.wav', 'wb') as out_file:
        out_file.write(response.read())

    # Split the male audio into two separate phrases for Enrollment and Verification
    m_audio, sr = sf.read('temp_m.wav')
    midpoint = len(m_audio) // 2
    
    # We save these directly into the new folder
    sf.write('real_test_audio/male_enroll.wav', m_audio[:midpoint], sr)
    sf.write('real_test_audio/male_verify.wav', m_audio[midpoint:], sr)
    
    # Female audio acts as the impostor
    f_audio, sr_f = sf.read('temp_f.wav')
    sf.write('real_test_audio/female_impostor.wav', f_audio, sr_f)
    
    # Cleanup temps
    os.remove('temp_m.wav')
    os.remove('temp_f.wav')
    print("SUCCESS: Downloaded and prepared real audio files in the 'real_test_audio' folder!")
    
except Exception as e:
    print(f"FAILED: {e}")
