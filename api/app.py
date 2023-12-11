from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
import shutil
import os
import uuid
from core.audio_processor import AudioProcessor
from core.feature_extractor import FeatureExtractor
from core.models import SpeakerModel

# Using startup event for maximum compatibility
app = FastAPI(title="Enterprise Speaker Biometrics API", version="1.0.0")

app.mount("/static", StaticFiles(directory="frontend"), name="static")

# Directories
RAW_DATA_DIR = "data/raw"
MODEL_PATH = "data/models/speaker_system.pkl"

# Initialize components
audio_processor = AudioProcessor()
feature_extractor = FeatureExtractor()
speaker_model = SpeakerModel()

@app.on_event("startup")
async def startup_event():
    """Ensure essential directories exist and attempt to load the pre-trained UBM."""
    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    
    if os.path.exists(MODEL_PATH):
        if speaker_model.load_models(MODEL_PATH):
            print(f"Loaded Speaker Model system from {MODEL_PATH}")
        else:
            print("Failed to load Speaker Model system.")
    else:
        print(f"WARNING: No active mathematical foundation found at {MODEL_PATH}.")
        print("You MUST execute `python scripts/train_ubm.py` natively before enrolling/verifying users via the API.")

@app.get("/", response_class=HTMLResponse)
async def root():
    """Root endpoint - Serves Premium UI"""
    with open("frontend/index.html", "r") as f:
        return f.read()

@app.post("/enroll/{speaker_id}")
async def enroll_speaker(speaker_id: str, file: UploadFile = File(...)):
    """
    Enrolls a new speaker by processing their audio and smoothly adapting the pre-trained UBM.
    """
    # Defensive check: Core architecture must be loaded
    if speaker_model.ubm is None:
        raise HTTPException(
            status_code=500, 
            detail="System UBM is uninitialized. The background acoustic model must be pre-trained offline before system goes live."
        )

    temp_path = os.path.join(RAW_DATA_DIR, f"temp_enroll_{uuid.uuid4()}.wav")
    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # 1. Load and Preprocess
        audio = audio_processor.load_audio(temp_path)
        voiced_audio = audio_processor.apply_vad(audio)
        
        if len(voiced_audio) == 0:
            raise HTTPException(status_code=400, detail="No active speech detected in audio file payload.")
        
        # 2. Extract Features
        features = feature_extractor.extract_mfcc(voiced_audio)
        
        # 3. Exact Multi-Order MAP Adaptation
        speaker_model.adapt_speaker_model(speaker_id, features)
        
        # 4. Serialize
        speaker_model.save_models(MODEL_PATH)
        
        return {"status": "success", "message": f"Speaker ID '{speaker_id}' securely enrolled via MAP adaptation pipeline."}
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal enrollment exception: {str(e)}")
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

@app.post("/verify/{speaker_id}")
async def verify_speaker(speaker_id: str, file: UploadFile = File(...)):
    """
    Verifies an identity claim against their enrolled profile using real Log-Likelihood Ratio math.
    """
    if speaker_model.ubm is None:
        raise HTTPException(status_code=500, detail="System architecture uninitialized (UBM missing). Cannot verify.")
        
    if speaker_id not in speaker_model.speaker_models:
        raise HTTPException(status_code=404, detail=f"Identity profile '{speaker_id}' does not exist in registry.")
    
    temp_path = os.path.join(RAW_DATA_DIR, f"temp_verify_{uuid.uuid4()}.wav")
    try:
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # 1. Process and Extract
        audio = audio_processor.load_audio(temp_path)
        voiced_audio = audio_processor.apply_vad(audio)
        
        if len(voiced_audio) == 0:
            raise HTTPException(status_code=400, detail="No speech payload detected to process for verification.")
            
        features = feature_extractor.extract_mfcc(voiced_audio)
        
        # 2. Score using true Log-Likelihood Ratio differences 
        speaker_gmm = speaker_model.speaker_models[speaker_id]
        ubm = speaker_model.ubm
        
        # .score() returns average log-likelihoods per frame, which is theoretically optimal
        speaker_score = speaker_gmm.score(features)
        ubm_score = ubm.score(features)
        
        log_likelihood_ratio = speaker_score - ubm_score
        
        # 3. Decision Boundary
        # 0.0 is the foundational theoretical threshold, usually requires tuning
        verified = log_likelihood_ratio > 0.0  
        
        return {
            "speaker_id": speaker_id,
            "verified": bool(verified),
            "log_likelihood_ratio": round(float(log_likelihood_ratio), 4),
            "identity_score": round(float(speaker_score), 4),
            "background_score": round(float(ubm_score), 4)
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal verification anomaly: {str(e)}")
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

@app.get("/health")
async def health_check():
    """System health snapshot and memory readiness flag"""
    return {
        "status": "operational", 
        "ubm_active": speaker_model.ubm is not None,
        "enrolled_profiles": len(speaker_model.speaker_models)
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
