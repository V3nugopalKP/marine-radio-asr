
import io
import time
import random
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import librosa

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from src.model_loader import load_model, load_baseline_model
from src.radio_simulator import simulate_radio_audio

from fastapi.middleware.cors import CORSMiddleware


# --------------------------------------------------
# APPLICATION CONFIGURATION
# --------------------------------------------------

app = FastAPI(
    title="Radio Speech Recognition API",
    description="Speech recognition under radio noise conditions",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

BASE_DIR = Path(__file__).resolve().parent.parent
NOISE_DIR = BASE_DIR / "data" / "noise" / "audio"

# Model variables
finetuned_processor = None
finetuned_model = None

baseline_processor = None
baseline_model = None

model_ready = False


# --------------------------------------------------
# MODEL INITIALIZATION
# --------------------------------------------------

@app.on_event("startup")
def startup_event():
    global finetuned_processor, finetuned_model
    global baseline_processor, baseline_model, model_ready

    try:
        print("Loading fine-tuned Whisper model...")

        finetuned_processor, finetuned_model = load_model()

        print("Loading baseline Whisper model...")

        baseline_processor, baseline_model = load_baseline_model()

        model_ready = True

        print("Both models loaded successfully.")

    except Exception as e:
        model_ready = False
        print(f"Model loading failed: {e}")


# --------------------------------------------------
# AUDIO UTILITY
# --------------------------------------------------

def read_audio(audio_bytes):
    """Read uploaded audio and convert it to mono 16 kHz."""

    waveform, sample_rate = sf.read(
        io.BytesIO(audio_bytes),
        dtype="float32"
    )

    if waveform.ndim > 1:
        waveform = np.mean(waveform, axis=1)

    if sample_rate != 16000:
        waveform = librosa.resample(
            waveform,
            orig_sr=sample_rate,
            target_sr=16000
        )

    return waveform.astype(np.float32), 16000


# --------------------------------------------------
# GET /health
# --------------------------------------------------

@app.get("/health")
def health():

    return {
        "status": "healthy" if model_ready else "not_ready",
        "ready": model_ready,
        "models": {
            "baseline": (
                "loaded" if baseline_model is not None else "not_loaded"
            ),
            "finetuned": (
                "loaded" if finetuned_model is not None else "not_loaded"
            )
        }
    }


# --------------------------------------------------
# POST /transcribe
# --------------------------------------------------

@app.post("/transcribe")
async def transcribe(
    audio: UploadFile = File(...),
    model: str = Form("finetuned")
):

    if not model_ready:
        raise HTTPException(
            status_code=503,
            detail="Models are not ready"
        )

    if model == "finetuned":
        selected_model = finetuned_model
        selected_processor = finetuned_processor

    elif model == "baseline":
        selected_model = baseline_model
        selected_processor = baseline_processor

    else:
        raise HTTPException(
            status_code=400,
            detail="Model must be baseline or finetuned"
        )

    try:
        audio_bytes = await audio.read()

        if not audio_bytes:
            raise HTTPException(
                status_code=400,
                detail="Uploaded audio is empty"
            )

        waveform, sample_rate = read_audio(audio_bytes)

        inputs = selected_processor(
            waveform,
            sampling_rate=sample_rate,
            return_tensors="pt"
        )

        start_time = time.perf_counter()

        with torch.inference_mode():
            predicted_ids = selected_model.generate(
                inputs.input_features
            )

        processing_time = time.perf_counter() - start_time

        transcript = selected_processor.batch_decode(
            predicted_ids,
            skip_special_tokens=True
        )[0]

        return {
            "transcript": transcript,
            "processing_time_seconds": round(processing_time, 3),
            "model": model
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Transcription failed: {str(e)}"
        )


# --------------------------------------------------
# POST /simulate
# --------------------------------------------------

@app.post("/simulate")
async def simulate(
    audio: UploadFile = File(...),
    snr_db: int = Form(...)
):

    if snr_db not in [0, 10]:
        raise HTTPException(
            status_code=400,
            detail="SNR must be either 0 or 10 dB"
        )

    try:
        audio_bytes = await audio.read()

        if not audio_bytes:
            raise HTTPException(
                status_code=400,
                detail="Uploaded audio is empty"
            )

        waveform, sample_rate = read_audio(audio_bytes)

        # Find available environmental noise files
        noise_files = list(NOISE_DIR.rglob("*.wav"))

        if not noise_files:
            raise HTTPException(
                status_code=500,
                detail=f"No noise WAV files found in {NOISE_DIR}"
            )

        # Select random noise recording
        selected_noise = random.choice(noise_files)

        noise, noise_sr = sf.read(
            str(selected_noise),
            dtype="float32"
        )

        if noise.ndim > 1:
            noise = np.mean(noise, axis=1)

        # Generate noisy radio audio
        noisy_audio, output_sr = simulate_radio_audio(
            waveform,
            sample_rate,
            noise,
            noise_sr,
            snr_db
        )

        # Create temporary WAV file
        with tempfile.NamedTemporaryFile(
            suffix=".wav",
            delete=False
        ) as temp_file:

            output_path = Path(temp_file.name)

        try:
            sf.write(
                str(output_path),
                noisy_audio,
                output_sr,
                subtype="PCM_16"
            )

            return FileResponse(
                path=str(output_path),
                media_type="audio/wav",
                filename="radio_simulated.wav",
                background=BackgroundTask(
                    lambda: output_path.unlink(missing_ok=True)
                )
            )

        except Exception:
            output_path.unlink(missing_ok=True)
            raise

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Radio simulation failed: {str(e)}"
        )
