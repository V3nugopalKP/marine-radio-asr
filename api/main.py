
import time
import io
import soundfile as sf
import numpy as np

from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse

import random
from pathlib import Path
from fastapi.responses import FileResponse
import tempfile

from src.radio_simulator import simulate_radio_audio

from src.model_loader import load_model

app = FastAPI(
    title="Radio Speech Recognition API",
    description="Speech recognition under radio noise conditions",
    version="1.0.0"
)

# Load fine-tuned model once when API starts
processor = None
finetuned_model = None
model_ready = False


@app.on_event("startup")
def startup_event():
    global processor, finetuned_model, model_ready

    try:
        processor, finetuned_model = load_model()
        model_ready = True
        print("API model initialization complete.")

    except Exception as e:
        model_ready = False
        print(f"Model loading failed: {e}")


@app.get("/health")
def health():
    return {
        "status": "healthy" if model_ready else "not_ready",
        "ready": model_ready,
        "models": {
            "finetuned": "loaded" if finetuned_model else "not_loaded",
            "baseline": "not_configured"
        }
    }


@app.post("/transcribe")
async def transcribe(
    audio: UploadFile = File(...),
    model: str = Form("finetuned")
):
    if not model_ready:
        raise HTTPException(
            status_code=503,
            detail="Model is not ready"
        )

    if model != "finetuned":
        raise HTTPException(
            status_code=400,
            detail="Only finetuned model is currently available"
        )

    try:
        audio_bytes = await audio.read()

        waveform, sample_rate = sf.read(
            io.BytesIO(audio_bytes)
        )

        # Convert stereo to mono
        if waveform.ndim > 1:
            waveform = np.mean(waveform, axis=1)

        # Resample to 16 kHz if necessary
        if sample_rate != 16000:
            import librosa
            waveform = librosa.resample(
                waveform.astype(np.float32),
                orig_sr=sample_rate,
                target_sr=16000
            )

        waveform = waveform.astype(np.float32)

        inputs = processor(
            waveform,
            sampling_rate=16000,
            return_tensors="pt"
        )

        start_time = time.perf_counter()

        import torch
        with torch.inference_mode():
            predicted_ids = finetuned_model.generate(
                inputs.input_features
            )

        processing_time = time.perf_counter() - start_time

        transcript = processor.batch_decode(
            predicted_ids,
            skip_special_tokens=True
        )[0]

        return {
            "transcript": transcript,
            "processing_time_seconds": round(processing_time, 3),
            "model": model
        }

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Audio processing failed: {str(e)}"
        )

BASE_DIR = Path(__file__).resolve().parent.parent
NOISE_DIR = BASE_DIR / "data" / "noise" / "audio"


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
        # Read uploaded speech
        audio_bytes = await audio.read()
        waveform, sample_rate = sf.read(io.BytesIO(audio_bytes))

        if waveform.ndim > 1:
            waveform = np.mean(waveform, axis=1)

        # Select a random environmental noise file
        noise_files = list(NOISE_DIR.rglob("*.wav"))

        if not noise_files:
            raise HTTPException(
                status_code=500,
                detail="No environmental noise WAV files found"
            )

        selected_noise = random.choice(noise_files)

        noise, noise_sr = sf.read(str(selected_noise))

        if noise.ndim > 1:
            noise = np.mean(noise, axis=1)

        # Generate radio-style audio
        noisy_audio, output_sr = simulate_radio_audio(
            waveform,
            sample_rate,
            noise,
            noise_sr,
            snr_db
        )

        # Save temporary WAV output
        with tempfile.NamedTemporaryFile(
            suffix=".wav",
            delete=False
        ) as temp_file:

            output_path = temp_file.name

        sf.write(output_path, noisy_audio, output_sr)

        return FileResponse(
            output_path,
            media_type="audio/wav",
            filename="radio_simulated.wav",
            background=None
        )

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Simulation failed: {str(e)}"
        )
