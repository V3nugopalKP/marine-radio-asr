
import time
import io
import soundfile as sf
import numpy as np

from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse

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
