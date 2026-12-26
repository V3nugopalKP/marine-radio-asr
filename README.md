# Radio-Style Speech Recognition in Sea Noise

## 1. Project Overview

This project implements a radio-style speech recognition system that evaluates speech recognition performance under environmental noise conditions.

It simulates radio communication by applying a 300–3400 Hz bandpass filter and mixing environmental noise at different Signal-to-Noise Ratios (SNR).

The system compares two speech recognition models:

- **Baseline Model:** OpenAI Whisper Tiny English (`openai/whisper-tiny.en`)
- **Fine-tuned Model:** Whisper Tiny fine-tuned using noisy speech data.

Users can upload audio, generate radio-style noisy audio, listen to the simulated audio, and compare the transcription results from both models.

## 2. Features

- Audio upload (maximum 30 seconds).
- Clean, 10 dB and 0 dB radio conditions.
- Environmental noise simulation using wind, rain, sea waves and engine sounds.
- Comparison of baseline and fine-tuned Whisper models.
- Transcription results for original and noisy audio.
- Model inference time measurement.
- FastAPI backend.
- Nginx API gateway.
- Docker Compose deployment.

## 3. Project Structure

```text
radio-speech-recognition/
│
├── api/
│   └── main.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── noise/
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   ├── script.js
│   └── nginx.conf
│
├── models/
│   └── fine_tuned/
│
├── scripts/
│   └── download_noise.py
│
├── src/
│   ├── model_loader.py
│   └── radio_simulator.py
│
├── results/
├── tests/
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## 4. Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- OpenAI Whisper
- Librosa
- NumPy and SciPy
- FastAPI
- HTML, CSS and JavaScript
- Nginx
- Docker and Docker Compose

## 5. Run the Application

### Prerequisites

- Git
- Docker Desktop
- Internet connection for downloading models and environmental noise clips.

### Option A: Run Using Docker (Recommended)

The reviewer can start the complete application using Docker Compose.

**Step 1: Clone the repository**

```bash
git clone https://github.com/V3nugopalKP/marine-radio-asr.git
cd radio-speech-recognition
```

**Step 2: Start the application**

```bash
docker compose up --build
```

Docker Compose automatically:

1. Builds the application image.
2. Downloads the required ESC-50 environmental noise clips if they are missing.
3. Downloads the baseline Whisper model if it is not cached.
4. Downloads the fine-tuned Whisper model if it is not available locally.
5. Starts the FastAPI backend after the noise downloader completes.
6. Starts the Nginx frontend and API gateway.

The first startup may take several minutes depending on internet speed and model download time.

**Step 3: Open the application**

Frontend:

http://localhost:5500

API health:

http://localhost:5500/api/health

API documentation:

http://localhost:5500/api/docs

**Step 4: Stop the application**

```bash
docker compose down
```

### Option B: Run Locally Without Docker

**Step 1: Clone the repository**

```bash
git clone https://github.com/V3nugopalKP/marine-radio-asr.git
cd radio-speech-recognition
```

**Step 2: Create and activate a virtual environment**

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\activate
```

**Step 3: Install dependencies**

Install CPU-compatible PyTorch:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
```

Install the remaining dependencies:

```bash
pip install -r requirements.txt
```

**Step 4: Download environmental noise**

```bash
python scripts/download_noise.py
```

The script downloads only the required ESC-50 categories and skips clips that already exist.

**Step 5: Download or place the fine-tuned model**

The fine-tuned model must be available at:

```text
models/fine_tuned/whisper_radio_finetuned_final/
```

The model loader should automatically download it from the configured model repository when it is missing.

**Step 6: Start the backend**

```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```

**Step 7: Start the frontend**

Open another terminal:

```bash
python -m http.server 5500 --directory frontend
```

For local execution, configure `frontend/script.js`:

```javascript
const API_URL = "http://127.0.0.1:8000";
```

Open:

http://127.0.0.1:5500

## 6. API Documentation

The application exposes the following three required endpoints.

### 6.1 POST `/transcribe`

Accepts an audio file and the model to use. Returns the recognized text and processing time in seconds.

**Parameters:**

| Parameter | Description |
|---|---|
| `audio` | Uploaded audio file |
| `model` | `baseline` or `finetuned` |

**Example response:**

```json
{
  "transcript": "Hello, how are you?",
  "processing_time_seconds": 2.45,
  "model": "finetuned"
}
```

### 6.2 POST `/simulate`

Accepts an audio file and a noise level. Returns the generated radio-style audio.

**Parameters:**

| Parameter | Description |
|---|---|
| `audio` | Uploaded audio file |
| `snr_db` | Noise level: 0 or 10 dB |

**Response:** WAV audio file (`audio/wav`).

### 6.3 GET `/health`

Returns model versions and whether the service is ready.

**Example response:**

```json
{
  "status": "healthy",
  "ready": true,
  "models": {
    "baseline": "loaded",
    "finetuned": "loaded"
  }
}
```

### API URLs

| Endpoint | Local | Docker |
|---|---|---|
| Transcribe | `http://127.0.0.1:8000/transcribe` | `http://localhost:5500/api/transcribe` |
| Simulate | `http://127.0.0.1:8000/simulate` | `http://localhost:5500/api/simulate` |
| Health | `http://127.0.0.1:8000/health` | `http://localhost:5500/api/health` |

The Docker URLs use the Nginx gateway. The `/api/` prefix is removed by Nginx before forwarding requests to FastAPI.

## 7. How to Use the Application

1. Open the application in a browser.
2. Upload an audio file of up to 30 seconds.
3. Select the desired radio condition: Clean, 10 dB or 0 dB.
4. Generate radio-style audio.
5. Listen to the original and simulated audio.
6. Click **Process Audio**.
7. Compare the baseline and fine-tuned model transcripts.
8. Review the inference times displayed for both models.

## 8. Experimental Results

### 8.1 Word Error Rate (WER)

The following table compares recognition performance under different audio conditions.

| Model | Clean WER | 10 dB WER | 0 dB WER |
|---|---:|---:|---:|
| Baseline Whisper Tiny | 7.40% | 17.32% | 56.33% |
| Fine-tuned Whisper Tiny | 6.51% | 15.22% | 51.83% |

Fine-tuning improved recognition performance across all three conditions.

### 8.2 Hardware Configuration

| Parameter | Specification |
|---|---|
| Computer | Windows laptop |
| CPU | 11th Gen Intel Core i5-1135G7 @ 2.40 GHz |
| RAM | 7.73 GB (approximately 8 GB) |
| Inference device | CPU |
| Test samples | 361 per condition |

### 8.3 CPU Inference Benchmark

Inference time was measured locally using CPU execution. The time per second of audio represents the Real-Time Factor (RTF).

| Model | Condition | Samples | Average inference time (sec/sample) | Time per second of audio (RTF) |
|---|---|---:|---:|---:|
| Baseline | Clean | 361 | 0.9092 | 0.1126 |
| Baseline | 10 dB | 361 | 1.4376 | 0.1780 |
| Baseline | 0 dB | 361 | 1.3045 | 0.1615 |
| Fine-tuned | Clean | 361 | 1.0382 | 0.1285 |
| Fine-tuned | 10 dB | 361 | 1.0713 | 0.1326 |
| Fine-tuned | 0 dB | 361 | 1.1539 | 0.1428 |

**Observations:**

- Both models achieved RTF values below 1, indicating faster-than-real-time model generation.
- The fine-tuned model achieved lower RTF under 10 dB and 0 dB noise conditions.
- The baseline model was slightly faster under clean conditions.
- Fine-tuning improved WER across all three audio conditions.

Complete benchmark results are available in `results/cpu_benchmark.csv`.



## 9. Dataset and Licensing

**LibriSpeech dev-clean**

Used as the speech dataset for training, validation and evaluation.

**ESC-50**

Used as the environmental noise dataset. The selected categories are:

- Wind
- Rain
- Sea waves
- Engine

The download script retrieves only the required audio clips.

ESC-50 is licensed for non-commercial use. Its audio clips are not committed to this repository and are downloaded separately during setup.

Full datasets, generated noisy datasets and model weights are excluded from GitHub.

## 10. Troubleshooting

**Check running containers:**

```bash
docker compose ps
```

**View application logs:**

```bash
docker compose logs -f
```

**Check API readiness:**

http://localhost:5500/api/health

**Rebuild containers:**

```bash
docker compose up --build
```

If model downloads are still in progress, wait until both models are loaded before testing transcription.

## 11. Limitations

- Recognition performance decreases under severe environmental noise.
- CPU inference can be slower than GPU inference.
- Fine-tuning is based on a limited speech dataset.
- Recognition performance can vary depending on the selected noise source and SNR.

## 12. Future Improvements

- Improve recognition under severe noise conditions.
- Optimize CPU inference latency.
- Implement chunk-based transcription for longer recordings.
- Improve hallucination detection for silence and pure noise.
- Explore adaptation to radio-specific vocabulary and callsigns.

