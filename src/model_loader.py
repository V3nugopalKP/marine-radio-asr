
from pathlib import Path
import torch
from transformers import WhisperProcessor, WhisperForConditionalGeneration

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Fine-tuned model directory
MODEL_DIR = BASE_DIR / "models" / "fine_tuned" / "whisper_radio_finetuned_final"

# CPU inference
DEVICE = torch.device("cpu")



def load_model():
    """Load the fine-tuned Whisper model, downloading it if missing."""

    HF_MODEL_ID = "V3nug0pal/radio-whisper-tiny-finetuned"

    # Download model if it is not available locally
    if not MODEL_DIR.exists() or not (MODEL_DIR / "model.safetensors").exists():

        from huggingface_hub import snapshot_download

        print("Fine-tuned model not found locally.")
        print("Downloading model from Hugging Face...")

        MODEL_DIR.mkdir(parents=True, exist_ok=True)

        snapshot_download(
            repo_id=HF_MODEL_ID,
            local_dir=str(MODEL_DIR)
        )

    print("Loading fine-tuned Whisper model...")

    processor = WhisperProcessor.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True
    )

    model = WhisperForConditionalGeneration.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True
    )

    model.to(DEVICE)
    model.eval()

    print("Whisper model loaded successfully.")

    return processor, model



def load_baseline_model():
    """Load the original Whisper Tiny English model."""

    model_name = "openai/whisper-tiny.en"

    print("Loading baseline Whisper model...")

    processor = WhisperProcessor.from_pretrained(model_name)

    model = WhisperForConditionalGeneration.from_pretrained(
        model_name
    )

    model.to(DEVICE)
    model.eval()

    print("Baseline model loaded successfully.")

    return processor, model


if __name__ == "__main__":
    processor, model = load_model()
    print("Device:", DEVICE)
    print("Model:", MODEL_DIR)
