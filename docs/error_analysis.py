
import torch
import pandas as pd
import soundfile as sf
import numpy as np
import re

from pathlib import Path
from jiwer import process_words
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from tqdm import tqdm

# ==========================================
# 1. Paths and configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

TEST_DIR = BASE_DIR / "data" / "test"
MANIFEST = TEST_DIR / "test_manifest.csv"

MODEL_DIR = (
    BASE_DIR / "models" / "fine_tuned" /
    "whisper_radio_finetuned_final"
)

OUTPUT_DIR = BASE_DIR / "results"
OUTPUT_DIR.mkdir(exist_ok=True)

torch.set_num_threads(4)
DEVICE = "cpu"

# ==========================================
# 2. Load model
# ==========================================

print("Loading fine-tuned Whisper model...")

processor = WhisperProcessor.from_pretrained(
    str(MODEL_DIR),
    local_files_only=True
)

model = WhisperForConditionalGeneration.from_pretrained(
    str(MODEL_DIR),
    local_files_only=True
).to(DEVICE)

model.eval()

# ==========================================
# 3. Load test dataset
# ==========================================

df = pd.read_csv(MANIFEST)

predictions = []

# ==========================================
# 4. Generate predictions
# ==========================================

for _, row in tqdm(df.iterrows(), total=len(df)):

    audio_path = TEST_DIR / row["audio_path"]

    audio, sr = sf.read(audio_path, dtype="float32")

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    inputs = processor(
        audio,
        sampling_rate=sr,
        return_tensors="pt"
    )

    with torch.inference_mode():
        predicted_ids = model.generate(
            inputs.input_features
        )

    predicted_text = processor.batch_decode(
        predicted_ids,
        skip_special_tokens=True
    )[0]

    predictions.append({
        "audio_id": row["audio_id"],
        "condition": row["condition"],
        "reference": row["transcript"],
        "prediction": predicted_text,
        "speaker_id": row["speaker_id"]
    })

# ==========================================
# 5. Normalize text
# ==========================================

def normalize(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return " ".join(text.split())


# ==========================================
# 6. Classify word errors
# ==========================================

def classify_error(reference, prediction):

    ref = normalize(reference)
    hyp = normalize(prediction)

    result = process_words(ref, hyp)

    substitutions = result.substitutions
    deletions = result.deletions
    insertions = result.insertions

    categories = []

    if substitutions:
        categories.append("Word Substitution")

    if deletions:
        categories.append("Word Deletion")

    if insertions:
        categories.append("Word Insertion")

    if not categories:
        return "No error"

    return ", ".join(categories)


# ==========================================
# 7. Select 15 incorrect examples
# ==========================================

error_df = pd.DataFrame(predictions)

error_df["normalized_reference"] = (
    error_df["reference"].apply(normalize)
)

error_df["normalized_prediction"] = (
    error_df["prediction"].apply(normalize)
)

error_df = error_df[
    error_df["normalized_reference"] !=
    error_df["normalized_prediction"]
].copy()

error_df["error_category"] = error_df.apply(
    lambda row: classify_error(
        row["reference"],
        row["prediction"]
    ),
    axis=1
)

# Prefer examples across all conditions
selected_errors = (
    error_df.groupby("condition", group_keys=False)
    .head(5)
    .head(15)
)

# Save all predictions and selected errors
error_df.to_csv(
    OUTPUT_DIR / "all_transcription_errors.csv",
    index=False
)

selected_errors.to_csv(
    OUTPUT_DIR / "selected_15_errors.csv",
    index=False
)

print("\nTotal incorrect samples:", len(error_df))
print("\nSelected 15 errors:")
print(
    selected_errors[
        ["condition", "reference", "prediction", "error_category"]
    ].to_string(index=False)
)

print("\nSaved to results/selected_15_errors.csv")
