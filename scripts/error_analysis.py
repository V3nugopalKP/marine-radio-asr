
from pathlib import Path
import time

import pandas as pd
import numpy as np
import soundfile as sf
import librosa
import torch
import jiwer

from tqdm import tqdm
from transformers import WhisperProcessor, WhisperForConditionalGeneration

# --------------------------------------------------
# 1. Project paths and configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MANIFEST_PATH = BASE_DIR / "data" / "test" / "test_manifest.csv"
MODEL_DIR = BASE_DIR / "models" / "fine_tuned" / "whisper_radio_finetuned_final"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_RATE = 16000
DEVICE = "cpu"

torch.set_num_threads(4)

# --------------------------------------------------
# 2. Load test dataset
# --------------------------------------------------

df = pd.read_csv(MANIFEST_PATH)

print("Total test recordings:", len(df))
print("\nCondition distribution:")
print(df["condition"].value_counts())

# --------------------------------------------------
# 3. Load fine-tuned Whisper model
# --------------------------------------------------

print("\nLoading fine-tuned Whisper model...")

processor = WhisperProcessor.from_pretrained(str(MODEL_DIR))
model = WhisperForConditionalGeneration.from_pretrained(str(MODEL_DIR))

model.to(DEVICE)
model.eval()

print("Model loaded successfully.")

# --------------------------------------------------
# 4. Helper functions
# --------------------------------------------------

def normalize_text(text):
    return jiwer.process_words(
        text.lower(),
        text.lower()
    ).reference if False else " ".join(
        "".join(c if c.isalnum() else " " for c in text.lower()).split()
    )


def get_error_details(reference, prediction):

    result = jiwer.process_words(reference, prediction)

    ref_words = reference.split()
    hyp_words = prediction.split()

    details = []
    error_types = set()

    for chunk in result.alignments[0]:

        if chunk.type == "equal":
            continue

        ref_part = " ".join(
            ref_words[chunk.ref_start:chunk.ref_end]
        )

        hyp_part = " ".join(
            hyp_words[chunk.hyp_start:chunk.hyp_end]
        )

        if chunk.type == "substitute":
            category = "Word substitution"
            description = f"Expected '{ref_part}', predicted '{hyp_part}'"

        elif chunk.type == "delete":
            category = "Word deletion"
            description = f"Missing word(s): '{ref_part}'"

        elif chunk.type == "insert":
            category = "Word insertion"
            description = f"Extra word(s): '{hyp_part}'"

        else:
            continue

        error_types.add(category)
        details.append(description)

    if len(error_types) == 1:
        main_category = next(iter(error_types))
    else:
        main_category = "Mixed errors"

    return main_category, "; ".join(details), result.wer


# --------------------------------------------------
# 5. Run fine-tuned model on test recordings
# --------------------------------------------------

error_records = []

total_start = time.perf_counter()

for _, row in tqdm(df.iterrows(), total=len(df), desc="Transcribing"):

    audio_path = BASE_DIR / "data" / "test" / row["audio_path"]

    try:
        audio, sr = sf.read(audio_path, dtype="float32")

        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        if sr != SAMPLE_RATE:
            audio = librosa.resample(
                audio,
                orig_sr=sr,
                target_sr=SAMPLE_RATE
            )

        inputs = processor(
            audio,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt"
        )

        with torch.inference_mode():
            predicted_ids = model.generate(inputs.input_features)

        prediction = processor.batch_decode(
            predicted_ids,
            skip_special_tokens=True
        )[0]

        reference = str(row["transcript"])

        reference_clean = normalize_text(reference)
        prediction_clean = normalize_text(prediction)

        if reference_clean == prediction_clean:
            continue

        category, details, sample_wer = get_error_details(
            reference_clean,
            prediction_clean
        )

        error_records.append({
            "audio_id": row["audio_id"],
            "speaker_id": row["speaker_id"],
            "condition": row["condition"],
            "reference": reference_clean,
            "prediction": prediction_clean,
            "error_category": category,
            "error_details": details,
            "sample_wer": sample_wer
        })

    except Exception as e:
        print(f"\nError processing {row['audio_id']}: {e}")


total_time = time.perf_counter() - total_start

# --------------------------------------------------
# 6. Save all transcription errors
# --------------------------------------------------

errors_df = pd.DataFrame(error_records)

all_errors_path = RESULTS_DIR / "all_transcription_errors.csv"
errors_df.to_csv(all_errors_path, index=False)

print("\nTotal test recordings:", len(df))
print("Recordings containing errors:", len(errors_df))
print("Total processing time:", round(total_time, 2), "seconds")

# --------------------------------------------------
# 7. Select 15 examples across conditions
# --------------------------------------------------

selected_parts = []

for condition in ["clean", "10dB", "0dB"]:

    condition_errors = errors_df[
        errors_df["condition"].astype(str).str.lower() == condition.lower()
    ]

    selected_parts.append(condition_errors.head(5))

selected_15 = pd.concat(selected_parts, ignore_index=True)

# If a condition has fewer than five errors, fill remaining
# places from other error examples.
if len(selected_15) < 15:
    remaining = errors_df[
        ~errors_df["audio_id"].isin(selected_15["audio_id"])
    ]
    selected_15 = pd.concat(
        [selected_15, remaining.head(15 - len(selected_15))],
        ignore_index=True
    )

selected_15 = selected_15.head(15)

selected_path = RESULTS_DIR / "selected_15_errors.csv"
selected_15.to_csv(selected_path, index=False)

# --------------------------------------------------
# 8. Display summary
# --------------------------------------------------

print("\nERROR CATEGORY SUMMARY")
print(errors_df["error_category"].value_counts())

print("\nSELECTED 15 ERRORS")
print(
    selected_15[
        [
            "audio_id",
            "condition",
            "reference",
            "prediction",
            "error_category",
            "error_details"
        ]
    ].to_string(index=False)
)

print("\nSaved files:")
print(all_errors_path)
print(selected_path)
