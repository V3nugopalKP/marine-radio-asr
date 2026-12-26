
import os
import time
from pathlib import Path

import pandas as pd
import soundfile as sf
import torch
from tqdm import tqdm
from transformers import WhisperProcessor, WhisperForConditionalGeneration

# ==========================================
# 1. Configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

TEST_DIR = BASE_DIR / "data" / "test"
MANIFEST_PATH = TEST_DIR / "test_manifest.csv"

FINETUNED_DIR = (
    BASE_DIR / "models" / "fine_tuned" /
    "whisper_radio_finetuned_final"
)

OUTPUT_DIR = BASE_DIR / "results"
OUTPUT_DIR.mkdir(exist_ok=True)

DEVICE = "cpu"

torch.set_num_threads(min(4, os.cpu_count() or 1))

# ==========================================
# 2. Verify files
# ==========================================

if not MANIFEST_PATH.exists():
    raise FileNotFoundError(f"Test manifest missing: {MANIFEST_PATH}")

if not (FINETUNED_DIR / "config.json").exists():
    raise FileNotFoundError(f"Fine-tuned model missing: {FINETUNED_DIR}")

df = pd.read_csv(MANIFEST_PATH)

print("Test samples:", len(df))
print(df.groupby("condition").size())

# ==========================================
# 3. Load models
# ==========================================

print("\nLoading baseline Whisper...")

baseline_processor = WhisperProcessor.from_pretrained(
    "openai/whisper-tiny.en"
)

baseline_model = WhisperForConditionalGeneration.from_pretrained(
    "openai/whisper-tiny.en"
).to(DEVICE)

baseline_model.eval()

print("\nLoading fine-tuned Whisper...")

finetuned_processor = WhisperProcessor.from_pretrained(
    str(FINETUNED_DIR),
    local_files_only=True
)

finetuned_model = WhisperForConditionalGeneration.from_pretrained(
    str(FINETUNED_DIR),
    local_files_only=True
).to(DEVICE)

finetuned_model.eval()

# ==========================================
# 4. Benchmark function
# ==========================================

def benchmark_model(model_name, model, processor, dataset):

    total_inference_time = 0.0
    total_audio_duration = 0.0
    sample_times = []

    # Warm-up inference
    first_row = dataset.iloc[0]
    first_path = TEST_DIR / first_row["audio_path"]

    audio, sr = sf.read(first_path, dtype="float32")

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    inputs = processor(
        audio,
        sampling_rate=sr,
        return_tensors="pt"
    )

    with torch.inference_mode():
        model.generate(inputs.input_features)

    # Actual benchmark
    for _, row in tqdm(
        dataset.iterrows(),
        total=len(dataset),
        desc=f"{model_name} - {dataset.iloc[0]['condition']}"
    ):

        audio_path = TEST_DIR / row["audio_path"]

        audio, sr = sf.read(audio_path, dtype="float32")

        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        audio_duration = len(audio) / sr

        inputs = processor(
            audio,
            sampling_rate=sr,
            return_tensors="pt"
        )

        start = time.perf_counter()

        with torch.inference_mode():
            model.generate(inputs.input_features)

        inference_time = time.perf_counter() - start

        total_inference_time += inference_time
        total_audio_duration += audio_duration
        sample_times.append(inference_time)

    rtf = total_inference_time / total_audio_duration

    return {
        "model": model_name,
        "condition": dataset.iloc[0]["condition"],
        "samples": len(dataset),
        "total_audio_duration_sec": round(total_audio_duration, 2),
        "total_inference_time_sec": round(total_inference_time, 2),
        "avg_inference_time_sec": round(
            sum(sample_times) / len(sample_times), 4
        ),
        "time_per_second_audio": round(rtf, 4)
    }

# ==========================================
# 5. Run benchmark
# ==========================================

results = []

models = [
    ("Baseline", baseline_model, baseline_processor),
    ("Fine-tuned", finetuned_model, finetuned_processor)
]

for model_name, model, processor in models:

    for condition in ["clean", "10db", "0db"]:

        condition_df = df[
            df["condition"].str.lower() == condition
        ].reset_index(drop=True)

        if condition_df.empty:
            print(f"Skipping missing condition: {condition}")
            continue

        result = benchmark_model(
            model_name,
            model,
            processor,
            condition_df
        )

        results.append(result)

# ==========================================
# 6. Save results
# ==========================================

results_df = pd.DataFrame(results)

output_path = OUTPUT_DIR / "cpu_benchmark.csv"

results_df.to_csv(output_path, index=False)

print("\nCPU BENCHMARK RESULTS")
print(results_df.to_string(index=False))

print(f"\nResults saved to: {output_path}")
