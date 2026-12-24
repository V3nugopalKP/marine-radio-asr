
const API_URL = "http://127.0.0.1:8000";

const audioFile = document.getElementById("audioFile");
const processBtn = document.getElementById("processBtn");
const simulateBtn = document.getElementById("simulateBtn");

let selectedFile = null;
let simulatedBlob = null;
let originalAudioUrl = null;
let radioAudioUrl = null;

// ========================================
// 1. Audio File Selection
// ========================================

audioFile.addEventListener("change", () => {
    selectedFile = audioFile.files[0];
    simulatedBlob = null;

    if (!selectedFile) return;

    // Release previous object URLs
    if (originalAudioUrl) URL.revokeObjectURL(originalAudioUrl);
    if (radioAudioUrl) URL.revokeObjectURL(radioAudioUrl);

    originalAudioUrl = URL.createObjectURL(selectedFile);
    radioAudioUrl = null;

    document.getElementById("fileInfo").textContent =
        `Selected: ${selectedFile.name}`;

    document.getElementById("originalAudio").src = originalAudioUrl;
    document.getElementById("radioAudio").removeAttribute("src");

    document.getElementById("baselineText").textContent = "Waiting...";
    document.getElementById("finetunedText").textContent = "Waiting...";
    document.getElementById("baselineTime").textContent = "";
    document.getElementById("finetunedTime").textContent = "";
    document.getElementById("status").textContent = "";
});

// ========================================
// 2. Transcription API Function
// ========================================

async function transcribe(file, model) {
    const formData = new FormData();

    formData.append("audio", file);
    formData.append("model", model);

    const response = await fetch(`${API_URL}/transcribe`, {
        method: "POST",
        body: formData
    });

    if (!response.ok) {
        throw new Error(await response.text());
    }

    return await response.json();
}

// ========================================
// 3. Parallel Model Transcription
// ========================================

processBtn.addEventListener("click", async () => {
    if (!selectedFile) {
        alert("Please upload an audio file first.");
        return;
    }

    processBtn.disabled = true;

    document.getElementById("status").textContent =
        "Running both models in parallel...";

    // Start total frontend timer
    const totalStart = performance.now();

    try {
        // Run both models simultaneously
        const [baseline, finetuned] = await Promise.all([
            transcribe(selectedFile, "baseline"),
            transcribe(selectedFile, "finetuned")
        ]);

        // End total frontend timer
        const totalEnd = performance.now();

        const totalTime = (totalEnd - totalStart) / 1000;

        // Display baseline result
        document.getElementById("baselineText").textContent =
            baseline.transcript;

        document.getElementById("baselineTime").textContent =
            `Model inference time: ${baseline.processing_time_seconds} seconds`;

        // Display fine-tuned result
        document.getElementById("finetunedText").textContent =
            finetuned.transcript;

        document.getElementById("finetunedTime").textContent =
            `Model inference time: ${finetuned.processing_time_seconds} seconds`;

        // Display total execution time
        document.getElementById("status").textContent =
            `Both models completed in ${totalTime.toFixed(3)} seconds.`;

        // Console timing information
        console.log("========== PERFORMANCE RESULTS ==========");
        console.log(
            "Baseline inference:",
            baseline.processing_time_seconds,
            "seconds"
        );

        console.log(
            "Fine-tuned inference:",
            finetuned.processing_time_seconds,
            "seconds"
        );

        console.log(
            "Total frontend execution:",
            totalTime.toFixed(3),
            "seconds"
        );

        console.log("==========================================");

    } catch (error) {
        document.getElementById("status").textContent =
            `Error: ${error.message}`;

        console.error("Transcription error:", error);

    } finally {
        processBtn.disabled = false;
    }
});

// ========================================
// 4. Radio Noise Simulation
// ========================================

simulateBtn.addEventListener("click", async () => {
    if (!selectedFile) {
        alert("Please upload an audio file first.");
        return;
    }

    const snr = document.getElementById("snr").value;

    // Clean audio condition
    if (snr === "clean") {
        simulatedBlob = null;

        document.getElementById("radioAudio").src =
            originalAudioUrl;

        document.getElementById("status").textContent =
            "Clean audio selected. No noise was added.";

        return;
    }

    simulateBtn.disabled = true;

    document.getElementById("status").textContent =
        "Generating radio noise...";

    const simulationStart = performance.now();

    try {
        const formData = new FormData();

        formData.append("audio", selectedFile);
        formData.append("snr_db", snr);

        const response = await fetch(`${API_URL}/simulate`, {
            method: "POST",
            body: formData
        });

        if (!response.ok) {
            throw new Error(await response.text());
        }

        simulatedBlob = await response.blob();

        // Release previous simulated audio URL
        if (radioAudioUrl) URL.revokeObjectURL(radioAudioUrl);

        radioAudioUrl = URL.createObjectURL(simulatedBlob);

        document.getElementById("radioAudio").src =
            radioAudioUrl;

        const simulationEnd = performance.now();

        const simulationTime =
            (simulationEnd - simulationStart) / 1000;

        document.getElementById("status").textContent =
            `${snr} dB radio audio generated in ${simulationTime.toFixed(3)} seconds.`;

        console.log("Radio simulation time:", simulationTime.toFixed(3), "seconds");

    } catch (error) {
        document.getElementById("status").textContent =
            `Error: ${error.message}`;

        console.error("Simulation error:", error);

    } finally {
        simulateBtn.disabled = false;
    }
});

