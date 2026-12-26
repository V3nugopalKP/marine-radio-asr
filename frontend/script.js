
// ========================================
// API Configuration
// ========================================

// Nginx forwards /api requests to FastAPI.
const API_URL = "/api";

const audioFile = document.getElementById("audioFile");
const processBtn = document.getElementById("processBtn");
const simulateBtn = document.getElementById("simulateBtn");

let selectedFile = null;
let simulatedBlob = null;
let originalAudioUrl = null;
let radioAudioUrl = null;

// ========================================
// 1. Create Comparison Results Section
// ========================================

let conditionResults = document.getElementById("conditionResults");

if (!conditionResults) {
    conditionResults = document.createElement("div");
    conditionResults.id = "conditionResults";

    const statusElement = document.getElementById("status");

    if (statusElement) {
        statusElement.insertAdjacentElement("afterend", conditionResults);
    }
}

function displayConditionResults(results) {
    conditionResults.innerHTML = "";

    const heading = document.createElement("h3");
    heading.textContent = "Speech Recognition Comparison";
    conditionResults.appendChild(heading);

    results.forEach((condition) => {
        const section = document.createElement("section");
        section.style.marginBottom = "20px";
        section.style.padding = "15px";
        section.style.border = "1px solid #ccc";
        section.style.borderRadius = "8px";

        const title = document.createElement("h4");
        title.textContent = condition.name;
        section.appendChild(title);

        ["baseline", "finetuned"].forEach((modelName) => {
            const result = condition[modelName];

            const modelTitle = document.createElement("strong");
            modelTitle.textContent =
                modelName === "baseline"
                    ? "Baseline Whisper"
                    : "Fine-tuned Whisper";

            const transcript = document.createElement("p");
            transcript.textContent = result.transcript;

            const timing = document.createElement("small");
            timing.textContent =
                `Inference time: ${result.processing_time_seconds} seconds`;

            section.appendChild(modelTitle);
            section.appendChild(transcript);
            section.appendChild(timing);
        });

        conditionResults.appendChild(section);
    });
}

// ========================================
// 2. Audio Duration Validation
// ========================================

function getAudioDuration(file) {
    return new Promise((resolve, reject) => {
        const audio = new Audio();
        const objectUrl = URL.createObjectURL(file);

        audio.addEventListener("loadedmetadata", () => {
            const duration = audio.duration;
            URL.revokeObjectURL(objectUrl);
            resolve(duration);
        }, { once: true });

        audio.addEventListener("error", () => {
            URL.revokeObjectURL(objectUrl);
            reject(new Error("Unable to read the uploaded audio file."));
        }, { once: true });

        audio.src = objectUrl;
    });
}

async function validateAudio(file) {
    if (!file) {
        throw new Error("Please upload an audio file.");
    }

    const duration = await getAudioDuration(file);

    if (!Number.isFinite(duration) || duration <= 0) {
        throw new Error("Invalid audio duration.");
    }

    if (duration > 30) {
        throw new Error("Audio must be 30 seconds or shorter.");
    }

    return duration;
}

// ========================================
// 3. Audio File Selection
// ========================================

audioFile.addEventListener("change", async () => {
    selectedFile = audioFile.files[0];
    simulatedBlob = null;

    if (!selectedFile) return;

    try {
        await validateAudio(selectedFile);
    } catch (error) {
        alert(error.message);
        audioFile.value = "";
        selectedFile = null;
        return;
    }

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

    conditionResults.innerHTML = "";
});

// ========================================
// 4. Transcription API Function
// ========================================

async function transcribe(file, model) {
    const formData = new FormData();

    formData.append("audio", file, "audio.wav");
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
// 5. Run Both Models in Parallel
// ========================================

async function runBothModels(file) {
    const [baseline, finetuned] = await Promise.all([
        transcribe(file, "baseline"),
        transcribe(file, "finetuned")
    ]);

    return { baseline, finetuned };
}

// ========================================
// 6. Process Original and Noisy Audio
// ========================================

processBtn.addEventListener("click", async () => {
    if (!selectedFile) {
        alert("Please upload an audio file first.");
        return;
    }

    processBtn.disabled = true;

    document.getElementById("status").textContent =
        "Validating audio and running speech recognition...";

    const totalStart = performance.now();

    try {
        await validateAudio(selectedFile);

        // First, recognize the original clean audio.
        document.getElementById("status").textContent =
            "Transcribing original audio...";

        const originalResults = await runBothModels(selectedFile);

        // Display original results in the existing UI.
        document.getElementById("baselineText").textContent =
            originalResults.baseline.transcript;

        document.getElementById("baselineTime").textContent =
            `Model inference time: ${originalResults.baseline.processing_time_seconds} seconds`;

        document.getElementById("finetunedText").textContent =
            originalResults.finetuned.transcript;

        document.getElementById("finetunedTime").textContent =
            `Model inference time: ${originalResults.finetuned.processing_time_seconds} seconds`;

        const results = [
            {
                name: "Original Clean Audio",
                ...originalResults
            }
        ];

        // If simulated audio exists, recognize it too.
        if (simulatedBlob) {
            document.getElementById("status").textContent =
                "Transcribing simulated radio audio...";

            const noisyFile = new File(
                [simulatedBlob],
                "radio_simulated.wav",
                { type: "audio/wav" }
            );

            const noisyResults = await runBothModels(noisyFile);

            results.push({
                name: `Radio Audio (${document.getElementById("snr").value} dB SNR)`,
                ...noisyResults
            });
        }

        displayConditionResults(results);

        const totalTime = (performance.now() - totalStart) / 1000;

        document.getElementById("status").textContent =
            `Speech recognition completed in ${totalTime.toFixed(3)} seconds.`;

        console.log("========== PERFORMANCE RESULTS ==========");
        console.log("Original audio:", originalResults);

        if (results.length > 1) {
            console.log("Noisy audio:", results[1]);
        }

        console.log("Total frontend execution:", totalTime.toFixed(3), "seconds");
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
// 7. Radio Noise Simulation
// ========================================

simulateBtn.addEventListener("click", async () => {
    if (!selectedFile) {
        alert("Please upload an audio file first.");
        return;
    }

    const snr = document.getElementById("snr").value;

    if (snr === "clean") {
        simulatedBlob = null;

        if (radioAudioUrl) {
            URL.revokeObjectURL(radioAudioUrl);
            radioAudioUrl = null;
        }

        document.getElementById("radioAudio").src = originalAudioUrl;

        document.getElementById("status").textContent =
            "Clean audio selected. No noise was added.";

        conditionResults.innerHTML = "";

        return;
    }

    simulateBtn.disabled = true;

    document.getElementById("status").textContent =
        "Generating radio noise...";

    const simulationStart = performance.now();

    try {
        await validateAudio(selectedFile);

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

        if (radioAudioUrl) {
            URL.revokeObjectURL(radioAudioUrl);
        }

        radioAudioUrl = URL.createObjectURL(simulatedBlob);

        document.getElementById("radioAudio").src = radioAudioUrl;

        const simulationTime =
            (performance.now() - simulationStart) / 1000;

        document.getElementById("status").textContent =
            `${snr} dB radio audio generated in ${simulationTime.toFixed(3)} seconds. Click Process Audio to compare transcripts.`;

        console.log(
            "Radio simulation time:",
            simulationTime.toFixed(3),
            "seconds"
        );

    } catch (error) {
        document.getElementById("status").textContent =
            `Error: ${error.message}`;

        console.error("Simulation error:", error);

    } finally {
        simulateBtn.disabled = false;
    }
});
