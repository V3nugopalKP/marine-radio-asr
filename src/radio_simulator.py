
import numpy as np
import librosa
from scipy.signal import butter, sosfilt


def apply_radio_filter(audio, sample_rate=16000):
    """
    Restrict audio frequency to radio-style speech bandwidth.
    """

    low_freq = 300
    high_freq = 3400

    sos = butter(
        4,
        [low_freq, high_freq],
        btype="bandpass",
        fs=sample_rate,
        output="sos"
    )

    filtered_audio = sosfilt(sos, audio)

    return filtered_audio


def mix_noise_at_snr(speech, noise, snr_db):
    """
    Mix noise with speech at the requested SNR.
    """

    speech_power = np.mean(speech ** 2)
    noise_power = np.mean(noise ** 2)

    if speech_power == 0 or noise_power == 0:
        raise ValueError("Speech or noise contains no usable signal.")

    desired_noise_power = speech_power / (10 ** (snr_db / 10))

    noise = noise * np.sqrt(
        desired_noise_power / noise_power
    )

    mixed_audio = speech + noise

    # Prevent clipping while preserving the SNR
    peak = np.max(np.abs(mixed_audio))

    if peak > 1.0:
        mixed_audio = mixed_audio / peak

    return mixed_audio.astype(np.float32)


def simulate_radio_audio(audio, sample_rate, noise, noise_sample_rate, snr_db):
    """
    Apply radio filtering and mix environmental noise.
    """

    if sample_rate != 16000:
        audio = librosa.resample(
            audio.astype(np.float32),
            orig_sr=sample_rate,
            target_sr=16000
        )

    if noise_sample_rate != 16000:
        noise = librosa.resample(
            noise.astype(np.float32),
            orig_sr=noise_sample_rate,
            target_sr=16000
        )

    audio = apply_radio_filter(audio, 16000)

    # Repeat noise if shorter than speech
    if len(noise) < len(audio):
        repeats = int(np.ceil(len(audio) / len(noise)))
        noise = np.tile(noise, repeats)

    noise = noise[:len(audio)]

    noisy_audio = mix_noise_at_snr(
        audio,
        noise,
        snr_db
    )

    return noisy_audio, 16000
