# Scaling Questions

## 1. Fifty Channels

I would use the CPU time-per-second-of-audio (RTF) measured during local benchmarking.

Let **R** represent the measured CPU inference time in seconds per second of audio.

- For 50 continuously active channels: Required CPU cores ≈ 50 × R.
- If operators speak only 10% of the time and silence is skipped: Required CPU cores ≈ 50 × 0.10 × R = 5 × R.

For example, if the measured RTF is 0.5, continuous operation requires approximately 25 cores, while 10% speech activity requires approximately 2.5 cores.

These are theoretical minimum estimates assuming one core provides the measured processing capacity. I would provision additional capacity for audio preprocessing, API requests, traffic spikes and operating-system overhead. I would also benchmark concurrent inference because CPU performance may decrease under heavy load.

**My measurement:** RTF = [INSERT YOUR LOCAL CPU RESULT].

## 2. Waiting for the Words

I would use streaming audio processing with overlapping chunks rather than waiting for a complete recording. For example, the system could process 1–1.5 seconds of audio at a time and maintain a small overlap between consecutive chunks.

The overlap helps preserve words that begin in one chunk and finish in the next. I would retain a short rolling audio buffer and use the previous transcription as context for the next chunk.

A word split across a boundary may initially be recognized incorrectly or partially. The system should therefore delay finalizing words near chunk boundaries until sufficient subsequent audio is available.

I would distinguish between provisional and finalized text in the operator interface. This provides faster feedback while reducing duplicate words and incorrect sentence boundaries.

## 3. Names It Has Never Heard

I would first inspect the five hours of unlabelled recordings using the existing ASR model. I would identify uncertain predictions, frequently occurring names, callsigns and place names, and prioritize those segments for human review.

I would select the 30 minutes of annotation strategically, including different speakers, noise levels and difficult pronunciation examples rather than choosing random recordings.

After annotation, I would build a domain-specific vocabulary containing vessel names, callsigns and Indian place names. I would evaluate vocabulary biasing or decoding improvements and fine-tune the model if sufficient labelled examples are available.

To measure improvement, I would maintain a separate test set containing manually verified names. I would compare name-only word error rate, exact-name accuracy and correct-name recognition before and after adaptation. General speech accuracy should also be monitored to ensure name improvements do not damage ordinary transcription.

## 4. Confident Nonsense

I would combine voice activity detection (VAD), audio energy, model confidence and transcription consistency to detect hallucinations.

If the input contains little or no speech activity but the model produces a complete sentence, the system should flag the result as potentially unreliable. I would also compare predictions across overlapping audio segments and check whether the model produces inconsistent text.

No single confidence score is sufficient, so I would calibrate the detection threshold using a validation set containing speech, environmental noise and pure noise recordings.

The operator interface should display a warning such as **"Low speech confidence – verify audio"** instead of presenting unreliable text as a confirmed transcript. The system should allow the operator to replay the recording and request another transcription.

## 5. Air-Gapped Site

I would keep audio recordings, transcription corrections and model training within the air-gapped environment. Operator corrections would be stored locally with timestamps, model versions and optional quality labels.

The system could periodically use approved corrections for local evaluation and fine-tuning. Before deployment, the updated model would be tested against a fixed validation set to verify that accuracy improves without introducing regressions.

Model updates would be packaged with version information, dependency files, evaluation results and cryptographic checksums. They would be transferred through approved removable media, verified before installation and deployed with a rollback option.

If recordings are never permitted to leave the site, I would perform all training and evaluation locally. Only an approved model artifact and non-sensitive validation summary would be transferred, subject to the site's security policy. No raw audio or transcripts would be exported.