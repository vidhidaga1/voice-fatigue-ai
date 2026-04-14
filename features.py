import librosa
import numpy as np
import parselmouth
import speech_recognition as sr


# 🔹 MAIN FEATURE EXTRACTION (ACOUSTIC + PHONETIC)
def extract_features(file):
    """
    Extract a 20-dimensional acoustic feature vector from an audio file.

    Feature map (in order):
        [0]     avg_pitch          — mean F0 / fundamental frequency (Hz)
        [1]     num_segments       — non-silent speech segments (pause proxy)
        [2]     f1_std             — std-dev of first formant (vowel clarity)
        [3-15]  mfcc_mean (x13)    — MFCC coefficients (timbre / vocal tract)
        [16]    avg_energy         — mean RMS energy (loudness)
        [17]    avg_zcr            — mean zero-crossing rate (voice stability)
        [18]    avg_spec_centroid  — mean spectral centroid (brightness)   [NEW]
        [19]    avg_spec_bandwidth — mean spectral bandwidth (freq spread)  [NEW]

    Returns:
        np.ndarray of shape (20,). Returns all-zeros on failure.
    """
    try:
        # Load audio
        y, sr_rate = librosa.load(file)

        # ── 1. Pitch (F0) ──────────────────────────────────────────────────────
        pitch, _ = librosa.piptrack(y=y, sr=sr_rate)
        pitch_vals = pitch[pitch > 0]
        avg_pitch = np.mean(pitch_vals) if len(pitch_vals) > 0 else 0

        # ── 2. Pauses (segment count) ──────────────────────────────────────────
        intervals = librosa.effects.split(y, top_db=30)
        num_segments = len(intervals)

        # ── 3. Formants (F1 — vowel clarity) ──────────────────────────────────
        snd = parselmouth.Sound(file)
        formants = snd.to_formant_burg()

        f1 = []
        for t in snd.xs():
            val = formants.get_value_at_time(1, t)
            if val:
                f1.append(val)

        f1_std = np.std(f1) if len(f1) > 0 else 0

        # ── 4. MFCCs ───────────────────────────────────────────────────────────
        mfcc = librosa.feature.mfcc(y=y, sr=sr_rate, n_mfcc=13)
        mfcc_mean = np.mean(mfcc, axis=1)           # shape: (13,)

        # ── 5. RMS Energy (loudness) ───────────────────────────────────────────
        # Higher RMS = louder/more energetic speech; fatigue often reduces loudness
        rms = librosa.feature.rms(y=y)
        avg_energy = np.mean(rms)

        # ── 6. Zero-Crossing Rate (voice stability) ────────────────────────────
        # Fatigued speech tends to be less stable, affecting ZCR
        zcr = librosa.feature.zero_crossing_rate(y=y)
        avg_zcr = np.mean(zcr)

        # ── 7. [NEW] Spectral Centroid (brightness of sound) ──────────────────
        # The centroid is the "centre of mass" of the spectrum.
        # Fatigued speech typically shifts toward lower frequencies,
        # resulting in a lower spectral centroid value.
        spec_centroid = librosa.feature.spectral_centroid(y=y, sr=sr_rate)
        avg_spec_centroid = np.mean(spec_centroid)

        # ── 8. [NEW] Spectral Bandwidth (spread of frequencies) ───────────────
        # Measures how spread out the active frequencies are around the centroid.
        # Fatigue tends to narrow the active frequency range, reducing bandwidth.
        spec_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr_rate)
        avg_spec_bandwidth = np.mean(spec_bandwidth)

        # ── Assemble feature vector ────────────────────────────────────────────
        # Total: 3 + 13 (MFCCs) + 2 (energy, zcr) + 2 (centroid, bandwidth) = 20
        features = [avg_pitch, num_segments, f1_std]
        features.extend(mfcc_mean)                  # +13 → index 3-15
        features.append(avg_energy)                 # +1  → index 16
        features.append(avg_zcr)                    # +1  → index 17
        features.append(avg_spec_centroid)          # +1  → index 18  [NEW]
        features.append(avg_spec_bandwidth)         # +1  → index 19  [NEW]

        # Remove NaN / invalid values
        features = np.nan_to_num(features)

        return features

    except Exception as e:
        print(f"[extract_features] ERROR on '{file}': {e}")
        return [0] * 20     # Updated: 18 → 20 (added centroid + bandwidth)


# 🔹 SPEECH → TEXT (NLP PART)
def speech_to_text(file):
    recognizer = sr.Recognizer()
    with sr.AudioFile(file) as source:
        audio = recognizer.record(source)

    try:
        text = recognizer.recognize_google(audio)
        return text.lower()
    except:
        return ""


# 🔹 TEXT FEATURE (FATIGUE WORD DETECTION)
def text_features(text):
    fatigue_words = ["tired", "exhausted", "sleepy", "fatigued", "burnt out"]

    score = 0
    for word in fatigue_words:
        if word in text:
            score += 1

    return score

