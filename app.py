from flask import Flask, request, jsonify, render_template
import numpy as np
import pickle
import os
import subprocess

from features import extract_features, speech_to_text, text_features

app = Flask(__name__)

# ---------------- LOAD MODEL + SCALER ----------------
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))


# ---------------- HOME ----------------
@app.route("/")
def home():
    return render_template("index.html")


# ---------------- PREDICT ----------------
@app.route("/predict", methods=["POST"])
def predict():
    try:
        file = request.files["audio"]

        # Save incoming file
        file.save("temp.webm")

        # 🔥 Convert webm → wav
        subprocess.run([
            "/opt/homebrew/bin/ffmpeg",
            "-y",
            "-i",
            "temp.webm",
            "temp.wav"
        ])

        # Check file
        if not os.path.exists("temp.wav"):
            return jsonify({"error": "WAV not created"})

        if os.path.getsize("temp.wav") == 0:
            return jsonify({"error": "WAV is empty"})

        # ---------------- FEATURE EXTRACTION ----------------
        audio_feats = extract_features("temp.wav")
        text = speech_to_text("temp.wav")
        txt_feats = text_features(text)

        final_feats = np.hstack([audio_feats, txt_feats])

        # Fix feature size (must match training = 23)
        if len(final_feats) < 23:
            final_feats = np.pad(final_feats, (0, 23 - len(final_feats)))
        elif len(final_feats) > 23:
            final_feats = final_feats[:23]

        final_feats = final_feats.reshape(1, -1)

        # 🔥 SCALE (IMPORTANT)
        final_feats = scaler.transform(final_feats)

        # ---------------- PREDICT ----------------
        score = float(model.predict(final_feats)[0])

        # ---------------- SMART NLP BOOST ----------------
        text_lower = text.lower()
        fatigue_words = ["tired", "exhausted", "sleepy", "fatigue", "burnout"]

        if any(word in text_lower for word in fatigue_words):
            score = max(score, 8)

        # ---------------- ALERT ----------------
        if score > 7:
            alert = "High Fatigue 🚨"
        elif score > 4:
            alert = "Moderate Fatigue ⚠️"
        else:
            alert = "Normal ✅"

        return jsonify({
            "score": round(score, 2),
            "alert": alert,
            "text": text
        })

    except Exception as e:
        print("ERROR:", e)
        return jsonify({"error": str(e)})


# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True)