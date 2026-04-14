import numpy as np
from dataset import get_files
from features import extract_features, speech_to_text, text_features

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report
import pickle

print("START TRAINING...")

X = []
y = []

files = get_files("audio")

for i, (file, label) in enumerate(files[:300]):
    try:
        print(f"Processing {i+1}/{len(files)}")

        audio_feats = extract_features(file)
        text = speech_to_text(file)
        txt_feats = text_features(text)

        final_feats = np.hstack([audio_feats, txt_feats])

        # 🔥 Fix feature size (important)
        if len(final_feats) < 23:
            final_feats = np.pad(final_feats, (0, 23 - len(final_feats)))
        elif len(final_feats) > 23:
            final_feats = final_feats[:23]

        X.append(final_feats)
        y.append(label)

    except Exception as e:
        print(f"Skipping {file} due to error: {e}")

X = np.array(X)
y = np.array(y)

print("Dataset shape:", X.shape)

# ---------------- SPLIT ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------- SCALE ----------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ---------------- MODEL ----------------
model = GradientBoostingClassifier(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)

model.fit(X_train, y_train)

# ---------------- EVALUATION ----------------
y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print("\n🔥 Accuracy:", acc)

print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred))

# ---------------- SAVE ----------------
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))

print("✅ Model saved successfully!")