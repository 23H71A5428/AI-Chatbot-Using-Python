
import json
import joblib

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "intents.json"
MODEL_PATH = BASE_DIR / "chatbot_model.pkl"

# Load JSON dataset
with open(DATASET_PATH, "r", encoding="utf-8") as file:
    data = json.load(file)

# Prepare training data
sentences = []
labels = []

for intent in data["intents"]:
    for pattern in intent["patterns"]:
        sentences.append(pattern)
        labels.append(intent["tag"])

# Create Machine Learning pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2)
    )),
    ("classifier", LogisticRegression(
        max_iter=1000
    ))
])

# Train the model
model.fit(sentences, labels)

# Calculate training accuracy
accuracy = model.score(sentences, labels)

# Save trained model
joblib.dump(model, MODEL_PATH)

print("--------------------------------")
print("CHATBOT MODEL TRAINED SUCCESSFULLY!")
print("--------------------------------")
print("Total training sentences:", len(sentences))
print("Total intents:", len(set(labels)))
print("Training accuracy:", round(accuracy * 100, 2), "%")
print("Model saved as:", MODEL_PATH.name)
print("--------------------------------")
