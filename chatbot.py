
import json
import random
import joblib

from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "chatbot_model.pkl"
DATASET_PATH = BASE_DIR / "dataset" / "intents.json"

# Load trained model
model = joblib.load(MODEL_PATH)

# Load chatbot responses
with open(DATASET_PATH, "r", encoding="utf-8") as file:
    data = json.load(file)

# Store responses
responses = {}

for intent in data["intents"]:
    responses[intent["tag"]] = intent["responses"]

# Chatbot response function
def get_response(user_input):

    if not user_input.strip():
        return "Please enter a message."

    probabilities = model.predict_proba([user_input])[0]

    best_index = probabilities.argmax()

    confidence = probabilities[best_index]

    predicted_intent = model.classes_[best_index]

    # Confidence threshold
    if confidence < 0.15:
        return "Sorry, I didn't understand. Could you rephrase?"

    # Generate response
    answer = random.choice(responses[predicted_intent])

    return answer


# Test chatbot
if __name__ == "__main__":

    print("AI CHATBOT STARTED!")
    print("Type 'exit' to stop the chatbot.")

    while True:

        message = input("You: ")

        if message.lower() == "exit":
            print("Bot: Goodbye!")
            break

        response = get_response(message)

        print("Bot:", response)
