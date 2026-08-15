"""
chatbot.py
----------
This module is the "brain" the Streamlit app calls on every user message.
It loads the trained model (once) and exposes one function, get_response(),
that takes a raw user question and returns (intent, response_text, confidence).

Depends on: models/intent_model.pkl, models/tfidf_vectorizer.pkl,
            models/label_encoder.pkl, data/intents.json, utils/preprocessing.py
"""

import json
import random
import joblib
import numpy as np

from utils.preprocessing import preprocess_text

MODEL_PATH = "models/intent_model.pkl"
VECTORIZER_PATH = "models/tfidf_vectorizer.pkl"
ENCODER_PATH = "models/label_encoder.pkl"
INTENTS_PATH = "data/intents.json"

# Below this confidence, we don't trust the prediction and show a fallback
# message instead of a possibly-wrong answer.
CONFIDENCE_THRESHOLD = 0.35

FALLBACK_RESPONSE = (
    "I couldn't understand that question. Try asking about admissions, fees, exams, "
"hostel, attendance, scholarships, library, courses, or placements."
)


class ChatBot:
    def __init__(self):
        # Loading from disk happens once when the app starts, not on every
        # message. This is why train_model.py saves .pkl files instead of
        # retraining live -- loading a saved model takes milliseconds.
        self.model = joblib.load(MODEL_PATH)
        self.vectorizer = joblib.load(VECTORIZER_PATH)
        self.encoder = joblib.load(ENCODER_PATH)

        with open(INTENTS_PATH, "r") as f:
            data = json.load(f)
        # Build a quick lookup: intent tag -> list of possible responses
        self.responses = {i["tag"]: i["responses"] for i in data["intents"]}

        # LinearSVC does not output probabilities directly. decision_function
        # gives a "distance from the boundary" score per class instead, which
        # we convert into a pseudo-confidence using softmax below.
        self.supports_proba = hasattr(self.model, "predict_proba")

    def _confidence_scores(self, X):
        """
        Returns an array of confidence-like scores (0 to 1) for each class,
        regardless of which classifier we ended up saving.
        """
        if self.supports_proba:
            # Naive Bayes / Logistic Regression give real probabilities.
            return self.model.predict_proba(X)[0]

        # LinearSVC: convert raw decision-function scores into a
        # probability-like distribution using softmax, so we can still
        # apply a confidence threshold and a fallback response.
        # A temperature < 1 sharpens the distribution: SVM margin scores
        # are close together (e.g. -1.3 to 0.6), so a plain softmax spreads
        # probability too evenly across 16 classes even when the model is
        # confidently correct. Dividing by a small temperature exaggerates
        # the gap between the best class and the rest.
        scores = self.model.decision_function(X)[0]
        scores = np.atleast_1d(scores)
        temperature = 0.3
        exp_scores = np.exp((scores - np.max(scores)) / temperature)
        return exp_scores / exp_scores.sum()

    def get_response(self, user_text: str):
        """
        Main entry point. Given a raw user message, returns a dict with:
        intent, response, confidence
        """
        cleaned = preprocess_text(user_text)
        X = self.vectorizer.transform([cleaned])

        probs = self._confidence_scores(X)
        best_idx = int(np.argmax(probs))
        confidence = float(probs[best_idx])
        intent = self.encoder.inverse_transform([best_idx])[0]

        if confidence < CONFIDENCE_THRESHOLD:
            return {
                "intent": "fallback",
                "response": FALLBACK_RESPONSE,
                "confidence": confidence,
            }

        response = random.choice(self.responses.get(intent, [FALLBACK_RESPONSE]))
        return {
            "intent": intent,
            "response": response,
            "confidence": confidence,
        }


if __name__ == "__main__":
    # Quick manual test: run "python3 -m utils.chatbot" from the project root
    bot = ChatBot()
    for q in ["When will exams start?", "asdkjhaskjdh random gibberish"]:
        result = bot.get_response(q)
        print(f"Q: {q}")
        print(f"-> intent={result['intent']} confidence={result['confidence']:.2f}")
        print(f"-> {result['response']}\n")
