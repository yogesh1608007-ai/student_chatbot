"""
preprocessing.py
-----------------
This file contains all the NLP text-cleaning functions used by both
train_model.py (while training) and utils/chatbot.py (while predicting).

Keeping preprocessing in ONE shared file is important: whatever cleaning
we do to the training text, we MUST do the exact same cleaning to the
user's question at prediction time. If they don't match, the model
will perform poorly.
"""

import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Download NLTK data files the first time this module is imported.
# quiet=True stops it from printing progress bars every time.
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

# Words like "is", "the", "a" appear in almost every sentence and carry
# very little meaning for classification, so we remove most of them.
STOP_WORDS = set(stopwords.words("english"))

# IMPORTANT: some stopwords actually change the *meaning* of a student
# question (e.g. "when", "what", "how", "can", "is"), and removing them
# would make "When is the exam?" identical to "The exam". So we keep a
# whitelist of question-words instead of blindly removing everything.
KEEP_WORDS = {
    "what", "when", "where", "who", "why", "how", "which",
    "is", "are", "can", "do", "does", "not", "no"
}
STOP_WORDS = STOP_WORDS - KEEP_WORDS

lemmatizer = WordNetLemmatizer()


def clean_text(text: str) -> str:
    """
    Lowercases text and removes punctuation/digits/extra spaces.
    Example: "What's the Fee?!" -> "whats the fee"
    """
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)          # keep only letters
    text = re.sub(r"\s+", " ", text).strip()        # collapse spaces
    return text


def tokenize(text: str):
    """Splits a cleaned sentence into a list of individual words (tokens)."""
    return word_tokenize(text)


def remove_stopwords(tokens):
    """Removes common low-information words, but keeps question words."""
    return [t for t in tokens if t not in STOP_WORDS]


def lemmatize_tokens(tokens):
    """
    Reduces words to their dictionary/base form.
    e.g. "paying" -> "pay", "fees" -> "fee", "exams" -> "exam"
    This groups different forms of the same word together so the model
    treats them as one feature instead of many.
    """
    return [lemmatizer.lemmatize(t) for t in tokens]


def preprocess_text(text: str) -> str:
    """
    The FULL pipeline, combining every step above.
    This is the single function used everywhere else in the project.

    Steps: lowercase -> remove punctuation -> tokenize -> remove
    stopwords (except question words) -> lemmatize -> join back to string.

    TfidfVectorizer expects a plain string per document, so we join the
    cleaned tokens back together at the end.
    """
    text = clean_text(text)
    tokens = tokenize(text)
    tokens = remove_stopwords(tokens)
    tokens = lemmatize_tokens(tokens)
    return " ".join(tokens)


if __name__ == "__main__":
    # Quick manual test: run "python3 utils/preprocessing.py"
    sample = "When will the Examination Dates be announced?!"
    print("Original :", sample)
    print("Cleaned  :", preprocess_text(sample))
