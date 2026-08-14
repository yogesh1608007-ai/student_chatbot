# 🎓 AI Chatbot for Student Support System Using Machine Learning and NLP

A machine-learning powered chatbot that answers common college-related
questions (admissions, fees, exams, hostel, library, placements, etc.)
using classic NLP preprocessing, TF-IDF feature extraction, and a
trained intent-classification model — built as a second-year college
ML/NLP course project.

## Features

- Intent classification trained on a hand-built dataset (16 intents, 150+ example questions)
- Full NLP preprocessing pipeline: cleaning, tokenization, stopword handling, lemmatization
- TF-IDF vectorization for turning text into numeric features
- 3 classifiers trained and compared: Multinomial Naive Bayes, Logistic Regression, Linear SVM — best one auto-selected by F1-score
- Confidence-based fallback response for unrecognized questions
- SQLite database logging every chat (question, predicted intent, response, confidence, feedback, timestamp)
- Streamlit chat interface with sidebar statistics and a "clear chat" option

## Technology Stack

| Layer            | Tool                          | Why |
|-------------------|-------------------------------|-----|
| NLP preprocessing | NLTK                          | Beginner-friendly, well documented, standard for coursework |
| Feature extraction| scikit-learn `TfidfVectorizer`| Simple, explainable, doesn't need GPU/deep learning |
| ML models         | scikit-learn (NB, LogReg, SVM)| Classic, interpretable classifiers suitable for a small dataset |
| Database          | SQLite (`sqlite3`)            | Zero-setup, file-based, matches basic SQL knowledge |
| Frontend          | Streamlit                     | Fast to build a chat UI in pure Python, no HTML/JS needed |
| Model persistence | Joblib                        | Standard way to save/load scikit-learn models |

## Architecture

```
User Question
     |
     v
Text Preprocessing (utils/preprocessing.py)
   lowercase -> remove punctuation -> tokenize -> remove stopwords -> lemmatize
     |
     v
TF-IDF Vectorization (models/tfidf_vectorizer.pkl)
     |
     v
Trained Intent Classifier (models/intent_model.pkl)
     |
     v
Predicted Intent + Confidence Score
     |
     v
Response Retrieval (data/intents.json) --- or fallback if confidence is low
     |
     v
Displayed in Streamlit chat UI + logged to SQLite (database.py)
```

## Project Structure

```
student-support-chatbot/
├── app.py                     # Streamlit UI - entry point
├── train_model.py             # Builds dataset, trains & compares models, saves best
├── database.py                # SQLite schema + insert/select helper functions
├── data/
│   ├── intents.json           # Source of truth: intents, example questions, responses
│   └── training_data.csv      # Flat CSV generated from intents.json by train_model.py
├── models/
│   ├── intent_model.pkl       # Best trained classifier
│   ├── tfidf_vectorizer.pkl   # Fitted TF-IDF vectorizer
│   └── label_encoder.pkl      # Maps intent names <-> numeric labels
├── utils/
│   ├── preprocessing.py       # Shared NLP cleaning pipeline
│   └── chatbot.py             # Loads model, predicts intent, returns a response
├── database/
│   └── chatbot.db             # SQLite database file (created on first run)
├── notebooks/
│   └── model_experiments.ipynb# Optional: exploratory model comparison notebook
├── screenshots/                # For your project report
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation (macOS + VS Code)

```bash
# 1. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt
```

## Train the Model

```bash
python train_model.py
```

This builds `data/training_data.csv` from `data/intents.json`, trains
and compares 3 classifiers, and saves the best one to `models/`.

## Run the Chatbot

```bash
streamlit run app.py
```

This opens the chat interface in your browser (usually `http://localhost:8501`).

## Future Improvements

- Connect to a real college database instead of sample data
- Add multilingual support (Hindi + English)
- Use word embeddings (Word2Vec/GloVe) instead of TF-IDF for richer features
- Add an LLM-based fallback layer for open-ended questions the intent model can't classify (kept out of the core project so the ML/NLP coursework requirement is clearly demonstrated)
- Add user authentication so each student sees personalized info (fees due, attendance %)

## Author

`<Your Name>` — `<Enrollment Number>` — `<College Name>` — `<Department>`
