SpamShield AI — SMS spam detection using RNN, NLP and Flask.

An SMS spam detection web app. Paste any text message and a trained recurrent neural network (RNN) classifies it as **SPAM** or **HAM** (legitimate), with a confidence score and a short explanation.
Built with Flask, NumPy and a Keras SimpleRNN. Ready to deploy on Render.

## Live Demo
[Try SpamShield AI](https://rnnmodel-project.onrender.com/)

## Features
- **Detect SMS:** paste any message and get a Spam / Ham result, confidence gauge, confidence level (High / Medium / Low), the words that influenced the result, and a timestamp.
- **Dashboard:** welcome banner, live statistics, a quick analyzer and the five most recent predictions.
- **Prediction History:** search, spam/ham filter, date range, sort, pagination, view full message, delete one record, clear all (with confirmation) and CSV export.
- **Analytics:** spam vs ham distribution, daily trend, confidence statistics and recent activity, all calculated from your real history.
- **About Model:** preprocessing steps, architecture and real evaluation metrics.
- **Settings:** display name, light/dark theme, reduced animations, rows per page, export and clear history.
- **Logout:** ends the browser session and erases the history saved for it.
- Responsive layout with a mobile menu, and a light/dark theme remembered in the browser.

## Project structure

```
your-repo/
├── app.py            # Flask backend + embedded HTML, CSS and JavaScript
├── requirements.txt  # Python dependencies
├── rnnmodel.pkl      # Your trained Keras SimpleRNN model
├── tokenizer.pkl     # The Keras Tokenizer used during training
└── README.md
```

`rnnmodel.pkl` and `tokenizer.pkl` must sit in the same folder as `app.py`.

## How it works
TensorFlow is **not** required. Both pickles are read with a restricted unpickler, the weights are taken from the saved Keras archive, and the forward pass (Embedding, SimpleRNN with tanh, Dense with sigmoid) runs in NumPy. The output matches Keras to about 1e-6, and the memory footprint stays small enough for Render's free tier.

**Preprocessing (identical to training):**
1. Convert the text to lowercase.
2. Remove Keras default punctuation and split on spaces.
3. Map each word to an integer with the saved tokenizer (top 5,000 words; unknown words are dropped).
4. Keep the last 50 word ids and pad shorter messages with zeros at the front.

**Model:** Embedding (5,000 x 32), SimpleRNN (32 units, tanh), Dense (1 unit, sigmoid), 162,113 parameters. A message is SPAM when the output probability is 0.5 or higher. Confidence is the probability of the predicted class.


## Model evaluation
Reported evaluation on the public SMS Spam Collection (5,171 unique messages, threshold 0.5):

| Metric | Value |
|---|---|
| Accuracy | 99.28% |
| Precision | 99.04% |
| Recall | 95.25% |
| F1-score | 97.11% |

**Evaluation caveat:** The training/test split is not documented in this repository, so these results should not be interpreted as independently verified held-out test performance. The displayed confidence is a model score, not a guarantee that a message is safe.

## Privacy and limits
- Each browser gets a random session id (cookie). Its history is private to that session, and records older than 30 days are deleted.
- Up to 500 predictions are kept per session. Messages are limited to 1,000 characters.
- Only the last 50 recognised words of a message are used by the model.
- The model works on English text. A message with no recognised words is rejected with an error.
- Like any classifier, it can be wrong. For example, some phishing-style messages may be scored as HAM with low confidence.

## Tech stack

Python, Flask, Gunicorn, NumPy, h5py, SQLite, and plain HTML, CSS and JavaScript (no frontend framework).
