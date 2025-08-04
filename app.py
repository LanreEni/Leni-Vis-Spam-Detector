from flask import Flask, render_template, request
import re, string, pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

app = Flask(__name__)

# Load model and tokenizer
model = load_model("spam_model_lstm.h5")
with open("tokenizer_lstm.pkl", "rb") as f:
    tokenizer = pickle.load(f)

max_len = 100

# Clean text function
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(f"[{string.punctuation}]", "", text)
    return text.strip()

# Predict function
def predict_message(message):
    cleaned = clean_text(message)
    seq = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(seq, maxlen=max_len)
    pred = model.predict(padded)[0][0]
    label = "SPAM🚫" if pred >= 0.5 else "Not Spam✅"
    return label, pred

# Routes
@app.route('/', methods=['GET', 'POST'])
def home():
    result = None
    score = None
    message = None
    if request.method == 'POST':
        message = request.form['message']
        result, score = predict_message(message)
    return render_template('index.html', result=result, score=score, message=message)

if __name__ == '__main__':
    app.run(debug=True)
