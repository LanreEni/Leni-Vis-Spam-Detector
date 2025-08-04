import re
import string
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load saved LSTM model and tokenizer
model = load_model("spam_model_lstm.h5")

with open("tokenizer_lstm.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# Define parameters
max_len = 100  # Must match what was used during training

# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(f"[{string.punctuation}]", "", text)
    return text.strip()

# Real-time prediction loop
print("\n📨 Message Spam Detector\nType 'exit' to quit.\n")
while True:
    message = input("📩 Enter a message: ")
    if message.lower() == 'exit':
        print("👋 Goodbye!")
        break

    cleaned = clean_text(message)
    seq = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(seq, maxlen=max_len)

    prediction = model.predict(padded)[0][0]

    label = "🚫 SPAM" if prediction >= 0.5 else "✅ HAM"
    print(f"\n🔎 Prediction: {label} ({prediction:.4f})\n")
