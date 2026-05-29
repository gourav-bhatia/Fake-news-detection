import pandas as pd
import numpy as np
import re
import pickle
import tkinter as tk
from tkinter import messagebox
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# =========================
# 1. LOAD DATASET
# =========================
fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")

fake["label"] = 0
true["label"] = 1

data = pd.concat([fake, true])
data = data.sample(frac=1)

# Use only some data for speed (optional)
data = data.head(10000)

# =========================
# 2. CLEAN TEXT
# =========================
def clean_text(text):
    text = str(text)
    text = text.lower()
    text = re.sub('[^a-zA-Z]', ' ', text)
    return text

data["text"] = data["text"].apply(clean_text)

# =========================
# 3. SPLIT DATA
# =========================
X = data["text"]
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# =========================
# 4. TF-IDF
# =========================
vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# =========================
# 5. TRAIN MODEL
# =========================
model = LogisticRegression()
model.fit(X_train_vec, y_train)

accuracy = model.score(X_test_vec, y_test)
print("Model Accuracy:", accuracy)

# =========================
# 6. PREDICTION FUNCTION
# =========================
def predict_news():
    news = entry.get("1.0", tk.END)

    if news.strip() == "":
        messagebox.showwarning("Warning", "Please enter news text!")
        return

    cleaned = clean_text(news)
    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)[0]

    if prediction == 0:
        result_label.config(text="Fake News ❌", fg="red")
    else:
        result_label.config(text="Real News ✅", fg="green")

# =========================
# 7. GUI DESIGN
# =========================
root = tk.Tk()
root.title("Fake News Detector")
root.geometry("600x400")

title = tk.Label(root, text="Fake News Detection System", font=("Arial", 16, "bold"))
title.pack(pady=10)

entry = tk.Text(root, height=10, width=60)
entry.pack(pady=10)

check_btn = tk.Button(root, text="Check News", command=predict_news, bg="blue", fg="white")
check_btn.pack(pady=5)

result_label = tk.Label(root, text="", font=("Arial", 14))
result_label.pack(pady=10)

accuracy_label = tk.Label(root, text=f"Model Accuracy: {round(accuracy*100,2)}%", font=("Arial", 10))
accuracy_label.pack()

root.mainloop()
