from flask import Flask, render_template, request
import pickle
import pandas as pd
import re
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

app = Flask(__name__)

# ==============================
# 🔄 AUTO RELOAD (IMPORTANT FOR UI)
# ==============================
app.config['TEMPLATES_AUTO_RELOAD'] = True

# ==============================
# 📦 LOAD MODEL
# ==============================
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# ==============================
# 📊 LOAD DATA
# ==============================
fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")

fake['label'] = 0
true['label'] = 1

data = pd.concat([fake, true], ignore_index=True)

# ==============================
# 📈 BASIC STATS
# ==============================
total_news = len(data)
fake_count = len(fake)
real_count = len(true)

# ==============================
# 🧹 TEXT CLEANING
# ==============================
def clean_text(text):
    text = str(text).lower()
    text = re.sub('[^a-zA-Z]', ' ', text)
    return text

# ==============================
# 📊 MODEL EVALUATION
# ==============================
def evaluate_model():
    if len(data) == 0:
        return 0, 0, 0, 0, {"tn":0,"fp":0,"fn":0,"tp":0}

    X = vectorizer.transform(data['text'].apply(clean_text))
    y_true = data['label']
    y_pred = model.predict(X)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    cm = confusion_matrix(y_true, y_pred)

    cm_data = {
        "tn": int(cm[0][0]),
        "fp": int(cm[0][1]),
        "fn": int(cm[1][0]),
        "tp": int(cm[1][1])
    }

    return acc, prec, rec, f1, cm_data

# ==============================
# 🏠 HOME ROUTE
# ==============================
@app.route('/')
def home():
    acc, prec, rec, f1, cm = evaluate_model()

    return render_template(
        "index.html",

        # Stats
        total=total_news,
        fake=fake_count,
        real=real_count,

        # Metrics
        accuracy=round(acc * 100, 2),
        precision=round(prec * 100, 2),
        recall=round(rec * 100, 2),
        f1_score=round(f1 * 100, 2),

        # Chart
        chart_data={
            "fake": fake_count,
            "real": real_count
        },

        # Default Prediction (IMPORTANT FOR UI STABILITY)
        prediction_text=None,
        confidence=0,
        news_text="",
        prob_fake=0,
        prob_real=0,

        # Confusion Matrix
        cm=cm
    )

# ==============================
# 🔮 PREDICT ROUTE
# ==============================
@app.route('/predict', methods=['POST'])
def predict():
    news = request.form.get('news', '')

    # Handle empty input (important for demo)
    if news.strip() == "":
        acc, prec, rec, f1, cm = evaluate_model()

        return render_template(
            "index.html",
            prediction_text="⚠️ Please enter some news text",
            confidence=0,
            news_text="",

            total=total_news,
            fake=fake_count,
            real=real_count,

            accuracy=round(acc * 100, 2),
            precision=round(prec * 100, 2),
            recall=round(rec * 100, 2),
            f1_score=round(f1 * 100, 2),

            chart_data={
                "fake": fake_count,
                "real": real_count
            },

            prob_fake=0,
            prob_real=0,
            cm=cm
        )

    # Clean + Transform
    cleaned = clean_text(news)
    vectorized = vectorizer.transform([cleaned])

    # Predict
    prob = model.predict_proba(vectorized)[0]

    if prob[1] > prob[0]:
        result = "Real News ✅"
        confidence = prob[1]
    else:
        result = "Fake News ❌"
        confidence = prob[0]

    # Metrics again (for dashboard consistency)
    acc, prec, rec, f1, cm = evaluate_model()

    return render_template(
        "index.html",

        # Prediction Output
        prediction_text=result,
        confidence=round(confidence * 100, 2),
        news_text=news,

        prob_fake=round(prob[0] * 100, 2),
        prob_real=round(prob[1] * 100, 2),

        # Stats
        total=total_news,
        fake=fake_count,
        real=real_count,

        # Metrics
        accuracy=round(acc * 100, 2),
        precision=round(prec * 100, 2),
        recall=round(rec * 100, 2),
        f1_score=round(f1 * 100, 2),

        # Chart
        chart_data={
            "fake": fake_count,
            "real": real_count
        },

        # Confusion Matrix
        cm=cm
    )

# ==============================
# 🚀 RUN SERVER
# ==============================
if __name__ == "__main__":
    app.run(debug=True)
