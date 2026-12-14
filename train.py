"""Step 2: Train, evaluate, compare and save the best model."""
import os
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             classification_report, confusion_matrix, ConfusionMatrixDisplay)
from utils import clean_text

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

# ---------------- 1. LOAD DATA ----------------
# Source: https://www.kaggle.com/datasets/shivamkushwaha/bbc-full-text-document-classification
df = pd.read_csv("bbc_news.csv")
print("Input column : text\nTarget column: category\n")

# ---------------- 2. DATASET INFO ----------------
print("Shape:", df.shape)
df.info()
print("\nClass distribution:\n", df["category"].value_counts())
print("\nMissing values:\n", df.isnull().sum())
dups = df.duplicated(subset="text").sum()
print("\nDuplicate records:", dups)

df["category"].value_counts().plot(kind="bar", color="steelblue", title="Class Distribution")
plt.ylabel("Articles"); plt.tight_layout()
plt.savefig("results/class_distribution.png"); plt.close()

df = df.dropna().drop_duplicates(subset="text").reset_index(drop=True)
print("Shape after removing duplicates:", df.shape)

# ---------------- 3. PREPROCESSING ----------------
df["clean_text"] = df["text"].apply(clean_text)
print("\nOriginal :", df["text"][0][:150].replace("\n", " "))
print("Cleaned  :", df["clean_text"][0][:150])

# ---------------- 4. SPLIT + TF-IDF ----------------
X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"], df["category"], test_size=0.2,
    stratify=df["category"], random_state=42)

vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), sublinear_tf=True)
Xtr = vectorizer.fit_transform(X_train)
Xte = vectorizer.transform(X_test)
print("\nTF-IDF matrix:", Xtr.shape)

# ---------------- 5. TRAIN + EVALUATE ----------------
models = {
    "Multinomial Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000, C=10),
    "Linear SVM": LinearSVC(),
}
labels = sorted(df["category"].unique())
rows, fitted = [], {}

for name, model in models.items():
    model.fit(Xtr, y_train)
    pred = model.predict(Xte)
    fitted[name] = model
    rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, average="weighted"),
        "Recall": recall_score(y_test, pred, average="weighted"),
        "F1-score": f1_score(y_test, pred, average="weighted"),
    })
    print(f"\n=========== {name} ===========")
    print(classification_report(y_test, pred))
    cm = confusion_matrix(y_test, pred, labels=labels)
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(cmap="Blues", xticks_rotation=30)
    plt.title(f"Confusion Matrix - {name}"); plt.tight_layout()
    plt.savefig(f"results/cm_{name.replace(' ', '_')}.png"); plt.close()

# ---------------- 6. COMPARE + SAVE BEST ----------------
results = pd.DataFrame(rows).sort_values("F1-score", ascending=False).reset_index(drop=True)
print("\n", results.round(4).to_string(index=False))
results.to_csv("results/model_comparison.csv", index=False)

best_name = results.loc[0, "Model"]
print("\nBest model:", best_name)
joblib.dump(fitted[best_name], "models/model.pkl")
joblib.dump(vectorizer, "models/vectorizer.pkl")
print("Saved models/model.pkl and models/vectorizer.pkl")
