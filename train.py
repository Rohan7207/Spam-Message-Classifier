
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

from collections import Counter
from text_vectorizer import TFIDFVectorizer
from naive_bayes import MultinomialNaiveBayes


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "SMSSpamCollection"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


# 1. Load dataset
df = pd.read_csv(
    DATA_PATH,
    sep="\t",
    header=None,
    names=["label", "message"],
    encoding="utf-8",
)

df.dropna(inplace=True)
df.drop_duplicates(subset="message", inplace=True)

df["label"] = df["label"].map({"ham": 0, "spam": 1})
df.dropna(subset=["label"], inplace=True)
df["label"] = df["label"].astype(int)

X = df["message"].tolist()
y = df["label"].to_numpy()

print("Dataset loaded successfully!")
print(f"Total messages: {len(df)}")
print("\nClass distribution:")
print(df["label"].value_counts().rename({0: "Ham", 1: "Spam"}))


# 2. Stratified train/test split
def stratified_split(X, y, test_size=0.20, random_state=42):
    rng = np.random.default_rng(random_state)

    train_indices = []
    test_indices = []

    for label in np.unique(y):
        indices = np.where(y == label)[0]
        rng.shuffle(indices)

        test_count = int(round(len(indices) * test_size))

        test_indices.extend(indices[:test_count])
        train_indices.extend(indices[test_count:])

    train_indices = np.array(train_indices)
    test_indices = np.array(test_indices)

    rng.shuffle(train_indices)
    rng.shuffle(test_indices)

    return (
        [X[i] for i in train_indices],
        [X[i] for i in test_indices],
        y[train_indices],
        y[test_indices],
    )


X_train, X_test, y_train, y_test = stratified_split(X, y)

print(f"\nTraining samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")


# 3. TF-IDF
print("\nBuilding TF-IDF features...")

vectorizer = TFIDFVectorizer(
    ngram_range=(1, 2),
    min_df=2,
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print(f"Vocabulary size: {len(vectorizer.vocabulary)}")


# 4. Train Naive Bayes
print("\nTraining Multinomial Naive Bayes...")

classifier = MultinomialNaiveBayes(alpha=0.5)
classifier.fit(X_train_tfidf, y_train)


# 5. Evaluation
y_pred = classifier.predict(X_test_tfidf)


def calculate_metrics(y_true, y_pred):
    cm = np.zeros((2, 2), dtype=int)

    for actual, predicted in zip(y_true, y_pred):
        cm[actual, predicted] += 1

    accuracy = np.trace(cm) / cm.sum()

    report = {}

    for index, label in enumerate(["Ham", "Spam"]):
        tp = cm[index, index]
        fp = cm[:, index].sum() - tp
        fn = cm[index, :].sum() - tp
        support = cm[index, :].sum()

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        report[label] = {
            "precision": precision,
            "recall": recall,
            "f1-score": f1,
            "support": support,
        }

    return accuracy, cm, report


accuracy, cm, report = calculate_metrics(y_test, y_pred)

print("\n========== MODEL EVALUATION ==========")
print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(f"{'Class':<10}{'Precision':>12}{'Recall':>12}{'F1-score':>12}{'Support':>10}")

for label, metrics in report.items():
    print(
        f"{label:<10}"
        f"{metrics['precision']:>12.4f}"
        f"{metrics['recall']:>12.4f}"
        f"{metrics['f1-score']:>12.4f}"
        f"{metrics['support']:>10}"
    )


# 6. Save confusion matrix
plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Ham", "Spam"],
    yticklabels=["Ham", "Spam"],
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Spam Classifier - Confusion Matrix")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=300)
plt.close()


# 7. Save model
joblib.dump(
    {
        "vectorizer": vectorizer,
        "classifier": classifier,
    },
    MODEL_DIR / "spam_classifier.joblib",
)

print("\nModel and vectorizer saved successfully!")


# 8. Sample predictions
print("\n========== SAMPLE PREDICTIONS ==========")

samples = [
    "Congratulations! You have won a free prize. Call now!",
    "Hey, are we meeting for lunch today?",
]

sample_features = vectorizer.transform(samples)
sample_predictions = classifier.predict(sample_features)

for message, prediction in zip(samples, sample_predictions):
    label = "SPAM" if prediction == 1 else "HAM"
    print(f"\nMessage: {message}")
    print(f"Prediction: {label}")

print("\nTraining completed!")
