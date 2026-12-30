
import os
import joblib
import numpy as np
import pandas as pd

from text_vectorizer import TFIDFVectorizer
from naive_bayes import MultinomialNaiveBayes


RANDOM_STATE = 42
TEST_SIZE = 0.20


def stratified_split(X, y, test_size=0.20, random_state=42):
    rng = np.random.default_rng(random_state)

    train_indices = []
    test_indices = []

    for label in np.unique(y):
        indices = np.where(y == label)[0]
        rng.shuffle(indices)

        test_count = int(len(indices) * test_size)

        test_indices.extend(indices[:test_count])
        train_indices.extend(indices[test_count:])

    train_indices = np.array(train_indices)
    test_indices = np.array(test_indices)

    rng.shuffle(train_indices)
    rng.shuffle(test_indices)

    return (
        X[train_indices],
        X[test_indices],
        y[train_indices],
        y[test_indices]
    )


def calculate_metrics(y_true, y_pred):
    cm = np.zeros((2, 2), dtype=int)

    for actual, predicted in zip(y_true, y_pred):
        cm[int(actual), int(predicted)] += 1

    tn, fp = cm[0, 0], cm[0, 1]
    fn, tp = cm[1, 0], cm[1, 1]

    accuracy = (tn + tp) / len(y_true)
    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) else 0
    )

    return cm, accuracy, precision, recall, f1


def main():
    print("\n========== EMAIL SPAM CLASSIFIER TRAINING ==========")

    df = pd.read_csv("data/enron_spam_data.csv")

    df["Subject"] = df["Subject"].fillna("").astype(str)
    df["Message"] = df["Message"].fillna("").astype(str)

    df["email_content"] = (
        "Subject: " + df["Subject"] + " " + df["Message"]
    ).str.strip()

    df = df[df["email_content"].str.strip() != ""]
    df = df.drop_duplicates(subset="email_content")

    df["Spam/Ham"] = df["Spam/Ham"].str.lower().str.strip()
    df = df[df["Spam/Ham"].isin(["ham", "spam"])]

    X_text = df["email_content"].tolist()
    y = df["Spam/Ham"].map({"ham": 0, "spam": 1}).to_numpy()

    print("\nDataset size:", len(df))
    print("Ham emails:", np.sum(y == 0))
    print("Spam emails:", np.sum(y == 1))

    # Split before fitting the vectorizer to avoid data leakage.
    indices = np.arange(len(X_text))
    dummy = np.zeros(len(indices))

    train_indices = []
    test_indices = []

    rng = np.random.default_rng(RANDOM_STATE)

    for label in np.unique(y):
        class_indices = indices[y == label]
        rng.shuffle(class_indices)

        test_count = int(len(class_indices) * TEST_SIZE)

        test_indices.extend(class_indices[:test_count])
        train_indices.extend(class_indices[test_count:])

    train_indices = np.array(train_indices)
    test_indices = np.array(test_indices)

    X_train_text = [X_text[i] for i in train_indices]
    X_test_text = [X_text[i] for i in test_indices]

    y_train = y[train_indices]
    y_test = y[test_indices]

    print("\nTraining vectorizer...")
    vectorizer = TFIDFVectorizer(
        ngram_range=(1, 2),
        min_df=3,
        max_features=12000
    )

    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    print("Vocabulary size:", len(vectorizer.vocabulary))
    print("Training matrix:", X_train.shape)
    print("Testing matrix:", X_test.shape)

    print("\nTraining Naive Bayes model...")
    model = MultinomialNaiveBayes(alpha=0.5)
    model.fit(X_train, y_train)

    print("\nEvaluating model...")
    predictions = model.predict(X_test)

    cm, accuracy, precision, recall, f1 = calculate_metrics(
        y_test, predictions
    )

    print("\n========== EMAIL CLASSIFIER RESULTS ==========")
    print(f"Accuracy:  {accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall:    {recall * 100:.2f}%")
    print(f"F1 Score:  {f1 * 100:.2f}%")

    print("\nConfusion Matrix:")
    print("                 Predicted Ham  Predicted Spam")
    print(f"Actual Ham       {cm[0, 0]:12d}  {cm[0, 1]:14d}")
    print(f"Actual Spam      {cm[1, 0]:12d}  {cm[1, 1]:14d}")

    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    joblib.dump(
        {
            "model": model,
            "vectorizer": vectorizer,
            "model_type": "email",
            "dataset": "Enron Spam Dataset",
            "labels": {0: "ham", 1: "spam"}
        },
        "models/email_spam_classifier.joblib"
    )

    print("\nSaved: models/email_spam_classifier.joblib")
    print("\n================================================")


if __name__ == "__main__":
    main()
