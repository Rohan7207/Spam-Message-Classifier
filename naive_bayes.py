
import numpy as np


class MultinomialNaiveBayes:
    def __init__(self, alpha=0.5):
        self.alpha = alpha
        self.classes = None
        self.class_log_prior = None
        self.feature_log_prob = None

    def fit(self, X, y):
        self.classes = np.unique(y)

        n_samples, n_features = X.shape
        self.class_log_prior = np.zeros(len(self.classes))
        self.feature_log_prob = np.zeros(
            (len(self.classes), n_features)
        )

        for index, label in enumerate(self.classes):
            X_class = X[y == label]

            self.class_log_prior[index] = np.log(
                len(X_class) / n_samples
            )

            feature_count = X_class.sum(axis=0)

            smoothed_count = feature_count + self.alpha
            total_count = smoothed_count.sum()

            self.feature_log_prob[index] = np.log(
                smoothed_count / total_count
            )

        return self

    def predict_log_proba(self, X):
        scores = (
            X @ self.feature_log_prob.T
            + self.class_log_prior
        )

        max_scores = np.max(scores, axis=1, keepdims=True)

        log_sum_exp = max_scores + np.log(
            np.exp(scores - max_scores).sum(axis=1, keepdims=True)
        )

        return scores - log_sum_exp

    def predict_proba(self, X):
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        scores = (
            X @ self.feature_log_prob.T
            + self.class_log_prior
        )

        return self.classes[np.argmax(scores, axis=1)]
