
import re
import numpy as np
from collections import Counter


class TFIDFVectorizer:
    def __init__(
        self,
        ngram_range=(1, 2),
        min_df=3,
        max_features=12000
    ):
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_features = max_features
        self.vocabulary = {}
        self.idf = None

    def tokenize(self, text):
        return re.findall(r"\b[a-zA-Z]+\b", str(text).lower())

    def get_ngrams(self, text):
        tokens = self.tokenize(text)
        features = []

        for n in range(self.ngram_range[0], self.ngram_range[1] + 1):
            features.extend(
                " ".join(tokens[i:i + n])
                for i in range(len(tokens) - n + 1)
            )

        return features

    def fit(self, texts):
        document_frequency = Counter()

        for text in texts:
            features = self.get_ngrams(text)
            document_frequency.update(set(features))

        filtered_words = [
            (word, count)
            for word, count in document_frequency.items()
            if count >= self.min_df
        ]

        filtered_words.sort(key=lambda item: item[1], reverse=True)

        if self.max_features is not None:
            filtered_words = filtered_words[:self.max_features]

        self.vocabulary = {
            word: index
            for index, (word, _) in enumerate(filtered_words)
        }

        total_documents = len(texts)

        self.idf = np.zeros(len(self.vocabulary), dtype=np.float32)

        for word, index in self.vocabulary.items():
            self.idf[index] = (
                np.log(
                    (1 + total_documents) /
                    (1 + document_frequency[word])
                ) + 1
            )

        return self

    def transform(self, texts):
        matrix = np.zeros(
            (len(texts), len(self.vocabulary)),
            dtype=np.float32
        )

        for row, text in enumerate(texts):
            counts = Counter(self.get_ngrams(text))
            total = sum(counts.values())

            if total == 0:
                continue

            for word, count in counts.items():
                index = self.vocabulary.get(word)

                if index is not None:
                    tf = count / total
                    matrix[row, index] = tf * self.idf[index]

            norm = np.linalg.norm(matrix[row])

            if norm > 0:
                matrix[row] /= norm

        return matrix

    def fit_transform(self, texts):
        self.fit(texts)
        return self.transform(texts)
