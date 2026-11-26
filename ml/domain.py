"""Domain guard: does a snippet look like the code the classifier was trained on?

The classifier is only trustworthy on code that resembles its training data
(competitive-programming style submissions and short ChatGPT programs). On
other code it is confidently wrong: it flags >99% of human-written Python
standard-library functions as AI (see reports/robustness.json).

The guard embeds code as character 3-5-gram TF-IDF, compresses it with SVD and
measures the mean cosine similarity to the k nearest training snippets. If that
similarity is below the 5th percentile of held-out in-distribution snippets,
the input is outside the training domain and the app says so instead of
presenting a verdict.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


@dataclass
class DomainCheck:
    similarity: float
    threshold: float

    @property
    def in_domain(self) -> bool:
        return self.similarity >= self.threshold


class DomainGuard:
    def __init__(self, max_features: int = 5000, dims: int = 128, k: int = 5, percentile: float = 5.0, seed: int = 42):
        self.max_features, self.dims, self.k, self.percentile, self.seed = max_features, dims, k, percentile, seed
        self.threshold: float | None = None

    def fit(self, reference_texts, calibration_texts) -> "DomainGuard":
        """``reference_texts``: training snippets. ``calibration_texts``: held-out in-domain snippets."""
        self.vec_ = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=self.max_features,
                                    sublinear_tf=True, dtype=np.float32)
        X = self.vec_.fit_transform(reference_texts)
        self.vec_.stop_words_ = None  # large and not needed for transform
        self.svd_ = TruncatedSVD(self.dims, random_state=self.seed).fit(X)
        self.svd_.components_ = self.svd_.components_.astype(np.float32)
        self.ref_ = normalize(self.svd_.transform(X)).astype(np.float16)
        self.threshold = float(np.percentile(self.similarity(calibration_texts), self.percentile))
        return self

    def similarity(self, texts) -> np.ndarray:
        q = normalize(self.svd_.transform(self.vec_.transform(list(texts)))).astype(np.float32)
        s = q @ self.ref_.astype(np.float32).T
        s.sort(axis=1)
        return s[:, -self.k:].mean(axis=1)

    def check(self, text: str) -> DomainCheck:
        return DomainCheck(similarity=round(float(self.similarity([text])[0]), 4), threshold=round(self.threshold, 4))
