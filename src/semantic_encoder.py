from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import SemanticEncoderConfig

try:  # pragma: no cover - optional dependency
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover - optional dependency
    SentenceTransformer = None


TFIDF_TOKEN_PATTERN = r"(?u)\b\w+\b"
_TFIDF_TOKEN_RE = re.compile(TFIDF_TOKEN_PATTERN)
_EMPTY_TEXT_TOKEN = "emptytoken"


def safe_tfidf_documents(texts: Sequence[str]) -> List[str]:
    documents: List[str] = []
    for text in texts:
        document = str(text).strip()
        documents.append(document if _TFIDF_TOKEN_RE.search(document) else _EMPTY_TEXT_TOKEN)
    return documents


@dataclass
class SemanticEncodingResult:
    embeddings: np.ndarray
    backend: str


class SemanticEncoder:
    def __init__(self, config: SemanticEncoderConfig):
        self.config = config
        self._model = None
        self._resolved_backend: str | None = None

    def _lazy_init(self) -> str:
        if self._resolved_backend is not None:
            return self._resolved_backend
        if self._model is not None:
            self._resolved_backend = "sentence_transformer"
            return self._resolved_backend
        if self.config.backend == "tfidf":
            self._resolved_backend = "tfidf"
            return self._resolved_backend
        if SentenceTransformer is None:
            self._resolved_backend = "tfidf"
            return self._resolved_backend
        backend = self.config.backend
        if backend in {"auto", "sentence_transformer"}:
            try:
                self._model = SentenceTransformer(
                    self.config.model_name,
                    cache_folder=self.config.cache_dir,
                    device=self.config.device,
                )
                self._resolved_backend = "sentence_transformer"
                return self._resolved_backend
            except Exception:
                if backend == "sentence_transformer":
                    raise
                self._model = None
                self._resolved_backend = "tfidf"
                return self._resolved_backend
        self._resolved_backend = "tfidf"
        return self._resolved_backend

    def encode(self, texts: Sequence[str]) -> SemanticEncodingResult:
        backend = self._lazy_init()
        if backend == "sentence_transformer":
            assert self._model is not None
            embeddings = self._model.encode(
                list(texts),
                batch_size=self.config.batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return SemanticEncodingResult(embeddings=np.asarray(embeddings), backend=backend)

        documents = safe_tfidf_documents(texts)
        if not documents:
            return SemanticEncodingResult(embeddings=np.zeros((0, 1), dtype=float), backend="tfidf")
        vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), token_pattern=TFIDF_TOKEN_PATTERN)
        matrix = vectorizer.fit_transform(documents)
        return SemanticEncodingResult(embeddings=matrix.toarray(), backend="tfidf")

    def centroid_select(self, texts: Sequence[str]) -> tuple[int, List[float]]:
        encoded = self.encode(texts)
        embeddings = encoded.embeddings
        if len(embeddings) == 1:
            return 0, [1.0]
        centroid = embeddings.mean(axis=0, keepdims=True)
        similarities = cosine_similarity(embeddings, centroid).reshape(-1)
        best_index = int(similarities.argmax())
        return best_index, [float(score) for score in similarities]

    def similarity_batch(self, predictions: Sequence[str], reference: str) -> List[float]:
        if not predictions:
            return []
        encoded = self.encode([*predictions, reference])
        pred_vectors = encoded.embeddings[:-1]
        ref_vector = encoded.embeddings[-1].reshape(1, -1)
        similarities = cosine_similarity(pred_vectors, ref_vector).reshape(-1)
        return [float(max(score, 0.0)) for score in similarities]

    def pairwise_similarity(self, left: Iterable[str], right: Iterable[str]) -> np.ndarray:
        left_items = list(left)
        right_items = list(right)
        if not left_items or not right_items:
            return np.zeros((len(left_items), len(right_items)))
        texts = [*left_items, *right_items]
        encoded = self.encode(texts).embeddings
        split = len(left_items)
        left_vectors = encoded[:split]
        right_vectors = encoded[split:]
        if len(left_vectors) == 0 or len(right_vectors) == 0:
            return np.zeros((len(left_vectors), len(right_vectors)))
        return cosine_similarity(left_vectors, right_vectors)
