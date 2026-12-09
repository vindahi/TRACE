from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import PseudoLabelConfig
from .rewards import canonical_answer
from .semantic_encoder import SemanticEncoder, TFIDF_TOKEN_PATTERN, safe_tfidf_documents
from .types import QueryProfile


@dataclass
class PseudoLabelResult:
    best_index: int
    label: str
    scores: List[float]
    canonical_label: str
    confidence: float
    top_count: int
    second_count: int
    margin: int
    high_confidence: bool
    distribution: Dict[str, int]


def _safe_answers(answers: List[str]) -> List[str]:
    cleaned = [answer.strip() or "<empty>" for answer in answers]
    return cleaned if cleaned else ["<empty>"]


def select_pseudo_label(answers: List[str]) -> Tuple[int, str, List[float]]:
    cleaned = _safe_answers(answers)
    if len(cleaned) == 1:
        return 0, cleaned[0], [1.0]
    vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), token_pattern=TFIDF_TOKEN_PATTERN)
    matrix = vectorizer.fit_transform(safe_tfidf_documents(cleaned))
    centroid = np.asarray(matrix.mean(axis=0))
    similarities = cosine_similarity(matrix, centroid).reshape(-1)
    best_index = int(similarities.argmax())
    return best_index, cleaned[best_index], [float(score) for score in similarities]


def select_pseudo_label_with_encoder(answers: List[str], encoder: SemanticEncoder) -> Tuple[int, str, List[float]]:
    cleaned = _safe_answers(answers)
    if len(cleaned) == 1:
        return 0, cleaned[0], [1.0]
    best_index, similarities = encoder.centroid_select(cleaned)
    return best_index, cleaned[best_index], similarities


def consensus_admissible(
    canonical_label: str,
    distribution: Dict[str, int],
    profile: QueryProfile,
    config: PseudoLabelConfig,
) -> bool:
    ranked = sorted(distribution.items(), key=lambda item: item[1], reverse=True)
    top_label, top_count = ranked[0] if ranked else ("", 0)
    second_count = ranked[1][1] if len(ranked) > 1 else 0
    min_votes = config.open_min_votes
    if profile.question_type == "closed":
        min_votes = (
            config.abnormality_closed_min_votes
            if profile.content_type_hint == "abnormality"
            else config.closed_min_votes
        )
    return bool(
        canonical_label == top_label
        and top_count >= min_votes
        and top_count - second_count >= config.min_vote_margin
    )


def select_pseudo_label_with_confidence(
    answers: List[str],
    profile: QueryProfile,
    config: PseudoLabelConfig,
    encoder: SemanticEncoder | None = None,
) -> PseudoLabelResult:
    cleaned = _safe_answers(answers)
    if encoder is None:
        best_index, label, scores = select_pseudo_label(cleaned)
    else:
        best_index, label, scores = select_pseudo_label_with_encoder(cleaned, encoder)

    distribution: Dict[str, int] = {}
    for answer in cleaned:
        canonical = canonical_answer(
            answer,
            profile.question_type,
            answer_style=profile.answer_style,
            content_type=profile.content_type_hint,
        )
        distribution[canonical] = distribution.get(canonical, 0) + 1

    ranked = sorted(distribution.items(), key=lambda item: item[1], reverse=True)
    top_count = ranked[0][1] if ranked else 0
    second_count = ranked[1][1] if len(ranked) > 1 else 0
    margin = top_count - second_count
    canonical_label = canonical_answer(
        label,
        profile.question_type,
        answer_style=profile.answer_style,
        content_type=profile.content_type_hint,
    )

    high_confidence = consensus_admissible(canonical_label, distribution, profile, config)
    return PseudoLabelResult(
        best_index=best_index,
        label=label,
        scores=scores,
        canonical_label=canonical_label,
        confidence=float(top_count / len(cleaned)) if cleaned else 0.0,
        top_count=top_count,
        second_count=second_count,
        margin=margin,
        high_confidence=high_confidence,
        distribution=distribution,
    )
