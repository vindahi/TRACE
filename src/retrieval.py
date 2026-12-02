from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import RetrievalConfig
from .schema import SkillArtifact
from .semantic_encoder import SemanticEncoder
from .taxonomy import normalize_content_type
from .types import QueryProfile


def hybrid_rank(
    query_text: str,
    documents: Sequence[str],
    top_k: int,
    lexical_weight: float,
    dense_weight: float,
    score_threshold: float,
) -> List[Tuple[int, float]]:
    if not documents:
        return []

    word_vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2))
    char_vectorizer = TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(3, 5))

    word_matrix = word_vectorizer.fit_transform([*documents, query_text])
    char_matrix = char_vectorizer.fit_transform([*documents, query_text])

    word_scores = cosine_similarity(word_matrix[:-1], word_matrix[-1]).reshape(-1)
    char_scores = cosine_similarity(char_matrix[:-1], char_matrix[-1]).reshape(-1)
    combined = lexical_weight * word_scores + dense_weight * char_scores

    ranked = sorted(enumerate(combined), key=lambda item: item[1], reverse=True)
    filtered = [(index, float(score)) for index, score in ranked if float(score) >= score_threshold]
    return filtered[:top_k]


@dataclass
class RetrievalDecision:
    accepted: bool
    metadata_score: float
    penalties: float
    content_match: bool


def _condition_map(conditions: Iterable[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for item in conditions:
        item = item.strip()
        if "=" not in item:
            continue
        key, value = item.split("=", 1)
        parsed[key.strip()] = value.strip()
    return parsed


def _profile_map(profile: QueryProfile) -> dict[str, str]:
    return _condition_map(profile.to_condition_strings())


def _family_content_value(skill: SkillArtifact) -> str | None:
    for item in skill.family_key.split("|"):
        if item.startswith("content="):
            return normalize_content_type(item.split("=", 1)[1])
    return None


def _expected_content_types(profile: QueryProfile) -> set[str]:
    if profile.content_type_hint:
        content_type = normalize_content_type(profile.content_type_hint)
        if content_type == "position":
            return {"position", "location", "plane"}
        if content_type == "abnormality":
            return {"abnormality", "disease"}
        if content_type == "attribute":
            return {"attribute", "shape", "color"}
        if content_type:
            return {content_type}
    if profile.question_type == "closed" and profile.abnormality_hint:
        return {"abnormality", "disease"}
    if profile.attribute_hint:
        return {"attribute", "size", "shape", "color", "position", "plane"}
    if profile.organ_hint:
        return {"organ", "location"}
    if profile.modality_hint:
        return {"modality"}
    if profile.question_type == "closed":
        return {"generic"}
    return {"generic"}


def _match_condition_signal(
    skill: SkillArtifact,
    profile: QueryProfile,
    retrieval: RetrievalConfig,
) -> RetrievalDecision:
    skill_map = _condition_map(skill.conditions)
    profile_map = _profile_map(profile)

    if retrieval.require_question_type_match and skill_map.get("question_type") not in (None, profile_map.get("question_type")):
        return RetrievalDecision(False, 0.0, 0.0, False)
    if retrieval.require_answer_style_match and skill_map.get("answer_style") not in (None, profile_map.get("answer_style")):
        return RetrievalDecision(False, 0.0, 0.0, False)
    if (
        retrieval.require_modality_match
        and profile_map.get("modality")
        and skill_map.get("modality")
        and skill_map.get("modality") != profile_map.get("modality")
    ):
        return RetrievalDecision(False, 0.0, 0.0, False)

    score = 0.0
    penalties = 0.0
    for key, weight in (
        ("question_type", 0.30),
        ("answer_style", 0.20),
        ("modality", 0.20),
        ("content", 0.30),
        ("organ", 0.15),
        ("abnormality", 0.10),
        ("attribute", 0.05),
    ):
        profile_value = profile_map.get(key)
        skill_value = skill_map.get(key)
        if not profile_value or not skill_value:
            continue
        if key == "content":
            profile_value = normalize_content_type(profile_value)
            skill_value = normalize_content_type(skill_value)
        if profile_value == skill_value:
            score += weight
        elif key == "modality":
            penalties += retrieval.modality_mismatch_penalty
        elif key == "content":
            penalties += retrieval.content_mismatch_penalty
        else:
            penalties += retrieval.weak_signal_penalty

    family_content = _family_content_value(skill)
    expected_contents = _expected_content_types(profile)
    content_match = False
    if family_content:
        if family_content == "generic":
            penalties += 0.0
        elif family_content in expected_contents:
            score += 0.25
            content_match = True
        else:
            if retrieval.require_content_match and profile.content_type_hint:
                return RetrievalDecision(False, 0.0, 0.0, False)
            penalties += retrieval.content_mismatch_penalty
    elif retrieval.require_content_match and profile.content_type_hint:
        return RetrievalDecision(False, 0.0, 0.0, False)

    return RetrievalDecision(True, max(score, 0.0), penalties, content_match)


def _reuse_prior(skill: SkillArtifact) -> float:
    support = min(skill.source_stats.support_count / 5.0, 1.0)
    reward = max(min(skill.source_stats.average_reward, 1.0), 0.0)
    confidence = max(min(skill.confidence, 1.0), 0.0)
    return 0.45 * support + 0.35 * reward + 0.20 * confidence


def retrieve_skills(
    skills: Sequence[SkillArtifact],
    question: str,
    profile: QueryProfile,
    retrieval: RetrievalConfig,
    semantic_encoder: SemanticEncoder | None = None,
) -> List[tuple[SkillArtifact, float]]:
    if not skills:
        return []

    survivors: List[SkillArtifact] = []
    metadata_scores: List[float] = []
    penalties: List[float] = []
    content_matches: List[bool] = []
    for skill in skills:
        decision = _match_condition_signal(skill, profile, retrieval)
        if not decision.accepted:
            continue
        survivors.append(skill)
        metadata_scores.append(decision.metadata_score)
        penalties.append(decision.penalties)
        content_matches.append(decision.content_match)

    if not survivors:
        return []

    documents = [skill.as_document() for skill in survivors]
    lexical_rank = hybrid_rank(
        question,
        documents,
        len(survivors),
        retrieval.word_ngram_weight,
        retrieval.char_ngram_weight,
        score_threshold=-1.0,
    )
    lexical_scores = [0.0] * len(survivors)
    for index, score in lexical_rank:
        lexical_scores[index] = score

    if semantic_encoder is not None:
        semantic_scores = semantic_encoder.similarity_batch(documents, question)
    else:
        semantic_scores = lexical_scores

    scored: List[tuple[SkillArtifact, float]] = []
    for index, skill in enumerate(survivors):
        final_score = (
            (1.0 - retrieval.semantic_weight - retrieval.metadata_weight - retrieval.history_weight) * lexical_scores[index]
            + retrieval.semantic_weight * semantic_scores[index]
            + retrieval.metadata_weight * metadata_scores[index]
            + retrieval.history_weight * _reuse_prior(skill)
            - penalties[index]
        )
        if content_matches[index]:
            final_score += 0.10
        if final_score >= retrieval.score_threshold:
            scored.append((skill, float(final_score)))

    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[: retrieval.top_k]


def render_skill_context(skills: Sequence[SkillArtifact]) -> str:
    if not skills:
        return ""
    sections = []
    for skill in skills:
        workflow = "; ".join(skill.workflow[:4])
        answer_policy = "; ".join(skill.answer_policy[:2])
        negatives = "; ".join(skill.negative_rules[:2])
        example_questions = "; ".join(example.question for example in skill.examples[:2])
        sections.append(
            "\n".join(
                [
                    f"Skill: {skill.name}",
                    f"Use when: {', '.join(skill.applicable_conditions[:4])}",
                    f"Workflow: {workflow}",
                    f"Answer policy: {answer_policy}" if answer_policy else "Answer policy: use the requested answer format",
                    f"Prior question patterns: {example_questions}" if example_questions else "Prior question patterns: none",
                    f"Avoid: {negatives}" if negatives else "Avoid: hallucination and irrelevant findings",
                ]
            )
        )
    return "\n\n".join(sections)


def render_memory_context(memories: Sequence[str]) -> str:
    if not memories:
        return ""
    rendered = []
    for index, memory in enumerate(memories, start=1):
        rendered.append(f"Memory {index}:\n{memory}")
    return "\n\n".join(rendered)
