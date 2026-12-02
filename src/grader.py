from __future__ import annotations

from typing import Sequence, Tuple

from .config import BankingConfig
from .retrieval import hybrid_rank
from .schema import SkillArtifact, SkillGrade
from .types import CandidateTrace, MedicalVQASample


def _candidate_merge_pool(skill: SkillArtifact, skills: Sequence[SkillArtifact]) -> Sequence[SkillArtifact]:
    if skill.family_key:
        family_matches = [existing for existing in skills if existing.family_key == skill.family_key]
        return family_matches
    return [
        existing
        for existing in skills
        if existing.category == skill.category and existing.sub_category == skill.sub_category
    ]


def _max_similarity(skill: SkillArtifact, skills: Sequence[SkillArtifact]) -> Tuple[float, str | None]:
    pool = list(_candidate_merge_pool(skill, skills))
    if not pool:
        return 0.0, None
    docs = [existing.as_document() for existing in pool]
    ranked = hybrid_rank(skill.as_document(), docs, 1, lexical_weight=0.6, dense_weight=0.4, score_threshold=-1.0)
    if not ranked:
        return 0.0, None
    index, score = ranked[0]
    return float(score), pool[index].skill_id


def _specificity_penalty(skill: SkillArtifact, sample: MedicalVQASample) -> float:
    skill_text = skill.as_document().lower()
    # The evaluator owns the reference answer. Online skill admission must never
    # inspect it, otherwise one test label can influence later predictions.
    sample_terms = set(sample.question.lower().split())
    if not sample_terms:
        return 0.0
    overlap = sum(1 for token in sample_terms if token in skill_text)
    ratio = min(overlap / max(len(sample_terms), 1), 1.0)
    return ratio * 0.5


def _reusability_score(skill: SkillArtifact, specificity_penalty: float) -> float:
    workflow_score = 1.0 if 3 <= len(skill.reasoning_rules) <= 8 else 0.6
    condition_score = 1.0 if skill.conditions else 0.5
    guardrail_score = 1.0 if skill.negative_rules else 0.5
    genericity = max(0.0, 1.0 - specificity_penalty)
    return (workflow_score + condition_score + guardrail_score + genericity) / 4.0


class SkillAwareGrader:
    def __init__(self, config: BankingConfig):
        self.config = config

    def grade(
        self,
        skill: SkillArtifact,
        sample: MedicalVQASample,
        candidate: CandidateTrace,
        existing_skills: Sequence[SkillArtifact],
    ) -> SkillGrade:
        answer_quality = float(candidate.selection_score)
        specificity_penalty = _specificity_penalty(skill, sample)
        reusability = _reusability_score(skill, specificity_penalty)
        similarity, closest_id = _max_similarity(skill, existing_skills)
        novelty = max(0.0, 1.0 - similarity)

        weights = self.config.bank_score_weights
        bank_score = (
            weights["answer"] * answer_quality
            + weights["reuse"] * reusability
            + weights["novelty"] * novelty
            - weights["specificity_penalty"] * specificity_penalty
        )

        if (
            bank_score >= self.config.add_threshold
            and novelty >= self.config.novelty_threshold
        ):
            decision = "add"
            merge_target_id = None
        elif (
            bank_score >= self.config.merge_threshold
            and closest_id is not None
            and (skill.family_key or novelty < self.config.novelty_threshold)
        ):
            decision = "merge"
            merge_target_id = closest_id
        else:
            decision = "discard"
            merge_target_id = None

        return SkillGrade(
            decision=decision,
            bank_score=float(bank_score),
            answer_quality=float(answer_quality),
            reusability=float(reusability),
            novelty=float(novelty),
            specificity_penalty=float(specificity_penalty),
            merge_target_id=merge_target_id,
            notes={"closest_similarity": float(similarity)},
        )
