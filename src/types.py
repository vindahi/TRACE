from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class QueryProfile:
    question_type: str
    answer_style: str
    content_type_hint: Optional[str] = None
    modality_hint: Optional[str] = None
    organ_hint: Optional[str] = None
    abnormality_hint: Optional[str] = None
    attribute_hint: Optional[str] = None

    def to_condition_strings(self) -> List[str]:
        conditions = [f"question_type={self.question_type}", f"answer_style={self.answer_style}"]
        if self.content_type_hint:
            conditions.append(f"content={self.content_type_hint}")
        if self.modality_hint:
            conditions.append(f"modality={self.modality_hint}")
        if self.organ_hint:
            conditions.append(f"organ={self.organ_hint}")
        if self.abnormality_hint:
            conditions.append(f"abnormality={self.abnormality_hint}")
        if self.attribute_hint:
            conditions.append(f"attribute={self.attribute_hint}")
        return conditions


@dataclass
class MedicalVQASample:
    sample_id: str
    dataset_name: str
    split: str
    question: str
    answer: str
    image: Any
    question_type: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "dataset_name": self.dataset_name,
            "split": self.split,
            "question": self.question,
            "answer": self.answer,
            "question_type": self.question_type,
            "metadata": self.metadata,
        }


@dataclass
class CandidateTrace:
    candidate_id: str
    trace_text: str
    answer: str
    reasoning: str
    retrieved_ids: List[str] = field(default_factory=list)
    selection_score: float = 0.0
    reward_breakdown: Dict[str, float] = field(default_factory=dict)
    reward_terms: Dict[str, float] = field(default_factory=dict)
    logprob: float = 0.0
    ref_logprob: float = 0.0
    advantage: float = 0.0
    kl_divergence: float = 0.0
    skill_ids: List[str] = field(default_factory=list)
    guided_by_skill: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def render_memory_text(self) -> str:
        reasoning = self.reasoning.strip() or self.trace_text.strip()
        return f"Reasoning: {reasoning}\nAnswer: {self.answer.strip()}"


@dataclass
class SampleRunResult:
    sample: MedicalVQASample
    query_profile: QueryProfile
    best_candidate: CandidateTrace
    candidates: List[CandidateTrace]
    pseudo_label: str
    metrics: Dict[str, float]
    bank_action: Optional[str] = None
    bank_target_id: Optional[str] = None
    update_stats: Dict[str, float] = field(default_factory=dict)
    adapter_step: int = 0
    skill_events: List[Dict[str, Any]] = field(default_factory=list)
    prefix_metrics_snapshot: Dict[str, float] = field(default_factory=dict)

    def to_record(self) -> Dict[str, Any]:
        return {
            "sample": self.sample.to_record(),
            "query_profile": self.query_profile.__dict__,
            "best_candidate": {
                "candidate_id": self.best_candidate.candidate_id,
                "answer": self.best_candidate.answer,
                "reasoning": self.best_candidate.reasoning,
                "trace_text": self.best_candidate.trace_text,
                "retrieved_ids": self.best_candidate.retrieved_ids,
                "selection_score": self.best_candidate.selection_score,
                "reward_breakdown": self.best_candidate.reward_breakdown,
                "reward_terms": self.best_candidate.reward_terms,
                "logprob": self.best_candidate.logprob,
                "ref_logprob": self.best_candidate.ref_logprob,
                "advantage": self.best_candidate.advantage,
                "kl_divergence": self.best_candidate.kl_divergence,
                "skill_ids": self.best_candidate.skill_ids,
                "guided_by_skill": self.best_candidate.guided_by_skill,
                "metadata": self.best_candidate.metadata,
            },
            "candidates": [
                {
                    "candidate_id": candidate.candidate_id,
                    "answer": candidate.answer,
                    "reasoning": candidate.reasoning,
                    "trace_text": candidate.trace_text,
                    "retrieved_ids": candidate.retrieved_ids,
                    "selection_score": candidate.selection_score,
                    "reward_breakdown": candidate.reward_breakdown,
                    "reward_terms": candidate.reward_terms,
                    "logprob": candidate.logprob,
                    "ref_logprob": candidate.ref_logprob,
                    "advantage": candidate.advantage,
                    "kl_divergence": candidate.kl_divergence,
                    "skill_ids": candidate.skill_ids,
                    "guided_by_skill": candidate.guided_by_skill,
                    "metadata": candidate.metadata,
                }
                for candidate in self.candidates
            ],
            "pseudo_label": self.pseudo_label,
            "metrics": self.metrics,
            "bank_action": self.bank_action,
            "bank_target_id": self.bank_target_id,
            "update_stats": self.update_stats,
            "adapter_step": self.adapter_step,
            "skill_events": self.skill_events,
            "prefix_metrics_snapshot": self.prefix_metrics_snapshot,
        }
