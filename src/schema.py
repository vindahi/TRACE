from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SkillExample(BaseModel):
    question: str
    answer: str


class SkillSourceStats(BaseModel):
    support_count: int = 1
    average_reward: float = 0.0
    average_exact_match: float = 0.0
    average_advantage: float = 0.0
    average_kl: float = 0.0
    reuse_count: int = 0


class SkillArtifact(BaseModel):
    model_config = ConfigDict(extra="allow")

    skill_id: str
    family_key: str = ""
    name: str
    version: str = "1.0.0"
    category: str
    sub_category: str
    description: str
    conditions: List[str] = Field(default_factory=list)
    evidence_cues: List[str] = Field(default_factory=list)
    reasoning_rules: List[str] = Field(default_factory=list)
    answer_policy: List[str] = Field(default_factory=list)
    negative_rules: List[str] = Field(default_factory=list)
    examples: List[SkillExample] = Field(default_factory=list)
    source_stats: SkillSourceStats = Field(default_factory=SkillSourceStats)
    confidence: float = 0.0

    @model_validator(mode="before")
    @classmethod
    def _upgrade_legacy_fields(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        upgraded = dict(data)
        if "conditions" not in upgraded and "applicable_conditions" in upgraded:
            upgraded["conditions"] = upgraded["applicable_conditions"]
        if "evidence_cues" not in upgraded and "input_pattern" in upgraded:
            upgraded["evidence_cues"] = upgraded["input_pattern"]
        if "reasoning_rules" not in upgraded:
            if "reasoning_rules" in upgraded:
                pass
            elif "workflow" in upgraded:
                upgraded["reasoning_rules"] = upgraded["workflow"]
            elif "decision_rules" in upgraded:
                upgraded["reasoning_rules"] = upgraded["decision_rules"]
        if "answer_policy" not in upgraded and "answer_constraints" in upgraded:
            upgraded["answer_policy"] = upgraded["answer_constraints"]
        source_stats = upgraded.get("source_stats")
        if isinstance(source_stats, dict):
            source_stats.setdefault("average_advantage", 0.0)
            source_stats.setdefault("average_kl", 0.0)
        return upgraded

    @property
    def applicable_conditions(self) -> List[str]:
        return self.conditions

    @property
    def input_pattern(self) -> List[str]:
        return self.evidence_cues

    @property
    def workflow(self) -> List[str]:
        return self.reasoning_rules

    @property
    def decision_rules(self) -> List[str]:
        return self.reasoning_rules

    @property
    def answer_constraints(self) -> List[str]:
        return self.answer_policy

    def as_document(self) -> str:
        example_questions = " ".join(example.question for example in self.examples)
        blocks = [
            self.name,
            self.category,
            self.sub_category,
            self.description,
            " ".join(self.conditions),
            " ".join(self.evidence_cues),
            " ".join(self.reasoning_rules),
            " ".join(self.answer_policy),
            " ".join(self.negative_rules),
            example_questions,
        ]
        return "\n".join(blocks)

    def as_markdown(self) -> str:
        lines = [
            f"# {self.name}",
            "",
            f"- `skill_id`: `{self.skill_id}`",
            f"- `family_key`: `{self.family_key}`",
            f"- `version`: `{self.version}`",
            f"- `category`: `{self.category}`",
            f"- `sub_category`: `{self.sub_category}`",
            f"- `confidence`: `{self.confidence:.4f}`",
            "",
            "## Description",
            self.description,
            "",
            "## Conditions",
        ]
        if self.conditions:
            lines.extend(f"- {item}" for item in self.conditions)
        else:
            lines.append("- None")

        lines.extend(["", "## Evidence Cues"])
        if self.evidence_cues:
            lines.extend(f"- {item}" for item in self.evidence_cues)
        else:
            lines.append("- None")

        lines.extend(["", "## Reasoning Rules"])
        if self.reasoning_rules:
            lines.extend(f"{index}. {step}" for index, step in enumerate(self.reasoning_rules, start=1))
        else:
            lines.append("- None")

        lines.extend(["", "## Answer Policy"])
        if self.answer_policy:
            lines.extend(f"- {rule}" for rule in self.answer_policy)
        else:
            lines.append("- None")

        lines.extend(["", "## Negative Rules"])
        if self.negative_rules:
            lines.extend(f"- {rule}" for rule in self.negative_rules)
        else:
            lines.append("- None")

        lines.extend(
            [
                "",
                "## Source Stats",
                f"- `support_count`: {self.source_stats.support_count}",
                f"- `average_reward`: {self.source_stats.average_reward:.4f}",
                f"- `average_exact_match`: {self.source_stats.average_exact_match:.4f}",
                f"- `average_advantage`: {self.source_stats.average_advantage:.4f}",
                f"- `average_kl`: {self.source_stats.average_kl:.4f}",
                f"- `reuse_count`: {self.source_stats.reuse_count}",
                "",
                "## Examples",
            ]
        )
        if self.examples:
            for example in self.examples:
                lines.append(f"- Q: {example.question}")
                lines.append(f"  A: {example.answer}")
        else:
            lines.append("- None")
        return "\n".join(lines)


class SkillGrade(BaseModel):
    decision: Literal["add", "merge", "discard"]
    bank_score: float
    answer_quality: float
    reusability: float
    novelty: float
    specificity_penalty: float
    merge_target_id: Optional[str] = None
    notes: Dict[str, float] = Field(default_factory=dict)
