from __future__ import annotations

import os
from pathlib import Path
from typing import List, Sequence

import yaml

from .config import BankingConfig, RetrievalConfig
from .retrieval import render_skill_context, retrieve_skills
from .semantic_encoder import SemanticEncoder
from .schema import SkillArtifact, SkillGrade
from .types import QueryProfile


def _bump_patch(version: str) -> str:
    parts = version.split(".")
    if len(parts) != 3:
        return "1.0.1"
    major, minor, patch = parts
    return f"{major}.{minor}.{int(patch) + 1}"


class SkillBank:
    def __init__(self, config: BankingConfig):
        self.config = config
        self.skills: List[SkillArtifact] = []

    def retrieve(
        self,
        question: str,
        profile: QueryProfile,
        retrieval: RetrievalConfig,
        semantic_encoder: SemanticEncoder | None = None,
    ) -> List[SkillArtifact]:
        ranked = retrieve_skills(
            self.skills,
            question,
            profile,
            retrieval,
            semantic_encoder=semantic_encoder,
        )
        for skill, score in ranked:
            object.__setattr__(skill, "_retrieval_score", float(score))
        return [skill for skill, _ in ranked]

    def render_context(self, skills: Sequence[SkillArtifact]) -> str:
        return render_skill_context(skills)

    def apply_grade(self, candidate_skill: SkillArtifact, grade: SkillGrade) -> str | None:
        if grade.decision == "discard":
            return None
        if grade.decision == "add":
            if len(self.skills) >= self.config.max_skills:
                self.skills = self.skills[-self.config.max_skills + 1 :]
            self.skills.append(candidate_skill)
            return candidate_skill.skill_id
        if grade.decision == "merge" and grade.merge_target_id:
            target = next((skill for skill in self.skills if skill.skill_id == grade.merge_target_id), None)
            if target is None:
                self.skills.append(candidate_skill)
                return candidate_skill.skill_id
            target.version = _bump_patch(target.version)
            target.description = candidate_skill.description
            target.conditions = sorted(set(target.conditions + candidate_skill.conditions))
            target.evidence_cues = sorted(set(target.evidence_cues + candidate_skill.evidence_cues))
            target.reasoning_rules = sorted(set(target.reasoning_rules + candidate_skill.reasoning_rules))
            target.answer_policy = sorted(set(target.answer_policy + candidate_skill.answer_policy))
            target.negative_rules = sorted(set(target.negative_rules + candidate_skill.negative_rules))
            target.examples = (target.examples + candidate_skill.examples)[-self.config.max_examples_per_skill :]
            previous_support = max(target.source_stats.support_count, 1)
            added_support = max(candidate_skill.source_stats.support_count, 1)
            total_support = previous_support + added_support

            def weighted(previous: float, added: float) -> float:
                return (previous * previous_support + added * added_support) / total_support

            target.source_stats.average_reward = weighted(
                target.source_stats.average_reward,
                candidate_skill.source_stats.average_reward,
            )
            target.source_stats.average_exact_match = weighted(
                target.source_stats.average_exact_match,
                candidate_skill.source_stats.average_exact_match,
            )
            target.source_stats.average_advantage = weighted(
                target.source_stats.average_advantage,
                candidate_skill.source_stats.average_advantage,
            )
            target.source_stats.average_kl = weighted(
                target.source_stats.average_kl,
                candidate_skill.source_stats.average_kl,
            )
            target.confidence = weighted(target.confidence, candidate_skill.confidence)
            target.source_stats.support_count = total_support
            return target.skill_id
        return None

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = [skill.model_dump(mode="json") for skill in self.skills]
        temporary_path = path.with_suffix(path.suffix + ".tmp")
        with temporary_path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(payload, handle, allow_unicode=True, sort_keys=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        self._save_markdown_exports(path.parent)

    def load(self, path: Path) -> None:
        if not path.exists():
            return
        with path.open("r", encoding="utf-8") as handle:
            payload = yaml.safe_load(handle) or []
        self.skills = [SkillArtifact.model_validate(item) for item in payload]

    def _save_markdown_exports(self, output_dir: Path) -> None:
        bank_markdown_path = output_dir / "skill_bank.md"
        skills_dir = output_dir / "skills"
        skills_dir.mkdir(parents=True, exist_ok=True)
        for stale_file in skills_dir.glob("*.md"):
            stale_file.unlink()

        sections = ["# Skill Bank", ""]
        if not self.skills:
            sections.append("No skills have been banked yet.")
        else:
            for skill in self.skills:
                skill_path = skills_dir / f"{skill.skill_id}.md"
                with skill_path.open("w", encoding="utf-8") as handle:
                    handle.write(skill.as_markdown() + "\n")
                sections.extend(
                    [
                        f"## {skill.name}",
                        "",
                        f"- `skill_id`: `{skill.skill_id}`",
                        f"- `version`: `{skill.version}`",
                        f"- `category`: `{skill.category}` / `{skill.sub_category}`",
                        f"- `confidence`: `{skill.confidence:.4f}`",
                        f"- file: `skills/{skill.skill_id}.md`",
                        "",
                        skill.description,
                        "",
                    ]
                )

        with bank_markdown_path.open("w", encoding="utf-8") as handle:
            handle.write("\n".join(sections).rstrip() + "\n")
