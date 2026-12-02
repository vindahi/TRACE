from __future__ import annotations

import re
from typing import List

from .schema import SkillArtifact, SkillExample, SkillSourceStats
from .taxonomy import normalize_content_type
from .types import CandidateTrace, MedicalVQASample, QueryProfile


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "skill"


def _family_to_skill_id(family_key: str, fallback: str) -> str:
    parts = []
    for item in family_key.split("|"):
        item = item.strip()
        if not item:
            continue
        parts.append(item.replace("=", "-"))
    if parts:
        return f"skill-{_slugify('-'.join(parts))}"
    return f"skill-{_slugify(fallback)}"


def _normalize_meta_value(value: str | None) -> str:
    return normalize_content_type(value) or (value or "").strip().lower()


def _infer_category(sample: MedicalVQASample, profile: QueryProfile) -> tuple[str, str]:
    content_type = _normalize_meta_value(sample.metadata.get("content_type"))
    if content_type == "modality":
        return "Visual Grounding", "Modality Identification"
    if content_type in {"organ", "location"}:
        return "Visual Grounding", "Anatomical Localization"
    if content_type in {"abnormality", "disease"}:
        return "Visual Grounding", "Abnormality Verification"
    if content_type in {"plane", "position", "size", "shape", "color", "attribute"}:
        return "Visual Grounding", "Attribute Assessment"
    if profile.question_type == "closed" and profile.abnormality_hint:
        return "Visual Grounding", "Abnormality Verification"
    if profile.modality_hint:
        return "Visual Grounding", "Modality Identification"
    if profile.organ_hint:
        return "Visual Grounding", "Anatomical Localization"
    if profile.question_type == "closed":
        return "Response Control", "Closed-ended Minimalism"
    return "Medical Reasoning", "Evidence Sufficiency Check"


def _answer_policy_for_content(content_type: str, question_type: str, answer_style: str) -> List[str]:
    if question_type == "closed" and answer_style == "yes_no":
        return [
            "Answer with yes or no only.",
            "Do not add explanation in the final answer.",
        ]
    if content_type == "modality":
        return [
            "Return one imaging modality label only.",
            "Use canonical modality names such as CT, MRI, x-ray, ultrasound, or PET.",
        ]
    if content_type == "position":
        return [
            "Return one anatomical region or body part only.",
            "Prefer benchmark labels such as chest, abdomen, head, or thorax.",
        ]
    if content_type == "organ":
        return [
            "Return one organ name only.",
            "Do not answer with a broader body region when an organ is requested.",
        ]
    if content_type == "size":
        return [
            "Return the selected organ or option name only.",
            "For largest or biggest questions, choose from the options when options are provided.",
        ]
    if content_type == "abnormality":
        return [
            "Return a concise disease or finding phrase only.",
            "Do not add unrelated diagnoses.",
        ]
    return [
        "Return a short benchmark-style phrase.",
        "Avoid unrelated details in the final answer.",
    ]


class RuleBasedSkillExtractor:
    def extract(
        self,
        sample: MedicalVQASample,
        candidate: CandidateTrace,
        profile: QueryProfile,
    ) -> SkillArtifact:
        category, sub_category = _infer_category(sample, profile)
        modality = profile.modality_hint or "medical image"
        organ = profile.organ_hint or "target anatomy"
        abnormality = profile.abnormality_hint or "queried finding"
        content_type = profile.content_type_hint or _normalize_meta_value(sample.metadata.get("content_type")) or "generic"
        family_key = "|".join(
            [
                category.lower().replace(" ", "_"),
                sub_category.lower().replace(" ", "_"),
                f"qtype={profile.question_type}",
                f"modality={modality}",
                f"content={content_type}",
                f"organ={organ}" if sub_category == "Anatomical Localization" else "",
                f"abnormality={abnormality}" if sub_category == "Abnormality Verification" else "",
            ]
        ).replace("||", "|").strip("|")
        name = (
            f"{modality.title()} {profile.question_type.title()} "
            f"{sub_category}"
        )
        description = (
            f"Answer {profile.question_type}-ended medical VQA questions on {modality} by "
            f"identifying the target region, checking visible evidence, and responding in a conservative style."
        )
        workflow: List[str] = [
            "Identify the answer format required by the question before reasoning.",
            f"Recognize the imaging modality and focus on the most relevant region such as {organ}.",
            f"Check explicit visual evidence for the queried attribute or abnormality such as {abnormality}.",
        ]
        if profile.question_type == "closed" and profile.answer_style == "yes_no":
            workflow.append("Return a minimal yes or no answer unless the evidence clearly supports more detail.")
        else:
            workflow.append("Return a short phrase grounded in the most salient visible evidence.")

        decision_rules = [
            "If evidence is explicit, answer directly and briefly.",
            "If evidence is weak or ambiguous, avoid overclaiming and prefer conservative wording.",
        ]
        negative_rules = [
            "Do not mention unrelated abnormalities.",
            "Do not infer a diagnosis that is not visually supported.",
        ]

        return SkillArtifact(
            skill_id=_family_to_skill_id(family_key, name),
            family_key=family_key,
            name=name,
            category=category,
            sub_category=sub_category,
            description=description,
            conditions=profile.to_condition_strings(),
            evidence_cues=[
                f"question asks about {abnormality}" if profile.abnormality_hint else "medical visual question",
                f"modality resembles {modality}",
            ],
            reasoning_rules=[*workflow, *decision_rules],
            answer_policy=[
                *_answer_policy_for_content(content_type, profile.question_type, profile.answer_style),
            ],
            negative_rules=negative_rules,
            examples=[SkillExample(question=sample.question, answer=candidate.answer)],
            source_stats=SkillSourceStats(
                support_count=1,
                average_reward=candidate.selection_score,
                average_exact_match=candidate.reward_breakdown.get("binary", 0.0),
                average_advantage=candidate.advantage,
                average_kl=candidate.kl_divergence,
                reuse_count=0,
            ),
            confidence=candidate.selection_score,
        )
