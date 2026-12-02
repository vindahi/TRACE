from __future__ import annotations

import re
from typing import Optional

from .types import MedicalVQASample, QueryProfile


QUESTION_OPENERS = {
    "is",
    "are",
    "does",
    "do",
    "did",
    "was",
    "were",
    "can",
    "could",
    "has",
    "have",
}

MODALITY_KEYWORDS = {
    "x-ray": ("x-ray", "xray", "radiograph", "radiography", "chest x ray", "x线", "x光"),
    "ct": ("ct", "computed tomography", "计算机断层", "计算机体层"),
    "mri": ("mri", "magnetic resonance", "磁共振", "核磁共振"),
    "ultrasound": ("ultrasound", "sonography", "us", "超声"),
    "pet": ("pet", "positron emission"),
}

ORGAN_KEYWORDS = {
    "lung": ("lung", "pulmonary", "肺", "肺部"),
    "heart": ("heart", "cardiac", "心脏", "心"),
    "brain": ("brain", "cerebral", "intracranial", "脑", "脑部"),
    "liver": ("liver", "hepatic", "肝", "肝脏"),
    "kidney": ("kidney", "renal", "肾", "肾脏"),
    "spleen": ("spleen", "splenic", "脾", "脾脏"),
    "chest": ("chest", "thorax", "thoracic", "胸部", "胸腔"),
    "abdomen": ("abdomen", "abdominal", "腹部", "腹腔"),
    "spine": ("spine", "vertebra", "vertebral", "脊柱", "脊髓"),
}

ABNORMALITY_KEYWORDS = (
    "fracture",
    "pneumothorax",
    "edema",
    "effusion",
    "mass",
    "lesion",
    "opacity",
    "hemorrhage",
    "tumor",
    "nodule",
    "calcification",
    "异常",
    "病变",
    "疾病",
    "肿瘤",
    "癌",
)

ATTRIBUTE_KEYWORDS = (
    "size",
    "shape",
    "density",
    "location",
    "left",
    "right",
    "large",
    "small",
    "mild",
    "severe",
    "大小",
    "形状",
    "位置",
    "左",
    "右",
    "颜色",
)

CONTENT_TYPE_ALIASES = {
    "modality": "modality",
    "organ": "organ",
    "location": "position",
    "position": "position",
    "plane": "position",
    "abnormality": "abnormality",
    "disease": "abnormality",
    "size": "size",
    "shape": "attribute",
    "color": "attribute",
    "attribute": "attribute",
    "quantity": "quantity",
    "kg": "knowledge",
    "knowledge": "knowledge",
}


def normalize_text(text: str) -> str:
    lowered = text.lower().strip()
    return re.sub(r"\s+", " ", lowered)


def normalize_content_type(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    normalized = normalize_text(value).replace("_", " ").replace("-", " ")
    normalized = normalized.replace(" ", "")
    return CONTENT_TYPE_ALIASES.get(normalized, normalized or None)


def infer_question_type(question: str, answer: Optional[str] = None) -> str:
    question_norm = normalize_text(question)
    first = question_norm.split(" ", 1)[0] if question_norm else ""
    if first in QUESTION_OPENERS:
        return "closed"
    if any(marker in question_norm for marker in ("吗", "是否", "有没有", "是不是", "有无")):
        return "closed"
    if answer:
        answer_norm = normalize_text(answer)
        if answer_norm in {"yes", "no"}:
            return "closed"
    return "open"


def infer_answer_style(question_type: str, question: str = "") -> str:
    if question_type != "closed":
        return "short_phrase"
    question_norm = normalize_text(question)
    first = question_norm.split(" ", 1)[0] if question_norm else ""
    if first in QUESTION_OPENERS or any(
        marker in question_norm for marker in ("吗", "是否", "有没有", "是不是", "有无")
    ):
        return "yes_no"
    return "short_phrase"


def _match_keyword(text: str, keyword_map: dict[str, tuple[str, ...]]) -> Optional[str]:
    norm = normalize_text(text)
    for label, aliases in keyword_map.items():
        for alias in aliases:
            if alias in norm:
                return label
    return None


def infer_modality_hint(
    question: str,
    metadata: Optional[dict] = None,
    allow_metadata: bool = False,
) -> Optional[str]:
    if allow_metadata and metadata:
        for key in ("modality", "modality_type", "image_type"):
            value = metadata.get(key)
            if isinstance(value, str) and value.strip():
                return normalize_text(value)
    return _match_keyword(question, MODALITY_KEYWORDS)


def infer_target_organ(
    question: str,
    metadata: Optional[dict] = None,
    allow_metadata: bool = False,
) -> Optional[str]:
    if allow_metadata and metadata:
        for key in ("organ", "location", "anatomy", "anatomical_region"):
            value = metadata.get(key)
            if isinstance(value, str) and value.strip():
                return normalize_text(value)
    return _match_keyword(question, ORGAN_KEYWORDS)


def infer_abnormality_hint(question: str) -> Optional[str]:
    norm = normalize_text(question)
    for keyword in ABNORMALITY_KEYWORDS:
        if keyword in norm:
            return keyword
    return None


def infer_attribute_hint(question: str) -> Optional[str]:
    norm = normalize_text(question)
    for keyword in ATTRIBUTE_KEYWORDS:
        if keyword in norm:
            return keyword
    return None


def infer_content_type_hint(sample: MedicalVQASample, allow_metadata: bool = False) -> Optional[str]:
    if allow_metadata:
        metadata_value = sample.metadata.get("content_type") if sample.metadata else None
        content_type = normalize_content_type(metadata_value)
        if content_type:
            return content_type

    question = normalize_text(sample.question)
    if any(term in question for term in ("modality", "image type", "scan", "成像方式", "成像模式", "扫描方式")):
        return "modality"
    if any(term in question for term in ("part of the body", "located", "位置", "位于", "哪个部位")) or question.startswith("where "):
        return "position"
    if any(term in question for term in ("largest", "biggest", "smallest", "size", "最大", "更大", "大小")):
        return "size"
    if "organ" in question or "器官" in question or "包含" in question:
        return "organ"
    if infer_abnormality_hint(question) or any(
        term in question for term in ("disease", "healthy", "normal", "疾病", "健康", "正常", "异常", "病变")
    ):
        return "abnormality"
    if any(term in question for term in ("how many", "number of", "多少", "数量")):
        return "quantity"
    if any(term in question for term in ("plane", "平面", "横断", "冠状", "矢状")):
        return "position"
    if infer_attribute_hint(question):
        return "attribute"
    return None


def build_query_profile(sample: MedicalVQASample, allow_privileged_metadata: bool = False) -> QueryProfile:
    question_type = (sample.question_type or infer_question_type(sample.question)).strip().lower()
    return QueryProfile(
        question_type=question_type,
        answer_style=infer_answer_style(question_type, sample.question),
        content_type_hint=infer_content_type_hint(sample, allow_metadata=allow_privileged_metadata),
        modality_hint=infer_modality_hint(
            sample.question,
            sample.metadata,
            allow_metadata=allow_privileged_metadata,
        ),
        organ_hint=infer_target_organ(
            sample.question,
            sample.metadata,
            allow_metadata=allow_privileged_metadata,
        ),
        abnormality_hint=infer_abnormality_hint(sample.question),
        attribute_hint=infer_attribute_hint(sample.question),
    )
