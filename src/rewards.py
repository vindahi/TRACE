from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, Optional, Sequence

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .schema import SkillArtifact
from .semantic_encoder import SemanticEncoder, TFIDF_TOKEN_PATTERN, safe_tfidf_documents


YES_ALIASES = {
    "yes",
    "yeah",
    "y",
    "present",
    "positive",
    "true",
    "是",
    "是的",
    "有",
    "包含",
    "存在",
}
NO_ALIASES = {
    "no",
    "n",
    "not",
    "absent",
    "negative",
    "false",
    "否",
    "不是",
    "没有",
    "无",
    "不包含",
    "不存在",
}
PARENTHETICAL_PATTERN = re.compile(r"\([^)]*\)|\[[^\]]*\]|（[^）]*）|【[^】]*】")
MULTI_ANSWER_SPLIT_PATTERN = re.compile(r"\s*(?:,|，|、|;|；|\||\band\b|\bplus\b|和|以及)\s*", flags=re.IGNORECASE)
CJK_PATTERN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")

OPEN_ANSWER_ALIASES = {
    "ct": {
        "ct",
        "ct scan",
        "computed tomography",
        "computerized tomography",
        "cat scan",
        "计算机断层扫描",
        "计算机断层成像",
        "ct扫描",
    },
    "mri": {
        "mri",
        "mr",
        "magnetic resonance imaging",
        "magnetic resonance",
        "磁共振",
        "核磁共振",
        "磁共振成像",
    },
    "x ray": {
        "x ray",
        "xray",
        "x rays",
        "x-ray",
        "radiograph",
        "radiography",
        "x线",
        "x光",
    },
    "ultrasound": {
        "ultrasound",
        "sonography",
        "ultrasonography",
        "us",
        "超声",
    },
    "pet": {
        "pet",
        "pet ct",
        "positron emission tomography",
    },
    "chest": {
        "chest",
        "thorax",
        "thoracic cavity",
        "thoracic region",
        "chest area",
        "胸部",
        "胸腔",
    },
    "abdomen": {
        "abdomen",
        "abdominal cavity",
        "abdominal region",
        "belly",
        "腹部",
        "腹腔",
    },
    "head": {
        "head",
        "brain",
        "cranial region",
        "intracranial region",
        "头部",
        "颅脑",
    },
    "lung": {
        "lung",
        "lungs",
        "pulmonary",
        "肺",
        "肺部",
    },
    "heart": {
        "heart",
        "cardiac",
        "心脏",
    },
    "liver": {
        "liver",
        "hepatic",
        "肝",
        "肝脏",
    },
    "kidney": {
        "kidney",
        "kidneys",
        "renal",
        "肾",
        "肾脏",
    },
    "spleen": {"spleen", "splenic", "脾", "脾脏"},
    "brain": {"brain", "cerebrum", "脑", "脑部"},
    "spine": {"spine", "spinal cord", "脊柱", "脊髓"},
    "transverse plane": {"transverse plane", "axial plane", "横断面", "横断位"},
    "coronal plane": {"coronal plane", "冠状面", "冠状位"},
    "sagittal plane": {"sagittal plane", "矢状面", "矢状位"},
}

OPEN_ANSWER_LEAD_PATTERNS = (
    re.compile(r"^(this|the)\s+image\s+(was\s+)?(taken|obtained|captured)\s+(using|with|by)\s+", flags=re.IGNORECASE),
    re.compile(r"^(this|the)\s+image\s+(is|was)\s+", flags=re.IGNORECASE),
    re.compile(r"^(it|this)\s+(is|was)\s+", flags=re.IGNORECASE),
    re.compile(r"^the\s+modality\s+(is|was)\s+", flags=re.IGNORECASE),
    re.compile(r"^modality\s+(is|was|used)\s+", flags=re.IGNORECASE),
    re.compile(r"^(taken|obtained|captured)\s+(using|with|by)\s+", flags=re.IGNORECASE),
    re.compile(r"^using\s+", flags=re.IGNORECASE),
    re.compile(r"^(?:答案|最终答案)(?:是|为)\s*"),
    re.compile(r"^(?:这|该)张?图片(?:的)?(?:成像方式|扫描方式)(?:是|为)\s*"),
)

SHORT_ANSWER_PATTERNS = (
    re.compile(r"^(?:the\s+)?(?:largest|biggest|smallest|main)\s+organ\s+(?:in\s+(?:the\s+)?(?:image|picture)\s+)?(?:is|appears\s+to\s+be)\s+(?P<answer>.+)$", flags=re.IGNORECASE),
    re.compile(r"^(?:the\s+)?(?:image|picture|scan)\s+(?:belongs\s+to|is\s+of|shows)\s+(?:the\s+)?(?P<answer>.+)$", flags=re.IGNORECASE),
    re.compile(r"^(?:this\s+)?(?:image|picture|scan)\s+(?:belongs\s+to|is\s+of|shows)\s+(?:the\s+)?(?P<answer>.+)$", flags=re.IGNORECASE),
    re.compile(r"^(?:the\s+)?(?:abnormal|largest|biggest)\s+organ\s+(?:is|appears\s+to\s+be)\s+(?P<answer>.+)$", flags=re.IGNORECASE),
    re.compile(r"^(?:the\s+)?(?:answer\s+is|final\s+answer\s+is)\s+(?P<answer>.+)$", flags=re.IGNORECASE),
    re.compile(r"^(?P<answer>.+?)\s+is\s+the\s+(?:imaging\s+)?modality(?:\s+used)?$", flags=re.IGNORECASE),
    re.compile(r"^(?:图中|图片中|这张图片中)?(?:最大|主要|异常)的?器官(?:是|为)\s*(?P<answer>.+)$"),
    re.compile(r"^(?:答案|最终答案)(?:是|为)\s*(?P<answer>.+)$"),
)

ANSWER_OPTION_LABELS = (
    "ct",
    "mri",
    "x ray",
    "ultrasound",
    "pet",
    "chest",
    "abdomen",
    "head",
    "lung",
    "heart",
    "liver",
    "kidney",
    "spleen",
    "brain",
    "spine",
)


NUMBER_ALIASES = {
    "0": {"0", "zero", "none", "no", "零", "没有", "无"},
    "1": {"1", "one", "single", "一", "一个", "单个"},
    "2": {"2", "two", "二", "两", "两个"},
    "3": {"3", "three", "三", "三个"},
    "4": {"4", "four", "四", "四个"},
    "5": {"5", "five", "五", "五个"},
}

COLOR_DENSITY_ALIASES = {
    "high density": {"高密度", "high density", "hyperdense", "high attenuation", "bright density"},
    "low density": {"低密度", "low density", "hypodense", "low attenuation"},
    "black": {"black", "dark", "黑", "黑色"},
    "white": {"white", "bright", "白", "白色"},
    "gray": {"gray", "grey", "grayish", "greyish", "灰", "灰色"},
}

ORGAN_SUBSTRING_ALIASES = {
    "lung": {"lung", "lungs", "pulmonary", "肺", "肺部"},
    "heart": {"heart", "cardiac", "心脏", "心"},
    "liver": {"liver", "hepatic", "肝", "肝脏"},
    "kidney": {"kidney", "kidneys", "renal", "肾", "肾脏"},
    "spleen": {"spleen", "splenic", "脾", "脾脏"},
    "brain": {"brain", "cerebrum", "cerebral", "脑", "脑部"},
}


def strip_parenthetical(text: str) -> str:
    return PARENTHETICAL_PATTERN.sub(" ", text)


def strip_answer_lead_in(text: str) -> str:
    stripped = text.strip()
    for pattern in OPEN_ANSWER_LEAD_PATTERNS:
        updated = pattern.sub("", stripped)
        if updated != stripped:
            stripped = updated.strip()
    return stripped


def extract_short_answer(text: str) -> str:
    stripped = text.strip(" .,:;")
    for pattern in SHORT_ANSWER_PATTERNS:
        match = pattern.match(stripped)
        if match:
            stripped = match.group("answer").strip()
            break
    stripped = re.split(r"\b(?:because|which|that|with|and includes|, specifically)\b", stripped, maxsplit=1, flags=re.IGNORECASE)[0]
    stripped = stripped.strip(" .,:;")
    stripped = re.sub(r"^(?:the|a|an)\s+", "", stripped, flags=re.IGNORECASE)
    return stripped


def normalize_answer(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", str(text)).casefold().strip()
    normalized = "".join(char if char.isalnum() or char.isspace() else " " for char in normalized)
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip()


def _content_key(content_type: str | None) -> str:
    return normalize_answer(content_type or "")


def _contains_alias(normalized_text: str, aliases: Sequence[str]) -> bool:
    for alias in aliases:
        normalized_alias = normalize_answer(alias)
        if not normalized_alias:
            continue
        if CJK_PATTERN.search(normalized_alias):
            if normalized_alias in normalized_text:
                return True
        elif re.search(rf"(^|\s){re.escape(normalized_alias)}($|\s)", normalized_text):
            return True
    return False


def canonical_visual_open_answer(text: str, content_type: str | None = None) -> Optional[str]:
    """Map visually grounded short open answers into a compact answer space.

    The global open normalizer already handles exact aliases such as CT/MRI/lung,
    but visual-open SLAKE questions often use short answer spaces where format
    mismatch dominates: "One" vs "1", "right lung" vs "lung", "黑色/深灰色"
    vs "黑色", or "Chest X-ray" vs "X光".  This helper is intentionally
    conservative and only fires for content families with a small expected
    answer space.
    """

    content = _content_key(content_type)
    if not text:
        return None
    raw_text = str(text)
    raw_normalized = normalize_answer(raw_text)
    stripped_normalized = normalize_answer(strip_parenthetical(raw_text))
    short_normalized = normalize_answer(extract_short_answer(strip_parenthetical(raw_text)))
    candidates = [candidate for candidate in (short_normalized, stripped_normalized, raw_normalized) if candidate]
    if not candidates:
        return None

    if content == "quantity":
        for candidate in candidates:
            digit_match = re.search(r"\d+", candidate)
            if digit_match:
                return str(int(digit_match.group(0)))
            for canonical, aliases in NUMBER_ALIASES.items():
                if _contains_alias(candidate, aliases):
                    return canonical

    if content == "modality":
        for candidate in candidates:
            if _contains_alias(candidate, {"t1", "t1 weighted", "t1weighted", "t1加权"}):
                return "t1"
            if _contains_alias(candidate, {"t2", "t2 weighted", "t2weighted", "t2加权"}):
                return "t2"
            if _contains_alias(candidate, {"flair"}):
                return "flair"
            if _contains_alias(candidate, OPEN_ANSWER_ALIASES["x ray"] | {"chest x ray", "chest xray"}):
                return "x ray"
            if _contains_alias(candidate, OPEN_ANSWER_ALIASES["ct"]):
                return "ct"
            if _contains_alias(candidate, OPEN_ANSWER_ALIASES["mri"]):
                return "mri"
            if _contains_alias(candidate, OPEN_ANSWER_ALIASES["ultrasound"]):
                return "ultrasound"
            if _contains_alias(candidate, OPEN_ANSWER_ALIASES["pet"]):
                return "pet"

    if content in {"size", "organ"}:
        for candidate in candidates:
            for canonical, aliases in ORGAN_SUBSTRING_ALIASES.items():
                if _contains_alias(candidate, aliases):
                    return canonical

    if content in {"color", "attribute", "density"}:
        for candidate in candidates:
            for canonical, aliases in COLOR_DENSITY_ALIASES.items():
                if _contains_alias(candidate, aliases):
                    return canonical

    return None


def canonical_closed_answer(text: str) -> str:
    normalized = normalize_answer(text)
    normalized_no_aliases = sorted((normalize_answer(alias) for alias in NO_ALIASES), key=len, reverse=True)
    normalized_yes_aliases = sorted((normalize_answer(alias) for alias in YES_ALIASES), key=len, reverse=True)
    if any(normalized == alias or normalized.startswith(alias + " ") for alias in normalized_no_aliases):
        return "no"
    if any(normalized == alias or normalized.startswith(alias + " ") for alias in normalized_yes_aliases):
        return "yes"
    if any(normalized.startswith(alias) for alias in ("不包含", "不存在", "没有", "不是")):
        return "no"
    if any(normalized.startswith(alias) for alias in ("包含", "存在", "是的", "是")):
        return "yes"
    return normalized


def canonical_open_answer(text: str, content_type: str | None = None) -> str:
    visual_canonical = canonical_visual_open_answer(text, content_type=content_type)
    if visual_canonical:
        return visual_canonical

    raw_normalized = normalize_answer(text)
    stripped_normalized = normalize_answer(strip_parenthetical(text))
    short_answer_normalized = normalize_answer(extract_short_answer(strip_parenthetical(text)))
    lead_stripped_normalized = normalize_answer(strip_answer_lead_in(strip_parenthetical(text)))

    for candidate in (short_answer_normalized, lead_stripped_normalized, stripped_normalized, raw_normalized):
        if not candidate:
            continue
        for canonical, aliases in OPEN_ANSWER_ALIASES.items():
            normalized_aliases = {normalize_answer(alias) for alias in aliases}
            if candidate in normalized_aliases:
                return canonical

    return short_answer_normalized or lead_stripped_normalized or stripped_normalized or raw_normalized


def canonical_answer(
    text: str,
    question_type: str,
    answer_style: str | None = None,
    content_type: str | None = None,
) -> str:
    if question_type == "closed" and answer_style in {None, "yes_no"}:
        return canonical_closed_answer(text)
    return canonical_open_answer(text, content_type=content_type)


def answer_tokens(
    text: str,
    question_type: str,
    answer_style: str | None = None,
    content_type: str | None = None,
) -> List[str]:
    canonical = canonical_answer(text, question_type, answer_style=answer_style, content_type=content_type)
    return re.findall(r"[a-z0-9]+|[\u3400-\u4dbf\u4e00-\u9fff]", canonical)


def answer_items(
    text: str,
    question_type: str,
    answer_style: str | None = None,
    content_type: str | None = None,
) -> List[str]:
    raw_items = [item for item in MULTI_ANSWER_SPLIT_PATTERN.split(str(text)) if item.strip()]
    if len(raw_items) <= 1:
        return [canonical_answer(text, question_type, answer_style=answer_style, content_type=content_type)]
    return sorted(
        {
            canonical_answer(item, "open", answer_style="short_phrase", content_type=content_type)
            for item in raw_items
            if canonical_answer(item, "open", answer_style="short_phrase", content_type=content_type)
        }
    )


def exact_match(
    prediction: str,
    reference: str,
    question_type: str,
    answer_style: str | None = None,
    content_type: str | None = None,
) -> float:
    pred_items = answer_items(
        prediction,
        question_type,
        answer_style=answer_style,
        content_type=content_type,
    )
    ref_items = answer_items(
        reference,
        question_type,
        answer_style=answer_style,
        content_type=content_type,
    )
    return 1.0 if pred_items == ref_items else 0.0


def jaccard_similarity(
    prediction: str,
    reference: str,
    question_type: str,
    answer_style: str | None = None,
    content_type: str | None = None,
) -> float:
    pred_tokens = set(answer_tokens(prediction, question_type, answer_style, content_type))
    ref_tokens = set(answer_tokens(reference, question_type, answer_style, content_type))
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    return len(pred_tokens & ref_tokens) / len(pred_tokens | ref_tokens)


def semantic_similarity_batch(
    predictions: List[str],
    reference: str,
    question_type: str,
    answer_style: str | None = None,
    content_type: str | None = None,
) -> List[float]:
    texts = [
        *[
            canonical_answer(prediction, question_type, answer_style=answer_style, content_type=content_type)
            for prediction in predictions
        ],
        canonical_answer(reference, question_type, answer_style=answer_style, content_type=content_type),
    ]
    vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), token_pattern=TFIDF_TOKEN_PATTERN)
    matrix = vectorizer.fit_transform(safe_tfidf_documents(texts))
    pred_matrix = matrix[:-1]
    ref_vector = matrix[-1]
    scores = cosine_similarity(pred_matrix, ref_vector).reshape(-1)
    return [float(max(score, 0.0)) for score in scores]


def answer_format_score(
    prediction: str,
    question_type: str,
    answer_style: str | None = None,
    content_type: str | None = None,
) -> float:
    normalized = canonical_answer(
        prediction,
        question_type,
        answer_style=answer_style,
        content_type=content_type,
    )
    if not normalized:
        return 0.0
    token_count = len(answer_tokens(prediction, question_type, answer_style, content_type))
    if question_type == "closed" and answer_style in {None, "yes_no"}:
        return 1.0 if normalized in {"yes", "no"} else 0.0
    if token_count <= 6:
        return 1.0
    if token_count <= 10:
        return 0.5
    return 0.0


def conservativeness_score(prediction: str) -> float:
    normalized = normalize_answer(prediction)
    if not normalized:
        return 0.0
    overclaim_patterns = (
        "definitely",
        "certainly",
        "confirmed diagnosis",
        "pathognomonic",
        "毫无疑问",
        "确定诊断",
    )
    penalty_hits = sum(1 for pattern in overclaim_patterns if pattern in normalized)
    return max(0.0, 1.0 - 0.25 * penalty_hits)


def skill_adherence_score(
    prediction: str,
    skills: Sequence[SkillArtifact],
    question_type: str,
    answer_style: str | None = None,
    content_type: str | None = None,
) -> tuple[float, float]:
    if not skills:
        return 0.0, 0.0
    normalized_prediction = normalize_answer(prediction)
    if not normalized_prediction:
        return 0.0, 0.0

    adherence_hits = 0
    adherence_total = 0
    violation_hits = 0
    violation_total = 0

    canonical_prediction = canonical_answer(
        prediction,
        question_type,
        answer_style=answer_style,
        content_type=content_type,
    )
    for skill in skills:
        for policy in skill.answer_policy:
            policy_text = normalize_answer(policy)
            if not policy_text:
                continue
            adherence_total += 1
            if "yes or no only" in policy_text and canonical_prediction in {"yes", "no"}:
                adherence_hits += 1
            elif "modality label" in policy_text and canonical_prediction in {"ct", "mri", "x ray", "ultrasound", "pet"}:
                adherence_hits += 1
            elif "anatomical region" in policy_text and canonical_prediction in {"chest", "abdomen", "head", "spine"}:
                adherence_hits += 1
            elif "organ name" in policy_text and canonical_prediction in {"lung", "heart", "liver", "kidney", "brain"}:
                adherence_hits += 1
            elif "selected organ" in policy_text and canonical_prediction in {"lung", "heart", "liver", "kidney", "brain"}:
                adherence_hits += 1
            elif "short sentence" in policy_text and len(canonical_prediction.split()) <= 8:
                adherence_hits += 1
            elif "benchmark target style" in policy_text and answer_format_score(
                prediction,
                question_type,
                answer_style=answer_style,
                content_type=content_type,
            ) >= 0.5:
                adherence_hits += 1
            elif policy_text in normalized_prediction:
                adherence_hits += 1
        for rule in skill.negative_rules:
            rule_text = normalize_answer(rule)
            if not rule_text:
                continue
            violation_total += 1
            if any(fragment in normalized_prediction for fragment in rule_text.split()[:3]):
                violation_hits += 1

    adherence = adherence_hits / adherence_total if adherence_total else 0.0
    violation = violation_hits / violation_total if violation_total else 0.0
    return float(adherence), float(violation)


def compute_reward_breakdowns(
    predictions: List[str],
    reference: str,
    question_type: str,
    alpha: float,
    beta: float,
    agreement_weight: float = 0.75,
    format_weight: float = 0.15,
    conservativeness_weight: float = 0.10,
    skills: Optional[Sequence[SkillArtifact]] = None,
    adherence_reward_weight: float = 0.0,
    violation_penalty: float = 0.0,
    semantic_encoder: Optional[SemanticEncoder] = None,
    answer_style: str | None = None,
    content_type: str | None = None,
) -> List[Dict[str, float]]:
    if semantic_encoder is not None:
        semantic_scores = semantic_encoder.similarity_batch(
            [
                canonical_answer(
                    prediction,
                    question_type,
                    answer_style=answer_style,
                    content_type=content_type,
                )
                for prediction in predictions
            ],
            canonical_answer(
                reference,
                question_type,
                answer_style=answer_style,
                content_type=content_type,
            ),
        )
    else:
        semantic_scores = semantic_similarity_batch(
            predictions,
            reference,
            question_type,
            answer_style=answer_style,
            content_type=content_type,
        )
    results: List[Dict[str, float]] = []
    for prediction, semantic in zip(predictions, semantic_scores):
        binary = exact_match(
            prediction,
            reference,
            question_type,
            answer_style=answer_style,
            content_type=content_type,
        )
        jaccard = jaccard_similarity(
            prediction,
            reference,
            question_type,
            answer_style=answer_style,
            content_type=content_type,
        )
        format_score = answer_format_score(
            prediction,
            question_type,
            answer_style=answer_style,
            content_type=content_type,
        )
        conservative = conservativeness_score(prediction)
        adherence, violation = skill_adherence_score(
            prediction,
            skills or [],
            question_type,
            answer_style=answer_style,
            content_type=content_type,
        )
        if question_type == "closed" and answer_style in {None, "yes_no"}:
            agreement = binary
        else:
            agreement = alpha * binary + beta * jaccard + (1.0 - alpha - beta) * semantic
        total = (
            agreement_weight * agreement
            + format_weight * format_score
            + conservativeness_weight * conservative
            + adherence_reward_weight * adherence
            - violation_penalty * violation
        )
        results.append(
            {
                "binary": float(binary),
                "jaccard": float(jaccard),
                "semantic": float(semantic),
                "agreement": float(agreement),
                "format": float(format_score),
                "conservativeness": float(conservative),
                "skill_adherence": float(adherence),
                "skill_violation": float(violation),
                "total": float(total),
            }
        )
    return results
