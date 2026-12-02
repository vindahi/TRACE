from __future__ import annotations

from typing import Dict, Iterable, List

from .rewards import answer_items, answer_tokens, exact_match


def token_recall(
    prediction: str,
    reference: str,
    question_type: str,
    answer_style: str | None = None,
    content_type: str | None = None,
) -> float:
    pred_tokens = answer_tokens(prediction, question_type, answer_style, content_type)
    ref_tokens = answer_tokens(reference, question_type, answer_style, content_type)
    if not ref_tokens:
        return 1.0 if not pred_tokens else 0.0
    if not pred_tokens:
        return 0.0
    overlap = sum(1 for token in ref_tokens if token in pred_tokens)
    return overlap / len(ref_tokens)


def _lcs_length(tokens_a: List[str], tokens_b: List[str]) -> int:
    rows = len(tokens_a) + 1
    cols = len(tokens_b) + 1
    dp = [[0] * cols for _ in range(rows)]
    for i in range(1, rows):
        for j in range(1, cols):
            if tokens_a[i - 1] == tokens_b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return dp[-1][-1]


def rouge_l_f1(
    prediction: str,
    reference: str,
    question_type: str,
    answer_style: str | None = None,
    content_type: str | None = None,
) -> float:
    pred_tokens = answer_tokens(prediction, question_type, answer_style, content_type)
    ref_tokens = answer_tokens(reference, question_type, answer_style, content_type)
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    lcs = _lcs_length(pred_tokens, ref_tokens)
    precision = lcs / len(pred_tokens)
    recall = lcs / len(ref_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def answer_set_f1(
    prediction: str,
    reference: str,
    question_type: str,
    answer_style: str | None = None,
    content_type: str | None = None,
) -> float:
    pred_items = set(answer_items(prediction, question_type, answer_style, content_type))
    ref_items = set(answer_items(reference, question_type, answer_style, content_type))
    pred_items.discard("")
    ref_items.discard("")
    if not pred_items and not ref_items:
        return 1.0
    if not pred_items or not ref_items:
        return 0.0
    overlap = len(pred_items & ref_items)
    precision = overlap / len(pred_items)
    recall = overlap / len(ref_items)
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def evaluate_prediction(
    prediction: str,
    reference: str,
    question_type: str,
    answer_style: str | None = None,
    content_type: str | None = None,
) -> Dict[str, float]:
    accuracy = exact_match(
        prediction,
        reference,
        question_type,
        answer_style=answer_style,
        content_type=content_type,
    )
    return {
        "accuracy": accuracy,
        "answer_f1": answer_set_f1(prediction, reference, question_type, answer_style, content_type),
        "recall": token_recall(prediction, reference, question_type, answer_style, content_type),
        "rouge_l_f1": rouge_l_f1(prediction, reference, question_type, answer_style, content_type),
    }


def aggregate_metrics(records: Iterable[Dict[str, float]]) -> Dict[str, float]:
    rows = list(records)
    if not rows:
        return {"accuracy": 0.0, "answer_f1": 0.0, "recall": 0.0, "rouge_l_f1": 0.0}
    keys = sorted({key for row in rows for key in row})
    return {key: sum(row.get(key, 0.0) for row in rows) / len(rows) for key in keys}
