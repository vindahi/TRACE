from __future__ import annotations

from closed_model.reorder_completed_runs import _recompute_summary


def _record(sample_id: str, accuracy: float) -> dict:
    return {
        "sample": {
            "sample_id": sample_id,
            "metadata": {},
            "question_type": "closed",
        },
        "query_profile": {},
        "metrics": {
            "accuracy": accuracy,
            "answer_f1": accuracy,
            "recall": accuracy,
            "rouge_l_f1": accuracy,
        },
    }


def test_recompute_closed_summary_uses_canonical_order(tmp_path) -> None:
    manifest_json = tmp_path / "ordered.json"
    manifest_jsonl = tmp_path / "ordered.jsonl"
    manifest_json.write_text("[]\n", encoding="utf-8")
    manifest_jsonl.write_text("", encoding="utf-8")

    summary = _recompute_summary(
        {
            "dataset_json": "original.json",
            "dataset_jsonl": "original.jsonl",
            "aulc": {"accuracy": 0.5},
        },
        [_record("cold", 1.0), _record("eval", 0.0)],
        manifest_json=manifest_json,
        manifest_jsonl=manifest_jsonl,
        manifest_sha256="manifest-hash",
        manifest_jsonl_sha256="manifest-jsonl-hash",
        source_order_sha256="source-order-hash",
        aligned_at="2026-07-17T00:00:00+00:00",
    )

    assert summary["accuracy"] == 0.5
    assert summary["aulc"]["accuracy"] == 0.75
    assert summary["prefix_metrics"] == {}
    assert summary["ordering_protocol"]["previous_aulc"] == {"accuracy": 0.5}
    assert summary["ordering_protocol"]["api_requests_made"] == 0
