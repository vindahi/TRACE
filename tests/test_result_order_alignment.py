from __future__ import annotations

from scripts.align_static_results import align_records, recompute_summary


def _record(sample_id: str, accuracy: float) -> dict:
    return {
        "sample": {"sample_id": sample_id, "dataset_name": "old"},
        "metrics": {"accuracy": accuracy},
    }


def test_align_records_uses_manifest_order_and_recomputes_prefixes() -> None:
    records = [_record("eval", 0.0), _record("cold", 1.0)]
    manifest = [{"sample_id": "cold"}, {"sample_id": "eval"}]

    aligned = align_records(records, manifest, dataset_name="dataset_visual_open_1000")

    assert [row["sample"]["sample_id"] for row in aligned] == ["cold", "eval"]
    assert aligned[0]["sample"]["dataset_name"] == "dataset_visual_open_1000"
    assert aligned[0]["prefix_metrics_snapshot"] == {"accuracy": 1.0, "count": 1.0}
    assert aligned[1]["prefix_metrics_snapshot"] == {"accuracy": 0.5, "count": 2.0}


def test_recompute_summary_uses_aligned_curve(tmp_path) -> None:
    manifest_path = tmp_path / "ordered.json"
    manifest_path.write_text('[{"sample_id":"cold"},{"sample_id":"eval"}]\n', encoding="utf-8")
    records = [_record("cold", 1.0), _record("eval", 0.0)]

    summary = recompute_summary(
        records,
        {"method": "base", "prefix_metrics": {"1": {}, "2": {}}},
        dataset_name="dataset_visual_open_1000",
        manifest_path=manifest_path,
    )

    assert summary["accuracy"] == 0.5
    assert summary["aulc"]["accuracy"] == 0.75
    assert summary["ordering_protocol"]["name"] == "coldstart200_then_eval800"
