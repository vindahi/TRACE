from __future__ import annotations

import argparse
import json
from pathlib import Path

from closed_model import evaluate_slake_closed as evaluator


def _args(**overrides: object) -> argparse.Namespace:
    values = {
        "dataset_names": None,
        "dataset_json": None,
        "dataset_jsonl": None,
        "split": None,
        "start_index": None,
        "max_samples": None,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def _record(sample_id: str) -> dict:
    return {
        "sample": {"sample_id": sample_id, "metadata": {}, "question_type": "closed"},
        "query_profile": {},
        "prediction": "yes",
        "metrics": evaluator.zero_metrics(),
    }


def test_default_datasets_preserve_coldstart_then_eval_order() -> None:
    config_path = Path("closed_model/eval_config.yaml").resolve()
    config = evaluator.load_eval_config(config_path)

    datasets = evaluator.prepare_datasets(config, _args(), config_path.parent)

    assert [dataset.name for dataset in datasets] == ["dataset_visual_open_1000", "dataset2_visual"]
    assert [len(dataset.rows) for dataset in datasets] == [1000, 700]

    slake_cold = evaluator.read_json_manifest(Path("dataset_visual_open_1000/slake_coldstart_200.json"))
    slake_eval = evaluator.read_json_manifest(Path("dataset_visual_open_1000/slake_eval_800.json"))
    vqarad_cold = evaluator.read_json_manifest(Path("dataset2_visual/vqarad_coldstart_100.json"))
    vqarad_eval = evaluator.read_json_manifest(Path("dataset2_visual/vqarad_eval_600.json"))

    assert [row["sample_id"] for row in datasets[0].rows] == [
        row["sample_id"] for row in [*slake_cold, *slake_eval]
    ]
    assert [row["sample_id"] for row in datasets[1].rows] == [
        row["sample_id"] for row in [*vqarad_cold, *vqarad_eval]
    ]


def test_completed_dataset_is_skipped_before_next_dataset_runs(tmp_path, monkeypatch) -> None:
    manifest_path = tmp_path / "dataset" / "manifest.json"
    manifest_jsonl_path = manifest_path.with_suffix(".jsonl")
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text("[]\n", encoding="utf-8")
    manifest_jsonl_path.write_text("", encoding="utf-8")
    (manifest_path.parent / "image.jpg").write_bytes(b"image")
    manifest = evaluator.DatasetManifest(manifest_path, manifest_jsonl_path, "test")

    first = evaluator.PreparedDataset(
        name="first",
        manifests=[manifest],
        rows=[{"sample_id": "done", "image": "image.jpg"}],
        manifest_by_sample_id={"done": manifest_path},
        start_index=1,
        max_samples=None,
    )
    second = evaluator.PreparedDataset(
        name="second",
        manifests=[manifest],
        rows=[{"sample_id": "next", "image": "image.jpg"}],
        manifest_by_sample_id={"next": manifest_path},
        start_index=1,
        max_samples=None,
    )

    model_output_dir = tmp_path / "runs" / "test-model"
    completed_path = model_output_dir / "first" / "predictions.jsonl"
    completed_path.parent.mkdir(parents=True)
    completed_path.write_text(json.dumps(_record("done")) + "\n", encoding="utf-8")

    api_config = {
        "base_url": "https://example.invalid/v1",
        "model": "test-model",
        "key_pool": [{"name": "key_1", "api_key": "secret", "status": "active"}],
    }
    api_config_path = tmp_path / "api.json"
    api_config_path.write_text(json.dumps(api_config), encoding="utf-8")
    key_pool = evaluator.KeyPool(api_config_path, api_config)
    calls: list[str] = []

    def fake_evaluate_sample(row, image_path, manifest_root, dataset_name, config, pool):
        calls.append(str(row["sample_id"]))
        return _record(str(row["sample_id"]))

    monkeypatch.setattr(evaluator, "evaluate_sample", fake_evaluate_sample)
    common = {
        "model_output_dir": model_output_dir,
        "eval_config_path": tmp_path / "eval.yaml",
        "api_config_path": api_config_path,
        "api_config": api_config,
        "eval_config": {},
        "runtime_config": {**api_config, "sleep_seconds": 0},
        "output_config": {},
        "records_config": {},
        "logging_config": {},
        "key_pool": key_pool,
        "resume": True,
        "overwrite": False,
        "continue_on_error": False,
        "progress_every": 10,
    }

    first_summary = evaluator.run_prepared_dataset(first, **common)
    second_summary = evaluator.run_prepared_dataset(second, **common)

    assert calls == ["next"]
    assert first_summary["status"] == "completed"
    assert second_summary["status"] == "completed"
    assert (model_output_dir / "second" / "predictions.jsonl").is_file()
