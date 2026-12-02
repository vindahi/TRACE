from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from skillevomedvqa.pipeline import SkillEvoMedVQAPipeline
from skillevomedvqa.types import MedicalVQASample


def _record(dataset_name: str = "old_dataset") -> dict:
    return {
        "sample": {
            "sample_id": "legacy_0001",
            "dataset_name": dataset_name,
            "split": "test",
            "question": "Does this image look normal?",
            "answer": "No",
            "question_type": "closed",
            "metadata": {"qid": 1256, "source_sample_id": "1256"},
        },
        "metrics": {"accuracy": 1.0},
    }


def _resume_shell(traces_path: Path) -> SkillEvoMedVQAPipeline:
    pipeline = SkillEvoMedVQAPipeline.__new__(SkillEvoMedVQAPipeline)
    pipeline.traces_path = traces_path
    pipeline.existing_trace_records = []
    pipeline.processed_sample_keys = set()
    return pipeline


def test_resume_key_survives_dataset_rename() -> None:
    pipeline = SkillEvoMedVQAPipeline.__new__(SkillEvoMedVQAPipeline)
    legacy = _record()
    current = MedicalVQASample(
        sample_id="datasetnew_0002",
        dataset_name="dataset_visual_open_1000",
        split="test",
        question="Does this image look normal?",
        answer="No",
        question_type="closed",
        image=None,
        metadata={"qid": 1256, "source_sample_id": "1256"},
    )
    assert pipeline._sample_key(legacy) == pipeline._sample_key(current)


def test_resume_truncates_only_an_incomplete_final_jsonl_record(tmp_path: Path) -> None:
    traces_path = tmp_path / "traces.jsonl"
    valid_line = json.dumps(_record(), ensure_ascii=False).encode("utf-8") + b"\n"
    traces_path.write_bytes(valid_line + b'{"sample": {"sample_id": "interrupted"')
    pipeline = _resume_shell(traces_path)

    pipeline._load_existing_traces()

    assert len(pipeline.existing_trace_records) == 1
    assert traces_path.read_bytes() == valid_line


def test_resume_rejects_corruption_before_the_last_record(tmp_path: Path) -> None:
    traces_path = tmp_path / "traces.jsonl"
    traces_path.write_text("{broken}\n" + json.dumps(_record()) + "\n", encoding="utf-8")
    pipeline = _resume_shell(traces_path)

    with pytest.raises(RuntimeError, match="Malformed trace record before EOF"):
        pipeline._load_existing_traces()


def test_resume_deduplicates_repeated_sample_records(tmp_path: Path) -> None:
    traces_path = tmp_path / "traces.jsonl"
    line = json.dumps(_record(), ensure_ascii=False) + "\n"
    traces_path.write_text(line + line, encoding="utf-8")
    pipeline = _resume_shell(traces_path)

    pipeline._load_existing_traces()

    assert len(pipeline.existing_trace_records) == 1
    assert len(pipeline.processed_sample_keys) == 1


def test_frozen_transfer_bank_is_not_overwritten_by_resume_output(tmp_path: Path) -> None:
    loaded_paths: list[Path] = []
    pipeline = SkillEvoMedVQAPipeline.__new__(SkillEvoMedVQAPipeline)
    pipeline.config = SimpleNamespace(
        method="skill",
        transfer=SimpleNamespace(
            freeze_loaded_bank=True,
            init_skill_bank_path="coldstart/skill_bank.yaml",
        ),
    )
    pipeline.skill_bank = SimpleNamespace(load=lambda path: loaded_paths.append(path))
    pipeline.skill_bank_path = tmp_path / "stale_output_bank.yaml"

    pipeline._restore_state()

    assert pipeline._uses_frozen_transfer_bank() is True
    assert loaded_paths == []


def test_nonfrozen_skill_resume_loads_output_bank(tmp_path: Path) -> None:
    loaded_paths: list[Path] = []
    pipeline = SkillEvoMedVQAPipeline.__new__(SkillEvoMedVQAPipeline)
    pipeline.config = SimpleNamespace(
        method="skill",
        transfer=SimpleNamespace(
            freeze_loaded_bank=False,
            init_skill_bank_path=None,
        ),
    )
    pipeline.skill_bank_path = tmp_path / "skill_bank.yaml"
    pipeline.skill_bank = SimpleNamespace(load=lambda path: loaded_paths.append(path))

    pipeline._restore_state()

    assert loaded_paths == [pipeline.skill_bank_path]


def test_frozen_transfer_retrieval_does_not_mutate_reuse_count() -> None:
    skill = SimpleNamespace(skill_id="skill_001", source_stats=SimpleNamespace(reuse_count=7))

    class FakeBank:
        def retrieve(self, *_args, **_kwargs):
            return [skill]

        def render_context(self, _skills):
            return "frozen context"

    pipeline = SkillEvoMedVQAPipeline.__new__(SkillEvoMedVQAPipeline)
    pipeline.config = SimpleNamespace(
        method="skill",
        transfer=SimpleNamespace(
            freeze_loaded_bank=True,
            init_skill_bank_path="coldstart/skill_bank.yaml",
        ),
        retrieval=SimpleNamespace(),
    )
    pipeline.skill_bank = FakeBank()
    pipeline.semantic_encoder = None

    context, retrieved_ids, _retrieved = pipeline._retrieve_context(
        SimpleNamespace(question="question"),
        SimpleNamespace(),
    )

    assert context == "frozen context"
    assert retrieved_ids == ["skill_001"]
    assert skill.source_stats.reuse_count == 7
