from __future__ import annotations

from pathlib import Path

import pytest

from skillevomedvqa.config import ExperimentConfig


def _config(runtime: dict | None = None) -> ExperimentConfig:
    return ExperimentConfig.model_validate(
        {
            "experiment_name": "skill",
            "method": "skill",
            "output_dir": "logs",
            "dataset": {"name": "test"},
            "model": {
                "backend": "echo",
                "local_model_path": "unused",
                "system_prompt": "test",
            },
            "runtime": runtime or {},
        }
    )


def test_fresh_run_builds_date_mark_group() -> None:
    config = _config({"log_mark": "visual_open_v2"})

    assert config.prepare_output_layout(run_date="20260715") == "20260715_visual_open_v2"
    assert config.resolve_output_dir(Path("/repo")) == Path("/repo/logs/20260715_visual_open_v2/skill")


def test_resume_requires_explicit_log_group() -> None:
    config = _config({"resume": True, "log_mark": "visual_open_v2"})

    with pytest.raises(ValueError, match="runtime.log_group"):
        config.prepare_output_layout(run_date="20260715")


def test_resume_uses_named_log_group() -> None:
    config = _config(
        {
            "resume": True,
            "log_mark": "visual_open_v2",
            "log_group": "20260714_visual_open_v1",
        }
    )

    assert config.resolve_output_dir(Path("/repo")) == Path("/repo/logs/20260714_visual_open_v1/skill")


@pytest.mark.parametrize("field", ["log_mark", "log_group"])
def test_log_folder_fields_reject_path_traversal(field: str) -> None:
    with pytest.raises(ValueError):
        _config({field: "../outside"})
