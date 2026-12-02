from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from PIL import Image
from pydantic import ValidationError

from skillevomedvqa.config import ExperimentConfig, ModelRouterConfig
from skillevomedvqa.modeling import HFMultimodalInferenceEngine
from skillevomedvqa.pipeline import SkillEvoMedVQAPipeline
from skillevomedvqa.types import MedicalVQASample


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROUTER_SKILL_PATH = PROJECT_ROOT / "configs" / "skills" / "our_model_router.yaml"
V3_ROUTER_SKILL_PATH = PROJECT_ROOT / "configs" / "skills" / "our_model_router_v3.yaml"
OUR_METHOD = "adaptive_router_strict_dual_visual_open"


def _config(skill_path: Path = ROUTER_SKILL_PATH) -> ExperimentConfig:
    return ExperimentConfig.model_validate(
        {
            "experiment_name": "router-test",
            "method": OUR_METHOD,
            "dataset": {"name": "mock"},
            "model": {
                "backend": "oracle_stub",
                "local_model_path": "/tmp/unused-model",
                "system_prompt": "test",
            },
            "model_router": {
                "enabled": True,
                "skill_path": str(skill_path),
                "allowed_routes": ["skill", "grpo", "dual"],
                "fallback_route": "skill",
                "temperature": 0.0,
            },
        }
    )


def _pipeline(skill_path: Path = ROUTER_SKILL_PATH) -> SkillEvoMedVQAPipeline:
    pipeline = SkillEvoMedVQAPipeline.__new__(SkillEvoMedVQAPipeline)
    pipeline.config = _config(skill_path)
    pipeline.project_root = PROJECT_ROOT
    pipeline.model_router_skill_path = None
    pipeline.model_router_skill_text = ""
    pipeline.model_router_skill_sha256 = None
    pipeline.model_router_skill_id = None
    pipeline.model_router_skill_version = None
    pipeline._load_model_router_skill()
    return pipeline


def _sample(
    *,
    difficulty: str = "hard",
    question_type: str = "OPEN",
    content_type: str = "Abnormality",
) -> MedicalVQASample:
    return MedicalVQASample(
        sample_id="router_001",
        dataset_name="router-test",
        split="test",
        question="What visible finding is present?",
        answer="SECRET REFERENCE ANSWER",
        image=None,
        question_type=question_type,
        metadata={"difficulty_proxy": difficulty, "content_type": content_type},
    )


class _RouterEngine:
    def __init__(self, *outputs: str):
        self.outputs = list(outputs)
        self.prompts: list[str] = []

    def generate_router_decision(self, prompt, **_kwargs) -> str:
        self.prompts.append(prompt)
        return self.outputs.pop(0)


def test_enabled_router_requires_skill_path() -> None:
    with pytest.raises(ValidationError, match="skill_path"):
        ModelRouterConfig(enabled=True)


def test_router_retry_and_grpo_budget_validation() -> None:
    with pytest.raises(ValidationError, match="policy_retry_attempts"):
        ModelRouterConfig(policy_retry_attempts=-1)
    with pytest.raises(ValidationError, match="grpo_update_budget"):
        ModelRouterConfig(grpo_update_budget=0)


def test_router_config_rejects_removed_base_sc4_route() -> None:
    with pytest.raises(ValidationError, match="base_sc4"):
        ModelRouterConfig(
            enabled=True,
            skill_path=str(ROUTER_SKILL_PATH),
            allowed_routes=["base_sc4", "skill", "grpo", "dual"],
        )


def test_archived_v3_router_remains_resume_compatible() -> None:
    pipeline = _pipeline(V3_ROUTER_SKILL_PATH)
    pipeline.engine = _RouterEngine(
        '{"route":"skill","reason":"legacy route","confidence":1.0}'
    )

    route, decision = pipeline._model_route_method(
        _sample(question_type="CLOSED"),
        SimpleNamespace(content_type_hint="abnormality"),
        stage="pre_retrieval",
        model_call_index=1,
    )
    summary = pipeline._model_router_summary(
        [{"best_candidate": {"metadata": {"router_decision": decision, "router_decisions": [decision]}}}]
    )

    assert pipeline.model_router_skill_sha256 == "53f72688b3e233791258cdd35559d66845efc870ce666e6b7f38a9907fb5301c"
    assert pipeline.model_router_decision_table == []
    assert route == "skill"
    assert decision["policy_audited"] is False
    assert summary["policy_audit_decision_count"] == 0


def test_repository_router_skill_defines_every_allowed_route() -> None:
    payload = yaml.safe_load(ROUTER_SKILL_PATH.read_text(encoding="utf-8"))
    assert payload["skill_id"] == "our-model-router-v4"
    assert payload["version"] == "4.0.0"
    assert set(payload["routes"]) == {"skill", "grpo", "dual"}
    assert [row["rule_id"] for row in payload["decision_table"]] == [
        "open_reusable_skill",
        "open_color_grpo_replaces_bs4",
        "open_other_grpo",
        "closed_pre_retrieval_skill",
        "closed_hard_strict_dual",
        "closed_post_retrieval_skill",
    ]
    assert set(payload["decision_rules"]) == {
        "open",
        "closed_pre_retrieval",
        "closed_post_retrieval",
    }
    open_rules = " ".join(payload["decision_rules"]["open"]).lower()
    assert "content_type is color, select grpo" in open_rules
    assert "base_sc4" not in payload["routes"]


@pytest.mark.parametrize("mutation", ["scope", "rules", "routes"])
def test_router_skill_rejects_protocol_drift(tmp_path: Path, mutation: str) -> None:
    payload = yaml.safe_load(ROUTER_SKILL_PATH.read_text(encoding="utf-8"))
    if mutation == "scope":
        payload["scope"] = "shared"
        expected = "scope"
    elif mutation == "rules":
        payload["decision_rules"].pop("closed_post_retrieval")
        expected = "decision rules"
    else:
        payload["routes"]["base"] = "unexpected"
        expected = "exactly match"
    skill_path = tmp_path / "router.yaml"
    skill_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    with pytest.raises(ValueError, match=expected):
        _pipeline(skill_path)


@pytest.mark.parametrize("method", ["base", "base_sc4", "skill", "grpo", "dual"])
def test_non_our_methods_never_enable_model_router(method: str) -> None:
    pipeline = _pipeline()
    pipeline.config.method = method
    assert pipeline._uses_model_router() is False


def test_router_prompt_uses_labeled_pre_retrieval_inputs_only() -> None:
    pipeline = _pipeline()
    sample = _sample(content_type="Modality")
    prompt, inputs = pipeline._model_router_prompt(
        sample,
        SimpleNamespace(content_type_hint="modality"),
        stage="pre_retrieval",
    )

    assert inputs["difficulty_label"] == "hard"
    assert inputs["openness_label"] == "open"
    assert inputs["content_type"] == "modality"
    assert inputs["retrieval"]["available"] is False
    assert inputs["retrieval"]["top_score"] is None
    assert "stage: pre_retrieval" in prompt
    assert "difficulty_label: hard" in prompt
    assert "openness_label: open" in prompt
    assert "content_type: modality" in prompt
    assert "our-model-router-v4" in prompt
    assert sample.question not in prompt
    assert "SECRET REFERENCE ANSWER" not in prompt


def test_router_prompt_uses_post_retrieval_inputs_and_thresholds() -> None:
    pipeline = _pipeline()
    prompt, inputs = pipeline._model_router_prompt(
        _sample(question_type="CLOSED"),
        SimpleNamespace(content_type_hint="abnormality"),
        stage="post_retrieval",
        retrieval_confidence={
            "top_score": 0.81,
            "top_content_match": True,
            "top_family_support_count": 4,
            "top_family_average_exact_match": 0.8,
        },
    )

    assert inputs["retrieval"] == {
        "available": True,
        "top_score": 0.81,
        "top_content_match": True,
        "top_family_support_count": 4,
        "top_family_average_exact_match": 0.8,
    }
    assert inputs["thresholds"] == {
        "require_content_match": True,
        "strict_dual_min_retrieval_score": 0.75,
        "strict_dual_min_family_support": 3,
        "strict_dual_min_family_exact_match": 0.75,
    }
    assert "stage: post_retrieval" in prompt


@pytest.mark.parametrize(
    ("difficulty", "question_type", "content_type", "stage", "retrieval", "expected"),
    [
        ("easy", "OPEN", "Modality", "pre_retrieval", None, ("open_reusable_skill", "skill")),
        ("easy", "OPEN", "Color", "post_retrieval", {}, ("open_color_grpo_replaces_bs4", "grpo")),
        ("hard", "OPEN", "Abnormality", "post_retrieval", {}, ("open_other_grpo", "grpo")),
        ("hard", "CLOSED", "Organ", "pre_retrieval", None, ("closed_pre_retrieval_skill", "skill")),
        (
            "hard",
            "CLOSED",
            "Organ",
            "post_retrieval",
            {
                "top_score": 0.8,
                "top_content_match": True,
                "top_family_support_count": 3,
                "top_family_average_exact_match": 0.8,
            },
            ("closed_hard_strict_dual", "dual"),
        ),
        (
            "easy",
            "CLOSED",
            "Organ",
            "post_retrieval",
            {
                "top_score": 0.9,
                "top_content_match": True,
                "top_family_support_count": 10,
                "top_family_average_exact_match": 1.0,
            },
            ("closed_post_retrieval_skill", "skill"),
        ),
    ],
)
def test_router_decision_table_first_match(
    difficulty: str,
    question_type: str,
    content_type: str,
    stage: str,
    retrieval: dict | None,
    expected: tuple[str, str],
) -> None:
    pipeline = _pipeline()
    inputs = pipeline._model_router_inputs(
        _sample(difficulty=difficulty, question_type=question_type, content_type=content_type),
        SimpleNamespace(content_type_hint=content_type.lower()),
        stage,
        retrieval,
    )

    matched = pipeline._expected_model_router_rule(inputs)

    assert (matched["rule_id"], matched["route"]) == expected


def test_router_retries_policy_violation_and_recovers() -> None:
    pipeline = _pipeline()
    pipeline.engine = _RouterEngine(
        '{"rule_id":"open_other_grpo","route":"grpo","reason":"wrong rule","confidence":1.0}',
        '{"rule_id":"open_reusable_skill","route":"skill","reason":"corrected","confidence":1.0}',
    )

    route, decision = pipeline._model_route_method(
        _sample(difficulty="easy", question_type="OPEN", content_type="Size"),
        SimpleNamespace(content_type_hint="size"),
        stage="pre_retrieval",
        model_call_index=1,
    )

    assert route == "skill"
    assert decision["rule_id"] == "open_reusable_skill"
    assert decision["attempt_count"] == 2
    assert decision["initial_policy_violation"] is True
    assert decision["policy_retry_recovered"] is True
    assert decision["policy_compliant"] is True
    assert "POLICY AUDIT" in pipeline.engine.prompts[1]


def test_router_unresolved_policy_violation_uses_auditable_fallback() -> None:
    pipeline = _pipeline()
    wrong = '{"rule_id":"open_other_grpo","route":"grpo","reason":"wrong rule","confidence":1.0}'
    pipeline.engine = _RouterEngine(wrong, wrong)

    route, decision = pipeline._model_route_method(
        _sample(difficulty="easy", question_type="OPEN", content_type="Size"),
        SimpleNamespace(content_type_hint="size"),
        stage="pre_retrieval",
        model_call_index=1,
    )
    summary = pipeline._model_router_summary(
        [{"best_candidate": {"metadata": {"router_decision": decision, "router_decisions": [decision]}}}]
    )

    assert route == "skill"
    assert decision["fallback_used"] is True
    assert decision["policy_compliant"] is False
    assert summary["model_call_count"] == 2
    assert summary["policy_violation_count"] == 1
    assert summary["unresolved_policy_violation_count"] == 1
    assert summary["policy_retry_count"] == 1


def test_grpo_update_budget_is_spread_and_resume_safe() -> None:
    pipeline = _pipeline()
    pipeline.config.model_router.grpo_update_budget = 52

    assert pipeline._grpo_update_budget_allows(1, 800, 0) is True
    assert pipeline._grpo_update_budget_allows(1, 800, 1) is False
    assert pipeline._grpo_update_budget_allows(16, 800, 1) is True
    assert pipeline._grpo_update_budget_allows(719, 800, 46) is True
    assert pipeline._grpo_update_budget_allows(719, 800, 47) is False
    assert pipeline._grpo_update_budget_allows(800, 800, 51) is True
    assert pipeline._grpo_update_budget_allows(800, 800, 52) is False


def test_router_model_messages_are_text_only() -> None:
    engine = HFMultimodalInferenceEngine.__new__(HFMultimodalInferenceEngine)
    engine.config = SimpleNamespace(system_prompt="router system")
    captured: dict = {}

    def fake_generate(messages, **kwargs):
        captured["messages"] = messages
        captured["kwargs"] = kwargs
        return '{"route":"skill","reason":"rule","confidence":1.0}'

    engine._generate_from_messages = fake_generate

    engine.generate_router_decision(
        "routing inputs",
        max_new_tokens=32,
        temperature=0.0,
        top_p=1.0,
    )
    messages = captured["messages"]

    assert messages[1]["content"] == [{"type": "text", "text": "routing inputs"}]
    assert all(item.get("type") != "image" for item in messages[1]["content"])
    assert captured["kwargs"]["use_adapter"] is False


def test_router_requires_explicit_dataset_labels() -> None:
    pipeline = _pipeline()
    with pytest.raises(ValueError, match="difficulty_proxy"):
        pipeline._model_router_prompt(
            _sample(difficulty=""), SimpleNamespace(content_type_hint=None), "pre_retrieval"
        )
    with pytest.raises(ValueError, match="question_type"):
        pipeline._model_router_prompt(
            _sample(question_type=""), SimpleNamespace(content_type_hint=None), "pre_retrieval"
        )


def test_model_replaces_both_legacy_route_decisions() -> None:
    pipeline = _pipeline()
    pipeline.engine = _RouterEngine(
        '{"rule_id":"closed_pre_retrieval_skill","route":"skill","reason":"closed pre-retrieval rule","confidence":1.0}',
        '{"rule_id":"closed_hard_strict_dual","route":"dual","reason":"all strict-dual conditions pass","confidence":1.0}',
    )
    pipeline._route_method = lambda *_args, **_kwargs: pytest.fail("legacy router was called")
    sample = _sample(question_type="CLOSED")

    route, first_decision = pipeline._select_route_before_execution(
        sample, SimpleNamespace(content_type_hint="abnormality")
    )
    final_route, second_decision = pipeline._route_after_retrieval(
        sample,
        SimpleNamespace(content_type_hint="abnormality"),
        route,
        {
            "top_score": 0.8,
            "top_content_match": True,
            "top_family_support_count": 3,
            "top_family_average_exact_match": 0.8,
        },
    )

    assert route == "skill"
    assert final_route == "dual"
    assert first_decision["stage"] == "pre_retrieval"
    assert first_decision["model_call_index"] == 1
    assert second_decision["stage"] == "post_retrieval"
    assert second_decision["model_call_index"] == 2
    assert second_decision["used_task_question"] is False
    assert second_decision["used_task_image"] is False
    assert second_decision["used_reference_answer"] is False
    assert len(pipeline.engine.prompts) == 2


def test_invalid_model_route_uses_auditable_fallback() -> None:
    pipeline = _pipeline()
    decision = pipeline._parse_model_router_response(
        '{"route":"content_type_rule","reason":"invalid","confidence":4}'
    )

    assert decision["route"] == "skill"
    assert decision["fallback_used"] is True
    assert decision["parse_error"] == "router selected a route outside allowed_routes"
    assert decision["confidence"] == 1.0

    nonfinite = pipeline._parse_model_router_response(
        '{"route":"skill","reason":"valid route","confidence":NaN}'
    )
    assert nonfinite["fallback_used"] is False
    assert nonfinite["confidence"] == 0.0

    removed_bs4 = pipeline._parse_model_router_response(
        '{"route":"base_sc4","reason":"removed route","confidence":1.0}'
    )
    assert removed_bs4["route"] == "skill"
    assert removed_bs4["fallback_used"] is True
    assert removed_bs4["parse_error"] == "router selected a route outside allowed_routes"


def test_router_summary_includes_resumed_decisions_and_fallbacks() -> None:
    pipeline = _pipeline()
    records = []
    for route, confidence, fallback in (("dual", 0.8, False), ("skill", 0.2, True)):
        first = {
            "source": "model",
            "rule_id": "closed_pre_retrieval_skill",
            "route": "skill",
            "confidence": 1.0,
            "fallback_used": False,
            "parse_error": None,
            "difficulty_label": "hard",
            "openness_label": "closed",
            "stage": "pre_retrieval",
            "latency_seconds": 0.1,
            "policy_audited": True,
            "initial_policy_violation": False,
            "policy_compliant": True,
            "policy_retry_count": 0,
            "policy_retry_recovered": False,
        }
        final = {
            "source": "model",
            "rule_id": "closed_hard_strict_dual" if route == "dual" else "wrong_rule",
            "route": route,
            "confidence": confidence,
            "fallback_used": fallback,
            "parse_error": "bad output" if fallback else None,
            "difficulty_label": "hard",
            "openness_label": "closed",
            "stage": "post_retrieval",
            "latency_seconds": 0.15,
            "policy_audited": True,
            "initial_policy_violation": fallback,
            "policy_compliant": not fallback,
            "policy_retry_count": 0,
            "policy_retry_recovered": False,
        }
        records.append(
            {
                "best_candidate": {
                    "metadata": {
                        "router_decision": final,
                        "router_decisions": [first, final],
                    }
                }
            }
        )

    summary = pipeline._model_router_summary(records)

    assert summary["decision_count"] == 2
    assert summary["model_call_count"] == 4
    assert summary["model_calls_per_sample"] == 2.0
    assert summary["fallback_count"] == 1
    assert summary["fallback_rate"] == 0.25
    assert summary["mean_confidence"] == 0.5
    assert summary["total_latency_seconds"] == 0.5
    assert summary["mean_latency_seconds"] == 0.125
    assert summary["route_counts"] == {"dual": 1, "skill": 1}
    assert summary["label_pair_counts"] == {"hard|closed": 2}
    assert summary["label_route_counts"] == {"hard|closed": {"dual": 1, "skill": 1}}
    assert summary["stage_route_counts"] == {
        "post_retrieval": {"dual": 1, "skill": 1},
        "pre_retrieval": {"skill": 2},
    }
    assert summary["policy_audit_decision_count"] == 4
    assert summary["policy_violation_count"] == 1
    assert summary["unresolved_policy_violation_count"] == 1


def test_model_router_resume_rejects_legacy_or_changed_skill() -> None:
    pipeline = _pipeline()
    pipeline.existing_trace_records = [{"best_candidate": {"metadata": {}}}]
    with pytest.raises(ValueError, match="legacy traces"):
        pipeline._validate_model_router_resume_records()

    current_hash = pipeline.model_router_skill_sha256
    pipeline.existing_trace_records = [
        {
            "best_candidate": {
                "metadata": {
                    "router_decision": {
                        "source": "model",
                        "router_skill_sha256": current_hash,
                    },
                    "router_decisions": [
                        {
                            "source": "model",
                            "stage": "post_retrieval",
                            "model_call_index": 1,
                            "router_skill_sha256": current_hash,
                        }
                    ],
                }
            }
        }
    ]
    with pytest.raises(ValueError, match="two-stage"):
        pipeline._validate_model_router_resume_records()

    different_hash = hashlib.sha256(b"different").hexdigest()
    pipeline.existing_trace_records = [
        {
            "best_candidate": {
                "metadata": {
                    "router_decision": {
                        "source": "model",
                        "router_skill_sha256": different_hash,
                        "allowed_routes": list(pipeline.config.model_router.allowed_routes),
                        "fallback_route": pipeline.config.model_router.fallback_route,
                    },
                    "router_decisions": [
                        {
                            "source": "model",
                            "stage": stage,
                            "model_call_index": call_index,
                            "router_skill_sha256": different_hash,
                        }
                        for call_index, stage in enumerate(
                            ("pre_retrieval", "post_retrieval"), start=1
                        )
                    ],
                }
            }
        }
    ]
    with pytest.raises(ValueError, match="routing skill differs"):
        pipeline._validate_model_router_resume_records()


def test_model_router_resume_accepts_matching_two_stage_protocol() -> None:
    pipeline = _pipeline()
    current_hash = pipeline.model_router_skill_sha256
    calls = [
        {
            "source": "model",
            "stage": stage,
            "model_call_index": call_index,
            "router_skill_sha256": current_hash,
        }
        for call_index, stage in enumerate(("pre_retrieval", "post_retrieval"), start=1)
    ]
    final = {
        **calls[-1],
        "allowed_routes": list(pipeline.config.model_router.allowed_routes),
        "fallback_route": pipeline.config.model_router.fallback_route,
    }
    pipeline.existing_trace_records = [
        {
            "best_candidate": {
                "metadata": {
                    "router_decision": final,
                    "router_decisions": calls,
                }
            }
        }
    ]

    pipeline._validate_model_router_resume_records()


def test_oracle_smoke_run_persists_router_decision_and_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    image_path = tmp_path / "image.png"
    Image.new("RGB", (16, 16), color="white").save(image_path)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            [
                {
                    "sample_id": "router_001",
                    "split": "test",
                    "question": "Is the image normal?",
                    "answer": "No",
                    "image_path": image_path.name,
                    "question_type": "CLOSED",
                    "metadata": {
                        "difficulty_proxy": "easy",
                        "content_type": "Abnormality",
                    },
                }
            ]
        ),
        encoding="utf-8",
    )
    config = _config()
    config.output_dir = str(tmp_path / "logs")
    config.dataset.name = "router-test"
    config.dataset.manifest_path = str(manifest_path)
    config.dataset.eval_split = "test"
    config.dataset.max_samples = 1
    config.runtime.log_group = "router-smoke"
    config.runtime.show_progress = False
    config.runtime.save_traces = True

    pipeline = SkillEvoMedVQAPipeline(config, PROJECT_ROOT)
    try:
        summary = pipeline.run()
    finally:
        pipeline.close()

    trace_path = Path(config.output_dir) / "router-smoke" / "router-test" / "traces.jsonl"
    trace = json.loads(trace_path.read_text(encoding="utf-8").strip())
    metadata = trace["best_candidate"]["metadata"]
    decision = metadata["router_decision"]
    assert decision["route"] == "skill"
    assert decision["stage"] == "post_retrieval"
    assert decision["difficulty_label"] == "easy"
    assert decision["openness_label"] == "closed"
    assert len(metadata["router_decisions"]) == 2
    assert summary["model_router_stats"]["decision_count"] == 1
    assert summary["model_router_stats"]["model_call_count"] == 2
    assert summary["model_router_stats"]["fallback_count"] == 0
