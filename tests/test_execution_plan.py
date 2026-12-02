from __future__ import annotations

from copy import deepcopy

from skillevomedvqa.config import ExperimentConfig
from skillevomedvqa.execution import resolve_execution_plan


def _config(method: str, backend: str = "auto") -> ExperimentConfig:
    return ExperimentConfig.model_validate(
        {
            "experiment_name": "execution-test",
            "method": method,
            "dataset": {"name": "mock"},
            "model": {
                "backend": backend,
                "model_family": "qwen3_5",
                "local_model_path": "/tmp/mock-model",
                "system_prompt": "test",
            },
        }
    )


def test_inference_only_auto_uses_all_visible_devices_for_vllm() -> None:
    config = _config("base_sc4")
    plan = resolve_execution_plan(config, visible_cuda_device_count=3)
    assert plan.resolved_backend == "vllm_hybrid"
    assert plan.vllm_device_ids == (0, 1, 2)
    assert plan.hf_device_ids == ()
    assert plan.vllm_tensor_parallel_size == 3
    assert config.model.vllm_enable_lora is False
    assert config.model.vllm_max_num_seqs >= 32


def test_two_gpu_grpo_splits_rollout_and_training_devices() -> None:
    config = _config("grpo")
    plan = resolve_execution_plan(config, visible_cuda_device_count=2)
    assert plan.resolved_backend == "vllm_hybrid"
    assert plan.vllm_device_ids == (0,)
    assert plan.hf_device_ids == (1,)
    assert plan.execution_mode == "vllm_rollout_hf_training_split"
    assert config.model.vllm_enable_lora is True


def test_grpo_idle_reservation_is_recorded_for_training_devices() -> None:
    config = _config("our")
    config.model.grpo_idle_memory_reservation_fraction = 0.5
    plan = resolve_execution_plan(
        config,
        visible_cuda_device_count=3,
        cuda_free_memory_bytes=[46 * 1024**3, 38 * 1024**3, 42 * 1024**3],
        cuda_total_memory_bytes=[48 * 1024**3] * 3,
    )

    assert plan.resolved_backend == "vllm_hybrid"
    assert plan.grpo_idle_memory_reservation_fraction == 0.5
    assert plan.grpo_idle_memory_reservation_device_ids == plan.hf_device_ids


def test_grpo_idle_reservation_is_disabled_for_standalone_grpo() -> None:
    config = _config("grpo")
    config.model.grpo_idle_memory_reservation_fraction = 0.5
    plan = resolve_execution_plan(
        config,
        visible_cuda_device_count=2,
        cuda_free_memory_bytes=[46 * 1024**3, 42 * 1024**3],
        cuda_total_memory_bytes=[48 * 1024**3] * 2,
    )

    assert plan.resolved_backend == "vllm_hybrid"
    assert plan.grpo_idle_memory_reservation_fraction == 0.0
    assert plan.grpo_idle_memory_reservation_device_ids == ()
    assert config.model.grpo_idle_memory_reservation_fraction == 0.0


def test_grpo_idle_reservation_excludes_a_busy_training_device() -> None:
    config = _config("our")
    config.model.grpo_idle_memory_reservation_fraction = 0.5
    plan = resolve_execution_plan(
        config,
        visible_cuda_device_count=3,
        cuda_free_memory_bytes=[46 * 1024**3, 20 * 1024**3, 42 * 1024**3],
        cuda_total_memory_bytes=[48 * 1024**3] * 3,
    )

    assert plan.resolved_backend == "vllm_hybrid"
    assert plan.vllm_device_ids == (0,)
    assert plan.hf_device_ids == (2,)
    assert plan.grpo_idle_memory_reservation_device_ids == (2,)


def test_grpo_idle_reservation_shortage_triggers_safe_fallback() -> None:
    config = _config("our")
    config.model.grpo_idle_memory_reservation_fraction = 0.5
    plan = resolve_execution_plan(
        config,
        visible_cuda_device_count=3,
        cuda_free_memory_bytes=[46 * 1024**3, 20 * 1024**3, 22 * 1024**3],
        cuda_total_memory_bytes=[48 * 1024**3] * 3,
    )

    assert plan.resolved_backend == "hf_multimodal"
    assert plan.low_memory_fallback is True
    assert plan.fallback_reason is not None
    assert "reservation:" in plan.fallback_reason
    assert "gpu1=20.00GiB<24.00GiB" in plan.fallback_reason
    assert "gpu2=22.00GiB<24.00GiB" in plan.fallback_reason
    assert plan.grpo_idle_memory_reservation_fraction == 0.0
    assert plan.grpo_idle_memory_reservation_device_ids == ()


def test_auto_partition_prefers_freest_device_for_vllm() -> None:
    config = _config("grpo")
    plan = resolve_execution_plan(
        config,
        visible_cuda_device_count=2,
        cuda_free_memory_bytes=[30 * 1024**3, 45 * 1024**3],
    )
    assert plan.vllm_device_ids == (1,)
    assert plan.hf_device_ids == (0,)


def test_low_memory_multigpu_grpo_falls_back_to_sharded_hf() -> None:
    config = _config("grpo")
    plan = resolve_execution_plan(
        config,
        visible_cuda_device_count=2,
        cuda_free_memory_bytes=[15 * 1024**3, 17 * 1024**3],
    )
    assert plan.resolved_backend == "hf_multimodal"
    assert plan.execution_mode == "hf_multigpu_low_memory_fallback"
    assert plan.vllm_device_ids == ()
    assert plan.hf_device_ids == (0, 1)
    assert plan.low_memory_fallback is True
    assert config.model.hf_low_memory_fallback is True


def test_inference_only_excludes_devices_that_cannot_safely_host_vllm() -> None:
    config = _config("base_sc4")
    config.model.vllm_gpu_memory_utilization = 0.72
    plan = resolve_execution_plan(
        config,
        visible_cuda_device_count=2,
        cuda_free_memory_bytes=[40 * 1024**3, 16 * 1024**3],
        cuda_total_memory_bytes=[48 * 1024**3, 48 * 1024**3],
    )
    assert plan.vllm_device_ids == (0,)
    assert plan.vllm_tensor_parallel_size == 1


def test_fallback_reason_only_lists_thresholds_that_failed() -> None:
    config = _config("our")
    config.model.vllm_gpu_memory_utilization = 0.72
    plan = resolve_execution_plan(
        config,
        visible_cuda_device_count=2,
        cuda_free_memory_bytes=[40 * 1024**3, 16 * 1024**3],
        cuda_total_memory_bytes=[48 * 1024**3, 48 * 1024**3],
    )
    assert plan.low_memory_fallback is True
    assert plan.fallback_reason is not None
    assert "training:" in plan.fallback_reason
    assert "vllm:" not in plan.fallback_reason


def test_four_gpu_our_uses_balanced_non_overlapping_partition() -> None:
    config = _config("our")
    plan = resolve_execution_plan(config, visible_cuda_device_count=4)
    assert plan.vllm_device_ids == (0, 1)
    assert plan.hf_device_ids == (2, 3)
    assert set(plan.vllm_device_ids).isdisjoint(plan.hf_device_ids)


def test_single_gpu_grpo_falls_back_to_original_hf_path() -> None:
    for requested_backend in ("auto", "vllm_hybrid"):
        config = _config("grpo", backend=requested_backend)
        plan = resolve_execution_plan(config, visible_cuda_device_count=1)
        assert plan.resolved_backend == "hf_multimodal"
        assert plan.hf_device_ids == (0,)
        assert plan.vllm_device_ids == ()
        assert plan.single_gpu_fallback is True


def test_manual_partition_is_preserved() -> None:
    config = _config("our")
    config.model.vllm_device_ids = [1]
    config.model.hf_device_ids = [0, 2]
    plan = resolve_execution_plan(config, visible_cuda_device_count=3)
    assert plan.vllm_device_ids == (1,)
    assert plan.hf_device_ids == (0, 2)


def test_manual_partition_rejects_overlap() -> None:
    config = _config("grpo")
    config.model.vllm_device_ids = [0]
    config.model.hf_device_ids = [0, 1]
    try:
        resolve_execution_plan(config, visible_cuda_device_count=2)
    except ValueError as exc:
        assert "overlap" in str(exc)
    else:
        raise AssertionError("overlapping inference/training ids should fail")


def test_plans_do_not_leak_mutated_config_between_runs() -> None:
    original = _config("base")
    first = deepcopy(original)
    second = deepcopy(original)
    assert resolve_execution_plan(first, 1).resolved_backend == "vllm_hybrid"
    assert resolve_execution_plan(second, 2).vllm_device_ids == (0, 1)
