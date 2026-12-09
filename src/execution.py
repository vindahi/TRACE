from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .config import METHOD_ALIASES, ExperimentConfig


INFERENCE_ONLY_METHODS = {"base", "base_sc4", "skill"}
GRPO_CAPABLE_METHODS = {
    "grpo",
    "dual",
    "dual_uncoupled",
    "trace",
    "adaptive_router_gated_dual",
    "adaptive_router_strict_dual_visual_open",
}


@dataclass(frozen=True)
class ExecutionPlan:
    requested_backend: str
    resolved_backend: str
    execution_mode: str
    visible_cuda_device_count: int
    vllm_device_ids: tuple[int, ...] = ()
    hf_device_ids: tuple[int, ...] = ()
    vllm_tensor_parallel_size: int = 0
    single_gpu_fallback: bool = False
    low_memory_fallback: bool = False
    fallback_reason: str | None = None
    cuda_free_memory_gb: tuple[float, ...] = ()
    cuda_total_memory_gb: tuple[float, ...] = ()
    grpo_idle_memory_reservation_fraction: float = 0.0
    grpo_idle_memory_reservation_device_ids: tuple[int, ...] = ()

    def to_record(self) -> dict[str, Any]:
        return asdict(self)


def _validate_device_ids(name: str, device_ids: list[int], visible_count: int) -> None:
    invalid = [device_id for device_id in device_ids if device_id < 0 or device_id >= visible_count]
    if invalid:
        raise ValueError(
            f"{name} contains ids outside the CUDA_VISIBLE_DEVICES logical range "
            f"[0, {max(visible_count - 1, 0)}]: {invalid}"
        )


def _automatic_training_partition(
    visible_count: int,
    free_memory_bytes: list[int] | None = None,
) -> tuple[list[int], list[int]]:
    # The training side is at least as large as the rollout side because it holds
    # the trainable policy, activations, gradients, and optimizer state.
    inference_count = max(1, visible_count // 2)
    ordered_ids = list(range(visible_count))
    if free_memory_bytes is not None:
        if len(free_memory_bytes) != visible_count:
            raise ValueError("free_memory_bytes must contain one value per visible CUDA device")
        ordered_ids.sort(key=lambda device_id: (-free_memory_bytes[device_id], device_id))
    inference_ids = ordered_ids[:inference_count]
    training_ids = ordered_ids[inference_count:]
    return inference_ids, training_ids


def _validate_memory_snapshot(
    name: str,
    values: list[int] | None,
    visible_count: int,
) -> None:
    if values is not None and len(values) != visible_count:
        raise ValueError(f"{name} must contain one value per visible CUDA device")


def _required_vllm_free_bytes(
    config: ExperimentConfig,
    device_id: int,
    cuda_total_memory_bytes: list[int] | None,
) -> int:
    configured_floor = int(config.model.hybrid_min_vllm_free_gb * 1024**3)
    if cuda_total_memory_bytes is None:
        return configured_floor
    utilization_floor = int(
        cuda_total_memory_bytes[device_id] * config.model.vllm_gpu_memory_utilization
    )
    return max(configured_floor, utilization_floor)


def resolve_execution_plan(
    config: ExperimentConfig,
    visible_cuda_device_count: int,
    cuda_free_memory_bytes: list[int] | None = None,
    cuda_total_memory_bytes: list[int] | None = None,
) -> ExecutionPlan:
    _validate_memory_snapshot(
        "cuda_free_memory_bytes",
        cuda_free_memory_bytes,
        visible_cuda_device_count,
    )
    _validate_memory_snapshot(
        "cuda_total_memory_bytes",
        cuda_total_memory_bytes,
        visible_cuda_device_count,
    )
    model = config.model
    requested_backend = model.backend
    model.requested_backend = requested_backend
    method = METHOD_ALIASES.get(config.method, config.method)
    if method not in {METHOD_ALIASES["our"], "trace"}:
        model.grpo_idle_memory_reservation_fraction = 0.0
    is_grpo_capable = method in GRPO_CAPABLE_METHODS
    is_inference_only = method in INFERENCE_ONLY_METHODS

    if requested_backend in {"echo", "oracle_stub"}:
        model.execution_mode = requested_backend
        return ExecutionPlan(
            requested_backend=requested_backend,
            resolved_backend=requested_backend,
            execution_mode=requested_backend,
            visible_cuda_device_count=visible_cuda_device_count,
        )

    if requested_backend == "auto":
        if is_inference_only:
            resolved_backend = "vllm_hybrid"
        elif is_grpo_capable and visible_cuda_device_count >= 2:
            resolved_backend = "vllm_hybrid"
        else:
            resolved_backend = "hf_multimodal"
    else:
        resolved_backend = requested_backend

    single_gpu_fallback = bool(
        is_grpo_capable
        and visible_cuda_device_count < 2
        and model.single_gpu_grpo_fallback_to_hf
        and requested_backend == "auto"
    )
    if (
        is_grpo_capable
        and visible_cuda_device_count < 2
        and model.single_gpu_grpo_fallback_to_hf
        and resolved_backend == "vllm_hybrid"
    ):
        resolved_backend = "hf_multimodal"
        single_gpu_fallback = True

    if resolved_backend == "vllm_hybrid" and visible_cuda_device_count < 1:
        raise RuntimeError("vLLM execution requires at least one visible CUDA device")

    vllm_device_ids: list[int] = []
    hf_device_ids: list[int] = []
    execution_mode = "hf_single_process"
    low_memory_fallback = False
    fallback_reason: str | None = None
    free_memory_gb = tuple(
        round(value / (1024**3), 3) for value in (cuda_free_memory_bytes or [])
    )
    total_memory_gb = tuple(
        round(value / (1024**3), 3) for value in (cuda_total_memory_bytes or [])
    )

    if resolved_backend == "vllm_hybrid":
        if is_grpo_capable:
            manual_partition = bool(model.vllm_device_ids or model.hf_device_ids)
            if manual_partition:
                vllm_device_ids = list(model.vllm_device_ids)
                hf_device_ids = list(model.hf_device_ids)
                if not vllm_device_ids or not hf_device_ids:
                    raise ValueError(
                        "A manual GRPO vLLM partition must provide both vllm_device_ids and hf_device_ids"
                    )
            else:
                memory_snapshot = cuda_free_memory_bytes if model.auto_gpu_selection_by_free_memory else None
                vllm_device_ids, hf_device_ids = _automatic_training_partition(
                    visible_cuda_device_count,
                    free_memory_bytes=memory_snapshot,
                )
                if (
                    model.grpo_idle_memory_reservation_fraction > 0.0
                    and cuda_free_memory_bytes is not None
                    and cuda_total_memory_bytes is not None
                ):
                    reservation_eligible_ids = [
                        device_id
                        for device_id in hf_device_ids
                        if cuda_free_memory_bytes[device_id]
                        >= cuda_total_memory_bytes[device_id]
                        * model.grpo_idle_memory_reservation_fraction
                    ]
                    if reservation_eligible_ids:
                        hf_device_ids = reservation_eligible_ids
            overlap = sorted(set(vllm_device_ids).intersection(hf_device_ids))
            if overlap:
                raise ValueError(f"vLLM and HF training device ids must be disjoint; overlap={overlap}")
            if (
                not manual_partition
                and model.hybrid_low_memory_fallback_to_hf
                and cuda_free_memory_bytes is not None
            ):
                vllm_shortages = []
                for device_id in vllm_device_ids:
                    free_gb = cuda_free_memory_bytes[device_id] / (1024**3)
                    required_gb = _required_vllm_free_bytes(
                        config,
                        device_id,
                        cuda_total_memory_bytes,
                    ) / (1024**3)
                    if free_gb < required_gb:
                        vllm_shortages.append(
                            f"gpu{device_id}={free_gb:.2f}GiB<{required_gb:.2f}GiB"
                        )
                training_free_gb = sum(cuda_free_memory_bytes[device_id] for device_id in hf_device_ids) / (1024**3)
                training_shortage = training_free_gb < model.hybrid_min_hf_training_free_gb
                reservation_shortages = []
                if (
                    model.grpo_idle_memory_reservation_fraction > 0.0
                    and cuda_total_memory_bytes is not None
                ):
                    for device_id in hf_device_ids:
                        free_gb = cuda_free_memory_bytes[device_id] / (1024**3)
                        required_gb = (
                            cuda_total_memory_bytes[device_id]
                            * model.grpo_idle_memory_reservation_fraction
                            / (1024**3)
                        )
                        if free_gb < required_gb:
                            reservation_shortages.append(
                                f"gpu{device_id}={free_gb:.2f}GiB<{required_gb:.2f}GiB"
                            )
                if vllm_shortages or training_shortage or reservation_shortages:
                    shortage_reasons = []
                    if vllm_shortages:
                        shortage_reasons.append("vllm:" + ",".join(vllm_shortages))
                    if training_shortage:
                        shortage_reasons.append(
                            "training:"
                            f"{training_free_gb:.2f}GiB<{model.hybrid_min_hf_training_free_gb:.2f}GiB"
                        )
                    if reservation_shortages:
                        shortage_reasons.append("reservation:" + ",".join(reservation_shortages))
                    resolved_backend = "hf_multimodal"
                    low_memory_fallback = True
                    fallback_reason = (
                        "insufficient_free_memory_for_disjoint_hybrid:"
                        + ";".join(shortage_reasons)
                    )
                    vllm_device_ids = []
                    hf_device_ids = list(range(visible_cuda_device_count))
            if resolved_backend == "vllm_hybrid":
                execution_mode = "vllm_rollout_hf_training_split"
                model.vllm_enable_lora = True
                model.torch_device_map = "auto" if len(hf_device_ids) > 1 else "single"
        else:
            if model.vllm_device_ids:
                vllm_device_ids = list(model.vllm_device_ids)
            elif cuda_free_memory_bytes is None:
                vllm_device_ids = list(range(visible_cuda_device_count))
            else:
                vllm_device_ids = [
                    device_id
                    for device_id in range(visible_cuda_device_count)
                    if cuda_free_memory_bytes[device_id]
                    >= _required_vllm_free_bytes(config, device_id, cuda_total_memory_bytes)
                ]
                if not vllm_device_ids:
                    requirements = [
                        round(
                            _required_vllm_free_bytes(config, device_id, cuda_total_memory_bytes)
                            / (1024**3),
                            2,
                        )
                        for device_id in range(visible_cuda_device_count)
                    ]
                    raise RuntimeError(
                        "No visible CUDA device has enough free memory for safe vLLM inference; "
                        f"free_gb={list(free_memory_gb)}, required_gb={requirements}."
                    )
            hf_device_ids = []
            execution_mode = "vllm_inference_only"
            model.vllm_enable_lora = False
            model.vllm_max_num_seqs = max(model.vllm_max_num_seqs, model.vllm_inference_min_num_seqs)

        if resolved_backend == "vllm_hybrid":
            _validate_device_ids("vllm_device_ids", vllm_device_ids, visible_cuda_device_count)
            _validate_device_ids("hf_device_ids", hf_device_ids, visible_cuda_device_count)
            if model.vllm_auto_tensor_parallel:
                model.vllm_tensor_parallel_size = len(vllm_device_ids)
            if model.vllm_tensor_parallel_size != len(vllm_device_ids):
                raise ValueError(
                    "vllm_tensor_parallel_size must equal the number of selected vllm_device_ids "
                    f"({model.vllm_tensor_parallel_size} != {len(vllm_device_ids)})"
                )
            model.vllm_score_candidates_after_generation = False
            if model.vllm_seed is None:
                model.vllm_seed = config.runtime.seed

    if resolved_backend != "vllm_hybrid":
        hf_device_ids = hf_device_ids or list(model.hf_device_ids) or list(range(visible_cuda_device_count))
        _validate_device_ids("hf_device_ids", hf_device_ids, visible_cuda_device_count)
        if len(hf_device_ids) == 1:
            model.torch_device_map = "single"
        elif len(hf_device_ids) > 1:
            model.torch_device_map = "auto"
        if low_memory_fallback:
            execution_mode = "hf_multigpu_low_memory_fallback"
        else:
            execution_mode = "hf_single_gpu_fallback" if single_gpu_fallback else "hf_multimodal"

    model.backend = resolved_backend
    model.vllm_device_ids = vllm_device_ids
    model.hf_device_ids = hf_device_ids
    model.hf_device_free_memory_bytes = {
        device_id: cuda_free_memory_bytes[device_id]
        for device_id in hf_device_ids
        if cuda_free_memory_bytes is not None
    }
    model.hf_low_memory_fallback = low_memory_fallback
    model.execution_mode = execution_mode
    return ExecutionPlan(
        requested_backend=requested_backend,
        resolved_backend=resolved_backend,
        execution_mode=execution_mode,
        visible_cuda_device_count=visible_cuda_device_count,
        vllm_device_ids=tuple(vllm_device_ids),
        hf_device_ids=tuple(hf_device_ids),
        vllm_tensor_parallel_size=model.vllm_tensor_parallel_size if vllm_device_ids else 0,
        single_gpu_fallback=single_gpu_fallback,
        low_memory_fallback=low_memory_fallback,
        fallback_reason=fallback_reason,
        cuda_free_memory_gb=free_memory_gb,
        cuda_total_memory_gb=total_memory_gb,
        grpo_idle_memory_reservation_fraction=(
            model.grpo_idle_memory_reservation_fraction
            if resolved_backend == "vllm_hybrid" and is_grpo_capable
            else 0.0
        ),
        grpo_idle_memory_reservation_device_ids=(
            tuple(hf_device_ids)
            if resolved_backend == "vllm_hybrid"
            and is_grpo_capable
            and model.grpo_idle_memory_reservation_fraction > 0.0
            else ()
        ),
    )
