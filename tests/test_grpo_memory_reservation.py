from __future__ import annotations

from contextlib import nullcontext

import pytest
import torch
from pydantic import ValidationError

from skillevomedvqa.config import ModelConfig
from skillevomedvqa.modeling import (
    VLLMHybridInferenceEngine,
    _CudaIdleMemoryReservation,
)


GIB = 1024**3


class _FakeCudaBuffer:
    def __init__(self, size: int):
        self.size = size
        self.zeroed = False

    def numel(self) -> int:
        return self.size

    def element_size(self) -> int:
        return 1

    def zero_(self) -> "_FakeCudaBuffer":
        self.zeroed = True
        return self


class _ReservationTracker:
    fraction = 0.5

    def __init__(self):
        self.events: list[str] = []
        self.active = True

    def acquire(self) -> dict[int, int]:
        self.events.append("acquire")
        self.active = True
        return {1: 24 * GIB}

    def release(self) -> dict[int, int]:
        self.events.append("release")
        was_active = self.active
        self.active = False
        return {1: 24 * GIB} if was_active else {}


def _model_config(**updates) -> ModelConfig:
    return ModelConfig.model_validate(
        {
            "local_model_path": "/tmp/model",
            "system_prompt": "test",
            **updates,
        }
    )


def test_reservation_fraction_validation() -> None:
    assert _model_config().grpo_idle_memory_reservation_fraction == 0.0
    assert _model_config(grpo_idle_memory_reservation_fraction=0.5).grpo_idle_memory_reservation_fraction == 0.5
    for invalid in (-0.1, 1.0, 1.1):
        with pytest.raises(ValidationError, match="grpo_idle_memory_reservation_fraction"):
            _model_config(grpo_idle_memory_reservation_fraction=invalid)


def test_cuda_reservation_acquires_half_of_each_training_device(monkeypatch: pytest.MonkeyPatch) -> None:
    buffers: list[tuple[int, str, _FakeCudaBuffer]] = []
    emptied_devices: list[int] = []
    synchronized_devices: list[int] = []

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device_id: (40 * GIB, 48 * GIB))
    monkeypatch.setattr(torch.cuda, "device", lambda device_id: nullcontext())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied_devices.append(-1))
    monkeypatch.setattr(torch.cuda, "synchronize", synchronized_devices.append)

    def fake_empty(shape, *, dtype, device):
        assert dtype == torch.uint8
        buffer = _FakeCudaBuffer(shape[0])
        buffers.append((shape[0], device, buffer))
        return buffer

    monkeypatch.setattr(torch, "empty", fake_empty)
    reservation = _CudaIdleMemoryReservation([1, 2], 0.5)

    sizes = reservation.acquire()

    assert sizes == {1: 24 * GIB, 2: 24 * GIB}
    assert [(size, device) for size, device, _buffer in buffers] == [
        (24 * GIB, "cuda:1"),
        (24 * GIB, "cuda:2"),
    ]
    assert all(buffer.zeroed for _size, _device, buffer in buffers)
    assert synchronized_devices == [1, 2]
    assert reservation.release() == sizes
    assert reservation.reserved_bytes == {}
    assert emptied_devices == [-1, -1, -1, -1]


def test_cuda_reservation_rejects_a_device_with_less_than_half_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    free_by_device = {1: 40 * GIB, 2: 20 * GIB}
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda device_id: (free_by_device[device_id], 48 * GIB),
    )
    monkeypatch.setattr(torch.cuda, "device", lambda device_id: nullcontext())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device_id: None)
    monkeypatch.setattr(
        torch,
        "empty",
        lambda shape, *, dtype, device: _FakeCudaBuffer(shape[0]),
    )
    reservation = _CudaIdleMemoryReservation([1, 2], 0.5)

    with pytest.raises(RuntimeError, match=r"cuda:2.*free=20.00GiB.*required=24.00GiB"):
        reservation.acquire()

    assert reservation.reserved_bytes == {}


def test_nested_hf_training_window_releases_and_restores_once() -> None:
    engine = VLLMHybridInferenceEngine.__new__(VLLMHybridInferenceEngine)
    tracker = _ReservationTracker()
    engine._grpo_idle_memory_reservation = tracker
    engine._hf_training_window_depth = 0

    with engine._hf_training_memory_window("outer"):
        assert tracker.active is False
        with engine._hf_training_memory_window("inner"):
            assert tracker.active is False

    assert tracker.active is True
    assert tracker.events == ["release", "acquire"]


def test_hf_training_window_restores_after_operation_error() -> None:
    engine = VLLMHybridInferenceEngine.__new__(VLLMHybridInferenceEngine)
    tracker = _ReservationTracker()
    engine._grpo_idle_memory_reservation = tracker
    engine._hf_training_window_depth = 0

    with pytest.raises(RuntimeError, match="training failed"):
        with engine._hf_training_memory_window("grpo_update"):
            raise RuntimeError("training failed")

    assert tracker.active is True
    assert tracker.events == ["release", "acquire"]
