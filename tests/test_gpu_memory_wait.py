from collections.abc import Callable

import pytest

import test as gpu_stress


def _usage_reader(values: list[float]) -> Callable[[int], float]:
    iterator = iter(values)
    return lambda _gpu_id: next(iterator)


def test_memory_usage_ratio_uses_system_wide_free_memory(monkeypatch) -> None:
    monkeypatch.setattr(
        gpu_stress.torch.cuda,
        "mem_get_info",
        lambda _gpu_id: (75, 100),
    )

    assert gpu_stress.get_gpu_memory_usage_ratio(2) == pytest.approx(0.25)


def test_idle_gpu_starts_without_waiting(monkeypatch) -> None:
    sleeps = []
    monkeypatch.setattr(gpu_stress, "get_gpu_memory_usage_ratio", lambda _gpu_id: 0.10)
    monkeypatch.setattr(gpu_stress.time, "sleep", sleeps.append)

    gpu_stress.wait_for_gpu_memory_release(0)

    assert sleeps == []


def test_busy_gpu_waits_until_release_is_confirmed(monkeypatch) -> None:
    sleeps = []
    read_usage = _usage_reader([0.25, 0.20, 0.10, 0.05])
    monkeypatch.setattr(gpu_stress, "get_gpu_memory_usage_ratio", read_usage)
    monkeypatch.setattr(gpu_stress.time, "sleep", sleeps.append)

    gpu_stress.wait_for_gpu_memory_release(2)

    assert sleeps == [60, 60, 60]


def test_confirmation_failure_returns_to_polling(monkeypatch) -> None:
    sleeps = []
    read_usage = _usage_reader([0.25, 0.05, 0.20, 0.05, 0.05])
    monkeypatch.setattr(gpu_stress, "get_gpu_memory_usage_ratio", read_usage)
    monkeypatch.setattr(gpu_stress.time, "sleep", sleeps.append)

    gpu_stress.wait_for_gpu_memory_release(2)

    assert sleeps == [60, 60, 60, 60]
