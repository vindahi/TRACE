from __future__ import annotations

from scripts.run_experiment import build_argparser


def test_skill_bank_freeze_cli_defaults_to_config() -> None:
    args = build_argparser().parse_args([])
    assert args.freeze_loaded_bank is None


def test_skill_bank_freeze_cli_can_override_in_both_directions() -> None:
    frozen = build_argparser().parse_args(["--freeze-loaded-bank"])
    evolving = build_argparser().parse_args(["--unfreeze-loaded-bank"])

    assert frozen.freeze_loaded_bank is True
    assert evolving.freeze_loaded_bank is False


def test_vllm_batched_token_limit_can_be_overridden() -> None:
    args = build_argparser().parse_args(["--vllm-max-num-batched-tokens", "65536"])

    assert args.vllm_max_num_batched_tokens == 65536
