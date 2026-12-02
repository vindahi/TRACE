from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from skillevomedvqa.config import METHOD_ALIASES, load_experiment_config


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Skill-EvoMedVQA experiment.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "slake_skill.yaml"))
    parser.add_argument(
        "--method",
        choices=[
            "base",
            "base_sc4",
            "memory",
            "skill",
            "implicit",
            "implicit_ce",
            "grpo",
            "dual_uncoupled",
            "dual",
            "adaptive_router",
            "adaptive_router_gated_dual",
            "adaptive_router_strict_dual_visual_open",
            "adaptive_router_v2",
            "our",
            "our_strict",
            "visual_router",
            "gated_router",
            "router",
        ],
    )
    parser.add_argument("--backend", choices=["auto", "hf_multimodal", "vllm_hybrid", "oracle_stub", "echo"])
    parser.add_argument("--model-family", choices=["auto", "qwen2_5_vl", "qwen3_vl", "qwen3_5"])
    parser.add_argument("--torch-device-map", choices=["single", "auto"])
    parser.add_argument("--model-path")
    parser.add_argument("--processor-path")
    parser.add_argument("--dataset-name")
    parser.add_argument("--manifest-path")
    parser.add_argument("--eval-split", choices=["train", "validation", "test"])
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--all-samples", action="store_true", help="Ignore dataset.max_samples from config.")
    resume_group = parser.add_mutually_exclusive_group()
    resume_group.add_argument("--resume", dest="resume", action="store_true")
    resume_group.add_argument("--no-resume", dest="resume", action="store_false")
    parser.set_defaults(resume=None)
    parser.add_argument("--experiment-name")
    parser.add_argument("--log-group", help=argparse.SUPPRESS)
    parser.add_argument("--cuda-visible-devices")
    parser.add_argument("--vllm-device-ids", help="Comma-separated logical GPU ids inside CUDA_VISIBLE_DEVICES.")
    parser.add_argument("--hf-device-ids", help="Comma-separated logical training GPU ids inside CUDA_VISIBLE_DEVICES.")
    parser.add_argument("--vllm-gpu-memory-utilization", type=float)
    parser.add_argument("--vllm-max-num-seqs", type=int)
    parser.add_argument("--vllm-max-num-batched-tokens", type=int)
    parser.add_argument("--vllm-enforce-eager", action="store_true")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--init-skill-bank-path")
    parser.add_argument("--model-router-skill-path")
    freeze_group = parser.add_mutually_exclusive_group()
    freeze_group.add_argument(
        "--freeze-loaded-bank",
        dest="freeze_loaded_bank",
        action="store_true",
    )
    freeze_group.add_argument(
        "--unfreeze-loaded-bank",
        dest="freeze_loaded_bank",
        action="store_false",
    )
    parser.set_defaults(freeze_loaded_bank=None)
    parser.add_argument(
        "--print-execution-plan",
        action="store_true",
        help="Resolve backend/GPU allocation and exit before loading any model or dataset.",
    )
    return parser


def main() -> int:
    args = build_argparser().parse_args()
    config = load_experiment_config(args.config)
    if args.method:
        config.method = METHOD_ALIASES.get(args.method, args.method)
    if args.backend:
        config.model.backend = args.backend
    if args.model_family:
        config.model.model_family = args.model_family
    if args.torch_device_map:
        config.model.torch_device_map = args.torch_device_map
    if args.model_path:
        config.model.local_model_path = args.model_path
    if args.processor_path:
        config.model.processor_path = args.processor_path
    if args.dataset_name:
        config.dataset.name = args.dataset_name
    if args.manifest_path:
        config.dataset.manifest_path = args.manifest_path
    if args.eval_split:
        config.dataset.eval_split = args.eval_split
    if args.all_samples:
        config.dataset.max_samples = None
    elif args.max_samples is not None:
        config.dataset.max_samples = args.max_samples
    if args.resume is not None:
        config.runtime.resume = args.resume
    if args.experiment_name:
        config.experiment_name = args.experiment_name
    if args.log_group:
        config.runtime.log_group = args.log_group
    if args.cuda_visible_devices is not None:
        config.runtime.cuda_visible_devices = args.cuda_visible_devices
    if args.vllm_device_ids is not None:
        config.model.vllm_device_ids = [int(value.strip()) for value in args.vllm_device_ids.split(",") if value.strip()]
    if args.hf_device_ids is not None:
        config.model.hf_device_ids = [int(value.strip()) for value in args.hf_device_ids.split(",") if value.strip()]
    if args.vllm_gpu_memory_utilization is not None:
        config.model.vllm_gpu_memory_utilization = args.vllm_gpu_memory_utilization
    if args.vllm_max_num_seqs is not None:
        config.model.vllm_max_num_seqs = args.vllm_max_num_seqs
    if args.vllm_max_num_batched_tokens is not None:
        config.model.vllm_max_num_batched_tokens = args.vllm_max_num_batched_tokens
    if args.vllm_enforce_eager:
        config.model.vllm_enforce_eager = True
    if args.seed is not None:
        config.runtime.seed = args.seed
    if args.init_skill_bank_path:
        config.transfer.init_skill_bank_path = args.init_skill_bank_path
    if args.model_router_skill_path:
        config.model_router.skill_path = args.model_router_skill_path
    if args.freeze_loaded_bank is not None:
        config.transfer.freeze_loaded_bank = args.freeze_loaded_bank

    if not args.experiment_name and args.eval_split:
        config.experiment_name = f"{config.dataset.name}_{config.dataset.eval_split}_{config.method}"
    elif not args.experiment_name and (args.method or args.dataset_name):
        config.experiment_name = f"{config.dataset.name}_{config.method}"

    config.prepare_output_layout()
    output_dir = config.resolve_output_dir(PROJECT_ROOT)
    if config.runtime.resume:
        traces_path = output_dir / "traces.jsonl"
        if not output_dir.is_dir() or not traces_path.is_file():
            raise FileNotFoundError(
                f"Resume target must already contain traces.jsonl: {output_dir}. "
                "Set runtime.log_group to the existing date+mark folder in the config."
            )
    elif (output_dir / "traces.jsonl").exists() or (output_dir / "summary.json").exists():
        raise FileExistsError(
            f"Fresh run would overwrite an existing experiment: {output_dir}. "
            "Increase runtime.log_mark for a new run, or set runtime.resume=true and name runtime.log_group."
        )

    for name, value in config.runtime.env.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value

    if config.runtime.cuda_visible_devices is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = config.runtime.cuda_visible_devices

    if args.print_execution_plan:
        import torch

        from skillevomedvqa.execution import resolve_execution_plan

        visible_device_count = torch.cuda.device_count()
        memory_info = [torch.cuda.mem_get_info(device_id) for device_id in range(visible_device_count)]
        free_memory_bytes = [free_bytes for free_bytes, _total_bytes in memory_info]
        total_memory_bytes = [total_bytes for _free_bytes, total_bytes in memory_info]
        plan = resolve_execution_plan(
            config,
            visible_device_count,
            cuda_free_memory_bytes=free_memory_bytes,
            cuda_total_memory_bytes=total_memory_bytes,
        )
        plan_record = plan.to_record()
        plan_record.update(
            {
                "experiment_name": config.experiment_name,
                "log_group": config.runtime.log_group,
                "output_dir": str(config.resolve_output_dir(PROJECT_ROOT)),
                "resume": bool(config.runtime.resume),
                "init_skill_bank_path": config.transfer.init_skill_bank_path,
                "freeze_loaded_bank": bool(config.transfer.freeze_loaded_bank),
                "model_router_enabled": bool(
                    config.model_router.enabled
                    and config.method == METHOD_ALIASES["our"]
                ),
                "model_router_skill_path": config.model_router.skill_path,
                "model_router_protocol": "skill_defined_two_stage_rule_audited",
                "model_router_policy_retry_attempts": config.model_router.policy_retry_attempts,
                "model_router_grpo_update_budget": config.model_router.grpo_update_budget,
                "model_family": config.model.model_family,
                "local_model_path": config.model.local_model_path,
                "vllm_gpu_memory_utilization": config.model.vllm_gpu_memory_utilization,
                "vllm_max_num_seqs": config.model.vllm_max_num_seqs,
                "vllm_max_num_batched_tokens": config.model.vllm_max_num_batched_tokens,
                "vllm_enforce_eager": config.model.vllm_enforce_eager,
                "vllm_use_multi_output_sampling": config.model.vllm_use_multi_output_sampling,
            }
        )
        print(json.dumps(plan_record, ensure_ascii=False, indent=2))
        return 0

    from skillevomedvqa.pipeline import SkillEvoMedVQAPipeline

    pipeline = SkillEvoMedVQAPipeline(config, PROJECT_ROOT)
    try:
        summary = pipeline.run()
    finally:
        pipeline.close()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
