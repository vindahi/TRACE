from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

import torch
import yaml
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from qwen_vl_utils import process_vision_info
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

from .config import GRPOConfig, ImplicitConfig, ModelConfig
from .grpo_trainer import clip_ratio_loss, summarize_update
from .types import CandidateTrace, MedicalVQASample, QueryProfile


FINAL_ANSWER_PATTERN = re.compile(r"final answer\s*:\s*(.+)", flags=re.IGNORECASE | re.DOTALL)
ADAPTER_METADATA_FILENAME = "adapter_metadata.json"
SUPPORTED_MODEL_TYPES = {
    "qwen2_5_vl": "qwen2_5_vl",
    "qwen3_vl": "qwen3_vl",
    "qwen3_5": "qwen3_5",
}


class _CudaIdleMemoryReservation:
    """Keep CUDA memory unavailable to other processes between HF training calls."""

    def __init__(self, device_ids: Sequence[int], fraction: float):
        self.device_ids = tuple(dict.fromkeys(int(device_id) for device_id in device_ids))
        self.fraction = float(fraction)
        self._buffers: Dict[int, torch.Tensor] = {}

    @property
    def enabled(self) -> bool:
        return bool(self.device_ids and self.fraction > 0.0)

    @property
    def reserved_bytes(self) -> Dict[int, int]:
        return {
            device_id: int(buffer.numel() * buffer.element_size())
            for device_id, buffer in self._buffers.items()
        }

    def acquire(self) -> Dict[int, int]:
        if not self.enabled or self._buffers:
            return self.reserved_bytes

        acquired: Dict[int, torch.Tensor] = {}
        try:
            for device_id in self.device_ids:
                # GRPO leaves reusable activation blocks in PyTorch's caching
                # allocator. Return them before checking whether the fixed
                # reservation can be restored.
                with torch.cuda.device(device_id):
                    torch.cuda.empty_cache()
                free_bytes, total_bytes = torch.cuda.mem_get_info(device_id)
                target_bytes = int(total_bytes * self.fraction)
                if free_bytes < target_bytes:
                    raise RuntimeError(
                        "Cannot restore GRPO idle memory reservation on "
                        f"cuda:{device_id}: free={free_bytes / (1024**3):.2f}GiB, "
                        f"required={target_bytes / (1024**3):.2f}GiB, "
                        f"fraction={self.fraction:.3f}"
                    )
                buffer = torch.empty(
                    (target_bytes,),
                    dtype=torch.uint8,
                    device=f"cuda:{device_id}",
                )
                buffer.zero_()
                torch.cuda.synchronize(device_id)
                acquired[device_id] = buffer
        except BaseException:
            self._buffers = acquired
            self.release()
            raise

        self._buffers = acquired
        return self.reserved_bytes

    def release(self) -> Dict[int, int]:
        released_bytes = self.reserved_bytes
        if not self._buffers:
            return released_bytes
        buffers = self._buffers
        self._buffers = {}
        buffers.clear()
        for device_id in self.device_ids:
            with torch.cuda.device(device_id):
                torch.cuda.empty_cache()
        return released_bytes


def _parse_answer(output_text: str) -> tuple[str, str]:
    match = FINAL_ANSWER_PATTERN.search(output_text)
    if match:
        answer = match.group(1).strip().splitlines()[0].strip()
        reasoning = output_text[: match.start()].strip()
        return answer, reasoning
    lines = [line.strip() for line in output_text.splitlines() if line.strip()]
    answer = lines[-1] if lines else output_text.strip()
    reasoning = "\n".join(lines[:-1]) if len(lines) > 1 else ""
    return answer, reasoning


def _discover_pretrained_root(path: Path, marker_filenames: Sequence[str]) -> Path:
    if any((path / marker).exists() for marker in marker_filenames):
        return path
    matches: List[Path] = []
    for marker in marker_filenames:
        matches.extend(candidate.parent for candidate in path.rglob(marker))
    unique_matches = sorted({candidate.resolve() for candidate in matches}, key=lambda candidate: len(candidate.parts))
    if len(unique_matches) == 1:
        return unique_matches[0]
    if not unique_matches:
        markers = ", ".join(marker_filenames)
        raise FileNotFoundError(f"Unable to locate a pretrained artifact under '{path}' with any of: {markers}.")
    raise FileNotFoundError(
        f"Ambiguous pretrained artifact root under '{path}'. Found multiple candidates: {[str(match) for match in unique_matches]}"
    )


def _normalize_model_family(configured_family: str, model_type: str) -> str:
    detected_family = SUPPORTED_MODEL_TYPES.get(model_type)
    if detected_family is None:
        raise ValueError(f"Unsupported multimodal model_type '{model_type}'. Supported: {sorted(SUPPORTED_MODEL_TYPES)}")
    if configured_family != "auto" and configured_family != detected_family:
        raise ValueError(
            f"Configured model_family '{configured_family}' does not match detected model_type '{model_type}' ({detected_family})."
        )
    return detected_family


class BaseInferenceEngine(ABC):
    def __init__(self, config: ModelConfig):
        self.config = config

    @abstractmethod
    def generate_candidates(
        self,
        sample: MedicalVQASample,
        profile: QueryProfile,
        injected_context: str,
        num_candidates: int,
        guided_candidate_count: int = 0,
    ) -> List[CandidateTrace]:
        raise NotImplementedError

    def score_candidates(
        self,
        sample: MedicalVQASample,
        profile: QueryProfile,
        injected_context: str,
        candidates: Sequence[CandidateTrace],
    ) -> None:
        return None

    def generate_router_decision(
        self,
        router_prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
    ) -> str:
        return ""

    def refine_candidates(
        self,
        sample: MedicalVQASample,
        profile: QueryProfile,
        injected_context: str,
        candidates: List[CandidateTrace],
        pseudo_label: str,
        implicit_config: ImplicitConfig,
    ) -> List[CandidateTrace]:
        return candidates

    def adapt_on_trace(
        self,
        sample: MedicalVQASample,
        profile: QueryProfile,
        injected_context: str,
        target_trace: CandidateTrace,
        implicit_config: ImplicitConfig,
        output_dir: Path,
    ) -> Dict[str, float]:
        return {}

    def grpo_update(
        self,
        sample: MedicalVQASample,
        profile: QueryProfile,
        injected_context: str,
        candidates: Sequence[CandidateTrace],
        grpo_config: GRPOConfig,
        output_dir: Path,
    ) -> Dict[str, float]:
        return {}

    def pseudo_label_update(
        self,
        sample: MedicalVQASample,
        profile: QueryProfile,
        injected_context: str,
        target_trace: CandidateTrace,
        grpo_config: GRPOConfig,
        output_dir: Path,
    ) -> Dict[str, float]:
        return {}

    def load_state(
        self,
        output_dir: Path,
        implicit_config: Optional[ImplicitConfig] = None,
        grpo_config: Optional[GRPOConfig] = None,
    ) -> None:
        return None

    def save_state(self, output_dir: Path) -> None:
        return None

    def close(self) -> None:
        return None


class OracleStubInferenceEngine(BaseInferenceEngine):
    def generate_router_decision(
        self,
        router_prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
    ) -> str:
        marker = "ROUTING INPUTS:\n"
        encoded_inputs = router_prompt.rsplit(marker, maxsplit=1)[-1].split("\n\nReturn", maxsplit=1)[0]
        inputs = yaml.safe_load(encoded_inputs) or {}
        openness = inputs.get("openness_label")
        content_type = inputs.get("content_type")
        stage = inputs.get("stage")
        if openness == "open" and content_type in {"modality", "size", "quantity"}:
            rule_id, route = "open_reusable_skill", "skill"
        elif openness == "open" and content_type == "color":
            rule_id, route = "open_color_grpo_replaces_bs4", "grpo"
        elif openness == "open":
            rule_id, route = "open_other_grpo", "grpo"
        elif stage == "pre_retrieval":
            rule_id, route = "closed_pre_retrieval_skill", "skill"
        else:
            retrieval = inputs.get("retrieval") or {}
            thresholds = inputs.get("thresholds") or {}
            strict_dual = (
                inputs.get("difficulty_label") == "hard"
                and bool(retrieval.get("available"))
                and float(retrieval.get("top_score") or 0.0)
                >= float(thresholds.get("strict_dual_min_retrieval_score") or 0.0)
                and (
                    not bool(thresholds.get("require_content_match"))
                    or retrieval.get("top_content_match") is True
                )
                and int(retrieval.get("top_family_support_count") or 0)
                >= int(thresholds.get("strict_dual_min_family_support") or 0)
                and float(retrieval.get("top_family_average_exact_match") or 0.0)
                >= float(thresholds.get("strict_dual_min_family_exact_match") or 0.0)
            )
            if strict_dual:
                rule_id, route = "closed_hard_strict_dual", "dual"
            else:
                rule_id, route = "closed_post_retrieval_skill", "skill"
        return json.dumps(
            {
                "rule_id": rule_id,
                "route": route,
                "reason": "oracle stub matched the first decision-table row",
                "confidence": 1.0,
            }
        )

    def generate_candidates(
        self,
        sample: MedicalVQASample,
        profile: QueryProfile,
        injected_context: str,
        num_candidates: int,
        guided_candidate_count: int = 0,
    ) -> List[CandidateTrace]:
        traces: List[CandidateTrace] = []
        for index in range(num_candidates):
            if index in {0, 1}:
                answer = sample.answer
            elif profile.question_type == "closed":
                answer = "yes" if sample.answer.lower().strip() != "yes" else "no"
            else:
                answer = f"possible {sample.answer}".strip()
            reasoning = (
                "Checked the required answer style, focused on the relevant anatomy, "
                "and answered conservatively from visible evidence."
            )
            traces.append(
                CandidateTrace(
                    candidate_id=f"cand_{index:02d}",
                    trace_text=f"Reasoning: {reasoning}\nFinal Answer: {answer}",
                    answer=answer,
                    reasoning=reasoning,
                    guided_by_skill=index < guided_candidate_count,
                )
            )
        self.score_candidates(sample, profile, injected_context, traces)
        return traces

    def score_candidates(
        self,
        sample: MedicalVQASample,
        profile: QueryProfile,
        injected_context: str,
        candidates: Sequence[CandidateTrace],
    ) -> None:
        for candidate in candidates:
            answer = candidate.answer.strip() or "<empty>"
            candidate.logprob = -0.05 * max(len(answer.split()), 1)
            candidate.ref_logprob = candidate.logprob - (0.01 if candidate.guided_by_skill else 0.0)
            candidate.kl_divergence = max(candidate.logprob - candidate.ref_logprob, 0.0)

    def refine_candidates(
        self,
        sample: MedicalVQASample,
        profile: QueryProfile,
        injected_context: str,
        candidates: List[CandidateTrace],
        pseudo_label: str,
        implicit_config: ImplicitConfig,
    ) -> List[CandidateTrace]:
        refined = CandidateTrace(
            candidate_id="refine_00",
            trace_text=(
                "Reasoning: Consolidated the rollout consensus and kept the answer aligned with the pseudo label.\n"
                f"Final Answer: {pseudo_label}"
            ),
            answer=pseudo_label,
            reasoning="Consolidated the rollout consensus and kept the answer aligned with the pseudo label.",
        )
        output = [*candidates, refined]
        self.score_candidates(sample, profile, injected_context, output)
        return output

    def grpo_update(
        self,
        sample: MedicalVQASample,
        profile: QueryProfile,
        injected_context: str,
        candidates: Sequence[CandidateTrace],
        grpo_config: GRPOConfig,
        output_dir: Path,
    ) -> Dict[str, float]:
        mean_kl = sum(candidate.kl_divergence for candidate in candidates) / max(len(candidates), 1)
        mean_adv = sum(candidate.advantage for candidate in candidates) / max(len(candidates), 1)
        return {
            "update_steps": 0.0,
            "loss_mean": 0.0,
            "loss_last": 0.0,
            "kl_mean": float(mean_kl),
            "kl_last": float(mean_kl),
            "grad_norm_mean": 0.0,
            "advantage_mean": float(mean_adv),
        }

    def pseudo_label_update(
        self,
        sample: MedicalVQASample,
        profile: QueryProfile,
        injected_context: str,
        target_trace: CandidateTrace,
        grpo_config: GRPOConfig,
        output_dir: Path,
    ) -> Dict[str, float]:
        return {
            "update_steps": 0.0,
            "loss_mean": 0.0,
            "loss_last": 0.0,
            "kl_mean": 0.0,
            "kl_last": 0.0,
            "grad_norm_mean": 0.0,
        }


class EchoInferenceEngine(OracleStubInferenceEngine):
    def generate_candidates(
        self,
        sample: MedicalVQASample,
        profile: QueryProfile,
        injected_context: str,
        num_candidates: int,
        guided_candidate_count: int = 0,
    ) -> List[CandidateTrace]:
        answer = "yes" if profile.question_type == "closed" else "medical image finding"
        candidates = [
            CandidateTrace(
                candidate_id="cand_00",
                trace_text=f"Reasoning: Placeholder engine.\nFinal Answer: {answer}",
                answer=answer,
                reasoning="Placeholder engine.",
                guided_by_skill=guided_candidate_count > 0,
            )
        ]
        self.score_candidates(sample, profile, injected_context, candidates)
        return candidates


class HFMultimodalInferenceEngine(BaseInferenceEngine):
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self._model: Optional[torch.nn.Module] = None
        self._processor = None
        self._adapter_initialized = False
        self._adapter_dir: Optional[Path] = None
        self._grpo_optimizer: Optional[torch.optim.Optimizer] = None
        self._resolved_model_path = _discover_pretrained_root(
            Path(self.config.local_model_path),
            marker_filenames=("config.json",),
        )
        processor_root = Path(self.config.processor_path) if self.config.processor_path else self._resolved_model_path
        self._resolved_processor_path = _discover_pretrained_root(
            processor_root,
            marker_filenames=("processor_config.json", "preprocessor_config.json", "tokenizer_config.json", "config.json"),
        )
        model_config = AutoConfig.from_pretrained(
            str(self._resolved_model_path),
            trust_remote_code=self.config.trust_remote_code,
        )
        self._model_type = str(getattr(model_config, "model_type", ""))
        self._model_family = _normalize_model_family(self.config.model_family, self._model_type)

    def _identity_payload(self) -> Dict[str, str]:
        return {
            "backend": self.config.backend,
            "model_family": self._model_family,
            "model_type": self._model_type,
            "base_model_path": str(self._resolved_model_path),
        }

    def _model_kwargs(self) -> Dict[str, Any]:
        model_kwargs: Dict[str, Any] = {"torch_dtype": "auto"}
        device = (self.config.device or "").strip().lower()
        if device == "cuda":
            hf_device_ids = list(self.config.hf_device_ids)
            if len(hf_device_ids) == 1:
                model_kwargs["device_map"] = {"": hf_device_ids[0]}
            elif len(hf_device_ids) > 1:
                model_kwargs["device_map"] = "auto"
                selected = set(hf_device_ids)
                memory_fraction = self.config.hf_max_memory_fraction_per_model
                free_memory = self.config.hf_device_free_memory_bytes
                low_memory_cap = int(self.config.hf_low_memory_weight_budget_gb_per_device * 1024**3)
                max_memory: Dict[int | str, int] = {}
                for device_id in range(torch.cuda.device_count()):
                    if device_id not in selected:
                        max_memory[device_id] = 0
                        continue
                    available = free_memory.get(device_id, torch.cuda.get_device_properties(device_id).total_memory)
                    if self.config.hf_low_memory_fallback:
                        max_memory[device_id] = min(int(available * 0.72), low_memory_cap)
                    else:
                        total_budget = int(torch.cuda.get_device_properties(device_id).total_memory * memory_fraction)
                        max_memory[device_id] = min(total_budget, int(available * 0.85))
                if self.config.hf_low_memory_fallback:
                    max_memory["cpu"] = 128 * 1024**3
                model_kwargs["max_memory"] = max_memory
            elif self.config.torch_device_map == "auto":
                model_kwargs["device_map"] = "auto"
            else:
                # Respect the currently visible single GPU instead of letting Accelerate
                # roam onto arbitrary busy devices.
                model_kwargs["device_map"] = {"": 0}
        elif device == "cpu":
            model_kwargs["device_map"] = {"": "cpu"}
        else:
            model_kwargs["device_map"] = "auto"
        if self.config.use_flash_attention:
            model_kwargs["attn_implementation"] = "flash_attention_2"
        if self.config.trust_remote_code:
            model_kwargs["trust_remote_code"] = True
        return model_kwargs

    def _lazy_init_processor(self) -> None:
        if self._processor is not None:
            return
        self._processor = AutoProcessor.from_pretrained(
            str(self._resolved_processor_path),
            trust_remote_code=self.config.trust_remote_code,
        )

    def _lazy_init(self) -> None:
        if self._model is not None and self._processor is not None:
            return
        self._lazy_init_processor()
        self._model = AutoModelForImageTextToText.from_pretrained(
            str(self._resolved_model_path),
            **self._model_kwargs(),
        )
        self._model.eval()

    def _build_prompt(
        self,
        sample: MedicalVQASample,
        profile: QueryProfile,
        injected_context: str,
        extra_instruction: str = "",
    ) -> str:
        prompt_sections = []
        if injected_context.strip():
            prompt_sections.append("Reusable context:\n" + injected_context.strip())
        prompt_sections.append(f"Question type: {profile.question_type}")
        prompt_sections.append(f"Required answer style: {profile.answer_style}")
        if profile.content_type_hint:
            prompt_sections.append(f"Question content type: {profile.content_type_hint}")
        if profile.modality_hint:
            prompt_sections.append(f"Modality hint: {profile.modality_hint}")
        if profile.organ_hint:
            prompt_sections.append(f"Organ hint: {profile.organ_hint}")
        prompt_sections.append(f"Question: {sample.question}")
        if extra_instruction.strip():
            prompt_sections.append(extra_instruction.strip())
        prompt_sections.append(
            "Respond in the following format:\n"
            "Reasoning: <2-4 short sentences grounded in visible evidence>\n"
            "Final Answer: <short benchmark-style answer>"
        )
        return "\n\n".join(prompt_sections)

    def _build_messages(
        self,
        sample: MedicalVQASample,
        prompt_text: str,
        assistant_text: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.config.system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": sample.image},
                    {"type": "text", "text": prompt_text},
                ],
            },
        ]
        if assistant_text is not None:
            messages.append({"role": "assistant", "content": assistant_text})
        return messages

    def _build_text_messages(self, prompt_text: str) -> List[Dict[str, Any]]:
        return [
            {
                "role": "system",
                "content": (
                    "You execute a deterministic routing policy. Apply the supplied skill literally, "
                    "use only the supplied routing fields, and never answer the underlying task."
                ),
            },
            {
                "role": "user",
                "content": [{"type": "text", "text": prompt_text}],
            },
        ]

    def _apply_chat_template(
        self,
        messages: List[Dict[str, Any]],
        *,
        add_generation_prompt: bool,
    ) -> str:
        assert self._processor is not None
        kwargs: Dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": add_generation_prompt,
        }
        # Qwen3-VL's template has no enable_thinking variable. Transformers 5
        # treats unknown template kwargs as processor kwargs and logs per call.
        if self._model_family == "qwen3_5":
            kwargs["enable_thinking"] = self.config.enable_thinking
        return self._processor.apply_chat_template(messages, **kwargs)

    def _processor_inputs(self, messages: List[Dict[str, Any]], add_generation_prompt: bool) -> Dict[str, Any]:
        assert self._processor is not None
        text = self._apply_chat_template(
            messages,
            add_generation_prompt=add_generation_prompt,
        )
        image_inputs, video_inputs = process_vision_info(messages)
        return self._processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )

    def _move_to_model_device(self, inputs: Dict[str, Any], model: Optional[torch.nn.Module] = None) -> Dict[str, Any]:
        active_model = model or self._model
        assert active_model is not None
        device = next(active_model.parameters()).device
        return inputs.to(device)

    def _generate_from_messages(
        self,
        messages: List[Dict[str, Any]],
        do_sample: Optional[bool] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        max_new_tokens: Optional[int] = None,
        use_adapter: bool = True,
    ) -> str:
        self._lazy_init()
        assert self._model is not None
        assert self._processor is not None

        inputs = self._processor_inputs(messages, add_generation_prompt=True)
        inputs = self._move_to_model_device(inputs)
        active_do_sample = self.config.do_sample if do_sample is None else do_sample
        generation_kwargs: Dict[str, Any] = {
            "max_new_tokens": max_new_tokens or self.config.max_new_tokens,
            "do_sample": active_do_sample,
            "repetition_penalty": self.config.repetition_penalty,
            "pad_token_id": self._processor.tokenizer.eos_token_id,
        }
        if active_do_sample:
            generation_kwargs.update(
                {
                    "temperature": self.config.temperature if temperature is None else temperature,
                    "top_p": self.config.top_p if top_p is None else top_p,
                    "top_k": self.config.top_k,
                }
            )
        def _generate() -> Any:
            with torch.no_grad():
                return self._model.generate(
                    **inputs,
                    **generation_kwargs,
                )

        disable_adapter = getattr(self._model, "disable_adapter", None)
        if not use_adapter and self._adapter_initialized and callable(disable_adapter):
            with disable_adapter():
                generated_ids = _generate()
        else:
            generated_ids = _generate()
        trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
        output_text = self._processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        return output_text

    def _make_trace(self, candidate_id: str, output_text: str, guided_by_skill: bool = False) -> CandidateTrace:
        answer, reasoning = _parse_answer(output_text)
        return CandidateTrace(
            candidate_id=candidate_id,
            trace_text=output_text,
            answer=answer,
            reasoning=reasoning,
            guided_by_skill=guided_by_skill,
        )

    def generate_router_decision(
        self,
        router_prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
    ) -> str:
        messages = self._build_text_messages(router_prompt)
        return self._generate_from_messages(
            messages,
            do_sample=temperature > 0.0,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
            use_adapter=False,
        )

    def _resolve_lora_target_modules(self, target_modules: Sequence[str]) -> List[str]:
        self._lazy_init()
        assert self._model is not None
        resolved = []
        preferred_prefixes = (
            "model.language_model.layers.",
            "language_model.layers.",
            "model.model.layers.",
            "model.layers.",
        )
        for name, _module in self._model.named_modules():
            if any(name.startswith(prefix) for prefix in preferred_prefixes) and any(
                name.endswith(suffix) for suffix in target_modules
            ):
                resolved.append(name)
        if resolved:
            return resolved
        fallback = []
        for name, _module in self._model.named_modules():
            normalized = name.lower()
            if any(name.endswith(suffix) for suffix in target_modules) and "vision" not in normalized:
                fallback.append(name)
        if fallback:
            return fallback
        raise ValueError(f"Unable to resolve LoRA target modules for {target_modules} on family '{self._model_family}'.")

    def _maybe_freeze_vision(self) -> None:
        assert self._model is not None
        for name, parameter in self._model.named_parameters():
            normalized = name.lower()
            if "vision" in normalized or "visual" in normalized or "image" in normalized:
                parameter.requires_grad_(False)

    def _adapter_metadata_path(self, adapter_dir: Path) -> Path:
        return adapter_dir / ADAPTER_METADATA_FILENAME

    def _validate_adapter_metadata(self, adapter_dir: Path) -> None:
        metadata_path = self._adapter_metadata_path(adapter_dir)
        if not metadata_path.exists():
            raise RuntimeError(
                f"Adapter metadata not found in '{adapter_dir}'. Cross-family resume is blocked; start a fresh run or remove the adapter directory."
            )
        with metadata_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        expected = self._identity_payload()
        mismatches = {
            key: {"expected": expected[key], "found": payload.get(key)}
            for key in expected
            if payload.get(key) != expected[key]
        }
        if mismatches:
            raise RuntimeError(f"Incompatible adapter in '{adapter_dir}'. Metadata mismatch: {mismatches}")

    def _write_adapter_metadata(self, adapter_dir: Path) -> None:
        metadata_path = self._adapter_metadata_path(adapter_dir)
        with metadata_path.open("w", encoding="utf-8") as handle:
            json.dump(self._identity_payload(), handle, ensure_ascii=False, indent=2)

    def _ensure_lora_adapter(
        self,
        output_dir: Path,
        adapter_name: str,
        lora_r: int,
        lora_alpha: int,
        lora_dropout: float,
        target_modules: Sequence[str],
        freeze_vision: bool,
    ) -> None:
        self._lazy_init()
        assert self._model is not None
        adapter_dir = output_dir / adapter_name
        if self._adapter_initialized and self._adapter_dir == adapter_dir:
            return
        if adapter_dir.exists():
            self._validate_adapter_metadata(adapter_dir)
            self._model = PeftModel.from_pretrained(self._model, str(adapter_dir), is_trainable=True)
        else:
            resolved_modules = self._resolve_lora_target_modules(target_modules)
            lora_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                inference_mode=False,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=resolved_modules,
                bias="none",
            )
            self._model = get_peft_model(self._model, lora_config)
            if freeze_vision:
                self._maybe_freeze_vision()
        self._adapter_dir = adapter_dir
        self._adapter_initialized = True

    def generate_candidates(
        self,
        sample: MedicalVQASample,
        profile: QueryProfile,
        injected_context: str,
        num_candidates: int,
        guided_candidate_count: int = 0,
    ) -> List[CandidateTrace]:
        traces: List[CandidateTrace] = []
        for index in range(num_candidates):
            extra_instruction = ""
            guided_by_skill = index < guided_candidate_count
            candidate_context = injected_context if guided_by_skill else ""
            if guided_by_skill:
                extra_instruction = (
                    "Prioritize the retrieved skill guidance, stay concise, and keep the answer aligned with reusable rules."
                )
            prompt = self._build_prompt(sample, profile, candidate_context, extra_instruction=extra_instruction)
            messages = self._build_messages(sample, prompt)
            output_text = self._generate_from_messages(messages)
            trace = self._make_trace(f"cand_{index:02d}", output_text, guided_by_skill=guided_by_skill)
            trace.metadata["used_skill_context"] = bool(candidate_context)
            traces.append(trace)
        self.score_candidates(sample, profile, injected_context, traces)
        return traces

    def _build_training_batch(
        self,
        sample: MedicalVQASample,
        profile: QueryProfile,
        injected_context: str,
        target_text: str,
        extra_instruction: str = "",
    ) -> Dict[str, Any]:
        self._lazy_init()
        assert self._processor is not None

        prompt = self._build_prompt(sample, profile, injected_context, extra_instruction=extra_instruction)
        prompt_messages = self._build_messages(sample, prompt)
        full_messages = self._build_messages(sample, prompt, assistant_text=target_text)

        prompt_inputs = self._processor_inputs(prompt_messages, add_generation_prompt=True)
        full_inputs = self._processor_inputs(full_messages, add_generation_prompt=False)

        prompt_len = prompt_inputs.input_ids.shape[1]
        labels = full_inputs.input_ids.clone()
        labels[:, :prompt_len] = -100
        pad_token_id = self._processor.tokenizer.pad_token_id
        if pad_token_id is not None:
            labels[labels == pad_token_id] = -100
        full_inputs["labels"] = labels
        return self._move_to_model_device(full_inputs)

    def _sequence_logprob(
        self,
        model: torch.nn.Module,
        batch: Dict[str, Any],
    ) -> torch.Tensor:
        outputs = model(**batch)
        logits = outputs.logits[:, :-1, :]
        labels = batch["labels"][:, 1:]
        valid_mask = labels.ne(-100)
        safe_labels = labels.masked_fill(~valid_mask, 0)
        log_probs = torch.log_softmax(logits, dim=-1)
        token_log_probs = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
        token_log_probs = token_log_probs * valid_mask
        token_counts = valid_mask.sum(dim=-1).clamp_min(1)
        return token_log_probs.sum(dim=-1) / token_counts

    def _reference_sequence_logprob(
        self,
        batch: Dict[str, Any],
        current_logprob: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Score with the frozen base policy without keeping a third model copy.

        GRPO only trains LoRA parameters, so disabling the active PEFT adapter is
        exactly the frozen reference policy. Before the first adapter is created,
        the current model and reference model are identical and the already
        computed logprob can be reused.
        """
        assert self._model is not None
        disable_adapter = getattr(self._model, "disable_adapter", None)
        if self._adapter_initialized and callable(disable_adapter):
            was_training = self._model.training
            try:
                with disable_adapter():
                    self._model.eval()
                    with torch.no_grad():
                        return self._sequence_logprob(self._model, batch)
            finally:
                if was_training:
                    self._model.train()
        if current_logprob is not None:
            return current_logprob.detach()
        with torch.no_grad():
            return self._sequence_logprob(self._model, batch)

    def score_candidates(
        self,
        sample: MedicalVQASample,
        profile: QueryProfile,
        injected_context: str,
        candidates: Sequence[CandidateTrace],
    ) -> None:
        if not candidates:
            return
        self._lazy_init()
        assert self._model is not None

        for candidate in candidates:
            candidate_context = injected_context if candidate.guided_by_skill else ""
            extra_instruction = ""
            if candidate.guided_by_skill:
                extra_instruction = (
                    "Prioritize the retrieved skill guidance, stay concise, and keep the answer aligned with reusable rules."
                )
            batch = self._build_training_batch(
                sample,
                profile,
                candidate_context,
                candidate.trace_text,
                extra_instruction=extra_instruction,
            )
            with torch.no_grad():
                model_logprob = self._sequence_logprob(self._model, batch)
            reference_logprob = self._reference_sequence_logprob(batch, current_logprob=model_logprob)
            candidate.logprob = float(model_logprob.item())
            candidate.ref_logprob = float(reference_logprob.item())
            candidate.kl_divergence = float(max(candidate.logprob - candidate.ref_logprob, 0.0))
            candidate.metadata["policy_scored"] = True

    def refine_candidates(
        self,
        sample: MedicalVQASample,
        profile: QueryProfile,
        injected_context: str,
        candidates: List[CandidateTrace],
        pseudo_label: str,
        implicit_config: ImplicitConfig,
    ) -> List[CandidateTrace]:
        ranked_candidates = sorted(
            candidates,
            key=lambda candidate: candidate.selection_score,
            reverse=True,
        )[: min(3, len(candidates))]
        rollout_lines = []
        for index, candidate in enumerate(ranked_candidates, start=1):
            rollout_lines.append(
                f"{index}. answer={candidate.answer}; score={candidate.selection_score:.4f}; reasoning={candidate.reasoning or 'N/A'}"
            )
        extra_instruction = "\n".join(
            [
                "Rollout summary:",
                *rollout_lines,
                f"Consensus pseudo label: {pseudo_label}",
                "Refine the response by staying close to the consensus while improving clarity and preserving visible evidence.",
                "Avoid unsupported diagnoses and keep the final answer benchmark-style.",
            ]
        )

        refined_traces: List[CandidateTrace] = list(candidates)
        for index in range(implicit_config.num_refine_candidates):
            prompt = self._build_prompt(sample, profile, injected_context, extra_instruction=extra_instruction)
            messages = self._build_messages(sample, prompt)
            output_text = self._generate_from_messages(
                messages,
                do_sample=True,
                temperature=implicit_config.refinement_temperature,
                top_p=implicit_config.refinement_top_p,
            )
            refined_traces.append(self._make_trace(f"refine_{index:02d}", output_text))
        self.score_candidates(sample, profile, injected_context, refined_traces)
        return refined_traces

    def adapt_on_trace(
        self,
        sample: MedicalVQASample,
        profile: QueryProfile,
        injected_context: str,
        target_trace: CandidateTrace,
        implicit_config: ImplicitConfig,
        output_dir: Path,
    ) -> Dict[str, float]:
        if not implicit_config.enable_lora_adaptation:
            return {}

        self._ensure_lora_adapter(
            output_dir=output_dir,
            adapter_name="implicit_adapter",
            lora_r=implicit_config.lora_r,
            lora_alpha=implicit_config.lora_alpha,
            lora_dropout=implicit_config.lora_dropout,
            target_modules=implicit_config.lora_target_modules,
            freeze_vision=True,
        )
        assert self._model is not None

        trainable_params = [parameter for parameter in self._model.parameters() if parameter.requires_grad]
        if not trainable_params:
            return {}

        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=implicit_config.learning_rate,
            weight_decay=implicit_config.weight_decay,
        )
        self._model.train()
        use_cache = getattr(self._model.config, "use_cache", None)
        if use_cache is not None:
            self._model.config.use_cache = False

        losses: List[float] = []
        for _ in range(implicit_config.adaptation_steps):
            optimizer.zero_grad(set_to_none=True)
            batch = self._build_training_batch(
                sample,
                profile,
                injected_context,
                target_trace.trace_text,
            )
            outputs = self._model(**batch)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, implicit_config.max_grad_norm)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        self._model.eval()
        if use_cache is not None:
            self._model.config.use_cache = use_cache

        self.save_state(output_dir)
        return {
            "adapt_loss": float(losses[-1]) if losses else 0.0,
            "adapt_steps": float(len(losses)),
            "trainable_params": float(sum(parameter.numel() for parameter in trainable_params)),
        }

    def grpo_update(
        self,
        sample: MedicalVQASample,
        profile: QueryProfile,
        injected_context: str,
        candidates: Sequence[CandidateTrace],
        grpo_config: GRPOConfig,
        output_dir: Path,
    ) -> Dict[str, float]:
        if not grpo_config.enable_lora_adaptation or not candidates:
            return {}

        self._ensure_lora_adapter(
            output_dir=output_dir,
            adapter_name="grpo_adapter",
            lora_r=grpo_config.lora_r,
            lora_alpha=grpo_config.lora_alpha,
            lora_dropout=grpo_config.lora_dropout,
            target_modules=grpo_config.lora_target_modules,
            freeze_vision=grpo_config.freeze_vision,
        )
        assert self._model is not None

        trainable_params = [parameter for parameter in self._model.parameters() if parameter.requires_grad]
        if not trainable_params:
            return {}

        if self._grpo_optimizer is None:
            self._grpo_optimizer = torch.optim.AdamW(
                trainable_params,
                lr=grpo_config.learning_rate,
                weight_decay=grpo_config.weight_decay,
            )
        optimizer = self._grpo_optimizer
        self._model.train()
        use_cache = getattr(self._model.config, "use_cache", None)
        if use_cache is not None:
            self._model.config.use_cache = False

        losses: List[float] = []
        kls: List[float] = []
        grad_norms: List[float] = []

        mini_batch_size = max(1, min(grpo_config.mini_batch_size, len(candidates)))
        for _ in range(grpo_config.update_steps):
            optimizer.zero_grad(set_to_none=True)
            pending = 0
            for candidate_index, candidate in enumerate(candidates):
                extra_instruction = ""
                if candidate.guided_by_skill:
                    extra_instruction = (
                        "Prioritize the retrieved skill guidance, stay concise, and keep the answer aligned with reusable rules."
                    )
                candidate_context = injected_context if candidate.guided_by_skill else ""
                batch = self._build_training_batch(
                    sample,
                    profile,
                    candidate_context,
                    candidate.trace_text,
                    extra_instruction=extra_instruction,
                )
                current_logprob = self._sequence_logprob(self._model, batch)
                reference_logprob = self._reference_sequence_logprob(batch)
                advantage = torch.tensor([candidate.advantage], device=current_logprob.device, dtype=current_logprob.dtype)
                old_logprob = torch.tensor(
                    [candidate.logprob],
                    device=current_logprob.device,
                    dtype=current_logprob.dtype,
                )
                policy_loss, _policy_kl = clip_ratio_loss(
                    current_logprob,
                    old_logprob,
                    advantage,
                    grpo_config.clip_epsilon,
                )
                reference_log_ratio = reference_logprob - current_logprob
                reference_kl = (
                    torch.exp(reference_log_ratio) - reference_log_ratio - 1.0
                ).mean()
                total_loss = policy_loss + grpo_config.kl_coef * reference_kl
                (total_loss / mini_batch_size).backward()
                pending += 1

                is_batch_end = pending >= mini_batch_size or candidate_index == len(candidates) - 1
                if is_batch_end:
                    grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, grpo_config.max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    pending = 0
                    grad_norms.append(
                        float(grad_norm.detach().cpu()) if isinstance(grad_norm, torch.Tensor) else float(grad_norm)
                    )

                losses.append(float(total_loss.detach().cpu()))
                kls.append(float(reference_kl.detach().cpu()))

        self._model.eval()
        if use_cache is not None:
            self._model.config.use_cache = use_cache

        self.score_candidates(sample, profile, injected_context, candidates)
        if self.config.backend == "vllm_hybrid":
            # vLLM must see the freshly updated adapter before the next rollout.
            self.save_state(output_dir)
        stats = summarize_update(losses, kls, grad_norms, grpo_config)
        stats["advantage_mean"] = float(sum(candidate.advantage for candidate in candidates) / len(candidates))
        return stats

    def pseudo_label_update(
        self,
        sample: MedicalVQASample,
        profile: QueryProfile,
        injected_context: str,
        target_trace: CandidateTrace,
        grpo_config: GRPOConfig,
        output_dir: Path,
    ) -> Dict[str, float]:
        if not grpo_config.enable_lora_adaptation:
            return {}

        self._ensure_lora_adapter(
            output_dir=output_dir,
            adapter_name="grpo_adapter",
            lora_r=grpo_config.lora_r,
            lora_alpha=grpo_config.lora_alpha,
            lora_dropout=grpo_config.lora_dropout,
            target_modules=grpo_config.lora_target_modules,
            freeze_vision=grpo_config.freeze_vision,
        )
        assert self._model is not None

        trainable_params = [parameter for parameter in self._model.parameters() if parameter.requires_grad]
        if not trainable_params:
            return {}

        if self._grpo_optimizer is None:
            self._grpo_optimizer = torch.optim.AdamW(
                trainable_params,
                lr=grpo_config.learning_rate,
                weight_decay=grpo_config.weight_decay,
            )
        optimizer = self._grpo_optimizer
        self._model.train()
        use_cache = getattr(self._model.config, "use_cache", None)
        if use_cache is not None:
            self._model.config.use_cache = False

        batch = self._build_training_batch(
            sample,
            profile,
            injected_context,
            target_trace.trace_text,
        )
        losses: List[float] = []
        grad_norms: List[float] = []
        for _ in range(grpo_config.update_steps):
            optimizer.zero_grad(set_to_none=True)
            loss = self._model(**batch).loss
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, grpo_config.max_grad_norm)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            grad_norms.append(
                float(grad_norm.detach().cpu()) if isinstance(grad_norm, torch.Tensor) else float(grad_norm)
            )

        self._model.eval()
        if use_cache is not None:
            self._model.config.use_cache = use_cache

        if self.config.backend == "vllm_hybrid":
            self.save_state(output_dir)
        return summarize_update(losses, [], grad_norms, grpo_config)

    def load_state(
        self,
        output_dir: Path,
        implicit_config: Optional[ImplicitConfig] = None,
        grpo_config: Optional[GRPOConfig] = None,
    ) -> None:
        if implicit_config is not None and implicit_config.enable_lora_adaptation:
            implicit_dir = output_dir / "implicit_adapter"
            if implicit_dir.exists():
                self._ensure_lora_adapter(
                    output_dir=output_dir,
                    adapter_name="implicit_adapter",
                    lora_r=implicit_config.lora_r,
                    lora_alpha=implicit_config.lora_alpha,
                    lora_dropout=implicit_config.lora_dropout,
                    target_modules=implicit_config.lora_target_modules,
                    freeze_vision=True,
                )
        if grpo_config is not None and grpo_config.enable_lora_adaptation:
            grpo_dir = output_dir / "grpo_adapter"
            if grpo_dir.exists():
                self._ensure_lora_adapter(
                    output_dir=output_dir,
                    adapter_name="grpo_adapter",
                    lora_r=grpo_config.lora_r,
                    lora_alpha=grpo_config.lora_alpha,
                    lora_dropout=grpo_config.lora_dropout,
                    target_modules=grpo_config.lora_target_modules,
                    freeze_vision=grpo_config.freeze_vision,
                )

    def save_state(self, output_dir: Path) -> None:
        if not self._adapter_initialized or self._adapter_dir is None:
            return
        assert self._model is not None
        self._adapter_dir.mkdir(parents=True, exist_ok=True)
        self._model.save_pretrained(str(self._adapter_dir))
        self._write_adapter_metadata(self._adapter_dir)


class VLLMHybridInferenceEngine(HFMultimodalInferenceEngine):
    """Use vLLM for rollouts while keeping torch/PEFT for scoring and updates."""

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self._vllm = None
        self._sampling_params_cls = None
        self._lora_request_cls = None
        self._vllm_lora_request = None
        self._vllm_adapter_version = 0
        self._adapter_save_count = 0
        self._vllm_lora_sync_ready = False
        self._hf_training_window_depth = 0
        self._grpo_idle_memory_reservation = _CudaIdleMemoryReservation(
            self.config.hf_device_ids,
            self.config.grpo_idle_memory_reservation_fraction,
        )
        self._acquire_grpo_idle_memory_reservation()

    @staticmethod
    def _format_reservation_sizes(sizes: Dict[int, int]) -> str:
        return ",".join(
            f"cuda:{device_id}={size / (1024**3):.2f}GiB"
            for device_id, size in sorted(sizes.items())
        )

    def _acquire_grpo_idle_memory_reservation(self) -> None:
        sizes = self._grpo_idle_memory_reservation.acquire()
        if sizes:
            print(
                "[grpo-idle-reservation] acquired "
                f"fraction={self._grpo_idle_memory_reservation.fraction:.3f} "
                f"{self._format_reservation_sizes(sizes)}"
            )

    def _release_grpo_idle_memory_reservation(self, operation: str) -> None:
        sizes = self._grpo_idle_memory_reservation.release()
        if sizes:
            print(
                "[grpo-idle-reservation] released "
                f"operation={operation} {self._format_reservation_sizes(sizes)}"
            )

    @contextmanager
    def _hf_training_memory_window(self, operation: str) -> Iterator[None]:
        outermost = self._hf_training_window_depth == 0
        if outermost:
            self._release_grpo_idle_memory_reservation(operation)
        self._hf_training_window_depth += 1
        operation_failed = False
        try:
            yield
        except BaseException:
            operation_failed = True
            raise
        finally:
            self._hf_training_window_depth -= 1
            if outermost:
                if operation_failed:
                    try:
                        self._acquire_grpo_idle_memory_reservation()
                    except Exception as exc:
                        print(
                            "[grpo-idle-reservation] restore_failed_after_operation_error "
                            f"operation={operation} error={exc}"
                        )
                else:
                    self._acquire_grpo_idle_memory_reservation()

    def score_candidates(
        self,
        sample: MedicalVQASample,
        profile: QueryProfile,
        injected_context: str,
        candidates: Sequence[CandidateTrace],
    ) -> None:
        with self._hf_training_memory_window("score_candidates"):
            super().score_candidates(sample, profile, injected_context, candidates)

    def grpo_update(
        self,
        sample: MedicalVQASample,
        profile: QueryProfile,
        injected_context: str,
        candidates: Sequence[CandidateTrace],
        grpo_config: GRPOConfig,
        output_dir: Path,
    ) -> Dict[str, float]:
        with self._hf_training_memory_window("grpo_update"):
            return super().grpo_update(
                sample,
                profile,
                injected_context,
                candidates,
                grpo_config,
                output_dir,
            )

    def pseudo_label_update(
        self,
        sample: MedicalVQASample,
        profile: QueryProfile,
        injected_context: str,
        target_trace: CandidateTrace,
        grpo_config: GRPOConfig,
        output_dir: Path,
    ) -> Dict[str, float]:
        with self._hf_training_memory_window("pseudo_label_update"):
            return super().pseudo_label_update(
                sample,
                profile,
                injected_context,
                target_trace,
                grpo_config,
                output_dir,
            )

    def _import_vllm(self) -> None:
        if self._sampling_params_cls is not None:
            return
        try:
            from vllm import LLM, SamplingParams
            from vllm.lora.request import LoRARequest
        except ImportError as exc:  # pragma: no cover - depends on optional vllm env
            raise RuntimeError(
                "backend='vllm_hybrid' requires vllm. Create/activate the skill_vllm environment first."
            ) from exc
        self._llm_cls = LLM
        self._sampling_params_cls = SamplingParams
        self._lora_request_cls = LoRARequest

    def _vllm_kwargs(self) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {
            "model": str(self._resolved_model_path),
            "tokenizer": str(self._resolved_processor_path),
            "trust_remote_code": self.config.trust_remote_code,
            "tensor_parallel_size": self.config.vllm_tensor_parallel_size,
            "gpu_memory_utilization": self.config.vllm_gpu_memory_utilization,
            "dtype": self.config.vllm_dtype,
            "max_num_seqs": self.config.vllm_max_num_seqs,
            "enforce_eager": self.config.vllm_enforce_eager,
            "shutdown_timeout": self.config.vllm_shutdown_timeout,
            "mm_processor_kwargs": self._vllm_mm_processor_kwargs(),
        }
        if self.config.vllm_device_ids:
            kwargs["device_ids"] = list(self.config.vllm_device_ids)
        if self.config.vllm_seed is not None:
            kwargs["seed"] = self.config.vllm_seed
        if self.config.vllm_max_model_len is not None:
            kwargs["max_model_len"] = self.config.vllm_max_model_len
        if self.config.vllm_max_num_batched_tokens is not None:
            kwargs["max_num_batched_tokens"] = self.config.vllm_max_num_batched_tokens
        limit_mm_per_prompt = {}
        if self.config.vllm_limit_images_per_prompt > 0:
            limit_mm_per_prompt["image"] = self.config.vllm_limit_images_per_prompt
        if self.config.vllm_limit_videos_per_prompt > 0:
            limit_mm_per_prompt["video"] = self.config.vllm_limit_videos_per_prompt
        if limit_mm_per_prompt:
            kwargs["limit_mm_per_prompt"] = limit_mm_per_prompt
        if self.config.vllm_enable_lora:
            kwargs.update(
                {
                    "enable_lora": True,
                    "max_loras": self.config.vllm_max_loras,
                    "max_lora_rank": self.config.vllm_max_lora_rank,
                }
            )
        return kwargs

    def _lazy_init_vllm(self) -> None:
        if self._vllm is not None:
            return
        self._import_vllm()
        self._lazy_init_processor()
        self._vllm = self._llm_cls(**self._vllm_kwargs())

    def _sampling_params(
        self,
        do_sample: Optional[bool] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        max_new_tokens: Optional[int] = None,
        num_outputs: int = 1,
    ) -> Any:
        assert self._sampling_params_cls is not None
        active_do_sample = self.config.do_sample if do_sample is None else do_sample
        active_temperature = self.config.temperature if temperature is None else temperature
        return self._sampling_params_cls(
            n=num_outputs,
            max_tokens=max_new_tokens or self.config.max_new_tokens,
            temperature=active_temperature if active_do_sample else 0.0,
            top_p=self.config.top_p if top_p is None else top_p,
            top_k=self.config.top_k,
            presence_penalty=self.config.presence_penalty,
            repetition_penalty=self.config.repetition_penalty,
        )

    def _vllm_lora_request_if_available(self) -> Any:
        if not self.config.vllm_enable_lora or self._adapter_dir is None or not self._adapter_dir.exists():
            return None
        assert self._lora_request_cls is not None
        if self._vllm_lora_request is None:
            if not self._vllm_lora_sync_ready:
                return None
            self._vllm_adapter_version += 1
            if self.config.vllm_lora_load_inplace:
                self._vllm_lora_request = self._lora_request_cls(
                    self.config.vllm_lora_name,
                    self.config.vllm_lora_int_id,
                    str(self._adapter_dir),
                    load_inplace=self._vllm_adapter_version > 1,
                )
            else:
                adapter_name = f"{self.config.vllm_lora_name}_{self._vllm_adapter_version}"
                adapter_id = self.config.vllm_lora_int_id + self._vllm_adapter_version
                self._vllm_lora_request = self._lora_request_cls(adapter_name, adapter_id, str(self._adapter_dir))
            self._vllm_lora_sync_ready = False
        return self._vllm_lora_request

    def _reset_vllm_adapter_view(self) -> None:
        self._vllm_lora_request = None
        self._vllm_lora_sync_ready = True
        if self.config.vllm_reload_on_lora_sync:
            self._vllm = None

    def _vllm_inputs_from_messages(self, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        self._lazy_init_processor()
        assert self._processor is not None
        prompt = self._apply_chat_template(
            messages,
            add_generation_prompt=True,
        )
        image_inputs, video_inputs = process_vision_info(messages)
        multi_modal_data: Dict[str, Any] = {}
        if image_inputs:
            multi_modal_data["image"] = image_inputs[0] if len(image_inputs) == 1 else image_inputs
        if video_inputs:
            multi_modal_data["video"] = video_inputs[0] if len(video_inputs) == 1 else video_inputs
        request: Dict[str, Any] = {"prompt": prompt}
        if multi_modal_data:
            request["multi_modal_data"] = multi_modal_data
        return request

    def _vllm_mm_processor_kwargs(self, include_video: bool = False) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {
            "min_pixels": self.config.vllm_mm_min_pixels,
            "max_pixels": self.config.vllm_mm_max_pixels,
        }
        if include_video:
            kwargs["fps"] = self.config.vllm_mm_fps
        return kwargs

    def _generate_from_messages(
        self,
        messages: List[Dict[str, Any]],
        do_sample: Optional[bool] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        max_new_tokens: Optional[int] = None,
        use_adapter: bool = True,
    ) -> str:
        self._lazy_init_vllm()
        assert self._vllm is not None
        inputs = self._vllm_inputs_from_messages(messages)
        sampling_params = self._sampling_params(
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
        )
        kwargs: Dict[str, Any] = {"sampling_params": sampling_params}
        if use_adapter:
            lora_request = self._vllm_lora_request_if_available()
            if lora_request is not None:
                kwargs["lora_request"] = lora_request
        if "multi_modal_data" in inputs:
            kwargs["mm_processor_kwargs"] = self._vllm_mm_processor_kwargs(
                include_video="video" in inputs["multi_modal_data"]
            )
        outputs = self._vllm.generate([inputs], **kwargs)
        return outputs[0].outputs[0].text

    def generate_candidates(
        self,
        sample: MedicalVQASample,
        profile: QueryProfile,
        injected_context: str,
        num_candidates: int,
        guided_candidate_count: int = 0,
    ) -> List[CandidateTrace]:
        prompts: List[tuple[bool, List[Dict[str, Any]]]] = []
        for index in range(num_candidates):
            extra_instruction = ""
            guided_by_skill = index < guided_candidate_count
            candidate_context = injected_context if guided_by_skill else ""
            if guided_by_skill:
                extra_instruction = (
                    "Prioritize the retrieved skill guidance, stay concise, and keep the answer aligned with reusable rules."
                )
            prompt = self._build_prompt(sample, profile, candidate_context, extra_instruction=extra_instruction)
            prompts.append((guided_by_skill, self._build_messages(sample, prompt)))

        self._lazy_init_vllm()
        assert self._vllm is not None
        grouped_prompts: List[tuple[List[int], bool, List[Dict[str, Any]]]] = []
        if self.config.vllm_use_multi_output_sampling:
            for guided_by_skill in (True, False):
                indices = [index for index, (guided, _messages) in enumerate(prompts) if guided == guided_by_skill]
                if indices:
                    grouped_prompts.append((indices, guided_by_skill, prompts[indices[0]][1]))
        else:
            grouped_prompts = [([index], guided, messages) for index, (guided, messages) in enumerate(prompts)]

        inputs = [self._vllm_inputs_from_messages(messages) for _indices, _guided, messages in grouped_prompts]
        sampling_params = [self._sampling_params(num_outputs=len(indices)) for indices, _guided, _messages in grouped_prompts]
        kwargs: Dict[str, Any] = {"sampling_params": sampling_params}
        lora_request = self._vllm_lora_request_if_available()
        if lora_request is not None:
            kwargs["lora_request"] = lora_request
        if any("multi_modal_data" in request for request in inputs):
            kwargs["mm_processor_kwargs"] = self._vllm_mm_processor_kwargs(
                include_video=any("video" in request.get("multi_modal_data", {}) for request in inputs)
            )
        outputs = self._vllm.generate(inputs, **kwargs)

        indexed_traces: Dict[int, CandidateTrace] = {}
        for (indices, guided_by_skill, _messages), request_output in zip(grouped_prompts, outputs):
            if len(request_output.outputs) != len(indices):
                raise RuntimeError(
                    f"vLLM returned {len(request_output.outputs)} outputs for a requested group of {len(indices)}"
                )
            for index, completion in zip(indices, request_output.outputs):
                trace = self._make_trace(
                    f"cand_{index:02d}",
                    completion.text,
                    guided_by_skill=guided_by_skill,
                )
                trace.metadata["used_skill_context"] = bool(guided_by_skill and injected_context)
                indexed_traces[index] = trace
        traces = [indexed_traces[index] for index in range(num_candidates)]
        if self.config.vllm_score_candidates_after_generation:
            self.score_candidates(sample, profile, injected_context, traces)
        return traces

    def load_state(
        self,
        output_dir: Path,
        implicit_config: Optional[ImplicitConfig] = None,
        grpo_config: Optional[GRPOConfig] = None,
    ) -> None:
        with self._hf_training_memory_window("load_state"):
            super().load_state(
                output_dir,
                implicit_config=implicit_config,
                grpo_config=grpo_config,
            )
        if self._adapter_dir is not None:
            self._reset_vllm_adapter_view()

    def save_state(self, output_dir: Path) -> None:
        previous_adapter_dir = self._adapter_dir
        super().save_state(output_dir)
        if not self._adapter_initialized or self._adapter_dir is None or self._adapter_dir != previous_adapter_dir:
            return
        self._adapter_save_count += 1
        if self._adapter_save_count % self.config.vllm_lora_sync_interval == 0:
            self._reset_vllm_adapter_view()

    def close(self) -> None:
        self._release_grpo_idle_memory_reservation("close")
        active_vllm = self._vllm
        self._vllm = None
        if active_vllm is not None:
            llm_engine = getattr(active_vllm, "llm_engine", None)
            engine_core = getattr(llm_engine, "engine_core", None)
            shutdown = getattr(engine_core, "shutdown", None)
            if callable(shutdown):
                try:
                    shutdown(timeout=float(self.config.vllm_shutdown_timeout + 15))
                except Exception:
                    pass
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            try:
                torch.distributed.destroy_process_group()
            except Exception:
                pass
        super().close()


def build_inference_engine(config: ModelConfig) -> BaseInferenceEngine:
    if config.backend == "oracle_stub":
        return OracleStubInferenceEngine(config)
    if config.backend == "echo":
        return EchoInferenceEngine(config)
    if config.backend == "vllm_hybrid":
        return VLLMHybridInferenceEngine(config)
    return HFMultimodalInferenceEngine(config)
