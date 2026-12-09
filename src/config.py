from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re
from typing import Dict, List, Literal, Optional

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


METHOD_ALIASES = {
    "implicit": "implicit_ce",
    "router": "adaptive_router",
    "our": "adaptive_router_strict_dual_visual_open",
    "our_strict": "adaptive_router_strict_dual_visual_open",
    "adaptive_router_v2": "adaptive_router_strict_dual_visual_open",
    "visual_router": "adaptive_router_strict_dual_visual_open",
    "gated_router": "adaptive_router_gated_dual",
}
VALID_METHODS = {
    "base",
    "base_sc4",
    "memory",
    "skill",
    "implicit_ce",
    "grpo",
    "dual_uncoupled",
    "dual",
    "trace",
    "adaptive_router",
    "adaptive_router_gated_dual",
    "adaptive_router_strict_dual_visual_open",
}


class DatasetConfig(BaseModel):
    name: str = "slake"
    hf_repo_candidates: List[str] = Field(default_factory=list)
    cache_dir: str = "data/raw/hf"
    image_root: Optional[str] = None
    manifest_path: Optional[str] = None
    eval_split: str = "test"
    max_samples: Optional[int] = None
    sequential_order: str = "sample_id"
    order_seed: int = 7


class ModelConfig(BaseModel):
    backend: Literal["auto", "hf_multimodal", "vllm_hybrid", "oracle_stub", "echo"] = "auto"
    requested_backend: Optional[str] = None
    execution_mode: str = "unresolved"
    model_family: Literal["auto", "qwen2_5_vl", "qwen3_vl", "qwen3_5"] = "auto"
    local_model_path: str
    processor_path: Optional[str] = None
    num_candidates: int = 4
    max_new_tokens: int = 96
    temperature: float = 0.8
    top_p: float = 0.9
    top_k: int = 20
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    do_sample: bool = True
    enable_thinking: bool = False
    device: str = "cuda"
    use_flash_attention: bool = False
    trust_remote_code: bool = False
    torch_device_map: Literal["single", "auto"] = "single"
    hf_device_ids: List[int] = Field(default_factory=list)
    hf_device_free_memory_bytes: Dict[int, int] = Field(default_factory=dict)
    hf_max_memory_fraction_per_model: float = 0.42
    hf_low_memory_weight_budget_gb_per_device: float = 6.0
    grpo_idle_memory_reservation_fraction: float = 0.0
    hf_low_memory_fallback: bool = False
    single_gpu_grpo_fallback_to_hf: bool = True
    auto_gpu_selection_by_free_memory: bool = True
    hybrid_low_memory_fallback_to_hf: bool = True
    hybrid_min_vllm_free_gb: float = 28.0
    hybrid_min_hf_training_free_gb: float = 24.0
    vllm_tensor_parallel_size: int = 1
    vllm_auto_tensor_parallel: bool = True
    vllm_device_ids: List[int] = Field(default_factory=list)
    vllm_gpu_memory_utilization: float = 0.85
    vllm_max_model_len: Optional[int] = 4096
    vllm_max_num_seqs: int = 8
    vllm_inference_min_num_seqs: int = 32
    vllm_max_num_batched_tokens: Optional[int] = None
    vllm_seed: Optional[int] = None
    vllm_dtype: str = "auto"
    vllm_enable_lora: bool = True
    vllm_lora_sync_interval: int = 1
    vllm_lora_name: str = "online_adapter"
    vllm_lora_int_id: int = 1
    vllm_lora_load_inplace: bool = True
    vllm_max_loras: int = 16
    vllm_max_lora_rank: int = 64
    vllm_reload_on_lora_sync: bool = False
    vllm_score_candidates_after_generation: bool = False
    vllm_mm_min_pixels: int = 784
    vllm_mm_max_pixels: int = 1003520
    vllm_mm_fps: int = 1
    vllm_limit_images_per_prompt: int = 1
    vllm_limit_videos_per_prompt: int = 0
    vllm_enforce_eager: bool = False
    vllm_use_multi_output_sampling: bool = True
    vllm_shutdown_timeout: int = 30
    system_prompt: str

    @field_validator("vllm_tensor_parallel_size", "vllm_max_num_seqs", "vllm_lora_sync_interval")
    @classmethod
    def _positive_int(cls, value: int) -> int:
        if value < 1:
            raise ValueError("value must be >= 1")
        return value

    @field_validator("vllm_shutdown_timeout")
    @classmethod
    def _nonnegative_shutdown_timeout(cls, value: int) -> int:
        if value < 0:
            raise ValueError("vllm_shutdown_timeout must be >= 0")
        return value

    @field_validator("hf_device_ids", "vllm_device_ids")
    @classmethod
    def _unique_nonnegative_device_ids(cls, value: List[int]) -> List[int]:
        normalized = [int(device_id) for device_id in value]
        if any(device_id < 0 for device_id in normalized):
            raise ValueError("GPU device ids must be non-negative")
        if len(normalized) != len(set(normalized)):
            raise ValueError("GPU device ids must not contain duplicates")
        return normalized

    @field_validator("hf_max_memory_fraction_per_model", "vllm_gpu_memory_utilization")
    @classmethod
    def _valid_memory_fraction(cls, value: float) -> float:
        if not 0.0 < value <= 1.0:
            raise ValueError("GPU memory fractions must be in (0, 1]")
        return value

    @field_validator("grpo_idle_memory_reservation_fraction")
    @classmethod
    def _valid_idle_memory_reservation_fraction(cls, value: float) -> float:
        if not 0.0 <= value < 1.0:
            raise ValueError("grpo_idle_memory_reservation_fraction must be in [0, 1)")
        return value

    @field_validator(
        "hf_low_memory_weight_budget_gb_per_device",
        "hybrid_min_vllm_free_gb",
        "hybrid_min_hf_training_free_gb",
    )
    @classmethod
    def _positive_float(cls, value: float) -> float:
        if value <= 0.0:
            raise ValueError("memory thresholds must be positive")
        return value


class RetrievalConfig(BaseModel):
    top_k: int = 3
    word_ngram_weight: float = 0.6
    char_ngram_weight: float = 0.4
    semantic_weight: float = 0.35
    metadata_weight: float = 0.45
    history_weight: float = 0.10
    require_question_type_match: bool = True
    require_answer_style_match: bool = True
    require_modality_match: bool = True
    require_content_match: bool = True
    modality_mismatch_penalty: float = 0.35
    content_mismatch_penalty: float = 0.45
    weak_signal_penalty: float = 0.10
    score_threshold: float = 0.10

    @model_validator(mode="before")
    @classmethod
    def _upgrade_legacy_fields(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        upgraded = dict(data)
        if "word_ngram_weight" not in upgraded and "lexical_weight" in upgraded:
            upgraded["word_ngram_weight"] = upgraded["lexical_weight"]
        if "char_ngram_weight" not in upgraded and "dense_weight" in upgraded:
            upgraded["char_ngram_weight"] = upgraded["dense_weight"]
        if "history_weight" not in upgraded and "reuse_weight" in upgraded:
            upgraded["history_weight"] = upgraded["reuse_weight"]
        return upgraded

    @property
    def lexical_weight(self) -> float:
        return self.word_ngram_weight

    @property
    def dense_weight(self) -> float:
        return self.char_ngram_weight

    @property
    def reuse_weight(self) -> float:
        return self.history_weight


class RewardConfig(BaseModel):
    alpha: float = 0.5
    beta: float = 0.25
    format_weight: float = 0.15
    conservativeness_weight: float = 0.10
    agreement_weight: float = 0.75
    positive_memory_threshold: float = 0.6


class PseudoLabelConfig(BaseModel):
    closed_min_votes: int = 3
    open_min_votes: int = 2
    abnormality_closed_min_votes: int = 3
    min_vote_margin: int = 1
    skip_grpo_on_low_confidence: bool = True
    skip_skill_extraction_on_low_confidence: bool = True
    conservative_low_confidence_selection: bool = True


class ImplicitConfig(BaseModel):
    refinement_rounds: int = 1
    num_refine_candidates: int = 1
    refinement_temperature: float = 0.2
    refinement_top_p: float = 0.9
    enable_lora_adaptation: bool = True
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = Field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    adaptation_steps: int = 1
    learning_rate: float = 5e-5
    max_grad_norm: float = 1.0
    weight_decay: float = 0.0
    save_adapter_every: int = 10


class GRPOConfig(BaseModel):
    enable_lora_adaptation: bool = True
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = Field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    freeze_vision: bool = True
    clip_epsilon: float = 0.2
    kl_coef: float = 0.02
    update_steps: int = 1
    learning_rate: float = 2e-5
    max_grad_norm: float = 1.0
    weight_decay: float = 0.0
    mini_batch_size: int = 4
    advantage_eps: float = 1e-6
    save_adapter_every: int = 10


class SemanticEncoderConfig(BaseModel):
    backend: Literal["auto", "sentence_transformer", "tfidf"] = "auto"
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    device: str = "cpu"
    batch_size: int = 16
    cache_dir: Optional[str] = None


class SkillCouplingConfig(BaseModel):
    guided_rollout_ratio: float = 0.25
    adherence_reward_weight: float = 0.0
    violation_penalty: float = 0.12
    min_retrieval_score_for_guidance: float = 0.35
    min_retrieval_score_for_reward: float = 0.45
    require_content_match_for_guidance: bool = True
    skill_extraction_min_advantage: float = 0.0
    skill_extraction_min_score: float = 0.6
    strict_dual_min_retrieval_score: float = 0.75
    strict_dual_min_family_support: int = 3
    strict_dual_min_family_exact_match: float = 0.75


class ModelRouterConfig(BaseModel):
    enabled: bool = False
    skill_path: Optional[str] = None
    allowed_routes: List[Literal["skill", "grpo", "dual"]] = Field(
        default_factory=lambda: ["skill", "grpo", "dual"]
    )
    fallback_route: Literal["skill", "grpo", "dual"] = "skill"
    max_new_tokens: int = 96
    temperature: float = 0.0
    top_p: float = 1.0
    require_labels: bool = True
    policy_retry_attempts: int = 1
    grpo_update_budget: Optional[int] = None

    @model_validator(mode="after")
    def _validate_router(self) -> "ModelRouterConfig":
        if self.enabled and not self.skill_path:
            raise ValueError("model_router.skill_path is required when model_router.enabled=true")
        if not self.allowed_routes:
            raise ValueError("model_router.allowed_routes must not be empty")
        if len(self.allowed_routes) != len(set(self.allowed_routes)):
            raise ValueError("model_router.allowed_routes must not contain duplicates")
        if self.fallback_route not in self.allowed_routes:
            raise ValueError("model_router.fallback_route must be listed in model_router.allowed_routes")
        if self.max_new_tokens < 8:
            raise ValueError("model_router.max_new_tokens must be >= 8")
        if self.temperature < 0.0:
            raise ValueError("model_router.temperature must be >= 0")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("model_router.top_p must be in (0, 1]")
        if self.policy_retry_attempts < 0:
            raise ValueError("model_router.policy_retry_attempts must be >= 0")
        if self.grpo_update_budget is not None and self.grpo_update_budget < 1:
            raise ValueError("model_router.grpo_update_budget must be >= 1 when configured")
        return self


class TraceConfig(BaseModel):
    """tau_0 and tau_PL of the trust-aware router; T_t is binary (paper Eq. 5-9)."""

    admissibility_threshold: float = 1.0
    pseudo_label_trust_threshold: float = 1.0

    @field_validator("admissibility_threshold", "pseudo_label_trust_threshold")
    @classmethod
    def _valid_trust_threshold(cls, value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise ValueError("trace trust thresholds must be in [0, 1]")
        return value


class BankingConfig(BaseModel):
    add_threshold: float = 0.72
    merge_threshold: float = 0.58
    novelty_threshold: float = 0.30
    max_examples_per_skill: int = 3
    max_skills: int = 256
    bank_score_weights: Dict[str, float] = Field(
        default_factory=lambda: {
            "answer": 0.4,
            "reuse": 0.3,
            "novelty": 0.2,
            "specificity_penalty": 0.1,
        }
        )


class TransferConfig(BaseModel):
    init_skill_bank_path: Optional[str] = None
    init_memory_bank_path: Optional[str] = None
    freeze_loaded_bank: bool = False


class RuntimeConfig(BaseModel):
    seed: int = 7
    cuda_visible_devices: Optional[str] = None
    env: Dict[str, Optional[str]] = Field(default_factory=dict)
    save_traces: bool = True
    save_bank_every: int = 10
    show_progress: bool = True
    resume: bool = False
    log_mark: str = "v1"
    log_group: Optional[str] = None
    prefix_metric_windows: List[int] = Field(default_factory=lambda: [50, 100])

    @field_validator("log_mark")
    @classmethod
    def _validate_log_mark(cls, value: str) -> str:
        return cls._validate_path_component(value, "runtime.log_mark")

    @field_validator("log_group", mode="before")
    @classmethod
    def _validate_log_group(cls, value: object) -> Optional[str]:
        if value is None:
            return None
        normalized = str(value).strip()
        if not normalized:
            return None
        return cls._validate_path_component(normalized, "runtime.log_group")

    @staticmethod
    def _validate_path_component(value: str, field_name: str) -> str:
        normalized = value.strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", normalized):
            raise ValueError(
                f"{field_name} must be a single safe directory name containing only letters, numbers, '.', '_' or '-'"
            )
        return normalized

    @field_validator("cuda_visible_devices", mode="before")
    @classmethod
    def _normalize_cuda_visible_devices(cls, value: object) -> Optional[str]:
        if value is None:
            return None
        normalized = str(value).strip()
        return normalized or None

    @field_validator("env", mode="before")
    @classmethod
    def _normalize_env(cls, value: object) -> Dict[str, Optional[str]]:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise ValueError("runtime.env must be a mapping of environment variable names to values")

        normalized: Dict[str, Optional[str]] = {}
        for key, raw_value in value.items():
            name = str(key).strip()
            if not name:
                raise ValueError("runtime.env contains an empty environment variable name")
            normalized[name] = None if raw_value is None else str(raw_value)
        return normalized


class ExperimentConfig(BaseModel):
    experiment_name: str = "slake_skill_mvp"
    method: Literal[
        "base",
        "base_sc4",
        "memory",
        "skill",
        "implicit_ce",
        "grpo",
        "dual_uncoupled",
        "dual",
        "trace",
        "adaptive_router",
        "adaptive_router_gated_dual",
        "adaptive_router_strict_dual_visual_open",
    ] = "skill"
    output_dir: str = "outputs"
    dataset: DatasetConfig
    model: ModelConfig
    retrieval: RetrievalConfig = RetrievalConfig()
    reward: RewardConfig = RewardConfig()
    implicit: ImplicitConfig = ImplicitConfig()
    grpo: GRPOConfig = GRPOConfig()
    semantic_encoder: SemanticEncoderConfig = SemanticEncoderConfig()
    pseudo_label: PseudoLabelConfig = PseudoLabelConfig()
    skill_coupling: SkillCouplingConfig = SkillCouplingConfig()
    trace: TraceConfig = TraceConfig()
    model_router: ModelRouterConfig = ModelRouterConfig()
    banking: BankingConfig = BankingConfig()
    transfer: TransferConfig = TransferConfig()
    runtime: RuntimeConfig = RuntimeConfig()

    @field_validator("experiment_name")
    @classmethod
    def _validate_experiment_name(cls, value: str) -> str:
        return RuntimeConfig._validate_path_component(value, "experiment_name")

    @field_validator("method", mode="before")
    @classmethod
    def _normalize_method(cls, value: str) -> str:
        normalized = METHOD_ALIASES.get(value, value)
        if normalized not in VALID_METHODS:
            raise ValueError(f"Unsupported method '{value}'. Valid methods: {sorted(VALID_METHODS)}")
        return normalized

    def prepare_output_layout(self, run_date: Optional[str] = None) -> str:
        if self.runtime.log_group:
            return self.runtime.log_group
        if self.runtime.resume:
            raise ValueError(
                "runtime.log_group must name an existing date+mark log folder when runtime.resume is true"
            )
        date_prefix = run_date or datetime.now().strftime("%Y%m%d")
        self.runtime.log_group = f"{date_prefix}_{self.runtime.log_mark}"
        return self.runtime.log_group

    def resolve_output_dir(self, project_root: Path) -> Path:
        log_group = self.prepare_output_layout()
        return project_root / self.output_dir / log_group / self.experiment_name


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return ExperimentConfig.model_validate(raw)
