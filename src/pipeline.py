from __future__ import annotations

import json
import hashlib
import math
import os
import random
import signal
import shutil
import subprocess
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set

import numpy as np
import torch
import yaml
from tqdm.auto import tqdm

from .config import ExperimentConfig
from .data import MedicalVQADatasetLoader
from .extractor import RuleBasedSkillExtractor
from .execution import ExecutionPlan, resolve_execution_plan
from .grader import SkillAwareGrader
from .grpo_trainer import assign_group_advantages
from .memory_bank import RawMemoryBank
from .metrics import aggregate_metrics, evaluate_prediction
from .modeling import build_inference_engine
from .pseudo_label import (
    PseudoLabelResult,
    consensus_admissible,
    select_pseudo_label,
    select_pseudo_label_with_confidence,
    select_pseudo_label_with_encoder,
)
from .rewards import (
    answer_format_score,
    canonical_answer,
    canonical_visual_open_answer,
    compute_reward_breakdowns,
    conservativeness_score,
)
from .semantic_encoder import SemanticEncoder
from .skill_bank import SkillBank
from .retrieval import _family_content_value, _expected_content_types
from .taxonomy import build_query_profile, normalize_content_type
from .types import CandidateTrace, SampleRunResult


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


ROUTER_METHOD = "adaptive_router"
GATED_ROUTER_METHOD = "adaptive_router_gated_dual"
STRICT_VISUAL_ROUTER_METHOD = "adaptive_router_strict_dual_visual_open"
TRACE_METHOD = "trace"
TRACE_CHANNEL_LABELS = {"none": "None", "skill": "Symbolic", "grpo": "Parametric", "dual": "Dual"}
ROUTER_POLICY_LABELS = {
    ROUTER_METHOD: "closed->skill; open->base_sc4",
    GATED_ROUTER_METHOD: "closed_easy->skill; closed_hard_high_conf->dual; closed_hard_low_conf->skill; open->base_sc4",
    STRICT_VISUAL_ROUTER_METHOD: (
        "closed_default->skill; closed_hard_extreme_retrieval_reliable_family->dual; "
        "open_modality/size/quantity->skill+canonicalizer; open_color->base_sc4+canonicalizer; "
        "open_other->grpo"
    ),
    TRACE_METHOD: "predict_then_evolve; inadmissible->none; U_S&U_P&K->dual; U_S->skill; U_P->grpo",
}
ONLINE_METHODS = {
    "skill",
    "implicit_ce",
    "grpo",
    "dual_uncoupled",
    "dual",
    TRACE_METHOD,
    ROUTER_METHOD,
    GATED_ROUTER_METHOD,
    STRICT_VISUAL_ROUTER_METHOD,
}
SEMANTIC_SELECTION_METHODS = {*ONLINE_METHODS, "base_sc4"}
SKILL_METHODS = {"skill", "dual", "dual_uncoupled", TRACE_METHOD, ROUTER_METHOD, GATED_ROUTER_METHOD, STRICT_VISUAL_ROUTER_METHOD}
GRPO_METHODS = {"grpo", "dual", "dual_uncoupled", TRACE_METHOD, GATED_ROUTER_METHOD, STRICT_VISUAL_ROUTER_METHOD}


class SkillEvoMedVQAPipeline:
    def __init__(self, config: ExperimentConfig, project_root: Path):
        self.config = config
        visible_device_count = torch.cuda.device_count()
        memory_info = [torch.cuda.mem_get_info(device_id) for device_id in range(visible_device_count)]
        free_memory_bytes = [free_bytes for free_bytes, _total_bytes in memory_info]
        total_memory_bytes = [total_bytes for _free_bytes, total_bytes in memory_info]
        self.execution_plan: ExecutionPlan = resolve_execution_plan(
            config,
            visible_device_count,
            cuda_free_memory_bytes=free_memory_bytes,
            cuda_total_memory_bytes=total_memory_bytes,
        )
        self.project_root = project_root
        self.model_router_skill_path: Path | None = None
        self.model_router_skill_text = ""
        self.model_router_skill_sha256: str | None = None
        self.model_router_skill_id: str | None = None
        self.model_router_skill_version: str | None = None
        self.model_router_decision_table: List[Dict[str, Any]] = []
        self._load_model_router_skill()
        self.output_dir = config.resolve_output_dir(project_root)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.traces_path = self.output_dir / "traces.jsonl"
        self.summary_path = self.output_dir / "summary.json"
        self.resolved_config_path = self.output_dir / "config.resolved.yaml"
        self.run_metadata_path = self.output_dir / "run_metadata.json"
        self.skill_bank_path = self.output_dir / "skill_bank.yaml"
        self.memory_bank_path = self.output_dir / "memory_bank.json"
        self.skill_bank_markdown_path = self.output_dir / "skill_bank.md"
        self.skills_dir = self.output_dir / "skills"
        self.implicit_adapter_dir = self.output_dir / "implicit_adapter"
        self.grpo_adapter_dir = self.output_dir / "grpo_adapter"
        self.processed_sample_keys: Set[str] = set()
        self.existing_trace_records: List[Dict[str, Any]] = []
        self._stop_requested = False
        self._stop_signal_count = 0
        self._install_terminal_signal_handlers()

        if self.config.runtime.resume:
            self._load_existing_traces()
            self._validate_model_router_resume_records()
        else:
            self._reset_standard_outputs()

        self._save_run_manifest()

        set_seed(config.runtime.seed)

        self.dataset_loader = MedicalVQADatasetLoader(config.dataset)
        self.engine = build_inference_engine(config.model)
        self.skill_bank = SkillBank(config.banking)
        self.memory_bank = RawMemoryBank()
        self.extractor = RuleBasedSkillExtractor()
        self.grader = SkillAwareGrader(config.banking)
        self.semantic_encoder = SemanticEncoder(config.semantic_encoder)
        self._load_transfer_bootstrap()
        if self.config.runtime.resume:
            self._restore_state()

    def _save_run_manifest(self) -> None:
        with self.resolved_config_path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(
                self.config.model_dump(mode="json"),
                handle,
                allow_unicode=True,
                sort_keys=False,
            )

        try:
            git_commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=self.project_root,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except Exception:
            git_commit = "unknown"

        manifest_hash = None
        if self.config.dataset.manifest_path:
            manifest_path = self.project_root / self.config.dataset.manifest_path
            if manifest_path.exists():
                digest = hashlib.sha256()
                with manifest_path.open("rb") as handle:
                    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(chunk)
                manifest_hash = digest.hexdigest()

        payload = {
            "experiment_name": self.config.experiment_name,
            "method": self.config.method,
            "git_commit": git_commit,
            "dataset_manifest_sha256": manifest_hash,
            "cuda_visible_devices": self.config.runtime.cuda_visible_devices,
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device_count_visible": torch.cuda.device_count(),
            "execution_plan": self.execution_plan.to_record(),
            "resume_requested": bool(self.config.runtime.resume),
            "existing_trace_count": len(self.existing_trace_records),
            "model_router": {
                "enabled": self._uses_model_router(),
                "skill_path": str(self.model_router_skill_path) if self.model_router_skill_path else None,
                "skill_sha256": self.model_router_skill_sha256,
                "skill_id": self.model_router_skill_id,
                "skill_version": self.model_router_skill_version,
                "protocol": (
                    "skill_defined_two_stage_rule_audited" if self._uses_model_router() else None
                ),
                "base_model_calls_per_sample": 2 if self._uses_model_router() else 0,
                "model_calls_per_sample": 2 if self._uses_model_router() else 0,
                "max_model_calls_per_sample": (
                    2 * (self.config.model_router.policy_retry_attempts + 1)
                    if self._uses_model_router()
                    else 0
                ),
                "policy_retry_attempts": self.config.model_router.policy_retry_attempts,
                "grpo_update_budget": self.config.model_router.grpo_update_budget,
                "uses_policy_adapter": False,
            },
            "created_at_unix": time.time(),
        }
        with self.run_metadata_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)

    def _reset_standard_outputs(self) -> None:
        for path in (
            self.traces_path,
            self.summary_path,
            self.skill_bank_path,
            self.memory_bank_path,
            self.skill_bank_markdown_path,
        ):
            if path.exists():
                path.unlink()
        if self.skills_dir.exists():
            for skill_file in self.skills_dir.glob("*.md"):
                skill_file.unlink()
        if self.implicit_adapter_dir.exists():
            shutil.rmtree(self.implicit_adapter_dir)
        if self.grpo_adapter_dir.exists():
            shutil.rmtree(self.grpo_adapter_dir)

    def _sample_key(self, sample_record: Dict[str, Any] | Any) -> str:
        if isinstance(sample_record, dict):
            sample = sample_record["sample"]
            metadata = sample.get("metadata") or {}
            question = str(sample.get("question", "")).strip()
            source_id = metadata.get("source_sample_id") or metadata.get("qid")
            if source_id is not None:
                digest = hashlib.sha256(question.encode("utf-8")).hexdigest()[:16]
                return f"source::{source_id}::{digest}"
            return f"{sample['dataset_name']}::{sample['split']}::{sample['sample_id']}"
        metadata = sample_record.metadata or {}
        source_id = metadata.get("source_sample_id") or metadata.get("qid")
        if source_id is not None:
            question = str(sample_record.question).strip()
            digest = hashlib.sha256(question.encode("utf-8")).hexdigest()[:16]
            return f"source::{source_id}::{digest}"
        return f"{sample_record.dataset_name}::{sample_record.split}::{sample_record.sample_id}"

    def _install_terminal_signal_handlers(self) -> None:
        for signal_name in ("SIGINT", "SIGTERM", "SIGHUP"):
            active_signal = getattr(signal, signal_name, None)
            if active_signal is None:
                continue
            try:
                signal.signal(active_signal, self._handle_terminal_signal)
            except (OSError, RuntimeError, ValueError):
                continue

    def _handle_terminal_signal(self, signum: int, _frame: Any) -> None:
        self._stop_signal_count += 1
        if self._stop_signal_count > 1:
            raise KeyboardInterrupt(f"forced termination after repeated signal {signum}")
        self._stop_requested = True

    def _load_existing_traces(self) -> None:
        if not self.traces_path.exists():
            return
        valid_end_offset = 0
        file_size = self.traces_path.stat().st_size
        with self.traces_path.open("rb") as handle:
            while True:
                raw_line = handle.readline()
                if not raw_line:
                    break
                line_end_offset = handle.tell()
                if not raw_line.strip():
                    valid_end_offset = line_end_offset
                    continue
                try:
                    record = json.loads(raw_line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    if line_end_offset != file_size:
                        raise RuntimeError(
                            f"Malformed trace record before EOF in '{self.traces_path}'"
                        )
                    break
                sample_key = self._sample_key(record)
                if sample_key not in self.processed_sample_keys:
                    self.existing_trace_records.append(record)
                    self.processed_sample_keys.add(sample_key)
                valid_end_offset = line_end_offset
        if valid_end_offset < file_size:
            with self.traces_path.open("r+b") as handle:
                handle.truncate(valid_end_offset)

    def _restore_state(self) -> None:
        if self.config.method in SKILL_METHODS and not self._uses_frozen_transfer_bank():
            self.skill_bank.load(self.skill_bank_path)
        if self.config.method == "memory":
            self.memory_bank.load(self.memory_bank_path)
        if self.config.method in {"implicit_ce", *GRPO_METHODS}:
            self.engine.load_state(
                self.output_dir,
                implicit_config=self.config.implicit,
                grpo_config=self.config.grpo,
            )

    def _load_transfer_bootstrap(self) -> None:
        if self.config.method in SKILL_METHODS and self.config.transfer.init_skill_bank_path:
            self.skill_bank.load(Path(self.config.transfer.init_skill_bank_path))
        if self.config.method == "memory" and self.config.transfer.init_memory_bank_path:
            self.memory_bank.load(Path(self.config.transfer.init_memory_bank_path))

    def _uses_frozen_transfer_bank(self) -> bool:
        return bool(
            self.config.transfer.freeze_loaded_bank
            and self.config.transfer.init_skill_bank_path
        )

    def _existing_bank_action_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {
            "add": 0,
            "merge": 0,
            "discard": 0,
            "memory_add": 0,
            "memory_skip": 0,
            "implicit_update": 0,
            "grpo_update": 0,
            "pseudo_label_update": 0,
            "grpo_skip_low_confidence": 0,
            "grpo_skip_zero_advantage": 0,
            "grpo_skip_budget": 0,
            "skill_skip_low_confidence": 0,
            "frozen_transfer_bank": 0,
            "trace_none": 0,
        }
        for record in self.existing_trace_records:
            action = record.get("bank_action")
            if action is not None:
                counts[action] = counts.get(action, 0) + 1
        return counts

    def _grpo_update_budget_allows(
        self,
        stream_position: int,
        stream_size: int,
        completed_updates: int,
    ) -> bool:
        budget = self.config.model_router.grpo_update_budget
        if not self._uses_model_router() or budget is None:
            return True
        scheduled_limit = min(
            budget,
            int(math.ceil(max(stream_position, 0) * budget / max(stream_size, 1))),
        )
        return completed_updates < scheduled_limit

    def _question_type(self, sample: Any, profile: Any) -> str:
        return (
            str(profile.question_type or "")
            or str(sample.question_type or "")
            or str((sample.metadata or {}).get("answer_type") or "")
        ).strip().lower()

    def _difficulty_proxy(self, sample: Any) -> str:
        return str((sample.metadata or {}).get("difficulty_proxy") or "").strip().lower()

    def _uses_model_router(self) -> bool:
        return bool(
            self.config.method == STRICT_VISUAL_ROUTER_METHOD
            and self.config.model_router.enabled
        )

    def _uses_trace(self) -> bool:
        return self.config.method == TRACE_METHOD

    def _load_model_router_skill(self) -> None:
        if not self._uses_model_router():
            return
        configured_path = Path(str(self.config.model_router.skill_path))
        skill_path = configured_path if configured_path.is_absolute() else self.project_root / configured_path
        if not skill_path.is_file():
            raise FileNotFoundError(f"Model router skill not found: {skill_path}")
        skill_bytes = skill_path.read_bytes()
        skill_text = skill_bytes.decode("utf-8")
        payload = yaml.safe_load(skill_text)
        if not isinstance(payload, dict):
            raise ValueError(f"Model router skill must be a YAML mapping: {skill_path}")
        skill_routes = payload.get("routes") or {}
        if not isinstance(skill_routes, dict):
            raise ValueError(f"Model router skill routes must be a mapping: {skill_path}")
        configured_routes = set(self.config.model_router.allowed_routes)
        skill_route_names = set(skill_routes)
        if skill_route_names != configured_routes:
            raise ValueError(
                "Model router skill routes must exactly match model_router.allowed_routes: "
                f"skill={sorted(skill_route_names)}, config={sorted(configured_routes)}"
            )
        if payload.get("scope") != "our_only":
            raise ValueError(f"Model router skill scope must be 'our_only': {skill_path}")
        decision_rules = payload.get("decision_rules") or {}
        required_rule_names = {"open", "closed_pre_retrieval", "closed_post_retrieval"}
        if not isinstance(decision_rules, dict) or set(decision_rules) != required_rule_names:
            raise ValueError(
                "Model router skill must define exactly the required two-stage decision rules: "
                f"{sorted(required_rule_names)}"
            )
        skill_id = str(payload.get("skill_id") or "").strip()
        skill_version = str(payload.get("version") or "").strip()
        decision_table = payload.get("decision_table") or []
        legacy_v3 = skill_id == "our-model-router-v3" and skill_version == "3.0.0"
        if not isinstance(decision_table, list) or (not decision_table and not legacy_v3):
            raise ValueError(f"Model router skill must define a non-empty decision_table: {skill_path}")
        rule_ids: Set[str] = set()
        supported_operators = {"eq", "in", "gte_ref", "required_true_ref"}
        for position, row in enumerate(decision_table, start=1):
            if not isinstance(row, dict):
                raise ValueError(f"Model router decision_table row {position} must be a mapping")
            rule_id = str(row.get("rule_id") or "").strip()
            route = str(row.get("route") or "").strip()
            conditions = row.get("match") or []
            if not rule_id or rule_id in rule_ids:
                raise ValueError(f"Model router decision_table has an empty or duplicate rule_id: {rule_id!r}")
            if route not in configured_routes:
                raise ValueError(f"Model router rule {rule_id!r} selects unsupported route {route!r}")
            if not isinstance(conditions, list) or not conditions:
                raise ValueError(f"Model router rule {rule_id!r} must define a non-empty match list")
            for condition in conditions:
                if not isinstance(condition, dict) or not str(condition.get("field") or "").strip():
                    raise ValueError(f"Model router rule {rule_id!r} has an invalid match condition")
                operator = str(condition.get("operator") or "").strip()
                if operator not in supported_operators:
                    raise ValueError(
                        f"Model router rule {rule_id!r} uses unsupported operator {operator!r}"
                    )
                if operator == "in" and not isinstance(condition.get("values"), list):
                    raise ValueError(f"Model router rule {rule_id!r} operator 'in' requires values")
                if operator in {"gte_ref", "required_true_ref"} and not condition.get("ref"):
                    raise ValueError(f"Model router rule {rule_id!r} operator {operator!r} requires ref")
            rule_ids.add(rule_id)
        self.model_router_skill_path = skill_path.resolve()
        self.model_router_skill_text = skill_text.strip()
        self.model_router_skill_sha256 = hashlib.sha256(skill_bytes).hexdigest()
        self.model_router_skill_id = skill_id or None
        self.model_router_skill_version = skill_version or None
        self.model_router_decision_table = decision_table

    def _validate_model_router_resume_records(self) -> None:
        if not self._uses_model_router() or not self.existing_trace_records:
            return
        for index, record in enumerate(self.existing_trace_records, start=1):
            best_metadata = ((record.get("best_candidate") or {}).get("metadata") or {})
            decision = best_metadata.get("router_decision") or {}
            if not isinstance(decision, dict) or decision.get("source") != "model":
                raise ValueError(
                    "Cannot resume a model-router run from legacy traces without model router decisions "
                    f"(record {index}). Start a fresh log version."
                )
            decisions = best_metadata.get("router_decisions") or []
            expected_stages = ["pre_retrieval", "post_retrieval"]
            if (
                not isinstance(decisions, list)
                or len(decisions) != 2
                or [item.get("stage") for item in decisions if isinstance(item, dict)] != expected_stages
                or [item.get("model_call_index") for item in decisions if isinstance(item, dict)] != [1, 2]
            ):
                raise ValueError(
                    "Cannot resume because model-router traces do not contain the required two-stage "
                    f"decision sequence (record {index}). Start a fresh log version."
                )
            if decision.get("router_skill_sha256") != self.model_router_skill_sha256:
                raise ValueError(
                    "Cannot resume because the routing skill differs from the skill recorded in "
                    f"trace record {index}. Start a fresh log version for the changed router skill."
                )
            if decision.get("allowed_routes") != list(self.config.model_router.allowed_routes):
                raise ValueError(
                    "Cannot resume because model_router.allowed_routes differs from the routes recorded in "
                    f"trace record {index}. Start a fresh log version for the changed router protocol."
                )
            if decision.get("fallback_route") != self.config.model_router.fallback_route:
                raise ValueError(
                    "Cannot resume because model_router.fallback_route differs from the route recorded in "
                    f"trace record {index}. Start a fresh log version for the changed router protocol."
                )
            for call in decisions:
                if call.get("router_skill_sha256") != self.model_router_skill_sha256:
                    raise ValueError(
                        "Cannot resume because one routing call used a different routing skill in "
                        f"trace record {index}. Start a fresh log version."
                    )

    def _router_policy_label(self) -> str:
        if self._uses_model_router():
            return "model_executes_skill_defined_two_stage_routing"
        return ROUTER_POLICY_LABELS.get(self.config.method, self.config.method)

    def _dataset_router_labels(self, sample: Any) -> tuple[str, str]:
        difficulty = self._difficulty_proxy(sample)
        openness = str(sample.question_type or "").strip().lower()
        if self.config.model_router.require_labels:
            if difficulty not in {"easy", "hard"}:
                raise ValueError(
                    f"Sample {sample.sample_id} requires difficulty_proxy=easy|hard for model routing, got {difficulty!r}"
                )
            if openness not in {"open", "closed"}:
                raise ValueError(
                    f"Sample {sample.sample_id} requires question_type=open|closed for model routing, got {openness!r}"
                )
        return difficulty or "unknown", openness or "unknown"

    def _model_router_inputs(
        self,
        sample: Any,
        profile: Any,
        stage: str,
        retrieval_confidence: Dict[str, Any] | None,
    ) -> Dict[str, Any]:
        difficulty, openness = self._dataset_router_labels(sample)
        retrieval = retrieval_confidence or {}
        retrieval_available = stage == "post_retrieval"
        return {
            "stage": stage,
            "difficulty_label": difficulty,
            "openness_label": openness,
            "content_type": self._raw_content_type(sample, profile) or "unknown",
            "retrieval": {
                "available": retrieval_available,
                "top_score": float(retrieval.get("top_score", 0.0)) if retrieval_available else None,
                "top_content_match": (
                    bool(retrieval.get("top_content_match", False)) if retrieval_available else None
                ),
                "top_family_support_count": (
                    int(retrieval.get("top_family_support_count", 0)) if retrieval_available else None
                ),
                "top_family_average_exact_match": (
                    float(retrieval.get("top_family_average_exact_match", 0.0))
                    if retrieval_available
                    else None
                ),
            },
            "thresholds": {
                "require_content_match": bool(
                    self.config.skill_coupling.require_content_match_for_guidance
                ),
                "strict_dual_min_retrieval_score": float(
                    self.config.skill_coupling.strict_dual_min_retrieval_score
                ),
                "strict_dual_min_family_support": int(
                    self.config.skill_coupling.strict_dual_min_family_support
                ),
                "strict_dual_min_family_exact_match": float(
                    self.config.skill_coupling.strict_dual_min_family_exact_match
                ),
            },
            "allowed_routes": list(self.config.model_router.allowed_routes),
        }

    @staticmethod
    def _router_input_value(inputs: Dict[str, Any], path: str) -> Any:
        value: Any = inputs
        for component in path.split("."):
            if not isinstance(value, dict) or component not in value:
                return None
            value = value[component]
        return value

    def _router_condition_matches(self, inputs: Dict[str, Any], condition: Dict[str, Any]) -> bool:
        field_value = self._router_input_value(inputs, str(condition["field"]))
        operator = str(condition["operator"])
        if operator == "eq":
            return field_value == condition.get("value")
        if operator == "in":
            return field_value in condition.get("values", [])
        reference_value = self._router_input_value(inputs, str(condition.get("ref") or ""))
        if operator == "gte_ref":
            try:
                return float(field_value) >= float(reference_value)
            except (TypeError, ValueError):
                return False
        if operator == "required_true_ref":
            return not bool(reference_value) or field_value is True
        raise ValueError(f"Unsupported model router decision-table operator: {operator}")

    def _expected_model_router_rule(self, inputs: Dict[str, Any]) -> Dict[str, str]:
        for row in self.model_router_decision_table:
            conditions = row.get("match") or []
            if all(self._router_condition_matches(inputs, condition) for condition in conditions):
                return {
                    "rule_id": str(row["rule_id"]),
                    "route": str(row["route"]),
                }
        raise ValueError(f"No model-router decision-table row matched inputs: {inputs}")

    def _model_router_prompt(
        self,
        sample: Any,
        profile: Any,
        stage: str,
        retrieval_confidence: Dict[str, Any] | None = None,
    ) -> tuple[str, Dict[str, Any]]:
        routing_inputs = self._model_router_inputs(sample, profile, stage, retrieval_confidence)
        encoded_inputs = yaml.safe_dump(
            routing_inputs,
            allow_unicode=True,
            sort_keys=False,
        ).strip()
        output_instruction = (
            "Return exactly one JSON object with keys rule_id, route, reason, and confidence. "
            if self.model_router_decision_table
            else "Return exactly one JSON object with keys route, reason, and confidence. "
        )
        prompt = (
            "Execute the configured Our routing decision skill literally.\n"
            "Use only the supplied routing inputs.\n\n"
            f"ROUTING SKILL:\n{self.model_router_skill_text}\n\n"
            f"ROUTING INPUTS:\n{encoded_inputs}\n\n"
            f"{output_instruction}"
            "Do not use Markdown and do not provide a VQA answer."
        )
        return prompt, routing_inputs

    @staticmethod
    def _model_router_retry_prompt(
        original_prompt: str,
        raw_output: str,
        expected_rule: Dict[str, str],
        violation_reason: str,
    ) -> str:
        return (
            f"{original_prompt}\n\n"
            "POLICY AUDIT:\n"
            f"The previous output was inconsistent: {violation_reason}.\n"
            f"The first matching decision-table row is {expected_rule['rule_id']!r}. "
            "Re-read that row and return its exact rule_id and route.\n"
            f"PREVIOUS OUTPUT:\n{raw_output}\n\n"
            "Return only the corrected JSON object."
        )

    def _parse_model_router_response(self, raw_output: str) -> Dict[str, Any]:
        raw_output_text = str(raw_output or "")
        normalized = raw_output_text.strip()
        if normalized.startswith("```"):
            lines = normalized.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            normalized = "\n".join(lines).strip()
        start = normalized.find("{")
        payload: Dict[str, Any] = {}
        parse_error: str | None = None
        if start >= 0:
            try:
                decoded, _end = json.JSONDecoder().raw_decode(normalized[start:])
                if isinstance(decoded, dict):
                    payload = decoded
                else:
                    parse_error = "router output JSON is not an object"
            except json.JSONDecodeError as exc:
                parse_error = f"invalid router JSON: {exc.msg}"
        else:
            parse_error = "router output does not contain a JSON object"

        rule_id = str(payload.get("rule_id") or "").strip()
        route = str(payload.get("route") or "").strip().lower().replace("-", "_").replace(" ", "_")
        allowed_routes = set(self.config.model_router.allowed_routes)
        fallback_used = route not in allowed_routes
        if fallback_used:
            route = self.config.model_router.fallback_route
            if parse_error is None:
                parse_error = "router selected a route outside allowed_routes"
        try:
            confidence = float(payload.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        if not math.isfinite(confidence):
            confidence = 0.0
        confidence = min(max(confidence, 0.0), 1.0)
        return {
            "rule_id": rule_id,
            "route": route,
            "reason": str(payload.get("reason") or "").strip(),
            "confidence": confidence,
            "raw_output": raw_output_text,
            "fallback_used": fallback_used,
            "parse_error": parse_error,
        }

    def _audit_model_router_decision(
        self,
        decision: Dict[str, Any],
        routing_inputs: Dict[str, Any],
    ) -> Dict[str, Any]:
        expected = self._expected_model_router_rule(routing_inputs)
        violations: List[str] = []
        if decision.get("parse_error"):
            violations.append(str(decision["parse_error"]))
        if decision.get("rule_id") != expected["rule_id"]:
            violations.append(
                f"rule_id={decision.get('rule_id')!r} expected={expected['rule_id']!r}"
            )
        if decision.get("route") != expected["route"]:
            violations.append(
                f"route={decision.get('route')!r} expected={expected['route']!r}"
            )
        return {
            "policy_compliant": not violations,
            "policy_violation_reason": "; ".join(violations) if violations else None,
            "expected_rule_id": expected["rule_id"],
            "expected_route": expected["route"],
        }

    def _model_route_method(
        self,
        sample: Any,
        profile: Any,
        stage: str,
        model_call_index: int,
        retrieval_confidence: Dict[str, Any] | None = None,
    ) -> tuple[str, Dict[str, Any]]:
        prompt, routing_inputs = self._model_router_prompt(
            sample,
            profile,
            stage,
            retrieval_confidence,
        )
        route_started = time.perf_counter()
        attempts: List[Dict[str, Any]] = []
        policy_audited = bool(self.model_router_decision_table)
        expected_rule: Dict[str, Any] = {"rule_id": None, "route": None}
        if policy_audited:
            expected_rule = self._expected_model_router_rule(routing_inputs)
            attempt_prompt = prompt
            for attempt_index in range(self.config.model_router.policy_retry_attempts + 1):
                raw_output = self.engine.generate_router_decision(
                    attempt_prompt,
                    max_new_tokens=self.config.model_router.max_new_tokens,
                    temperature=self.config.model_router.temperature,
                    top_p=self.config.model_router.top_p,
                )
                parsed = self._parse_model_router_response(raw_output)
                audit = self._audit_model_router_decision(parsed, routing_inputs)
                parsed.update(audit)
                parsed["attempt_index"] = attempt_index + 1
                attempts.append(parsed)
                if audit["policy_compliant"]:
                    break
                attempt_prompt = self._model_router_retry_prompt(
                    prompt,
                    raw_output,
                    expected_rule,
                    str(audit["policy_violation_reason"]),
                )
        else:
            raw_output = self.engine.generate_router_decision(
                prompt,
                max_new_tokens=self.config.model_router.max_new_tokens,
                temperature=self.config.model_router.temperature,
                top_p=self.config.model_router.top_p,
            )
            parsed = self._parse_model_router_response(raw_output)
            parsed.update(
                {
                    "policy_compliant": None,
                    "policy_violation_reason": None,
                    "expected_rule_id": None,
                    "expected_route": None,
                    "attempt_index": 1,
                }
            )
            attempts.append(parsed)

        decision = dict(attempts[-1])
        initial_violation = policy_audited and not bool(attempts[0]["policy_compliant"])
        policy_compliant = bool(decision["policy_compliant"]) if policy_audited else None
        if policy_audited and not policy_compliant:
            decision["route"] = self.config.model_router.fallback_route
            decision["fallback_used"] = True
            unresolved_error = "model router remained inconsistent after policy retry"
            decision["parse_error"] = "; ".join(
                part for part in (str(decision.get("parse_error") or ""), unresolved_error) if part
            )
        decision.update(
            {
                "source": "model",
                "difficulty_label": routing_inputs["difficulty_label"],
                "openness_label": routing_inputs["openness_label"],
                "content_type": routing_inputs["content_type"],
                "routing_inputs": routing_inputs,
                "allowed_routes": list(self.config.model_router.allowed_routes),
                "fallback_route": self.config.model_router.fallback_route,
                "router_skill_path": str(self.model_router_skill_path),
                "router_skill_sha256": self.model_router_skill_sha256,
                "router_skill_id": self.model_router_skill_id,
                "router_skill_version": self.model_router_skill_version,
                "stage": stage,
                "model_call_index": model_call_index,
                "used_task_question": False,
                "used_task_image": False,
                "used_reference_answer": False,
                "used_policy_adapter": False,
                "attempts": attempts,
                "attempt_count": len(attempts),
                "policy_audited": policy_audited,
                "initial_policy_violation": initial_violation,
                "initial_policy_violation_reason": attempts[0].get("policy_violation_reason"),
                "policy_retry_count": max(len(attempts) - 1, 0),
                "policy_retry_recovered": bool(initial_violation and policy_compliant),
                "policy_compliant": policy_compliant,
                "expected_rule_id": expected_rule["rule_id"],
                "expected_route": expected_rule["route"],
                "latency_seconds": time.perf_counter() - route_started,
            }
        )
        return str(decision["route"]), decision

    def _select_route_before_execution(self, sample: Any, profile: Any) -> tuple[str, Dict[str, Any]]:
        if self._uses_model_router():
            return self._model_route_method(
                sample,
                profile,
                stage="pre_retrieval",
                model_call_index=1,
            )
        return self._route_method(sample, profile), {}

    def _route_after_retrieval(
        self,
        sample: Any,
        profile: Any,
        selected_route: str,
        retrieval_confidence: Dict[str, Any],
    ) -> tuple[str, Dict[str, Any]]:
        if self._uses_model_router():
            return self._model_route_method(
                sample,
                profile,
                stage="post_retrieval",
                model_call_index=2,
                retrieval_confidence=retrieval_confidence,
            )
        return self._route_method(sample, profile, retrieval_confidence=retrieval_confidence), {}

    def _model_router_summary(self, records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        route_counts: Dict[str, int] = {}
        label_pair_counts: Dict[str, int] = {}
        label_route_counts: Dict[str, Dict[str, int]] = {}
        stage_route_counts: Dict[str, Dict[str, int]] = {}
        confidence_sum = 0.0
        latency_sum = 0.0
        decision_count = 0
        model_call_count = 0
        fallback_count = 0
        parse_error_count = 0
        policy_audit_decision_count = 0
        policy_violation_count = 0
        unresolved_policy_violation_count = 0
        policy_retry_count = 0
        policy_retry_recovered_count = 0
        rule_id_counts: Dict[str, int] = {}

        for record in records:
            metadata = (record.get("best_candidate") or {}).get("metadata") or {}
            decision = metadata.get("router_decision") or {}
            if not isinstance(decision, dict) or decision.get("source") != "model":
                continue
            decision_count += 1
            route = str(decision.get("route") or "unknown")
            route_counts[route] = route_counts.get(route, 0) + 1
            label_pair = f"{decision.get('difficulty_label', 'unknown')}|{decision.get('openness_label', 'unknown')}"
            label_pair_counts[label_pair] = label_pair_counts.get(label_pair, 0) + 1
            label_routes = label_route_counts.setdefault(label_pair, {})
            label_routes[route] = label_routes.get(route, 0) + 1
            confidence_sum += float(decision.get("confidence", 0.0) or 0.0)
            recorded_calls = metadata.get("router_decisions") or [decision]
            valid_calls = [
                call
                for call in recorded_calls
                if isinstance(call, dict) and call.get("source") == "model"
            ]
            for call in valid_calls:
                call_route = str(call.get("route") or "unknown")
                rule_id = str(call.get("rule_id") or "unknown")
                rule_id_counts[rule_id] = rule_id_counts.get(rule_id, 0) + 1
                stage = str(call.get("stage") or "unknown")
                stage_routes = stage_route_counts.setdefault(stage, {})
                stage_routes[call_route] = stage_routes.get(call_route, 0) + 1
                latency_sum += float(call.get("latency_seconds", 0.0) or 0.0)
                attempts = call.get("attempts") or [call]
                valid_attempts = [attempt for attempt in attempts if isinstance(attempt, dict)]
                model_call_count += max(len(valid_attempts), 1)
                attempt_fallback_count = sum(
                    int(bool(attempt.get("fallback_used", False))) for attempt in valid_attempts
                )
                fallback_count += attempt_fallback_count
                if call.get("fallback_used", False) and attempt_fallback_count == 0:
                    fallback_count += 1
                parse_error_count += sum(int(bool(attempt.get("parse_error"))) for attempt in valid_attempts)
                if call.get("policy_audited", False):
                    policy_audit_decision_count += 1
                    policy_violation_count += int(bool(call.get("initial_policy_violation", False)))
                    unresolved_policy_violation_count += int(not bool(call.get("policy_compliant", False)))
                    policy_retry_count += int(call.get("policy_retry_count", 0) or 0)
                    policy_retry_recovered_count += int(bool(call.get("policy_retry_recovered", False)))

        return {
            "enabled": self._uses_model_router(),
            "decision_count": decision_count,
            "model_call_count": model_call_count,
            "model_calls_per_sample": (
                float(model_call_count / decision_count) if decision_count else 0.0
            ),
            "trace_record_count": len(records),
            "fallback_count": fallback_count,
            "fallback_rate": float(fallback_count / model_call_count) if model_call_count else 0.0,
            "parse_error_count": parse_error_count,
            "parse_error_rate": float(parse_error_count / model_call_count) if model_call_count else 0.0,
            "policy_audit_decision_count": policy_audit_decision_count,
            "policy_violation_count": policy_violation_count,
            "policy_violation_rate": (
                float(policy_violation_count / policy_audit_decision_count)
                if policy_audit_decision_count
                else 0.0
            ),
            "unresolved_policy_violation_count": unresolved_policy_violation_count,
            "unresolved_policy_violation_rate": (
                float(unresolved_policy_violation_count / policy_audit_decision_count)
                if policy_audit_decision_count
                else 0.0
            ),
            "policy_retry_count": policy_retry_count,
            "policy_retry_recovered_count": policy_retry_recovered_count,
            "policy_retry_recovery_rate": (
                float(policy_retry_recovered_count / policy_violation_count)
                if policy_violation_count
                else 0.0
            ),
            "mean_confidence": float(confidence_sum / decision_count) if decision_count else 0.0,
            "total_latency_seconds": float(latency_sum),
            "mean_latency_seconds": float(latency_sum / model_call_count) if model_call_count else 0.0,
            "route_counts": dict(sorted(route_counts.items())),
            "label_pair_counts": dict(sorted(label_pair_counts.items())),
            "label_route_counts": {
                label_pair: dict(sorted(counts.items()))
                for label_pair, counts in sorted(label_route_counts.items())
            },
            "stage_route_counts": {
                stage: dict(sorted(counts.items()))
                for stage, counts in sorted(stage_route_counts.items())
            },
            "rule_id_counts": dict(sorted(rule_id_counts.items())),
            "skill_path": str(self.model_router_skill_path) if self.model_router_skill_path else None,
            "skill_sha256": self.model_router_skill_sha256,
            "skill_id": self.model_router_skill_id,
            "skill_version": self.model_router_skill_version,
        }

    def _raw_content_type(self, sample: Any, profile: Any | None = None) -> str:
        raw_value = (sample.metadata or {}).get("content_type") or getattr(profile, "content_type_hint", None) or ""
        return str(raw_value).strip().lower().replace("_", " ").replace("-", " ")

    def _open_visual_route_method(self, sample: Any, profile: Any) -> str:
        content_type = self._raw_content_type(sample, profile)
        if content_type in {"modality", "size", "quantity"}:
            return "skill"
        if content_type == "color":
            return "base_sc4"
        return "grpo"

    def _strict_dual_family_reliable(self, retrieval_confidence: Dict[str, Any] | None) -> bool:
        confidence = retrieval_confidence or {}
        return bool(confidence.get("strict_dual_family_reliable", False))

    def _strict_dual_retrieval_eligible(self, retrieval_confidence: Dict[str, Any] | None) -> bool:
        confidence = retrieval_confidence or {}
        return bool(confidence.get("strict_dual_retrieval_eligible", False))

    def _strict_dual_route_eligible(self, retrieval_confidence: Dict[str, Any] | None) -> bool:
        return self._strict_dual_retrieval_eligible(retrieval_confidence) and self._strict_dual_family_reliable(
            retrieval_confidence
        )

    def _route_method(
        self,
        sample: Any,
        profile: Any,
        retrieval_confidence: Dict[str, Any] | None = None,
    ) -> str:
        if self.config.method not in {ROUTER_METHOD, GATED_ROUTER_METHOD, STRICT_VISUAL_ROUTER_METHOD}:
            return self.config.method
        question_type = self._question_type(sample, profile)
        if question_type != "closed":
            if self.config.method == STRICT_VISUAL_ROUTER_METHOD:
                return self._open_visual_route_method(sample, profile)
            return "base_sc4"
        if self.config.method == ROUTER_METHOD:
            return "skill"

        difficulty = self._difficulty_proxy(sample)
        if self.config.method == STRICT_VISUAL_ROUTER_METHOD:
            if difficulty == "hard" and self._strict_dual_route_eligible(retrieval_confidence):
                return "dual"
            return "skill"

        high_confidence_retrieval = bool((retrieval_confidence or {}).get("eligible_for_guidance", False))
        if difficulty == "hard" and high_confidence_retrieval:
            return "dual"
        return "skill"

    def _trace_guided_rollout_count(self, num_candidates: int, retrieved_skills: Sequence[Any]) -> int:
        if not retrieved_skills:
            return 0
        guided = int(round(num_candidates * self.config.skill_coupling.guided_rollout_ratio))
        return max(1, min(num_candidates, guided))

    def _leave_one_out_rewards(
        self,
        candidates: Sequence[CandidateTrace],
        profile: Any,
        retrieved_skills: Sequence[Any],
        retrieval_confidence: Dict[str, Any],
    ) -> List[Dict[str, float]]:
        breakdowns: List[Dict[str, float]] = []
        for index, candidate in enumerate(candidates):
            other_answers = [
                other.answer for position, other in enumerate(candidates) if position != index
            ]
            if other_answers:
                target = select_pseudo_label_with_confidence(
                    other_answers,
                    profile,
                    self.config.pseudo_label,
                    encoder=self.semantic_encoder,
                ).label
            else:
                target = candidate.answer
            breakdowns.append(
                self._compute_rewards(
                    [candidate],
                    target,
                    profile,
                    retrieved_skills,
                    retrieval_confidence,
                    method="dual",
                )[0]
            )
        return breakdowns

    def _trace_routing_signals(
        self,
        candidates: Sequence[CandidateTrace],
        best_candidate: CandidateTrace,
        pseudo_result: PseudoLabelResult,
        retrieval_confidence: Dict[str, Any],
    ) -> Dict[str, float]:
        advantage_spread = max((abs(candidate.advantage) for candidate in candidates), default=0.0)
        symbolic_utility = float(
            best_candidate.advantage >= self.config.skill_coupling.skill_extraction_min_advantage
            and best_candidate.selection_score >= self.config.skill_coupling.skill_extraction_min_score
        )
        parametric_utility = float(
            advantage_spread > self.config.grpo.advantage_eps
            or float(pseudo_result.high_confidence) >= self.config.trace.pseudo_label_trust_threshold
        )
        # A frozen channel is copied unchanged, so it must never withhold a route.
        if self._uses_frozen_transfer_bank():
            symbolic_utility = 1.0
        if not self.config.grpo.enable_lora_adaptation:
            parametric_utility = 1.0
        return {
            "trust": float(pseudo_result.high_confidence),
            "advantage_spread": float(advantage_spread),
            "selected_advantage": float(best_candidate.advantage),
            "selected_score": float(best_candidate.selection_score),
            "symbolic_utility": symbolic_utility,
            "parametric_utility": parametric_utility,
            "compatibility": float(self._strict_dual_route_eligible(retrieval_confidence)),
        }

    def _trace_route(self, signals: Dict[str, float]) -> tuple[str, str]:
        if signals["trust"] < self.config.trace.admissibility_threshold:
            return "none", "inadmissible_feedback"
        if (
            signals["symbolic_utility"] >= 1.0
            and signals["parametric_utility"] >= 1.0
            and signals["compatibility"] >= 1.0
        ):
            return "dual", "both_channels_useful_and_compatible"
        if signals["symbolic_utility"] >= 1.0:
            return "skill", "symbolic_utility_only"
        if signals["parametric_utility"] >= 1.0:
            return "grpo", "parametric_utility_only"
        return "none", "no_channel_utility"

    def _trace_routing_summary(self, records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        channel_counts: Dict[str, int] = {}
        reason_counts: Dict[str, int] = {}
        signal_sums: Dict[str, float] = {}
        objective_counts = {"grpo": 0, "pseudo_label": 0}
        decision_count = 0
        for record in records:
            metadata = (record.get("best_candidate") or {}).get("metadata") or {}
            routing = metadata.get("trace_routing") or {}
            if not routing:
                continue
            decision_count += 1
            channel = str(routing.get("channel") or "unknown")
            channel_counts[channel] = channel_counts.get(channel, 0) + 1
            reason = str(routing.get("reason") or "unknown")
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
            for name, value in (routing.get("signals") or {}).items():
                signal_sums[name] = signal_sums.get(name, 0.0) + float(value)
            action = record.get("bank_action")
            if action == "grpo_update":
                objective_counts["grpo"] += 1
            elif action == "pseudo_label_update":
                objective_counts["pseudo_label"] += 1
        return {
            "enabled": self._uses_trace(),
            "decision_count": decision_count,
            "channel_counts": dict(sorted(channel_counts.items())),
            "reason_counts": dict(sorted(reason_counts.items())),
            "mean_signals": (
                {name: total / decision_count for name, total in sorted(signal_sums.items())}
                if decision_count
                else {}
            ),
            "parametric_objective_counts": objective_counts,
        }

    def _retrieve_context(self, sample: Any, profile: Any, method: str | None = None) -> tuple[str, List[str], List[Any]]:
        method = method or self.config.method
        injected_context = ""
        retrieved_ids: List[str] = []
        retrieved_skills: List[Any] = []

        if method == "memory":
            memories = self.memory_bank.retrieve(
                sample.question,
                self.config.retrieval.top_k,
                self.config.retrieval.lexical_weight,
                self.config.retrieval.dense_weight,
                self.config.retrieval.score_threshold,
            )
            injected_context = "\n\n".join(memory.as_document() for memory in memories)
            retrieved_ids = [memory.memory_id for memory in memories]
        elif method in SKILL_METHODS:
            retrieved_skills = self.skill_bank.retrieve(
                sample.question,
                profile,
                self.config.retrieval,
                semantic_encoder=self.semantic_encoder,
            )
            injected_context = self.skill_bank.render_context(retrieved_skills)
            retrieved_ids = [skill.skill_id for skill in retrieved_skills]
            if not self._uses_frozen_transfer_bank():
                for skill in retrieved_skills:
                    skill.source_stats.reuse_count += 1
        return injected_context, retrieved_ids, retrieved_skills

    def _skill_content_matches_profile(self, skill: Any, profile: Any) -> bool:
        family_content = _family_content_value(skill)
        if not family_content:
            return False
        return family_content in _expected_content_types(profile)

    def _retrieval_confidence(self, retrieved_skills: Sequence[Any], profile: Any) -> Dict[str, Any]:
        if not retrieved_skills:
            return {
                "top_score": 0.0,
                "top_skill_id": None,
                "top_family_key": None,
                "top_family_support_count": 0,
                "top_family_average_exact_match": 0.0,
                "top_family_confidence": 0.0,
                "top_content_match": False,
                "topk_content_match": False,
                "eligible_for_guidance": False,
                "eligible_for_reward": False,
                "strict_dual_retrieval_eligible": False,
                "strict_dual_family_reliable": False,
                "strict_dual_eligible": False,
            }
        top_skill = retrieved_skills[0]
        top_score = float(getattr(top_skill, "_retrieval_score", 0.0))
        top_content_match = self._skill_content_matches_profile(top_skill, profile)
        topk_content_match = any(self._skill_content_matches_profile(skill, profile) for skill in retrieved_skills)
        content_ok = (not self.config.skill_coupling.require_content_match_for_guidance) or top_content_match
        top_stats = getattr(top_skill, "source_stats", None)
        support_count = int(getattr(top_stats, "support_count", 0) or 0)
        average_exact_match = float(getattr(top_stats, "average_exact_match", 0.0) or 0.0)
        family_confidence = float(getattr(top_skill, "confidence", 0.0) or 0.0)
        strict_retrieval_eligible = bool(
            content_ok and top_score >= self.config.skill_coupling.strict_dual_min_retrieval_score
        )
        strict_family_reliable = bool(
            support_count >= self.config.skill_coupling.strict_dual_min_family_support
            and average_exact_match >= self.config.skill_coupling.strict_dual_min_family_exact_match
        )
        return {
            "top_score": top_score,
            "top_skill_id": getattr(top_skill, "skill_id", None),
            "top_family_key": getattr(top_skill, "family_key", None),
            "top_family_support_count": support_count,
            "top_family_average_exact_match": average_exact_match,
            "top_family_confidence": family_confidence,
            "top_content_match": top_content_match,
            "topk_content_match": topk_content_match,
            "eligible_for_guidance": bool(
                content_ok and top_score >= self.config.skill_coupling.min_retrieval_score_for_guidance
            ),
            "eligible_for_reward": bool(
                content_ok and top_score >= self.config.skill_coupling.min_retrieval_score_for_reward
            ),
            "strict_dual_retrieval_eligible": strict_retrieval_eligible,
            "strict_dual_family_reliable": strict_family_reliable,
            "strict_dual_eligible": bool(strict_retrieval_eligible and strict_family_reliable),
        }

    def _skill_reuse_evidence(
        self,
        candidates: Sequence[CandidateTrace],
        best_candidate: CandidateTrace,
        retrieved_skills: Sequence[Any],
        skill_events: Sequence[Dict[str, Any]],
        retrieval_confidence: Dict[str, Any] | None = None,
    ) -> Dict[str, bool]:
        if not retrieved_skills:
            return {
                "guided_hit": False,
                "plain_vs_guided_gain": False,
                "family_match": False,
                "top_content_match": False,
                "topk_content_match": False,
                "eligible_for_guidance": False,
                "eligible_for_reward": False,
                "any_hit": False,
            }

        guided_hit = bool(best_candidate.guided_by_skill)

        best_guided_reward = None
        best_plain_reward = None
        for candidate in candidates:
            if candidate.guided_by_skill:
                best_guided_reward = candidate.selection_score if best_guided_reward is None else max(best_guided_reward, candidate.selection_score)
            else:
                best_plain_reward = candidate.selection_score if best_plain_reward is None else max(best_plain_reward, candidate.selection_score)
        plain_vs_guided_gain = bool(
            best_guided_reward is not None
            and best_plain_reward is not None
            and best_guided_reward > best_plain_reward
        )

        retrieved_families = {skill.family_key for skill in retrieved_skills if skill.family_key}
        event_skill_ids = {event.get("skill_id") for event in skill_events if event.get("skill_id")}
        family_match = False
        if event_skill_ids and retrieved_families:
            for skill in self.skill_bank.skills:
                if skill.skill_id in event_skill_ids and skill.family_key in retrieved_families:
                    family_match = True
                    break

        confidence = retrieval_confidence or {}
        top_content_match = bool(confidence.get("top_content_match", False))
        topk_content_match = bool(confidence.get("topk_content_match", False))
        eligible_for_guidance = bool(confidence.get("eligible_for_guidance", False))
        eligible_for_reward = bool(confidence.get("eligible_for_reward", False))
        any_hit = plain_vs_guided_gain or family_match or topk_content_match
        return {
            "guided_hit": guided_hit,
            "plain_vs_guided_gain": plain_vs_guided_gain,
            "family_match": family_match,
            "top_content_match": top_content_match,
            "topk_content_match": topk_content_match,
            "eligible_for_guidance": eligible_for_guidance,
            "eligible_for_reward": eligible_for_reward,
            "any_hit": any_hit,
        }

    def _guided_rollout_count(
        self,
        total_candidates: int,
        retrieved_skills: Sequence[Any],
        retrieval_confidence: Dict[str, Any],
        method: str | None = None,
    ) -> int:
        method = method or self.config.method
        if not retrieved_skills or not retrieval_confidence.get("eligible_for_guidance"):
            return 0
        if method in {"skill", "dual_uncoupled"}:
            return total_candidates
        if method != "dual":
            return 0
        guided = int(round(total_candidates * self.config.skill_coupling.guided_rollout_ratio))
        return max(1, min(total_candidates, guided))

    def _select_pseudo_label(self, answers: List[str]) -> tuple[int, str, List[float]]:
        if self.config.method in SEMANTIC_SELECTION_METHODS:
            return select_pseudo_label_with_encoder(answers, self.semantic_encoder)
        return select_pseudo_label(answers)

    def _select_pseudo_label_result(self, candidates: Sequence[CandidateTrace], profile: Any) -> PseudoLabelResult:
        return select_pseudo_label_with_confidence(
            [candidate.answer for candidate in candidates],
            profile,
            self.config.pseudo_label,
            encoder=self.semantic_encoder if self.config.method in SEMANTIC_SELECTION_METHODS else None,
        )

    def _maybe_postprocess_visual_open_answer(
        self,
        candidate: CandidateTrace,
        sample: Any,
        profile: Any,
        route_method: str,
    ) -> Dict[str, Any]:
        if self.config.method != STRICT_VISUAL_ROUTER_METHOD:
            return {"applied": False}
        if self._question_type(sample, profile) != "open":
            return {"applied": False}

        raw_content_type = self._raw_content_type(sample, profile)
        if raw_content_type not in {"modality", "size", "color", "quantity"}:
            return {"applied": False, "reason": "non_visual_open_content", "content_type": raw_content_type}

        original_answer = candidate.answer
        canonical_answer_text = canonical_visual_open_answer(original_answer, content_type=raw_content_type)
        if not canonical_answer_text:
            return {
                "applied": False,
                "reason": "no_canonical_mapping",
                "content_type": raw_content_type,
                "route_method": route_method,
            }

        if canonical_answer_text != original_answer:
            candidate.metadata["original_answer_before_visual_open_postprocess"] = original_answer
            candidate.answer = canonical_answer_text

        return {
            "applied": canonical_answer_text != original_answer,
            "content_type": raw_content_type,
            "route_method": route_method,
            "original_answer": original_answer,
            "canonical_answer": canonical_answer_text,
        }

    def _low_confidence_candidate_score(self, candidate: CandidateTrace, profile: Any) -> tuple[float, float, float]:
        return (
            answer_format_score(
                candidate.answer,
                profile.question_type,
                answer_style=profile.answer_style,
                content_type=profile.content_type_hint,
            ),
            conservativeness_score(candidate.answer),
            candidate.logprob,
        )

    def _select_low_confidence_candidate(self, candidates: Sequence[CandidateTrace], profile: Any) -> int:
        if not candidates:
            return 0
        # Closed questions benefit from the skill-guided candidate when pseudo-label votes are split.
        if profile.question_type == "closed":
            guided_indices = [index for index, candidate in enumerate(candidates) if candidate.guided_by_skill]
            if guided_indices:
                return max(
                    guided_indices,
                    key=lambda index: self._low_confidence_candidate_score(candidates[index], profile),
                )
        return max(
            range(len(candidates)),
            key=lambda index: self._low_confidence_candidate_score(candidates[index], profile),
        )

    def _pseudo_label_record(self, result: PseudoLabelResult) -> Dict[str, Any]:
        return {
            "canonical_label": result.canonical_label,
            "confidence": result.confidence,
            "top_count": result.top_count,
            "second_count": result.second_count,
            "margin": result.margin,
            "high_confidence": result.high_confidence,
            "distribution": result.distribution,
        }

    def _compute_rewards(
        self,
        candidates: Sequence[CandidateTrace],
        pseudo_label: str,
        profile: Any,
        retrieved_skills: Sequence[Any],
        retrieval_confidence: Dict[str, Any] | None = None,
        method: str | None = None,
    ) -> List[Dict[str, float]]:
        method = method or self.config.method
        reward_eligible = bool((retrieval_confidence or {}).get("eligible_for_reward", False))
        breakdowns = compute_reward_breakdowns(
            [candidate.answer for candidate in candidates],
            pseudo_label,
            profile.question_type,
            self.config.reward.alpha,
            self.config.reward.beta,
            agreement_weight=self.config.reward.agreement_weight,
            format_weight=self.config.reward.format_weight,
            conservativeness_weight=self.config.reward.conservativeness_weight,
            skills=[],
            adherence_reward_weight=0.0,
            violation_penalty=0.0,
            semantic_encoder=self.semantic_encoder if self.config.method in SEMANTIC_SELECTION_METHODS else None,
            answer_style=profile.answer_style,
            content_type=profile.content_type_hint,
        )
        if method != "dual" or not reward_eligible or not retrieved_skills:
            return breakdowns

        for index, candidate in enumerate(candidates):
            if not candidate.guided_by_skill:
                continue
            breakdowns[index] = compute_reward_breakdowns(
                [candidate.answer],
                pseudo_label,
                profile.question_type,
                self.config.reward.alpha,
                self.config.reward.beta,
                agreement_weight=self.config.reward.agreement_weight,
                format_weight=self.config.reward.format_weight,
                conservativeness_weight=self.config.reward.conservativeness_weight,
                skills=retrieved_skills,
                adherence_reward_weight=self.config.skill_coupling.adherence_reward_weight,
                violation_penalty=self.config.skill_coupling.violation_penalty,
                semantic_encoder=self.semantic_encoder,
                answer_style=profile.answer_style,
                content_type=profile.content_type_hint,
            )[0]
        return breakdowns

    def _prefix_snapshot(self, metric_history: Sequence[Dict[str, float]]) -> Dict[str, float]:
        rows = list(metric_history)
        if not rows:
            return {}
        snapshot = aggregate_metrics(rows)
        snapshot["count"] = float(len(rows))
        return snapshot

    def _running_average(self, metric_history: Sequence[Dict[str, float]]) -> Dict[str, float]:
        return aggregate_metrics(metric_history)

    def _online_curves(self, combined_metrics: Sequence[Dict[str, float]]) -> tuple[Dict[str, float], Dict[str, float]]:
        if not combined_metrics:
            return {}, {}
        metric_keys = sorted({key for row in combined_metrics for key in row})
        running_values: Dict[str, List[float]] = {key: [] for key in metric_keys}
        prefix = []
        for row in combined_metrics:
            prefix.append(row)
            agg = aggregate_metrics(prefix)
            for key in metric_keys:
                running_values[key].append(float(agg.get(key, 0.0)))
        aulc = {
            key: float(sum(values) / len(values)) if values else 0.0
            for key, values in running_values.items()
        }
        running_avg = {
            key: float(values[-1]) if values else 0.0
            for key, values in running_values.items()
        }
        return running_avg, aulc

    def _prefix_window_metrics(self, combined_metrics: Sequence[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
        snapshots: Dict[str, Dict[str, float]] = {}
        for window in self.config.runtime.prefix_metric_windows:
            if window <= 0 or len(combined_metrics) < window:
                continue
            snapshots[str(window)] = aggregate_metrics(combined_metrics[:window])
        return snapshots

    def _subgroup_metrics(self, records: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Dict[str, float]]]:
        grouped: Dict[str, Dict[str, List[Dict[str, float]]]] = {
            "language": {},
            "question_type": {},
            "answer_style": {},
            "content_type": {},
            "difficulty_proxy": {},
        }
        for record in records:
            sample = record.get("sample", {})
            profile = record.get("query_profile", {})
            metadata = sample.get("metadata", {}) or {}
            language = str(metadata.get("q_lang") or "unknown").lower()
            question_type = str(profile.get("question_type") or sample.get("question_type") or "unknown").lower()
            answer_style = str(profile.get("answer_style") or "unknown").lower()
            content_type = str(metadata.get("content_type") or profile.get("content_type_hint") or "unknown").lower()
            difficulty_proxy = str(metadata.get("difficulty_proxy") or "unknown").lower()
            values = {
                "language": language,
                "question_type": question_type,
                "answer_style": answer_style,
                "content_type": content_type,
                "difficulty_proxy": difficulty_proxy,
            }
            for group_name, value in values.items():
                grouped[group_name].setdefault(value, []).append(record["metrics"])

        return {
            group_name: {
                value: {**aggregate_metrics(metrics), "count": float(len(metrics))}
                for value, metrics in sorted(value_map.items())
            }
            for group_name, value_map in grouped.items()
        }

    def run(self) -> Dict[str, float]:
        run_started = time.perf_counter()
        samples = self.dataset_loader.load_split()
        samples = [sample for sample in samples if self._sample_key(sample) not in self.processed_sample_keys]
        results: List[SampleRunResult] = []
        bank_action_counts: Dict[str, int] = self._existing_bank_action_counts()
        existing_sample_count = len(self.existing_trace_records)
        stream_size = existing_sample_count + len(samples)

        metric_history = [record["metrics"] for record in self.existing_trace_records]
        reward_totals: List[float] = []
        advantage_values: List[float] = []
        kl_values: List[float] = []
        retrieval_stats = {
            "samples_with_retrieval": 0,
            "guided_hits": 0,
            "guided_gain_hits": 0,
            "family_match_hits": 0,
            "top_content_match_hits": 0,
            "topk_content_match_hits": 0,
            "guidance_eligible_hits": 0,
            "reward_eligible_hits": 0,
            "any_hits": 0,
        }
        pseudo_stats = {
            "high_confidence": 0,
            "low_confidence": 0,
            "grpo_skip_low_confidence": 0,
            "skill_skip_low_confidence": 0,
            "confidence_sum": 0.0,
        }
        route_stats: Dict[str, Dict[str, float]] = {}

        # Resume summaries must describe the complete trace set, not only the
        # samples generated by the current process invocation.
        for record in self.existing_trace_records:
            candidates_record = record.get("candidates") or []
            reward_totals.extend(float(candidate.get("selection_score", 0.0)) for candidate in candidates_record)
            advantage_values.extend(float(candidate.get("advantage", 0.0)) for candidate in candidates_record)
            kl_values.extend(float(candidate.get("kl_divergence", 0.0)) for candidate in candidates_record)

            best_candidate_record = record.get("best_candidate") or {}
            best_metadata = best_candidate_record.get("metadata") or {}
            route_method_record = str(best_metadata.get("route_method") or self.config.method)
            route_bucket = route_stats.setdefault(route_method_record, {"count": 0.0, "accuracy_sum": 0.0})
            route_bucket["count"] += 1.0
            route_bucket["accuracy_sum"] += float((record.get("metrics") or {}).get("accuracy", 0.0))

            reuse_evidence = best_metadata.get("skill_reuse_evidence") or {}
            has_retrieval = any(candidate.get("retrieved_ids") for candidate in candidates_record)
            if has_retrieval:
                retrieval_stats["samples_with_retrieval"] += 1
                for evidence_name, counter_name in (
                    ("guided_hit", "guided_hits"),
                    ("plain_vs_guided_gain", "guided_gain_hits"),
                    ("family_match", "family_match_hits"),
                    ("top_content_match", "top_content_match_hits"),
                    ("topk_content_match", "topk_content_match_hits"),
                    ("eligible_for_guidance", "guidance_eligible_hits"),
                    ("eligible_for_reward", "reward_eligible_hits"),
                    ("any_hit", "any_hits"),
                ):
                    if reuse_evidence.get(evidence_name, False):
                        retrieval_stats[counter_name] += 1

            pseudo_record = best_metadata.get("pseudo_label_stats") or {}
            if route_method_record != "base" and pseudo_record:
                pseudo_stats["confidence_sum"] += float(pseudo_record.get("confidence", 0.0))
                if pseudo_record.get("high_confidence", False):
                    pseudo_stats["high_confidence"] += 1
                else:
                    pseudo_stats["low_confidence"] += 1
            if record.get("bank_action") == "grpo_skip_low_confidence":
                pseudo_stats["grpo_skip_low_confidence"] += 1
            if record.get("bank_action") == "skill_skip_low_confidence":
                pseudo_stats["skill_skip_low_confidence"] += 1

        iterator = tqdm(
            samples,
            total=len(samples),
            desc=f"{self.config.dataset.name}:{self.config.dataset.eval_split}:{self.config.method}",
            disable=not self.config.runtime.show_progress,
        )

        for index, sample in enumerate(iterator, start=1):
            if self._stop_requested:
                break
            step_start = time.perf_counter()
            profile = build_query_profile(sample)
            if self._uses_trace():
                # Eq. 1-3: every sample gets the same inference protocol, so the
                # router cannot influence its own retrieval context or rollouts.
                initial_route_method, initial_router_decision = "dual", {}
            else:
                initial_route_method, initial_router_decision = self._select_route_before_execution(sample, profile)
            injected_context, retrieved_ids, retrieved_skills = self._retrieve_context(
                sample,
                profile,
                method=initial_route_method,
            )
            retrieval_confidence = self._retrieval_confidence(retrieved_skills, profile)
            if self._uses_trace():
                route_method, final_router_decision = initial_route_method, {}
            else:
                route_method, final_router_decision = self._route_after_retrieval(
                    sample,
                    profile,
                    initial_route_method,
                    retrieval_confidence,
                )
            router_decisions = (
                [initial_router_decision, final_router_decision]
                if self._uses_model_router()
                else []
            )
            router_decision = final_router_decision if self._uses_model_router() else {}
            active_context = injected_context
            active_retrieved_ids = retrieved_ids
            active_retrieved_skills = retrieved_skills
            if (
                not self._uses_model_router()
                and not self._uses_trace()
                and route_method == "dual"
                and retrieved_skills
                and not retrieval_confidence.get("eligible_for_guidance", False)
            ):
                active_context = ""
                active_retrieved_ids = []
                active_retrieved_skills = []
            num_candidates = 1 if route_method == "base" else self.config.model.num_candidates
            if self._uses_trace():
                guided_count = self._trace_guided_rollout_count(num_candidates, active_retrieved_skills)
            else:
                guided_count = self._guided_rollout_count(
                    num_candidates,
                    active_retrieved_skills,
                    retrieval_confidence,
                    method=route_method,
                )
            candidates = self.engine.generate_candidates(
                sample,
                profile,
                active_context,
                num_candidates,
                guided_candidate_count=guided_count,
            )
            if route_method in {"grpo", "dual", "dual_uncoupled"} and any(
                not candidate.metadata.get("policy_scored", False) for candidate in candidates
            ):
                # vLLM provides rollout text while the policy resident on the
                # training GPU computes the old/reference logprobs required by GRPO.
                self.engine.score_candidates(
                    sample,
                    profile,
                    active_context,
                    candidates,
                )

            if route_method == "base":
                pseudo_label = candidates[0].answer
                pseudo_result = PseudoLabelResult(
                    best_index=0,
                    label=pseudo_label,
                    scores=[1.0],
                    canonical_label=canonical_answer(
                        pseudo_label,
                        profile.question_type,
                        answer_style=profile.answer_style,
                        content_type=profile.content_type_hint,
                    ),
                    confidence=1.0,
                    top_count=1,
                    second_count=0,
                    margin=1,
                    high_confidence=True,
                    distribution={
                        canonical_answer(
                            pseudo_label,
                            profile.question_type,
                            answer_style=profile.answer_style,
                            content_type=profile.content_type_hint,
                        ): 1
                    },
                )
                best_index = 0
                reward_breakdowns = [
                    {
                        "binary": 1.0,
                        "jaccard": 1.0,
                        "semantic": 1.0,
                        "agreement": 1.0,
                        "format": 1.0,
                        "conservativeness": 1.0,
                        "skill_adherence": 0.0,
                        "skill_violation": 0.0,
                        "total": 1.0,
                    }
                ]
            else:
                pseudo_result = self._select_pseudo_label_result(candidates, profile)
                pseudo_label = pseudo_result.label
                if self._uses_trace():
                    reward_breakdowns = self._leave_one_out_rewards(
                        candidates,
                        profile,
                        active_retrieved_skills,
                        retrieval_confidence,
                    )
                else:
                    reward_breakdowns = self._compute_rewards(
                        candidates,
                        pseudo_label,
                        profile,
                        active_retrieved_skills,
                        retrieval_confidence,
                        method=route_method,
                    )
                best_index = max(
                    range(len(candidates)),
                    key=lambda candidate_index: reward_breakdowns[candidate_index]["total"],
                )
                if (
                    route_method == "dual"
                    and not self._uses_trace()
                    and self.config.pseudo_label.conservative_low_confidence_selection
                    and not pseudo_result.high_confidence
                ):
                    best_index = self._select_low_confidence_candidate(candidates, profile)
                if self._uses_trace():
                    # Eq. 5 gates the finalized answer, which leave-one-out scoring
                    # may have moved away from the centroid-selected candidate.
                    selected = candidates[best_index]
                    selected_canonical = canonical_answer(
                        selected.answer,
                        profile.question_type,
                        answer_style=profile.answer_style,
                        content_type=profile.content_type_hint,
                    )
                    pseudo_result = replace(
                        pseudo_result,
                        best_index=best_index,
                        label=selected.answer,
                        canonical_label=selected_canonical,
                        high_confidence=consensus_admissible(
                            selected_canonical,
                            pseudo_result.distribution,
                            profile,
                            self.config.pseudo_label,
                        ),
                    )
                    pseudo_label = pseudo_result.label

            for candidate, reward_breakdown in zip(candidates, reward_breakdowns):
                candidate.reward_breakdown = reward_breakdown
                candidate.reward_terms = dict(reward_breakdown)
                candidate.selection_score = reward_breakdown["total"]
                candidate_retrieved_ids = active_retrieved_ids if candidate.guided_by_skill else []
                candidate.retrieved_ids = list(candidate_retrieved_ids)
                candidate.skill_ids = list(candidate_retrieved_ids)

            if route_method == "implicit_ce":
                for _ in range(self.config.implicit.refinement_rounds):
                    candidates = self.engine.refine_candidates(
                        sample,
                        profile,
                        active_context,
                        list(candidates),
                        pseudo_label,
                        self.config.implicit,
                    )
                    pseudo_result = self._select_pseudo_label_result(candidates, profile)
                    pseudo_label = pseudo_result.label
                    reward_breakdowns = self._compute_rewards(
                        candidates,
                        pseudo_label,
                        profile,
                        active_retrieved_skills,
                        retrieval_confidence,
                        method=route_method,
                    )
                    for candidate, reward_breakdown in zip(candidates, reward_breakdowns):
                        candidate.reward_breakdown = reward_breakdown
                        candidate.reward_terms = dict(reward_breakdown)
                        candidate.selection_score = reward_breakdown["total"]
                        candidate_retrieved_ids = active_retrieved_ids if candidate.guided_by_skill else []
                        candidate.retrieved_ids = list(candidate_retrieved_ids)
                        candidate.skill_ids = list(candidate_retrieved_ids)
                    best_index = max(
                        range(len(candidates)),
                        key=lambda candidate_index: reward_breakdowns[candidate_index]["total"],
                    )
                    if (
                        route_method == "dual"
                        and self.config.pseudo_label.conservative_low_confidence_selection
                        and not pseudo_result.high_confidence
                    ):
                        best_index = self._select_low_confidence_candidate(candidates, profile)

            if route_method in {"grpo", "dual", "dual_uncoupled"}:
                assign_group_advantages(candidates, eps=self.config.grpo.advantage_eps)
            else:
                for candidate in candidates:
                    candidate.advantage = candidate.selection_score

            best_candidate = candidates[best_index]
            trace_routing: Dict[str, Any] = {}
            if self._uses_trace():
                # Eq. 9 runs only once the answer and its evidence are finalized.
                signals = self._trace_routing_signals(
                    candidates,
                    best_candidate,
                    pseudo_result,
                    retrieval_confidence,
                )
                route_method, route_reason = self._trace_route(signals)
                trace_routing = {
                    "channel": TRACE_CHANNEL_LABELS[route_method],
                    "reason": route_reason,
                    "signals": signals,
                }
            visual_open_postprocess = self._maybe_postprocess_visual_open_answer(
                best_candidate,
                sample,
                profile,
                route_method,
            )
            if route_method != "base":
                pseudo_stats["confidence_sum"] += pseudo_result.confidence
                if pseudo_result.high_confidence:
                    pseudo_stats["high_confidence"] += 1
                else:
                    pseudo_stats["low_confidence"] += 1
            evaluation_content_type = normalize_content_type(sample.metadata.get("content_type"))
            metrics = evaluate_prediction(
                best_candidate.answer,
                sample.answer,
                profile.question_type,
                answer_style=profile.answer_style,
                content_type=evaluation_content_type or profile.content_type_hint,
            )

            metric_history.append(metrics)
            prefix_snapshot = self._prefix_snapshot(metric_history)
            route_bucket = route_stats.setdefault(route_method, {"count": 0.0, "accuracy_sum": 0.0})
            route_bucket["count"] += 1.0
            route_bucket["accuracy_sum"] += float(metrics.get("accuracy", 0.0))

            bank_action = None
            bank_target_id = None
            update_stats: Dict[str, float] = {}
            skill_events: List[Dict[str, Any]] = []
            pre_update_evidence = None
            if self._uses_trace() and route_method == "dual":
                # Both Dual operators must consume the same pre-update evidence.
                pre_update_evidence = [
                    (candidate, candidate.logprob, candidate.ref_logprob, candidate.kl_divergence)
                    for candidate in candidates
                ]

            if route_method == "none":
                bank_action = "trace_none"
            elif route_method == "memory":
                self.memory_bank.maybe_add(sample, best_candidate, self.config.reward.positive_memory_threshold)
                bank_action = (
                    "memory_add"
                    if best_candidate.selection_score >= self.config.reward.positive_memory_threshold
                    else "memory_skip"
                )
            elif route_method == "skill":
                allow_skill_extraction = not (
                    self.config.pseudo_label.skip_skill_extraction_on_low_confidence
                    and not pseudo_result.high_confidence
                )
                if not allow_skill_extraction:
                    bank_action = "skill_skip_low_confidence"
                    pseudo_stats["skill_skip_low_confidence"] += 1
                elif (
                    best_candidate.advantage >= self.config.skill_coupling.skill_extraction_min_advantage
                    and best_candidate.selection_score >= self.config.skill_coupling.skill_extraction_min_score
                ):
                    candidate_skill = self.extractor.extract(sample, best_candidate, profile)
                    grade = self.grader.grade(candidate_skill, sample, best_candidate, self.skill_bank.skills)
                    if self.config.transfer.freeze_loaded_bank and self.config.transfer.init_skill_bank_path:
                        bank_action = "frozen_transfer_bank"
                    else:
                        bank_target_id = self.skill_bank.apply_grade(candidate_skill, grade)
                        bank_action = grade.decision
                        skill_events.append(
                            {
                                "decision": grade.decision,
                                "skill_id": candidate_skill.skill_id,
                                "merge_target_id": grade.merge_target_id,
                                "bank_score": grade.bank_score,
                            }
                        )
                else:
                    bank_action = "discard"
            elif route_method == "implicit_ce":
                update_stats = self.engine.adapt_on_trace(
                    sample,
                    profile,
                    active_context,
                    best_candidate,
                    self.config.implicit,
                    self.output_dir,
                )
                best_candidate.metadata["implicit_update"] = update_stats
                bank_action = "implicit_update"
            elif route_method in {"grpo", "dual", "dual_uncoupled"}:
                advantage_spread = max(
                    (abs(candidate.advantage) for candidate in candidates), default=0.0
                )
                has_advantage_signal = advantage_spread > self.config.grpo.advantage_eps
                pseudo_label_trusted = (
                    float(pseudo_result.high_confidence)
                    >= self.config.trace.pseudo_label_trust_threshold
                )
                low_confidence_block = (
                    self.config.pseudo_label.skip_grpo_on_low_confidence
                    and not pseudo_result.high_confidence
                )
                budget_allows_update = self._grpo_update_budget_allows(
                    existing_sample_count + index,
                    stream_size,
                    bank_action_counts.get("grpo_update", 0)
                    + bank_action_counts.get("pseudo_label_update", 0),
                )
                # Eq. 10: relative advantages first, trusted consensus as fallback target.
                allow_parametric_update = (
                    (has_advantage_signal or pseudo_label_trusted)
                    and not low_confidence_block
                    and budget_allows_update
                )
                if allow_parametric_update:
                    if has_advantage_signal:
                        update_stats = self.engine.grpo_update(
                            sample,
                            profile,
                            active_context,
                            candidates,
                            self.config.grpo,
                            self.output_dir,
                        )
                        best_candidate.metadata["grpo_update"] = update_stats
                        bank_action = "grpo_update"
                    else:
                        update_stats = self.engine.pseudo_label_update(
                            sample,
                            profile,
                            active_context,
                            best_candidate,
                            self.config.grpo,
                            self.output_dir,
                        )
                        best_candidate.metadata["pseudo_label_update"] = update_stats
                        bank_action = "pseudo_label_update"
                else:
                    if low_confidence_block:
                        skip_reason = "low_pseudo_confidence"
                    elif not (has_advantage_signal or pseudo_label_trusted):
                        skip_reason = "zero_advantage_variance"
                    else:
                        skip_reason = "grpo_update_budget"
                    update_stats = {"skipped": 1.0, "skip_reason": skip_reason}
                    best_candidate.metadata["grpo_update"] = update_stats
                    if low_confidence_block:
                        bank_action = "grpo_skip_low_confidence"
                    elif not (has_advantage_signal or pseudo_label_trusted):
                        bank_action = "grpo_skip_zero_advantage"
                    else:
                        bank_action = "grpo_skip_budget"
                    if low_confidence_block:
                        pseudo_stats["grpo_skip_low_confidence"] += 1

                if route_method in {"dual", "dual_uncoupled"}:
                    skill_candidate = max(candidates, key=lambda candidate: candidate.advantage)
                    allow_skill_extraction = not (
                        self.config.pseudo_label.skip_skill_extraction_on_low_confidence
                        and not pseudo_result.high_confidence
                    )
                    if not allow_skill_extraction:
                        skill_events.append({"decision": "skill_skip_low_confidence", "skill_id": None})
                        pseudo_stats["skill_skip_low_confidence"] += 1
                        bank_action_counts["skill_skip_low_confidence"] = (
                            bank_action_counts.get("skill_skip_low_confidence", 0) + 1
                        )
                    elif (
                        skill_candidate.advantage >= self.config.skill_coupling.skill_extraction_min_advantage
                        and skill_candidate.selection_score >= self.config.skill_coupling.skill_extraction_min_score
                    ):
                        candidate_skill = self.extractor.extract(sample, skill_candidate, profile)
                        grade = self.grader.grade(candidate_skill, sample, skill_candidate, self.skill_bank.skills)
                        if self.config.transfer.freeze_loaded_bank and self.config.transfer.init_skill_bank_path:
                            skill_events.append({"decision": "frozen_transfer_bank", "skill_id": candidate_skill.skill_id})
                        else:
                            bank_target_id = self.skill_bank.apply_grade(candidate_skill, grade)
                            skill_events.append(
                                {
                                    "decision": grade.decision,
                                    "skill_id": candidate_skill.skill_id,
                                    "merge_target_id": grade.merge_target_id,
                                    "bank_score": grade.bank_score,
                                }
                            )
                            if grade.decision in {"add", "merge", "discard"}:
                                bank_action_counts[grade.decision] = bank_action_counts.get(grade.decision, 0) + 1

            if pre_update_evidence is not None:
                for candidate, logprob, ref_logprob, kl_divergence in pre_update_evidence:
                    candidate.logprob = logprob
                    candidate.ref_logprob = ref_logprob
                    candidate.kl_divergence = kl_divergence

            if bank_action is not None:
                bank_action_counts[bank_action] = bank_action_counts.get(bank_action, 0) + 1

            reuse_evidence = self._skill_reuse_evidence(
                candidates,
                best_candidate,
                retrieved_skills,
                skill_events,
                retrieval_confidence,
            )
            best_candidate.metadata["skill_reuse_evidence"] = reuse_evidence
            best_candidate.metadata["retrieval_confidence"] = retrieval_confidence
            best_candidate.metadata["pseudo_label_stats"] = self._pseudo_label_record(pseudo_result)
            best_candidate.metadata["route_method"] = route_method
            best_candidate.metadata["router_policy"] = self._router_policy_label()
            best_candidate.metadata["difficulty_proxy"] = self._difficulty_proxy(sample)
            best_candidate.metadata["router_decision"] = router_decision
            best_candidate.metadata["router_decisions"] = router_decisions
            best_candidate.metadata["visual_open_postprocess"] = visual_open_postprocess
            if self._uses_trace():
                best_candidate.metadata["trace_routing"] = trace_routing
            for candidate in candidates:
                candidate.metadata.setdefault("route_method", route_method)
                candidate.metadata.setdefault("router_policy", self._router_policy_label())
                candidate.metadata.setdefault("difficulty_proxy", self._difficulty_proxy(sample))
                candidate.metadata.setdefault("router_decision", router_decision)
                candidate.metadata.setdefault("router_decisions", router_decisions)

            reward_totals.extend(candidate.selection_score for candidate in candidates)
            advantage_values.extend(candidate.advantage for candidate in candidates)
            kl_values.extend(candidate.kl_divergence for candidate in candidates)
            if retrieved_ids:
                retrieval_stats["samples_with_retrieval"] += 1
                if reuse_evidence["guided_hit"]:
                    retrieval_stats["guided_hits"] += 1
                if reuse_evidence["plain_vs_guided_gain"]:
                    retrieval_stats["guided_gain_hits"] += 1
                if reuse_evidence["family_match"]:
                    retrieval_stats["family_match_hits"] += 1
                if reuse_evidence["top_content_match"]:
                    retrieval_stats["top_content_match_hits"] += 1
                if reuse_evidence["topk_content_match"]:
                    retrieval_stats["topk_content_match_hits"] += 1
                if reuse_evidence["eligible_for_guidance"]:
                    retrieval_stats["guidance_eligible_hits"] += 1
                if reuse_evidence["eligible_for_reward"]:
                    retrieval_stats["reward_eligible_hits"] += 1
                if reuse_evidence["any_hit"]:
                    retrieval_stats["any_hits"] += 1

            elapsed = time.perf_counter() - step_start
            update_stats.setdefault("time_per_sample", elapsed)

            result = SampleRunResult(
                sample=sample,
                query_profile=profile,
                best_candidate=best_candidate,
                candidates=list(candidates),
                pseudo_label=pseudo_label,
                metrics=metrics,
                bank_action=bank_action,
                bank_target_id=bank_target_id,
                update_stats=update_stats,
                adapter_step=index if self.config.method in {"implicit_ce", *GRPO_METHODS} else 0,
                skill_events=skill_events,
                prefix_metrics_snapshot=prefix_snapshot,
            )
            results.append(result)

            self._checkpoint_completed_sample(result)
            if self.config.runtime.save_traces:
                self._append_trace(result)

            if self.config.runtime.show_progress:
                iterator.set_postfix(
                    sample_id=sample.sample_id,
                    acc=f"{metrics['accuracy']:.2f}",
                    action=bank_action or "-",
                    skills=len(self.skill_bank.skills),
                    memories=len(self.memory_bank.items),
                )
            if self._stop_requested:
                break

        if self.config.method in SKILL_METHODS:
            self.skill_bank.save(self.skill_bank_path)
        if self.config.method == "memory":
            self.memory_bank.save(self.memory_bank_path)
        if self.config.method in {"implicit_ce", *GRPO_METHODS}:
            self.engine.save_state(self.output_dir)

        new_records = [result.to_record() for result in results]
        combined_records = [*self.existing_trace_records, *new_records]
        combined_metrics = [record["metrics"] for record in combined_records]
        summary = aggregate_metrics(combined_metrics)
        running_avg, aulc = self._online_curves(combined_metrics)
        summary["dataset"] = self.config.dataset.name
        summary["eval_split"] = self.config.dataset.eval_split
        summary["method"] = self.config.method
        summary["execution_plan"] = self.execution_plan.to_record()
        summary["init_skill_bank_path"] = self.config.transfer.init_skill_bank_path
        summary["num_samples"] = len(combined_metrics)
        summary["num_new_samples"] = len(results)
        summary["num_skills"] = len(self.skill_bank.skills)
        summary["num_memories"] = len(self.memory_bank.items)
        summary["resumed"] = self.config.runtime.resume
        summary["bank_actions"] = bank_action_counts
        effective_grpo_budget = (
            self.config.model_router.grpo_update_budget if self._uses_model_router() else None
        )
        summary["grpo_update_budget_stats"] = {
            "enabled": effective_grpo_budget is not None,
            "configured_budget": effective_grpo_budget,
            "completed_updates": int(
                bank_action_counts.get("grpo_update", 0)
                + bank_action_counts.get("pseudo_label_update", 0)
            ),
            "budget_skips": int(bank_action_counts.get("grpo_skip_budget", 0)),
            "stream_size": stream_size,
        }
        summary["running_avg"] = running_avg
        summary["aulc"] = aulc
        summary["prefix_metrics"] = self._prefix_window_metrics(combined_metrics)
        summary["subgroup_metrics"] = self._subgroup_metrics(combined_records)
        summary["reward_stats"] = {
            "mean": float(sum(reward_totals) / len(reward_totals)) if reward_totals else 0.0,
            "std": float(np.std(reward_totals)) if reward_totals else 0.0,
        }
        summary["advantage_stats"] = {
            "mean": float(sum(advantage_values) / len(advantage_values)) if advantage_values else 0.0,
            "std": float(np.std(advantage_values)) if advantage_values else 0.0,
        }
        summary["kl_stats"] = {
            "mean": float(sum(kl_values) / len(kl_values)) if kl_values else 0.0,
            "std": float(np.std(kl_values)) if kl_values else 0.0,
        }
        samples_with_retrieval = retrieval_stats["samples_with_retrieval"]
        summary["skill_reuse_stats"] = {
            "retrieval_hit_rate": float(retrieval_stats["any_hits"] / samples_with_retrieval) if samples_with_retrieval else 0.0,
            "guided_hit_rate": float(retrieval_stats["guided_hits"] / samples_with_retrieval) if samples_with_retrieval else 0.0,
            "guided_gain_rate": float(retrieval_stats["guided_gain_hits"] / samples_with_retrieval) if samples_with_retrieval else 0.0,
            "family_match_rate": float(retrieval_stats["family_match_hits"] / samples_with_retrieval) if samples_with_retrieval else 0.0,
            "top_content_match_rate": float(retrieval_stats["top_content_match_hits"] / samples_with_retrieval) if samples_with_retrieval else 0.0,
            "topk_content_match_rate": float(retrieval_stats["topk_content_match_hits"] / samples_with_retrieval) if samples_with_retrieval else 0.0,
            "guidance_eligible_rate": float(retrieval_stats["guidance_eligible_hits"] / samples_with_retrieval) if samples_with_retrieval else 0.0,
            "reward_eligible_rate": float(retrieval_stats["reward_eligible_hits"] / samples_with_retrieval) if samples_with_retrieval else 0.0,
            "samples_with_retrieval": int(samples_with_retrieval),
            "reuse_count": int(sum(skill.source_stats.reuse_count for skill in self.skill_bank.skills)),
        }
        summary["route_stats"] = {
            method: {
                "count": int(values["count"]),
                "accuracy": float(values["accuracy_sum"] / values["count"]) if values["count"] else 0.0,
            }
            for method, values in sorted(route_stats.items())
        }
        summary["model_router_stats"] = self._model_router_summary(combined_records)
        summary["trace_routing_stats"] = self._trace_routing_summary(combined_records)
        pseudo_count = pseudo_stats["high_confidence"] + pseudo_stats["low_confidence"]
        summary["pseudo_label_stats"] = {
            "high_confidence_count": int(pseudo_stats["high_confidence"]),
            "low_confidence_count": int(pseudo_stats["low_confidence"]),
            "high_confidence_rate": float(pseudo_stats["high_confidence"] / pseudo_count) if pseudo_count else 0.0,
            "mean_confidence": float(pseudo_stats["confidence_sum"] / pseudo_count) if pseudo_count else 0.0,
            "grpo_skip_low_confidence": int(pseudo_stats["grpo_skip_low_confidence"]),
            "skill_skip_low_confidence": int(pseudo_stats["skill_skip_low_confidence"]),
        }
        summary["transfer_stats"] = {
            "loaded_skill_bank": bool(self.config.transfer.init_skill_bank_path),
            "freeze_loaded_bank": bool(self.config.transfer.freeze_loaded_bank),
        }
        total_seconds = time.perf_counter() - run_started
        completed_sample_seconds = sum(
            float((record.get("update_stats") or {}).get("time_per_sample", 0.0))
            for record in combined_records
        )
        summary["runtime_stats"] = {
            "total_seconds": float(total_seconds),
            "seconds_per_sample": float(total_seconds / len(results)) if results else 0.0,
            "completed_sample_seconds": completed_sample_seconds,
            "completed_seconds_per_sample": (
                float(completed_sample_seconds / len(combined_records)) if combined_records else 0.0
            ),
            "cuda_peak_allocated_gb": (
                float(torch.cuda.max_memory_allocated() / (1024**3)) if torch.cuda.is_available() else 0.0
            ),
            "cuda_peak_reserved_gb": (
                float(torch.cuda.max_memory_reserved() / (1024**3)) if torch.cuda.is_available() else 0.0
            ),
        }
        self._save_summary(summary)
        return summary

    def _checkpoint_completed_sample(self, result: SampleRunResult) -> None:
        # Persist mutable online state before making the sample durable in the
        # trace. A terminal stop is handled gracefully after the current sample,
        # so rerunning with --resume starts at the next unrecorded sample.
        if self.config.method in SKILL_METHODS and not self._uses_frozen_transfer_bank():
            self.skill_bank.save(self.skill_bank_path)
        if self.config.method == "memory":
            self.memory_bank.save(self.memory_bank_path)
        if (
            self.config.method in GRPO_METHODS
            and result.bank_action in {"grpo_update", "pseudo_label_update"}
            and self.config.model.backend != "vllm_hybrid"
        ):
            self.engine.save_state(self.output_dir)

    def _append_trace(self, result: SampleRunResult) -> None:
        encoded = (json.dumps(result.to_record(), ensure_ascii=False) + "\n").encode("utf-8")
        with self.traces_path.open("ab") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())

    def _save_summary(self, summary: Dict[str, float]) -> None:
        temporary_path = self.summary_path.with_suffix(".json.tmp")
        with temporary_path.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, self.summary_path)

    def close(self) -> None:
        self.engine.close()
