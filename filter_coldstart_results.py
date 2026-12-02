from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import pstdev
from typing import Any, Iterable

import yaml


BANK_ACTIONS = (
    "add",
    "merge",
    "discard",
    "memory_add",
    "memory_skip",
    "implicit_update",
    "grpo_update",
    "grpo_skip_low_confidence",
    "grpo_skip_zero_advantage",
    "grpo_skip_budget",
    "skill_skip_low_confidence",
    "frozen_transfer_bank",
)


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _load_traces(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSONL at {path}:{line_number}") from exc
    return rows


def _atomic_write_json(path: Path, payload: Any, *, jsonl: bool = False) -> None:
    temporary_path = path.with_name(f".{path.name}.tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        if jsonl:
            for row in payload:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        else:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary_path, path)


def _atomic_write_yaml(path: Path, payload: Any) -> None:
    temporary_path = path.with_name(f".{path.name}.tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, allow_unicode=True, sort_keys=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary_path, path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _aggregate(rows: Iterable[dict[str, float]]) -> dict[str, float]:
    values = list(rows)
    if not values:
        return {"accuracy": 0.0, "answer_f1": 0.0, "recall": 0.0, "rouge_l_f1": 0.0}
    keys = sorted({key for row in values for key in row})
    return {key: sum(float(row.get(key, 0.0)) for row in values) / len(values) for key in keys}


def _online_curves(metrics: list[dict[str, float]]) -> tuple[dict[str, float], dict[str, float]]:
    if not metrics:
        return {}, {}
    keys = sorted({key for row in metrics for key in row})
    totals = {key: 0.0 for key in keys}
    curve_sums = {key: 0.0 for key in keys}
    running = {key: 0.0 for key in keys}
    for index, row in enumerate(metrics, start=1):
        for key in keys:
            totals[key] += float(row.get(key, 0.0))
            running[key] = totals[key] / index
            curve_sums[key] += running[key]
    return running, {key: curve_sums[key] / len(metrics) for key in keys}


def _subgroup_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, dict[str, list[dict[str, float]]]] = {
        "language": {},
        "question_type": {},
        "answer_style": {},
        "content_type": {},
        "difficulty_proxy": {},
    }
    for record in records:
        sample = record.get("sample") or {}
        profile = record.get("query_profile") or {}
        metadata = sample.get("metadata") or {}
        values = {
            "language": str(metadata.get("q_lang") or "unknown").lower(),
            "question_type": str(profile.get("question_type") or sample.get("question_type") or "unknown").lower(),
            "answer_style": str(profile.get("answer_style") or "unknown").lower(),
            "content_type": str(metadata.get("content_type") or profile.get("content_type_hint") or "unknown").lower(),
            "difficulty_proxy": str(metadata.get("difficulty_proxy") or "unknown").lower(),
        }
        for group_name, value in values.items():
            grouped[group_name].setdefault(value, []).append(record["metrics"])
    return {
        group_name: {
            value: {**_aggregate(rows), "count": float(len(rows))}
            for value, rows in sorted(value_map.items())
        }
        for group_name, value_map in grouped.items()
    }


def _mean_std(values: list[float]) -> dict[str, float]:
    return {
        "mean": sum(values) / len(values) if values else 0.0,
        "std": pstdev(values) if values else 0.0,
    }


def _recompute_summary(
    records: list[dict[str, Any]],
    old_summary: dict[str, Any],
    dataset_name: str,
    coldstart_manifest: Path,
    source_count: int,
    removed_count: int,
) -> dict[str, Any]:
    metrics = [record["metrics"] for record in records]
    summary = dict(old_summary)
    summary.update(_aggregate(metrics))
    running_avg, aulc = _online_curves(metrics)
    summary.update(
        {
            "dataset": dataset_name,
            "num_samples": len(records),
            "num_new_samples": 0,
            "running_avg": running_avg,
            "aulc": aulc,
            "subgroup_metrics": _subgroup_metrics(records),
        }
    )

    windows = sorted(int(value) for value in (old_summary.get("prefix_metrics") or {}) if str(value).isdigit())
    summary["prefix_metrics"] = {
        str(window): _aggregate(metrics[:window]) for window in windows if 0 < window <= len(metrics)
    }

    action_counts = {action: 0 for action in BANK_ACTIONS}
    rewards: list[float] = []
    advantages: list[float] = []
    kls: list[float] = []
    retrieval = Counter()
    pseudo = Counter()
    pseudo_confidence_sum = 0.0
    route: dict[str, dict[str, float]] = {}
    completed_seconds = 0.0

    for record in records:
        action = record.get("bank_action")
        if action is not None:
            action_counts[str(action)] += 1
        candidates = record.get("candidates") or []
        rewards.extend(float(candidate.get("selection_score", 0.0)) for candidate in candidates)
        advantages.extend(float(candidate.get("advantage", 0.0)) for candidate in candidates)
        kls.extend(float(candidate.get("kl_divergence", 0.0)) for candidate in candidates)
        completed_seconds += float((record.get("update_stats") or {}).get("time_per_sample", 0.0))

        best = record.get("best_candidate") or {}
        metadata = best.get("metadata") or {}
        route_method = str(metadata.get("route_method") or old_summary.get("method") or "unknown")
        bucket = route.setdefault(route_method, {"count": 0.0, "accuracy_sum": 0.0})
        bucket["count"] += 1.0
        bucket["accuracy_sum"] += float((record.get("metrics") or {}).get("accuracy", 0.0))

        if any(candidate.get("retrieved_ids") for candidate in candidates):
            retrieval["samples_with_retrieval"] += 1
            evidence = metadata.get("skill_reuse_evidence") or {}
            for evidence_name in (
                "guided_hit",
                "plain_vs_guided_gain",
                "family_match",
                "top_content_match",
                "topk_content_match",
                "eligible_for_guidance",
                "eligible_for_reward",
                "any_hit",
            ):
                retrieval[evidence_name] += int(bool(evidence.get(evidence_name, False)))

        pseudo_record = metadata.get("pseudo_label_stats") or {}
        if route_method != "base" and pseudo_record:
            pseudo_confidence_sum += float(pseudo_record.get("confidence", 0.0))
            pseudo["high_confidence" if pseudo_record.get("high_confidence", False) else "low_confidence"] += 1
        pseudo["grpo_skip_low_confidence"] += int(action == "grpo_skip_low_confidence")
        pseudo["skill_skip_low_confidence"] += int(action == "skill_skip_low_confidence")

    summary["bank_actions"] = dict(action_counts)
    summary["reward_stats"] = _mean_std(rewards)
    summary["advantage_stats"] = _mean_std(advantages)
    summary["kl_stats"] = _mean_std(kls)
    retrieval_count = retrieval["samples_with_retrieval"]
    old_reuse = old_summary.get("skill_reuse_stats") or {}
    summary["skill_reuse_stats"] = {
        "retrieval_hit_rate": retrieval["any_hit"] / retrieval_count if retrieval_count else 0.0,
        "guided_hit_rate": retrieval["guided_hit"] / retrieval_count if retrieval_count else 0.0,
        "guided_gain_rate": retrieval["plain_vs_guided_gain"] / retrieval_count if retrieval_count else 0.0,
        "family_match_rate": retrieval["family_match"] / retrieval_count if retrieval_count else 0.0,
        "top_content_match_rate": retrieval["top_content_match"] / retrieval_count if retrieval_count else 0.0,
        "topk_content_match_rate": retrieval["topk_content_match"] / retrieval_count if retrieval_count else 0.0,
        "guidance_eligible_rate": retrieval["eligible_for_guidance"] / retrieval_count if retrieval_count else 0.0,
        "reward_eligible_rate": retrieval["eligible_for_reward"] / retrieval_count if retrieval_count else 0.0,
        "samples_with_retrieval": int(retrieval_count),
        "reuse_count": int(old_reuse.get("reuse_count", 0)),
    }
    summary["route_stats"] = {
        method: {
            "count": int(values["count"]),
            "accuracy": values["accuracy_sum"] / values["count"] if values["count"] else 0.0,
        }
        for method, values in sorted(route.items())
    }
    pseudo_count = pseudo["high_confidence"] + pseudo["low_confidence"]
    summary["pseudo_label_stats"] = {
        "high_confidence_count": int(pseudo["high_confidence"]),
        "low_confidence_count": int(pseudo["low_confidence"]),
        "high_confidence_rate": pseudo["high_confidence"] / pseudo_count if pseudo_count else 0.0,
        "mean_confidence": pseudo_confidence_sum / pseudo_count if pseudo_count else 0.0,
        "grpo_skip_low_confidence": int(pseudo["grpo_skip_low_confidence"]),
        "skill_skip_low_confidence": int(pseudo["skill_skip_low_confidence"]),
    }
    old_runtime = old_summary.get("runtime_stats") or {}
    summary["runtime_stats"] = {
        "total_seconds": completed_seconds,
        "seconds_per_sample": completed_seconds / len(records) if records else 0.0,
        "completed_sample_seconds": completed_seconds,
        "completed_seconds_per_sample": completed_seconds / len(records) if records else 0.0,
        "cuda_peak_allocated_gb": float(old_runtime.get("cuda_peak_allocated_gb", 0.0)),
        "cuda_peak_reserved_gb": float(old_runtime.get("cuda_peak_reserved_gb", 0.0)),
    }
    summary["postprocess"] = {
        "operation": "exclude_coldstart_samples_and_recompute",
        "source_num_samples": source_count,
        "removed_num_samples": removed_count,
        "coldstart_manifest": str(coldstart_manifest),
        "recomputed_at": datetime.now().astimezone().isoformat(),
        "online_state_replayed": False,
    }
    return summary


def _update_run_files(
    experiment_dir: Path,
    dataset_name: str,
    dataset_manifest: Path,
    log_mark: str,
    log_group: str,
) -> None:
    config_path = experiment_dir / "config.resolved.yaml"
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        config["experiment_name"] = experiment_dir.name
        config["dataset"]["name"] = dataset_name
        config["dataset"]["manifest_path"] = str(dataset_manifest)
        config["dataset"]["max_samples"] = 800
        config["runtime"]["resume"] = False
        config["runtime"]["log_mark"] = log_mark
        config["runtime"]["log_group"] = log_group
        config["runtime"]["prefix_metric_windows"] = [
            value for value in config["runtime"].get("prefix_metric_windows", []) if 0 < int(value) <= 800
        ]
        _atomic_write_yaml(config_path, config)

    metadata_path = experiment_dir / "run_metadata.json"
    if metadata_path.exists():
        metadata = _load_json(metadata_path)
        metadata["experiment_name"] = experiment_dir.name
        metadata["dataset_manifest_sha256"] = _sha256(dataset_manifest)
        metadata["output_dir"] = str(experiment_dir)
        metadata["log_group"] = log_group
        metadata["postprocessed_for_heldout_800"] = True
        _atomic_write_json(metadata_path, metadata)

    plan_path = experiment_dir / "execution_plan.preview.json"
    if plan_path.exists():
        plan = _load_json(plan_path)
        plan.update(
            {
                "experiment_name": experiment_dir.name,
                "log_group": log_group,
                "output_dir": str(experiment_dir),
                "resume": False,
            }
        )
        _atomic_write_json(plan_path, plan)


def main() -> int:
    parser = argparse.ArgumentParser(description="Remove cold-start samples from completed traces and recompute summaries.")
    parser.add_argument("experiment_dirs", nargs="+", type=Path)
    parser.add_argument("--coldstart-manifest", type=Path, required=True)
    parser.add_argument("--evaluation-manifest", type=Path, required=True)
    parser.add_argument("--dataset-name", default="dataset_visual_open_800")
    parser.add_argument("--expected-source", type=int, default=1000)
    parser.add_argument("--expected-removed", type=int, default=200)
    parser.add_argument("--log-mark", required=True)
    parser.add_argument("--log-group", required=True)
    args = parser.parse_args()

    coldstart_rows = _load_json(args.coldstart_manifest)
    evaluation_rows = _load_json(args.evaluation_manifest)
    coldstart_ids = {str(row["sample_id"]) for row in coldstart_rows}
    evaluation_ids = {str(row["sample_id"]) for row in evaluation_rows}
    if len(coldstart_ids) != args.expected_removed:
        raise ValueError(f"Expected {args.expected_removed} cold-start ids, found {len(coldstart_ids)}")
    if coldstart_ids & evaluation_ids:
        raise ValueError("Cold-start and evaluation manifests overlap")

    prepared: list[tuple[Path, list[dict[str, Any]], dict[str, Any], int]] = []
    for experiment_dir in args.experiment_dirs:
        traces_path = experiment_dir / "traces.jsonl"
        summary_path = experiment_dir / "summary.json"
        records = _load_traces(traces_path)
        if len(records) != args.expected_source:
            raise ValueError(f"{experiment_dir}: expected {args.expected_source} traces, found {len(records)}")
        sample_ids = [str((record.get("sample") or {}).get("sample_id") or "") for record in records]
        if len(set(sample_ids)) != len(sample_ids):
            raise ValueError(f"{experiment_dir}: duplicate or missing trace sample_ids")
        removed = [record for record in records if (record.get("sample") or {}).get("sample_id") in coldstart_ids]
        kept = [record for record in records if (record.get("sample") or {}).get("sample_id") not in coldstart_ids]
        kept_ids = {str((record.get("sample") or {}).get("sample_id")) for record in kept}
        if len(removed) != args.expected_removed or kept_ids != evaluation_ids:
            raise ValueError(
                f"{experiment_dir}: expected removed={args.expected_removed} and exact evaluation id coverage; "
                f"got removed={len(removed)}, missing={len(evaluation_ids - kept_ids)}, extra={len(kept_ids - evaluation_ids)}"
            )
        old_summary = _load_json(summary_path)
        prepared.append((experiment_dir, kept, old_summary, len(removed)))

    for experiment_dir, kept, old_summary, removed_count in prepared:
        prefix_metrics: list[dict[str, float]] = []
        for record in kept:
            sample = record.get("sample") or {}
            sample["dataset_name"] = args.dataset_name
            prefix_metrics.append(record["metrics"])
            snapshot = _aggregate(prefix_metrics)
            snapshot["count"] = float(len(prefix_metrics))
            record["prefix_metrics_snapshot"] = snapshot
        summary = _recompute_summary(
            kept,
            old_summary,
            args.dataset_name,
            args.coldstart_manifest,
            args.expected_source,
            removed_count,
        )
        _atomic_write_json(experiment_dir / "traces.jsonl", kept, jsonl=True)
        _atomic_write_json(experiment_dir / "summary.json", summary)
        _update_run_files(
            experiment_dir,
            args.dataset_name,
            args.evaluation_manifest,
            args.log_mark,
            args.log_group,
        )
        with (experiment_dir / "launcher.log").open("a", encoding="utf-8") as handle:
            handle.write(
                f"postprocess=exclude_coldstart removed={removed_count} kept={len(kept)} "
                f"migrated_output={experiment_dir} at={datetime.now().astimezone().isoformat()}\n"
            )
        print(
            f"{experiment_dir}: removed={removed_count} kept={len(kept)} "
            f"accuracy={summary.get('accuracy', 0.0):.6f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
