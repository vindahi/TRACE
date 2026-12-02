from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from statistics import pstdev
from typing import Any

from filter_coldstart_results import _aggregate, _mean_std, _online_curves, _subgroup_metrics


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _load_traces(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_json(path: Path, payload: Any) -> None:
    temporary_path = path.with_name(f".{path.name}.tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary_path.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sample_id(record: dict[str, Any]) -> str:
    return str((record.get("sample") or {}).get("sample_id") or "")


def _combined_summary(
    coldstart_records: list[dict[str, Any]],
    evaluation_records: list[dict[str, Any]],
    evaluation_summary: dict[str, Any],
    coldstart_summary: dict[str, Any],
    coldstart_path: Path,
    evaluation_path: Path,
    ordered_manifest_path: Path,
    coldstart_count: int,
    evaluation_count: int,
    protocol_name: str,
    dataset_name: str,
) -> dict[str, Any]:
    records = [*coldstart_records, *evaluation_records]
    metrics = [record["metrics"] for record in records]
    summary = dict(evaluation_summary)
    summary.update(_aggregate(metrics))
    running_avg, aulc = _online_curves(metrics)
    windows = sorted(
        {
            *[int(key) for key in (evaluation_summary.get("prefix_metrics") or {}) if str(key).isdigit()],
            len(records),
        }
    )
    summary.update(
        {
            "dataset": dataset_name,
            "eval_split": "coldstart+test",
            "num_samples": len(records),
            "num_new_samples": len(records),
            "running_avg": running_avg,
            "aulc": aulc,
            "prefix_metrics": {
                str(window): _aggregate(metrics[:window])
                for window in windows
                if 0 < window <= len(records)
            },
            "subgroup_metrics": _subgroup_metrics(records),
            "init_skill_bank_path": evaluation_summary.get("init_skill_bank_path"),
            "num_skills": evaluation_summary.get("num_skills", coldstart_summary.get("num_skills", 0)),
            "num_memories": evaluation_summary.get("num_memories", 0),
            "resumed": False,
        }
    )

    action_counts: Counter[str] = Counter()
    rewards: list[float] = []
    advantages: list[float] = []
    kls: list[float] = []
    route_stats: dict[str, dict[str, float]] = {}
    retrieval = Counter()
    pseudo = Counter()
    confidence_sum = 0.0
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
        route_method = str(metadata.get("route_method") or "skill")
        bucket = route_stats.setdefault(route_method, {"count": 0.0, "accuracy_sum": 0.0})
        bucket["count"] += 1.0
        bucket["accuracy_sum"] += float((record.get("metrics") or {}).get("accuracy", 0.0))

        candidates_have_retrieval = any(candidate.get("retrieved_ids") for candidate in candidates)
        if candidates_have_retrieval:
            retrieval["samples_with_retrieval"] += 1
            evidence = metadata.get("skill_reuse_evidence") or {}
            for name in (
                "guided_hit",
                "plain_vs_guided_gain",
                "family_match",
                "top_content_match",
                "topk_content_match",
                "eligible_for_guidance",
                "eligible_for_reward",
                "any_hit",
            ):
                retrieval[name] += int(bool(evidence.get(name, False)))

        pseudo_record = metadata.get("pseudo_label_stats") or {}
        if route_method != "base" and pseudo_record:
            confidence_sum += float(pseudo_record.get("confidence", 0.0))
            pseudo["high_confidence" if pseudo_record.get("high_confidence", False) else "low_confidence"] += 1
        pseudo["grpo_skip_low_confidence"] += int(action == "grpo_skip_low_confidence")
        pseudo["skill_skip_low_confidence"] += int(action == "skill_skip_low_confidence")

    retrieval_count = retrieval["samples_with_retrieval"]
    reuse_count = int(
        (evaluation_summary.get("skill_reuse_stats") or {}).get(
            "reuse_count", (coldstart_summary.get("skill_reuse_stats") or {}).get("reuse_count", 0)
        )
    )
    summary["bank_actions"] = dict(action_counts)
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
        "reuse_count": reuse_count,
    }
    summary["route_stats"] = {
        method: {
            "count": int(values["count"]),
            "accuracy": values["accuracy_sum"] / values["count"] if values["count"] else 0.0,
        }
        for method, values in sorted(route_stats.items())
    }
    pseudo_count = pseudo["high_confidence"] + pseudo["low_confidence"]
    summary["pseudo_label_stats"] = {
        "high_confidence_count": int(pseudo["high_confidence"]),
        "low_confidence_count": int(pseudo["low_confidence"]),
        "high_confidence_rate": pseudo["high_confidence"] / pseudo_count if pseudo_count else 0.0,
        "mean_confidence": confidence_sum / pseudo_count if pseudo_count else 0.0,
        "grpo_skip_low_confidence": int(pseudo["grpo_skip_low_confidence"]),
        "skill_skip_low_confidence": int(pseudo["skill_skip_low_confidence"]),
    }

    old_runtime = evaluation_summary.get("runtime_stats") or {}
    cold_runtime = coldstart_summary.get("runtime_stats") or {}
    peak_allocated = max(
        float(old_runtime.get("cuda_peak_allocated_gb", 0.0)),
        float(cold_runtime.get("cuda_peak_allocated_gb", 0.0)),
    )
    peak_reserved = max(
        float(old_runtime.get("cuda_peak_reserved_gb", 0.0)),
        float(cold_runtime.get("cuda_peak_reserved_gb", 0.0)),
    )
    summary["runtime_stats"] = {
        "total_seconds": completed_seconds,
        "seconds_per_sample": completed_seconds / len(records) if records else 0.0,
        "completed_sample_seconds": completed_seconds,
        "completed_seconds_per_sample": completed_seconds / len(records) if records else 0.0,
        "cuda_peak_allocated_gb": peak_allocated,
        "cuda_peak_reserved_gb": peak_reserved,
    }
    summary["combined_protocol"] = {
        "name": protocol_name,
        "coldstart_count": coldstart_count,
        "evaluation_count": evaluation_count,
        "coldstart_trace": str(coldstart_path),
        "evaluation_trace": str(evaluation_path),
        "score_denominator": len(records),
        "sequence_for_curves": f"coldstart{coldstart_count}_then_eval{evaluation_count}",
        "ordered_manifest": str(ordered_manifest_path),
        "ordered_manifest_sha256": _sha256(ordered_manifest_path),
    }
    model_router_stats = summary.get("model_router_stats") or {}
    if model_router_stats.get("enabled"):
        model_router_stats = dict(model_router_stats)
        model_router_stats.update(
            {
                "combined_score_sample_count": len(records),
                "coldstart_samples_without_model_router": len(coldstart_records),
                "evaluation_samples_expected_to_route": len(evaluation_records),
            }
        )
        summary["model_router_stats"] = model_router_stats
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Combine cold-start and held-out Skill traces into one score.")
    parser.add_argument("--version-dir", type=Path, required=True)
    parser.add_argument("--method", choices=("skill", "our"), default="skill")
    parser.add_argument(
        "--ordered-manifest",
        type=Path,
        default=Path("dataset_visual_open_1000/slake_coldstart_200_eval_800.json"),
    )
    parser.add_argument("--coldstart-count", type=int, default=200)
    parser.add_argument("--evaluation-count", type=int, default=800)
    parser.add_argument("--protocol-name")
    parser.add_argument("--dataset-name")
    args = parser.parse_args()

    if args.coldstart_count <= 0 or args.evaluation_count <= 0:
        raise ValueError("cold-start and evaluation counts must be positive")
    protocol_name = args.protocol_name or (
        f"coldstart{args.coldstart_count}_plus_eval{args.evaluation_count}"
    )

    coldstart_dir = args.version_dir / "coldstart"
    skill_dir = args.version_dir / args.method
    coldstart_trace = coldstart_dir / "traces.jsonl"
    evaluation_trace = skill_dir / "traces.jsonl"
    coldstart_summary_path = coldstart_dir / "summary.json"
    evaluation_summary_path = skill_dir / "summary.json"
    coldstart_records = _load_traces(coldstart_trace)
    evaluation_records = _load_traces(evaluation_trace)
    if len(coldstart_records) != args.coldstart_count or len(evaluation_records) != args.evaluation_count:
        raise ValueError(
            f"Expected {args.coldstart_count} cold-start and {args.evaluation_count} evaluation records, "
            f"got {len(coldstart_records)} and {len(evaluation_records)}"
        )
    coldstart_summary = _load_json(coldstart_summary_path)
    evaluation_summary = _load_json(evaluation_summary_path)
    if (evaluation_summary.get("combined_protocol") or {}).get("name") == protocol_name:
        test_summary_path = skill_dir / f"summary.test{args.evaluation_count}.json"
        if not test_summary_path.is_file():
            raise ValueError(
                f"Combined summary already exists but the original test summary is missing: {test_summary_path}"
            )
        evaluation_summary = _load_json(test_summary_path)
    ordered_rows = _load_json(args.ordered_manifest)
    ordered_ids = [str(row.get("sample_id") or "") for row in ordered_rows]
    combined_ids = [_sample_id(record) for record in [*coldstart_records, *evaluation_records]]
    if any(not sample_id for sample_id in ordered_ids) or len(set(ordered_ids)) != len(ordered_ids):
        raise ValueError(f"Ordered manifest has missing or duplicate sample ids: {args.ordered_manifest}")
    if combined_ids != ordered_ids:
        mismatch = next(
            (
                index
                for index, (actual, expected) in enumerate(zip(combined_ids, ordered_ids), start=1)
                if actual != expected
            ),
            min(len(combined_ids), len(ordered_ids)) + 1,
        )
        raise ValueError(
            f"Combined trace order does not match {args.ordered_manifest} at position {mismatch}; "
            f"trace_count={len(combined_ids)} manifest_count={len(ordered_ids)}"
        )
    _write_json(skill_dir / f"summary.test{args.evaluation_count}.json", evaluation_summary)
    _write_json(skill_dir / f"summary.coldstart{args.coldstart_count}.json", coldstart_summary)
    summary = _combined_summary(
        coldstart_records,
        evaluation_records,
        evaluation_summary,
        coldstart_summary,
        coldstart_trace,
        evaluation_trace,
        args.ordered_manifest,
        args.coldstart_count,
        args.evaluation_count,
        protocol_name,
        args.dataset_name or str(evaluation_summary.get("dataset") or "dataset_visual_open_1000"),
    )
    _write_json(evaluation_summary_path, summary)
    print(json.dumps({key: summary[key] for key in ("accuracy", "answer_f1", "recall", "rouge_l_f1", "num_samples")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
