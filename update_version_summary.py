from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any


METHOD_ORDER = ("base", "bs4", "skill", "grpo", "our")
METRIC_KEYS = ("accuracy", "answer_f1", "recall", "rouge_l_f1")

# These are the complete 1000-sample values recorded before the cold-start
# traces were filtered. They remain the reference until a fresh 1000-sample
# method summary replaces them.
HISTORICAL_FULL_1000 = {
    "base": {"accuracy": 0.752, "answer_f1": 0.752, "recall": 0.7757, "rouge_l_f1": 0.7686},
    "bs4": {"accuracy": 0.759, "answer_f1": 0.7603, "recall": 0.7893, "rouge_l_f1": 0.7808},
    "grpo": {"accuracy": 0.792, "answer_f1": 0.792, "recall": 0.796, "rouge_l_f1": 0.7957},
}


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload if isinstance(payload, dict) else None


def _metric_record(summary: dict[str, Any], *, source: str, num_samples: int) -> dict[str, Any]:
    record = {
        "status": "complete",
        "num_samples": num_samples,
        "accuracy": float(summary.get("accuracy", 0.0)),
        "answer_f1": float(summary.get("answer_f1", 0.0)),
        "recall": float(summary.get("recall", 0.0)),
        "rouge_l_f1": float(summary.get("rouge_l_f1", 0.0)),
        "source": source,
    }
    if summary.get("aulc"):
        record["aulc"] = {
            key: float((summary.get("aulc") or {}).get(key, 0.0)) for key in METRIC_KEYS
        }
    return record


def _method_result(
    version_dir: Path,
    method: str,
    *,
    total_samples: int,
    protocol_name: str,
    sequence_protocol: str,
) -> dict[str, Any]:
    summary = _load_json(version_dir / method / "summary.json")

    if method in HISTORICAL_FULL_1000:
        if summary and int(summary.get("num_samples", 0)) >= total_samples and not summary.get("postprocess"):
            result = _metric_record(summary, source=f"{method}/summary.json", num_samples=total_samples)
            ordering = summary.get("ordering_protocol") or {}
            result["sequence_protocol"] = ordering.get("name") or sequence_protocol
            return result
        if total_samples == 1000:
            return {
                "status": "complete",
                "num_samples": 1000,
                **HISTORICAL_FULL_1000[method],
                "source": "historical_full1000_recorded_before_filter",
                "sequence_protocol": "historical_full1000_order_unspecified",
                "current_method_summary_samples": int(summary.get("num_samples", 0)) if summary else 0,
            }
        return {"status": "pending", "reason": f"{method} summary not found or incomplete"}

    if method == "skill":
        if summary and summary.get("combined_protocol", {}).get("name") == protocol_name:
            result = _metric_record(summary, source=f"{method}/summary.json", num_samples=total_samples)
            result["sequence_protocol"] = sequence_protocol
            return result
        return {"status": "pending", "reason": f"combined {protocol_name} summary not found"}

    if method == "our":
        if summary and summary.get("combined_protocol", {}).get("name") == protocol_name:
            result = _metric_record(
                summary,
                source=f"{method}/summary.json",
                num_samples=total_samples,
            )
            result["sequence_protocol"] = sequence_protocol
            return result
        return {"status": "pending", "reason": f"our is waiting for the new combined {protocol_name} summary"}

    return {"status": "pending", "reason": "summary not found"}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary_path = path.with_name(f".{path.name}.tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary_path, path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Update the multi-method summary for one log version.")
    parser.add_argument("--version-dir", type=Path, required=True)
    parser.add_argument("--dataset-name", default="dataset_visual_open_1000")
    parser.add_argument("--coldstart-count", type=int, default=200)
    parser.add_argument("--evaluation-count", type=int, default=800)
    parser.add_argument("--methods", default=",".join(METHOD_ORDER))
    args = parser.parse_args()
    version_dir = args.version_dir
    if args.coldstart_count <= 0 or args.evaluation_count <= 0:
        parser.error("cold-start and evaluation counts must be positive")
    methods_to_update = tuple(method.strip() for method in args.methods.split(",") if method.strip())
    invalid_methods = sorted(set(methods_to_update) - set(METHOD_ORDER))
    if invalid_methods or not methods_to_update:
        parser.error(f"invalid methods: {invalid_methods or 'none'}")
    total_samples = args.coldstart_count + args.evaluation_count
    protocol_name = f"coldstart{args.coldstart_count}_plus_eval{args.evaluation_count}"
    sequence_protocol = f"coldstart{args.coldstart_count}_then_eval{args.evaluation_count}"
    methods = {
        method: _method_result(
            version_dir,
            method,
            total_samples=total_samples,
            protocol_name=protocol_name,
            sequence_protocol=sequence_protocol,
        )
        for method in methods_to_update
    }
    complete = [result for result in methods.values() if result.get("status") == "complete"]
    payload = {
        "version_group": version_dir.name,
        "dataset": args.dataset_name,
        "protocol": {
            method: result.get("sequence_protocol", "pending") for method, result in methods.items()
        },
        "status": "complete" if len(complete) == len(methods) else "partial",
        "updated_at": datetime.now().astimezone().isoformat(),
        "methods": methods,
    }
    _write_json(version_dir / "summary.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
