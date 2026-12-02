from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List


METHOD_ORDER = ["base", "base_sc4", "skill", "grpo", "dual_uncoupled", "dual"]


def _resolve_summary_path(raw_path: str | Path) -> Path:
    path = Path(raw_path)
    if path.is_dir():
        path = path / "summary.json"
    return path


def _load_summary(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    if value is None:
        return "-"
    return str(value)


def _latest_summary_paths(outputs_dir: Path) -> List[Path]:
    latest_by_method: Dict[str, Path] = {}
    latest_mtime: Dict[str, float] = {}

    for summary_path in outputs_dir.rglob("summary.json"):
        try:
            summary = _load_summary(summary_path)
        except Exception:
            continue
        method = summary.get("method")
        if method not in METHOD_ORDER:
            continue
        mtime = summary_path.stat().st_mtime
        if method not in latest_by_method or mtime > latest_mtime[method]:
            latest_by_method[method] = summary_path
            latest_mtime[method] = mtime

    return [latest_by_method[method] for method in METHOD_ORDER if method in latest_by_method]


def _build_rows(summary_paths: Iterable[Path]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for summary_path in summary_paths:
        if not summary_path.exists():
            print(f"missing: {summary_path}")
            continue
        summary = _load_summary(summary_path)
        reuse = summary.get("skill_reuse_stats", {})
        aulc = summary.get("aulc", {})
        rows.append(
            {
                "method": summary.get("method", summary_path.parent.name),
                "exp": "/".join(summary_path.parent.parts[-2:]),
                "acc": summary.get("accuracy", 0.0),
                "answer_f1": summary.get("answer_f1", 0.0),
                "recall": summary.get("recall", 0.0),
                "rouge": summary.get("rouge_l_f1", 0.0),
                "aulc_acc": aulc.get("accuracy", 0.0),
                "top_content": reuse.get("top_content_match_rate", 0.0),
                "topk_content": reuse.get("topk_content_match_rate", 0.0),
                "guided_gain": reuse.get("guided_gain_rate", 0.0),
                "samples": summary.get("num_samples", 0),
            }
        )
    return rows


def _sort_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    method_rank = {method: index for index, method in enumerate(METHOD_ORDER)}
    return sorted(rows, key=lambda row: (method_rank.get(str(row.get("method")), 999), str(row.get("exp", ""))))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare experiment summaries. Without paths, compare the latest benchmark methods."
    )
    parser.add_argument(
        "paths",
        nargs="*",
        help="Experiment directories or summary.json paths. Omit to auto-compare the latest outputs.",
    )
    parser.add_argument(
        "--outputs-dir",
        default="logs",
        help="Root directory used for auto-discovery when no paths are provided.",
    )
    args = parser.parse_args()

    if args.paths:
        summary_paths = [_resolve_summary_path(raw_path) for raw_path in args.paths]
    else:
        summary_paths = _latest_summary_paths(Path(args.outputs_dir))
        if summary_paths:
            print("Using latest summaries:")
            for summary_path in summary_paths:
                print(f"  - {summary_path}")
            print()

    rows = _sort_rows(_build_rows(summary_paths))
    if not rows:
        print("No comparable summaries found.")
        return 1

    base_acc = next((row["acc"] for row in rows if row["method"] == "base"), None)
    headers = [
        "method",
        "acc",
        "delta_base",
        "answer_f1",
        "recall",
        "rouge",
        "aulc_acc",
        "top_content",
        "topk_content",
        "guided_gain",
        "samples",
        "exp",
    ]
    table: List[Dict[str, Any]] = []
    for row in rows:
        delta_base = None if base_acc is None else row["acc"] - base_acc
        table.append({**row, "delta_base": delta_base})

    widths = {header: len(header) for header in headers}
    for row in table:
        for header in headers:
            widths[header] = max(widths[header], len(_fmt(row.get(header))))

    print(" | ".join(header.ljust(widths[header]) for header in headers))
    print("-+-".join("-" * widths[header] for header in headers))
    for row in table:
        print(" | ".join(_fmt(row.get(header)).ljust(widths[header]) for header in headers))

    best = max(table, key=lambda row: row["acc"])
    print(f"\nbest_acc: {best['method']} {_fmt(best['acc'])} ({best['exp']})")
    if base_acc is not None:
        print(f"base_acc: {_fmt(base_acc)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
