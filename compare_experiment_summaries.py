from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def _load_summary(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    if value is None:
        return "-"
    return str(value)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare Skill-EvoMedVQA summary.json files.")
    parser.add_argument("summary_paths", nargs="+", help="Paths to summary.json files.")
    args = parser.parse_args()

    rows: List[Dict[str, Any]] = []
    for raw_path in args.summary_paths:
        path = Path(raw_path)
        if not path.exists():
            print(f"missing: {path}")
            continue
        summary = _load_summary(path)
        reuse = summary.get("skill_reuse_stats", {})
        aulc = summary.get("aulc", {})
        rows.append(
            {
                "method": summary.get("method", path.parent.name),
                "exp": path.parent.name,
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

    if not rows:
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
    table = []
    for row in rows:
        delta_base = None if base_acc is None else row["acc"] - base_acc
        table.append(
            {
                **row,
                "delta_base": delta_base,
            }
        )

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
