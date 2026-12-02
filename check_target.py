from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict


def _load(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> int:
    parser = argparse.ArgumentParser(description="Check whether a method reaches the requested accuracy gain.")
    parser.add_argument("base_summary", type=Path)
    parser.add_argument("method_summary", type=Path)
    parser.add_argument("--min-delta", type=float, default=0.04)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    base = _load(args.base_summary)
    method = _load(args.method_summary)
    base_accuracy = float(base.get("accuracy", 0.0))
    method_accuracy = float(method.get("accuracy", 0.0))
    delta = method_accuracy - base_accuracy
    passed = delta >= args.min_delta
    payload = {
        "base_method": base.get("method", "base"),
        "method": method.get("method", "method"),
        "base_accuracy": base_accuracy,
        "method_accuracy": method_accuracy,
        "delta": delta,
        "required_delta": args.min_delta,
        "passed": passed,
    }
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
