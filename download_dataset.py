from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from skillevomedvqa.config import load_experiment_config
from skillevomedvqa.data import DatasetLoadError, prefetch_hf_dataset


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download or prefetch a medical VQA dataset.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "slake_skill.yaml"))
    parser.add_argument("--dataset", default="slake")
    return parser


def main() -> int:
    args = build_argparser().parse_args()
    config = load_experiment_config(args.config)
    config.dataset.name = args.dataset
    try:
        message = prefetch_hf_dataset(config.dataset)
    except DatasetLoadError as exc:
        print(f"[download_dataset] failed: {exc}")
        return 1
    print(f"[download_dataset] {message}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
