from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from datasets import DatasetDict, load_dataset
from PIL import Image

from .config import DatasetConfig
from .taxonomy import infer_question_type
from .types import MedicalVQASample


class DatasetLoadError(RuntimeError):
    pass


DEFAULT_HF_DATASET_REPOS = {
    "slake": [
        "BoKelvin/SLAKE",
        "acbbb/SLAKE",
        "Voxel51/SLAKE",
    ],
    "vqa-rad": [
        "flaviagiammarino/vqa-rad",
        "HongyiPeng/VQA-RAD",
        "dz-osamu/VQA-RAD",
    ],
    "vqa-med": [
        "simwit/vqa-med",
        "simwit/vqa-med-2019",
        "dineshcr7/MED-VQA-2019",
        "StaAhmed/VQA_Med",
    ],
}


def _first_present(row: Dict[str, Any], keys: Iterable[str], default: Any = None) -> Any:
    for key in keys:
        if key in row and row[key] not in (None, ""):
            return row[key]
    return default


def _stringify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return " | ".join(str(item) for item in value)
    return str(value)


def _normalize_question_type(raw_value: str, question: str, answer: str) -> str:
    normalized = raw_value.strip().lower()
    if normalized in {"open", "closed"}:
        return normalized
    return infer_question_type(question, answer)


def _convert_hf_row(
    dataset_name: str,
    split: str,
    row: Dict[str, Any],
    row_index: int,
    image: Any,
) -> MedicalVQASample:
    sample_id = _stringify(_first_present(row, ["sample_id", "qid", "question_id", "id"], row_index))
    question = _stringify(_first_present(row, ["question", "query", "prompt", "text"]))
    answer = _stringify(_first_present(row, ["answer", "label", "reference_answer", "target"]))
    question_type = _stringify(
        _first_present(row, ["question_type", "answer_type", "q_type", "category"], "")
    )
    question_type = _normalize_question_type(question_type, question, answer)
    metadata = {
        "img_name": _stringify(_first_present(row, ["img_name", "image_path", "img_path"], "")),
        "modality": _stringify(_first_present(row, ["modality", "modality_type"], "")),
        "organ": _stringify(_first_present(row, ["organ", "location", "anatomy"], "")),
        "content_type": _stringify(_first_present(row, ["content_type"], "")),
        "raw_fields": sorted(row.keys()),
    }
    for key in ("patient_id", "subset", "source", "task", "split"):
        if key in row and row[key] not in (None, ""):
            metadata[key] = row[key]
    return MedicalVQASample(
        sample_id=sample_id,
        dataset_name=dataset_name,
        split=split,
        question=question,
        answer=answer,
        image=image,
        question_type=question_type,
        metadata=metadata,
    )


def _load_local_manifest(dataset_name: str, config: DatasetConfig) -> List[MedicalVQASample]:
    manifest_path = Path(config.manifest_path or "")
    if not manifest_path.exists():
        raise DatasetLoadError(f"Local manifest not found: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8") as handle:
        if manifest_path.suffix.lower() == ".json":
            payload = json.load(handle)
            if not isinstance(payload, list):
                raise DatasetLoadError(f"JSON manifest must contain a list: {manifest_path}")
            rows = payload
        else:
            rows = [json.loads(line) for line in handle if line.strip()]

    samples: List[MedicalVQASample] = []
    for row in rows:
        split = str(row.get("split", config.eval_split))
        if split != config.eval_split:
            continue

        raw_image_path = row.get("image_path") or row.get("image")
        if not raw_image_path:
            raise DatasetLoadError(f"Local manifest row {row.get('sample_id')} has no image path.")
        image_path = Path(str(raw_image_path))
        if not image_path.is_absolute():
            image_path = manifest_path.parent / image_path
        if not image_path.exists():
            raise DatasetLoadError(f"Image file not found: {image_path}")

        question = str(row["question"])
        answer = str(row["answer"])
        question_type = _normalize_question_type(str(row.get("question_type") or ""), question, answer)
        samples.append(
            MedicalVQASample(
                sample_id=str(row["sample_id"]),
                dataset_name=dataset_name,
                split=split,
                question=question,
                answer=answer,
                image=Image.open(image_path).convert("RGB"),
                question_type=question_type,
                metadata=row.get("metadata", {}),
            )
        )

    return samples


def _sample_id_sort_key(sample: MedicalVQASample) -> tuple[int, int | str]:
    try:
        return (0, int(sample.sample_id))
    except ValueError:
        return (1, sample.sample_id)


def _sort_samples(
    samples: List[MedicalVQASample],
    sequential_order: str,
    order_seed: int = 7,
) -> List[MedicalVQASample]:
    if sequential_order in {"manifest", "file", "original"}:
        return list(samples)
    if sequential_order == "sample_id":
        return sorted(samples, key=_sample_id_sort_key)
    if sequential_order == "question_length":
        return sorted(samples, key=lambda sample: len(sample.question.split()))
    if sequential_order in {"shuffle", "random"}:
        shuffled = list(samples)
        random.Random(order_seed).shuffle(shuffled)
        return shuffled
    return samples


def _build_mock_dataset(max_samples: Optional[int] = None) -> List[MedicalVQASample]:
    examples = [
        ("m_0001", "Is there a fracture visible in this X-ray?", "no"),
        ("m_0002", "What imaging modality is shown?", "x-ray"),
        ("m_0003", "Which organ is mainly visible in the image?", "lung"),
        ("m_0004", "Is the heart enlarged?", "no"),
        ("m_0005", "What abnormality is most salient?", "no obvious abnormality"),
    ]
    limit = max_samples if max_samples is not None else len(examples)
    image = Image.new("RGB", (224, 224), color="white")
    samples = []
    for sample_id, question, answer in examples[:limit]:
        samples.append(
            MedicalVQASample(
                sample_id=sample_id,
                dataset_name="mock",
                split="test",
                question=question,
                answer=answer,
                image=image.copy(),
                question_type=infer_question_type(question, answer),
                metadata={"modality": "x-ray"},
            )
        )
    return samples


class MedicalVQADatasetLoader:
    def __init__(self, config: DatasetConfig):
        self.config = config

    def _repo_candidates(self) -> List[str]:
        dataset_name = self.config.name.lower()
        if dataset_name in DEFAULT_HF_DATASET_REPOS and (
            not self.config.hf_repo_candidates or dataset_name != "slake"
        ):
            return DEFAULT_HF_DATASET_REPOS[dataset_name]
        return self.config.hf_repo_candidates

    def load_split(self) -> List[MedicalVQASample]:
        if self.config.name == "mock":
            return _build_mock_dataset(self.config.max_samples)
        if self.config.manifest_path:
            samples = _load_local_manifest(self.config.name, self.config)
            samples = _sort_samples(samples, self.config.sequential_order, self.config.order_seed)
            return samples[: self.config.max_samples] if self.config.max_samples is not None else samples

        last_error: Optional[Exception] = None
        for repo_id in self._repo_candidates():
            try:
                dataset = load_dataset(repo_id, cache_dir=self.config.cache_dir)
                samples = self._convert_dataset_dict(repo_id, dataset)
                return _sort_samples(samples, self.config.sequential_order, self.config.order_seed)
            except Exception as exc:  # pragma: no cover - network / hub failures
                last_error = exc
        raise DatasetLoadError(
            f"Unable to load dataset '{self.config.name}'. Last error: {last_error}"
        )

    def _convert_dataset_dict(self, repo_id: str, dataset: DatasetDict) -> List[MedicalVQASample]:
        split_name = self.config.eval_split
        if split_name not in dataset:
            raise DatasetLoadError(f"Split '{split_name}' not present in {repo_id}. Found: {list(dataset.keys())}")
        selected = dataset[split_name]
        limit = self.config.max_samples or len(selected)
        samples = [
            _convert_hf_row(
                self.config.name,
                split_name,
                selected[index],
                index,
                self._resolve_image(selected[index]),
            )
            for index in range(min(limit, len(selected)))
        ]
        return samples

    def _resolve_image(self, row: Dict[str, Any]) -> Any:
        direct_image = _first_present(row, ["image", "img", "picture"])
        if direct_image is not None:
            return direct_image

        relative_image_path = _stringify(_first_present(row, ["img_name", "image_path", "img_path"], ""))
        if not relative_image_path:
            raise DatasetLoadError(
                "Row does not include an image field or a resolvable image path."
            )

        if not self.config.image_root:
            raise DatasetLoadError(
                f"Dataset '{self.config.name}' requires image_root for paths like '{relative_image_path}'."
            )

        image_path = Path(self.config.image_root) / relative_image_path
        if not image_path.exists():
            raise DatasetLoadError(
                f"Image file not found: {image_path}. Download and extract the dataset images first."
            )
        return Image.open(image_path).convert("RGB")


def prefetch_hf_dataset(config: DatasetConfig) -> str:
    if config.name == "mock":
        return "mock dataset does not require download"
    last_error: Optional[Exception] = None
    repo_candidates = DEFAULT_HF_DATASET_REPOS.get(config.name.lower(), config.hf_repo_candidates)
    for repo_id in repo_candidates:
        try:
            dataset = load_dataset(repo_id, cache_dir=config.cache_dir)
            split_sizes = {split: len(part) for split, part in dataset.items()}
            return f"downloaded {repo_id} into {config.cache_dir} with splits {split_sizes}"
        except Exception as exc:  # pragma: no cover - network / hub failures
            last_error = exc
    raise DatasetLoadError(f"Failed to prefetch {config.name}. Last error: {last_error}")
