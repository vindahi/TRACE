from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

from .retrieval import hybrid_rank
from .types import CandidateTrace, MedicalVQASample


@dataclass
class MemoryItem:
    memory_id: str
    question: str
    answer: str
    trace_text: str
    score: float

    def as_document(self) -> str:
        return f"Question: {self.question}\n{self.trace_text}\nAnswer: {self.answer}"


class RawMemoryBank:
    def __init__(self) -> None:
        self.items: List[MemoryItem] = []

    def maybe_add(self, sample: MedicalVQASample, candidate: CandidateTrace, threshold: float) -> None:
        if candidate.selection_score < threshold:
            return
        memory_id = f"m_{len(self.items) + 1:05d}"
        self.items.append(
            MemoryItem(
                memory_id=memory_id,
                question=sample.question,
                answer=candidate.answer,
                trace_text=candidate.render_memory_text(),
                score=candidate.selection_score,
            )
        )

    def retrieve(
        self,
        question: str,
        top_k: int,
        lexical_weight: float,
        dense_weight: float,
        score_threshold: float,
    ) -> List[MemoryItem]:
        if not self.items:
            return []
        documents = [item.as_document() for item in self.items]
        ranked = hybrid_rank(question, documents, top_k, lexical_weight, dense_weight, score_threshold)
        return [self.items[index] for index, _ in ranked]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = path.with_suffix(path.suffix + ".tmp")
        with temporary_path.open("w", encoding="utf-8") as handle:
            json.dump([item.__dict__ for item in self.items], handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)

    def load(self, path: Path) -> None:
        if not path.exists():
            return
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        self.items = [MemoryItem(**item) for item in payload]
