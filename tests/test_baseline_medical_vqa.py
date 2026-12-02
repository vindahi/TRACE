from __future__ import annotations

import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
BASELINE_ROOT = REPO_ROOT / "baseline"
MEMP_ROOT = BASELINE_ROOT / "MemP-main"
SKILLRL_ROOT = BASELINE_ROOT / "SkillRL-main"
ADDED_PATHS = []
for path in (BASELINE_ROOT, MEMP_ROOT / "ProcedureMem", SKILLRL_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
        ADDED_PATHS.append(str(path))

from medical_vqa_common import DATASET_PRESETS, load_manifest, parse_answer
from medical_vqa_memory import MedicalProceduralMemory, ProcedureDocument
from agent_system.memory.skills_only_memory import SkillsOnlyMemory
from medical_vqa.skill_bank import MedicalSkillBankBuilder
from medical_vqa_common import MockBackend

for path in ADDED_PATHS:
    sys.path.remove(path)


def test_both_dataset_presets_resolve_images() -> None:
    for preset in DATASET_PRESETS.values():
        coldstart = load_manifest(REPO_ROOT / preset.coldstart_manifest, preset.name, limit=1)
        evaluation = load_manifest(REPO_ROOT / preset.eval_manifest, preset.name, limit=1)
        assert Path(coldstart[0].image).is_file()
        assert Path(evaluation[0].image).is_file()


def test_answer_parser_handles_qwen_format_and_thinking() -> None:
    answer, reasoning = parse_answer(
        "<think>hidden scratchpad</think>\nReasoning: visible CT attenuation.\nFinal Answer: CT"
    )
    assert answer == "CT"
    assert "hidden" not in reasoning
    assert "visible CT" in reasoning

    answer, reasoning = parse_answer("Final Answer: no\nReasoning: This is a radiograph, not MRI.")
    assert answer == "no"
    assert reasoning == "This is a radiograph, not MRI."


def test_memp_retrieval_and_usage_pruning() -> None:
    memory = MedicalProceduralMemory(retrieve_num=1, prune_after_hits=3, prune_success_rate=0.5)
    memory.extend(
        [
            ProcedureDocument("proc_1", "a", "What imaging modality is shown?", "Inspect modality cues."),
            ProcedureDocument("proc_2", "b", "How many kidneys are visible?", "Count each kidney once."),
        ]
    )
    retrieved = memory.retrieve("Which modality was used for this scan?")
    assert retrieved[0][0].memory_id == "proc_1"
    for _ in range(3):
        removed = memory.update_usage(["proc_1"], succeeded=False)
    assert removed == ["proc_1"]
    assert len(memory) == 1


def test_skillrl_routes_medical_content_type(tmp_path: Path) -> None:
    bank = {
        "general_skills": [],
        "task_specific_skills": {
            "modality": [{"skill_id": "mod_001", "title": "M", "principle": "Inspect scan cues."}],
            "organ": [{"skill_id": "org_001", "title": "O", "principle": "Inspect anatomy."}],
            "other": [],
        },
        "common_mistakes": [],
    }
    path = tmp_path / "skills.json"
    path.write_text(json.dumps(bank), encoding="utf-8")
    memory = SkillsOnlyMemory(str(path), task_specific_top_k=1)
    retrieved = memory.retrieve("content_type=organ Which organ is visible?", top_k=1)
    assert retrieved["task_type"] == "organ"
    assert retrieved["task_specific_skills"][0]["skill_id"] == "org_001"


def test_skillrl_template_builder_uses_manifest_categories() -> None:
    preset = DATASET_PRESETS["vqarad"]
    samples = load_manifest(REPO_ROOT / preset.coldstart_manifest, preset.name, limit=4)
    bank, traces = MedicalSkillBankBuilder(MockBackend(), build_mode="template").build(samples)
    categories = {trace["category"] for trace in traces}
    assert categories
    assert categories.issubset(bank["task_specific_skills"])
    assert "position" in bank["task_specific_skills"]
    assert len(bank["general_skills"]) == 3
