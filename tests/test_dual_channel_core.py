from __future__ import annotations

import unittest

from skillevomedvqa.config import BankingConfig, PseudoLabelConfig, RetrievalConfig, SemanticEncoderConfig
from skillevomedvqa.extractor import RuleBasedSkillExtractor
from skillevomedvqa.grader import SkillAwareGrader
from skillevomedvqa.pseudo_label import select_pseudo_label, select_pseudo_label_with_confidence, select_pseudo_label_with_encoder
from skillevomedvqa.retrieval import retrieve_skills
from skillevomedvqa.rewards import canonical_answer, compute_reward_breakdowns, exact_match
from skillevomedvqa.schema import SkillArtifact
from skillevomedvqa.semantic_encoder import SemanticEncoder
from skillevomedvqa.skill_bank import SkillBank
from skillevomedvqa.taxonomy import build_query_profile
from skillevomedvqa.types import CandidateTrace, MedicalVQASample


def _build_sample() -> MedicalVQASample:
    return MedicalVQASample(
        sample_id="m_001",
        dataset_name="mock",
        split="test",
        question="What imaging modality is shown?",
        answer="x-ray",
        image=None,
        question_type="open",
        metadata={"modality": "x-ray", "content_type": "modality"},
    )


class DualChannelCoreTest(unittest.TestCase):
    def test_semantic_pseudo_label_selection(self) -> None:
        encoder = SemanticEncoder(SemanticEncoderConfig(backend="tfidf"))
        best_index, label, scores = select_pseudo_label_with_encoder(
            ["x-ray", "radiograph", "mri"],
            encoder,
        )
        self.assertIn(best_index, {0, 1})
        self.assertIn(label, {"x-ray", "radiograph"})
        self.assertEqual(len(scores), 3)

    def test_pseudo_label_selection_handles_tokenless_answers(self) -> None:
        encoder = SemanticEncoder(SemanticEncoderConfig(backend="tfidf"))
        best_index, label, scores = select_pseudo_label_with_encoder(
            [".", "!", "a"],
            encoder,
        )
        self.assertIn(best_index, {0, 1, 2})
        self.assertIn(label, {".", "!", "a"})
        self.assertEqual(len(scores), 3)

        best_index, label, scores = select_pseudo_label([".", "!", ""])
        self.assertIn(best_index, {0, 1, 2})
        self.assertIn(label, {".", "!", "<empty>"})
        self.assertEqual(len(scores), 3)

    def test_pseudo_label_confidence_votes(self) -> None:
        profile = build_query_profile(
            MedicalVQASample(
                sample_id="m_002",
                dataset_name="mock",
                split="test",
                question="Are there abnormalities in this image?",
                answer="yes",
                image=None,
                question_type="closed",
                metadata={"content_type": "abnormality"},
            )
        )
        high = select_pseudo_label_with_confidence(
            ["Yes", "Yes, abnormalities are present.", "Yes", "No"],
            profile,
            PseudoLabelConfig(),
            encoder=SemanticEncoder(SemanticEncoderConfig(backend="tfidf")),
        )
        low = select_pseudo_label_with_confidence(
            ["Yes", "Yes, abnormalities are present.", "No", "No abnormalities detected."],
            profile,
            PseudoLabelConfig(),
            encoder=SemanticEncoder(SemanticEncoderConfig(backend="tfidf")),
        )
        self.assertTrue(high.high_confidence)
        self.assertFalse(low.high_confidence)
        self.assertEqual(high.top_count, 3)
        self.assertEqual(low.top_count, 2)

    def test_dense_reward_with_skill_terms(self) -> None:
        sample = _build_sample()
        profile = build_query_profile(sample)
        extractor = RuleBasedSkillExtractor()
        candidate = CandidateTrace(
            candidate_id="cand_00",
            trace_text="Reasoning: visible chest radiograph\nFinal Answer: x-ray",
            answer="x-ray",
            reasoning="visible chest radiograph",
            selection_score=0.8,
        )
        skill = extractor.extract(sample, candidate, profile)
        rewards = compute_reward_breakdowns(
            ["x-ray", "mri"],
            "x-ray",
            "open",
            alpha=0.5,
            beta=0.25,
            skills=[skill],
            adherence_reward_weight=0.1,
            violation_penalty=0.1,
            semantic_encoder=SemanticEncoder(SemanticEncoderConfig(backend="tfidf")),
        )
        self.assertGreater(rewards[0]["total"], rewards[1]["total"])
        self.assertIn("skill_adherence", rewards[0])
        self.assertIn("format", rewards[0])

    def test_answer_canonicalization_matches_benchmark_style(self) -> None:
        self.assertEqual(canonical_answer("The largest organ in the image is the lung.", "open"), "lung")
        self.assertEqual(canonical_answer("MRI (Magnetic Resonance Imaging) is the modality used.", "open"), "mri")
        self.assertEqual(canonical_answer("Yes, the picture contains liver.", "closed"), "yes")
        self.assertEqual(exact_match("Thorax", "Chest", "open"), 1.0)

    def test_multilingual_and_content_aware_answers(self) -> None:
        self.assertEqual(canonical_answer("是的", "closed", answer_style="yes_no"), "yes")
        self.assertEqual(canonical_answer("不包含", "closed", answer_style="yes_no"), "no")
        self.assertEqual(canonical_answer("肝脏", "closed", answer_style="short_phrase"), "liver")
        self.assertEqual(
            exact_match(
                "Normal lungs without pathology",
                "Lung Cancer",
                "open",
                answer_style="short_phrase",
                content_type="abnormality",
            ),
            0.0,
        )
        self.assertEqual(
            exact_match(
                "Right lung",
                "Left Lung, Right",
                "open",
                answer_style="short_phrase",
                content_type="position",
            ),
            0.0,
        )

    def test_skill_bank_merge_keeps_new_schema_fields(self) -> None:
        sample = _build_sample()
        profile = build_query_profile(sample)
        extractor = RuleBasedSkillExtractor()
        grader = SkillAwareGrader(BankingConfig())
        bank = SkillBank(BankingConfig())

        first = CandidateTrace(
            candidate_id="cand_00",
            trace_text="Reasoning: visible modality\nFinal Answer: x-ray",
            answer="x-ray",
            reasoning="visible modality",
            selection_score=0.9,
            advantage=0.2,
        )
        second = CandidateTrace(
            candidate_id="cand_01",
            trace_text="Reasoning: radiograph appearance\nFinal Answer: radiograph",
            answer="radiograph",
            reasoning="radiograph appearance",
            selection_score=0.85,
            advantage=0.3,
        )
        first_skill = extractor.extract(sample, first, profile)
        bank.skills.append(first_skill)
        second_skill = extractor.extract(sample, second, profile)
        grade = grader.grade(second_skill, sample, second, bank.skills)
        bank.apply_grade(second_skill, grade)

        merged: SkillArtifact = bank.skills[0]
        self.assertTrue(merged.conditions)
        self.assertTrue(merged.reasoning_rules)
        self.assertTrue(merged.answer_policy)

    def test_retrieval_requires_metadata_alignment(self) -> None:
        profile = build_query_profile(_build_sample())
        self.assertEqual(profile.content_type_hint, "modality")
        self.assertIsNone(profile.modality_hint)
        good_skill = SkillArtifact(
            skill_id="skill-good",
            family_key="visual_grounding|modality_identification|qtype=open|modality=x ray|content=modality",
            name="Good Skill",
            category="Visual Grounding",
            sub_category="Modality Identification",
            description="Identify x-ray modality.",
            conditions=["question_type=open", "answer_style=short_phrase", "content=modality", "modality=x-ray"],
            evidence_cues=["modality resembles x ray"],
            reasoning_rules=["Identify modality."],
            answer_policy=["Prefer one short sentence."],
            negative_rules=["Do not hallucinate."],
        )
        bad_skill = SkillArtifact(
            skill_id="skill-bad",
            family_key="visual_grounding|modality_identification|qtype=closed|modality=ct|content=modality",
            name="Bad Skill",
            category="Visual Grounding",
            sub_category="Modality Identification",
            description="Identify ct modality.",
            conditions=["question_type=closed", "answer_style=yes_no", "content=modality", "modality=ct"],
            evidence_cues=["modality resembles ct"],
            reasoning_rules=["Answer yes or no."],
            answer_policy=["Prefer one short sentence."],
            negative_rules=["Do not hallucinate."],
        )
        ranked = retrieve_skills(
            [bad_skill, good_skill],
            _build_sample().question,
            profile,
            RetrievalConfig(),
            semantic_encoder=SemanticEncoder(SemanticEncoderConfig(backend="tfidf")),
        )
        self.assertEqual(len(ranked), 1)
        self.assertEqual(ranked[0][0].skill_id, "skill-good")

    def test_retrieval_rejects_wrong_content_type(self) -> None:
        sample = _build_sample()
        profile = build_query_profile(sample)
        wrong_content = SkillArtifact(
            skill_id="skill-position",
            family_key="visual_grounding|attribute_assessment|qtype=open|modality=x ray|content=position",
            name="Position Skill",
            category="Visual Grounding",
            sub_category="Attribute Assessment",
            description="Answer body region questions.",
            conditions=["question_type=open", "answer_style=short_phrase", "content=position", "modality=x-ray"],
            evidence_cues=["body region"],
            reasoning_rules=["Identify body region."],
            answer_policy=["Return one anatomical region or body part only."],
            negative_rules=["Do not answer modality."],
        )
        ranked = retrieve_skills(
            [wrong_content],
            sample.question,
            profile,
            RetrievalConfig(),
            semantic_encoder=SemanticEncoder(SemanticEncoderConfig(backend="tfidf")),
        )
        self.assertEqual(ranked, [])


if __name__ == "__main__":
    unittest.main()
