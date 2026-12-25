import unittest

from src.light_novel_models import (
    AnalysisResult,
    CATEGORY_DIALOGUE,
    CATEGORY_MONOLOGUE,
    CATEGORY_NARRATION,
    CATEGORY_NO_TRANSLATE,
    CATEGORY_SFX,
    Segment,
)
from src.light_novel_rules import (
    classify_segment_rule,
    classify_segments_rules,
    categories_for_function,
    qa_rules,
    review_names_rules,
    select_ambiguous_for_rules_ai,
    select_sample,
    select_segments_containing_terms,
)


def make_segment(segment_id, text, chapter=0, category=CATEGORY_NARRATION):
    return Segment(
        id=segment_id,
        chapter_index=chapter,
        source_text=text,
        category=category,
    )


class ClassificationRulesTests(unittest.TestCase):
    def test_dialogue_and_monologue(self):
        self.assertEqual(classify_segment_rule("「待ってくれ！」"), CATEGORY_DIALOGUE)
        self.assertEqual(classify_segment_rule("『お前は誰だ』"), CATEGORY_DIALOGUE)
        self.assertEqual(classify_segment_rule("「待って」"), CATEGORY_DIALOGUE)
        self.assertEqual(classify_segment_rule("（本当にそれでいいのか）"), CATEGORY_MONOLOGUE)

    def test_narration_sfx_and_no_translate(self):
        self.assertEqual(
            classify_segment_rule("彼女は静かに窓の外を見つめていた。"),
            CATEGORY_NARRATION,
        )
        self.assertEqual(classify_segment_rule("ドキドキ"), CATEGORY_SFX)
        self.assertEqual(classify_segment_rule("……！？"), CATEGORY_NO_TRANSLATE)
        self.assertEqual(classify_segment_rule(""), CATEGORY_NO_TRANSLATE)

    def test_classification_does_not_mutate_segments(self):
        segments = [make_segment(0, "「はい」"), make_segment(1, "窓の外。")]
        mapping = classify_segments_rules(segments)
        self.assertEqual(mapping, {0: CATEGORY_DIALOGUE, 1: CATEGORY_NARRATION})
        self.assertEqual(segments[0].category, CATEGORY_NARRATION)

    def test_categories_map_to_translation_functions(self):
        self.assertEqual(categories_for_function(CATEGORY_DIALOGUE), "voice")
        self.assertEqual(categories_for_function(CATEGORY_MONOLOGUE), "voice")
        self.assertEqual(categories_for_function(CATEGORY_NARRATION), "narration")
        self.assertEqual(categories_for_function(CATEGORY_SFX), "narration")
        self.assertIsNone(categories_for_function(CATEGORY_NO_TRANSLATE))

    def test_ambiguous_selection_is_limited_and_only_considers_narration(self):
        segments = [
            make_segment(0, "「これは会話」"),
            make_segment(1, "彼は歩いた。"),
            make_segment(2, "彼は歩いていた。"),
            make_segment(3, "彼は歩き続けていた。"),
            make_segment(4, "彼は歩き続けていた。"),
            make_segment(5, "俺は知らない。"),
            make_segment(6, "…"),
            make_segment(7, "長い長い文章が続く。"),
            make_segment(8, "長い長い文章が続く。"),
            make_segment(9, "長い長い文章が続く。"),
        ]
        selected = select_ambiguous_for_rules_ai(segments)
        self.assertLessEqual(len(selected), 3)
        self.assertTrue(selected)
        for seg in selected:
            self.assertEqual(classify_segment_rule(seg.source_text), CATEGORY_NARRATION)
        self.assertNotIn(0, [seg.id for seg in selected])

    def test_no_ambiguous_candidates_when_all_are_clear(self):
        segments = [make_segment(0, "「はい」"), make_segment(1, "「いいえ」")]
        self.assertEqual(select_ambiguous_for_rules_ai(segments), [])


class NameReviewRulesTests(unittest.TestCase):
    def setUp(self):
        self.analysis = AnalysisResult(
            characters=[
                {"source_name": "アリス", "target_name": "Alice"},
            ],
            glossary=[{"source": "魔導書", "target": "grimorio"}],
        )

    def test_flags_missing_target_term(self):
        segment = make_segment(0, "アリスは魔導書を開いた。")
        segment.translation = "Alice abrió el libro."
        findings = review_names_rules([segment], self.analysis)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0].code, "glossary_target_missing")
        self.assertIn("grimorio", findings[0].message)

    def test_no_flag_when_terms_present(self):
        segment = make_segment(0, "アリスは魔導書を開いた。")
        segment.translation = "Alice abrió el grimorio."
        self.assertEqual(review_names_rules([segment], self.analysis), [])

    def test_segments_containing_terms_are_limited(self):
        segments = []
        for i in range(10):
            seg = make_segment(i, "アリスは魔導書を開いた。")
            seg.translation = "Alice abrió el grimorio."
            segments.append(seg)
        selected = select_segments_containing_terms(segments, self.analysis)
        self.assertEqual(len(selected), 2)


class QARulesTests(unittest.TestCase):
    def test_missing_translation_is_error(self):
        segments = [make_segment(0, "彼は歩いた。")]
        findings = qa_rules(segments, source_language="Japanese")
        self.assertTrue(any(f.code == "missing_translation" for f in findings))
        self.assertTrue(all(f.severity == "error" for f in findings))

    def test_unchanged_and_residual_japanese_are_flagged(self):
        same = make_segment(0, "彼は静かに長い道を歩いていた。")
        same.translation = "彼は静かに長い道を歩いていた。"
        findings = qa_rules([same], source_language="Japanese")
        self.assertTrue(any(f.code == "unchanged_text" for f in findings))
        self.assertTrue(any(f.code == "residual_japanese" for f in findings))

    def test_clean_translation_has_no_findings(self):
        segment = make_segment(0, "彼は静かに歩いた。")
        segment.translation = "Él caminó en silencio."
        self.assertEqual(qa_rules([segment], source_language="Japanese"), [])

    def test_japanese_label_from_gui_is_recognized(self):
        segment = make_segment(0, "彼は静かに長い道を歩いていた。")
        segment.translation = "彼は静かに長い道を歩いていた。"
        findings = qa_rules([segment], source_language="日本語 (JA)")
        codes = {finding.code for finding in findings}
        self.assertIn("residual_japanese", codes)
        self.assertIn("unchanged_text", codes)

    def test_sample_is_deterministic_and_includes_endpoints(self):
        segments = [make_segment(i, "texto") for i in range(10)]
        sample = select_sample(segments, share=0.2)
        self.assertEqual(len(sample), 2)
        self.assertEqual(sample[0].id, 0)
        self.assertEqual(sample[-1].id, 9)
        self.assertEqual([s.id for s in sample], [s.id for s in select_sample(segments, 0.2)])


if __name__ == "__main__":
    unittest.main()
