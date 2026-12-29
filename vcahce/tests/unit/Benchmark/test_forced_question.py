"""Question coverage tests for the segmented selector evaluation path."""
import unittest

from benchmarks.selector_tokenizer import forced_question_candidates


class ForcedQuestionTests(unittest.TestCase):
    def test_short_question_fallback(self):
        text = "[对话历史]: Mad Max\n[当前问题]: Is that the original from the 1970's?"
        terms, mask = forced_question_candidates(
            text, lambda s: ["Mad Max"] if "Mad Max" in s else []
        )
        self.assertEqual(terms, ["Mad Max", "original", "1970's"])
        self.assertEqual(mask, [False, True, True])

    def test_history_matches_are_not_question_positions(self):
        terms, mask = forced_question_candidates(
            "art movie\n[当前问题]：movie starts", str.split
        )
        self.assertEqual(terms, ["art", "movie", "movie", "starts"])
        self.assertEqual(mask, [False, False, True, True])

    def test_unfiltered_segmenter_and_negation(self):
        terms, mask = forced_question_candidates(
            "booking\n[当前问题]: Is that not original", str.split
        )
        self.assertEqual(terms, ["booking", "not", "original"])
        self.assertEqual(mask, [False, True, True])

    def test_no_content_word(self):
        self.assertEqual(forced_question_candidates("It", str.split), (["It"], [True]))
        with self.assertRaises(ValueError):
            forced_question_candidates("movie [当前问题]: ...", str.split)
