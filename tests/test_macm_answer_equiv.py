"""CPU-only tests for MACM mathematical answer grading.

Load the actual metric module without initializing the benchmark's DSPy
model program. These files have no model/API dependencies.
"""
from itertools import permutations
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest

PACKAGE = "_macm_metric_test"
ROOT = Path(__file__).resolve().parents[1]
MATH_DIR = ROOT / "agentgrad_artifact" / "benchmarks" / "MACM_math"


def load_metric():
    package = ModuleType(PACKAGE)
    package.__path__ = [str(MATH_DIR)]
    sys.modules[PACKAGE] = package
    spec = importlib.util.spec_from_file_location(
        f"{PACKAGE}.metric", MATH_DIR / "metric.py"
    )
    metric = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = metric
    spec.loader.exec_module(metric)
    return metric


metric = load_metric()


class AnswerEquivalenceTests(unittest.TestCase):
    def assert_grade(self, pred, gold, expected):
        self.assertEqual(
            metric.answer_match(SimpleNamespace(answer=gold),
                                SimpleNamespace(final_answer=pred)),
            float(expected),
        )

    def test_ordered_pairs_and_triples(self):
        for pred, gold in (
            ("(6,-1)", "(-1,6)"),
            ("(3,9)", "(9,3)"),
            ("(35,7,21)", "(7,21,35)"),
            ("6,-1", "(-1,6)"),
            ("(2,1)", "1,2"),
        ):
            with self.subTest(pred=pred, gold=gold):
                self.assert_grade(pred, gold, False)

    def test_preserves_interval_type_and_order(self):
        for pred, gold in (
            ("(2,1)", "(1,2)"),
            ("[2,1]", "[1,2]"),
            ("[1,2)", "(1,2]"),
            ("[1,2]", "(1,2)"),
            ("{1,2}", "(1,2)"),
        ):
            with self.subTest(pred=pred, gold=gold):
                self.assert_grade(pred, gold, False)

    def test_same_order_and_output_formatting(self):
        for pred, gold in (
            ("Final answer: (-1, 6).", "(-1,6)"),
            ("(2, 4)", "2,4"),
            ("2,4", "(2, 4)"),
            (r"\boxed{\left( -\frac{5}{3}, \frac{2}{3} \right)}",
             r"(-\dfrac{5}{3},\tfrac{2}{3})"),
            ("[1,2)", "[1, 2)"),
        ):
            with self.subTest(pred=pred, gold=gold):
                self.assert_grade(pred, gold, True)

    def test_unordered_sets_and_bare_lists(self):
        for pred, gold in (
            ("4,6,14,15", "15,6,4,14"),
            ("{1,2,3}", "{3,1,2}"),
            (r"\left\{1,2,3\right\}", r"\{3,1,2\}"),
            ("{1,2}", "2,1"),
        ):
            with self.subTest(pred=pred, gold=gold):
                self.assert_grade(pred, gold, True)
        self.assert_grade("1,2,2", "1,1,2", False)

    def test_nested_expressions_not_split_into_independent_fields(self):
        self.assert_grade("((3,4),(1,2))", "((1,2),(3,4))", False)
        self.assert_grade("((1,2),(3,4))", "((1,2),(3,4))", True)
        self.assert_grade("1,,2", "1,2", False)

    def test_numeric_scalar_controls(self):
        for pred, gold, expected in (
            ("0.5", r"$\frac{1}{2}$", True),
            ("(0.5)", r"\dfrac{1}{2}", True),
            ("1/3", "0.333333333", True),
            ("0.75", "1/2", False),
            ("3", "3.", True),
            ("", "", False),
            ("()", "()", False),
        ):
            with self.subTest(pred=pred, gold=gold):
                self.assert_grade(pred, gold, expected)

    def test_actual_metric_raw_answer_fallback(self):
        gold = SimpleNamespace(answer="(7,9)")
        self.assertEqual(metric.answer_match(
            gold, SimpleNamespace(raw_answer=r"Reasoning. \boxed{(9,7)}")), 0.0)
        self.assertEqual(metric.answer_match(
            gold, SimpleNamespace(raw_answer=r"Reasoning. \boxed{(7,9)}")), 1.0)

    def test_ordinal_permutation_oracle(self):
        # Tuple order must agree exactly across all 24 permutations.
        gold_values = (-2, 1, 4, 8)
        gold = str(gold_values)
        for values in permutations(gold_values):
            with self.subTest(values=values):
                self.assert_grade(str(values), gold, values == gold_values)


if __name__ == "__main__":
    unittest.main()
