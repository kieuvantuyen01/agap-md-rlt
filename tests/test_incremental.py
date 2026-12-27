from __future__ import annotations

import itertools
import unittest
from pathlib import Path

from pysat.formula import IDPool
from pysat.solvers import Solver

from agap_sat import IncrementalSATModel, MaxSATModel, load_instance
from agap_sat.incremental import _WeightedBDDEncoder


ROOT = Path(__file__).resolve().parents[1]


class WeightedBDDEncoderTest(unittest.TestCase):
    def test_all_assignments_match_weighted_sum(self) -> None:
        weights = [2, 3, 5, 7]
        for bound in range(sum(weights) + 1):
            pool = IDPool()
            literals = [pool.id(f"x::{index}") for index in range(len(weights))]
            clauses = _WeightedBDDEncoder(
                pool, literals, weights, f"test::{bound}"
            ).encode(bound)
            with Solver(name="g3", bootstrap_with=clauses) as solver:
                for values in itertools.product((False, True), repeat=len(weights)):
                    assumptions = [
                        literal if value else -literal
                        for literal, value in zip(literals, values)
                    ]
                    expected = sum(
                        weight for weight, value in zip(weights, values) if value
                    ) <= bound
                    self.assertEqual(solver.solve(assumptions=assumptions), expected)


class IncrementalSATModelTest(unittest.TestCase):
    def setUp(self) -> None:
        instance = load_instance(ROOT / "examples" / "toy_formula12.json")
        self.instance = instance.__class__(
            **{**instance.__dict__, "remote_limit": None}
        )

    def test_binary_and_linear_match_maxsat(self) -> None:
        expected = MaxSATModel(self.instance).solve().objective.total

        for search in ("binary", "linear"):
            with self.subTest(search=search):
                result = IncrementalSATModel(self.instance).solve(search=search)
                self.assertEqual(result.status, "OPTIMUM")
                self.assertEqual(result.objective.total, expected)
                self.assertEqual(result.lower_bound, expected)
                self.assertEqual(result.upper_bound, expected)
                self.assertTrue(any(attempt.satisfiable for attempt in result.attempts))
                self.assertTrue(any(not attempt.satisfiable for attempt in result.attempts))

    def test_karsu_profile_keeps_exact_remote_count(self) -> None:
        instance = load_instance(ROOT / "examples" / "toy_karsu2021.json")
        result = IncrementalSATModel(instance).solve(search="binary")

        self.assertEqual(result.status, "OPTIMUM")
        self.assertEqual(
            sum(gate == "APRON" for gate in result.assignments.values()),
            instance.remote_limit,
        )
        self.assertEqual(
            result.objective.total,
            MaxSATModel(instance).solve().objective.total,
        )

    def test_invalid_search_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "binary.*linear"):
            IncrementalSATModel(self.instance).solve(search="unknown")


if __name__ == "__main__":
    unittest.main()
