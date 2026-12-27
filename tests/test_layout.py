from __future__ import annotations

import itertools
import json
import tempfile
import unittest
from pathlib import Path

from pysat.solvers import Solver

from agap_sat.generator import (
    generate_k21_hard_suite,
    generate_k21_layout_replica,
    generate_k21_layout_suite,
    generate_k21_replica,
)
from agap_sat.instance import load_instance
from agap_sat.layout import (
    LayoutMaxSATModel,
    LayoutPBModel,
    LayoutRectModel,
    detect_layout,
    reconstruct_distance,
    solve_flow_layout_sat_mip,
    _parse_external_model,
    _parse_external_status,
)
from agap_sat.model import MaxSATModel


class LayoutEncodingTest(unittest.TestCase):
    def _instance(self, version: int):
        data = (
            generate_k21_replica(5, 4, 1, 3)
            if version == 1
            else generate_k21_layout_replica(5, 4, 1, 3)
        )
        directory = tempfile.TemporaryDirectory()
        path = Path(directory.name) / "instance.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return directory, load_instance(path)

    def test_detector_reconstructs_parallel_and_opposed_layouts(self) -> None:
        for version, expected in ((1, "parallel"), (2, "opposed")):
            directory, instance = self._instance(version)
            self.addCleanup(directory.cleanup)
            layout = detect_layout(instance)
            self.assertTrue(layout.valid)
            self.assertEqual(layout.mode, expected)
            for left, right in itertools.product(instance.gate_ids, repeat=2):
                self.assertEqual(
                    reconstruct_distance(layout, left, right),
                    instance.gate_to_gate[left][right],
                )

    def test_v1_split_stays_frozen_and_v2_has_expanded_test(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            v1 = json.loads(
                generate_k21_hard_suite(root / "v1").read_text(encoding="utf-8")
            )
            v2 = json.loads(
                generate_k21_layout_suite(root / "v2").read_text(encoding="utf-8")
            )
        self.assertEqual(
            tuple(len(v1[name]) for name in ("tuning", "validation", "test")),
            (48, 16, 16),
        )
        self.assertEqual(
            tuple(len(v2[name]) for name in ("tuning", "validation", "test")),
            (48, 16, 96),
        )

    def test_changed_distance_is_rejected(self) -> None:
        data = generate_k21_layout_replica(5, 4, 1, 3)
        data["distances"]["gate_to_gate"]["D1"]["D2"] += 1
        data["distances"]["gate_to_gate"]["D2"]["D1"] += 1
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "changed.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            instance = load_instance(path)
        self.assertFalse(detect_layout(instance).valid)
        model = LayoutRectModel(instance, objective_encoding="auto")
        model.build()
        self.assertEqual(model.actual_encoding, "distance-level")
        fallback = LayoutPBModel(instance, objective_encoding="auto").solve(
            solver="g4", timeout=5
        )
        self.assertEqual(fallback.status, "OPTIMUM")
        self.assertEqual(fallback.objective_encoding, "distance-level")
        self.assertEqual(fallback.selected_route, "distance-level-fallback")

    def test_layout_cost_equals_formula_12_for_every_feasible_assignment(self) -> None:
        for version in (1, 2):
            directory, instance = self._instance(version)
            self.addCleanup(directory.cleanup)
            layout_model = LayoutRectModel(instance)
            formula = layout_model.build()
            domains = [flight.eligible_gates for flight in instance.flights]
            checked = 0
            with Solver(name="g4", bootstrap_with=formula.hard) as solver:
                for choices in itertools.product(*domains):
                    assumptions = [
                        layout_model.x(flight.id, gate)
                        for flight, gate in zip(instance.flights, choices)
                    ]
                    if not solver.solve(assumptions=assumptions):
                        continue
                    model = solver.get_model()
                    assignment = dict(zip(instance.flight_ids, choices))
                    self.assertEqual(
                        layout_model.encoded_cost(model),
                        layout_model.evaluate(assignment).total,
                    )
                    checked += 1
            self.assertGreater(checked, 0)

    def test_layout_maxsat_and_pb_match_pair_encoding(self) -> None:
        for version in (1, 2):
            directory, instance = self._instance(version)
            self.addCleanup(directory.cleanup)
            expected = MaxSATModel(instance).solve().objective.total
            maxsat = LayoutMaxSATModel(instance).solve(solver="g4")
            pb = LayoutPBModel(instance).solve(solver="g4", timeout=10)
            self.assertEqual(maxsat.status, "OPTIMUM")
            self.assertEqual(pb.status, "OPTIMUM")
            self.assertEqual(maxsat.objective.total, expected)
            self.assertEqual(pb.objective.total, expected)

    def test_hybrid_early_proof_preserves_objective_type(self) -> None:
        directory, instance = self._instance(2)
        self.addCleanup(directory.cleanup)
        try:
            solution = solve_flow_layout_sat_mip(
                instance, timeout=5, sat_ratio=0.5, solver="g4",
                pb_engine="pysat", threads=1,
            )
        except Exception as error:
            if "gurobi" in str(error).lower():
                self.skipTest("gurobi is not available")
            raise
        self.assertEqual(solution.status, "OPTIMUM")
        self.assertIsNotNone(solution.objective)
        self.assertIsInstance(solution.objective.total, int)
        self.assertEqual(solution.selected_route, "layout-pb-proof")

    def test_opb_export_has_objective_and_cutoff(self) -> None:
        directory, instance = self._instance(2)
        self.addCleanup(directory.cleanup)
        model = LayoutPBModel(instance)
        incumbent = MaxSATModel(instance).solve().objective.total
        with tempfile.TemporaryDirectory() as output_directory:
            path = Path(output_directory) / "layout.opb"
            model.export_opb(path, incumbent - 1)
            text = path.read_text(encoding="ascii")
        self.assertIn("min:", text)
        self.assertRegex(text, r"-\d+ x\d+.* >= -\d+ ;")
        self.assertTrue(text.startswith("* #variable="))

    def test_external_solver_output_parsers(self) -> None:
        exact = "o 123\ns OPTIMUM FOUND\nv 2 5 9\n"
        uwr = "s SATISFIABLE\nv x1 -x2 x4 0\n"
        self.assertEqual(_parse_external_status(exact), "OPTIMUM")
        self.assertEqual(_parse_external_model(exact), [2, 5, 9])
        self.assertEqual(_parse_external_status(uwr), "SATISFIABLE")
        self.assertEqual(_parse_external_model(uwr), [1, -2, 4])


if __name__ == "__main__":
    unittest.main()
