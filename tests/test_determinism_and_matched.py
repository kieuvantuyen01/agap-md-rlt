"""Tests for deterministic constraint ordering (A10 / R2-M3) and matched-start controls (R2-M1)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from importlib.util import find_spec

from agap_sat.bounds import compute_bound_report
from agap_sat.instance import load_instance
from agap_sat.metric_rlt import (
    analyze_distance_structure,
    generate_zone_warm_start,
    solve_gate_class_flow_mip,
    solve_metric_rlt_mip,
)
from agap_sat.mip import GurobiMIPModel, MIPUnavailable
from agap_sat.model import MaxSATModel


ROOT = Path(__file__).resolve().parents[1]


def _make_small_k21_positive_apron_dict() -> dict:
    """Self-contained positive-apron karsu2021 instance with multiple overlapping cliques."""
    # 2 domestic gates (D1, D2), 2 international gates (I1, I2), 1 apron (A0)
    # 8 flights in D with multiple peak cliques of size > 2 so apron_clique rows exist!
    gates = [
        {"id": "D1", "terminal": "domestic", "unlimited": False},
        {"id": "D2", "terminal": "domestic", "unlimited": False},
        {"id": "I1", "terminal": "international", "unlimited": False},
        {"id": "I2", "terminal": "international", "unlimited": False},
        {"id": "A0", "terminal": None, "unlimited": True},
    ]
    dom_elig = ["D1", "D2", "A0"]
    intl_elig = ["I1", "I2", "A0"]
    flights = [
        # Peak 1 around t=10..30 (4 flights -> exceeds 2 gates)
        {"id": "F01", "arrival": 0, "departure": 30, "terminal": "domestic", "arriving_passengers": 10, "departing_passengers": 10, "eligible_gates": dom_elig},
        {"id": "F02", "arrival": 5, "departure": 35, "terminal": "domestic", "arriving_passengers": 12, "departing_passengers": 8, "eligible_gates": dom_elig},
        {"id": "F03", "arrival": 10, "departure": 40, "terminal": "domestic", "arriving_passengers": 8, "departing_passengers": 12, "eligible_gates": dom_elig},
        {"id": "F04", "arrival": 15, "departure": 45, "terminal": "domestic", "arriving_passengers": 15, "departing_passengers": 5, "eligible_gates": dom_elig},
        # Peak 2 around t=50..80 (4 flights -> exceeds 2 gates, distinct maximal clique!)
        {"id": "F05", "arrival": 50, "departure": 80, "terminal": "domestic", "arriving_passengers": 11, "departing_passengers": 9, "eligible_gates": dom_elig},
        {"id": "F06", "arrival": 55, "departure": 85, "terminal": "domestic", "arriving_passengers": 7, "departing_passengers": 13, "eligible_gates": dom_elig},
        {"id": "F07", "arrival": 60, "departure": 90, "terminal": "domestic", "arriving_passengers": 9, "departing_passengers": 11, "eligible_gates": dom_elig},
        {"id": "F08", "arrival": 65, "departure": 95, "terminal": "domestic", "arriving_passengers": 14, "departing_passengers": 6, "eligible_gates": dom_elig},
        # Peak 3 around t=100..130 (3 flights -> exceeds 2 gates, 3rd maximal clique!)
        {"id": "F09", "arrival": 100, "departure": 130, "terminal": "domestic", "arriving_passengers": 10, "departing_passengers": 10, "eligible_gates": dom_elig},
        {"id": "F10", "arrival": 105, "departure": 135, "terminal": "domestic", "arriving_passengers": 10, "departing_passengers": 10, "eligible_gates": dom_elig},
        {"id": "F11", "arrival": 110, "departure": 140, "terminal": "domestic", "arriving_passengers": 10, "departing_passengers": 10, "eligible_gates": dom_elig},
        # International peak (3 flights -> exceeds 2 gates)
        {"id": "F12", "arrival": 10, "departure": 40, "terminal": "international", "arriving_passengers": 9, "departing_passengers": 9, "eligible_gates": intl_elig},
        {"id": "F13", "arrival": 15, "departure": 45, "terminal": "international", "arriving_passengers": 11, "departing_passengers": 8, "eligible_gates": intl_elig},
        {"id": "F14", "arrival": 20, "departure": 50, "terminal": "international", "arriving_passengers": 7, "departing_passengers": 12, "eligible_gates": intl_elig},
    ]
    g_ids = ["D1", "D2", "I1", "I2", "A0"]
    ed = {"D1": 10, "D2": 20, "I1": 10, "I2": 20, "A0": 100}
    d_gg = {
        "D1": {"D1": 0, "D2": 10, "I1": 30, "I2": 40, "A0": 100},
        "D2": {"D1": 10, "D2": 0, "I1": 40, "I2": 30, "A0": 100},
        "I1": {"D1": 30, "D2": 40, "I1": 0, "I2": 10, "A0": 100},
        "I2": {"D1": 40, "D2": 30, "I1": 10, "I2": 0, "A0": 100},
        "A0": {"D1": 100, "D2": 100, "I1": 100, "I2": 100, "A0": 0},
    }
    transfers = [
        {"from": "F01", "to": "F02", "passengers": 4},
        {"from": "F02", "to": "F05", "passengers": 6},
        {"from": "F05", "to": "F09", "passengers": 5},
        {"from": "F03", "to": "F12", "passengers": 3},
        {"from": "F12", "to": "F13", "passengers": 5},
    ]
    return {
        "name": "small_k21_det_test",
        "profile": "karsu2021",
        "buffer": 0,
        "remote_gates": ["A0"],
        "remote_limit": 6,
        "gates": gates,
        "flights": flights,
        "distances": {
            "terminal_to_gate": ed,
            "gate_to_terminal": ed,
            "gate_to_gate": d_gg,
        },
        "transfer_passengers": transfers,
    }


class DeterminismAndMatchedControlTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("gurobipy"), "requires the optional Gurobi dependency")
    def test_fc_apron_clique_order_invariant_across_pythonhashseed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Path(tmp) / "k21_det.json"
            fixture.write_text(
                json.dumps(_make_small_k21_positive_apron_dict()), encoding="utf-8"
            )
            probe_code = f"""
import json
from agap_sat.instance import load_instance
from agap_sat.mip import GurobiMIPModel

inst = load_instance({str(fixture)!r})
sol = GurobiMIPModel(inst).solve(
    timeout=10.0,
    threads=1,
    seed=1,
    flow_fixed=True,
    formulation="passenger-flow",
    conflict_form="clique",
)
print(json.dumps({{
    "fp": sol.model_fingerprint,
    "vars": sol.variables,
    "constrs": sol.constraints,
    "ub": sol.upper_bound,
}}))
"""
            outputs = []
            for hseed in ("1", "2", "42"):
                env = dict(os.environ)
                env["PYTHONHASHSEED"] = hseed
                env["PYTHONPATH"] = str(ROOT / "src")
                proc = subprocess.run(
                    [sys.executable, "-c", probe_code],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                outputs.append(json.loads(proc.stdout.strip().splitlines()[-1]))
            self.assertEqual(outputs[0]["fp"], outputs[1]["fp"])
            self.assertEqual(outputs[0]["fp"], outputs[2]["fp"])
            self.assertIsNotNone(outputs[0]["fp"])
            self.assertEqual(outputs[0]["vars"], outputs[1]["vars"])
            self.assertEqual(outputs[0]["constrs"], outputs[1]["constrs"])
            self.assertEqual(outputs[0]["ub"], outputs[1]["ub"])

    def test_zero_remote_fc_skips_phase_r_and_accepts_warm_start(self) -> None:
        payload = {
            "name": "zero_remote_zone_test",
            "profile": "generalized",
            "buffer": 0,
            "remote_gates": [],
            "gates": [
                {"id": "G1", "terminal": "T1", "unlimited": False},
                {"id": "G2", "terminal": "T1", "unlimited": False},
                {"id": "G3", "terminal": "T1", "unlimited": False},
                {"id": "G4", "terminal": "T1", "unlimited": False},
            ],
            "flights": [
                {"id": "F1", "arrival": 0, "departure": 30, "terminal": "T1",
                 "arriving_passengers": 10, "departing_passengers": 15,
                 "eligible_gates": ["G1", "G2", "G3", "G4"]},
                {"id": "F2", "arrival": 10, "departure": 40, "terminal": "T1",
                 "arriving_passengers": 12, "departing_passengers": 8,
                 "eligible_gates": ["G1", "G2", "G3", "G4"]},
                {"id": "F3", "arrival": 20, "departure": 50, "terminal": "T1",
                 "arriving_passengers": 5, "departing_passengers": 20,
                 "eligible_gates": ["G1", "G2", "G3", "G4"]},
                {"id": "F4", "arrival": 25, "departure": 55, "terminal": "T1",
                 "arriving_passengers": 15, "departing_passengers": 10,
                 "eligible_gates": ["G1", "G2", "G3", "G4"]},
            ],
            "distances": {
                "terminal_to_gate": {"G1": 10, "G2": 10, "G3": 40, "G4": 40},
                "gate_to_terminal": {"G1": 10, "G2": 10, "G3": 40, "G4": 40},
                "gate_to_gate": {
                    "G1": {"G1": 20, "G2": 20, "G3": 50, "G4": 50},
                    "G2": {"G1": 20, "G2": 20, "G3": 50, "G4": 50},
                    "G3": {"G1": 50, "G2": 50, "G3": 70, "G4": 70},
                    "G4": {"G1": 50, "G2": 50, "G3": 70, "G4": 70},
                },
            },
            "transfer_passengers": [
                {"from": "F1", "to": "F2", "passengers": 5},
                {"from": "F2", "to": "F3", "passengers": 7},
                {"from": "F3", "to": "F4", "passengers": 4},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "zero_rem.json"
            p.write_text(json.dumps(payload), encoding="utf-8")
            inst = load_instance(p)
        lb = compute_bound_report(inst).walking_lb
        ev = MaxSATModel(inst)
        try:
            ws = {"F1": "G1", "F2": "G2", "F3": "G3", "F4": "G4"}
            sol_fc = GurobiMIPModel(inst).solve(
                timeout=10.0,
                threads=1,
                seed=1,
                flow_fixed=False,
                formulation="passenger-flow",
                conflict_form="clique",
                walking_lower_bound=lb,
                warm_start=ws,
            )
            self.assertEqual(sol_fc.status, "OPTIMUM")
            self.assertEqual(sol_fc.remote_optimum, 0)
            self.assertIsNotNone(sol_fc.model_fingerprint)
            self.assertEqual(ev.evaluate(sol_fc.assignments).total, sol_fc.upper_bound)
        except MIPUnavailable:
            self.skipTest("Gurobi unavailable")

    def test_zone_warm_start_helper_on_small_zone_instance(self) -> None:
        gates = [f"G{i}" for i in range(1, 7)]
        e_in = {"G1": 10, "G2": 10, "G3": 20, "G4": 20, "G5": 50, "G6": 50}
        e_out = dict(e_in)
        zone_of = {"G1": 0, "G2": 0, "G3": 0, "G4": 0, "G5": 1, "G6": 1}
        R = [[0, 10], [10, -20]]
        d_mat = {
            g: {h: e_out[g] + e_in[h] + R[zone_of[g]][zone_of[h]] for h in gates}
            for g in gates
        }
        payload = {
            "name": "small_zone6",
            "profile": "generalized",
            "buffer": 0,
            "remote_gates": [],
            "gates": [{"id": g, "terminal": "T1", "unlimited": False} for g in gates],
            "flights": [
                {"id": f"F{i}", "arrival": i * 5, "departure": i * 5 + 40, "terminal": "T1",
                 "arriving_passengers": 10 + i, "departing_passengers": 8 + i,
                 "eligible_gates": list(gates)}
                for i in range(1, 6)
            ],
            "distances": {
                "terminal_to_gate": e_in,
                "gate_to_terminal": e_out,
                "gate_to_gate": d_mat,
            },
            "transfer_passengers": [
                {"from": "F1", "to": "F2", "passengers": 10},
                {"from": "F2", "to": "F3", "passengers": 12},
                {"from": "F3", "to": "F4", "passengers": 8},
                {"from": "F4", "to": "F5", "passengers": 15},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "zone6.json"
            p.write_text(json.dumps(payload), encoding="utf-8")
            inst = load_instance(p)
        st = analyze_distance_structure(inst)
        self.assertEqual(st.mode, "zone-residual")
        try:
            ws, ws_ub, elapsed = generate_zone_warm_start(inst, st, seed=1)
            self.assertIsNotNone(ws)
            self.assertIsNotNone(ws_ub)
            self.assertGreaterEqual(elapsed, 0.0)
            lb = compute_bound_report(inst).walking_lb
            sol_md = solve_metric_rlt_mip(
                inst, timeout=10.0, threads=1, seed=1, walking_lower_bound=lb, warm_start=ws
            )
            sol_fc = GurobiMIPModel(inst).solve(
                timeout=10.0, threads=1, seed=1, flow_fixed=False,
                formulation="passenger-flow", conflict_form="clique",
                walking_lower_bound=lb, warm_start=ws,
            )
            self.assertEqual(sol_md.status, "OPTIMUM")
            self.assertEqual(sol_fc.status, "OPTIMUM")
            self.assertEqual(sol_md.upper_bound, sol_fc.upper_bound)
            self.assertLessEqual(sol_md.upper_bound, ws_ub)
            self.assertIsNotNone(sol_md.model_fingerprint)
            sol_gc = solve_gate_class_flow_mip(
                inst, timeout=10.0, threads=1, seed=1, walking_lower_bound=lb, warm_start=ws
            )
            self.assertEqual(sol_gc.status, "OPTIMUM")
            self.assertEqual(sol_gc.upper_bound, sol_fc.upper_bound)
            self.assertIsNotNone(sol_gc.model_fingerprint)
            self.assertGreater(sol_fc.variables, sol_gc.variables)
            self.assertGreater(sol_gc.variables, sol_md.variables)
        except MIPUnavailable:
            self.skipTest("Gurobi unavailable")

    def test_unlimited_contact_gate_routes_safely_and_matches_fc(self) -> None:
        """Regression for V16 / R1-M1: unlimited non-remote contact gate must bypass zone-residual."""
        payload = {
            "name": "unlimited_contact_gate_v16",
            "profile": "generalized",
            "buffer": 0,
            "remote_gates": [],
            "gates": [
                {"id": "A", "terminal": "T", "unlimited": True},
                {"id": "B", "terminal": "T", "unlimited": False},
            ],
            "flights": [
                {
                    "id": "i", "arrival": 0, "departure": 3, "terminal": "T",
                    "arriving_passengers": 1, "departing_passengers": 0,
                    "eligible_gates": ["A", "B"],
                },
                {
                    "id": "j", "arrival": 1, "departure": 2, "terminal": "T",
                    "arriving_passengers": 1, "departing_passengers": 0,
                    "eligible_gates": ["A", "B"],
                },
            ],
            "distances": {
                "terminal_to_gate": {"A": 0, "B": 0},
                "gate_to_terminal": {"A": 1, "B": 2},
                "gate_to_gate": {
                    "A": {"A": 0, "B": 0},
                    "B": {"A": 0, "B": 0},
                },
            },
            "transfer_passengers": [],
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "unlimited_contact.json"
            p.write_text(json.dumps(payload), encoding="utf-8")
            inst = load_instance(p)
        st = analyze_distance_structure(inst)
        self.assertNotEqual(st.mode, "zone-residual")
        with self.assertRaises(ValueError):
            solve_gate_class_flow_mip(inst, timeout=5.0, threads=1, seed=1)
        try:
            sol_fc = GurobiMIPModel(inst).solve(
                timeout=5.0, threads=1, seed=1,
                formulation="passenger-flow", conflict_form="clique",
            )
            self.assertEqual(sol_fc.status, "OPTIMUM")
            self.assertEqual(sol_fc.lower_bound, 2)
            self.assertEqual(sol_fc.upper_bound, 2)
            for ws in (None, {"i": "A", "j": "B"}, {"i": "A", "j": "A"}):
                sol_md = solve_metric_rlt_mip(
                    inst, timeout=5.0, threads=1, seed=1, warm_start=ws
                )
                self.assertEqual(sol_md.status, "OPTIMUM")
                self.assertEqual(sol_md.lower_bound, 2)
                self.assertEqual(sol_md.upper_bound, 2)
                self.assertEqual(sol_md.assignments, {"i": "A", "j": "A"})
        except MIPUnavailable:
            self.skipTest("Gurobi unavailable")

    @unittest.skipUnless(find_spec("gurobipy"), "requires the optional Gurobi dependency")
    def test_mdrlt_corridor_and_zone_and_gcflow_invariant_across_pythonhashseed(self) -> None:
        """Verify model_fingerprint invariance across PYTHONHASHSEED for all solver modes."""
        gates = [f"G{i}" for i in range(1, 7)]
        e_in = {"G1": 10, "G2": 10, "G3": 20, "G4": 20, "G5": 50, "G6": 50}
        zone_of = {"G1": 0, "G2": 0, "G3": 0, "G4": 0, "G5": 1, "G6": 1}
        R = [[0, 10], [10, -20]]
        zone_payload = {
            "name": "small_zone6_det",
            "profile": "generalized",
            "buffer": 0,
            "remote_gates": [],
            "gates": [{"id": g, "terminal": "T1", "unlimited": False} for g in gates],
            "flights": [
                {"id": f"F{i}", "arrival": i * 5, "departure": i * 5 + 40, "terminal": "T1",
                 "arriving_passengers": 10 + i, "departing_passengers": 8 + i,
                 "eligible_gates": list(gates)}
                for i in range(1, 6)
            ],
            "distances": {
                "terminal_to_gate": e_in,
                "gate_to_terminal": dict(e_in),
                "gate_to_gate": {
                    g: {h: e_in[g] + e_in[h] + R[zone_of[g]][zone_of[h]] for h in gates}
                    for g in gates
                },
            },
            "transfer_passengers": [
                {"from": "F1", "to": "F2", "passengers": 10},
                {"from": "F2", "to": "F3", "passengers": 12},
                {"from": "F3", "to": "F4", "passengers": 8},
                {"from": "F4", "to": "F5", "passengers": 15},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            f_k21 = Path(tmp) / "k21_det.json"
            f_k21.write_text(
                json.dumps(_make_small_k21_positive_apron_dict()), encoding="utf-8"
            )
            f_zone = Path(tmp) / "zone6_det.json"
            f_zone.write_text(json.dumps(zone_payload), encoding="utf-8")
            probe_code = f"""
import json
from agap_sat.instance import load_instance
from agap_sat.metric_rlt import solve_gate_class_flow_mip, solve_metric_rlt_mip

i_k21 = load_instance({str(f_k21)!r})
s_k21 = solve_metric_rlt_mip(i_k21, timeout=10.0, threads=1, seed=1)
i_zone = load_instance({str(f_zone)!r})
s_zr = solve_metric_rlt_mip(i_zone, timeout=10.0, threads=1, seed=1)
s_gc = solve_gate_class_flow_mip(i_zone, timeout=10.0, threads=1, seed=1)
print(json.dumps({{
    "k21": [s_k21.model_fingerprint, s_k21.variables, s_k21.constraints, s_k21.upper_bound],
    "zr": [s_zr.model_fingerprint, s_zr.variables, s_zr.constraints, s_zr.upper_bound],
    "gc": [s_gc.model_fingerprint, s_gc.variables, s_gc.constraints, s_gc.upper_bound],
}}))
"""
            outputs = []
            for hseed in ("1", "2", "42"):
                env = dict(os.environ)
                env["PYTHONHASHSEED"] = hseed
                env["PYTHONPATH"] = str(ROOT / "src")
                proc = subprocess.run(
                    [sys.executable, "-c", probe_code],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                outputs.append(json.loads(proc.stdout.strip().splitlines()[-1]))
            for key in ("k21", "zr", "gc"):
                self.assertIsNotNone(outputs[0][key][0], key)
                self.assertEqual(outputs[0][key], outputs[1][key], key)
                self.assertEqual(outputs[0][key], outputs[2][key], key)


if __name__ == "__main__":
    unittest.main()
