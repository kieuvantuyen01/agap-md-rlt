from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agap_sat.bounds import compute_karsu_terminal_remote_optima
from agap_sat.generator import generate_k21_layout_replica, generate_k21_replica
from agap_sat.heuristics import _is_feasible, _terminal_remote_counts, karsu_upper_bound
from agap_sat.instance import load_instance
from agap_sat.metric_rlt import (
    _fast_local_search,
    analyze_distance_structure,
    solve_metric_rlt_mip,
)
from agap_sat.mip import GurobiMIPModel, MIPUnavailable
from agap_sat.model import MaxSATModel


class MetricRLTExactnessTests(unittest.TestCase):
    def _load_dict(self, data: dict):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "inst.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            return load_instance(path)

    def _assert_matches_reference(self, inst, **kwargs):
        try:
            ref = GurobiMIPModel(inst).solve(
                timeout=30.0,
                threads=1,
                seed=1,
                flow_fixed=(inst.profile == "karsu2021"),
                formulation="passenger-flow",
                conflict_form="clique",
            )
        except MIPUnavailable:
            self.skipTest("Gurobi unavailable")
        self.assertEqual(ref.status, "OPTIMUM")

        sol = solve_metric_rlt_mip(inst, timeout=30.0, threads=1, seed=1, **kwargs)
        self.assertEqual(sol.status, "OPTIMUM")
        self.assertEqual(sol.upper_bound, ref.upper_bound)
        self.assertEqual(sol.lower_bound, ref.upper_bound)
        # Re-verify feasibility, terminal quotas, and Formula (12) objective independently!
        self.assertTrue(_is_feasible(inst, sol.assignments))
        if inst.profile == "karsu2021":
            self.assertEqual(
                _terminal_remote_counts(inst, sol.assignments),
                compute_karsu_terminal_remote_optima(inst),
            )
        ev = MaxSATModel(inst).evaluate(sol.assignments)
        self.assertEqual(ev.total, ref.upper_bound)

    def test_probing_exhausts_terminal_quota(self):
        # Regression test for A01: A and C must not both be on the apron.
        # Exact lexicographic optimum is (R*, W*) = (1, 2); probing may fix
        # both A and C to apron when searching for cost <= 1, leaving residual
        # quota -1 with zero free domestic variables.
        data = {
            "name": "quota4",
            "profile": "karsu2021",
            "buffer": 0,
            "gates": [
                {"id": "D1", "terminal": "domestic"},
                {"id": "D2", "terminal": "domestic"},
                {"id": "I1", "terminal": "international"},
                {"id": "I2", "terminal": "international"},
                {"id": "APRON", "unlimited": True},
            ],
            "remote_gates": ["APRON"],
            "flights": [
                {
                    "id": "A",
                    "terminal": "domestic",
                    "eligible_gates": ["D1", "D2", "APRON"],
                    "arrival": 0,
                    "departure": 30,
                    "departing_passengers": 0,
                    "arriving_passengers": 0,
                },
                {
                    "id": "B",
                    "terminal": "domestic",
                    "eligible_gates": ["D1", "D2", "APRON"],
                    "arrival": 0,
                    "departure": 30,
                    "departing_passengers": 1,
                    "arriving_passengers": 0,
                },
                {
                    "id": "C",
                    "terminal": "domestic",
                    "eligible_gates": ["D1", "D2", "APRON"],
                    "arrival": 0,
                    "departure": 30,
                    "departing_passengers": 0,
                    "arriving_passengers": 0,
                },
                {
                    "id": "Z",
                    "terminal": "international",
                    "eligible_gates": ["I1", "I2", "APRON"],
                    "arrival": 0,
                    "departure": 30,
                    "departing_passengers": 0,
                    "arriving_passengers": 0,
                },
            ],
            "transfer_passengers": [{"from": "A", "to": "C", "passengers": 1}],
            "distances": {
                "terminal_to_gate": {"D1": 1, "D2": 3, "I1": 1, "I2": 3, "APRON": 3},
                "gate_to_terminal": {"D1": 1, "D2": 3, "I1": 1, "I2": 3, "APRON": 3},
                "gate_to_gate": {
                    "D1": {"D1": 0, "D2": 2, "I1": 1, "I2": 3, "APRON": 1},
                    "D2": {"D1": 2, "D2": 0, "I1": 3, "I2": 1, "APRON": 1},
                    "I1": {"D1": 1, "D2": 3, "I1": 0, "I2": 2, "APRON": 1},
                    "I2": {"D1": 3, "D2": 1, "I1": 2, "I2": 0, "APRON": 1},
                    "APRON": {"D1": 1, "D2": 1, "I1": 1, "I2": 1, "APRON": 0},
                },
            },
            "forbidden_assignment_pairs": [],
        }
        inst = self._load_dict(data)
        for probe in (True, False):
            with self.subTest(probe=probe):
                self._assert_matches_reference(inst, use_probing=probe)
                sol = solve_metric_rlt_mip(inst, timeout=30.0, threads=1, seed=1, use_probing=probe)
                self.assertIsNotNone(sol.terminal_residual_quotas)
                if probe:
                    self.assertEqual(sol.termination_reason, "INFEASIBILITY_CERTIFIED_OPTIMUM")
                    self.assertEqual(sol.terminal_residual_quotas["domestic"], {"rem_lim": -1, "free_vars": 0})

    def test_parallel_arm_exact_all_ablations(self):
        # Set 2 (high apron demand) and Set 1 (low/zero apron demand)
        for load_set in (1, 2):
            for seed in (1, 2):
                inst = self._load_dict(generate_k21_replica(14, 6, load_set, seed))
                struct = analyze_distance_structure(inst)
                self.assertEqual(struct.mode, "parallel-arm")
                for opts in (
                    {"contact_mode": "auto"},
                    {"contact_mode": "flow", "use_clique_rlt": False},
                    {"contact_mode": "cuts", "use_clique_rlt": True},
                    {"use_apron_rlt": False, "use_padberg": False, "use_probing": False, "use_clique_rlt": False, "contact_mode": "flow"},
                ):
                    self._assert_matches_reference(inst, **opts)

    def test_opposed_arm_exact_all_ablations(self):
        for load_set in (1, 2):
            for seed in (1, 2):
                inst = self._load_dict(generate_k21_layout_replica(14, 6, load_set, seed))
                struct = analyze_distance_structure(inst)
                self.assertEqual(struct.mode, "opposed-arm")
                for opts in (
                    {"contact_mode": "auto"},
                    {"contact_mode": "flow", "use_clique_rlt": False},
                    {"contact_mode": "cuts", "use_clique_rlt": True},
                    {"use_apron_rlt": False, "use_padberg": False, "use_probing": False, "use_clique_rlt": False, "contact_mode": "flow"},
                ):
                    self._assert_matches_reference(inst, **opts)

    def test_metric_backbone_tree_airport_exact(self):
        # Build an irregular Y-tree airport (like Istanbul Ataturk!) that is neither
        # parallel-arm nor opposed-arm, triggering the general metric-backbone mode.
        data = generate_k21_layout_replica(12, 6, 2, 3)
        # Perturb gate distances along an irregular tree (D1-D2=3, D2-D3=5, I1-I2=4, I2-I3=7, D1-I1=6, APRON=50+dist_to_hub)
        # Tree shortest paths are strictly metric and non-uniform!
        pos = {"D1": -3, "D2": -6, "D3": -11, "I1": 3, "I2": 7, "I3": 14}
        ed = {g: abs(p) for g, p in pos.items()}
        ed["APRON"] = 50
        # Make D3 slightly non-affine from APRON so layout detector rejects opposed-arm and uses metric-backbone!
        gids = [g["id"] for g in data["gates"]]
        d_mat = {}
        for a in gids:
            d_mat[a] = {}
            for b in gids:
                if a == b:
                    d_mat[a][b] = 0
                elif a == "APRON" or b == "APRON":
                    other = b if a == "APRON" else a
                    d_mat[a][b] = 50 + (ed[other] if other != "D3" else 9)
                else:
                    d_mat[a][b] = abs(pos[a] - pos[b])
        data["distances"] = {
            "terminal_to_gate": ed,
            "gate_to_terminal": ed,
            "gate_to_gate": d_mat,
        }
        inst = self._load_dict(data)
        struct = analyze_distance_structure(inst)
        self.assertEqual(struct.mode, "metric-backbone")
        self.assertTrue(struct.backbone.is_metric)
        self.assertGreater(struct.backbone.apron_star_weight, 0)
        # Tree backbone should have far fewer edges than complete graph K_7 (21 edges)
        self.assertLess(len(struct.backbone.edges), 12)
        self._assert_matches_reference(inst)

    def test_zone_residual_icn_style_exact(self):
        # Build a 10-gate, 2-zone multi-concourse airport with symmetric gate classes
        # mimicking Incheon Airport (no apron, D[k,l] = e[k] + e[l] + R[zone(k), zone(l)]).
        gates = [{"id": f"G{i}", "terminal": "T1"} for i in range(1, 11)]
        gids = [g["id"] for g in gates]
        # Gates 1..6 in Zone 0 (e = 100,100,100,200,200,200), Gates 7..10 in Zone 1 (e = 500,500,600,600)
        e = {
            "G1": 100, "G2": 100, "G3": 100,
            "G4": 200, "G5": 200, "G6": 200,
            "G7": 500, "G8": 500, "G9": 600, "G10": 600,
        }
        zone_of = {f"G{i}": (0 if i <= 6 else 1) for i in range(1, 11)}
        R = [[0, 180], [180, -900]]
        d_mat = {
            a: {b: e[a] + e[b] + R[zone_of[a]][zone_of[b]] for b in gids}
            for a in gids
        }
        flights = []
        for i in range(12):
            arr = (i * 15) % 90
            flights.append({
                "id": f"F{i+1:02d}",
                "terminal": "T1",
                "arrival": arr,
                "departure": arr + 45,
                "eligible_gates": gids,
                "departing_passengers": 10 + 5 * (i % 4),
                "arriving_passengers": 12 + 3 * (i % 5),
            })
        transfers = [
            {"from": f"F{i+1:02d}", "to": f"F{j+1:02d}", "passengers": 5 + (i + j) % 10}
            for i in range(12) for j in range(12) if i != j and (i + j) % 3 == 0
        ]
        data = {
            "name": "toy-icn-zone",
            "profile": "generalized",
            "buffer": 0,
            "gates": gates,
            "remote_gates": [],
            "flights": flights,
            "distances": {"terminal_to_gate": e, "gate_to_terminal": e, "gate_to_gate": d_mat},
            "transfer_passengers": transfers,
            "forbidden_assignment_pairs": [],
        }
        inst = self._load_dict(data)
        struct = analyze_distance_structure(inst)
        self.assertEqual(struct.mode, "zone-residual")
        self.assertEqual(len(struct.zone_structure.zones), 2)
        self.assertEqual(len(struct.zone_structure.gate_classes.classes), 4)
        self._assert_matches_reference(inst)

    def test_fast_local_search_exact_and_feasible(self):
        for data in (
            generate_k21_replica(24, 8, 2, 1),
            generate_k21_layout_replica(24, 8, 2, 2),
        ):
            inst = self._load_dict(data)
            heur = karsu_upper_bound(inst)
            self.assertIsNotNone(heur)
            init_val = MaxSATModel(inst).evaluate(heur.assignments).total
            val, assign = _fast_local_search(inst, heur.assignments, max_time=0.5)
            self.assertLessEqual(val, init_val)
            self.assertEqual(val, MaxSATModel(inst).evaluate(assign).total)
            self.assertTrue(_is_feasible(inst, assign))
            tlimits = compute_karsu_terminal_remote_optima(inst)
            remote = set(inst.remote_gates)
            for term, lim in tlimits.items():
                actual = sum(
                    1
                    for f in inst.flights
                    if str(f.terminal) == term and assign[f.id] in remote
                )
                self.assertEqual(actual, lim)

    def test_metric_backbone_positive_residual_prevents_isolation(self):
        # R1-M4 counterexample: 3 classes with distances (a,b)=1, (a,c)=2, (b,c)=1 where a is apron.
        # Subtracting A*=1 would yield zero off-diagonal d_res(a,b)=0 and isolate node c under strict triangle filtering.
        # Requiring strictly positive off-diagonal residual (A* <= min(D[c,a]) - 1 = 0) keeps all nodes connected
        # and reproduces every exact shortest-path distance!
        data = {
            "name": "r1-m4-counterexample",
            "profile": "karsu2021",
            "buffer": 0,
            "gates": [
                {"id": "D1", "terminal": "D"},
                {"id": "D2", "terminal": "D"},
                {"id": "APRON", "terminal": "APRON", "unlimited": True},
            ],
            "remote_gates": ["APRON"],
            "remote_limit": 1,
            "flights": [
                {"id": "F1", "terminal": "D", "arrival": 0, "departure": 30, "eligible_gates": ["D1", "D2", "APRON"], "departing_passengers": 5, "arriving_passengers": 5},
                {"id": "F2", "terminal": "D", "arrival": 0, "departure": 30, "eligible_gates": ["D1", "D2", "APRON"], "departing_passengers": 6, "arriving_passengers": 4},
                {"id": "F3", "terminal": "D", "arrival": 0, "departure": 30, "eligible_gates": ["D1", "D2", "APRON"], "departing_passengers": 3, "arriving_passengers": 7},
            ],
            "distances": {
                "terminal_to_gate": {"D1": 1, "D2": 2, "APRON": 10},
                "gate_to_terminal": {"D1": 1, "D2": 2, "APRON": 10},
                "gate_to_gate": {
                    "APRON": {"APRON": 0, "D1": 1, "D2": 2},
                    "D1": {"APRON": 1, "D1": 0, "D2": 1},
                    "D2": {"APRON": 2, "D1": 1, "D2": 0},
                },
            },
            "transfer_passengers": [
                {"from": "F1", "to": "F2", "passengers": 4},
                {"from": "F2", "to": "F3", "passengers": 5},
            ],
            "forbidden_assignment_pairs": [],
        }
        inst = self._load_dict(data)
        from agap_sat.metric_rlt import compute_gate_classes, detect_metric_backbone

        gc = compute_gate_classes(inst)
        bb = detect_metric_backbone(inst, gc)
        self.assertTrue(bb.is_metric)
        self.assertEqual(bb.apron_star_weight, 0)
        # All 3 nodes must be connected in backbone edges (path APRON-D1-D2 has 2 edges)
        nodes = {u for u, v, _ in bb.edges} | {v for u, v, _ in bb.edges}
        self.assertEqual(len(nodes), 3)
        self._assert_matches_reference(inst)

    def test_telemetry_and_fixing_breakdown(self):
        # AUD-02, AUD-03, AUD-07, AUD-09: verify raw_obj_bound, fixing_breakdown, bound_trace,
        # solver_version, and timeout_enforced through CLI record helper.
        inst = self._load_dict(generate_k21_replica(14, 6, 2, 1))
        try:
            sol = solve_metric_rlt_mip(inst, timeout=20.0, threads=1, seed=1)
        except MIPUnavailable:
            self.skipTest("Gurobi unavailable")
        self.assertEqual(sol.status, "OPTIMUM")
        self.assertIsNotNone(sol.raw_obj_bound)
        self.assertIsNotNone(sol.fixing_breakdown)
        self.assertEqual(
            sol.fixing_count,
            sol.fixing_breakdown["rc_apron"] + sol.fixing_breakdown["probe_apron"],
        )
        self.assertIsNotNone(sol.bound_trace)
        self.assertGreaterEqual(len(sol.bound_trace), 1)
        # Verify real CLI JSON output labels metric-rlt-mip accurately as gurobi with timeout_enforced=True
        import os
        import subprocess
        import sys

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "inst.json"
            p.write_text(json.dumps(generate_k21_replica(14, 6, 2, 1)), encoding="utf-8")
            env = dict(os.environ)
            src_dir = str(Path(__file__).resolve().parents[1] / "src")
            env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            proc = subprocess.run(
                [
                    sys.executable, "-m", "agap_sat", str(p),
                    "--method", "metric-rlt-mip", "--timeout", "20", "--seed", "1", "--threads", "1",
                ],
                check=False, capture_output=True, text=True, env=env,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            rec = json.loads([l for l in proc.stdout.splitlines() if l.strip()][-1])
            self.assertEqual(rec["status"], "OPTIMUM")
            self.assertTrue(rec["solver_version"].startswith("gurobi/"))
            self.assertTrue(rec["timeout_enforced"])
            self.assertIsNotNone(rec["raw_obj_bound"])
            self.assertIsNotNone(rec["fixing_breakdown"])
            self.assertIsNotNone(rec["bound_trace"])

    def test_probing_does_not_leak_unpruned_fractional_bounds(self):
        # Regression test for Gurobi lazy-update bug when probing fractional apron variables
        # with test_vals=[0, 1] (previously leaked LB=UB=0 on unpruned variables).
        inst = self._load_dict(generate_k21_layout_replica(30, 18, 2, 2003))
        try:
            ref = solve_metric_rlt_mip(
                inst, timeout=20.0, threads=1, seed=1,
                use_probing=False, contact_mode="auto",
            )
            sol = solve_metric_rlt_mip(
                inst, timeout=20.0, threads=1, seed=1,
                use_probing=True, contact_mode="auto",
            )
        except MIPUnavailable:
            self.skipTest("Gurobi unavailable")
        self.assertEqual(ref.status, "OPTIMUM")
        self.assertEqual(sol.status, "OPTIMUM")
        self.assertEqual(ref.upper_bound, 37502)
        self.assertEqual(sol.upper_bound, 37502)
        self.assertEqual(sol.lower_bound, 37502)
        self.assertEqual(MaxSATModel(inst).evaluate(sol.assignments).total, 37502)


if __name__ == "__main__":
    unittest.main()
