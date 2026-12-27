"""An empty interval inside another flight must not inflate the lower bound."""
import json
import unittest
from dataclasses import asdict
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from agap_sat.bounds import compute_bound_report
from agap_sat.heuristics import _is_feasible
from agap_sat.instance import (
    AGAPInstance, Flight, Gate, Transfer, assignments_locally_compatible, load_instance,
)
from agap_sat.metric_rlt import solve_metric_rlt_mip
from agap_sat.mip import MIPUnavailable
from agap_sat.model import MaxSATModel


def make_case(n, t=None, buf=0):
    gates = tuple("ABCD"[:n])
    end = {2: 2, 4: 10}[n]
    if t is None:
        t = end // 2
    e = {g: i + 1 for i, g in enumerate(gates)}

    def distance(a, b):
        residual = 0
        if n == 4:
            if a == b == "A":
                residual = 8
            elif "A" not in (a, b):
                residual = -3
        return e[a] + e[b] + residual

    return AGAPInstance(
        name=f"empty{n}",
        flights=(Flight("i", 0, end, gates, 0, 0, "T"),
                 Flight("j", t, t, gates, 0, 0, "T")),
        gates=tuple(Gate(g, False, "T") for g in gates),
        buffer=buf, terminal_to_gate=e, gate_to_terminal=e,
        gate_to_gate={a: {b: distance(a, b) for b in gates} for a in gates},
        transfers=(Transfer("i", "j", 1),), remote_gates=(),
        remote_limit=None, forbidden_pairs=(), profile="generalized",
    )


def optimum(data):
    i, j = data.flights
    clash = max(i.arrival, j.arrival) < min(i.departure, j.departure) + data.buffer
    return min(
        (data.gate_to_gate[g][h], g, h)
        for g, h in product(data.gate_ids, repeat=2) if g != h or not clash
    )


class EmptyOccupancyTests(unittest.TestCase):
    def test_bound_and_pair_semantics(self):
        for n in [2, 4]:
            for buf in (0, 1):
                for t in (0, 1, 2, 5, 10, 11):
                    data = make_case(n, t, buf)
                    val, a, _ = optimum(data)
                    i, j = data.flights
                    same_ok = not (buf and t < i.departure + buf)
                    self.assertEqual(assignments_locally_compatible(data, i, a, j, a), same_ok)
                    self.assertEqual(MaxSATModel._overlap(i, j, buf), not same_ok)
                    self.assertEqual(_is_feasible(data, {'i': a, 'j': a}), same_ok)
                    self.assertLessEqual(compute_bound_report(data).walking_lb, val)

    def test_generalized_json_and_bound(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "instance.json"
            for n, expected in ((2, 2), (4, 1)):
                original = make_case(n)
                path.write_text(json.dumps({
                    "name": original.name, "profile": "generalized",
                    "flights": [asdict(i) for i in original.flights],
                    "gates": [asdict(g) for g in original.gates],
                    "distances": {
                        "terminal_to_gate": original.terminal_to_gate,
                        "gate_to_terminal": original.gate_to_terminal,
                        "gate_to_gate": original.gate_to_gate,
                    },
                    "transfer_passengers": [{"from": "i", "to": "j", "passengers": 1}],
                }), encoding="utf-8")
                data = load_instance(path)
                self.assertEqual(data, original)
                self.assertEqual(optimum(data)[0], expected)
                self.assertLessEqual(compute_bound_report(data).walking_lb, expected)

    def test_exact_mip_with_analytical_lb(self):
        for n in [2, 4]:
            data = make_case(n)
            try:
                r = solve_metric_rlt_mip(data, threads=1, timeout=5)
            except MIPUnavailable:
                self.skipTest('Gurobi unavailable')
            expected = optimum(data)[0]
            self.assertEqual(r.status, "OPTIMUM")
            self.assertEqual((r.lower_bound, r.upper_bound), (expected, expected))
