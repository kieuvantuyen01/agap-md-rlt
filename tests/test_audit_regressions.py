"""Regression tests for forensic audit findings (AUD-04, AUD-05, AUD-06, AUD-17)."""

from __future__ import annotations

from itertools import product
from types import SimpleNamespace as Obj

import numpy as np
from scipy.optimize import linprog

from agap_sat.metric_rlt import (
    _build_causal_trace,
    _decode_class_assignment,
    _greedy_contact_from_r,
)


def test_decode_class_assignment_empty_intervals() -> None:
    """AUD-17: empty half-open intervals [t, t) inside busy intervals must decode cleanly."""

    for t in (0, 5, 10):
        flights = [
            Obj(id="i", arrival=0, departure=10),
            Obj(id="j", arrival=0, departure=10),
            Obj(id="k", arrival=t, departure=t),
        ]
        inst = Obj(
            flights=flights,
            gates=[Obj(id="A", unlimited=False), Obj(id="B", unlimited=False)],
            buffer=0,
        )
        gc = Obj(classes=[("A", "B")])
        assign = _decode_class_assignment(inst, gc, {"i": 0, "j": 0, "k": 0})
        assert set(assign.keys()) == {"i", "j", "k"}
        assert assign["i"] != assign["j"]
        assert assign["k"] in {"A", "B"}


def test_greedy_contact_from_r_empty_intervals() -> None:
    """AUD-17 counterpart for _greedy_contact_from_r on zero-duration flights."""

    flights = [
        Obj(id="i", arrival=0, departure=10, terminal="D"),
        Obj(id="j", arrival=0, departure=10, terminal="D"),
        Obj(id="k", arrival=5, departure=5, terminal="D"),
    ]
    inst = Obj(
        flights=flights,
        gates=[
            Obj(id="D1", terminal="D", unlimited=False),
            Obj(id="D2", terminal="D", unlimited=False),
            Obj(id="AP", terminal="AP", unlimited=True),
        ],
        remote_gates=["AP"],
        terminal_to_gate={"D1": 10, "D2": 20, "AP": 100},
        buffer=0,
    )
    assign = _greedy_contact_from_r(inst, {"i": 0, "j": 0, "k": 0})
    assert assign["i"] != assign["j"]
    assert assign["k"] in {"D1", "D2"}


def test_causal_trace_no_lookahead() -> None:
    """AUD-06: bound_trace must never leak a late incumbent back to earlier timestamps."""

    progress = [
        (0.5, 200.0, 150.0),
        (10.0, 200.0, 165.0),
        (25.0, 195.0, 170.0),
        (40.0, 180.0, 175.0),
        (45.0, 180.0, 178.0),
    ]
    trace = _build_causal_trace(
        mip_offset=5.0,
        pre_lb=140.0,
        pre_ub=200.0,
        progress=progress,
        elapsed=50.0,
        final_lb=178.0,
        final_ub=180.0,
    )
    # Timestamps non-decreasing, LB non-decreasing, UB non-increasing
    ts = [p[0] for p in trace]
    lbs = [p[1] for p in trace]
    ubs = [p[2] for p in trace]
    assert ts == sorted(ts)
    assert lbs == sorted(lbs)
    assert ubs == sorted(ubs, reverse=True)
    # Final UB (180) must NOT appear before mip_offset + 40.0 = 45.0 s
    first_180_t = min(t for t, _, u in trace if u <= 180.0)
    assert first_180_t >= 45.0 - 1e-6
    # Intermediate UB (195) must NOT appear before mip_offset + 25.0 = 30.0 s
    first_195_t = min(t for t, _, u in trace if u <= 195.0)
    assert first_195_t >= 30.0 - 1e-6


def test_proposition1_lp_counterexamples() -> None:
    """AUD-04 & AUD-05: verify both LP strict-separation counterexamples via HiGHS."""

    # 1. Fixed zero-apron opposed-arm counterexample: FC LP = 1.0 < MD LP = 1.5 < INT = 2
    eye = np.eye(11)
    q, b, c = eye[:3]
    f = eye[3:].reshape(2, 4, 11)
    a_eq = [
        q + b,
        f[0].sum(0) + 2 * q,
        f[1].sum(0) - 2 * q,
        f[:, 0].sum(0) + b,
        f[:, 1].sum(0) - b,
        f[:, 2].sum(0) + c,
        f[:, 3].sum(0) - c,
    ]
    cost = f[0, 1] + f[1, 0] + f[0, 2] + 2 * f[0, 3] + 2 * f[1, 2] + 3 * f[1, 3]
    fc = linprog(cost, A_eq=a_eq, b_eq=[1, 2, 0, 1, 0, 1, 0], bounds=(0, 1), method="highs")

    q2, b2, c2, u2 = np.eye(4)
    md = linprog(
        q2 + c2 + u2,
        A_ub=[q2 - b2 - u2, b2 - q2 - u2],
        b_ub=[0, 0],
        A_eq=[q2 + b2],
        b_eq=[1],
        bounds=(0, 1),
        method="highs",
    )
    integer_opt = min(
        1 + i + k + abs(i - j) for i, j, k in product([0, 1], repeat=3) if i + j == 1
    )
    assert fc.success and md.success
    assert abs(fc.fun - 1.0) < 1e-9
    assert abs((1.0 + md.fun) - 1.5) < 1e-9
    assert integer_opt == 2

    # 2. Fractional-apron three-tier check: FC = 4/3, McCormick = 2, Apron-RLT = 10/3
    vals = {}
    for mode in ("FC", "McCormick", "RLT"):
        e2 = np.eye(21)
        x = e2[:9].reshape(3, 3, 21)
        fl = e2[9:18].reshape(3, 3, 21)
        y = e2[18:]
        obj = x[1, 0] + 2 * x[1, 1] + 4 * x[1, 2]
        aeq = (
            list(x.sum(0))
            + list(x.sum(1))
            + list(fl.sum(1) - 2 * x[0])
            + list(fl.sum(0) - x[1] - x[2])
        )
        beq = [1] * 6 + [0] * 6
        aub, bub = [], []
        for i, j in product(range(3), repeat=2):
            if i != j:
                # With span 1, an apron leg costs 2 in FC and 1/2 after extraction.
                length = (2 if mode == "FC" else 0.5) if 2 in (i, j) else 1
                obj = obj + fl[i, j] * length
        if mode != "FC":
            for k_idx, (i, j) in enumerate([(0, 1), (0, 2), (1, 2)]):
                ra, rb = x[i, 2], x[j, 2]
                aub.extend([y[k_idx] - ra, y[k_idx] - rb, ra + rb - y[k_idx]])
                bub.extend([0, 0, 1])
                if i == 0:
                    obj = obj + 1.5 * (ra + rb - 2 * y[k_idx])
            if mode == "RLT":
                aeq.extend(y)
                beq.extend([0] * 3)
        res = linprog(obj, aub or None, bub or None, aeq, beq, method="highs")
        assert res.success
        vals[mode] = float(res.fun)
    assert abs(vals["FC"] - 4.0 / 3.0) < 1e-9
    assert abs(vals["McCormick"] - 2.0) < 1e-9
    assert abs(vals["RLT"] - 10.0 / 3.0) < 1e-9
