from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from math import ceil, gcd
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
from time import perf_counter
from types import SimpleNamespace
from typing import Iterable

from pysat.card import CardEnc, EncType
from pysat.examples.rc2 import RC2, RC2Stratified
from pysat.formula import WCNF
from pysat.pb import EncType as PBEncType
from pysat.pb import PBEnc
from pysat.solvers import Solver

from .bounds import (
    _active_sets,
    compute_bound_report,
    compute_karsu_terminal_remote_optima,
)
from .heuristics import HeuristicResult, karsu_upper_bound
from .incremental import (
    BoundAttempt,
    _EncodingTimeout,
    _ReusableBinaryAdderEncoder,
    _ReusableMDDEncoder,
    _ReusableTotalizerEncoder,
    _check_encoding_deadline,
    _next_bound,
    _solve_limited,
)
from .instance import AGAPInstance, assignments_locally_compatible
from .model import MaxSATModel, ObjectiveBreakdown


VariableKey = tuple[str, ...]


@dataclass(frozen=True)
class LPRow:
    name: str
    coefficients: tuple[tuple[int, int], ...]
    rhs: int


@dataclass(frozen=True)
class WalkingLP:
    variables: tuple[VariableKey, ...]
    costs: tuple[int, ...]
    equalities: tuple[LPRow, ...]
    inequalities: tuple[LPRow, ...]


@dataclass(frozen=True)
class DualGapCertificate:
    lp_value: float
    lp_lower_bound: int
    integer_bound: int
    equality_multipliers: tuple[int, ...]
    inequality_multipliers: tuple[int, ...]
    upper_multipliers: tuple[int, ...]
    reduced_costs: tuple[int, ...]
    valid: bool
    mode: str
    digest: str
    polish_time: float


@dataclass(frozen=True)
class GapSolution:
    status: str
    objective: ObjectiveBreakdown | None
    assignments: dict[str, str]
    lower_bound: int | None
    upper_bound: int | None
    variables: int
    base_clauses: int
    pb_clauses: int
    solve_calls: int
    attempts: tuple[BoundAttempt, ...]
    time_to_best: float | None
    time_to_proof: float | None
    preprocess_time: float
    sat_time: float
    gurobi_time: float
    heuristic_method: str | None
    heuristic_time: float
    bound_components: dict
    lp_bound: int | None
    integer_dual_bound: int | None
    dual_gap: int | None
    dual_certificate_valid: bool
    dual_certificate_hash: str | None
    gap_terms_before: int
    gap_terms_after: int
    x_hardened: int
    z_hardened: int
    cliques_forced: int
    gap_encoding_time: float
    gap_sat_time: float
    mip_polish_time: float
    selected_route: str
    encoder: str | None = None
    search: str | None = None
    constraints: int | None = None
    remote_optimum: int | None = None
    remote_lower_bound: int | None = None
    remote_upper_bound: int | None = None
    mip_gap: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def build_walking_lp(instance: AGAPInstance) -> WalkingLP:
    """Build the exact integer description used by the four-index LP.

    Keeping row and column metadata next to the matrices is essential: dual
    multipliers are only useful when they can be mapped back to SAT literals
    without relying on a floating-point presolver's internal ordering.
    """

    variables: list[VariableKey] = []
    costs: list[int] = []
    index: dict[VariableKey, int] = {}

    def add_variable(key: VariableKey, cost: int) -> int:
        column = len(variables)
        variables.append(key)
        costs.append(int(cost))
        index[key] = column
        return column

    for flight in instance.flights:
        for gate in flight.eligible_gates:
            add_variable(
                ("x", flight.id, gate),
                flight.departing_passengers * instance.terminal_to_gate[gate]
                + flight.arriving_passengers * instance.gate_to_terminal[gate],
            )

    by_id = {flight.id: flight for flight in instance.flights}
    transfer_records: list[tuple[int, object, list[tuple[int, str, str]]]] = []
    for transfer_index, transfer in enumerate(instance.transfers):
        origin = by_id[transfer.origin]
        destination = by_id[transfer.destination]
        records: list[tuple[int, str, str]] = []
        for gate_1 in origin.eligible_gates:
            for gate_2 in destination.eligible_gates:
                if not assignments_locally_compatible(
                    instance, origin, gate_1, destination, gate_2
                ):
                    continue
                column = add_variable(
                    ("z", str(transfer_index), gate_1, gate_2),
                    transfer.passengers * instance.gate_to_gate[gate_1][gate_2],
                )
                records.append((column, gate_1, gate_2))
        transfer_records.append((transfer_index, transfer, records))

    equalities: list[LPRow] = []
    inequalities: list[LPRow] = []

    def row(
        target: list[LPRow], name: str, values: dict[int, int], rhs: int
    ) -> None:
        target.append(LPRow(name, tuple(sorted(values.items())), int(rhs)))

    for flight in instance.flights:
        row(
            equalities,
            f"assign::{flight.id}",
            {index[("x", flight.id, gate)]: 1 for gate in flight.eligible_gates},
            1,
        )

    unlimited = {gate.id for gate in instance.gates if gate.unlimited}
    for active_index, active in enumerate(_active_sets(instance)):
        for gate in instance.gates:
            if gate.id in unlimited:
                continue
            values = {
                index[("x", flight.id, gate.id)]: 1
                for flight in active
                if ("x", flight.id, gate.id) in index
            }
            if len(values) >= 2:
                row(
                    inequalities,
                    f"clique::{active_index}::{gate.id}",
                    values,
                    1,
                )

    for pair_index, pair in enumerate(instance.forbidden_pairs):
        keys = (
            ("x", pair.flight_1, pair.gate_1),
            ("x", pair.flight_2, pair.gate_2),
        )
        if all(key in index for key in keys):
            row(
                inequalities,
                f"forbidden::{pair_index}",
                {index[keys[0]]: 1, index[keys[1]]: 1},
                1,
            )

    if instance.remote_limit is not None:
        remote_values = {
            index[("x", flight.id, gate)]: 1
            for flight in instance.flights
            for gate in flight.eligible_gates
            if gate in instance.remote_gates
        }
        if instance.profile == "karsu2021":
            row(equalities, "remote::total", remote_values, instance.remote_limit)
            for terminal, limit in compute_karsu_terminal_remote_optima(instance).items():
                values = {
                    index[("x", flight.id, gate)]: 1
                    for flight in instance.flights
                    if str(flight.terminal) == terminal
                    for gate in flight.eligible_gates
                    if gate in instance.remote_gates
                }
                row(equalities, f"remote::{terminal}", values, limit)
        else:
            row(inequalities, "remote::limit", remote_values, instance.remote_limit)

    for transfer_index, transfer, records in transfer_records:
        origin = by_id[transfer.origin]
        destination = by_id[transfer.destination]
        for gate_1 in origin.eligible_gates:
            values = {
                column: 1
                for column, left, _ in records
                if left == gate_1
            }
            values[index[("x", origin.id, gate_1)]] = -1
            row(
                equalities,
                f"transfer-origin::{transfer_index}::{gate_1}",
                values,
                0,
            )
        for gate_2 in destination.eligible_gates:
            values = {
                column: 1
                for column, _, right in records
                if right == gate_2
            }
            values[index[("x", destination.id, gate_2)]] = -1
            row(
                equalities,
                f"transfer-destination::{transfer_index}::{gate_2}",
                values,
                0,
            )

    return WalkingLP(
        tuple(variables), tuple(costs), tuple(equalities), tuple(inequalities)
    )


def estimate_walking_lp_columns(instance: AGAPInstance) -> int:
    """Count x/z columns without materializing the LP matrices."""

    by_id = {flight.id: flight for flight in instance.flights}
    total = sum(len(flight.eligible_gates) for flight in instance.flights)
    for transfer in instance.transfers:
        origin = by_id[transfer.origin]
        destination = by_id[transfer.destination]
        total += sum(
            assignments_locally_compatible(
                instance, origin, gate_1, destination, gate_2
            )
            for gate_1 in origin.eligible_gates
            for gate_2 in destination.eligible_gates
        )
    return total


def _solve_lp(lp: WalkingLP):
    try:
        import numpy as np
        from scipy.optimize import linprog
        from scipy.sparse import lil_matrix
    except ImportError as error:
        raise RuntimeError(
            "LP dual-gap methods require scipy>=1.11"
        ) from error

    def matrix(rows: tuple[LPRow, ...]):
        result = lil_matrix((len(rows), len(lp.variables)), dtype=float)
        rhs = np.empty(len(rows), dtype=float)
        for row_index, current in enumerate(rows):
            for column, coefficient in current.coefficients:
                result[row_index, column] = coefficient
            rhs[row_index] = current.rhs
        return result.tocsr(), rhs

    a_eq, b_eq = matrix(lp.equalities)
    a_ub, b_ub = matrix(lp.inequalities)
    result = linprog(
        np.asarray(lp.costs, dtype=float),
        A_ub=a_ub,
        b_ub=b_ub,
        A_eq=a_eq,
        b_eq=b_eq,
        bounds=(0.0, 1.0),
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"HiGHS failed to solve walking LP: {result.message}")
    return result


def _solve_lp_gurobi(lp: WalkingLP, timeout: float | None = None):
    """Solve the same continuous LP and expose SciPy-compatible dual data."""

    from .mip import MIPUnavailable, _gurobi

    try:
        gp, GRB = _gurobi()
        environment = gp.Env(empty=True)
        environment.setParam("OutputFlag", 0)
        environment.start()
        model = gp.Model("agap-dual-gap-lp", env=environment)
        model.Params.OutputFlag = 0
        model.Params.Threads = 1
        # Barrier with crossover was consistently faster on the dense K21
        # transportation relaxation and still exposes ordinary Pi values.
        model.Params.Method = 2
        if timeout is not None:
            model.Params.TimeLimit = max(0.001, timeout)
        variables = model.addVars(
            len(lp.variables),
            lb=0.0,
            ub=1.0,
            obj=list(lp.costs),
            vtype=GRB.CONTINUOUS,
        )
        equalities = []
        inequalities = []
        for current in lp.equalities:
            expression = gp.LinExpr(
                [coefficient for _, coefficient in current.coefficients],
                [variables[column] for column, _ in current.coefficients],
            )
            equalities.append(model.addConstr(expression == current.rhs))
        for current in lp.inequalities:
            expression = gp.LinExpr(
                [coefficient for _, coefficient in current.coefficients],
                [variables[column] for column, _ in current.coefficients],
            )
            inequalities.append(model.addConstr(expression <= current.rhs))
        model.optimize()
        if model.Status != GRB.OPTIMAL:
            if model.Status == GRB.TIME_LIMIT:
                raise _EncodingTimeout
            raise RuntimeError(
                f"Gurobi failed to solve walking LP (status {model.Status})"
            )
        result = SimpleNamespace(
            fun=float(model.ObjVal),
            eqlin=SimpleNamespace(
                marginals=[float(constraint.Pi) for constraint in equalities]
            ),
            ineqlin=SimpleNamespace(
                marginals=[float(constraint.Pi) for constraint in inequalities]
            ),
        )
        model.dispose()
        environment.dispose()
        return result
    except _EncodingTimeout:
        raise
    except Exception as error:
        raise MIPUnavailable(f"Gurobi LP dual is unavailable: {error}") from error


def _integer_dual_state(
    lp: WalkingLP, equality: list[int], inequality: list[int]
) -> tuple[list[int], list[int], int]:
    raw = list(lp.costs)
    for multiplier, current in zip(equality, lp.equalities):
        if multiplier:
            for column, coefficient in current.coefficients:
                raw[column] -= multiplier * coefficient
    for multiplier, current in zip(inequality, lp.inequalities):
        if multiplier:
            for column, coefficient in current.coefficients:
                raw[column] -= multiplier * coefficient
    upper = [min(0, value) for value in raw]
    reduced = [value - bound for value, bound in zip(raw, upper)]
    lower_bound = sum(
        current.rhs * multiplier
        for current, multiplier in zip(lp.equalities, equality)
    )
    lower_bound += sum(
        current.rhs * multiplier
        for current, multiplier in zip(lp.inequalities, inequality)
    )
    lower_bound += sum(upper)
    return upper, reduced, lower_bound


def _polish_integer_dual(
    lp: WalkingLP,
    equality: list[int],
    inequality: list[int],
    seconds: float,
) -> None:
    """Deterministic sparse coordinate ascent on the integer dual."""

    deadline = perf_counter() + max(0.0, seconds)
    upper, _, current_bound = _integer_dual_state(lp, equality, inequality)
    raw = [0] * len(lp.variables)
    # raw = reduced + upper; rebuilding once keeps coordinate updates sparse.
    reduced_raw, _, _ = _integer_dual_state(lp, equality, inequality)
    # The first returned vector is min(0, raw), so reconstruct raw explicitly.
    raw = list(lp.costs)
    for multiplier, current in zip(equality, lp.equalities):
        for column, coefficient in current.coefficients:
            raw[column] -= multiplier * coefficient
    for multiplier, current in zip(inequality, lp.inequalities):
        for column, coefficient in current.coefficients:
            raw[column] -= multiplier * coefficient
    del upper, reduced_raw

    def gain(current: LPRow, delta: int) -> int:
        value = current.rhs * delta
        for column, coefficient in current.coefficients:
            value += min(0, raw[column] - delta * coefficient) - min(0, raw[column])
        return value

    for _ in range(2):
        changed = False
        for rows, multipliers, constrained in (
            (lp.equalities, equality, False),
            (lp.inequalities, inequality, True),
        ):
            for row_index, current in enumerate(rows):
                if perf_counter() >= deadline:
                    return
                best_delta = 0
                best_gain = 0
                for delta in (-1, 1):
                    if constrained and multipliers[row_index] + delta > 0:
                        continue
                    candidate = gain(current, delta)
                    if candidate > best_gain:
                        best_gain = candidate
                        best_delta = delta
                if best_delta:
                    multipliers[row_index] += best_delta
                    current_bound += best_gain
                    for column, coefficient in current.coefficients:
                        raw[column] -= best_delta * coefficient
                    changed = True
        if not changed:
            return


def build_integer_dual_certificate(
    lp: WalkingLP,
    result,
    mode: str = "rounded",
    polish_seconds: float = 2.0,
) -> DualGapCertificate:
    if mode not in {"rounded", "polished"}:
        raise ValueError("dual gap mode must be 'rounded' or 'polished'")
    equality = [int(round(float(value))) for value in result.eqlin.marginals]
    inequality = [
        min(0, int(round(float(value)))) for value in result.ineqlin.marginals
    ]
    polish_started = perf_counter()
    if mode == "polished":
        _polish_integer_dual(lp, equality, inequality, polish_seconds)
    polish_time = perf_counter() - polish_started
    upper, reduced, lower_bound = _integer_dual_state(
        lp, equality, inequality
    )
    valid = (
        all(value <= 0 for value in inequality)
        and all(value <= 0 for value in upper)
        and all(value >= 0 for value in reduced)
    )
    payload = {
        "eq": equality,
        "ineq": inequality,
        "upper": upper,
        "reduced": reduced,
        "bound": lower_bound,
    }
    digest = sha256(
        json.dumps(payload, separators=(",", ":")).encode("ascii")
    ).hexdigest()
    return DualGapCertificate(
        lp_value=float(result.fun),
        lp_lower_bound=max(0, ceil(float(result.fun) - 1e-7)),
        integer_bound=lower_bound,
        equality_multipliers=tuple(equality),
        inequality_multipliers=tuple(inequality),
        upper_multipliers=tuple(upper),
        reduced_costs=tuple(reduced),
        valid=valid,
        mode=mode,
        digest=digest,
        polish_time=polish_time,
    )


def solve_dual_gap_certificate(
    instance: AGAPInstance,
    mode: str = "rounded",
    polish_seconds: float = 2.0,
    lp_backend: str = "auto",
    timeout: float | None = None,
) -> tuple[WalkingLP, DualGapCertificate]:
    if lp_backend not in {"auto", "gurobi", "highs"}:
        raise ValueError("lp_backend must be 'auto', 'gurobi', or 'highs'")
    lp = build_walking_lp(instance)
    if lp_backend in {"auto", "gurobi"}:
        try:
            result = _solve_lp_gurobi(lp, timeout=timeout)
        except _EncodingTimeout:
            raise
        except Exception:
            if lp_backend == "gurobi":
                raise
            result = _solve_lp(lp)
    else:
        result = _solve_lp(lp)
    certificate = build_integer_dual_certificate(
        lp, result, mode=mode, polish_seconds=polish_seconds
    )
    if not certificate.valid:
        raise RuntimeError("integer LP dual certificate failed exact validation")
    return lp, certificate


def assignment_vector(
    instance: AGAPInstance,
    lp: WalkingLP,
    assignments: dict[str, str],
) -> tuple[int, ...]:
    values: list[int] = []
    for key in lp.variables:
        if key[0] == "x":
            values.append(int(assignments[key[1]] == key[2]))
        else:
            transfer = instance.transfers[int(key[1])]
            values.append(int(
                assignments[transfer.origin] == key[2]
                and assignments[transfer.destination] == key[3]
            ))
    return tuple(values)


def evaluate_dual_gap(
    lp: WalkingLP,
    certificate: DualGapCertificate,
    values: Iterable[int],
) -> int:
    vector = tuple(int(value) for value in values)
    if len(vector) != len(lp.variables):
        raise ValueError("assignment vector has the wrong length")
    gap = sum(
        cost * value
        for cost, value in zip(certificate.reduced_costs, vector)
    )
    for multiplier, current in zip(
        certificate.inequality_multipliers, lp.inequalities
    ):
        activity = sum(
            coefficient * vector[column]
            for column, coefficient in current.coefficients
        )
        gap += (-multiplier) * (current.rhs - activity)
    gap += sum(
        (-multiplier) * (1 - value)
        for multiplier, value in zip(certificate.upper_multipliers, vector)
    )
    return gap


class _DualGapBase(MaxSATModel):
    def __init__(
        self,
        instance: AGAPInstance,
        *,
        dual_mode: str = "rounded",
        channeling: str = "levels",
        use_symmetry: bool = False,
        use_preprocess: bool = True,
        incumbent: HeuristicResult | None = None,
    ):
        if instance.profile != "karsu2021":
            raise ValueError("LP dual-gap v1 is defined for the K21 profile")
        if channeling not in {"levels", "transportation", "and"}:
            raise ValueError(
                "channeling must be 'levels', 'transportation', or 'and'"
            )
        super().__init__(
            instance,
            use_amo_timeslot=use_preprocess,
            use_apron_lb=use_preprocess,
            use_symmetry=use_symmetry,
        )
        self.dual_mode = dual_mode
        self.channeling = channeling
        self.incumbent = incumbent
        self.lp: WalkingLP | None = None
        self.certificate: DualGapCertificate | None = None
        self.base_clauses: list[list[int]] = []
        self.weights: dict[int, int] = {}
        self.groups: list[list[int]] = []
        self.constant = 0
        self.weight_gcd = 1
        self.gap_terms_before = 0
        self.gap_terms_after = 0
        self.x_hardened = 0
        self.z_hardened = 0
        self.cliques_forced = 0
        self.gap_encoding_time = 0.0
        self._prepared = False
        self._z: dict[VariableKey, int] = {}
        self.bound_components: dict = {}

    def _literal_for(self, key: VariableKey) -> int:
        if key[0] == "x":
            return self.x(key[1], key[2])
        if key not in self._z:
            self._z[key] = self.vpool.id("::".join(key))
        return self._z[key]

    def _add_transportation_channeling(self, lp: WalkingLP) -> None:
        by_transfer: defaultdict[int, list[VariableKey]] = defaultdict(list)
        for key in lp.variables:
            if key[0] == "z":
                by_transfer[int(key[1])].append(key)
        for transfer_index, keys in by_transfer.items():
            transfer = self.instance.transfers[transfer_index]
            by_left: defaultdict[str, list[int]] = defaultdict(list)
            by_right: defaultdict[str, list[int]] = defaultdict(list)
            for key in keys:
                literal = self._literal_for(key)
                left = self.x(transfer.origin, key[2])
                right = self.x(transfer.destination, key[3])
                self.base_clauses.extend(([-literal, left], [-literal, right]))
                if self.channeling == "and":
                    self.base_clauses.append([-left, -right, literal])
                by_left[key[2]].append(literal)
                by_right[key[3]].append(literal)
            if self.channeling == "transportation":
                for gate, literals in by_left.items():
                    self.base_clauses.append([
                        -self.x(transfer.origin, gate), *literals
                    ])
                for gate, literals in by_right.items():
                    self.base_clauses.append([
                        -self.x(transfer.destination, gate), *literals
                    ])

    def prepare(self, deadline: float | None = None) -> None:
        if self._prepared:
            return
        started = perf_counter()
        _check_encoding_deadline(deadline)
        if self.incumbent is None:
            self.incumbent = karsu_upper_bound(self.instance)
        if self.incumbent is None:
            raise RuntimeError("K21 heuristic did not produce an incumbent")

        formula = super().build()
        self.base_clauses = [list(clause) for clause in formula.hard]
        self.lp, self.certificate = solve_dual_gap_certificate(
            self.instance,
            mode=self.dual_mode,
            polish_seconds=(
                2.0 if deadline is None
                else min(2.0, max(0.0, deadline - perf_counter()))
            ),
            timeout=(
                None if deadline is None
                else max(0.001, deadline - perf_counter())
            ),
        )
        _check_encoding_deadline(deadline)
        if not self.certificate.valid:
            raise RuntimeError("invalid integer dual certificate")
        raw_weights: defaultdict[int, int] = defaultdict(int)
        kinds: dict[int, str] = {}
        x_groups: defaultdict[str, list[int]] = defaultdict(list)
        z_groups: defaultdict[str, list[int]] = defaultdict(list)
        transfer_levels: dict[
            str, list[tuple[VariableKey, int]]
        ] = defaultdict(list)
        x_choice_residual: dict[tuple[str, str], int] = {}
        if self.channeling == "levels":
            # Every flight chooses one x and every transfer chooses one gate
            # pair.  For an EO group J,
            #   sum r_j v_j + sum (-u_j)(1-v_j)
            # = sum(-u_j) + raw_selected.
            # Subtracting min(raw) leaves a non-negative choice cost and
            # removes all complement literals and explicit transportation z's.
            columns_by_group: defaultdict[tuple[str, str], list[int]] = defaultdict(list)
            for column, key in enumerate(self.lp.variables):
                columns_by_group[(key[0], key[1])].append(column)
            for (kind, group), columns in columns_by_group.items():
                raw = [
                    self.certificate.reduced_costs[column]
                    + self.certificate.upper_multipliers[column]
                    for column in columns
                ]
                minimum = min(raw)
                self.constant += sum(
                    -self.certificate.upper_multipliers[column]
                    for column in columns
                ) + minimum
                for column, value in zip(columns, raw):
                    key = self.lp.variables[column]
                    residual = value - minimum
                    if kind == "x":
                        literal = self._literal_for(key)
                        kinds[abs(literal)] = "x"
                        x_groups[group].append(literal)
                        x_choice_residual[(key[1], key[2])] = residual
                        if residual:
                            raw_weights[literal] += residual
                            self.gap_terms_before += 1
                    else:
                        transfer_levels[group].append((key, residual))
                        if residual:
                            self.gap_terms_before += 1
        else:
            self._add_transportation_channeling(self.lp)
            for column, key in enumerate(self.lp.variables):
                literal = self._literal_for(key)
                kind = key[0]
                kinds[abs(literal)] = kind
                reduced = self.certificate.reduced_costs[column]
                upper = -self.certificate.upper_multipliers[column]
                if reduced:
                    raw_weights[literal] += reduced
                    self.gap_terms_before += 1
                if upper:
                    raw_weights[-literal] += upper
                    self.gap_terms_before += 1
                if kind == "x":
                    x_groups[key[1]].append(literal)
                else:
                    z_groups[key[1]].append(literal)

        for row_index, (multiplier, current) in enumerate(zip(
            self.certificate.inequality_multipliers, self.lp.inequalities
        )):
            coefficient = -multiplier
            if coefficient == 0:
                continue
            if current.rhs != 1 or any(value != 1 for _, value in current.coefficients):
                raise ValueError(
                    "dual-gap SAT currently requires binary AMO inequality slacks"
                )
            literals = [
                self._literal_for(self.lp.variables[column])
                for column, _ in current.coefficients
            ]
            slack = self.vpool.id(f"dual-slack::{row_index}")
            kinds[slack] = "slack"
            for literal in literals:
                self.base_clauses.append([-slack, -literal])
            self.base_clauses.append([slack, *literals])
            raw_weights[slack] += coefficient
            self.gap_terms_before += 1

        incumbent_upper = self.incumbent.objective.total
        level_hardening_cap = (
            incumbent_upper - 1
            - self.certificate.integer_bound - self.constant
        )
        if self.channeling == "levels":
            # A conditional lower bound is much cheaper than asking the PB
            # network to rediscover it.  If x[i,k] is selected, every transfer
            # incident to i must select a pair containing k.  The sum of the
            # cheapest such residuals is therefore a valid lower bound.  The
            # analogous bound for a selected pair fixes both endpoint gates.
            transfer_data: dict[int, dict[str, object]] = {}
            incident: defaultdict[str, set[int]] = defaultdict(set)
            flight_by_id = {
                flight.id: flight for flight in self.instance.flights
            }
            for group, records in transfer_levels.items():
                transfer_index = int(group)
                transfer = self.instance.transfers[transfer_index]
                pair_cost = {
                    (key[2], key[3]): residual for key, residual in records
                }
                by_origin: defaultdict[str, list[int]] = defaultdict(list)
                by_destination: defaultdict[str, list[int]] = defaultdict(list)
                for key, residual in records:
                    by_origin[key[2]].append(residual)
                    by_destination[key[3]].append(residual)
                transfer_data[transfer_index] = {
                    "origin": transfer.origin,
                    "destination": transfer.destination,
                    "pair_cost": pair_cost,
                    "origin_min": {
                        gate: min(values) for gate, values in by_origin.items()
                    },
                    "destination_min": {
                        gate: min(values)
                        for gate, values in by_destination.items()
                    },
                }
                incident[transfer.origin].add(transfer_index)
                incident[transfer.destination].add(transfer_index)

            def transfer_minimum(
                transfer_index: int, fixed: dict[str, str]
            ) -> int:
                data = transfer_data[transfer_index]
                origin = str(data["origin"])
                destination = str(data["destination"])
                origin_gate = fixed.get(origin)
                destination_gate = fixed.get(destination)
                if origin_gate is not None and destination_gate is not None:
                    return int(data["pair_cost"][(origin_gate, destination_gate)])  # type: ignore[index]
                if origin_gate is not None:
                    return int(data["origin_min"][origin_gate])  # type: ignore[index]
                if destination_gate is not None:
                    return int(data["destination_min"][destination_gate])  # type: ignore[index]
                return 0

            forbidden_x: set[tuple[str, str]] = set()
            preprocessing_steps = 0
            for flight in self.instance.flights:
                for gate in flight.eligible_gates:
                    preprocessing_steps += 1
                    if preprocessing_steps % 128 == 0:
                        _check_encoding_deadline(deadline)
                    fixed = {flight.id: gate}
                    conditional = x_choice_residual.get((flight.id, gate), 0)
                    conditional += sum(
                        transfer_minimum(transfer_index, fixed)
                        for transfer_index in incident[flight.id]
                    )
                    if conditional > level_hardening_cap:
                        self.base_clauses.append([-self.x(flight.id, gate)])
                        forbidden_x.add((flight.id, gate))
                        self.x_hardened += 1

            for group, records in transfer_levels.items():
                transfer_index = int(group)
                transfer = self.instance.transfers[transfer_index]
                by_residual: defaultdict[int, list[VariableKey]] = defaultdict(list)
                for key, residual in records:
                    preprocessing_steps += 1
                    if preprocessing_steps % 128 == 0:
                        _check_encoding_deadline(deadline)
                    left_choice = (transfer.origin, key[2])
                    right_choice = (transfer.destination, key[3])
                    fixed = {
                        transfer.origin: key[2],
                        transfer.destination: key[3],
                    }
                    affected = incident[transfer.origin] | incident[transfer.destination]
                    conditional = (
                        x_choice_residual.get(left_choice, 0)
                        + x_choice_residual.get(right_choice, 0)
                        + sum(
                            transfer_minimum(other_transfer, fixed)
                            for other_transfer in affected
                        )
                    )
                    if (
                        left_choice in forbidden_x
                        or right_choice in forbidden_x
                        or conditional > level_hardening_cap
                    ):
                        self.base_clauses.append([
                            -self.x(transfer.origin, key[2]),
                            -self.x(transfer.destination, key[3]),
                        ])
                        self.z_hardened += 1
                    else:
                        by_residual[residual].append(key)
                levels: list[int] = []
                positive_levels: list[int] = []
                support_left: defaultdict[str, set[int]] = defaultdict(set)
                support_right: defaultdict[str, set[int]] = defaultdict(set)
                for residual, keys in sorted(by_residual.items()):
                    _check_encoding_deadline(deadline)
                    level = self.vpool.id(f"dual-level::{group}::{residual}")
                    kinds[level] = "z"
                    levels.append(level)
                    if residual:
                        raw_weights[level] += residual
                        positive_levels.append(level)
                    for key in keys:
                        support_left[key[2]].add(level)
                        support_right[key[3]].add(level)
                        self.base_clauses.append([
                            -self.x(transfer.origin, key[2]),
                            -self.x(transfer.destination, key[3]),
                            level,
                        ])
                # These support clauses are implied by the pair clauses and
                # exactly-one flight assignments, but expose the implication
                # to unit propagation as soon as one endpoint gate is fixed.
                for gate in flight_by_id[transfer.origin].eligible_gates:
                    if (transfer.origin, gate) in forbidden_x:
                        continue
                    support = sorted(support_left.get(gate, ()))
                    self.base_clauses.append([
                        -self.x(transfer.origin, gate), *support
                    ])
                for gate in flight_by_id[transfer.destination].eligible_gates:
                    if (transfer.destination, gate) in forbidden_x:
                        continue
                    support = sorted(support_right.get(gate, ()))
                    self.base_clauses.append([
                        -self.x(transfer.destination, gate), *support
                    ])
                if len(levels) > 1:
                    encoded = CardEnc.atmost(
                        lits=levels,
                        bound=1,
                        vpool=self.vpool,
                        encoding=EncType.seqcounter,
                    )
                    self.base_clauses.extend(encoded.clauses)
                if positive_levels:
                    z_groups[group].extend(positive_levels)

        # Canonicalize a*x + b*(1-x) into a constant plus one signed literal.
        canonical: dict[int, int] = {}
        for variable in sorted({abs(literal) for literal in raw_weights}):
            positive = raw_weights.get(variable, 0)
            negative = raw_weights.get(-variable, 0)
            common = min(positive, negative)
            self.constant += common
            if positive > negative:
                canonical[variable] = positive - negative
            elif negative > positive:
                canonical[-variable] = negative - positive

        hardening_cap = (
            incumbent_upper - 1
            - self.certificate.integer_bound - self.constant
        )
        kept: dict[int, int] = {}
        for literal, weight in canonical.items():
            if weight > hardening_cap:
                self.base_clauses.append([-literal])
                kind = kinds.get(abs(literal))
                if kind == "x":
                    self.x_hardened += 1
                elif kind == "z":
                    self.z_hardened += 1
                elif kind == "slack":
                    self.cliques_forced += 1
            else:
                kept[literal] = weight

        divisor = 0
        for weight in kept.values():
            divisor = gcd(divisor, weight)
        self.weight_gcd = max(1, divisor)
        self.weights = {
            literal: weight // self.weight_gcd
            for literal, weight in kept.items()
        }
        self.gap_terms_after = len(self.weights)

        grouped: list[list[int]] = []
        seen: set[int] = set()
        for source in (x_groups, z_groups):
            for literals in source.values():
                values = [
                    literal for literal in literals
                    if literal in self.weights
                ]
                if values:
                    grouped.append(values)
                    seen.update(values)
        grouped.extend(
            [literal] for literal in self.weights if literal not in seen
        )
        self.groups = grouped

        report = compute_bound_report(self.instance, include_lp=False).to_dict()
        report["walking_lp_lb"] = self.certificate.lp_lower_bound
        report["walking_lb"] = max(
            report["walking_lb"], self.certificate.lp_lower_bound,
            self.certificate.integer_bound + self.constant,
        )
        report["integer_dual_lb"] = self.certificate.integer_bound
        report["dual_gap_constant"] = self.constant
        self.bound_components = report
        self.gap_encoding_time = perf_counter() - started
        self._prepared = True

    def _scaled_groups(self) -> list[list[tuple[int, int]]]:
        return [
            [(literal, self.weights[literal]) for literal in group]
            for group in self.groups
            if group
        ]

    def _residual(self, model: Iterable[int]) -> int:
        signed = set(model)
        return sum(
            weight for literal, weight in self.weights.items()
            if literal in signed
        )

    def _decode_and_check(
        self, model: list[int], threshold: int | None = None
    ) -> tuple[dict[str, str], ObjectiveBreakdown, int]:
        assert self.certificate is not None
        assignments = self.decode_assignments(model)
        objective = self.evaluate(assignments)
        encoded = (
            self.certificate.integer_bound
            + self.constant
            + self.weight_gcd * self._residual(model)
        )
        if encoded != objective.total:
            raise RuntimeError(
                f"dual-gap mismatch: formula (12)={objective.total}, encoded={encoded}"
            )
        if threshold is not None and objective.total > threshold:
            raise RuntimeError(
                f"dual-gap encoding accepted cost {objective.total} > {threshold}"
            )
        return assignments, objective, self._residual(model)

    def _initial_bounds(self) -> tuple[int, int, int, int]:
        assert self.certificate is not None and self.incumbent is not None
        base = self.certificate.integer_bound + self.constant
        lower = max(base, int(self.bound_components["walking_lb"]))
        upper = self.incumbent.objective.total
        lower_units = max(0, (lower - base + self.weight_gcd - 1) // self.weight_gcd)
        upper_units, remainder = divmod(upper - base, self.weight_gcd)
        if remainder:
            raise RuntimeError("incumbent is not aligned with dual-gap GCD")
        return base, lower_units, upper_units, upper


class DualGapSATModel(_DualGapBase):
    """Exact SAT optimization of the integer LP-dual gap objective."""

    def solve(
        self,
        solver: str = "g3",
        search: str = "adaptive",
        encoder: str = "pb-amo-adder",
        timeout: float | None = None,
    ) -> GapSolution:
        if search not in {"binary", "linear", "adaptive"}:
            raise ValueError("search must be 'binary', 'linear', or 'adaptive'")
        if solver.lower() in {"ks", "ks4", "kissat", "kissat4", "kissat404"}:
            raise ValueError(
                "Kissat in PySAT ignores assumptions; it cannot be used by "
                "the reusable dual-gap encoding"
            )
        if encoder not in {"bdd", "gte", "pb-amo-mdd", "pb-amo-adder"}:
            raise ValueError(
                "gap-SAT encoder must be bdd, gte, pb-amo-mdd, or pb-amo-adder"
            )
        started = perf_counter()
        deadline = None if timeout is None else started + timeout
        try:
            self.prepare(deadline)
        except _EncodingTimeout:
            return self._timeout_before_search(started, search, encoder)
        assert self.certificate is not None and self.incumbent is not None
        base, lower_units, upper_units, _ = self._initial_bounds()
        initial_lower = min(
            self.incumbent.objective.total,
            base + self.weight_gcd * lower_units,
        )
        initial_upper = self.incumbent.objective.total
        best_objective = self.incumbent.objective
        best_assignments = self.incumbent.assignments
        time_to_best = self.incumbent.elapsed
        attempts: list[BoundAttempt] = []
        solve_calls = 0
        pb_clauses = 0

        if lower_units >= upper_units:
            elapsed = perf_counter() - started
            return self._solution(
                "OPTIMUM", best_objective, best_assignments,
                initial_upper, initial_upper, solve_calls, attempts,
                pb_clauses, time_to_best, elapsed, started,
                search, encoder,
            )

        if encoder == "bdd":
            return self._solve_fixed_bdd(
                solver=solver,
                search=search,
                deadline=deadline,
                started=started,
                base=base,
                lower_units=lower_units,
                upper_units=upper_units,
                initial_lower=initial_lower,
                initial_upper=initial_upper,
                best_objective=best_objective,
                best_assignments=best_assignments,
                time_to_best=time_to_best,
            )

        try:
            groups = self._scaled_groups()
            network_started = perf_counter()
            if encoder == "pb-amo-adder":
                network = _ReusableBinaryAdderEncoder(
                    self.vpool, groups, tag="dual-gap", deadline=deadline
                )
            elif encoder == "pb-amo-mdd":
                network = _ReusableMDDEncoder(
                    self.vpool, groups, cap=upper_units - 1,
                    tag="dual-gap", deadline=deadline,
                )
            else:
                network = _ReusableTotalizerEncoder(
                    self.vpool, groups, cap=upper_units - 1,
                    tag="dual-gap", deadline=deadline,
                )
            self.gap_encoding_time += perf_counter() - network_started
        except _EncodingTimeout:
            return self._solution(
                "TIME_LIMIT", best_objective, best_assignments,
                initial_lower, initial_upper, solve_calls, attempts,
                0, time_to_best, None, started, search, encoder,
            )
        pb_clauses = len(network.clauses)

        with Solver(
            name=solver,
            bootstrap_with=[*self.base_clauses, *network.clauses],
        ) as sat:
            while lower_units < upper_units:
                bound_units = _next_bound(search, lower_units, upper_units)
                threshold = base + self.weight_gcd * bound_units
                if isinstance(network, _ReusableTotalizerEncoder):
                    assumption = network.assumption_for(bound_units)
                    assumptions = [] if assumption is None else [assumption]
                else:
                    assumptions = network.assumptions_for(bound_units)
                call_started = perf_counter()
                solve_calls += 1
                satisfiable = _solve_limited(
                    sat,
                    assumptions,
                    None if deadline is None else deadline - perf_counter(),
                )
                call_elapsed = perf_counter() - call_started
                if satisfiable is None:
                    attempts.append(BoundAttempt(
                        threshold, False, None, call_elapsed, timed_out=True
                    ))
                    break
                if not satisfiable:
                    attempts.append(BoundAttempt(
                        threshold, False, None, call_elapsed
                    ))
                    lower_units = bound_units + 1
                    continue
                assignments, objective, objective_units = self._decode_and_check(
                    sat.get_model(), threshold
                )
                attempts.append(BoundAttempt(
                    threshold, True, objective.total, call_elapsed
                ))
                if objective.total < best_objective.total:
                    best_objective = objective
                    best_assignments = assignments
                    upper_units = objective_units
                    time_to_best = perf_counter() - started

        lower = min(best_objective.total, base + self.weight_gcd * lower_units)
        optimal = lower_units >= upper_units
        elapsed = perf_counter() - started
        return self._solution(
            "OPTIMUM" if optimal else "TIME_LIMIT",
            best_objective,
            best_assignments,
            best_objective.total if optimal else lower,
            best_objective.total,
            solve_calls,
            attempts,
            pb_clauses,
            time_to_best,
            elapsed if optimal else None,
            started,
            search,
            encoder,
        )

    def _solve_fixed_bdd(
        self,
        *,
        solver: str,
        search: str,
        deadline: float | None,
        started: float,
        base: int,
        lower_units: int,
        upper_units: int,
        initial_lower: int,
        initial_upper: int,
        best_objective: ObjectiveBreakdown,
        best_assignments: dict[str, str],
        time_to_best: float,
    ) -> GapSolution:
        literals = list(self.weights)
        weights = [self.weights[literal] for literal in literals]
        attempts: list[BoundAttempt] = []
        solve_calls = 0
        total_pb_clauses = 0
        maximum_variable = self.vpool.top

        while lower_units < upper_units:
            if deadline is not None and perf_counter() >= deadline:
                break
            bound_units = _next_bound(search, lower_units, upper_units)
            threshold = base + self.weight_gcd * bound_units
            encoding_started = perf_counter()
            encoded = PBEnc.leq(
                lits=literals,
                weights=weights,
                bound=bound_units,
                top_id=self.vpool.top,
                encoding=PBEncType.bdd,
            )
            self.gap_encoding_time += perf_counter() - encoding_started
            total_pb_clauses += len(encoded.clauses)
            maximum_variable = max(maximum_variable, encoded.nv)
            call_started = perf_counter()
            with Solver(
                name=solver,
                bootstrap_with=[*self.base_clauses, *encoded.clauses],
            ) as sat:
                solve_calls += 1
                satisfiable = _solve_limited(
                    sat,
                    [],
                    None if deadline is None else deadline - perf_counter(),
                )
                call_elapsed = perf_counter() - call_started
                if satisfiable is None:
                    attempts.append(BoundAttempt(
                        threshold, False, None, call_elapsed, timed_out=True
                    ))
                    break
                if not satisfiable:
                    attempts.append(BoundAttempt(
                        threshold, False, None, call_elapsed
                    ))
                    lower_units = bound_units + 1
                    continue
                assignments, objective, objective_units = self._decode_and_check(
                    sat.get_model(), threshold
                )
                attempts.append(BoundAttempt(
                    threshold, True, objective.total, call_elapsed
                ))
                if objective.total < best_objective.total:
                    best_objective = objective
                    best_assignments = assignments
                    upper_units = objective_units
                    time_to_best = perf_counter() - started

        lower = min(best_objective.total, base + self.weight_gcd * lower_units)
        optimal = lower_units >= upper_units
        result = self._solution(
            "OPTIMUM" if optimal else "TIME_LIMIT",
            best_objective,
            best_assignments,
            best_objective.total if optimal else lower,
            best_objective.total,
            solve_calls,
            attempts,
            total_pb_clauses,
            time_to_best,
            perf_counter() - started if optimal else None,
            started,
            search,
            "bdd",
        )
        return replace(result, variables=maximum_variable)

    def _timeout_before_search(
        self, started: float, search: str, encoder: str
    ) -> GapSolution:
        incumbent = self.incumbent or karsu_upper_bound(self.instance)
        return DualGapSATModel._solution(
            self,
            "TIME_LIMIT",
            None if incumbent is None else incumbent.objective,
            {} if incumbent is None else incumbent.assignments,
            None,
            None if incumbent is None else incumbent.objective.total,
            0,
            [],
            0,
            None if incumbent is None else incumbent.elapsed,
            None,
            started,
            search,
            encoder,
        )

    def _solution(
        self,
        status: str,
        objective: ObjectiveBreakdown | None,
        assignments: dict[str, str],
        lower: int | None,
        upper: int | None,
        solve_calls: int,
        attempts: list[BoundAttempt],
        pb_clauses: int,
        time_to_best: float | None,
        time_to_proof: float | None,
        started: float,
        search: str,
        encoder: str,
    ) -> GapSolution:
        certificate = self.certificate
        elapsed = perf_counter() - started
        sat_elapsed = sum(attempt.elapsed for attempt in attempts)
        return GapSolution(
            status=status,
            objective=objective,
            assignments=assignments,
            lower_bound=lower,
            upper_bound=upper,
            variables=self.vpool.top,
            base_clauses=len(self.base_clauses),
            pb_clauses=pb_clauses,
            solve_calls=solve_calls,
            attempts=tuple(attempts),
            time_to_best=time_to_best,
            time_to_proof=time_to_proof,
            preprocess_time=self.gap_encoding_time,
            sat_time=sat_elapsed,
            gurobi_time=0.0,
            heuristic_method=None if self.incumbent is None else self.incumbent.method,
            heuristic_time=0.0 if self.incumbent is None else self.incumbent.elapsed,
            bound_components=self.bound_components,
            lp_bound=None if certificate is None else certificate.lp_lower_bound,
            integer_dual_bound=None if certificate is None else certificate.integer_bound,
            dual_gap=(
                None if certificate is None or upper is None
                else upper - certificate.integer_bound
            ),
            dual_certificate_valid=False if certificate is None else certificate.valid,
            dual_certificate_hash=None if certificate is None else certificate.digest,
            gap_terms_before=self.gap_terms_before,
            gap_terms_after=self.gap_terms_after,
            x_hardened=self.x_hardened,
            z_hardened=self.z_hardened,
            cliques_forced=self.cliques_forced,
            gap_encoding_time=self.gap_encoding_time,
            gap_sat_time=sat_elapsed,
            mip_polish_time=0.0,
            selected_route="lp-gap-sat",
            encoder=encoder,
            search=search,
            remote_optimum=self.instance.remote_limit,
            remote_lower_bound=self.instance.remote_limit,
            remote_upper_bound=self.instance.remote_limit,
        )


class DualGapMaxSATModel(_DualGapBase):
    """Core-guided MaxSAT over the exact integer dual-gap objective."""

    def solve(
        self,
        solver: str = "g3",
        engine: str = "rc2",
        timeout: float | None = None,
    ) -> GapSolution:
        if engine not in {"rc2", "stratified"}:
            raise ValueError("engine must be 'rc2' or 'stratified'")
        started = perf_counter()
        deadline = None if timeout is None else started + timeout
        try:
            self.prepare(deadline)
        except _EncodingTimeout:
            incumbent = self.incumbent or karsu_upper_bound(self.instance)
            timed_out = DualGapSATModel._timeout_before_search(
                self, started, "maxsat", "maxsat"
            )
            return replace(
                timed_out,
                objective=(None if incumbent is None else incumbent.objective),
                assignments=({} if incumbent is None else incumbent.assignments),
                selected_route="lp-gap-maxsat",
                encoder=None,
                search=None,
            )
        assert self.incumbent is not None and self.certificate is not None
        formula_started = perf_counter()
        formula = WCNF()
        for clause in self.base_clauses:
            formula.append(clause)
        for literal, weight in self.weights.items():
            formula.append([-literal], weight=weight)
        self.gap_encoding_time += perf_counter() - formula_started
        rc2_class = RC2 if engine == "rc2" else RC2Stratified
        interrupted = threading.Event()
        model = None
        lower_units = 0
        maxsat_started = perf_counter()
        with rc2_class(formula, solver=solver) as rc2:
            timer = None
            if deadline is not None:
                remaining = max(0.0, deadline - perf_counter())

                def interrupt() -> None:
                    interrupted.set()
                    rc2.oracle.interrupt()

                timer = threading.Timer(remaining, interrupt)
                timer.daemon = True
                timer.start()
            try:
                model = rc2.compute(expect_interrupt=deadline is not None)
                lower_units = int(rc2.cost)
            finally:
                if timer is not None:
                    timer.cancel()
                try:
                    rc2.oracle.clear_interrupt()
                except AttributeError:
                    pass

        base = self.certificate.integer_bound + self.constant
        incumbent = self.incumbent
        if interrupted.is_set():
            lower = min(
                incumbent.objective.total,
                max(
                    int(self.bound_components["walking_lb"]),
                    base + self.weight_gcd * lower_units,
                ),
            )
            status = "TIME_LIMIT"
            objective = incumbent.objective
            assignments = incumbent.assignments
            proof = None
        elif model is None:
            lower = incumbent.objective.total
            status = "OPTIMUM"
            objective = incumbent.objective
            assignments = incumbent.assignments
            proof = perf_counter() - started
        else:
            candidate_assignments, candidate, _ = self._decode_and_check(model)
            if candidate.total < incumbent.objective.total:
                objective = candidate
                assignments = candidate_assignments
            else:
                objective = incumbent.objective
                assignments = incumbent.assignments
            lower = objective.total
            status = "OPTIMUM"
            proof = perf_counter() - started

        elapsed = perf_counter() - started
        maxsat_elapsed = perf_counter() - maxsat_started
        return GapSolution(
            status=status,
            objective=objective,
            assignments=assignments,
            lower_bound=lower,
            upper_bound=objective.total,
            variables=self.vpool.top,
            base_clauses=len(self.base_clauses),
            pb_clauses=0,
            solve_calls=1,
            attempts=(),
            time_to_best=(
                elapsed if objective.total < incumbent.objective.total
                else incumbent.elapsed
            ),
            time_to_proof=proof,
            preprocess_time=self.gap_encoding_time,
            sat_time=maxsat_elapsed,
            gurobi_time=0.0,
            heuristic_method=incumbent.method,
            heuristic_time=incumbent.elapsed,
            bound_components=self.bound_components,
            lp_bound=self.certificate.lp_lower_bound,
            integer_dual_bound=self.certificate.integer_bound,
            dual_gap=objective.total - self.certificate.integer_bound,
            dual_certificate_valid=self.certificate.valid,
            dual_certificate_hash=self.certificate.digest,
            gap_terms_before=self.gap_terms_before,
            gap_terms_after=self.gap_terms_after,
            x_hardened=self.x_hardened,
            z_hardened=self.z_hardened,
            cliques_forced=self.cliques_forced,
            gap_encoding_time=self.gap_encoding_time,
            gap_sat_time=maxsat_elapsed,
            mip_polish_time=0.0,
            selected_route="lp-gap-maxsat",
            encoder=None,
            search=None,
            remote_optimum=self.instance.remote_limit,
            remote_lower_bound=self.instance.remote_limit,
            remote_upper_bound=self.instance.remote_limit,
        )


class DualGapRoundingSatModel(_DualGapBase):
    """Native OPB optimizer using RoundingSat when its binary is installed."""

    @staticmethod
    def executable() -> str:
        configured = os.environ.get("ROUNDINGSAT_BIN")
        candidate = configured or shutil.which("roundingsat")
        if not candidate or not Path(candidate).is_file():
            raise RuntimeError(
                "RoundingSat was requested but no binary was found; set "
                "ROUNDINGSAT_BIN=/path/to/roundingsat"
            )
        return str(candidate)

    @staticmethod
    def _linear_expression(terms: list[tuple[int, int]]) -> str:
        if not terms:
            return "+0 x1"
        return " ".join(
            f"{coefficient:+d} x{variable}"
            for variable, coefficient in terms
            if coefficient
        )

    def _write_opb(self, path: Path, cap: int) -> None:
        objective_by_variable: defaultdict[int, int] = defaultdict(int)
        negative_constant = 0
        for literal, weight in self.weights.items():
            if literal > 0:
                objective_by_variable[literal] += weight
            else:
                objective_by_variable[-literal] -= weight
                negative_constant += weight
        objective_terms = sorted(objective_by_variable.items())
        lines = [
            f"* #variable= {self.vpool.top} #constraint= {len(self.base_clauses) + 1}",
            f"min: {self._linear_expression(objective_terms)} ;",
        ]
        for clause in self.base_clauses:
            coefficients: defaultdict[int, int] = defaultdict(int)
            negative = 0
            for literal in clause:
                if literal > 0:
                    coefficients[literal] += 1
                else:
                    coefficients[-literal] -= 1
                    negative += 1
            lines.append(
                f"{self._linear_expression(sorted(coefficients.items()))} "
                f">= {1 - negative} ;"
            )
        # sum(weight * literal_truth) <= cap
        lines.append(
            f"{self._linear_expression(objective_terms)} "
            f"<= {cap - negative_constant} ;"
        )
        path.write_text("\n".join(lines) + "\n", encoding="ascii")

    @staticmethod
    def _parse_model(output: str) -> list[int] | None:
        values: list[int] = []
        for line in output.splitlines():
            if not line.startswith("v "):
                continue
            for token in line.split()[1:]:
                negative = token.startswith("-")
                name = token[1:] if negative else token
                if name.startswith("x") and name[1:].isdigit():
                    variable = int(name[1:])
                    values.append(-variable if negative else variable)
        return values or None

    def solve(self, timeout: float | None = None) -> GapSolution:
        started = perf_counter()
        deadline = None if timeout is None else started + timeout
        try:
            self.prepare(deadline)
        except _EncodingTimeout:
            timed_out = DualGapSATModel._timeout_before_search(
                self, started, "roundingsat", "roundingsat"
            )
            return replace(
                timed_out,
                selected_route="lp-gap-roundingsat",
                encoder=None,
                search=None,
            )
        assert self.certificate is not None and self.incumbent is not None
        base, lower_units, upper_units, _ = self._initial_bounds()
        incumbent = self.incumbent
        if lower_units >= upper_units:
            elapsed = perf_counter() - started
            return GapSolution(
                "OPTIMUM", incumbent.objective, incumbent.assignments,
                incumbent.objective.total, incumbent.objective.total,
                self.vpool.top, len(self.base_clauses), 0, 0, (),
                incumbent.elapsed, elapsed, self.gap_encoding_time, 0.0, 0.0,
                incumbent.method, incumbent.elapsed, self.bound_components,
                self.certificate.lp_lower_bound,
                self.certificate.integer_bound,
                incumbent.objective.total - self.certificate.integer_bound,
                True, self.certificate.digest, self.gap_terms_before,
                self.gap_terms_after, self.x_hardened, self.z_hardened,
                self.cliques_forced, self.gap_encoding_time, 0.0, 0.0,
                "lp-gap-roundingsat", remote_optimum=self.instance.remote_limit,
                remote_lower_bound=self.instance.remote_limit,
                remote_upper_bound=self.instance.remote_limit,
            )

        executable = self.executable()
        remaining = None if deadline is None else max(0.001, deadline - perf_counter())
        with tempfile.TemporaryDirectory(prefix="agap-gap-") as directory:
            path = Path(directory) / "model.opb"
            self._write_opb(path, upper_units - 1)
            command = [executable, "--print-sol=1", "--verbosity=0"]
            if remaining is not None:
                command.append(f"--time-limit={remaining}")
            command.append(str(path))
            try:
                completed = subprocess.run(
                    command,
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=None if remaining is None else remaining + 1.0,
                )
                output = completed.stdout
                externally_timed_out = False
            except subprocess.TimeoutExpired as error:
                output = error.stdout or ""
                if isinstance(output, bytes):
                    output = output.decode("utf-8", errors="replace")
                externally_timed_out = True

        elapsed = perf_counter() - started
        model = self._parse_model(output)
        optimum = "s OPTIMUM FOUND" in output
        unsat = "s UNSATISFIABLE" in output
        objective = incumbent.objective
        assignments = incumbent.assignments
        time_to_best = incumbent.elapsed
        if model is not None:
            candidate_assignments, candidate, _ = self._decode_and_check(
                model, incumbent.objective.total - 1
            )
            if candidate.total < objective.total:
                objective = candidate
                assignments = candidate_assignments
                time_to_best = elapsed
        if optimum:
            lower = objective.total
            status = "OPTIMUM"
        elif unsat:
            lower = incumbent.objective.total
            status = "OPTIMUM"
        else:
            lower = min(
                objective.total,
                max(
                    int(self.bound_components["walking_lb"]),
                    base + self.weight_gcd * lower_units,
                ),
            )
            status = "TIME_LIMIT"
        if not optimum and not unsat and not externally_timed_out:
            # UNKNOWN is a valid timeout outcome; other exits are configuration
            # errors and must not silently become benchmark observations.
            if (
                "s UNKNOWN" not in output
                and "s TIMELIMIT" not in output
                and completed.returncode != 0
            ):
                raise RuntimeError(
                    "RoundingSat failed: " + (completed.stderr.strip() or output.strip())
                )
        return GapSolution(
            status=status,
            objective=objective,
            assignments=assignments,
            lower_bound=lower,
            upper_bound=objective.total,
            variables=self.vpool.top,
            base_clauses=len(self.base_clauses),
            pb_clauses=1,
            solve_calls=1,
            attempts=(),
            time_to_best=time_to_best,
            time_to_proof=elapsed if status == "OPTIMUM" else None,
            preprocess_time=self.gap_encoding_time,
            sat_time=max(0.0, elapsed - self.gap_encoding_time),
            gurobi_time=0.0,
            heuristic_method=incumbent.method,
            heuristic_time=incumbent.elapsed,
            bound_components=self.bound_components,
            lp_bound=self.certificate.lp_lower_bound,
            integer_dual_bound=self.certificate.integer_bound,
            dual_gap=objective.total - self.certificate.integer_bound,
            dual_certificate_valid=True,
            dual_certificate_hash=self.certificate.digest,
            gap_terms_before=self.gap_terms_before,
            gap_terms_after=self.gap_terms_after,
            x_hardened=self.x_hardened,
            z_hardened=self.z_hardened,
            cliques_forced=self.cliques_forced,
            gap_encoding_time=self.gap_encoding_time,
            gap_sat_time=max(0.0, elapsed - self.gap_encoding_time),
            mip_polish_time=0.0,
            selected_route="lp-gap-roundingsat",
            remote_optimum=self.instance.remote_limit,
            remote_lower_bound=self.instance.remote_limit,
            remote_upper_bound=self.instance.remote_limit,
        )


def solve_flow_gap_sat_mip(
    instance: AGAPInstance,
    timeout: float,
    sat_ratio: float = 0.25,
    solver: str = "cadical195",
    encoder: str = "pb-amo-adder",
    search: str = "adaptive",
    dual_mode: str = "rounded",
    gap_engine: str = "incremental",
    mip_polish_time: float = 0.0,
    channeling: str = "levels",
    seed: int = 1,
    threads: int = 1,
    mip_focus: int = 0,
    use_symmetry: bool = False,
    use_preprocess: bool = True,
) -> GapSolution:
    """SAT-assisted exact hybrid with a conservative feature router.

    The SAT fraction includes LP construction, dual certification, CNF and SAT
    solving.  Any remaining wall time is handed to the unchanged transportation
    MIP.  Only an incumbent is shared with Gurobi; conditional z hardenings stay
    inside the better-than-incumbent SAT subproblem.
    """

    if sat_ratio not in {0.10, 0.25, 0.50}:
        raise ValueError("sat_ratio must be one of 0.10, 0.25, 0.50")
    if mip_polish_time not in {0.0, 2.0, 5.0}:
        raise ValueError("mip_polish_time must be one of 0, 2, 5")
    if gap_engine not in {"incremental", "maxsat", "roundingsat"}:
        raise ValueError(
            "gap_engine must be 'incremental', 'maxsat', or 'roundingsat'"
        )
    if timeout <= 0:
        raise ValueError("timeout must be positive")

    from .mip import GurobiMIPModel

    started = perf_counter()
    heuristic = karsu_upper_bound(instance)
    if heuristic is None:
        raise RuntimeError("K21 heuristic did not produce an incumbent")
    incumbent = heuristic
    polish_elapsed = 0.0
    polish_gurobi = 0.0

    if mip_polish_time > 0 and perf_counter() - started < timeout:
        polish_started = perf_counter()
        polished = GurobiMIPModel(instance).solve(
            timeout=min(mip_polish_time, max(0.001, timeout - (perf_counter() - started))),
            threads=threads,
            seed=seed,
            flow_fixed=True,
            warm_start=heuristic.assignments,
            mip_focus=mip_focus,
        )
        polish_elapsed = perf_counter() - polish_started
        polish_gurobi = polished.gurobi_time
        if (
            polished.objective is not None
            and polished.objective.total < incumbent.objective.total
        ):
            incumbent = HeuristicResult(
                assignments=polished.assignments,
                objective=polished.objective,
                method="gurobi-polish",
                elapsed=perf_counter() - started,
            )
        if polished.status == "OPTIMUM":
            report = compute_bound_report(instance, include_lp=False).to_dict()
            return GapSolution(
                status="OPTIMUM",
                objective=polished.objective,
                assignments=polished.assignments,
                lower_bound=polished.lower_bound,
                upper_bound=polished.upper_bound,
                variables=polished.variables,
                base_clauses=0,
                pb_clauses=0,
                solve_calls=0,
                attempts=(),
                time_to_best=polished.time_to_best,
                time_to_proof=perf_counter() - started,
                preprocess_time=polished.preprocess_time,
                sat_time=0.0,
                gurobi_time=polish_gurobi,
                heuristic_method="gurobi-polish",
                heuristic_time=heuristic.elapsed,
                bound_components=report,
                lp_bound=None,
                integer_dual_bound=None,
                dual_gap=None,
                dual_certificate_valid=False,
                dual_certificate_hash=None,
                gap_terms_before=0,
                gap_terms_after=0,
                x_hardened=0,
                z_hardened=0,
                cliques_forced=0,
                gap_encoding_time=0.0,
                gap_sat_time=0.0,
                mip_polish_time=polish_elapsed,
                selected_route="mip-polish",
                constraints=polished.constraints,
                remote_optimum=polished.remote_optimum,
                remote_lower_bound=polished.remote_lower_bound,
                remote_upper_bound=polished.remote_upper_bound,
                mip_gap=polished.mip_gap,
            )

    sat_deadline = started + timeout * sat_ratio
    model_class = {
        "incremental": DualGapSATModel,
        "maxsat": DualGapMaxSATModel,
        "roundingsat": DualGapRoundingSatModel,
    }[gap_engine]
    gap_model = model_class(
        instance,
        dual_mode=dual_mode,
        channeling=channeling,
        use_symmetry=use_symmetry,
        use_preprocess=use_preprocess,
        incumbent=incumbent,
    )
    gap_solution: GapSolution | None = None
    estimated_lp_columns = estimate_walking_lp_columns(instance)
    skip_gap_for_size = timeout <= 60.0 and estimated_lp_columns > 30_000
    selected_route = (
        "flow-mip-size-router" if skip_gap_for_size else "flow-mip"
    )
    if not skip_gap_for_size and perf_counter() < sat_deadline:
        try:
            gap_model.prepare(sat_deadline)
        except _EncodingTimeout:
            pass
        if gap_model._prepared and gap_model.certificate is not None:
            dual_gap = incumbent.objective.total - gap_model.certificate.integer_bound
            # These thresholds are intentionally conservative defaults.  They
            # are global preset parameters, not per-test oracle decisions.
            use_gap = (
                dual_gap <= 2_000
                and gap_model.gap_terms_after <= 30_000
                and len(gap_model.base_clauses) <= 2_000_000
            )
            if use_gap and perf_counter() < sat_deadline:
                selected_route = f"gap-{gap_engine}"
                remaining_sat = max(0.001, sat_deadline - perf_counter())
                if gap_engine == "incremental":
                    gap_solution = gap_model.solve(
                        solver=solver,
                        search=search,
                        encoder=encoder,
                        timeout=remaining_sat,
                    )
                elif gap_engine == "maxsat":
                    gap_solution = gap_model.solve(
                        solver=solver,
                        engine="rc2",
                        timeout=remaining_sat,
                    )
                else:
                    gap_solution = gap_model.solve(timeout=remaining_sat)
                if gap_solution.objective is not None and (
                    gap_solution.objective.total < incumbent.objective.total
                ):
                    incumbent = HeuristicResult(
                        assignments=gap_solution.assignments,
                        objective=gap_solution.objective,
                        method=selected_route,
                        elapsed=perf_counter() - started,
                    )
                if gap_solution.status == "OPTIMUM":
                    return replace(
                        gap_solution,
                        gurobi_time=polish_gurobi,
                        mip_polish_time=polish_elapsed,
                        selected_route=selected_route,
                        time_to_proof=perf_counter() - started,
                    )

    elapsed_before_mip = perf_counter() - started
    remaining = max(0.001, timeout - elapsed_before_mip)
    mip = GurobiMIPModel(instance).solve(
        timeout=remaining,
        threads=threads,
        seed=seed,
        flow_fixed=True,
        warm_start=incumbent.assignments,
        fixed_zero=None,
        mip_focus=mip_focus,
    )
    total_elapsed = perf_counter() - started
    candidates = [
        item for item in (
            incumbent,
            None if mip.objective is None else HeuristicResult(
                mip.assignments, mip.objective, "gurobi-fallback", total_elapsed
            ),
        )
        if item is not None
    ]
    best = min(candidates, key=lambda item: item.objective.total)
    lower_candidates = [
        value for value in (
            mip.lower_bound,
            None if gap_solution is None else gap_solution.lower_bound,
        )
        if value is not None
    ]
    lower = max(lower_candidates) if lower_candidates else None
    upper = best.objective.total
    optimal = lower is not None and lower >= upper
    certificate = gap_model.certificate
    report = (
        gap_model.bound_components
        if gap_model.bound_components
        else compute_bound_report(instance, include_lp=False).to_dict()
    )
    return GapSolution(
        status="OPTIMUM" if optimal else mip.status,
        objective=best.objective,
        assignments=best.assignments,
        lower_bound=upper if optimal else lower,
        upper_bound=upper,
        variables=(
            gap_model.vpool.top if gap_model._prepared else mip.variables
        ),
        base_clauses=len(gap_model.base_clauses),
        pb_clauses=0 if gap_solution is None else gap_solution.pb_clauses,
        solve_calls=0 if gap_solution is None else gap_solution.solve_calls,
        attempts=() if gap_solution is None else gap_solution.attempts,
        time_to_best=(
            best.elapsed if best.method != "gurobi-fallback"
            else (
                total_elapsed if mip.time_to_best is None
                else elapsed_before_mip + mip.time_to_best
            )
        ),
        time_to_proof=total_elapsed if optimal else None,
        preprocess_time=(
            gap_model.gap_encoding_time + mip.preprocess_time
        ),
        sat_time=0.0 if gap_solution is None else gap_solution.sat_time,
        gurobi_time=polish_gurobi + mip.gurobi_time,
        heuristic_method=best.method,
        heuristic_time=heuristic.elapsed,
        bound_components=report,
        lp_bound=None if certificate is None else certificate.lp_lower_bound,
        integer_dual_bound=None if certificate is None else certificate.integer_bound,
        dual_gap=None if certificate is None else upper - certificate.integer_bound,
        dual_certificate_valid=False if certificate is None else certificate.valid,
        dual_certificate_hash=None if certificate is None else certificate.digest,
        gap_terms_before=gap_model.gap_terms_before,
        gap_terms_after=gap_model.gap_terms_after,
        x_hardened=gap_model.x_hardened,
        z_hardened=gap_model.z_hardened,
        cliques_forced=gap_model.cliques_forced,
        gap_encoding_time=gap_model.gap_encoding_time,
        gap_sat_time=0.0 if gap_solution is None else gap_solution.gap_sat_time,
        mip_polish_time=polish_elapsed,
        selected_route=selected_route,
        encoder=encoder if gap_engine == "incremental" else None,
        search=search if gap_engine == "incremental" else None,
        constraints=mip.constraints,
        remote_optimum=mip.remote_optimum,
        remote_lower_bound=mip.remote_lower_bound,
        remote_upper_bound=mip.remote_upper_bound,
        mip_gap=mip.mip_gap,
    )
