from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, replace
import hashlib
from math import gcd
from pathlib import Path
import re
import signal
import shutil
import subprocess
import tempfile
import threading
from time import perf_counter
from typing import Iterable

from pysat.examples.rc2 import RC2, RC2Stratified
from pysat.formula import WCNF
from pysat.pb import EncType as PBEncType
from pysat.pb import PBEnc
from pysat.solvers import Solver

from .bounds import compute_bound_report
from .heuristics import HeuristicResult, karsu_upper_bound
from .incremental import IncrementalSATModel
from .instance import AGAPInstance
from .model import MaxSATModel, ObjectiveBreakdown, Solution


@dataclass(frozen=True)
class TerminalAxis:
    terminal: str
    gates: tuple[str, ...]
    heights: tuple[int, ...]


@dataclass(frozen=True)
class LayoutDescription:
    valid: bool
    mode: str
    remote: str | None
    axes: tuple[TerminalAxis, ...]
    cross_modes: tuple[tuple[str, str, str, int], ...]
    remote_modes: tuple[tuple[str, str, int], ...]
    reason: str | None = None

    def axis(self, terminal: str) -> TerminalAxis:
        return next(item for item in self.axes if item.terminal == terminal)

    def cross(self, left: str, right: str) -> tuple[str, int]:
        for first, second, mode, base in self.cross_modes:
            if (first, second) == (left, right) or (first, second) == (right, left):
                return mode, base
        raise KeyError((left, right))

    def remote_rule(self, terminal: str) -> tuple[str, int]:
        for current, mode, base in self.remote_modes:
            if current == terminal:
                return mode, base
        raise KeyError(terminal)


@dataclass(frozen=True)
class LayoutSolution:
    status: str
    objective: ObjectiveBreakdown | None
    assignments: dict[str, str]
    variables: int
    hard_clauses: int
    soft_clauses: int
    lower_bound: int | None
    upper_bound: int | None
    bound_source: str
    time_to_best: float | None = None
    time_to_proof: float | None = None
    sat_time: float = 0.0
    heuristic_method: str | None = None
    heuristic_time: float = 0.0
    preprocess_time: float = 0.0
    solve_calls: int = 0
    objective_encoding: str = "layout-rect"
    layout_mode: str | None = None
    distance_reconstruction_valid: bool = False
    membership_variables: int = 0
    rectangle_terms: int = 0
    distinct_soft_clauses: int = 0
    maxpre_time: float = 0.0
    external_solver: str | None = None
    external_solver_version: str | None = None
    external_lower_bound: int | None = None
    selected_route: str | None = None
    bound_components: dict | None = None
    gurobi_time: float = 0.0
    constraints: int | None = None
    remote_optimum: int | None = None
    remote_lower_bound: int | None = None
    remote_upper_bound: int | None = None
    mip_gap: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def detect_layout(instance: AGAPInstance) -> LayoutDescription:
    """Recognize the two ordered-terminal layouts used by the K21 replicas.

    Recognition is data driven.  Gate names and generator metadata are never
    consulted, and every entry of the distance matrix is reconstructed before
    the result is accepted.
    """

    if len(instance.remote_gates) != 1:
        return LayoutDescription(False, "unsupported", None, (), (), (),
                                 "layout-rect requires one common apron")
    remote = instance.remote_gates[0]
    fixed = [gate for gate in instance.gates if gate.id != remote]
    terminals = sorted({str(gate.terminal) for gate in fixed})
    if not terminals or any(gate.terminal is None for gate in fixed):
        return LayoutDescription(False, "unsupported", remote, (), (), (),
                                 "contact gates need terminal labels")

    axes: list[TerminalAxis] = []
    for terminal in terminals:
        gates = sorted(
            (gate.id for gate in fixed if str(gate.terminal) == terminal),
            key=lambda gate: (instance.terminal_to_gate[gate], gate),
        )
        distances = [instance.terminal_to_gate[gate] for gate in gates]
        if len(set(distances)) != len(distances):
            return LayoutDescription(False, "unsupported", remote, (), (), (),
                                     f"non-unique gate order in {terminal}")
        heights = tuple(value - distances[0] for value in distances)
        for left_index, left in enumerate(gates):
            for right_index, right in enumerate(gates):
                if instance.gate_to_gate[left][right] != abs(
                    heights[left_index] - heights[right_index]
                ):
                    return LayoutDescription(
                        False, "unsupported", remote, (), (), (),
                        f"terminal {terminal} is not a line metric",
                    )
        axes.append(TerminalAxis(terminal, tuple(gates), heights))

    cross_modes: list[tuple[str, str, str, int]] = []
    for left_index, left_axis in enumerate(axes):
        for right_axis in axes[left_index + 1:]:
            base = instance.gate_to_gate[left_axis.gates[0]][right_axis.gates[0]]
            parallel = all(
                instance.gate_to_gate[left][right]
                == base + abs(left_axis.heights[i] - right_axis.heights[j])
                for i, left in enumerate(left_axis.gates)
                for j, right in enumerate(right_axis.gates)
            )
            opposed = all(
                instance.gate_to_gate[left][right]
                == base + left_axis.heights[i] + right_axis.heights[j]
                for i, left in enumerate(left_axis.gates)
                for j, right in enumerate(right_axis.gates)
            )
            if not parallel and not opposed:
                return LayoutDescription(
                    False, "unsupported", remote, tuple(axes), (), (),
                    f"terminal pair {left_axis.terminal}/{right_axis.terminal} "
                    "is neither parallel nor opposed",
                )
            mode = "parallel" if parallel else "opposed"
            if mode == "parallel" and left_axis.heights != right_axis.heights:
                return LayoutDescription(
                    False, "unsupported", remote, tuple(axes), (), (),
                    "parallel axes must use the same ordered coordinates",
                )
            cross_modes.append(
                (left_axis.terminal, right_axis.terminal, mode, base)
            )

    remote_modes: list[tuple[str, str, int]] = []
    if instance.gate_to_gate[remote][remote] != 0:
        return LayoutDescription(False, "unsupported", remote, tuple(axes),
                                 tuple(cross_modes), (), "apron self-distance is nonzero")
    for axis in axes:
        base = instance.gate_to_gate[remote][axis.gates[0]]
        constant = all(
            instance.gate_to_gate[remote][gate] == base
            for gate in axis.gates
        )
        affine = all(
            instance.gate_to_gate[remote][gate] == base + axis.heights[index]
            for index, gate in enumerate(axis.gates)
        )
        if not constant and not affine:
            return LayoutDescription(
                False, "unsupported", remote, tuple(axes), tuple(cross_modes), (),
                f"apron distances for {axis.terminal} are not constant or affine",
            )
        remote_modes.append((axis.terminal, "constant" if constant else "affine", base))

    modes = {item[2] for item in cross_modes}
    layout_mode = next(iter(modes)) if len(modes) == 1 else "mixed"
    description = LayoutDescription(
        True, layout_mode, remote, tuple(axes), tuple(cross_modes),
        tuple(remote_modes), None,
    )
    # Final independent reconstruction check covers symmetry and every entry.
    for left in instance.gate_ids:
        for right in instance.gate_ids:
            if reconstruct_distance(description, left, right) != instance.gate_to_gate[left][right]:
                return LayoutDescription(
                    False, "unsupported", remote, tuple(axes), tuple(cross_modes),
                    tuple(remote_modes), f"failed reconstruction at {left},{right}",
                )
    return description


def reconstruct_distance(layout: LayoutDescription, left: str, right: str) -> int:
    if not layout.valid or layout.remote is None:
        raise ValueError("invalid layout")
    if left == layout.remote and right == layout.remote:
        return 0
    locations: dict[str, tuple[str, int]] = {}
    for axis in layout.axes:
        locations.update({gate: (axis.terminal, axis.heights[index])
                          for index, gate in enumerate(axis.gates)})
    if left == layout.remote or right == layout.remote:
        gate = right if left == layout.remote else left
        terminal, height = locations[gate]
        mode, base = layout.remote_rule(terminal)
        return base + (height if mode == "affine" else 0)
    left_terminal, left_height = locations[left]
    right_terminal, right_height = locations[right]
    if left_terminal == right_terminal:
        return abs(left_height - right_height)
    mode, base = layout.cross(left_terminal, right_terminal)
    if mode == "parallel":
        return base + abs(left_height - right_height)
    return base + left_height + right_height


class LayoutRectModel:
    """Exact rectangular decomposition of K21 walking distances."""

    def __init__(
        self,
        instance: AGAPInstance,
        *,
        objective_encoding: str = "auto",
        use_amo_timeslot: bool = True,
        use_apron_lb: bool = True,
        use_symmetry: bool = False,
    ):
        if objective_encoding not in {"auto", "layout-rect", "distance-level"}:
            raise ValueError("unknown objective encoding")
        self.instance = instance
        self.requested_encoding = objective_encoding
        self.layout = detect_layout(instance)
        self.base = MaxSATModel(
            instance,
            use_amo_timeslot=use_amo_timeslot,
            use_apron_lb=use_apron_lb,
            use_symmetry=use_symmetry,
        )
        self.wcnf = WCNF()
        self._soft: defaultdict[tuple[int, ...], int] = defaultdict(int)
        self._membership: dict[tuple[str, int], int] = {}
        self._built = False
        self.offset = 0
        self.weight_gcd = 1
        self.rectangle_terms = 0
        self.membership_variables = 0
        self.actual_encoding = "layout-rect" if self.layout.valid else "distance-level"

    def x(self, flight: str, gate: str) -> int:
        return self.base.x(flight, gate)

    def _hard(self, clause: Iterable[int]) -> None:
        self.wcnf.append(list(clause))

    def _soft_clause(self, clause: Iterable[int], weight: int, *, rectangle: bool = False) -> None:
        if weight <= 0:
            return
        values = set(clause)
        if any(-literal in values for literal in values):
            return
        self._soft[tuple(sorted(values))] += int(weight)
        if rectangle:
            self.rectangle_terms += 1

    def _membership_literal(self, flight_id: str, cut: int) -> int:
        return self._membership[flight_id, cut]

    def _add_memberships(self) -> None:
        assert self.layout.remote is not None
        for flight in self.instance.flights:
            axis = self.layout.axis(str(flight.terminal))
            for cut in range(len(axis.gates) - 1):
                literal = self.base.vpool.id(f"layout-y::{flight.id}::{cut}")
                self._membership[flight.id, cut] = literal
                self.membership_variables += 1
                right = axis.gates[cut + 1:]
                left = axis.gates[:cut + 1]
                self._hard([-literal, *(self.x(flight.id, gate) for gate in right)])
                for gate in right:
                    self._hard([-self.x(flight.id, gate), literal])
                for gate in (*left, self.layout.remote):
                    self._hard([-self.x(flight.id, gate), -literal])

    @staticmethod
    def _steps(axis: TerminalAxis) -> tuple[int, ...]:
        return tuple(
            axis.heights[index + 1] - axis.heights[index]
            for index in range(len(axis.heights) - 1)
        )

    def _add_nontransfer(self) -> None:
        for flight in self.instance.flights:
            costs = {
                gate: (
                    flight.departing_passengers * self.instance.terminal_to_gate[gate]
                    + flight.arriving_passengers * self.instance.gate_to_terminal[gate]
                )
                for gate in flight.eligible_gates
            }
            minimum = min(costs.values())
            self.offset += minimum
            for gate, cost in costs.items():
                self._soft_clause([-self.x(flight.id, gate)], cost - minimum)

    def _add_transfer(self, origin: str, destination: str, passengers: int) -> None:
        assert self.layout.remote is not None
        flights = {flight.id: flight for flight in self.instance.flights}
        left = flights[origin]
        right = flights[destination]
        left_axis = self.layout.axis(str(left.terminal))
        right_axis = self.layout.axis(str(right.terminal))
        apron_left = self.x(origin, self.layout.remote)
        apron_right = self.x(destination, self.layout.remote)

        left_remote_mode, left_remote_base = self.layout.remote_rule(str(left.terminal))
        right_remote_mode, right_remote_base = self.layout.remote_rule(str(right.terminal))
        if left_remote_base != right_remote_base:
            # Directed rectangles also handle terminal-specific apron bases.
            self._soft_clause([-apron_left, apron_right], passengers * right_remote_base,
                              rectangle=True)
            self._soft_clause([apron_left, -apron_right], passengers * left_remote_base,
                              rectangle=True)
        else:
            self._soft_clause([-apron_left, apron_right], passengers * left_remote_base,
                              rectangle=True)
            self._soft_clause([apron_left, -apron_right], passengers * left_remote_base,
                              rectangle=True)
        if right_remote_mode == "affine":
            for cut, step in enumerate(self._steps(right_axis)):
                self._soft_clause(
                    [-apron_left, -self._membership_literal(destination, cut)],
                    passengers * step, rectangle=True,
                )
        if left_remote_mode == "affine":
            for cut, step in enumerate(self._steps(left_axis)):
                self._soft_clause(
                    [-apron_right, -self._membership_literal(origin, cut)],
                    passengers * step, rectangle=True,
                )

        if left.terminal == right.terminal:
            mode, base = "parallel", 0
        else:
            mode, base = self.layout.cross(str(left.terminal), str(right.terminal))
        if base:
            self._soft_clause([apron_left, apron_right], passengers * base,
                              rectangle=True)
        if mode == "parallel":
            # A valid parallel reconstruction has the same cut coordinates.
            cuts = min(len(self._steps(left_axis)), len(self._steps(right_axis)))
            for cut in range(cuts):
                left_step = self._steps(left_axis)[cut]
                right_step = self._steps(right_axis)[cut]
                if left_step != right_step:
                    raise ValueError("parallel terminal axes use different cut steps")
                y_left = self._membership_literal(origin, cut)
                y_right = self._membership_literal(destination, cut)
                self._soft_clause([-y_left, y_right, apron_right],
                                  passengers * left_step, rectangle=True)
                self._soft_clause([-y_right, y_left, apron_left],
                                  passengers * left_step, rectangle=True)
        else:
            for cut, step in enumerate(self._steps(left_axis)):
                self._soft_clause(
                    [-self._membership_literal(origin, cut), apron_right],
                    passengers * step, rectangle=True,
                )
            for cut, step in enumerate(self._steps(right_axis)):
                self._soft_clause(
                    [-self._membership_literal(destination, cut), apron_left],
                    passengers * step, rectangle=True,
                )

    def build(self) -> WCNF:
        if self._built:
            return self.wcnf
        base_formula = self.base.build()
        if self.actual_encoding == "distance-level":
            self.wcnf = base_formula
            self.offset = self.base._objective_offset
            self.weight_gcd = self.base._objective_gcd
            self._built = True
            return self.wcnf
        for clause in base_formula.hard:
            self._hard(clause)
        self._add_memberships()
        self._add_nontransfer()
        for transfer in self.instance.transfers:
            self._add_transfer(transfer.origin, transfer.destination, transfer.passengers)
        divisor = 0
        for weight in self._soft.values():
            divisor = gcd(divisor, weight)
        self.weight_gcd = max(1, divisor)
        for clause, weight in self._soft.items():
            self.wcnf.append(list(clause), weight=weight // self.weight_gcd)
        self._built = True
        return self.wcnf

    def decode(self, model: Iterable[int]) -> dict[str, str]:
        return self.base.decode_assignments(list(model))

    def evaluate(self, assignments: dict[str, str]) -> ObjectiveBreakdown:
        return self.base.evaluate(assignments)

    def encoded_cost(self, model: Iterable[int]) -> int:
        positive = {literal for literal in model if literal > 0}
        if self.actual_encoding == "layout-rect":
            clauses_and_weights = self._soft.items()
            scale = 1
        else:
            clauses_and_weights = zip(self.wcnf.soft, self.wcnf.wght)
            scale = self.weight_gcd
        cost = sum(
            weight for clause, weight in clauses_and_weights
            if not any((literal > 0 and literal in positive)
                       or (literal < 0 and -literal not in positive)
                       for literal in clause)
        )
        return self.offset + scale * cost

    def verify_model(self, model: Iterable[int]) -> tuple[dict[str, str], ObjectiveBreakdown]:
        materialized = list(model)
        positive = {literal for literal in materialized if literal > 0}
        for clause in self.wcnf.hard:
            if not any(
                (literal > 0 and literal in positive)
                or (literal < 0 and -literal not in positive)
                for literal in clause
            ):
                raise RuntimeError("external/SAT assignment violates a hard clause")
        assignments = self.decode(materialized)
        objective = self.evaluate(assignments)
        encoded = self.encoded_cost(materialized)
        if encoded != objective.total:
            raise RuntimeError(
                f"layout objective mismatch: encoded={encoded}, formula(12)={objective.total}"
            )
        return assignments, objective

    def export_wcnf(self, path: str | Path) -> None:
        formula = self.build()
        top = sum(formula.wght) + 1
        lines = [
            f"p wcnf {formula.nv} {len(formula.hard) + len(formula.soft)} {top}",
            *(f"{top} {' '.join(map(str, clause))} 0" for clause in formula.hard),
            *(f"{weight} {' '.join(map(str, clause))} 0"
              for clause, weight in zip(formula.soft, formula.wght)),
        ]
        Path(path).write_text("\n".join(lines) + "\n", encoding="ascii")

    def _metadata(self) -> dict:
        return {
            "objective_encoding": self.actual_encoding,
            "layout_mode": self.layout.mode if self.layout.valid else None,
            "distance_reconstruction_valid": self.layout.valid,
            "membership_variables": self.membership_variables,
            "rectangle_terms": self.rectangle_terms,
            "distinct_soft_clauses": len(self.wcnf.soft),
        }


class LayoutMaxSATModel(LayoutRectModel):
    def solve(self, solver: str = "g4", engine: str = "rc2",
              timeout: float | None = None) -> LayoutSolution:
        started = perf_counter()
        incumbent = karsu_upper_bound(self.instance) if self.instance.profile == "karsu2021" else None
        formula = self.build()
        if self.actual_encoding == "distance-level":
            return _solve_distance_level_fallback(
                self, solver, timeout, perf_counter() - started
            )
        rc2_class = RC2 if engine == "rc2" else RC2Stratified
        # CaDiCaL's PySAT wrapper does not implement interruptible limited solve.
        actual_solver = "g4" if timeout is not None and solver.startswith("cadical") else solver
        interrupted = threading.Event()
        with rc2_class(formula, solver=actual_solver) as rc2:
            timer = None
            if timeout is not None:
                remaining = max(0.001, timeout - (perf_counter() - started))
                def stop() -> None:
                    interrupted.set()
                    rc2.oracle.interrupt()
                timer = threading.Timer(remaining, stop)
                timer.daemon = True
                timer.start()
            try:
                model = rc2.compute(expect_interrupt=timeout is not None)
            finally:
                if timer is not None:
                    timer.cancel()
                try:
                    rc2.oracle.clear_interrupt()
                except (AttributeError, NotImplementedError):
                    pass
            elapsed = perf_counter() - started
            if model is not None and not interrupted.is_set():
                assignments, objective = self.verify_model(model)
                lower = upper = objective.total
                status = "OPTIMUM"
            else:
                assignments = {} if incumbent is None else incumbent.assignments
                objective = None if incumbent is None else incumbent.objective
                upper = None if objective is None else objective.total
                lower = self.offset + self.weight_gcd * int(rc2.cost)
                if upper is not None:
                    lower = min(lower, upper)
                status = "TIME_LIMIT"
            meta = self._metadata()
            return LayoutSolution(
                status=status, objective=objective, assignments=assignments,
                variables=formula.nv, hard_clauses=len(formula.hard),
                soft_clauses=len(formula.soft), lower_bound=lower,
                upper_bound=upper, bound_source="RC2 core-guided bound",
                time_to_best=(None if incumbent is None else incumbent.elapsed),
                time_to_proof=(elapsed if status == "OPTIMUM" else None),
                sat_time=elapsed,
                heuristic_method=(None if incumbent is None else incumbent.method),
                heuristic_time=(0.0 if incumbent is None else incumbent.elapsed),
                solve_calls=1, external_solver=f"python-sat:{actual_solver}",
                external_lower_bound=lower, selected_route="layout-maxsat",
                bound_components=compute_bound_report(self.instance).to_dict(),
                **meta,
            )


def _solve_distance_level_fallback(
    model: LayoutRectModel,
    solver: str,
    timeout: float | None,
    already_elapsed: float = 0.0,
) -> LayoutSolution:
    """Use the established exact distance-level SAT model after rejection.

    Falling back to the pairwise MaxSAT objective would be exact too, but its
    size is precisely what layout-rect is meant to avoid.  Keeping this route
    on distance levels also makes the fallback named in JSONL literal.
    """

    remaining = None if timeout is None else max(0.001, timeout - already_elapsed)
    solution = IncrementalSATModel(
        model.instance,
        use_symmetry=model.base.use_symmetry,
        use_preprocess=model.base.use_amo_timeslot,
    ).solve(solver=solver, search="adaptive", encoder="pb-amo-adder", timeout=remaining)
    meta = model._metadata()
    return LayoutSolution(
        status=solution.status, objective=solution.objective,
        assignments=solution.assignments, variables=solution.variables,
        hard_clauses=solution.base_clauses + solution.pb_clauses, soft_clauses=0,
        lower_bound=solution.lower_bound, upper_bound=solution.upper_bound,
        bound_source="distance-level SAT fallback",
        time_to_best=(None if solution.time_to_best is None else
                      already_elapsed + solution.time_to_best),
        time_to_proof=(None if solution.time_to_proof is None else
                       already_elapsed + solution.time_to_proof),
        sat_time=already_elapsed + max(
            solution.time_to_proof or 0.0,
            sum(attempt.elapsed for attempt in solution.attempts),
        ),
        heuristic_method=solution.heuristic_method,
        solve_calls=solution.solve_calls,
        heuristic_time=solution.heuristic_time,
        preprocess_time=solution.preprocess_time,
        selected_route="distance-level-fallback",
        bound_components=solution.bound_components, **meta,
    )


class LayoutPBModel(LayoutRectModel):
    """Incumbent-cutoff PB proof using PySAT or an external exact solver."""

    def _relaxed_formula(self) -> tuple[list[list[int]], list[int], list[int]]:
        formula = self.build()
        clauses = [list(clause) for clause in formula.hard]
        relaxations: list[int] = []
        weights: list[int] = []
        for clause, weight in zip(formula.soft, formula.wght):
            relaxation = self.base.vpool.id()
            clauses.append([*clause, relaxation])
            relaxations.append(relaxation)
            weights.append(int(weight))
        return clauses, relaxations, weights

    def _solve_pysat(self, incumbent, timeout: float, solver: str) -> LayoutSolution:
        started = perf_counter()
        clauses, relaxations, weights = self._relaxed_formula()
        formula = self.wcnf
        report = compute_bound_report(self.instance).to_dict()
        best = incumbent
        lower = int(report["walking_lb"])
        calls = 0
        pb_clause_count = 0
        while perf_counter() - started < timeout:
            calls += 1
            bound = (best.objective.total - 1 - self.offset) // self.weight_gcd
            if bound < 0:
                lower = best.objective.total
                break
            encoded = PBEnc.leq(
                lits=relaxations, weights=weights, bound=bound,
                vpool=self.base.vpool, encoding=PBEncType.adder,
            )
            pb_clause_count = len(encoded.clauses)
            interrupted = threading.Event()
            actual_solver = "g4" if solver.startswith("cadical") else solver
            with Solver(name=actual_solver, bootstrap_with=[*clauses, *encoded.clauses]) as oracle:
                remaining = max(0.001, timeout - (perf_counter() - started))
                def stop() -> None:
                    interrupted.set()
                    oracle.interrupt()
                timer = threading.Timer(remaining, stop)
                timer.daemon = True
                timer.start()
                try:
                    satisfiable = oracle.solve_limited(expect_interrupt=True)
                    model = oracle.get_model() if satisfiable else None
                finally:
                    timer.cancel()
                    try:
                        oracle.clear_interrupt()
                    except (AttributeError, NotImplementedError):
                        pass
            if satisfiable is False:
                lower = best.objective.total
                break
            if satisfiable is None or interrupted.is_set() or model is None:
                break
            assignments, objective = self.verify_model(model)
            if objective.total >= best.objective.total:
                raise RuntimeError("PB cutoff returned no strict improvement")
            best = HeuristicResult(
                assignments, objective, "layout-pb-cutoff", perf_counter() - started
            )
        elapsed = perf_counter() - started
        optimal = lower >= best.objective.total
        meta = self._metadata()
        return LayoutSolution(
            status="OPTIMUM" if optimal else "TIME_LIMIT",
            objective=best.objective, assignments=best.assignments,
            variables=self.base.vpool.top,
            hard_clauses=len(clauses) + pb_clause_count,
            soft_clauses=len(formula.soft), lower_bound=min(lower, best.objective.total),
            upper_bound=best.objective.total,
            bound_source="PB cutoff UNSAT" if optimal else "root walking lower bound",
            time_to_best=best.elapsed, time_to_proof=elapsed if optimal else None,
            sat_time=elapsed, heuristic_method=best.method,
            heuristic_time=incumbent.elapsed, solve_calls=calls,
            external_solver=f"python-sat:{'g4' if solver.startswith('cadical') else solver}",
            external_lower_bound=min(lower, best.objective.total),
            selected_route="layout-pb", bound_components=report, **meta,
        )

    @staticmethod
    def _binary_version(binary: str) -> str:
        path = shutil.which(binary) or binary
        digest = "unknown"
        try:
            digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]
        except OSError:
            pass
        try:
            result = subprocess.run([path, "--version"], capture_output=True,
                                    text=True, timeout=5, check=False)
            lines = (result.stdout or result.stderr).strip().splitlines()
            version = lines[0][:120] if lines and "EXCEPTION" not in lines[0].upper() else Path(path).name
            return f"{version}@sha256:{digest}"
        except (OSError, subprocess.SubprocessError):
            return f"{Path(path).name}@sha256:{digest}"

    def export_opb(self, path: str | Path, upper_bound: int | None = None) -> None:
        clauses, relaxations, weights = self._relaxed_formula()
        constraints = list(clauses)
        if upper_bound is not None:
            unit_bound = (upper_bound - self.offset) // self.weight_gcd
        else:
            unit_bound = None
        rows = [
            f"* #variable= {self.base.vpool.top} #constraint= "
            f"{len(constraints) + int(unit_bound is not None)}",
            "min: " + " ".join(
                f"+{weight} x{literal}" for literal, weight in zip(relaxations, weights)
            ) + " ;",
        ]
        for clause in constraints:
            negative = sum(literal < 0 for literal in clause)
            expression = " ".join(
                f"{'+1' if literal > 0 else '-1'} x{abs(literal)}"
                for literal in clause
            )
            rows.append(f"{expression} >= {1 - negative} ;")
        if unit_bound is not None:
            expression = " ".join(
                f"-{weight} x{literal}" for literal, weight in zip(relaxations, weights)
            )
            rows.append(f"{expression} >= {-unit_bound} ;")
        Path(path).write_text("\n".join(rows) + "\n", encoding="ascii")

    def _external_once(self, engine: str, binary: str, timeout: float,
                       cutoff: int, maxpre_bin: str | None,
                       maxpre_time: float) -> tuple[str, list[int] | None, int | None, float, float]:
        with tempfile.TemporaryDirectory(prefix="agap-layout-") as directory:
            root = Path(directory)
            if engine == "exact":
                source = root / "model.opb"
                self.export_opb(source, cutoff)
                command = [binary, "--print-sol", "--verbosity=0", str(source)]
            elif engine == "uwrmaxsat":
                source = root / "model.wcnf"
                self.export_wcnf(source)
                command = [binary, str(source)]
            else:
                raise ValueError(f"unsupported external PB engine: {engine}")
            preprocess_elapsed = 0.0
            if maxpre_bin:
                if engine != "uwrmaxsat":
                    raise ValueError("MaxPre is only supported for WCNF/UWrMaxSAT")
                preprocessed = root / "preprocessed.wcnf"
                mapfile = root / "preprocessed.map"
                preprocess_started = perf_counter()
                preprocess_command = [
                    maxpre_bin, str(source), "preprocess", f"-mapfile={mapfile}"
                ]
                if maxpre_time > 0:
                    preprocess_command.append(f"-timelimit={maxpre_time}")
                try:
                    with preprocessed.open("w", encoding="ascii") as stream:
                        completed = subprocess.run(
                            preprocess_command,
                            stdout=stream, stderr=subprocess.PIPE, text=True,
                            timeout=max(0.001, min(timeout, maxpre_time or timeout)),
                            check=False,
                        )
                except subprocess.TimeoutExpired:
                    preprocess_elapsed = perf_counter() - preprocess_started
                    return "TIME_LIMIT", None, None, 0.0, preprocess_elapsed
                preprocess_elapsed = perf_counter() - preprocess_started
                if completed.returncode != 0:
                    raise RuntimeError(
                        "MaxPre preprocessing failed: " + completed.stderr.strip()
                    )
                source = preprocessed
                command = [binary, str(source)]
            started = perf_counter()
            process = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, start_new_session=True,
            )
            timed_out = False
            try:
                stdout, stderr = process.communicate(
                    timeout=max(0.001, timeout - preprocess_elapsed)
                )
            except subprocess.TimeoutExpired:
                timed_out = True
                # Exact and UWrMaxSAT both install SIGTERM handlers that print
                # the current incumbent before exiting.
                try:
                    process.send_signal(signal.SIGTERM)
                    stdout, stderr = process.communicate(timeout=2.0)
                except subprocess.TimeoutExpired:
                    process.kill()
                    stdout, stderr = process.communicate()
            output = stdout + "\n" + stderr
            if maxpre_bin and _parse_external_model(output) is not None:
                solution_file = root / "preprocessed.sol"
                solution_file.write_text(output, encoding="utf-8")
                reconstructed = subprocess.run(
                    [maxpre_bin, str(solution_file), "reconstruct",
                     f"-mapfile={mapfile}"],
                    capture_output=True, text=True, timeout=2.0, check=False,
                )
                if reconstructed.returncode == 0:
                    status_lines = "\n".join(
                        line for line in output.splitlines()
                        if not line.startswith("v ")
                    )
                    output = status_lines + "\n" + reconstructed.stdout
            elapsed = perf_counter() - started
            if timed_out:
                return ("TIME_LIMIT", _parse_external_model(output),
                        _parse_external_bound(output), elapsed, preprocess_elapsed)
            status = _parse_external_status(output)
            model = _parse_external_model(output)
            return status, model, _parse_external_bound(output), elapsed, preprocess_elapsed

    def solve(self, solver: str = "g4", timeout: float = 60.0,
              engine: str = "pysat", exact_bin: str = "exact",
              uwrmaxsat_bin: str = "uwrmaxsat", maxpre_bin: str | None = None,
              maxpre_time: float = 0.0) -> LayoutSolution:
        incumbent = karsu_upper_bound(self.instance)
        if incumbent is None:
            raise RuntimeError("layout PB requires a feasible incumbent")
        self.build()
        if self.actual_encoding == "distance-level":
            return _solve_distance_level_fallback(self, solver, timeout)
        if engine == "pysat":
            return self._solve_pysat(incumbent, timeout, solver)
        binary = exact_bin if engine == "exact" else uwrmaxsat_bin
        resolved = shutil.which(binary)
        if resolved is None:
            raise RuntimeError(f"{engine} binary not found: {binary}")
        started = perf_counter()
        best = incumbent
        report = compute_bound_report(self.instance).to_dict()
        lower = int(report["walking_lb"])
        calls = 0
        preprocess_total = 0.0
        while perf_counter() - started < timeout:
            calls += 1
            status, model, external_bound, _, preprocess_elapsed = self._external_once(
                engine, resolved, timeout - (perf_counter() - started),
                best.objective.total - 1, maxpre_bin, maxpre_time,
            )
            preprocess_total += preprocess_elapsed
            if status == "UNSATISFIABLE":
                lower = best.objective.total
                break
            if model is None:
                break
            assignments, objective = self.verify_model(model)
            if objective.total >= best.objective.total:
                raise RuntimeError("external PB solver returned no strict improvement")
            best = HeuristicResult(
                assignments, objective, f"layout-pb-{engine}",
                perf_counter() - started,
            )
            if status == "OPTIMUM":
                lower = best.objective.total
                break
        elapsed = perf_counter() - started
        optimal = lower >= best.objective.total
        meta = self._metadata()
        return LayoutSolution(
            status="OPTIMUM" if optimal else "TIME_LIMIT", objective=best.objective,
            assignments=best.assignments, variables=self.wcnf.nv,
            hard_clauses=len(self.wcnf.hard), soft_clauses=len(self.wcnf.soft),
            lower_bound=min(lower, best.objective.total), upper_bound=best.objective.total,
            bound_source=f"{engine} bound", time_to_best=best.elapsed,
            time_to_proof=elapsed if optimal else None,
            sat_time=max(0.0, elapsed - preprocess_total),
            heuristic_method=best.method, heuristic_time=incumbent.elapsed,
            preprocess_time=preprocess_total, solve_calls=calls,
            external_solver=engine, external_solver_version=self._binary_version(resolved),
            external_lower_bound=min(lower, best.objective.total),
            maxpre_time=preprocess_total, selected_route=f"layout-pb-{engine}",
            bound_components=report, **meta,
        )


def _parse_external_status(output: str) -> str:
    upper = output.upper()
    if "UNSATISFIABLE" in upper:
        return "UNSATISFIABLE"
    if "OPTIMUM FOUND" in upper or "OPTIMUM" in upper:
        return "OPTIMUM"
    if "SATISFIABLE" in upper:
        return "SATISFIABLE"
    return "UNKNOWN"


def _parse_external_model(output: str) -> list[int] | None:
    literals: list[int] = []
    for line in output.splitlines():
        if not line.startswith("v "):
            continue
        for token in line[2:].split():
            if token == "0":
                continue
            match = re.fullmatch(r"(-?)x?(\d+)", token)
            if match:
                literal = int(match.group(2))
                literals.append(-literal if match.group(1) else literal)
    return literals or None


def _parse_external_bound(output: str) -> int | None:
    values = []
    for line in output.splitlines():
        if line.startswith("o "):
            try:
                values.append(int(line.split()[1]))
            except (IndexError, ValueError):
                pass
    return values[-1] if values else None


def solve_flow_layout_sat_mip(
    instance: AGAPInstance,
    *,
    timeout: float,
    sat_ratio: float = 0.10,
    solver: str = "g4",
    pb_engine: str = "pysat",
    exact_bin: str = "exact",
    uwrmaxsat_bin: str = "uwrmaxsat",
    maxpre_bin: str | None = None,
    maxpre_time: float = 0.0,
    objective_encoding: str = "auto",
    seed: int = 1,
    threads: int = 1,
    hybrid_policy: str = "fixed",
    use_preprocess: bool = True,
    use_symmetry: bool = False,
    mip_focus: int = 0,
) -> LayoutSolution:
    """Run layout PB first and pass its incumbent to flow-fixed Gurobi."""

    from .mip import GurobiMIPModel

    started = perf_counter()
    model = LayoutPBModel(
        instance, objective_encoding=objective_encoding,
        use_amo_timeslot=use_preprocess, use_apron_lb=use_preprocess,
        use_symmetry=use_symmetry,
    )
    # The first tuning screen showed no proof gain from a short Exact stage at
    # n=50 while it removed time from Gurobi.  The locked depth-one router uses
    # only n, which is known before solving and cannot leak test outcomes.
    direct_mip = model.actual_encoding != "layout-rect" or (
        hybrid_policy == "adaptive" and len(instance.flights) >= 50
    )
    if not direct_mip:
        model.build()
    encoding_elapsed = perf_counter() - started
    sat_solution: LayoutSolution | None = None
    # Model construction is part of the common wall-clock budget, including
    # when the static router sends the instance directly to MIP.
    sat_elapsed = encoding_elapsed
    if not direct_mip and sat_ratio > 0:
        sat_budget = max(0.001, timeout * sat_ratio)
        sat_solution = model.solve(
            solver=solver, timeout=sat_budget, engine=pb_engine,
            exact_bin=exact_bin, uwrmaxsat_bin=uwrmaxsat_bin,
            maxpre_bin=maxpre_bin, maxpre_time=maxpre_time,
        )
        sat_elapsed = perf_counter() - started
        if sat_solution.status == "OPTIMUM":
            return replace(
                sat_solution,
                selected_route="layout-pb-proof",
                time_to_best=(
                    None if sat_solution.time_to_best is None
                    else encoding_elapsed + sat_solution.time_to_best
                ),
                time_to_proof=perf_counter() - started,
                sat_time=perf_counter() - started,
            )

    warm_start = None if sat_solution is None else sat_solution.assignments
    bound_components = (
        compute_bound_report(instance).to_dict()
        if sat_solution is None else sat_solution.bound_components
    )
    mip = GurobiMIPModel(instance).solve(
        timeout=max(0.001, timeout - sat_elapsed), threads=threads, seed=seed,
        flow_fixed=True, warm_start=warm_start, mip_focus=mip_focus,
        walking_lower_bound=int(bound_components["walking_lb"]),
    )
    choose_sat = (
        sat_solution is not None and sat_solution.objective is not None
        and (mip.objective is None
             or sat_solution.objective.total < mip.objective.total)
    )
    objective = sat_solution.objective if choose_sat else mip.objective
    assignments = sat_solution.assignments if choose_sat else mip.assignments
    upper = None if objective is None else objective.total
    lower_values = [value for value in (
        mip.lower_bound,
        None if sat_solution is None else sat_solution.lower_bound,
    ) if value is not None]
    lower = max(lower_values) if lower_values else None
    if lower is not None and upper is not None:
        lower = min(lower, upper)
    optimal = upper is not None and lower is not None and lower >= upper
    meta = model._metadata()
    if direct_mip:
        meta.update({
            "objective_encoding": "transport-z",
            "membership_variables": 0,
            "rectangle_terms": 0,
            "distinct_soft_clauses": 0,
        })
    return LayoutSolution(
        status="OPTIMUM" if optimal else mip.status,
        objective=objective, assignments=assignments,
        variables=(mip.variables if direct_mip else model.wcnf.nv),
        hard_clauses=(0 if direct_mip else len(model.wcnf.hard)),
        soft_clauses=(0 if direct_mip else len(model.wcnf.soft)),
        lower_bound=lower, upper_bound=upper,
        bound_source=(
            "Gurobi + analytical bound" if direct_mip
            else "combined layout-PB/Gurobi bound"
        ),
        time_to_best=(
            sat_solution.time_to_best if choose_sat else
            (None if mip.time_to_best is None else sat_elapsed + mip.time_to_best)
        ),
        time_to_proof=(perf_counter() - started if optimal else None),
        sat_time=0.0 if direct_mip else sat_elapsed, heuristic_method=(
            None if sat_solution is None else sat_solution.heuristic_method
        ),
        heuristic_time=(0.0 if sat_solution is None else sat_solution.heuristic_time),
        preprocess_time=(mip.preprocess_time + (
            0.0 if sat_solution is None else sat_solution.preprocess_time
        )),
        solve_calls=(0 if sat_solution is None else sat_solution.solve_calls),
        external_solver=(None if sat_solution is None else sat_solution.external_solver),
        external_solver_version=(
            None if sat_solution is None else sat_solution.external_solver_version
        ),
        external_lower_bound=(
            None if sat_solution is None else sat_solution.external_lower_bound
        ),
        maxpre_time=(0.0 if sat_solution is None else sat_solution.maxpre_time),
        selected_route=(
            "flow-mip-layout-router" if direct_mip else "flow-layout-sat-mip"
        ),
        bound_components=(
            bound_components
        ),
        gurobi_time=mip.gurobi_time, constraints=mip.constraints,
        remote_optimum=mip.remote_optimum,
        remote_lower_bound=mip.remote_lower_bound,
        remote_upper_bound=mip.remote_upper_bound, mip_gap=mip.mip_gap,
        **meta,
    )
