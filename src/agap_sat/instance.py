from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import Any


@dataclass(frozen=True)
class Flight:
    id: str
    arrival: int
    departure: int
    eligible_gates: tuple[str, ...]
    departing_passengers: int
    arriving_passengers: int
    terminal: str | None = None


@dataclass(frozen=True)
class Gate:
    id: str
    unlimited: bool = False
    terminal: str | None = None


@dataclass(frozen=True)
class Transfer:
    origin: str
    destination: str
    passengers: int


@dataclass(frozen=True)
class ForbiddenPair:
    flight_1: str
    gate_1: str
    flight_2: str
    gate_2: str


@dataclass(frozen=True)
class AGAPInstance:
    name: str
    flights: tuple[Flight, ...]
    gates: tuple[Gate, ...]
    buffer: int
    terminal_to_gate: dict[str, int]
    gate_to_terminal: dict[str, int]
    gate_to_gate: dict[str, dict[str, int]]
    transfers: tuple[Transfer, ...]
    remote_gates: tuple[str, ...]
    remote_limit: int | None
    forbidden_pairs: tuple[ForbiddenPair, ...]
    profile: str = "generalized"

    @property
    def flight_ids(self) -> tuple[str, ...]:
        return tuple(f.id for f in self.flights)

    @property
    def gate_ids(self) -> tuple[str, ...]:
        return tuple(g.id for g in self.gates)


def intervals_overlap(start_a: int, end_a: int, start_b: int, end_b: int) -> bool:
    """Test half-open occupancy intervals with any buffer already in the ends."""
    return max(start_a, start_b) < min(end_a, end_b)


def flights_overlap(first: Flight, second: Flight, buffer: int) -> bool:
    return intervals_overlap(
        first.arrival, first.departure + buffer,
        second.arrival, second.departure + buffer,
    )


def assignments_locally_compatible(
    instance: AGAPInstance,
    flight_1: Flight,
    gate_1: str,
    flight_2: Flight,
    gate_2: str,
) -> bool:
    """Return False only when a pair is ruled out by an explicit hard constraint."""

    unlimited = {gate.id for gate in instance.gates if gate.unlimited}
    overlap = flights_overlap(flight_1, flight_2, instance.buffer)
    if gate_1 == gate_2 and gate_1 not in unlimited and overlap:
        return False

    assignment_1 = (flight_1.id, gate_1)
    assignment_2 = (flight_2.id, gate_2)
    for pair in instance.forbidden_pairs:
        left = (pair.flight_1, pair.gate_1)
        right = (pair.flight_2, pair.gate_2)
        if (assignment_1, assignment_2) in {
            (left, right),
            (right, left),
        }:
            return False
    return True


def _nonnegative_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be a non-negative integer")
    return value


def load_instance(
    path: str | Path, *, timing: dict[str, float] | None = None
) -> AGAPInstance:
    load_started = perf_counter()
    source = Path(path)
    data = json.loads(source.read_text(encoding="utf-8"))

    name = str(data.get("name", source.stem))
    if "profile" not in data:
        raise ValueError("profile is required: choose 'generalized' or 'karsu2021'")
    profile = str(data["profile"])
    if profile not in {"generalized", "karsu2021"}:
        raise ValueError("profile must be 'generalized' or 'karsu2021'")
    buffer = _nonnegative_int(data.get("buffer", 0), "buffer")

    gates = tuple(
        Gate(
            id=str(item["id"]),
            unlimited=bool(item.get("unlimited", False)),
            terminal=(None if item.get("terminal") is None else str(item["terminal"])),
        )
        for item in data["gates"]
    )
    gate_ids = tuple(g.id for g in gates)
    gate_set = set(gate_ids)
    if len(gate_set) != len(gate_ids):
        raise ValueError("gate ids must be unique")

    flights: list[Flight] = []
    for item in data["flights"]:
        arrival = _nonnegative_int(item["arrival"], f"flight {item['id']}.arrival")
        departure = _nonnegative_int(item["departure"], f"flight {item['id']}.departure")
        if arrival > departure or (arrival == departure and profile == "karsu2021"):
            raise ValueError(
                f"flight {item['id']}: arrival must be before departure"
                if profile == "karsu2021"
                else f"flight {item['id']}: arrival cannot be after departure"
            )
        eligible = tuple(str(g) for g in item["eligible_gates"])
        if not eligible or not set(eligible) <= gate_set:
            raise ValueError(f"flight {item['id']}: eligible_gates contains an unknown gate")
        if len(set(eligible)) != len(eligible):
            raise ValueError(f"flight {item['id']}: eligible_gates must be unique")
        flights.append(
            Flight(
                id=str(item["id"]),
                arrival=arrival,
                departure=departure,
                eligible_gates=eligible,
                departing_passengers=_nonnegative_int(
                    item.get("departing_passengers", 0),
                    f"flight {item['id']}.departing_passengers",
                ),
                arriving_passengers=_nonnegative_int(
                    item.get("arriving_passengers", 0),
                    f"flight {item['id']}.arriving_passengers",
                ),
                terminal=(
                    None if item.get("terminal") is None else str(item["terminal"])
                ),
            )
        )
    flight_ids = tuple(f.id for f in flights)
    flight_set = set(flight_ids)
    if len(flight_set) != len(flight_ids):
        raise ValueError("flight ids must be unique")

    distances = data["distances"]
    terminal_to_gate = {
        gate: _nonnegative_int(distances["terminal_to_gate"][gate], f"d[0,{gate}]")
        for gate in gate_ids
    }
    gate_to_terminal = {
        gate: _nonnegative_int(distances["gate_to_terminal"][gate], f"d[{gate},0]")
        for gate in gate_ids
    }
    gate_to_gate = {
        gate_1: {
            gate_2: _nonnegative_int(
                distances["gate_to_gate"][gate_1][gate_2],
                f"d[{gate_1},{gate_2}]",
            )
            for gate_2 in gate_ids
        }
        for gate_1 in gate_ids
    }

    transfers: list[Transfer] = []
    for item in data.get("transfer_passengers", []):
        origin = str(item["from"])
        destination = str(item["to"])
        if origin not in flight_set or destination not in flight_set:
            raise ValueError("transfer_passengers contains an unknown flight")
        if origin == destination:
            raise ValueError("transfer passengers must connect two distinct flights")
        passengers = _nonnegative_int(item["passengers"], "transfer passengers")
        if passengers:
            transfers.append(Transfer(origin, destination, passengers))

    remote_gates = tuple(str(g) for g in data.get("remote_gates", []))
    if not set(remote_gates) <= gate_set:
        raise ValueError("remote_gates contains an unknown gate")
    unlimited_gates = {g.id for g in gates if g.unlimited}
    if not set(remote_gates) <= unlimited_gates:
        raise ValueError("every remote gate must have unlimited=true")

    remote_limit_raw = data.get("remote_limit")
    remote_limit = (
        None
        if remote_limit_raw is None
        else _nonnegative_int(remote_limit_raw, "remote_limit")
    )
    if remote_limit is not None and not remote_gates:
        raise ValueError("remote_limit requires at least one remote gate")
    if remote_limit is not None and remote_limit > len(flights):
        raise ValueError("remote_limit cannot exceed the number of flights")

    forbidden_pairs: list[ForbiddenPair] = []
    for pair in data.get("forbidden_assignment_pairs", []):
        if len(pair) != 2:
            raise ValueError("each forbidden_assignment_pairs entry must contain two assignments")
        (flight_1, gate_1), (flight_2, gate_2) = pair
        if flight_1 not in flight_set or flight_2 not in flight_set:
            raise ValueError("forbidden assignment pair contains an unknown flight")
        if gate_1 not in gate_set or gate_2 not in gate_set:
            raise ValueError("forbidden assignment pair contains an unknown gate")
        forbidden_pairs.append(ForbiddenPair(flight_1, gate_1, flight_2, gate_2))

    instance = AGAPInstance(
        name=name,
        flights=tuple(flights),
        gates=gates,
        buffer=buffer,
        terminal_to_gate=terminal_to_gate,
        gate_to_terminal=gate_to_terminal,
        gate_to_gate=gate_to_gate,
        transfers=tuple(transfers),
        remote_gates=remote_gates,
        remote_limit=remote_limit,
        forbidden_pairs=tuple(forbidden_pairs),
        profile=profile,
    )
    _validate_profile(instance)
    if timing is not None:
        timing["load_time"] = perf_counter() - load_started
        timing["flow_time"] = 0.0
    if instance.profile == "karsu2021":
        from .bounds import compute_karsu_remote_optimum

        flow_started = perf_counter()
        computed_remote_limit = compute_karsu_remote_optimum(instance)
        if timing is not None:
            timing["flow_time"] = perf_counter() - flow_started
        if (
            instance.remote_limit is not None
            and instance.remote_limit != computed_remote_limit
        ):
            raise ValueError(
                "karsu2021 remote_limit does not match the network-flow optimum: "
                f"declared {instance.remote_limit}, computed {computed_remote_limit}"
            )
        instance = replace(instance, remote_limit=computed_remote_limit)
    return instance


def _validate_profile(instance: AGAPInstance) -> None:
    """Reject data that would make a claimed benchmark profile ambiguous."""

    if instance.profile != "karsu2021":
        return

    if instance.buffer != 0:
        raise ValueError("karsu2021 profile requires buffer=0")
    if instance.forbidden_pairs:
        raise ValueError("karsu2021 profile does not include shadow/forbidden pairs")
    if len(instance.remote_gates) != 1:
        raise ValueError("karsu2021 profile requires exactly one common apron")
    remote = instance.remote_gates[0]
    unlimited = {gate.id for gate in instance.gates if gate.unlimited}
    if unlimited != {remote}:
        raise ValueError("only the common apron may have unlimited capacity in karsu2021")

    fixed_gates = [gate for gate in instance.gates if gate.id != remote]
    if any(not gate.terminal for gate in fixed_gates):
        raise ValueError("every contact gate needs a terminal in karsu2021")

    gates_by_terminal: dict[str, set[str]] = {}
    for gate in fixed_gates:
        gates_by_terminal.setdefault(str(gate.terminal), set()).add(gate.id)

    for flight in instance.flights:
        if not flight.terminal:
            raise ValueError(f"flight {flight.id} needs a terminal in karsu2021")
        expected = gates_by_terminal.get(flight.terminal, set()) | {remote}
        if set(flight.eligible_gates) != expected:
            raise ValueError(
                f"flight {flight.id}: karsu2021 eligibility must be all gates in "
                "its terminal plus the common apron"
            )

    for gate in instance.gate_ids:
        if instance.terminal_to_gate[gate] != instance.gate_to_terminal[gate]:
            raise ValueError(
                "karsu2021 uses one entrance/exit distance ed[k] for each position"
            )
        for other in instance.gate_ids:
            if instance.gate_to_gate[gate][other] != instance.gate_to_gate[other][gate]:
                raise ValueError("karsu2021 gate-to-gate distances must be symmetric")

    seen_pairs: set[frozenset[str]] = set()
    for transfer in instance.transfers:
        pair = frozenset((transfer.origin, transfer.destination))
        if pair in seen_pairs:
            raise ValueError(
                "karsu2021 requires one transfer record per unordered flight pair"
            )
        seen_pairs.add(pair)
