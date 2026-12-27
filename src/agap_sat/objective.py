from __future__ import annotations

from dataclasses import dataclass
from math import gcd

from .instance import AGAPInstance, assignments_locally_compatible


@dataclass(frozen=True)
class NormalizedTransfer:
    index: int
    origin: str
    destination: str
    all_residuals: tuple[tuple[str, str, int], ...]
    residuals: tuple[tuple[str, str, int], ...]


@dataclass(frozen=True)
class NormalizedObjective:
    """Formula (12) as a constant plus GCD-scaled positive residuals."""

    offset: int
    coefficient_gcd: int
    flight_residuals: tuple[tuple[str, str, int], ...]
    transfers: tuple[NormalizedTransfer, ...]

    @property
    def positive_residual_terms(self) -> int:
        return len(self.flight_residuals) + sum(
            len(transfer.residuals) for transfer in self.transfers
        )


def objective_variable_counts(
    instance: AGAPInstance, representation: str = "sparse-z"
) -> tuple[int, int]:
    """Conceptual x/z counts before and after sparse objective preprocessing."""

    x_count = sum(len(flight.eligible_gates) for flight in instance.flights)
    by_id = {flight.id: flight for flight in instance.flights}
    dense_z = 0
    for transfer in instance.transfers:
        origin = by_id[transfer.origin]
        destination = by_id[transfer.destination]
        dense_z += sum(
            assignments_locally_compatible(
                instance, origin, gate_1, destination, gate_2
            )
            for gate_1 in origin.eligible_gates
            for gate_2 in destination.eligible_gates
        )
    normalized = normalize_objective(instance)
    if representation == "sparse-z":
        added = sum(len(item.residuals) for item in normalized.transfers)
    elif representation == "okur25-four-index":
        added = sum(
            len(by_id[transfer.origin].eligible_gates)
            * len(by_id[transfer.destination].eligible_gates)
            for transfer in instance.transfers
        )
    elif representation in {
        "transport-z", "distance-level+transport-z",
        "lp-dual-gap+transport-z",
    }:
        added = dense_z
    elif representation in {"passenger-flow", "selective-flow"}:
        # ``selective-flow`` reports the compact base count here; the exact
        # materialized count, including disaggregated commodities, is exposed
        # by the MIP solution's ``variables`` field.
        outgoing: dict[str, set[str]] = {}
        for transfer in instance.transfers:
            outgoing.setdefault(transfer.origin, set()).add(transfer.destination)
        added = 0
        for origin, destinations in outgoing.items():
            destination_gates = {
                gate
                for destination in destinations
                for gate in by_id[destination].eligible_gates
            }
            added += len(by_id[origin].eligible_gates) * len(destination_gates)
    elif representation == "distance-level":
        added = sum(
            len({residual for _, _, residual in item.all_residuals})
            for item in normalized.transfers
        )
    elif representation == "lp-dual-gap-levels":
        # Exact counts depend on the integer dual multipliers. This static
        # estimate uses the original cost levels; JSONL reports actual counts.
        added = sum(
            len({residual for _, _, residual in item.all_residuals})
            for item in normalized.transfers
        )
    elif representation == "soft-pair":
        added = 0
    elif representation == "layout-rect":
        remote = set(instance.remote_gates)
        added = sum(
            max(0, sum(gate not in remote for gate in flight.eligible_gates) - 1)
            for flight in instance.flights
        )
    else:
        raise ValueError(f"unknown objective representation: {representation}")
    return x_count + dense_z, x_count + added


def normalize_objective(instance: AGAPInstance) -> NormalizedObjective:
    offset = 0
    flight_terms: list[tuple[str, str, int]] = []
    coefficients: list[int] = []

    for flight in instance.flights:
        costs = {
            gate: (
                flight.departing_passengers * instance.terminal_to_gate[gate]
                + flight.arriving_passengers * instance.gate_to_terminal[gate]
            )
            for gate in flight.eligible_gates
        }
        minimum = min(costs.values())
        offset += minimum
        for gate, cost in costs.items():
            residual = cost - minimum
            if residual > 0:
                flight_terms.append((flight.id, gate, residual))
                coefficients.append(residual)

    by_id = {flight.id: flight for flight in instance.flights}
    transfer_terms: list[NormalizedTransfer] = []
    for index, transfer in enumerate(instance.transfers):
        origin = by_id[transfer.origin]
        destination = by_id[transfer.destination]
        costs = {
            (gate_1, gate_2): (
                transfer.passengers * instance.gate_to_gate[gate_1][gate_2]
            )
            for gate_1 in origin.eligible_gates
            for gate_2 in destination.eligible_gates
            if assignments_locally_compatible(
                instance, origin, gate_1, destination, gate_2
            )
        }
        if not costs:
            transfer_terms.append(
                NormalizedTransfer(index, origin.id, destination.id, (), ())
            )
            continue
        minimum = min(costs.values())
        offset += minimum
        all_residuals = []
        residuals = []
        for (gate_1, gate_2), cost in costs.items():
            residual = cost - minimum
            all_residuals.append((gate_1, gate_2, residual))
            if residual > 0:
                residuals.append((gate_1, gate_2, residual))
                coefficients.append(residual)
        transfer_terms.append(
            NormalizedTransfer(
                index, origin.id, destination.id,
                tuple(all_residuals), tuple(residuals),
            )
        )

    common = 1
    if coefficients:
        common = coefficients[0]
        for coefficient in coefficients[1:]:
            common = gcd(common, coefficient)

    return NormalizedObjective(
        offset=offset,
        coefficient_gcd=common,
        flight_residuals=tuple(flight_terms),
        transfers=tuple(transfer_terms),
    )
