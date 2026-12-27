from __future__ import annotations

import argparse
import json
import hashlib
import random
from pathlib import Path


def generate_k21_replica(
    flights: int,
    fixed_gates: int,
    load_set: int,
    seed: int,
) -> dict:
    """Generate a documented K21-like instance from the 2021 distributions.

    The original random seeds and complete airport layouts were not published,
    so these files are labelled K21-replica and are not replacements for the
    official benchmark data.
    """

    if flights < 2 or fixed_gates < 2:
        raise ValueError("at least two flights and two fixed gates are required")
    if load_set not in {1, 2}:
        raise ValueError("load_set must be 1 or 2")
    rng = random.Random(seed)
    domestic_count = fixed_gates // 2
    international_count = fixed_gates - domestic_count
    gates = []
    coordinates: dict[str, tuple[int, int]] = {}
    for terminal, count, y in (
        ("domestic", domestic_count, 0),
        ("international", international_count, 4),
    ):
        prefix = "D" if terminal == "domestic" else "I"
        for index in range(count):
            gate = f"{prefix}{index + 1}"
            gates.append({"id": gate, "terminal": terminal})
            coordinates[gate] = (3 + 2 * index, y)
    gates.append({"id": "APRON", "unlimited": True})
    gate_ids = [gate["id"] for gate in gates]

    generated_flights = []
    terminal_by_flight = {}
    for index in range(flights):
        terminal = "domestic" if rng.random() < 0.5 else "international"
        terminal_by_flight[index] = terminal
        arrival = rng.randint(0, 300 if load_set == 1 else 150)
        duration = (30 + rng.randint(0, 30)) if load_set == 1 else (
            60 + rng.randint(0, 60)
        )
        nontransfer = rng.randint(0, 100)
        arriving = rng.randint(max(0, nontransfer - 50), min(50, nontransfer))
        departing = nontransfer - arriving
        eligible = [
            gate["id"] for gate in gates
            if gate["id"] == "APRON" or gate.get("terminal") == terminal
        ]
        generated_flights.append({
            "id": f"F{index + 1:03d}",
            "terminal": terminal,
            "arrival": arrival,
            "departure": arrival + duration,
            "eligible_gates": eligible,
            "departing_passengers": departing,
            "arriving_passengers": arriving,
        })

    remaining = [200] * flights
    maximum_pair = max(0, 200 // flights)
    transfers = []
    for first in range(flights):
        for second in range(first + 1, flights):
            upper = min(maximum_pair, remaining[first], remaining[second])
            passengers = rng.randint(0, upper) if upper else 0
            if passengers:
                transfers.append({
                    "from": generated_flights[first]["id"],
                    "to": generated_flights[second]["id"],
                    "passengers": passengers,
                })
                remaining[first] -= passengers
                remaining[second] -= passengers

    def terminal_distance(gate: str) -> int:
        if gate == "APRON":
            return 1000
        x, y = coordinates[gate]
        return x + abs(y)

    def gate_distance(first: str, second: str) -> int:
        if first == "APRON" or second == "APRON":
            return 0 if first == second else 1000
        x1, y1 = coordinates[first]
        x2, y2 = coordinates[second]
        return abs(x1 - x2) + abs(y1 - y2)

    return {
        "name": f"K21-replica-m{fixed_gates}-n{flights}-set{load_set}-s{seed}",
        "profile": "karsu2021",
        "benchmark_label": "K21-replica",
        "generator": {
            "source": "Karsu-Azizoglu-Alanli-2021 distributions",
            "seed": seed,
            "load_set": load_set,
            "note": "Replica: original seeds and complete layouts unavailable",
        },
        "buffer": 0,
        "gates": gates,
        "remote_gates": ["APRON"],
        "flights": generated_flights,
        "distances": {
            "terminal_to_gate": {
                gate: terminal_distance(gate) for gate in gate_ids
            },
            "gate_to_terminal": {
                gate: terminal_distance(gate) for gate in gate_ids
            },
            "gate_to_gate": {
                first: {
                    second: gate_distance(first, second) for second in gate_ids
                }
                for first in gate_ids
            },
        },
        "transfer_passengers": transfers,
        "forbidden_assignment_pairs": [],
    }


def generate_k21_layout_replica(
    flights: int,
    fixed_gates: int,
    load_set: int,
    seed: int,
) -> dict:
    """Generate the documented Fig. 3 layout replica used by suite v2.

    The two terminal arms point in opposite directions.  The closest contact
    gate is 3 units from entrance/exit, adjacent gates are 2 units apart, the
    closest gates of different terminals are 4 units apart, and the apron is
    assumed to be 30 units from each closest gate.  These last distances are a
    documented reconstruction of Fig. 3, not unpublished official K21 data.
    """

    data = generate_k21_replica(flights, fixed_gates, load_set, seed)
    remote = "APRON"
    gate_terminal = {
        gate["id"]: gate.get("terminal") for gate in data["gates"]
    }
    gates_by_terminal: dict[str, list[str]] = {}
    for gate in data["gates"]:
        if gate["id"] != remote:
            gates_by_terminal.setdefault(str(gate["terminal"]), []).append(gate["id"])
    height = {
        gate: 2 * index
        for gates in gates_by_terminal.values()
        for index, gate in enumerate(gates)
    }
    gate_ids = [gate["id"] for gate in data["gates"]]

    def entrance_distance(gate: str) -> int:
        return 30 if gate == remote else 3 + height[gate]

    def gate_distance(left: str, right: str) -> int:
        if left == remote and right == remote:
            return 0
        if left == remote or right == remote:
            fixed = right if left == remote else left
            return 30 + height[fixed]
        if gate_terminal[left] == gate_terminal[right]:
            return abs(height[left] - height[right])
        return 4 + height[left] + height[right]

    data["name"] = (
        f"K21-layout-replica-m{fixed_gates}-n{flights}-set{load_set}-s{seed}"
    )
    data["benchmark_label"] = "K21-layout-replica-v2"
    data["generator"].update({
        "layout": "Karsu-2021-Fig-3-opposed-terminal-arms",
        "layout_assumptions": {
            "entrance_to_closest_contact": 3,
            "adjacent_contact_gates": 2,
            "between_closest_terminal_gates": 4,
            "apron_to_closest_contact": 30,
            "apron_to_entrance_exit": 30,
        },
        "note": (
            "Replica reconstructed from Fig. 3; original random seeds and "
            "complete official distance tables are unavailable"
        ),
    })
    data["distances"] = {
        "terminal_to_gate": {
            gate: entrance_distance(gate) for gate in gate_ids
        },
        "gate_to_terminal": {
            gate: entrance_distance(gate) for gate in gate_ids
        },
        "gate_to_gate": {
            left: {right: gate_distance(left, right) for right in gate_ids}
            for left in gate_ids
        },
    }
    return data


def _generate_suite(output_dir: Path, *, version: int) -> Path:
    """Create v1 unchanged or v2 with the expanded hidden test."""

    instance_dir = output_dir / "instances"
    instance_dir.mkdir(parents=True, exist_ok=True)
    splits = {"tuning": [], "validation": [], "test": []}
    for flights in (30, 50, 100, 150):
        for load_set in (1, 2):
            last_seed = 10 if version == 1 else 20
            for seed in range(1, last_seed + 1):
                path = instance_dir / (
                    f"n{flights}_m18_set{load_set}_seed{seed}.json"
                )
                data = (
                    generate_k21_replica(flights, 18, load_set, seed)
                    if version == 1
                    else generate_k21_layout_replica(flights, 18, load_set, seed)
                )
                label = (
                    "K21-replica-hard-v1" if version == 1
                    else "K21-layout-replica-v2"
                )
                data["benchmark_label"] = label
                rendered = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
                if path.exists() and path.read_text(encoding="utf-8") != rendered:
                    raise ValueError(
                        f"frozen benchmark file differs from generator: {path}; "
                        "use a new output directory"
                    )
                if not path.exists():
                    path.write_text(rendered, encoding="utf-8")
                split = "tuning" if seed <= 6 else (
                    "validation" if seed <= 8 else "test"
                )
                splits[split].append({
                    "path": str(path.resolve()),
                    "checksum": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "profile": "K21",
                    "flights": flights,
                    "fixed_gates": 18,
                    "load_set": load_set,
                    "generator_seed": seed,
                    "benchmark_label": label,
                })
    manifest = {
        "benchmark": (
            "K21-replica-hard-v1" if version == 1
            else "K21-layout-replica-v2"
        ),
        "generator_version": version,
        "split_policy": (
            "seeds 1-6 tuning, 7-8 validation, 9-10 test"
            if version == 1
            else "seeds 1-6 tuning, 7-8 validation, 9-20 test"
        ),
        "layout_status": (
            "legacy parallel-arm stress test" if version == 1
            else "Fig. 3 reconstruction with documented assumptions"
        ),
        **splits,
    }
    manifest_path = output_dir / "split.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest_path


def generate_k21_hard_suite(output_dir: Path) -> Path:
    return _generate_suite(output_dir, version=1)


def generate_k21_layout_suite(output_dir: Path) -> Path:
    return _generate_suite(output_dir, version=2)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agap-generate-k21")
    parser.add_argument("--suite", choices=("k21-hard-v1", "k21-layout-v2"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--flights", type=int)
    parser.add_argument("--fixed-gates", type=int)
    parser.add_argument("--set", dest="load_set", type=int, choices=(1, 2))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output", type=Path)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.suite:
        if args.output_dir is None:
            raise SystemExit("--suite requires --output-dir")
        generator = (
            generate_k21_hard_suite
            if args.suite == "k21-hard-v1"
            else generate_k21_layout_suite
        )
        print(generator(args.output_dir))
        return 0
    required = (args.flights, args.fixed_gates, args.load_set, args.seed, args.output)
    if any(value is None for value in required):
        raise SystemExit(
            "single-instance mode requires --flights --fixed-gates --set "
            "--seed --output"
        )
    data = generate_k21_replica(
        args.flights, args.fixed_gates, args.load_set, args.seed
    )
    assert args.output is not None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
