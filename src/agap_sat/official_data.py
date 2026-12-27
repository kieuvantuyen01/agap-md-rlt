from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

from .instance import load_instance


ESB_ATA_PATTERN = re.compile(
    r"(?i)(?P<airport>ESB|ATA|ISL).*?n?(?P<n>50|100|150|200).*?"
    r"set[_-]?(?P<set>[12]).*?(?:seed|instance|ins)[_-]?(?P<seed>10|[1-9])"
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_esb_ata_manifest(source: Path, output: Path) -> Path:
    """Validate canonical author-provided JSON and freeze an external-test manifest.

    The authors' native file layout is not publicly specified.  The importer
    therefore accepts canonical AGAP JSON and refuses to guess undocumented
    columns.  A filename must identify airport, n, set and instance/seed.
    """

    rows = []
    seen = set()
    for path in sorted(source.rglob("*.json")):
        match = ESB_ATA_PATTERN.search(path.stem)
        if not match:
            continue
        airport = match.group("airport").upper().replace("ISL", "ATA")
        flights = int(match.group("n"))
        load_set = int(match.group("set"))
        seed = int(match.group("seed"))
        key = airport, flights, load_set, seed
        if key in seen:
            raise ValueError(f"duplicate official instance key {key}")
        instance = load_instance(path)
        fixed_gates = sum(not gate.unlimited for gate in instance.gates)
        expected_gates = 18 if airport == "ESB" else 38
        if instance.profile != "karsu2021":
            raise ValueError(f"{path}: official ESB/ATA must use profile karsu2021")
        if len(instance.flights) != flights or fixed_gates != expected_gates:
            raise ValueError(
                f"{path}: expected n={flights}, m={expected_gates}; got "
                f"n={len(instance.flights)}, m={fixed_gates}"
            )
        seen.add(key)
        rows.append({
            "path": str(path.resolve()), "checksum": _sha256(path),
            "profile": "K21", "airport": airport, "flights": flights,
            "fixed_gates": fixed_gates, "load_set": load_set,
            "generator_seed": seed, "benchmark_label": "official-ESB-ATA",
        })
    expected = {
        (airport, flights, load_set, seed)
        for airport in ("ESB", "ATA")
        for flights in (50, 100, 150, 200)
        for load_set in (1, 2)
        for seed in range(1, 11)
    }
    missing = sorted(expected - seen)
    extra = sorted(seen - expected)
    if missing or extra:
        raise ValueError(
            f"official ESB/ATA requires exactly 160 instances; found {len(seen)}; "
            f"missing={missing[:8]}, extra={extra[:8]}"
        )
    manifest = {
        "benchmark": "official-ESB-ATA",
        "source": "author-provided; see data request provenance",
        "split_policy": "external test only; no tuning on official instances",
        "tuning": [], "validation": [], "test": sorted(
            rows, key=lambda row: (
                row["airport"], row["flights"], row["load_set"],
                row["generator_seed"],
            )
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output


def convert_icn(raw_dir: Path, output_dir: Path) -> Path:
    """Convert the public Cheng/Li ICN matrices to canonical AGAP-WD JSON.

    Each instance contains a dummy terminal node at index zero.  The first two
    columns are arrival/departure times and the remaining square block is the
    directed passenger-flow matrix.  ``GateMatrix_ICN.txt`` contains the
    terminal followed by 74 fixed gates.  ICN has no apron in this data set.
    """

    distance_path = raw_dir / "GateMatrix_ICN.txt"
    distance = [
        [int(value) for value in line.split()]
        for line in distance_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(distance) != 75 or any(len(row) != 75 for row in distance):
        raise ValueError("ICN GateMatrix must be 75x75: terminal plus 74 gates")
    gate_ids = [f"G{index:02d}" for index in range(1, 75)]
    entries = []
    instance_dir = output_dir / "instances"
    instance_dir.mkdir(parents=True, exist_ok=True)
    for source in sorted(raw_dir.glob("*.txt")):
        if source.name in {"README.txt", "GateMatrix_ICN.txt"}:
            continue
        lines = [line for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
        node_count = int(lines[0])
        rows = [[int(value) for value in line.split()] for line in lines[1:]]
        if len(rows) != node_count or any(len(row) != node_count + 2 for row in rows):
            raise ValueError(f"{source}: expected n rows with n+2 columns")
        active_indices = list(range(1, node_count))
        invalid = [
            index for index in active_indices
            if rows[index][0] > rows[index][1]
        ]
        if invalid:
            raise ValueError(f"{source}: intervals with arrival after departure {invalid}")
        # The Tuesday files contain one published zero-duration flight.  The
        # generalized schema preserves it; a half-open zero interval consumes
        # no gate capacity and no undocumented repair is introduced.
        aircraft_count = len(active_indices)
        flights = []
        for index in active_indices:
            arrival, departure = rows[index][:2]
            flights.append({
                "id": f"F{index:03d}", "arrival": arrival,
                "departure": departure, "eligible_gates": gate_ids,
                "departing_passengers": rows[0][2 + index],
                "arriving_passengers": rows[index][2],
                "terminal": "ICN-T1",
            })
        transfers = []
        for left in active_indices:
            for right in active_indices:
                passengers = rows[left][2 + right]
                if left != right and passengers:
                    transfers.append({
                        "from": f"F{left:03d}", "to": f"F{right:03d}",
                        "passengers": passengers,
                    })
        canonical = {
            "name": f"ICN-{source.stem}", "profile": "generalized",
            "benchmark_label": "official-public-ICN-20",
            "provenance": {
                "source_file": source.name, "source_sha256": _sha256(source),
                "format": "dummy terminal + directed passenger matrix",
            },
            "buffer": 0,
            "gates": [{"id": gate, "terminal": "ICN-T1"} for gate in gate_ids],
            "flights": flights,
            "distances": {
                "terminal_to_gate": {gate: distance[0][index] for index, gate in enumerate(gate_ids, 1)},
                "gate_to_terminal": {gate: distance[index][0] for index, gate in enumerate(gate_ids, 1)},
                "gate_to_gate": {
                    left: {
                        right: distance[left_index][right_index]
                        for right_index, right in enumerate(gate_ids, 1)
                    }
                    for left_index, left in enumerate(gate_ids, 1)
                },
            },
            "transfer_passengers": transfers,
            "remote_gates": [], "remote_limit": None,
            "forbidden_assignment_pairs": [],
        }
        target = instance_dir / f"{source.stem}.json"
        target.write_text(json.dumps(canonical, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
        loaded = load_instance(target)
        if len(loaded.flights) != aircraft_count:
            raise AssertionError("ICN round-trip aircraft count changed")
        match = re.search(r"(10|30|50)$", source.stem)
        entries.append({
            "path": str(target.resolve()), "checksum": _sha256(target),
            "profile": "EXT", "airport": "ICN", "flights": aircraft_count,
            "fixed_gates": 74, "transfer_percentage": int(match.group(1)) if match else None,
            "benchmark_label": "official-public-ICN-20",
        })
    if len(entries) != 20:
        raise ValueError(f"expected 20 public ICN instances, found {len(entries)}")
    manifest = {
        "benchmark": "official-public-ICN-20",
        "split_policy": "external upper-bound benchmark only",
        "tuning": [], "validation": [], "test": entries,
    }
    manifest_path = output_dir / "split.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agap-official-data")
    sub = parser.add_subparsers(dest="command", required=True)
    esb = sub.add_parser("esb-ata")
    esb.add_argument("source", type=Path)
    esb.add_argument("--output", type=Path, required=True)
    icn = sub.add_parser("icn")
    icn.add_argument("source", type=Path)
    icn.add_argument("--output-dir", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "esb-ata":
        path = build_esb_ata_manifest(args.source, args.output)
    else:
        path = convert_icn(args.source, args.output_dir)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
