from __future__ import annotations

import argparse
import hashlib
import json
from math import ceil, comb
import random
import statistics
from collections import defaultdict
from pathlib import Path

from .instance import load_instance


def _read_jsonl(path: Path) -> list[dict]:
    records = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        required = {"instance_checksum", "seed", "timeout", "status", "total_time", "gap"}
        missing = required - value.keys()
        if missing:
            raise ValueError(f"{path}:{line_number}: missing {sorted(missing)}")
        records.append(value)
    return records


def make_split(
    paths: list[Path], tuning_fraction: float, seed: int
) -> dict:
    if not 0 < tuning_fraction < 1:
        raise ValueError("tuning_fraction must be in (0, 1)")
    items = []
    for path in paths:
        instance = load_instance(path)
        fixed = sum(not gate.unlimited for gate in instance.gates)
        density = len(instance.transfers) / max(1, len(instance.flights))
        items.append({
            "path": str(path.resolve()),
            "checksum": hashlib.sha256(path.read_bytes()).hexdigest(),
            "profile": "K21" if instance.profile == "karsu2021" else "EXT",
            "flights": len(instance.flights),
            "fixed_gates": fixed,
            "transfer_density": density,
        })
    items.sort(key=lambda item: (
        item["profile"], item["flights"], item["fixed_gates"],
        item["transfer_density"], item["checksum"],
    ))
    rng = random.Random(seed)
    block_size = max(2, round(1 / tuning_fraction))
    tuning, test = [], []
    for start in range(0, len(items), block_size):
        block = items[start:start + block_size]
        rng.shuffle(block)
        tuning_count = max(1, round(len(block) * tuning_fraction))
        tuning.extend(block[:tuning_count])
        test.extend(block[tuning_count:])
    return {
        "seed": seed,
        "tuning_fraction": tuning_fraction,
        "tuning": tuning,
        "test": test,
    }


def _median_gap(records: list[dict]) -> float:
    values = [
        float(record["gap"])
        for record in records
        if record["status"] != "OPTIMUM" and record["gap"] is not None
    ]
    return statistics.median(values) if values else 0.0


def _par2(record: dict) -> float:
    timeout = float(record["timeout"])
    return float(record["total_time"]) if record["status"] == "OPTIMUM" else 2 * timeout


def _bootstrap_ratio_upper(
    candidate: list[float], baseline: list[float], seed: int, samples: int = 10_000
) -> float:
    rng = random.Random(seed)
    ratios = []
    size = len(candidate)
    for _ in range(samples):
        indices = [rng.randrange(size) for _ in range(size)]
        candidate_mean = sum(candidate[index] for index in indices) / size
        baseline_mean = sum(baseline[index] for index in indices) / size
        ratios.append(candidate_mean / baseline_mean if baseline_mean else 1.0)
    ratios.sort()
    return ratios[min(len(ratios) - 1, int(0.95 * len(ratios)))]


def _mcnemar_exact(candidate_only: int, baseline_only: int) -> float:
    """Two-sided exact McNemar p-value for paired binary outcomes."""

    discordant = candidate_only + baseline_only
    if discordant == 0:
        return 1.0
    tail = sum(
        comb(discordant, value)
        for value in range(min(candidate_only, baseline_only) + 1)
    ) / (2 ** discordant)
    return min(1.0, 2.0 * tail)


def _holm_adjust(p_values: list[float]) -> list[float]:
    """Holm family-wise correction preserving the original order."""

    order = sorted(range(len(p_values)), key=p_values.__getitem__)
    adjusted = [1.0] * len(p_values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def compare(candidate_path: Path, baseline_path: Path, seed: int = 1) -> dict:
    candidate_records = _read_jsonl(candidate_path)
    baseline_records = _read_jsonl(baseline_path)
    errors = [
        record
        for record in [*candidate_records, *baseline_records]
        if record["status"] == "ERROR"
    ]
    if errors:
        raise ValueError(
            "cannot evaluate a win gate while a run has status ERROR; "
            "fix or rerun the failed configurations"
        )
    missing_quality = [
        record
        for record in [*candidate_records, *baseline_records]
        if record["status"] in {"FEASIBLE", "TIME_LIMIT"}
        and record["gap"] is None
    ]
    if missing_quality:
        raise ValueError(
            "every FEASIBLE/TIME_LIMIT run needs an incumbent, LB, UB, and gap"
        )
    key = lambda record: (
        record["instance_checksum"], int(record["seed"]), float(record["timeout"])
    )
    def unique(records: list[dict], label: str) -> dict:
        result = {}
        for record in records:
            record_key = key(record)
            if record_key in result:
                raise ValueError(
                    f"{label} contains more than one configuration/run for "
                    f"paired key {record_key}; filter oracle configurations first"
                )
            result[record_key] = record
        return result

    candidate = unique(candidate_records, "candidate")
    baseline = unique(baseline_records, "baseline")
    if candidate.keys() != baseline.keys():
        missing_candidate = len(baseline.keys() - candidate.keys())
        missing_baseline = len(candidate.keys() - baseline.keys())
        raise ValueError(
            "candidate and baseline must contain exactly the same paired runs; "
            f"missing from candidate={missing_candidate}, "
            f"missing from baseline={missing_baseline}"
        )
    shared = sorted(candidate.keys() & baseline.keys())
    if not shared:
        raise ValueError("candidate and baseline have no paired runs")

    by_timeout: defaultdict[float, list[tuple[dict, dict]]] = defaultdict(list)
    for item in shared:
        by_timeout[item[2]].append((candidate[item], baseline[item]))

    budgets = []
    for timeout, pairs in sorted(by_timeout.items()):
        candidate_par2 = [_par2(left) for left, _ in pairs]
        baseline_par2 = [_par2(right) for _, right in pairs]
        candidate_mean = statistics.fmean(candidate_par2)
        baseline_mean = statistics.fmean(baseline_par2)
        ratio = candidate_mean / baseline_mean if baseline_mean else 1.0
        candidate_optimal = sum(left["status"] == "OPTIMUM" for left, _ in pairs)
        baseline_optimal = sum(right["status"] == "OPTIMUM" for _, right in pairs)
        checksums = sorted({left["instance_checksum"] for left, _ in pairs})
        candidate_instances_optimal = sum(
            all(
                left["status"] == "OPTIMUM"
                for left, _ in pairs
                if left["instance_checksum"] == checksum
            )
            for checksum in checksums
        )
        baseline_instances_optimal = sum(
            all(
                right["status"] == "OPTIMUM"
                for _, right in pairs
                if right["instance_checksum"] == checksum
            )
            for checksum in checksums
        )
        candidate_only = 0
        baseline_only = 0
        for checksum in checksums:
            candidate_solved = all(
                left["status"] == "OPTIMUM"
                for left, _ in pairs
                if left["instance_checksum"] == checksum
            )
            baseline_solved = all(
                right["status"] == "OPTIMUM"
                for _, right in pairs
                if right["instance_checksum"] == checksum
            )
            candidate_only += candidate_solved and not baseline_solved
            baseline_only += baseline_solved and not candidate_solved
        coverage_gain = candidate_instances_optimal - baseline_instances_optimal
        minimum_gain = max(1, ceil(0.05 * len(checksums)))
        mcnemar_p = _mcnemar_exact(candidate_only, baseline_only)
        candidate_gap = _median_gap([left for left, _ in pairs])
        baseline_gap = _median_gap([right for _, right in pairs])
        optimal_count_pass = (
            candidate_instances_optimal >= baseline_instances_optimal
            and candidate_optimal >= baseline_optimal
        )
        gap_pass = candidate_gap <= baseline_gap
        budgets.append({
            "timeout": timeout,
            "paired_runs": len(pairs),
            "instances": len(checksums),
            "candidate_instances_optimal": candidate_instances_optimal,
            "baseline_instances_optimal": baseline_instances_optimal,
            "instance_solved_all_seeds": candidate_instances_optimal,
            "coverage_gain": coverage_gain,
            "minimum_5pct_gain": minimum_gain,
            "candidate_only_optimal": candidate_only,
            "baseline_only_optimal": baseline_only,
            "mcnemar_p_value": mcnemar_p,
            "mcnemar_holm_p_value": None,
            "significant_coverage_gain": False,
            "candidate_optimal": candidate_optimal,
            "baseline_optimal": baseline_optimal,
            "candidate_median_gap": candidate_gap,
            "baseline_median_gap": baseline_gap,
            "candidate_par2": candidate_mean,
            "baseline_par2": baseline_mean,
            "par2_ratio": ratio,
            "bootstrap_95_upper": _bootstrap_ratio_upper(
                candidate_par2, baseline_par2, seed
            ),
            "optimal_count_pass": optimal_count_pass,
            "gap_pass": gap_pass,
            "quality_pass": optimal_count_pass and gap_pass,
        })

    adjusted_p = _holm_adjust([item["mcnemar_p_value"] for item in budgets])
    for item, adjusted in zip(budgets, adjusted_p):
        item["mcnemar_holm_p_value"] = adjusted
        item["significant_coverage_gain"] = (
            item["coverage_gain"] >= item["minimum_5pct_gain"]
            and adjusted < 0.05
        )

    instance_count_pass = all(
        item["candidate_instances_optimal"]
        >= item["baseline_instances_optimal"]
        for item in budgets
    )
    strict_instance_gain = any(
        item["significant_coverage_gain"]
        for item in budgets
    )
    optimal_count_pass = all(item["optimal_count_pass"] for item in budgets)
    gap_pass = all(item["gap_pass"] for item in budgets)
    quality_pass = all(item["quality_pass"] for item in budgets)
    ratios = [item["par2_ratio"] for item in budgets]
    speed_pass = any(ratio <= 0.90 for ratio in ratios) and all(
        ratio <= 1.0 for ratio in ratios
    )
    confidence_pass = any(
        item["par2_ratio"] <= 0.90 and item["bootstrap_95_upper"] < 1.0
        for item in budgets
    )
    return {
        "candidate": str(candidate_path),
        "baseline": str(baseline_path),
        "paired_runs": len(shared),
        "budgets": budgets,
        "coverage_win": instance_count_pass and strict_instance_gain and gap_pass,
        "win_gate": quality_pass and speed_pass and confidence_pass,
        "criteria": {
            "instance_count": instance_count_pass,
            "strict_instance_gain": strict_instance_gain,
            "optimal_count": optimal_count_pass,
            "gap": gap_pass,
            "quality": quality_pass,
            "par2": speed_pass,
            "bootstrap": confidence_pass,
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agap-evaluate")
    subparsers = parser.add_subparsers(dest="command", required=True)
    split = subparsers.add_parser("split")
    split.add_argument("instances", type=Path, nargs="+")
    split.add_argument("--output", type=Path, required=True)
    split.add_argument("--tuning-fraction", type=float, default=0.20)
    split.add_argument("--seed", type=int, default=1)
    compare_parser = subparsers.add_parser("compare")
    compare_parser.add_argument("candidate", type=Path)
    compare_parser.add_argument("baseline", type=Path)
    compare_parser.add_argument("--output", type=Path)
    compare_parser.add_argument("--seed", type=int, default=1)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "split":
        result = make_split(args.instances, args.tuning_fraction, args.seed)
    else:
        result = compare(args.candidate, args.baseline, args.seed)
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
