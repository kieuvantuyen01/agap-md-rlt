from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
from math import comb, ceil
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import tempfile
from time import perf_counter
from typing import Iterable


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "experiments" / "k21-replica-hard-v1" / "split.json"
PILOT_KEYS = {(50, 2, 6), (100, 1, 6), (150, 2, 6)}


def _solver_environment() -> dict[str, str]:
    environment = dict(os.environ)
    workspace_license = ROOT.parent / "gurobi.lic"
    if "GRB_LICENSE_FILE" not in environment and workspace_license.is_file():
        environment["GRB_LICENSE_FILE"] = str(workspace_license)
    return environment


@dataclass(frozen=True)
class PaperConfig:
    id: str
    method: str
    args: tuple[str, ...] = ()

    @property
    def digest(self) -> str:
        payload = json.dumps(
            {"id": self.id, "method": self.method, "args": self.args},
            separators=(",", ":"), sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()


BASELINES = (
    PaperConfig("transport_pairwise", "transport-mip", ("--conflict-form", "pairwise")),
    PaperConfig("transport_clique", "transport-mip", ("--conflict-form", "clique")),
    PaperConfig(
        "karsu23_fc", "karsu23-mip",
        ("--preset", "karsu23-paper", "--conflict-form", "clique"),
    ),
    PaperConfig(
        "karsu23_rfh", "karsu23-rfh",
        ("--preset", "karsu23-paper", "--rfh-initial-beta", "6"),
    ),
    PaperConfig(
        "okur25_mip", "okur25-mip",
        ("--preset", "okur25-paper", "--conflict-form", "clique"),
    ),
    PaperConfig(
        "okur25_sg", "okur25-lr",
        ("--preset", "okur25-paper", "--lr-update", "subgradient"),
    ),
    PaperConfig(
        "okur25_bundle", "okur25-lr",
        ("--preset", "okur25-paper", "--lr-update", "bundle"),
    ),
)

CURRENT_HYBRIDS = (
    PaperConfig(
        "lr_sg10_karsu", "lr-exact-mip",
        ("--lr-update", "subgradient", "--lr-budget-ratio", "0.10",
         "--primal-heuristic", "karsu23"),
    ),
    PaperConfig(
        "lr_sg25_karsu", "lr-exact-mip",
        ("--lr-update", "subgradient", "--lr-budget-ratio", "0.25",
         "--primal-heuristic", "karsu23"),
    ),
    PaperConfig(
        "lr_sg25_both", "lr-exact-mip",
        ("--lr-update", "subgradient", "--lr-budget-ratio", "0.25",
         "--primal-heuristic", "both"),
    ),
    PaperConfig(
        "lr_bundle10_karsu", "lr-exact-mip",
        ("--lr-update", "bundle", "--lr-budget-ratio", "0.10",
         "--primal-heuristic", "karsu23"),
    ),
)


def proposed_grid() -> tuple[PaperConfig, ...]:
    rows = []
    for rfh in (0.05, 0.10):
        for lr in (0.10, 0.25):
            for update in ("subgradient", "bundle"):
                for heuristic in ("karsu23", "both"):
                    for threshold in (0, 30000, 100000):
                        short_update = "sg" if update == "subgradient" else "bundle"
                        config_id = (
                            f"proposed_rfh{int(rfh * 100):02d}_lr{int(lr * 100):02d}_"
                            f"{short_update}_{heuristic}_okur{threshold}"
                        )
                        rows.append(PaperConfig(
                            config_id,
                            "proposed-exact-v1",
                            (
                                "--preset", "proposed-exact-v1",
                                "--rfh-budget-ratio", str(rfh),
                                "--lr-budget-ratio", str(lr),
                                "--lr-update", update,
                                "--primal-heuristic", heuristic,
                                "--direct-okur25-columns", str(threshold),
                            ),
                        ))
    return tuple(rows)


PROPOSED_DEFAULT = next(
    row for row in proposed_grid()
    if row.id == "proposed_rfh10_lr25_sg_karsu23_okur30000"
)
PROPOSED_ROUTED = PaperConfig(
    "proposed_v2_fc_outside_150k_400k",
    "proposed-exact-v1",
    (
        "--preset", "proposed-exact-v1",
        "--rfh-budget-ratio", "0.10",
        "--lr-budget-ratio", "0.10",
        "--lr-update", "subgradient",
        "--primal-heuristic", "karsu23",
        "--direct-okur25-columns", "0",
        "--hybrid-min-columns", "150000",
        "--hybrid-max-columns", "400000",
    ),
)
PROPOSED_ROUTED_RFH_MIP = PaperConfig(
    "proposed_v6_routed_rfh10_mip",
    "routed-rfh-mip",
    (
        "--conflict-form", "clique",
        "--rfh-budget-ratio", "0.10",
        "--rfh-initial-beta", "6",
        "--hybrid-min-columns", "150000",
        "--hybrid-max-columns", "400000",
    ),
)
PROPOSED_METRIC_RLT_AUTO = PaperConfig(
    "proposed_metric_rlt_auto",
    "metric-rlt-mip",
    ("--contact-mode", "auto"),
)
PROPOSED_METRIC_RLT_FLOW = PaperConfig(
    "proposed_metric_rlt_flow",
    "metric-rlt-mip",
    ("--contact-mode", "flow", "--no-clique-rlt"),
)
PROPOSED_METRIC_RLT_CUTS = PaperConfig(
    "proposed_metric_rlt_cuts",
    "metric-rlt-mip",
    ("--contact-mode", "cuts"),
)
PROPOSED_METRIC_RLT_NO_RLT = PaperConfig(
    "ablation_metric_no_rlt",
    "metric-rlt-mip",
    ("--no-apron-rlt", "--no-padberg-cuts", "--no-apron-probing", "--no-clique-rlt", "--contact-mode", "flow"),
)
PROPOSED_METRIC_RLT_NO_PROBE = PaperConfig(
    "ablation_metric_no_probe",
    "metric-rlt-mip",
    ("--no-apron-probing", "--no-clique-rlt", "--contact-mode", "flow"),
)
METRIC_RLT_CONFIGS = (
    PROPOSED_METRIC_RLT_AUTO,
    PROPOSED_METRIC_RLT_FLOW,
    PROPOSED_METRIC_RLT_CUTS,
    PROPOSED_METRIC_RLT_NO_RLT,
    PROPOSED_METRIC_RLT_NO_PROBE,
)
PILOT_CONFIGS = (
    BASELINES + CURRENT_HYBRIDS
    + (PROPOSED_DEFAULT, PROPOSED_ROUTED, PROPOSED_ROUTED_RFH_MIP)
)
TUNING_CONFIGS = PILOT_CONFIGS + tuple(
    row for row in proposed_grid() if row.id != PROPOSED_DEFAULT.id
)


def _manifest(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    for split in ("tuning", "validation", "test"):
        if split not in value or not isinstance(value[split], list):
            raise ValueError(f"{path}: missing split {split}")
    return value


def _pilot_entries(manifest: dict) -> list[dict]:
    rows = [
        row for row in manifest["tuning"]
        if (row.get("flights"), row.get("load_set"), row.get("generator_seed"))
        in PILOT_KEYS
    ]
    if len(rows) != len(PILOT_KEYS):
        raise ValueError("the frozen pilot must contain exactly three tuning instances")
    return sorted(rows, key=lambda row: row["flights"])


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        json.dump(value, stream, ensure_ascii=False, separators=(",", ":"))
        stream.write("\n")
        temporary = Path(stream.name)
    os.replace(temporary, path)


def _run_path(
    run_dir: Path, phase: str, config: PaperConfig, entry: dict,
    timeout: float, seed: int,
) -> Path:
    token = f"{entry['checksum'][:16]}_t{timeout:g}_s{seed}.json"
    return run_dir / "raw" / phase / config.id / token


def _valid_completed(path: Path, config: PaperConfig, entry: dict,
                     timeout: float, seed: int) -> bool:
    if not path.exists():
        return False
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        record.get("config_id") == config.id
        and record.get("config_hash") == config.digest
        and record.get("instance_checksum") == entry["checksum"]
        and float(record.get("timeout", -1)) == float(timeout)
        and int(record.get("seed", -1)) == seed
        and record.get("status") != "ERROR"
    )


def _error_record(config: PaperConfig, entry: dict, timeout: float, seed: int,
                  message: str, wall_time: float) -> dict:
    return {
        "instance": Path(entry["path"]).stem,
        "instance_checksum": entry["checksum"],
        "profile": entry["profile"],
        "method": config.method,
        "config_id": config.id,
        "config_hash": config.digest,
        "seed": seed,
        "threads": 1,
        "timeout": timeout,
        "status": "ERROR",
        "total_time": wall_time,
        "process_wall_time": wall_time,
        "gap": None,
        "LB_W": None,
        "UB_W": None,
        "termination_reason": "PROCESS_ERROR",
        "error": message,
    }


def run_jobs(
    *, run_dir: Path, phase: str, dataset_id: str, split: str,
    entries: list[dict], configs: Iterable[PaperConfig],
    timeout_for: callable, seeds: tuple[int, ...], shard_index: int,
    shard_count: int, resume: bool,
) -> None:
    jobs = []
    for entry in entries:
        for config in configs:
            for timeout in timeout_for(config):
                for seed in seeds:
                    jobs.append((entry, config, float(timeout), seed))
    jobs.sort(key=lambda item: (
        item[0]["checksum"], item[1].id, item[2], item[3]
    ))
    jobs = [job for index, job in enumerate(jobs) if index % shard_count == shard_index]
    for number, (entry, config, timeout, seed) in enumerate(jobs, 1):
        target = _run_path(run_dir, phase, config, entry, timeout, seed)
        if resume and _valid_completed(target, config, entry, timeout, seed):
            continue
        command = [
            sys.executable, "-m", "agap_sat", entry["path"],
            "--method", config.method,
            "--timeout", str(timeout),
            "--seed", str(seed),
            "--threads", "1",
            "--profile", entry["profile"],
            "--config-id", config.id,
            "--dataset-id", dataset_id,
            "--split-label", split,
            *config.args,
        ]
        print(f"[{number}/{len(jobs)}] {config.id} {Path(entry['path']).stem} "
              f"t={timeout:g} seed={seed}", flush=True)
        started = perf_counter()
        try:
            process = subprocess.run(
                command, check=False, capture_output=True, text=True,
                timeout=timeout + 2.0, env=_solver_environment(),
            )
            wall = perf_counter() - started
            lines = [line for line in process.stdout.splitlines() if line.strip()]
            if process.returncode not in (0, 2) or not lines:
                message = process.stderr.strip() or f"exit code {process.returncode}"
                record = _error_record(config, entry, timeout, seed, message, wall)
            else:
                try:
                    record = json.loads(lines[-1])
                except json.JSONDecodeError:
                    record = _error_record(
                        config, entry, timeout, seed,
                        "last stdout line is not JSON", wall,
                    )
        except subprocess.TimeoutExpired:
            wall = perf_counter() - started
            record = _error_record(
                config, entry, timeout, seed,
                "external watchdog killed the process; no valid bounds recovered", wall,
            )
            record["termination_reason"] = "EXTERNAL_WATCHDOG"
        record.update({
            "dataset_id": dataset_id,
            "split": split,
            "config_id": config.id,
            "config_hash": config.digest,
            "process_wall_time": wall,
            "flights": entry.get("flights"),
            "fixed_gates": entry.get("fixed_gates"),
            "airport": entry.get("airport"),
            "load_set": entry.get("load_set"),
            "generator_seed": entry.get("generator_seed"),
        })
        if record.get("status") == "OPTIMUM" and float(record["total_time"]) > timeout:
            record["status"] = "TIME_LIMIT"
            record["time_to_proof"] = None
            record["proof_time"] = None
            record["termination_reason"] = "LATE_PROOF_REJECTED"
        _atomic_json(target, record)


def _all_records(run_dir: Path, phase: str) -> list[dict]:
    rows = []
    for path in sorted((run_dir / "raw" / phase).glob("*/*.json")):
        rows.append(json.loads(path.read_text(encoding="utf-8")))
    keys = set()
    for row in rows:
        key = (
            row.get("config_id"), row.get("instance_checksum"),
            float(row.get("timeout", -1)), int(row.get("seed", -1)),
        )
        if key in keys:
            raise ValueError(f"duplicate paper run: {key}")
        keys.add(key)
    return rows


def _par2(row: dict) -> float:
    return float(row["total_time"]) if row["status"] == "OPTIMUM" else 2 * float(row["timeout"])


def _summary(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        dimensions = {
            (row.get("airport") or "REPLICA", row.get("flights"), row.get("load_set")),
            (row.get("airport") or "REPLICA", "ALL", "ALL"),
            ("ALL", "ALL", "ALL"),
        }
        for airport, size, load_set in dimensions:
            groups.setdefault(
                (row["config_id"], float(row["timeout"]), airport, size, load_set), []
            ).append(row)
    result = []
    for (config_id, timeout, airport, size, load_set), records in sorted(
        groups.items(), key=lambda item: (
            item[0][0], item[0][1], str(item[0][2]),
            str(item[0][3]), str(item[0][4]),
        )
    ):
        checksums = sorted({row["instance_checksum"] for row in records})
        robust = sum(all(
            row["status"] == "OPTIMUM" for row in records
            if row["instance_checksum"] == checksum
        ) for checksum in checksums)
        unsolved_gaps = [float(row["gap"]) for row in records
                         if row["status"] != "OPTIMUM" and row.get("gap") is not None]
        result.append({
            "config_id": config_id,
            "timeout": timeout,
            "airport": airport,
            "flights": size,
            "load_set": load_set,
            "instances": len(checksums),
            "robust_optimal": robust,
            "optimal_runs": sum(row["status"] == "OPTIMUM" for row in records),
            "runs": len(records),
            "errors": sum(row["status"] == "ERROR" for row in records),
            "median_gap": statistics.median(unsolved_gaps) if unsolved_gaps else 0.0,
            "par2": statistics.fmean(_par2(row) for row in records),
            "mean_preprocess_time": statistics.fmean(
                float(row.get("preprocess_time") or 0.0) for row in records
            ),
            "mean_primal_integral": statistics.fmean(
                float(row.get("primal_integral") or 0.0) for row in records
            ),
            "mean_dual_integral": statistics.fmean(
                float(row.get("dual_integral") or 0.0) for row in records
            ),
            "peak_memory_mb": max(float(row.get("peak_memory_mb") or 0.0) for row in records),
        })
    return result


def _mcnemar(left_only: int, right_only: int) -> float:
    total = left_only + right_only
    if total == 0:
        return 1.0
    tail = sum(comb(total, value) for value in range(min(left_only, right_only) + 1)) / 2 ** total
    return min(1.0, 2 * tail)


def _sign_test(differences: list[float]) -> float:
    positive = sum(value > 0 for value in differences)
    negative = sum(value < 0 for value in differences)
    total = positive + negative
    if total == 0:
        return 1.0
    tail = sum(comb(total, value) for value in range(min(positive, negative) + 1)) / 2 ** total
    return min(1.0, 2 * tail)


def _paired_bootstrap_ratio(
    pairs: list[tuple[dict, dict]], repetitions: int = 10_000,
) -> tuple[float, float, float]:
    """Deterministic paired percentile CI for mean PAR-2 ratio."""

    if not pairs:
        raise ValueError("paired bootstrap requires at least one pair")
    values = [(_par2(left), _par2(right)) for left, right in pairs]
    point = statistics.fmean(left for left, _ in values) / max(
        1e-12, statistics.fmean(right for _, right in values)
    )
    generator = random.Random(20251031)
    estimates = []
    count = len(values)
    for _ in range(repetitions):
        sample = [values[generator.randrange(count)] for _ in range(count)]
        estimates.append(
            statistics.fmean(left for left, _ in sample)
            / max(1e-12, statistics.fmean(right for _, right in sample))
        )
    estimates.sort()
    lower = estimates[int(0.025 * repetitions)]
    upper = estimates[min(repetitions - 1, int(0.975 * repetitions))]
    return point, lower, upper


def _paired(rows: list[dict], candidate: str, baseline: str, timeout: float) -> list[tuple[dict, dict]]:
    key = lambda row: (row["instance_checksum"], int(row["seed"]))
    left = {key(row): row for row in rows if row["config_id"] == candidate and float(row["timeout"]) == timeout}
    right = {key(row): row for row in rows if row["config_id"] == baseline and float(row["timeout"]) == timeout}
    if left.keys() != right.keys() or not left:
        raise ValueError(
            f"incomplete paired data for {candidate} versus {baseline} at {timeout:g}s"
        )
    return [(left[item], right[item]) for item in sorted(left)]


def _validate_claim_records(rows: list[dict], configs: set[str]) -> None:
    relevant = [row for row in rows if row.get("config_id") in configs]
    commits = {row.get("git_commit") for row in relevant}
    if None in commits or len(commits) != 1:
        raise ValueError("claim audit requires one recorded Git commit")
    if any(row.get("git_dirty") is not False for row in relevant):
        raise ValueError("claim audit refuses runs from a dirty Git worktree")
    errors = [row for row in relevant if row.get("status") == "ERROR"]
    if errors:
        raise ValueError(f"claim audit refuses {len(errors)} process-error records")
    late = [
        row for row in relevant
        if float(row.get("total_time", float("inf"))) > float(row["timeout"])
    ]
    if late:
        raise ValueError(
            f"claim audit refuses {len(late)} runs exceeding end-to-end timeout"
        )
    for row in relevant:
        if row.get("status") in {"TIME_LIMIT", "FEASIBLE", "OPTIMUM"}:
            if row.get("LB_W") is None or row.get("UB_W") is None:
                raise ValueError(
                    "claim audit requires incumbent, LB and UB for every valid run: "
                    f"{row.get('config_id')} {row.get('instance_checksum')}"
                )
    groups: dict[tuple[str, str, float], set[int]] = {}
    for row in relevant:
        groups.setdefault((
            row["config_id"], row["instance_checksum"], float(row["timeout"])
        ), set()).add(int(row["seed"]))
    incomplete = [key for key, seeds in groups.items() if seeds != {1, 2, 3}]
    if incomplete:
        raise ValueError(
            "claim audit requires exactly solver seeds 1,2,3 for every run group; "
            f"first incomplete group: {incomplete[0]}"
        )


def _robust_status(records: list[dict]) -> dict[str, bool]:
    checksums = {row["instance_checksum"] for row in records}
    return {checksum: all(
        row["status"] == "OPTIMUM" for row in records
        if row["instance_checksum"] == checksum
    ) for checksum in checksums}


def _holm(p_values: list[float]) -> list[float]:
    order = sorted(range(len(p_values)), key=p_values.__getitem__)
    adjusted = [1.0] * len(p_values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def claim_report(rows: list[dict], candidate: str) -> dict:
    _validate_claim_records(
        rows, {candidate, "karsu23_fc", "karsu23_rfh", "okur25_sg"}
    )
    timeouts = sorted({float(row["timeout"]) for row in rows if row["config_id"] == candidate})
    exact_timeouts = [value for value in timeouts if value in (60.0, 3600.0)]
    coverage = []
    raw_p = []
    for timeout in exact_timeouts:
        pairs = _paired(rows, candidate, "karsu23_fc", timeout)
        left_status = _robust_status([left for left, _ in pairs])
        right_status = _robust_status([right for _, right in pairs])
        left_only = sum(left_status[key] and not right_status[key] for key in left_status)
        right_only = sum(right_status[key] and not left_status[key] for key in left_status)
        p_value = _mcnemar(left_only, right_only)
        raw_p.append(p_value)
        par2_ratio, par2_lower, par2_upper = _paired_bootstrap_ratio(pairs)
        gaps_left = [float(left["gap"]) for left, _ in pairs if left["status"] != "OPTIMUM" and left.get("gap") is not None]
        gaps_right = [float(right["gap"]) for _, right in pairs if right["status"] != "OPTIMUM" and right.get("gap") is not None]
        coverage.append({
            "timeout": timeout,
            "instances": len(left_status),
            "candidate_optimal": sum(left_status.values()),
            "baseline_optimal": sum(right_status.values()),
            "candidate_only": left_only,
            "baseline_only": right_only,
            "gain": sum(left_status.values()) - sum(right_status.values()),
            "minimum_5pct_gain": max(1, ceil(0.05 * len(left_status))),
            "mcnemar_p": p_value,
            "par2_ratio": par2_ratio,
            "par2_ratio_ci95": [par2_lower, par2_upper],
            "candidate_median_gap": statistics.median(gaps_left) if gaps_left else 0.0,
            "baseline_median_gap": statistics.median(gaps_right) if gaps_right else 0.0,
        })
    for item, adjusted in zip(coverage, _holm(raw_p)):
        item["mcnemar_holm_p"] = adjusted
        item["coverage_pass"] = (
            item["candidate_optimal"] >= item["baseline_optimal"]
            and item["candidate_median_gap"] <= item["baseline_median_gap"]
        )
        item["strict_pass"] = (
            item["gain"] >= item["minimum_5pct_gain"] and adjusted < 0.05
        )

    lb_tests = []
    for timeout in exact_timeouts:
        pairs = _paired(rows, candidate, "okur25_sg", timeout)
        differences = [float(left["LB_W"]) - float(right["LB_W"])
                       for left, right in pairs if left.get("LB_W") is not None and right.get("LB_W") is not None]
        lb_tests.append({
            "timeout": timeout,
            "pairs": len(differences),
            "median_lb_difference": statistics.median(differences) if differences else None,
            "sign_test_p": _sign_test(differences),
            "pass": bool(differences) and statistics.median(differences) >= 0,
        })

    ub_pairs = _paired(rows, candidate, "karsu23_rfh", 200.0) if 200.0 in timeouts else []
    ub_differences = [float(right["UB_W"]) - float(left["UB_W"])
                      for left, right in ub_pairs if left.get("UB_W") is not None and right.get("UB_W") is not None]
    ub_test = {
        "timeout": 200.0,
        "pairs": len(ub_differences),
        "median_candidate_improvement": statistics.median(ub_differences) if ub_differences else None,
        "sign_test_p": _sign_test(ub_differences),
        "pass": bool(ub_differences) and statistics.median(ub_differences) >= 0,
    }
    official = bool(rows) and all(row.get("dataset_id", "").startswith("official-") for row in rows)
    gate = (
        official and coverage and all(item["coverage_pass"] for item in coverage)
        and any(item["strict_pass"] for item in coverage)
        and lb_tests and all(item["pass"] for item in lb_tests)
        and ub_test["pass"]
    )
    return {
        "candidate": candidate,
        "official_dataset": official,
        "coverage": coverage,
        "lower_bound": lb_tests,
        "upper_bound": ub_test,
        "sota_claim_pass": gate,
        "allowed_claim": (
            "outperforms reproduced SOTA on the official ESB/ATA benchmark"
            if gate else "no SOTA claim; report the benchmark-specific findings"
        ),
    }


def select_policy(summary: list[dict]) -> str:
    totals = [
        row for row in summary
        if row["airport"] == "ALL" and row["flights"] == "ALL"
        and row["config_id"].startswith("proposed_")
    ]
    if not totals:
        raise ValueError("no proposed policy results available")
    grouped: dict[str, list[dict]] = {}
    for row in totals:
        grouped.setdefault(row["config_id"], []).append(row)
    ranking = []
    for config_id, records in grouped.items():
        ranking.append((
            -sum(row["robust_optimal"] for row in records),
            -sum(row["optimal_runs"] for row in records),
            max(row["median_gap"] for row in records),
            max(row["par2"] for row in records),
            sum(row["mean_preprocess_time"] for row in records),
            config_id,
        ))
    return min(ranking)[-1]


def aggregate(run_dir: Path, phase: str, candidate: str | None) -> None:
    rows = _all_records(run_dir, phase)
    if not rows:
        raise ValueError(f"no records for phase {phase}")
    output = run_dir / "results" / phase
    output.mkdir(parents=True, exist_ok=True)
    by_config: dict[str, list[dict]] = {}
    for row in rows:
        by_config.setdefault(row["config_id"], []).append(row)
    for config_id, records in by_config.items():
        records.sort(key=lambda row: (
            row["instance_checksum"], float(row["timeout"]), int(row["seed"])
        ))
        (output / f"{config_id}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in records),
            encoding="utf-8",
        )
    summary = _summary(rows)
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    totals = [
        row for row in summary
        if row["airport"] == "ALL" and row["flights"] == "ALL"
    ]
    latex = [
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Configuration & Time (s) & Solved & Runs & Median gap & PAR-2 \\",
        r"\midrule",
    ]
    for row in totals:
        label = str(row["config_id"]).replace("_", r"\_")
        latex.append(
            f"{label} & {row['timeout']:g} & {row['robust_optimal']}/{row['instances']} "
            f"& {row['optimal_runs']}/{row['runs']} & {row['median_gap']:.4f} "
            f"& {row['par2']:.2f} " + r"\\"
        )
    latex.extend((r"\bottomrule", r"\end{tabular}"))
    (output / "summary.tex").write_text("\n".join(latex) + "\n", encoding="utf-8")
    if phase == "tuning":
        selected = select_policy(summary)
        config = next(row for row in proposed_grid() if row.id == selected)
        _atomic_json(run_dir / "locked_policy.json", {
            "config_id": selected, "config_hash": config.digest,
            "selection_order": ["robust coverage", "optimal runs", "median gap", "PAR-2", "preprocess time", "config id"],
        })
        print(f"locked tuning winner: {selected}")
    if candidate and {candidate, "karsu23_fc", "okur25_sg", "karsu23_rfh"} <= set(by_config):
        report = claim_report(rows, candidate)
        _atomic_json(output / "claim_report.json", report)
        markdown = [
            f"# Claim audit: {phase}", "",
            f"Candidate: `{candidate}`", "",
            f"SOTA claim gate: **{'PASS' if report['sota_claim_pass'] else 'FAIL'}**", "",
            report["allowed_claim"], "", "## Coverage", "",
            "| Timeout | Candidate | FC 2023 | Gain | Holm p | PAR-2 ratio [95% CI] | Gap pass |",
            "|---:|---:|---:|---:|---:|---:|:---:|",
        ]
        for item in report["coverage"]:
            markdown.append(
                f"| {item['timeout']:g} | {item['candidate_optimal']} | "
                f"{item['baseline_optimal']} | {item['gain']} | "
                f"{item['mcnemar_holm_p']:.4g} | "
                f"{item['par2_ratio']:.3f} "
                f"[{item['par2_ratio_ci95'][0]:.3f}, {item['par2_ratio_ci95'][1]:.3f}] | "
                f"{'yes' if item['coverage_pass'] else 'no'} |"
            )
        (output / "claim.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
        if phase == "validation":
            coverage_ok = all(item["candidate_optimal"] >= item["baseline_optimal"] for item in report["coverage"])
            _atomic_json(run_dir / "validation_gate.json", {
                "candidate": candidate, "coverage_not_lower": coverage_ok,
            })
        print(json.dumps(report, ensure_ascii=False, indent=2))


def _find_config(config_id: str) -> PaperConfig:
    matches = [row for row in TUNING_CONFIGS + METRIC_RLT_CONFIGS if row.id == config_id]
    if len(matches) != 1:
        raise ValueError(f"unknown or ambiguous config id: {config_id}")
    return matches[0]


def prepare(run_dir: Path, manifest_path: Path) -> None:
    manifest = _manifest(manifest_path)
    _pilot_entries(manifest)
    run_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, "-m", "agap_sat", manifest["tuning"][0]["path"],
         "--method", "karsu23-mip", "--timeout", "2", "--threads", "1",
         "--profile", "K21"],
        check=True, capture_output=True, text=True, timeout=15,
        env=_solver_environment(),
    )
    _atomic_json(run_dir / "experiment_manifest.json", {
        "replica_manifest": str(manifest_path.resolve()),
        "replica_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "pilot_instances": [row["checksum"] for row in _pilot_entries(manifest)],
        "pilot_configs": [row.id for row in PILOT_CONFIGS],
        "tuning_configs": [row.id for row in TUNING_CONFIGS],
        "seeds": [1, 2, 3], "threads": 1,
        "exact_timeouts": [60, 3600], "heuristic_timeout": 200,
        "git_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
            capture_output=True, text=True, timeout=2,
        ).stdout.strip(),
        "git_dirty": bool(subprocess.run(
            ["git", "status", "--porcelain"], cwd=ROOT, check=True,
            capture_output=True, text=True, timeout=2,
        ).stdout.strip()),
    })
    print(f"environment and Gurobi preflight passed; manifest written to {run_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agap-paper")
    parser.add_argument(
        "command",
        choices=(
            "prepare", "pilot", "screen", "hard", "tuning", "validation",
            "official", "aggregate",
        ),
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--official-manifest", type=Path, default=ROOT / "data" / "official" / "esb_ata" / "split.json")
    parser.add_argument("--candidate")
    parser.add_argument(
        "--phase",
        choices=("pilot", "screen", "hard", "tuning", "validation", "official"),
    )
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not 0 <= args.shard_index < args.shard_count:
        raise SystemExit("require 0 <= --shard-index < --shard-count")
    if args.command == "prepare":
        prepare(args.run_dir, args.manifest)
        return 0
    if args.command == "aggregate":
        if not args.phase:
            raise SystemExit("aggregate requires --phase")
        aggregate(args.run_dir, args.phase, args.candidate)
        return 0

    manifest_path = args.official_manifest if args.command == "official" else args.manifest
    manifest = _manifest(manifest_path)
    if args.command == "pilot":
        entries, configs, split = _pilot_entries(manifest), PILOT_CONFIGS, "tuning"
        timeout_for = lambda config: (60.0,)
        dataset_id = manifest["benchmark"]
    elif args.command == "screen":
        if not args.candidate:
            raise SystemExit("screen requires --candidate")
        entries, split = _pilot_entries(manifest), "tuning"
        configs = (
            next(row for row in BASELINES if row.id == "karsu23_fc"),
            _find_config(args.candidate),
        )
        timeout_for = lambda config: (60.0,)
        dataset_id = manifest["benchmark"]
    elif args.command == "hard":
        if not args.candidate:
            raise SystemExit("hard requires --candidate")
        entries, split = _pilot_entries(manifest), "tuning"
        configs = (
            next(row for row in BASELINES if row.id == "karsu23_fc"),
            _find_config(args.candidate),
        )
        timeout_for = lambda config: (3600.0,)
        dataset_id = manifest["benchmark"]
    elif args.command == "tuning":
        entries, configs, split = manifest["tuning"], TUNING_CONFIGS, "tuning"
        timeout_for = lambda config: (60.0,)
        dataset_id = manifest["benchmark"]
    elif args.command == "validation":
        if not args.candidate:
            raise SystemExit("validation requires --candidate")
        entries, split = manifest["validation"], "validation"
        configs = (_find_config(args.candidate),) + tuple(
            row for row in BASELINES if row.id in {"karsu23_fc", "karsu23_rfh", "okur25_sg"}
        )
        timeout_for = lambda config: (
            (200.0,) if config.id == "karsu23_rfh"
            else (60.0, 200.0, 3600.0) if config.id == args.candidate
            else (60.0, 3600.0)
        )
        dataset_id = manifest["benchmark"]
    else:
        if not args.candidate:
            raise SystemExit("official requires --candidate")
        gate_path = args.run_dir / "validation_gate.json"
        if not gate_path.exists() or not json.loads(gate_path.read_text()).get("coverage_not_lower"):
            raise SystemExit("validation coverage gate failed or is missing; official test remains locked")
        entries = manifest.get("test") or manifest.get("official")
        if not entries:
            raise SystemExit("official manifest has no test/official entries")
        split, dataset_id = "official", manifest["benchmark"]
        configs = (_find_config(args.candidate),) + tuple(
            row for row in BASELINES if row.id in {"karsu23_fc", "karsu23_rfh", "okur25_mip", "okur25_sg"}
        )
        timeout_for = lambda config: (
            (200.0,) if config.id == "karsu23_rfh"
            else (60.0, 200.0, 3600.0) if config.id == args.candidate
            else (60.0, 3600.0)
        )
    run_jobs(
        run_dir=args.run_dir, phase=args.command, dataset_id=dataset_id,
        split=split, entries=entries, configs=configs,
        timeout_for=timeout_for, seeds=(1, 2, 3),
        shard_index=args.shard_index, shard_count=args.shard_count,
        resume=args.resume,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
