#!/usr/bin/env python3
"""Generate strictly independent-seed K21 benchmark manifests (zero prefix sharing).

Every (layout, flights, load_set, replicate) receives a globally unique RNG seed
so smaller schedules never share prefixes with larger schedules and opposed-arm
instances never reuse parallel-arm flight schedules.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from agap_sat.generator import generate_k21_layout_replica, generate_k21_replica


def _write_suite(
    out_dir: Path,
    benchmark_name: str,
    specs: list[tuple[str, int, int, int, int]],
) -> Path:
    """specs: list of (layout, flights, gates, load_set, unique_seed)."""
    inst_dir = out_dir / "instances"
    inst_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    seen_seeds: set[int] = set()
    for layout, nf, gates, lset, seed in specs:
        if seed in seen_seeds:
            raise ValueError(f"duplicate generator seed {seed}")
        seen_seeds.add(seed)
        if layout == "parallel":
            data = generate_k21_replica(nf, gates, lset, seed)
        elif layout == "opposed":
            data = generate_k21_layout_replica(nf, gates, lset, seed)
        else:
            raise ValueError(f"unknown layout {layout}")
        fname = f"{layout}_m{gates}_n{nf}_set{lset}_seed{seed}.json"
        p = inst_dir / fname
        p.write_text(
            json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        entries.append(
            {
                "path": str(p.resolve()),
                "checksum": hashlib.sha256(p.read_bytes()).hexdigest(),
                "profile": "K21",
                "layout": layout,
                "flights": nf,
                "fixed_gates": gates,
                "load_set": lset,
                "generator_seed": seed,
                "benchmark_label": benchmark_name,
            }
        )
    manifest = {
        "benchmark": benchmark_name,
        "independence_guarantee": "globally unique generator_seed per instance; zero prefix or schedule sharing",
        "tuning": [],
        "validation": [],
        "test": entries,
    }
    mpath = out_dir / "split.json"
    mpath.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(entries)} independent instances -> {mpath}")
    return mpath


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", type=Path, required=True)
    args = ap.parse_args()

    # 1) K21-v1 Independent Held-Out Test: 32 instances (4 sizes x 2 sets x 4 unique seeds: 1001..1032)
    v1_specs = []
    seed = 1001
    for nf in (30, 50, 100, 150):
        for lset in (1, 2):
            for _ in range(4):
                v1_specs.append(("parallel", nf, 18, lset, seed))
                seed += 1
    _write_suite(args.base_dir / "k21-v1-indep", "K21-v1-independent-32", v1_specs)

    # 2) K21-v2 Independent Held-Out Test: 16 instances (4 sizes x 2 sets x 2 unique seeds: 2001..2016)
    v2_specs = []
    seed = 2001
    for nf in (30, 50, 100, 150):
        for lset in (1, 2):
            for _ in range(2):
                v2_specs.append(("opposed", nf, 18, lset, seed))
                seed += 1
    _write_suite(args.base_dir / "k21-v2-indep", "K21-v2-independent-16", v2_specs)

    # 3) Independent Leave-One-Out Ablation Set: 8 instances (n=50, 100 x sets 1,2 x parallel/opposed; seeds 3001..3008)
    abl_specs = []
    seed = 3001
    for layout in ("parallel", "opposed"):
        for nf in (50, 100):
            for lset in (1, 2):
                abl_specs.append((layout, nf, 18, lset, seed))
                seed += 1
    _write_suite(args.base_dir / "k21-ablation-indep", "K21-ablation-independent-8", abl_specs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
