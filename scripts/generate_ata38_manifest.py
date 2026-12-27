#!/usr/bin/env python3
"""Generate reproducible ATA-scale (m=38, Fig. 3 opposed-arm) benchmark manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from agap_sat.generator import generate_k21_layout_replica


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--flights", nargs="+", type=int, default=[50, 100, 150])
    ap.add_argument("--sets", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4])
    ap.add_argument("--gates", type=int, default=38)
    args = ap.parse_args()

    inst_dir = args.out_dir / "instances"
    inst_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for nf in args.flights:
        for lset in args.sets:
            for seed in args.seeds:
                data = generate_k21_layout_replica(nf, args.gates, lset, seed)
                p = inst_dir / f"ata{args.gates}_n{nf}_set{lset}_seed{seed}.json"
                raw = json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n"
                p.write_text(raw, encoding="utf-8")
                entries.append(
                    {
                        "path": str(p.resolve()),
                        "checksum": hashlib.sha256(p.read_bytes()).hexdigest(),
                        "profile": "K21",
                        "flights": nf,
                        "fixed_gates": args.gates,
                        "load_set": lset,
                        "generator_seed": seed,
                        "benchmark_label": f"ATA-{args.gates}-opposed-replica",
                    }
                )
    manifest = {
        "benchmark": f"ATA-{args.gates}-opposed-replica",
        "tuning": [],
        "validation": [],
        "test": entries,
    }
    mpath = args.out_dir / "split.json"
    mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(entries)} instances -> {mpath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
