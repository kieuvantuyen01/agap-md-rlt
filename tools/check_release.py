from pathlib import Path
import hashlib, csv, sys
root=Path(__file__).resolve().parents[1]
for p in root.rglob('*'):
    if not p.is_file(): continue
    s=str(p.relative_to(root))
    if any(x in s for x in ('/.git/','.venv/','__pycache__/')): continue
    if p.name in {'gurobi.lic','.env'} or p.suffix in {'.key','.pem','.p12'}:
        raise SystemExit(f'forbidden secret-like file: {s}')
manifest=root/'data'/'synthetic_manifest.csv'
rows=list(csv.DictReader(manifest.open()))
if len(rows)!=74: raise SystemExit(f'expected 74 synthetic inputs, found {len(rows)}')
for row in rows:
    p=root/row['file']
    if not p.exists(): raise SystemExit(f'missing input: {p}')
    got=hashlib.sha256(p.read_bytes()).hexdigest()
    if got != row['sha256']: raise SystemExit(f'hash mismatch: {p}')
print(f'OK: {len(rows)} synthetic inputs, no secret-like files')
