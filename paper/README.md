# Manuscript and supplementary material

This directory contains the v19 LaTeX source used for the submitted manuscript, the bibliography, figures, and the supplementary tables and verification scripts. The compiled PDF is delivered in the parent workspace under `output/caie_revision_v19_20261227/CAIE_manuscript.pdf` and is intentionally excluded from this source repository.

From this directory, the deterministic table checks are:

```bash
python3 -B supplement/reproduce.py
python3 -B supplement/verify_tables.py
python3 -B supplement/check_clique.py
```

The scripts reconstruct the published CSV summaries from the packaged records. Fresh optimization reruns require the optional Gurobi dependency and the input staging described in `docs/reruns.md`.
