# Experiment T600 — time-budget sensitivity

This independent experiment tests whether the reported method ranking and optimality gaps are artifacts of the 60 s budget. It uses the 24 larger K21 schedules in `plan_factorial.csv`, all six methods in the matched comparison set, and seeds 1–3, for 432 runs. The only changed solver budget is 600 s. The source commit is `4ac68092a3ac8be1395fe3e500a265fda92f194a`, with one thread per run on C4-highcpu-8.

`prior_60s.csv` contains the exact 60 s records from the consolidated `six_methods.csv` table for the same schedule–method–seed keys. `runs600.csv` contains the validated 600 s analysis. `report600.py` excludes the diagnostic RFH bound from global-gap calculations because RFH is a feasible-plan heuristic. It computes paired gap changes, proof counts, time-limit counts and method-level summaries after all records validate.

All 432 jobs validated with zero missing records, zero error records and zero late returns. None of the 360 bounded-method runs proved optimality at 600 s. OK-LR-SG reached its 1,000-iteration cap in all 72 runs. For OK-LR-B, the raw Lagrangian bound was below the analytical bound in all 72 runs, so the analytical bound remained the reported lower bound. At 600 s, MD-RLT had the lowest feasible cost in 52 of 72 schedule–seed pairs. At the schedule level it beat RFH on 18 schedules and FC on 21 schedules.

The raw per-job archive is `time_sensitivity_600_records.tgz` with SHA-256 `241892a42788d4bac26c6f5d926c10eead46a4ca0fd8c79c6782314bb9f38543`.

The tar member owners and timestamps have been cleared. File contents are unchanged. The original container digest was `a8b89125534bea6f4b784153ebcb2c0e7d402eede1c3eecaad0d6b6279c009f5`.
