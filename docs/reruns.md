# Fresh optimization reruns

The repository separates deterministic table checking from optimizer reruns. The former is license-free and is the default validation path. A fresh MIP run requires:

1. Gurobi 12.0.3 and a valid license supplied outside the repository.
2. One worker thread, `MIPGap=0`, `MIPGapAbs=0`, `MIPFocus=0`, and the seed specified by the experiment manifest.
3. The packaged synthetic input path, or provider-authorized original files for Incheon.
4. A fresh output directory so that published CSVs are never overwritten.

The controlled diagnostic drivers are `drivers/main60.py` and `drivers/run234.py`. They are reference drivers for the reported experiments, not an unattended cloud job. Set the time limit and output directory explicitly before launching a run. The repository does not contain a Gurobi license, cloud credentials, machine-specific host assertions, or a shutdown command.

For a rerun of the manuscript's 60-second analysis, preserve the experiment seed, configuration, and effective time-budget convention described in the manuscript and in the supplementary CSV manifests. Record the Gurobi version, CPU model, operating-system image, and license mode alongside the generated JSONL/CSV output.
