# Data included in the artifact

`inputs/synthetic/` contains the 74 synthetic JSON instances used by the K21, Extra8, and Sim38 analyses. These files are replicas generated for the study and are not the proprietary or provider-distributed K21/ICN source matrices. `synthetic_manifest.csv` records a SHA-256 digest and byte count for every included input.

The original Incheon matrices are not redistributed here. `src/agap_sat/official_data.py` contains the conversion interface and accepts the provider files supplied under their own terms. The converted Incheon summary used by the manuscript is included in `paper/supplement/`.
