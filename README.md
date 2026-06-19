# AMR Bias Auditor

This project builds a lightweight auditor for antimicrobial resistance prediction models using public NCBI E. coli/Shigella ciprofloxacin data.

The pipeline:
1. Loads a machine-learning-ready isolate table.
2. Trains genotype-based AMR prediction models.
3. Evaluates random-split performance.
4. Re-evaluates performance under SNP-cluster-aware, location-held-out, source-held-out, and isolation-type-held-out splits.
5. Generates tables, figures, warning flags, and an audit report.

Main dataset:
E. coli/Shigella + ciprofloxacin resistance.

Main command:
python auditor/scripts/run_ecoli_cipro_audit.py