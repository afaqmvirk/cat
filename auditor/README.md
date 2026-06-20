# Auditor Package

`auditor/amr_auditor.py` is the reusable AMR Bias Auditor engine. It is config-ready and does not hard-code the E. coli/ciprofloxacin case study.

## Inputs

The auditor expects an isolate-level CSV with:

- a binary target column such as `ciprofloxacin_resistant`
- binary AMR genotype columns such as `amr__gyrA_S83L`
- metadata columns for auditing, commonly `Location`, `Isolation source`, `Isolation type`, and `snp_cluster`

Metadata columns are retained for representation, subgroup, and held-out audits, but are not used as genotype model predictors.

## Scripts

```bash
python auditor/scripts/prepare_task_data.py --config configs/ecoli_ceftriaxone.yaml
python auditor/scripts/run_ecoli_cipro_audit.py
python auditor/scripts/run_one_task.py --config configs/ecoli_ciprofloxacin.yaml
python auditor/scripts/run_one_task.py --config configs/ecoli_ceftriaxone.yaml
python auditor/scripts/run_all_tasks.py
```

## Main Outputs

```text
AUDIT_REPORT.md
audit_manifest.json
tables/dataset_summary.csv
tables/metadata_missingness.csv
tables/baseline_random_split_metrics.csv
tables/snp_cluster_split_results.csv
tables/location_holdout_results.csv
tables/country_holdout_results.csv
tables/source_bucket_holdout_results.csv
tables/isolation_type_holdout_results.csv
tables/subgroup_performance.csv
tables/main_audit_summary.csv
tables/audit_warnings.csv
figures/
```

## Design Notes

The auditor asks whether strong aggregate AMR model performance is stable across surveillance contexts. The current case study achieved strong random-split performance and remained robust across available SNP clusters, while source-held-out and isolation-type-held-out audits revealed larger instability.
