# AMR Bias Auditor v1

This is the actual reusable auditor program for the project.

It is **not just the result tables**. It is a command-line workflow that takes an ML-ready isolate-level AMR dataset and generates the audit outputs.

## What the auditor takes as input

A CSV file where each row is one isolate and the table has:

- a binary target column, e.g. `ciprofloxacin_resistant`
- binary AMR genotype feature columns, e.g. columns starting with `amr__`
- metadata columns for auditing:
  - `Location`
  - `Isolation source`
  - `Isolation type`
  - `snp_cluster`

The metadata columns are **not used as predictors** in the main genotype model. They are used to audit generalization.

## What the auditor does

1. Summarizes dataset composition.
2. Measures metadata missingness.
3. Builds representation tables for location, country proxy, source, source bucket, isolation type, and SNP cluster.
4. Trains logistic regression and random forest on a stratified random split.
5. Runs a SNP-cluster-aware split using `GroupShuffleSplit`.
6. Runs leave-one-group-out audits for location, country proxy, source bucket, and isolation type.
7. Measures subgroup performance on the random test set.
8. Generates warning flags for high metadata missingness, F1 drops, and low subgroup F1.
9. Writes a Markdown report.

## Install requirements

```bash
pip install -r requirements.txt
```

## Run on the E. coli/Shigella + ciprofloxacin dataset

```bash
python amr_auditor.py \
  --input /mnt/data/ecoli_ciprofloxacin_ml_ready.csv \
  --output /mnt/data/ecoli_cipro_audit_from_tool \
  --target ciprofloxacin_resistant \
  --feature-prefix amr__ \
  --location-col Location \
  --source-col "Isolation source" \
  --isolation-type-col "Isolation type" \
  --cluster-col snp_cluster
```

On your own machine, replace the input and output paths with your local paths.

## Main outputs

```text
AUDIT_REPORT.md
audit_manifest.json
tables/
figures/
```

Important tables:

```text
tables/main_audit_summary.csv
tables/warning_flags.csv
tables/baseline_random_split_metrics.csv
tables/snp_cluster_split_results.csv
tables/location_holdout_results.csv
tables/country_holdout_results.csv
tables/source_bucket_holdout_results.csv
tables/isolation_type_holdout_results.csv
tables/random_test_subgroup_performance.csv
tables/metadata_missingness.csv
```

## What makes this an auditor?

A normal AMR prediction script asks:

> How accurate is my model on a random test set?

This auditor asks:

> Does the model still behave well when the test data come from different SNP clusters, locations, source categories, or isolation types?

That is why the auditor is the **evaluation workflow**, not a new classifier.

## Current limitations

- The auditor assumes a binary resistant/susceptible task.
- It uses binary AMR genotype features already present in the CSV.
- Source bucketing is rule-based and should be reviewed for each dataset.
- SNP-cluster-aware evaluation only covers rows with SNP cluster metadata.
- It does not perform calibration or threshold tuning.
- It is a v1 prototype, not a clinical validation tool.
