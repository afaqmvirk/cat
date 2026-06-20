# AMR Bias Auditor

AMR Bias Auditor is a reproducible workflow for training genotype-based antimicrobial resistance models and auditing whether their performance remains stable across surveillance contexts.

The included case studies use `E.coli and Shigella` isolates with AMR genotype features prefixed with `amr__`:

- ciprofloxacin, target `ciprofloxacin_resistant`
- ceftriaxone, target `ceftriaxone_resistant`

## What the Auditor Does

The auditor compares ordinary random-split performance with surveillance-aware evaluations:

- SNP-cluster-aware train/test splitting.
- Location-held-out and country-held-out evaluation.
- Source-bucket-held-out evaluation.
- Isolation-type-held-out evaluation.
- Subgroup performance on the random test set.
- Metadata missingness, representation, warning flags, figures, and a Markdown audit report.

Metadata columns are used for auditing, not as predictor features in the genotype models.

## Repository Structure

```text
data/raw/                         Raw isolate and AST tables
data/processed/ecoli_ciprofloxacin/  Processed merged and ML-ready case-study tables
configs/                          YAML task definitions
auditor/                          Reusable auditor package and scripts
models/                           Reusable model builders and rule baseline
reports/ecoli_ciprofloxacin/      Generated tables, figures, report, and manifest
manuscript/                       Manuscript source, bibliography, and PDF
archive/                          Old scripts, duplicate outputs, and temporary material
```

## Install

```bash
pip install -r requirements.txt
```

## Run the E. coli/Ciprofloxacin Case Study

Prepare processed files from raw TSV files when needed:

```bash
python auditor/scripts/prepare_task_data.py --config configs/ecoli_ciprofloxacin.yaml
python auditor/scripts/prepare_task_data.py --config configs/ecoli_ceftriaxone.yaml
```

Run one configured task:

```bash
python auditor/scripts/run_ecoli_cipro_audit.py
```

Equivalent config-driven command:

```bash
python auditor/scripts/run_one_task.py --config configs/ecoli_ciprofloxacin.yaml
```

Run ceftriaxone:

```bash
python auditor/scripts/run_one_task.py --config configs/ecoli_ceftriaxone.yaml
```

Run every task config:

```bash
python auditor/scripts/run_all_tasks.py
```

The auditor can also be called directly:

```bash
python auditor/amr_auditor.py \
  --input data/processed/ecoli_ciprofloxacin/ml_ready.csv \
  --output reports/ecoli_ciprofloxacin \
  --target ciprofloxacin_resistant \
  --feature-prefix amr__ \
  --location-col Location \
  --source-col "Isolation source" \
  --isolation-type-col "Isolation type" \
  --cluster-col snp_cluster
```

## Outputs

The case-study run writes:

```text
reports/ecoli_ciprofloxacin/AUDIT_REPORT.md
reports/ecoli_ciprofloxacin/audit_manifest.json
reports/ecoli_ciprofloxacin/tables/
reports/ecoli_ciprofloxacin/figures/
```

Key tables include dataset summary, metadata missingness, representation tables, random-split metrics, SNP-cluster split results, held-out audit results, subgroup performance, warning flags, and the main audit summary.

Key figures include class balance, top locations, source-bucket distribution, random-vs-audit F1, random-vs-audit AUROC, and top logistic regression coefficients.

## Add a New Task

Create a new YAML file in `configs/` with the same structure as `configs/ecoli_ciprofloxacin.yaml`, pointing to task-specific raw TSV files, processed output paths, target column, metadata columns, feature prefix, optional rule-baseline markers, and report directory. Then run:

```bash
python auditor/scripts/prepare_task_data.py --config configs/your_task.yaml
python auditor/scripts/run_one_task.py --config configs/your_task.yaml
```
