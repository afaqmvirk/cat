# Auditor design

## Definition

The AMR Bias Auditor is a reusable evaluation pipeline.

It is not the logistic regression model itself. It wraps a genotype-based AMR model with stress tests that ask whether the model's apparent performance is stable across surveillance contexts.

## Inputs

- isolate-level table
- binary phenotype target
- genotype feature columns
- metadata columns

## Core modules

1. **Representation audit**
   - class balance
   - location distribution
   - source distribution
   - metadata missingness
   - SNP cluster coverage

2. **Baseline model benchmark**
   - random stratified split
   - logistic regression
   - random forest

3. **Bias-aware split engine**
   - SNP-cluster-aware split
   - location-held-out split
   - country-held-out split
   - source-bucket-held-out split
   - isolation-type-held-out split

4. **Subgroup performance audit**
   - random-test metrics by metadata subgroup

5. **Warning system**
   - metadata missingness flags
   - F1 drop flags
   - low subgroup performance flags

6. **Report generator**
   - writes a Markdown audit report and all supporting CSVs

## Main manuscript phrasing

"We developed a lightweight auditor that wraps genotype-based AMR prediction models with representation, subgroup, and surveillance-aware generalization checks. The auditor compares ordinary random-split performance with SNP-cluster-aware, location-held-out, and source-held-out evaluations and reports warning flags when aggregate performance hides subgroup instability."
