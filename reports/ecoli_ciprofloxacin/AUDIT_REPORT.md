# AMR Bias Auditor Report

## Scope
- Task: `ecoli_ciprofloxacin`
- Organism group: `E.coli and Shigella`
- Antibiotic: `ciprofloxacin`
- Input dataset: `C:\Users\afaqv\Code\cat\data\processed\ecoli_ciprofloxacin\ml_ready.csv`
- Target column: `ciprofloxacin_resistant`
- Genotype feature prefix: `amr__`

Metadata are used for auditing and stress testing, not as model predictors.

## Dataset Summary
| metric | value |
| --- | --- |
| task_name | ecoli_ciprofloxacin |
| organism_group | E.coli and Shigella |
| antibiotic | ciprofloxacin |
| total_isolates | 8008 |
| susceptible | 6519 |
| resistant | 1489 |
| resistance_rate | 0.186 |
| amr_genotype_features | 759 |
| locations | 70 |
| sources | 311 |
| source_buckets | 12 |
| isolation_types | 2 |
| snp_clusters | 1741 |
| snp_cluster_coverage | 0.430 |

## Main Audit Summary
| audit | model | comparison_level | n_test | f1 | auroc | precision | recall | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| random_split | rule_based | overall | 1602.000 | 0.830 | 0.943 | 0.726 | 0.970 | standard stratified random train-test split |
| random_split | logistic_regression | overall | 1602.000 | 0.908 | 0.975 | 0.861 | 0.960 | standard stratified random train-test split |
| random_split | random_forest | overall | 1602.000 | 0.897 | 0.981 | 0.852 | 0.946 | standard stratified random train-test split |
| snp_cluster_aware_split | logistic_regression | overall_cluster_subset | 679.000 | 0.905 | 0.966 | 0.874 | 0.938 | cluster leakage=0; coverage=0.43006993006993005 |
| snp_cluster_aware_split | random_forest | overall_cluster_subset | 679.000 | 0.890 | 0.979 | 0.861 | 0.920 | cluster leakage=0; coverage=0.43006993006993005 |
| location_holdout | logistic_regression | median_across_heldout_groups | 202.000 | 0.891 | 0.983 | 0.956 | 0.921 | lowest F1 group=Canada:Alberta; lowest F1=0.000 |
| country_holdout | logistic_regression | median_across_heldout_groups | 338.000 | 0.819 | 0.940 | 0.748 | 0.720 | lowest F1 group=Canada; lowest F1=0.364 |
| source_bucket_holdout | logistic_regression | median_across_heldout_groups | 397.000 | 0.856 | 0.956 | 0.803 | 0.902 | lowest F1 group=other; lowest F1=0.476 |
| isolation_type_holdout | logistic_regression | median_across_heldout_groups | 4004.000 | 0.631 | 0.907 | 0.826 | 0.630 | lowest F1 group=environmental/other; lowest F1=0.434 |

## Warnings
| severity | flag | detail |
| --- | --- | --- |
| medium | metadata_missingness_gt_30pct | snp_cluster missingness is 57.0%. |
| medium | snp_cluster_coverage_lt_80pct | SNP cluster coverage is 43.0%. |
| high | held_out_f1_drop_gt_0_15 | isolation_type_holdout F1=0.631; random F1=0.908; drop=0.277. |
| medium | high_auroc_low_f1 | isolation_type_holdout / logistic_regression AUROC=0.907 but F1=0.631. |
| low | small_group_extreme_metric | Location=USA:IA has F1=0.000 on n=59. |
| low | small_group_extreme_metric | Location=Netherlands has F1=1.000 on n=55. |
| low | small_group_extreme_metric | country=Netherlands has F1=1.000 on n=55. |

## Interpretation
The logistic regression model achieved strong random-split performance (F1=0.908, AUROC=0.975). SNP-cluster-aware performance remained close to the random split (F1=0.905), with no evidence of model collapse across available clusters. The largest surveillance-aware F1 drops occurred in isolation-type-holdout, country-holdout, source-bucket-holdout, indicating that aggregate random-split metrics do not fully capture reliability across metadata contexts.

## Limitations
- This is an observational audit of public surveillance data, not a clinical validation study.
- Metadata fields can be missing, inconsistent, or recorded at different levels of detail.
- SNP-cluster-aware results apply only to isolates with SNP-cluster metadata.
- Source buckets are rule-based and should be reviewed for each dataset.