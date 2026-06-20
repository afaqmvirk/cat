# AMR Bias Auditor Report

## Scope
- Task: `ecoli_ceftriaxone`
- Organism group: `E.coli and Shigella`
- Antibiotic: `ceftriaxone`
- Input dataset: `C:\Users\afaqv\Code\cat\data\processed\ecoli_ceftriaxone\ml_ready.csv`
- Target column: `ceftriaxone_resistant`
- Genotype feature prefix: `amr__`

Metadata are used for auditing and stress testing, not as model predictors.

## Dataset Summary
| metric | value |
| --- | --- |
| task_name | ecoli_ceftriaxone |
| organism_group | E.coli and Shigella |
| antibiotic | ceftriaxone |
| total_isolates | 7247 |
| susceptible | 5672 |
| resistant | 1575 |
| resistance_rate | 0.217 |
| amr_genotype_features | 700 |
| locations | 60 |
| sources | 279 |
| source_buckets | 12 |
| isolation_types | 2 |
| snp_clusters | 1613 |
| snp_cluster_coverage | 0.440 |

## Main Audit Summary
| audit | model | comparison_level | n_test | f1 | auroc | precision | recall | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| random_split | rule_based | overall | 1450.000 | 0.653 | 0.848 | 0.489 | 0.981 | standard stratified random train-test split |
| random_split | logistic_regression | overall | 1450.000 | 0.931 | 0.984 | 0.899 | 0.965 | standard stratified random train-test split |
| random_split | random_forest | overall | 1450.000 | 0.850 | 0.970 | 0.749 | 0.984 | standard stratified random train-test split |
| snp_cluster_aware_split | logistic_regression | overall_cluster_subset | 632.000 | 0.914 | 0.972 | 0.892 | 0.938 | cluster leakage=0; coverage=0.44018214433558717 |
| snp_cluster_aware_split | random_forest | overall_cluster_subset | 632.000 | 0.855 | 0.956 | 0.811 | 0.903 | cluster leakage=0; coverage=0.44018214433558717 |
| location_holdout | logistic_regression | median_across_heldout_groups | 208.000 | 0.991 | 1.000 | 0.992 | 1.000 | lowest F1 group=Pakistan; lowest F1=0.133 |
| country_holdout | logistic_regression | median_across_heldout_groups | 687.000 | 0.735 | 0.797 | 0.746 | 0.748 | lowest F1 group=Pakistan; lowest F1=0.133 |
| source_bucket_holdout | logistic_regression | median_across_heldout_groups | 250.000 | 0.958 | 0.981 | 0.955 | 0.962 | lowest F1 group=other; lowest F1=0.541 |
| isolation_type_holdout | logistic_regression | median_across_heldout_groups | 3623.500 | 0.770 | 0.949 | 0.817 | 0.760 | lowest F1 group=clinical; lowest F1=0.699 |

## Warnings
| severity | flag | detail |
| --- | --- | --- |
| medium | metadata_missingness_gt_30pct | snp_cluster missingness is 56.0%. |
| medium | snp_cluster_coverage_lt_80pct | SNP cluster coverage is 44.0%. |
| high | held_out_f1_drop_gt_0_15 | country_holdout F1=0.735; random F1=0.931; drop=0.196. |
| high | held_out_f1_drop_gt_0_15 | isolation_type_holdout F1=0.770; random F1=0.931; drop=0.161. |
| low | small_group_extreme_metric | Location=USA:IA has F1=1.000 on n=55. |
| low | small_group_extreme_metric | source_bucket=blood_or_sepsis has F1=1.000 on n=53. |
| low | small_group_extreme_metric | source_bucket=pork_food has F1=1.000 on n=96. |

## Interpretation
The logistic regression model achieved strong random-split performance (F1=0.931, AUROC=0.984). SNP-cluster-aware performance remained close to the random split (F1=0.914), with no evidence of model collapse across available clusters. The largest surveillance-aware F1 drops occurred in country-holdout, isolation-type-holdout, indicating that aggregate random-split metrics do not fully capture reliability across metadata contexts.

## Limitations
- This is an observational audit of public surveillance data, not a clinical validation study.
- Metadata fields can be missing, inconsistent, or recorded at different levels of detail.
- SNP-cluster-aware results apply only to isolates with SNP-cluster metadata.
- Source buckets are rule-based and should be reviewed for each dataset.