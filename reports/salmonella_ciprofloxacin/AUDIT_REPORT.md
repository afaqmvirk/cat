# AMR Bias Auditor Report

## Scope
- Task: `salmonella_ciprofloxacin`
- Organism group: `Salmonella enterica`
- Antibiotic: `ciprofloxacin`
- Input dataset: `C:\Users\afaqv\Code\cat\data\processed\salmonella_ciprofloxacin\ml_ready.csv`
- Target column: `ciprofloxacin_resistant`
- Genotype feature prefix: `amr__`

Metadata are used for auditing and stress testing, not as model predictors.

## Dataset Summary
| metric | value |
| --- | --- |
| task_name | salmonella_ciprofloxacin |
| organism_group | Salmonella enterica |
| antibiotic | ciprofloxacin |
| total_isolates | 9582 |
| susceptible | 8827 |
| resistant | 755 |
| resistance_rate | 0.079 |
| amr_genotype_features | 148 |
| locations | 139 |
| sources | 180 |
| source_buckets | 11 |
| isolation_types | 2 |
| snp_clusters | 888 |
| snp_cluster_coverage | 0.969 |

## Main Audit Summary
| audit | model | comparison_level | n_test | f1 | auroc | precision | recall | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| random_split | rule_based | overall | 1917.000 | 0.960 | 0.975 | 0.966 | 0.954 | standard stratified random train-test split |
| random_split | logistic_regression | overall | 1917.000 | 0.957 | 0.987 | 0.960 | 0.954 | standard stratified random train-test split |
| random_split | random_forest | overall | 1917.000 | 0.953 | 0.988 | 0.966 | 0.940 | standard stratified random train-test split |
| snp_cluster_aware_split | logistic_regression | overall_cluster_subset | 2336.000 | 0.786 | 0.962 | 0.846 | 0.733 | cluster leakage=0; coverage=0.9689000208724692 |
| snp_cluster_aware_split | random_forest | overall_cluster_subset | 2336.000 | 0.815 | 0.965 | 0.917 | 0.733 | cluster leakage=0; coverage=0.9689000208724692 |
| location_holdout | logistic_regression | median_across_heldout_groups | 336.000 | 0.984 | 1.000 | 1.000 | 1.000 | lowest F1 group=USA; lowest F1=0.714 |
| country_holdout | logistic_regression | median_across_heldout_groups | 4718.000 | 0.551 | 0.906 | 0.574 | 0.799 | lowest F1 group=USA; lowest F1=0.253 |
| source_bucket_holdout | logistic_regression | median_across_heldout_groups | 303.000 | 0.839 | 0.993 | 0.725 | 1.000 | lowest F1 group=fecal_cecal_rectal; lowest F1=0.667 |
| isolation_type_holdout | logistic_regression | median_across_heldout_groups | 4791.000 | 0.762 | 0.973 | 0.812 | 0.799 | lowest F1 group=environmental/other; lowest F1=0.744 |

## Warnings
| severity | flag | detail |
| --- | --- | --- |
| medium | duplicate_biosamples | Found 1 duplicated biosample values. |
| high | held_out_f1_drop_gt_0_15 | snp_cluster_aware_split F1=0.786; random F1=0.957; drop=0.171. |
| high | held_out_f1_drop_gt_0_15 | country_holdout F1=0.551; random F1=0.957; drop=0.406. |
| high | held_out_f1_drop_gt_0_15 | isolation_type_holdout F1=0.762; random F1=0.957; drop=0.195. |
| medium | high_auroc_low_f1 | country_holdout / logistic_regression AUROC=0.906 but F1=0.551. |
| low | small_group_extreme_metric | Location=USA:CO has F1=1.000 on n=90. |
| low | small_group_extreme_metric | Location=USA:CT has F1=1.000 on n=80. |
| low | small_group_extreme_metric | Location=USA:IA has F1=1.000 on n=53. |
| low | small_group_extreme_metric | Location=USA:MN has F1=1.000 on n=95. |
| low | small_group_extreme_metric | Location=USA:MO has F1=1.000 on n=57. |
| low | small_group_extreme_metric | Location=USA:OR has F1=1.000 on n=50. |
| low | small_group_extreme_metric | Location=USA:TN has F1=1.000 on n=98. |

## Interpretation
The logistic regression model achieved strong random-split performance (F1=0.957, AUROC=0.987). SNP-cluster-aware performance was lower than the random split (F1=0.786; drop=0.171), so cluster metadata should be interpreted carefully. The largest surveillance-aware F1 drops occurred in country-holdout, isolation-type-holdout, source-bucket-holdout, indicating that aggregate random-split metrics do not fully capture reliability across metadata contexts.

## Limitations
- This is an observational audit of public surveillance data, not a clinical validation study.
- Metadata fields can be missing, inconsistent, or recorded at different levels of detail.
- SNP-cluster-aware results apply only to isolates with SNP-cluster metadata.
- Source buckets are rule-based and should be reviewed for each dataset.