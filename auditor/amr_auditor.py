#!/usr/bin/env python3
"""
Config-ready AMR Bias Auditor.

The auditor trains genotype-based AMR models and tests whether performance is
stable across surveillance-aware splits such as SNP cluster, geography, source,
and isolation type.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models import build_logistic_regression, build_random_forest, predict_rule_based

warnings.filterwarnings("ignore", category=ConvergenceWarning)


@dataclass
class AuditConfig:
    input_path: Path
    output_dir: Path
    target_col: str
    feature_prefix: str = "amr__"
    location_col: str = "Location"
    source_col: str = "Isolation source"
    isolation_type_col: str = "Isolation type"
    cluster_col: str = "snp_cluster"
    id_col: str = "biosample"
    test_size: float = 0.20
    random_state: int = 42
    min_group_n: int = 50
    rule_markers: Optional[list[str]] = None
    task_name: str = "amr_task"
    organism_group: Optional[str] = None
    antibiotic: Optional[str] = None
    config_path: Optional[Path] = None


def ensure_dirs(output_dir: Path) -> Dict[str, Path]:
    paths = {
        "root": output_dir,
        "tables": output_dir / "tables",
        "figures": output_dir / "figures",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def write_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False)


def normalize_missing(series: pd.Series) -> pd.Series:
    normalized = series.astype("string").str.strip()
    return normalized.replace(
        {
            "": np.nan,
            "nan": np.nan,
            "NaN": np.nan,
            "None": np.nan,
            "none": np.nan,
            "unknown": np.nan,
            "Unknown": np.nan,
            "not collected": np.nan,
            "Not collected": np.nan,
            "missing": np.nan,
            "Missing": np.nan,
        }
    )


def source_bucket(value: object) -> str:
    if pd.isna(value):
        return "missing"
    text = str(value).lower().strip()
    if not text:
        return "missing"
    if "urine" in text or "uti" in text:
        return "urine"
    if "blood" in text or "sepsis" in text or "bacteremia" in text:
        return "blood_or_sepsis"
    if any(k in text for k in ["feces", "faeces", "fecal", "faecal", "stool", "rectal", "cecal", "caecal"]):
        return "fecal_cecal_rectal"
    if any(k in text for k in ["chicken", "turkey", "poultry", "broiler", "hen"]):
        return "poultry_food"
    if any(k in text for k in ["beef", "cattle", "cow", "ground beef"]):
        return "beef_food"
    if any(k in text for k in ["pork", "pig", "swine", "hog"]):
        return "pork_food"
    if any(k in text for k in ["water", "wastewater", "sewage", "environment", "soil"]):
        return "wastewater_environment"
    if any(k in text for k in ["food", "meat", "retail", "lettuce", "spinach", "produce"]):
        return "other_food"
    if any(k in text for k in ["wound", "abscess", "pus", "swab", "sputum", "respiratory", "tracheal"]):
        return "other_clinical"
    if any(k in text for k in ["animal", "farm", "livestock", "canine", "dog", "cat", "avian"]):
        return "animal_farm"
    return "other"


def add_audit_columns(df: pd.DataFrame, cfg: AuditConfig) -> pd.DataFrame:
    df = df.copy()
    if cfg.source_col in df.columns:
        df["source_bucket"] = df[cfg.source_col].apply(source_bucket)
    else:
        df["source_bucket"] = "missing"

    if cfg.location_col in df.columns:
        location = normalize_missing(df[cfg.location_col])
        df["country"] = location.str.split(":").str[0].str.strip()
        df["country"] = normalize_missing(df["country"])
    else:
        df["country"] = np.nan
    return df


def metric_dict(y_true, y_pred, y_prob) -> Dict[str, float]:
    y_true = pd.Series(y_true).astype(int)
    y_pred = pd.Series(y_pred).astype(int)
    y_prob = pd.Series(y_prob).astype(float)
    out = {
        "n": int(len(y_true)),
        "n_resistant": int(y_true.sum()),
        "n_susceptible": int((y_true == 0).sum()),
        "resistance_rate": float(y_true.mean()) if len(y_true) else np.nan,
        "accuracy": accuracy_score(y_true, y_pred) if len(y_true) else np.nan,
        "precision": precision_score(y_true, y_pred, zero_division=0) if len(y_true) else np.nan,
        "recall": recall_score(y_true, y_pred, zero_division=0) if len(y_true) else np.nan,
        "f1": f1_score(y_true, y_pred, zero_division=0) if len(y_true) else np.nan,
        "auroc": roc_auc_score(y_true, y_prob) if y_true.nunique() == 2 else np.nan,
    }
    if len(y_true):
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        out.update({"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)})
    return out


def fit_predict(model, X_train, y_train, X_test) -> Tuple[np.ndarray, np.ndarray]:
    model.fit(X_train, y_train)
    return model.predict(X_test), model.predict_proba(X_test)[:, 1]


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "No rows produced."
    text = df.copy()
    for col in text.columns:
        text[col] = text[col].map(lambda x: "NA" if pd.isna(x) else f"{x:.3f}" if isinstance(x, float) else str(x))
    header = "| " + " | ".join(text.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(text.columns)) + " |"
    rows = ["| " + " | ".join(row) + " |" for row in text.to_numpy(dtype=str)]
    return "\n".join([header, separator, *rows])


def validate_and_prepare(df: pd.DataFrame, cfg: AuditConfig) -> tuple[pd.DataFrame, list[str], pd.DataFrame, list[dict[str, str]]]:
    warnings_out: list[dict[str, str]] = []
    if cfg.target_col not in df.columns:
        raise ValueError(f"Target column {cfg.target_col!r} not found.")

    df = add_audit_columns(df, cfg)
    for col in [cfg.location_col, cfg.source_col, cfg.isolation_type_col, cfg.cluster_col, "country"]:
        if col in df.columns:
            df[col] = normalize_missing(df[col])

    valid_target = df[cfg.target_col].isin([0, 1])
    dropped = int((~valid_target).sum())
    if dropped:
        warnings_out.append({"severity": "medium", "flag": "invalid_target_rows_dropped", "detail": f"Dropped {dropped} rows without binary target values."})
    df = df[valid_target].copy()
    df[cfg.target_col] = df[cfg.target_col].astype(int)
    if df[cfg.target_col].nunique() != 2:
        raise ValueError(f"Target column {cfg.target_col!r} must contain exactly two classes after filtering.")

    feature_cols = [col for col in df.columns if col.startswith(cfg.feature_prefix)]
    if not feature_cols:
        raise ValueError(f"No feature columns found with prefix {cfg.feature_prefix!r}.")
    df[feature_cols] = df[feature_cols].fillna(0).astype(float)

    for col in [cfg.location_col, cfg.source_col, cfg.isolation_type_col, cfg.cluster_col]:
        if col not in df.columns:
            warnings_out.append({"severity": "high", "flag": "missing_requested_metadata_column", "detail": f"{col} is absent; related audit will be skipped."})

    organism_cols = [col for col in df.columns if "organism" in col.lower() or col.lower() == "scientific_name"]
    for col in organism_cols:
        has_campylobacter = df[col].astype("string").str.contains("Campylobacter", case=False, na=False).any()
        if has_campylobacter:
            warnings_out.append({"severity": "high", "flag": "unexpected_organism", "detail": f"{col} contains Campylobacter rows in this task dataset."})

    duplicate_rows = pd.DataFrame()
    if cfg.id_col in df.columns:
        dup_mask = df[cfg.id_col].notna() & df[cfg.id_col].duplicated(keep=False)
        duplicate_rows = df.loc[dup_mask, [cfg.id_col]].value_counts().reset_index(name="count")
        if not duplicate_rows.empty:
            warnings_out.append({"severity": "medium", "flag": "duplicate_biosamples", "detail": f"Found {len(duplicate_rows)} duplicated {cfg.id_col} values."})

    return df, feature_cols, duplicate_rows, warnings_out


def dataset_summary(df: pd.DataFrame, cfg: AuditConfig, feature_cols: list[str]) -> pd.DataFrame:
    def nunique(col: str) -> int:
        return int(df[col].nunique(dropna=True)) if col in df.columns else 0

    rows = [
        {"metric": "task_name", "value": cfg.task_name},
        {"metric": "organism_group", "value": cfg.organism_group or ""},
        {"metric": "antibiotic", "value": cfg.antibiotic or ""},
        {"metric": "total_isolates", "value": int(len(df))},
        {"metric": "susceptible", "value": int((df[cfg.target_col] == 0).sum())},
        {"metric": "resistant", "value": int(df[cfg.target_col].sum())},
        {"metric": "resistance_rate", "value": float(df[cfg.target_col].mean())},
        {"metric": "amr_genotype_features", "value": int(len(feature_cols))},
        {"metric": "locations", "value": nunique(cfg.location_col)},
        {"metric": "sources", "value": nunique(cfg.source_col)},
        {"metric": "source_buckets", "value": nunique("source_bucket")},
        {"metric": "isolation_types", "value": nunique(cfg.isolation_type_col)},
        {"metric": "snp_clusters", "value": nunique(cfg.cluster_col)},
    ]
    if cfg.cluster_col in df.columns:
        rows.append({"metric": "snp_cluster_coverage", "value": float(df[cfg.cluster_col].notna().mean())})
    return pd.DataFrame(rows)


def missingness_table(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    for col in columns:
        if col not in df.columns:
            rows.append({"column": col, "missing": np.nan, "missing_percent": np.nan, "present": False})
        else:
            missing = int(df[col].isna().sum())
            rows.append({"column": col, "missing": missing, "missing_percent": 100 * missing / len(df), "present": True})
    return pd.DataFrame(rows)


def representation_table(df: pd.DataFrame, group_col: str, target_col: str) -> pd.DataFrame:
    columns = ["group", "n", "resistant", "susceptible", "resistance_rate"]
    if group_col not in df.columns:
        return pd.DataFrame(columns=columns)
    rows = []
    for group, group_df in df.groupby(group_col, dropna=False):
        y = group_df[target_col].astype(int)
        rows.append(
            {
                "group": "missing" if pd.isna(group) else str(group),
                "n": int(len(group_df)),
                "resistant": int(y.sum()),
                "susceptible": int((y == 0).sum()),
                "resistance_rate": float(y.mean()),
            }
        )
    return pd.DataFrame(rows, columns=columns).sort_values(["n", "group"], ascending=[False, True])


def random_split_audit(df: pd.DataFrame, cfg: AuditConfig, feature_cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    X = df[feature_cols]
    y = df[cfg.target_col].astype(int)
    train_idx, test_idx = train_test_split(df.index, test_size=cfg.test_size, stratify=y, random_state=cfg.random_state)
    X_train, X_test = X.loc[train_idx], X.loc[test_idx]
    y_train, y_test = y.loc[train_idx], y.loc[test_idx]

    rows = []
    predictions = []
    coefficients = pd.DataFrame()

    rule_pred, rule_prob = predict_rule_based(X_test, markers=cfg.rule_markers)
    rule_metrics = metric_dict(y_test, rule_pred, rule_prob)
    rule_metrics.update({"model": "rule_based", "split_type": "random_stratified"})
    rows.append(rule_metrics)
    predictions.append(prediction_frame(df, test_idx, "rule_based", "random_stratified", y_test, rule_pred, rule_prob))

    models = {
        "logistic_regression": build_logistic_regression(cfg.random_state),
        "random_forest": build_random_forest(cfg.random_state),
    }
    for name, model in models.items():
        y_pred, y_prob = fit_predict(model, X_train, y_train, X_test)
        metrics = metric_dict(y_test, y_pred, y_prob)
        metrics.update({"model": name, "split_type": "random_stratified"})
        rows.append(metrics)
        predictions.append(prediction_frame(df, test_idx, name, "random_stratified", y_test, y_pred, y_prob))
        if name == "logistic_regression":
            coefficients = pd.DataFrame(
                {
                    "feature": feature_cols,
                    "coefficient": model.coef_[0],
                    "abs_coefficient": np.abs(model.coef_[0]),
                }
            ).sort_values("abs_coefficient", ascending=False)

    return pd.DataFrame(rows), pd.concat(predictions, axis=0), coefficients


def prediction_frame(df, test_idx, model_name, split_type, y_true, y_pred, y_prob) -> pd.DataFrame:
    pred = df.loc[test_idx].copy()
    pred["model"] = model_name
    pred["split_type"] = split_type
    pred["true_label"] = y_true.to_numpy()
    pred["predicted_label"] = y_pred
    pred["predicted_probability"] = y_prob
    return pred


def snp_cluster_audit(df: pd.DataFrame, cfg: AuditConfig, feature_cols: list[str]) -> pd.DataFrame:
    if cfg.cluster_col not in df.columns:
        return pd.DataFrame([{"model": "not_run", "split_type": "snp_cluster_group_shuffle", "reason": f"{cfg.cluster_col} not found"}])
    cluster_df = df.dropna(subset=[cfg.cluster_col]).copy()
    if len(cluster_df) < cfg.min_group_n or cluster_df[cfg.target_col].nunique() != 2:
        return pd.DataFrame([{"model": "not_run", "split_type": "snp_cluster_group_shuffle", "reason": "not enough clustered rows/classes", "n_available": len(cluster_df)}])

    X = cluster_df[feature_cols]
    y = cluster_df[cfg.target_col].astype(int)
    groups = cluster_df[cfg.cluster_col]
    splitter = GroupShuffleSplit(n_splits=25, test_size=cfg.test_size, random_state=cfg.random_state)
    selected = None
    for train_pos, test_pos in splitter.split(X, y, groups=groups):
        if y.iloc[train_pos].nunique() == 2 and y.iloc[test_pos].nunique() == 2:
            selected = (train_pos, test_pos)
            break
    if selected is None:
        return pd.DataFrame([{"model": "not_run", "split_type": "snp_cluster_group_shuffle", "reason": "no split retained both classes"}])

    train_pos, test_pos = selected
    train_idx = cluster_df.index[train_pos]
    test_idx = cluster_df.index[test_pos]
    train_groups = set(cluster_df.loc[train_idx, cfg.cluster_col].dropna())
    test_groups = set(cluster_df.loc[test_idx, cfg.cluster_col].dropna())
    leakage = len(train_groups & test_groups)

    rows = []
    for name, model in {
        "logistic_regression": build_logistic_regression(cfg.random_state),
        "random_forest": build_random_forest(cfg.random_state),
    }.items():
        y_pred, y_prob = fit_predict(model, X.loc[train_idx], y.loc[train_idx], X.loc[test_idx])
        metrics = metric_dict(y.loc[test_idx], y_pred, y_prob)
        metrics.update(
            {
                "model": name,
                "split_type": "snp_cluster_group_shuffle",
                "n_train": int(len(train_idx)),
                "n_test": int(len(test_idx)),
                "n_train_clusters": int(len(train_groups)),
                "n_test_clusters": int(len(test_groups)),
                "cluster_leakage_count": int(leakage),
                "cluster_metadata_coverage": float(len(cluster_df) / len(df)),
            }
        )
        rows.append(metrics)
    return pd.DataFrame(rows)


def leave_one_group_out_audit(df: pd.DataFrame, cfg: AuditConfig, feature_cols: list[str], group_col: str) -> pd.DataFrame:
    if group_col not in df.columns:
        return pd.DataFrame([{"held_out_col": group_col, "held_out_group": "not_run", "reason": f"{group_col} not found"}])
    audit_df = df.dropna(subset=[group_col]).copy()
    eligible_groups = audit_df[group_col].value_counts()
    eligible_groups = eligible_groups[eligible_groups >= cfg.min_group_n].index.tolist()
    rows = []
    for group in eligible_groups:
        test_df = audit_df[audit_df[group_col] == group]
        train_df = audit_df[audit_df[group_col] != group]
        y_train = train_df[cfg.target_col].astype(int)
        y_test = test_df[cfg.target_col].astype(int)
        if y_train.nunique() != 2 or y_test.nunique() != 2:
            continue
        y_pred, y_prob = fit_predict(
            build_logistic_regression(cfg.random_state),
            train_df[feature_cols],
            y_train,
            test_df[feature_cols],
        )
        metrics = metric_dict(y_test, y_pred, y_prob)
        metrics.update(
            {
                "model": "logistic_regression",
                "split_type": f"{group_col}_held_out",
                "held_out_col": group_col,
                "held_out_group": str(group),
                "n_train": int(len(train_df)),
                "n_test": int(len(test_df)),
                "test_resistance_rate": float(y_test.mean()),
            }
        )
        rows.append(metrics)
    if not rows:
        return pd.DataFrame([{"held_out_col": group_col, "held_out_group": "not_run", "reason": "no eligible groups after size/class filters"}])
    return pd.DataFrame(rows).sort_values("f1", ascending=True)


def subgroup_performance_from_predictions(pred_df: pd.DataFrame, group_cols: list[str], min_n: int) -> pd.DataFrame:
    rows = []
    lr_pred = pred_df[pred_df["model"] == "logistic_regression"].copy()
    for group_col in group_cols:
        if group_col not in lr_pred.columns:
            continue
        for group, group_df in lr_pred.groupby(group_col, dropna=False):
            if len(group_df) < min_n or group_df["true_label"].nunique() != 2:
                continue
            metrics = metric_dict(group_df["true_label"], group_df["predicted_label"], group_df["predicted_probability"])
            metrics.update({"group_col": group_col, "group": "missing" if pd.isna(group) else str(group)})
            rows.append(metrics)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["group_col", "f1"], ascending=[True, True])


def build_main_summary(baseline: pd.DataFrame, cluster: pd.DataFrame, holdouts: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for _, row in baseline.iterrows():
        rows.append(summary_row("random_split", row, "overall", "standard stratified random train-test split"))
    if "f1" in cluster.columns:
        for _, row in cluster.iterrows():
            notes = f"cluster leakage={row.get('cluster_leakage_count', 'NA')}; coverage={row.get('cluster_metadata_coverage', np.nan)}"
            rows.append(summary_row("snp_cluster_aware_split", row, "overall_cluster_subset", notes))
    for audit, table in holdouts.items():
        if table.empty or "f1" not in table.columns:
            continue
        valid = table.dropna(subset=["f1"])
        if valid.empty:
            continue
        lowest = valid.sort_values("f1").iloc[0]
        median = valid.median(numeric_only=True)
        rows.append(
            {
                "audit": audit,
                "model": "logistic_regression",
                "comparison_level": "median_across_heldout_groups",
                "n_test": float(median.get("n_test", np.nan)),
                "f1": float(median.get("f1", np.nan)),
                "auroc": float(median.get("auroc", np.nan)),
                "precision": float(median.get("precision", np.nan)),
                "recall": float(median.get("recall", np.nan)),
                "notes": f"lowest F1 group={lowest.get('held_out_group', 'NA')}; lowest F1={lowest.get('f1', np.nan):.3f}",
            }
        )
    return pd.DataFrame(rows)


def summary_row(audit: str, row: pd.Series, level: str, notes: str) -> dict:
    return {
        "audit": audit,
        "model": row.get("model"),
        "comparison_level": level,
        "n_test": row.get("n_test", row.get("n")),
        "f1": row.get("f1"),
        "auroc": row.get("auroc"),
        "precision": row.get("precision"),
        "recall": row.get("recall"),
        "notes": notes,
    }


def build_warnings(
    initial_warnings: list[dict[str, str]],
    summary: pd.DataFrame,
    missingness: pd.DataFrame,
    subgroup: pd.DataFrame,
    cluster: pd.DataFrame,
) -> pd.DataFrame:
    flags = list(initial_warnings)
    for _, row in missingness.iterrows():
        if row.get("present") is False:
            flags.append({"severity": "high", "flag": "missing_requested_metadata_column", "detail": f"{row['column']} is absent."})
        elif pd.notna(row.get("missing_percent")) and row["missing_percent"] > 30:
            flags.append({"severity": "medium", "flag": "metadata_missingness_gt_30pct", "detail": f"{row['column']} missingness is {row['missing_percent']:.1f}%."})

    if "cluster_metadata_coverage" in cluster.columns:
        coverage = pd.to_numeric(cluster["cluster_metadata_coverage"], errors="coerce").dropna()
        if not coverage.empty and coverage.iloc[0] < 0.80:
            flags.append({"severity": "medium", "flag": "snp_cluster_coverage_lt_80pct", "detail": f"SNP cluster coverage is {coverage.iloc[0]:.1%}."})

    baseline_lr = summary[(summary["audit"] == "random_split") & (summary["model"] == "logistic_regression")] if not summary.empty else pd.DataFrame()
    if not baseline_lr.empty:
        base_f1 = baseline_lr.iloc[0]["f1"]
        for _, row in summary.iterrows():
            if row["audit"] == "random_split" or pd.isna(row.get("f1")):
                continue
            drop = base_f1 - row["f1"]
            if drop > 0.15:
                flags.append({"severity": "high", "flag": "held_out_f1_drop_gt_0_15", "detail": f"{row['audit']} F1={row['f1']:.3f}; random F1={base_f1:.3f}; drop={drop:.3f}."})
        for _, row in summary.iterrows():
            if pd.notna(row.get("auroc")) and pd.notna(row.get("f1")) and row["auroc"] >= 0.90 and row["f1"] < 0.75:
                flags.append({"severity": "medium", "flag": "high_auroc_low_f1", "detail": f"{row['audit']} / {row['model']} AUROC={row['auroc']:.3f} but F1={row['f1']:.3f}."})

    if not subgroup.empty:
        extreme = subgroup[(subgroup["n"] < 100) & ((subgroup["f1"] < 0.60) | (subgroup["f1"] > 0.98))]
        for _, row in extreme.head(20).iterrows():
            flags.append({"severity": "low", "flag": "small_group_extreme_metric", "detail": f"{row['group_col']}={row['group']} has F1={row['f1']:.3f} on n={int(row['n'])}."})

    if not flags:
        flags.append({"severity": "info", "flag": "no_major_flags", "detail": "No warnings triggered by default thresholds."})
    return pd.DataFrame(flags).drop_duplicates()


def make_figures(
    df: pd.DataFrame,
    cfg: AuditConfig,
    summary: pd.DataFrame,
    coefficients: pd.DataFrame,
    subgroup: pd.DataFrame,
    paths: Dict[str, Path],
) -> None:
    import matplotlib.pyplot as plt

    counts = df[cfg.target_col].value_counts().sort_index()
    plt.figure(figsize=(5, 4))
    plt.bar(["susceptible", "resistant"], [counts.get(0, 0), counts.get(1, 0)], color=["#4c78a8", "#f58518"])
    plt.ylabel("Isolates")
    plt.title("Class balance")
    plt.tight_layout()
    plt.savefig(paths["figures"] / "class_balance.png", dpi=200)
    plt.close()

    if cfg.location_col in df.columns:
        top = df[cfg.location_col].value_counts().head(15).sort_values()
        plt.figure(figsize=(7, 5))
        plt.barh(top.index.astype(str), top.values, color="#54a24b")
        plt.xlabel("Isolates")
        plt.title("Top locations")
        plt.tight_layout()
        plt.savefig(paths["figures"] / "top_locations.png", dpi=200)
        plt.close()

    source_counts = df["source_bucket"].value_counts().sort_values()
    plt.figure(figsize=(7, 5))
    plt.barh(source_counts.index.astype(str), source_counts.values, color="#b279a2")
    plt.xlabel("Isolates")
    plt.title("Source bucket distribution")
    plt.tight_layout()
    plt.savefig(paths["figures"] / "source_bucket_distribution.png", dpi=200)
    plt.close()

    plot_summary_metric(summary, "f1", paths["figures"] / "random_vs_audit_f1.png")
    plot_summary_metric(summary, "auroc", paths["figures"] / "random_vs_audit_auroc.png")

    if not coefficients.empty:
        top_coef = coefficients.reindex(coefficients["coefficient"].abs().sort_values(ascending=False).index).head(20).sort_values("coefficient")
        plt.figure(figsize=(8, 6))
        colors = np.where(top_coef["coefficient"] >= 0, "#e45756", "#4c78a8")
        plt.barh(top_coef["feature"], top_coef["coefficient"], color=colors)
        plt.xlabel("Logistic regression coefficient")
        plt.title("Top logistic coefficients")
        plt.tight_layout()
        plt.savefig(paths["figures"] / "top_logistic_coefficients.png", dpi=200)
        plt.close()

    if not subgroup.empty and "f1" in subgroup.columns:
        subgroup_plot = subgroup.dropna(subset=["f1"]).copy()
        subgroup_plot["label"] = subgroup_plot["group_col"] + ": " + subgroup_plot["group"].astype(str)
        subgroup_plot = subgroup_plot.sort_values("f1").head(15).sort_values("f1")
        plt.figure(figsize=(8, 6))
        plt.barh(subgroup_plot["label"], subgroup_plot["f1"], color="#f58518")
        plt.xlabel("F1 score")
        plt.xlim(0, 1)
        plt.title("Lowest subgroup F1 scores")
        plt.tight_layout()
        plt.savefig(paths["figures"] / "subgroup_f1_scores.png", dpi=200)
        plt.close()


def plot_summary_metric(summary: pd.DataFrame, metric: str, path: Path) -> None:
    import matplotlib.pyplot as plt

    if summary.empty or metric not in summary.columns:
        return
    plot_df = summary.dropna(subset=[metric]).copy()
    if plot_df.empty:
        return
    plot_df["label"] = plot_df["audit"] + "\n" + plot_df["model"].astype(str)
    plot_df = plot_df.sort_values(metric)
    plt.figure(figsize=(8, 5))
    plt.barh(plot_df["label"], plot_df[metric], color="#72b7b2")
    plt.xlabel(metric.upper())
    plt.xlim(0, 1)
    plt.title(f"Random vs audit {metric.upper()}")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def write_report(path: Path, cfg: AuditConfig, dataset: pd.DataFrame, summary: pd.DataFrame, warnings_df: pd.DataFrame) -> None:
    report_summary = summary[["audit", "model", "comparison_level", "n_test", "f1", "auroc", "precision", "recall", "notes"]] if not summary.empty else summary
    interpretation = build_interpretation(summary)
    lines = [
        "# AMR Bias Auditor Report",
        "",
        "## Scope",
        f"- Task: `{cfg.task_name}`",
        f"- Organism group: `{cfg.organism_group or 'not specified'}`",
        f"- Antibiotic: `{cfg.antibiotic or 'not specified'}`",
        f"- Input dataset: `{cfg.input_path}`",
        f"- Target column: `{cfg.target_col}`",
        f"- Genotype feature prefix: `{cfg.feature_prefix}`",
        "",
        "Metadata are used for auditing and stress testing, not as model predictors.",
        "",
        "## Dataset Summary",
        markdown_table(dataset),
        "",
        "## Main Audit Summary",
        markdown_table(report_summary),
        "",
        "## Warnings",
        markdown_table(warnings_df),
        "",
        "## Interpretation",
        interpretation,
        "",
        "## Limitations",
        "- This is an observational audit of public surveillance data, not a clinical validation study.",
        "- Metadata fields can be missing, inconsistent, or recorded at different levels of detail.",
        "- SNP-cluster-aware results apply only to isolates with SNP-cluster metadata.",
        "- Source buckets are rule-based and should be reviewed for each dataset.",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def build_interpretation(summary: pd.DataFrame) -> str:
    if summary.empty:
        return "No model summary rows were generated, so interpretation is limited to dataset representation and warning tables."

    baseline = summary[(summary["audit"] == "random_split") & (summary["model"] == "logistic_regression")]
    baseline_f1 = baseline.iloc[0]["f1"] if not baseline.empty else np.nan
    baseline_auc = baseline.iloc[0]["auroc"] if not baseline.empty else np.nan

    parts = []
    if pd.notna(baseline_f1) and pd.notna(baseline_auc):
        parts.append(f"The logistic regression model achieved strong random-split performance (F1={baseline_f1:.3f}, AUROC={baseline_auc:.3f}).")

    cluster = summary[(summary["audit"] == "snp_cluster_aware_split") & (summary["model"] == "logistic_regression")]
    if not cluster.empty and pd.notna(cluster.iloc[0].get("f1")) and pd.notna(baseline_f1):
        cluster_f1 = cluster.iloc[0]["f1"]
        drop = baseline_f1 - cluster_f1
        if drop <= 0.05:
            parts.append(f"SNP-cluster-aware performance remained close to the random split (F1={cluster_f1:.3f}), with no evidence of model collapse across available clusters.")
        else:
            parts.append(f"SNP-cluster-aware performance was lower than the random split (F1={cluster_f1:.3f}; drop={drop:.3f}), so cluster metadata should be interpreted carefully.")

    holdouts = summary[(summary["model"] == "logistic_regression") & summary["audit"].astype(str).str.endswith("_holdout")].copy()
    if not holdouts.empty and pd.notna(baseline_f1):
        holdouts["f1_drop"] = baseline_f1 - pd.to_numeric(holdouts["f1"], errors="coerce")
        dropped = holdouts.dropna(subset=["f1_drop"]).sort_values("f1_drop", ascending=False)
        important = dropped[dropped["f1_drop"] > 0.05]
        if not important.empty:
            audits = ", ".join(row["audit"].replace("_", "-") for _, row in important.head(3).iterrows())
            parts.append(f"The largest surveillance-aware F1 drops occurred in {audits}, indicating that aggregate random-split metrics do not fully capture reliability across metadata contexts.")
        else:
            parts.append("Held-out metadata audits were broadly similar to random-split performance at the default thresholds.")

    return " ".join(parts) if parts else "Interpretation should be based on the generated summary and warning tables."


def run_audit(cfg: AuditConfig) -> None:
    paths = ensure_dirs(cfg.output_dir)
    raw_df = pd.read_csv(cfg.input_path, low_memory=False)
    df, feature_cols, duplicate_biosamples, initial_warnings = validate_and_prepare(raw_df, cfg)

    dataset = dataset_summary(df, cfg, feature_cols)
    missingness = missingness_table(df, [cfg.location_col, cfg.source_col, cfg.isolation_type_col, cfg.cluster_col])
    location_repr = representation_table(df, cfg.location_col, cfg.target_col)
    source_repr = representation_table(df, "source_bucket", cfg.target_col)
    isolation_repr = representation_table(df, cfg.isolation_type_col, cfg.target_col)
    cluster_repr = representation_table(df, cfg.cluster_col, cfg.target_col)

    baseline, random_predictions, coefficients = random_split_audit(df, cfg, feature_cols)
    cluster = snp_cluster_audit(df, cfg, feature_cols)
    holdouts = {
        "location_holdout": leave_one_group_out_audit(df, cfg, feature_cols, cfg.location_col),
        "country_holdout": leave_one_group_out_audit(df, cfg, feature_cols, "country"),
        "source_bucket_holdout": leave_one_group_out_audit(df, cfg, feature_cols, "source_bucket"),
        "isolation_type_holdout": leave_one_group_out_audit(df, cfg, feature_cols, cfg.isolation_type_col),
    }
    subgroup = subgroup_performance_from_predictions(random_predictions, [cfg.location_col, "country", "source_bucket", cfg.isolation_type_col], cfg.min_group_n)
    summary = build_main_summary(baseline, cluster, holdouts)
    warnings_df = build_warnings(initial_warnings, summary, missingness, subgroup, cluster)

    write_csv(dataset, paths["tables"] / "dataset_summary.csv")
    write_csv(missingness, paths["tables"] / "metadata_missingness.csv")
    write_csv(location_repr, paths["tables"] / "location_representation.csv")
    write_csv(source_repr, paths["tables"] / "source_bucket_representation.csv")
    write_csv(isolation_repr, paths["tables"] / "isolation_type_representation.csv")
    write_csv(cluster_repr, paths["tables"] / "snp_cluster_representation.csv")
    write_csv(baseline, paths["tables"] / "baseline_random_split_metrics.csv")
    write_csv(cluster, paths["tables"] / "snp_cluster_split_results.csv")
    write_csv(holdouts["location_holdout"], paths["tables"] / "location_holdout_results.csv")
    write_csv(holdouts["country_holdout"], paths["tables"] / "country_holdout_results.csv")
    write_csv(holdouts["source_bucket_holdout"], paths["tables"] / "source_bucket_holdout_results.csv")
    write_csv(holdouts["isolation_type_holdout"], paths["tables"] / "isolation_type_holdout_results.csv")
    write_csv(subgroup, paths["tables"] / "subgroup_performance.csv")
    write_csv(summary, paths["tables"] / "main_audit_summary.csv")
    write_csv(warnings_df, paths["tables"] / "audit_warnings.csv")
    write_csv(random_predictions, paths["tables"] / "random_split_predictions.csv")
    write_csv(coefficients, paths["tables"] / "logistic_coefficients.csv")
    write_csv(duplicate_biosamples, paths["tables"] / "duplicate_biosamples.csv")

    make_figures(df, cfg, summary, coefficients, subgroup, paths)
    write_report(paths["root"] / "AUDIT_REPORT.md", cfg, dataset, summary, warnings_df)

    manifest = {
        "task_name": cfg.task_name,
        "organism_group": cfg.organism_group,
        "antibiotic": cfg.antibiotic,
        "config_path": str(cfg.config_path) if cfg.config_path else None,
        "input_path": str(cfg.input_path),
        "output_dir": str(cfg.output_dir),
        "target_col": cfg.target_col,
        "feature_prefix": cfg.feature_prefix,
        "n_rows": int(len(df)),
        "n_features": int(len(feature_cols)),
        "random_seed": cfg.random_state,
        "rule_markers": cfg.rule_markers,
        "tables_written": sorted(path.name for path in paths["tables"].glob("*.csv")),
        "figures_written": sorted(path.name for path in paths["figures"].glob("*.png")),
    }
    (paths["root"] / "audit_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Audit complete. Report written to: {paths['root'] / 'AUDIT_REPORT.md'}")


def parse_args(argv: Optional[Sequence[str]] = None) -> AuditConfig:
    parser = argparse.ArgumentParser(description="Run the AMR Bias Auditor.")
    parser.add_argument("--input", required=True, help="Input ML-ready isolate-level CSV.")
    parser.add_argument("--output", required=True, help="Output directory for audit results.")
    parser.add_argument("--target", required=True, help="Binary target column.")
    parser.add_argument("--feature-prefix", default="amr__", help="Prefix for genotype feature columns.")
    parser.add_argument("--location-col", default="Location", help="Location metadata column.")
    parser.add_argument("--source-col", default="Isolation source", help="Isolation source metadata column.")
    parser.add_argument("--isolation-type-col", default="Isolation type", help="Isolation type metadata column.")
    parser.add_argument("--cluster-col", default="snp_cluster", help="SNP cluster metadata column.")
    parser.add_argument("--id-col", default="biosample", help="Isolate identifier column.")
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--min-group-n", type=int, default=50)
    parser.add_argument("--rule-markers", nargs="*", default=None, help="Optional marker substrings for the rule baseline.")
    args = parser.parse_args(argv)
    return AuditConfig(
        input_path=Path(args.input),
        output_dir=Path(args.output),
        target_col=args.target,
        feature_prefix=args.feature_prefix,
        location_col=args.location_col,
        source_col=args.source_col,
        isolation_type_col=args.isolation_type_col,
        cluster_col=args.cluster_col,
        id_col=args.id_col,
        test_size=args.test_size,
        random_state=args.random_state,
        min_group_n=args.min_group_n,
        rule_markers=args.rule_markers,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    cfg = parse_args(argv)
    try:
        run_audit(cfg)
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
