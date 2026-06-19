#!/usr/bin/env python3
"""
AMR Bias Auditor v1

Reusable command-line auditor for genotype-based antimicrobial resistance (AMR)
prediction tasks.

Given an isolate-level CSV with a binary AMR phenotype target, binary genotype
feature columns, and metadata columns, the auditor generates representation
summaries, random-split baselines, SNP-cluster-aware evaluation, leave-one-group
metadata holdouts, subgroup performance, warning flags, figures, and a Markdown
report.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split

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
    min_holdout_n: int = 100
    min_holdout_pos: int = 5
    max_holdout_groups: int = 50


def ensure_dirs(output_dir: Path) -> Dict[str, Path]:
    paths = {
        "root": output_dir,
        "tables": output_dir / "tables",
        "figures": output_dir / "figures",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


def normalize_missing(s: pd.Series) -> pd.Series:
    return s.replace({
        "": np.nan,
        "nan": np.nan,
        "NaN": np.nan,
        "None": np.nan,
        "unknown": np.nan,
        "Unknown": np.nan,
        "not collected": np.nan,
        "Not collected": np.nan,
    })


def write_csv(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False)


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
        out.update({
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
        })
    return out


def make_logistic_regression(random_state: int = 42) -> LogisticRegression:
    return LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        solver="liblinear",
        random_state=random_state,
    )


def make_random_forest(random_state: int = 42) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
        min_samples_leaf=2,
    )


def fit_predict(model, X_train, y_train, X_test) -> Tuple[np.ndarray, np.ndarray]:
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return y_pred, y_prob


def source_bucket(value) -> str:
    """Rule-based source bucketing for messy NCBI isolation-source text."""
    if pd.isna(value):
        return "missing"
    s = str(value).lower().strip()
    if not s:
        return "missing"
    if "urine" in s or "uti" in s:
        return "urine"
    if "blood" in s or "sepsis" in s or "bacteremia" in s:
        return "blood_or_sepsis"
    if any(k in s for k in ["feces", "faeces", "fecal", "faecal", "stool", "rectal", "cecal", "caecal"]):
        return "fecal_cecal_rectal"
    if any(k in s for k in ["wound", "abscess", "pus", "swab", "sputum", "respiratory", "tracheal"]):
        return "other_clinical"
    if any(k in s for k in ["chicken", "turkey", "poultry", "broiler", "hen"]):
        return "poultry_food"
    if any(k in s for k in ["beef", "cattle", "cow", "ground beef"]):
        return "beef_food"
    if any(k in s for k in ["pork", "pig", "swine", "hog"]):
        return "pork_food"
    if any(k in s for k in ["food", "meat", "retail", "lettuce", "spinach", "produce"]):
        return "other_food"
    if any(k in s for k in ["animal", "farm", "livestock", "canine", "dog", "cat", "avian"]):
        return "animal_farm"
    if any(k in s for k in ["water", "wastewater", "sewage", "environment", "soil"]):
        return "wastewater_environment"
    return "other"


def add_audit_columns(df: pd.DataFrame, cfg: AuditConfig) -> pd.DataFrame:
    df = df.copy()
    if cfg.source_col in df.columns:
        df["source_bucket"] = df[cfg.source_col].apply(source_bucket)
    else:
        df["source_bucket"] = "missing"
    if cfg.location_col in df.columns:
        loc = df[cfg.location_col].astype("string")
        df["country_proxy"] = loc.str.split(":").str[0].str.strip()
        df["country_proxy"] = normalize_missing(df["country_proxy"])
    else:
        df["country_proxy"] = np.nan
    return df


def dataset_summary(df: pd.DataFrame, cfg: AuditConfig, feature_cols: List[str]) -> pd.DataFrame:
    rows = [
        {"metric": "total_isolates", "value": len(df)},
        {"metric": "n_features", "value": len(feature_cols)},
        {"metric": "n_resistant", "value": int(df[cfg.target_col].sum())},
        {"metric": "n_susceptible", "value": int((df[cfg.target_col] == 0).sum())},
        {"metric": "resistance_rate", "value": float(df[cfg.target_col].mean())},
    ]
    if cfg.cluster_col in df.columns:
        rows.append({"metric": "isolates_with_snp_cluster", "value": int(df[cfg.cluster_col].notna().sum())})
        rows.append({"metric": "snp_cluster_missing_rate", "value": float(df[cfg.cluster_col].isna().mean())})
    return pd.DataFrame(rows)


def missingness_table(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    rows = []
    for col in columns:
        if col not in df.columns:
            rows.append({"column": col, "n_missing": None, "missing_rate": None, "present": False})
        else:
            rows.append({
                "column": col,
                "n_missing": int(df[col].isna().sum()),
                "missing_rate": float(df[col].isna().mean()),
                "present": True,
            })
    return pd.DataFrame(rows)


def representation_table(df: pd.DataFrame, group_col: str, target_col: str, min_n: int = 1) -> pd.DataFrame:
    if group_col not in df.columns:
        return pd.DataFrame(columns=["group_col", "group", "n", "n_resistant", "n_susceptible", "resistance_rate"])
    rows = []
    for group, g in df.groupby(group_col, dropna=False):
        if len(g) < min_n:
            continue
        y = g[target_col]
        rows.append({
            "group_col": group_col,
            "group": "MISSING" if pd.isna(group) else str(group),
            "n": int(len(g)),
            "n_resistant": int(y.sum()),
            "n_susceptible": int((y == 0).sum()),
            "resistance_rate": float(y.mean()),
        })
    return pd.DataFrame(rows).sort_values("n", ascending=False)


def random_split_audit(df: pd.DataFrame, cfg: AuditConfig, feature_cols: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    X = df[feature_cols]
    y = df[cfg.target_col].astype(int)
    train_idx, test_idx = train_test_split(
        df.index, test_size=cfg.test_size, stratify=y, random_state=cfg.random_state
    )
    X_train, X_test = X.loc[train_idx], X.loc[test_idx]
    y_train, y_test = y.loc[train_idx], y.loc[test_idx]
    models = {
        "logistic_regression": make_logistic_regression(cfg.random_state),
        "random_forest": make_random_forest(cfg.random_state),
    }
    metric_rows = []
    prediction_frames = []
    for name, model in models.items():
        y_pred, y_prob = fit_predict(model, X_train, y_train, X_test)
        md = metric_dict(y_test, y_pred, y_prob)
        md.update({"model": name, "split_type": "random_stratified"})
        metric_rows.append(md)
        pred_df = df.loc[test_idx].copy()
        pred_df["model"] = name
        pred_df["split_type"] = "random_stratified"
        pred_df["true_label"] = y_test.values
        pred_df["predicted_label"] = y_pred
        pred_df["predicted_probability"] = y_prob
        prediction_frames.append(pred_df)
    return pd.DataFrame(metric_rows), pd.concat(prediction_frames, axis=0)


def snp_cluster_audit(df: pd.DataFrame, cfg: AuditConfig, feature_cols: List[str]) -> pd.DataFrame:
    if cfg.cluster_col not in df.columns:
        return pd.DataFrame([{"model": "not_run", "split_type": "snp_cluster_group_shuffle", "reason": f"cluster column {cfg.cluster_col!r} not found"}])
    d = df.dropna(subset=[cfg.cluster_col]).copy()
    if len(d) < 100 or d[cfg.target_col].nunique() < 2:
        return pd.DataFrame([{"model": "not_run", "split_type": "snp_cluster_group_shuffle", "reason": "not enough rows/classes after dropping missing clusters", "n_available": len(d)}])
    X = d[feature_cols]
    y = d[cfg.target_col].astype(int)
    groups = d[cfg.cluster_col]
    splitter = GroupShuffleSplit(n_splits=1, test_size=cfg.test_size, random_state=cfg.random_state)
    train_pos, test_pos = next(splitter.split(X, y, groups=groups))
    train_idx = d.index[train_pos]
    test_idx = d.index[test_pos]
    X_train, X_test = X.loc[train_idx], X.loc[test_idx]
    y_train, y_test = y.loc[train_idx], y.loc[test_idx]
    train_groups = set(d.loc[train_idx, cfg.cluster_col].dropna())
    test_groups = set(d.loc[test_idx, cfg.cluster_col].dropna())
    leakage = len(train_groups & test_groups)
    rows = []
    for name, model in {
        "logistic_regression": make_logistic_regression(cfg.random_state),
        "random_forest": make_random_forest(cfg.random_state),
    }.items():
        y_pred, y_prob = fit_predict(model, X_train, y_train, X_test)
        md = metric_dict(y_test, y_pred, y_prob)
        md.update({
            "model": name,
            "split_type": "snp_cluster_group_shuffle",
            "n_train": int(len(train_idx)),
            "n_test": int(len(test_idx)),
            "n_train_clusters": int(len(train_groups)),
            "n_test_clusters": int(len(test_groups)),
            "cluster_leakage_count": int(leakage),
            "cluster_metadata_coverage": float(d.shape[0] / df.shape[0]),
        })
        rows.append(md)
    return pd.DataFrame(rows)


def leave_one_group_out_audit(df: pd.DataFrame, cfg: AuditConfig, feature_cols: List[str], group_col: str) -> pd.DataFrame:
    if group_col not in df.columns:
        return pd.DataFrame([{"held_out_col": group_col, "held_out_group": "not_run", "reason": f"group column {group_col!r} not found"}])
    d = df.dropna(subset=[group_col]).copy()
    group_counts = d[group_col].value_counts(dropna=True)
    eligible = group_counts[group_counts >= cfg.min_holdout_n].index.tolist()[: cfg.max_holdout_groups]
    rows = []
    for group in eligible:
        test_df = d[d[group_col] == group].copy()
        train_df = d[d[group_col] != group].copy()
        y_test = test_df[cfg.target_col].astype(int)
        y_train = train_df[cfg.target_col].astype(int)
        if y_test.nunique() < 2 or y_test.sum() < cfg.min_holdout_pos or (y_test == 0).sum() < cfg.min_holdout_pos:
            continue
        if y_train.nunique() < 2:
            continue
        X_train = train_df[feature_cols]
        X_test = test_df[feature_cols]
        model = make_logistic_regression(cfg.random_state)
        y_pred, y_prob = fit_predict(model, X_train, y_train, X_test)
        md = metric_dict(y_test, y_pred, y_prob)
        md.update({
            "model": "logistic_regression",
            "split_type": f"leave_one_{group_col}_out",
            "held_out_col": group_col,
            "held_out_group": str(group),
            "n_train": int(len(train_df)),
            "n_test": int(len(test_df)),
        })
        rows.append(md)
    if not rows:
        return pd.DataFrame([{"held_out_col": group_col, "held_out_group": "not_run", "reason": "no eligible groups after size/class filters"}])
    return pd.DataFrame(rows).sort_values("f1", ascending=True)


def subgroup_performance_from_predictions(pred_df: pd.DataFrame, group_cols: List[str], min_n: int) -> pd.DataFrame:
    rows = []
    pred_df = pred_df[pred_df["model"] == "logistic_regression"].copy()
    for group_col in group_cols:
        if group_col not in pred_df.columns:
            continue
        for group, g in pred_df.groupby(group_col, dropna=False):
            if len(g) < min_n:
                continue
            md = metric_dict(g["true_label"].astype(int), g["predicted_label"].astype(int), g["predicted_probability"].astype(float))
            md.update({
                "group_col": group_col,
                "group": "MISSING" if pd.isna(group) else str(group),
                "model": "logistic_regression",
                "split_type": "random_stratified_subgroup",
            })
            rows.append(md)
    return pd.DataFrame(rows).sort_values(["group_col", "f1"], ascending=[True, True]) if rows else pd.DataFrame()


def build_main_summary(baseline: pd.DataFrame, cluster: pd.DataFrame, holdout_tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for _, r in baseline.iterrows():
        rows.append({
            "audit": "random_split",
            "model": r.get("model"),
            "comparison_level": "overall",
            "n_test": r.get("n"),
            "f1": r.get("f1"),
            "auroc": r.get("auroc"),
            "precision": r.get("precision"),
            "recall": r.get("recall"),
            "notes": "standard stratified random train-test split",
        })
    if "f1" in cluster.columns:
        for _, r in cluster.iterrows():
            rows.append({
                "audit": "snp_cluster_aware_split",
                "model": r.get("model"),
                "comparison_level": "overall_cluster_subset",
                "n_test": r.get("n_test", r.get("n")),
                "f1": r.get("f1"),
                "auroc": r.get("auroc"),
                "precision": r.get("precision"),
                "recall": r.get("recall"),
                "notes": f"cluster leakage={r.get('cluster_leakage_count', 'NA')}; metadata coverage={r.get('cluster_metadata_coverage', 'NA')}",
            })
    for audit_name, table in holdout_tables.items():
        if table is None or table.empty or "f1" not in table.columns:
            continue
        valid = table.dropna(subset=["f1"])
        if valid.empty:
            continue
        lowest = valid.sort_values("f1", ascending=True).iloc[0]
        rows.append({
            "audit": audit_name,
            "model": "logistic_regression",
            "comparison_level": "median_across_heldout_groups",
            "n_test": valid["n_test"].median() if "n_test" in valid.columns else np.nan,
            "f1": valid["f1"].median(),
            "auroc": valid["auroc"].median(),
            "precision": valid["precision"].median(),
            "recall": valid["recall"].median(),
            "notes": f"lowest F1 group={lowest.get('held_out_group', 'NA')}; lowest F1={lowest.get('f1', np.nan):.3f}",
        })
    return pd.DataFrame(rows)


def build_warning_flags(summary: pd.DataFrame, missingness: pd.DataFrame, subgroup_perf: pd.DataFrame) -> pd.DataFrame:
    flags = []
    for _, r in missingness.iterrows():
        if r.get("present") is False:
            flags.append({"severity": "high", "flag": "missing_metadata_column", "detail": f"{r['column']} is absent"})
        elif pd.notna(r.get("missing_rate")) and r["missing_rate"] >= 0.30:
            flags.append({"severity": "medium", "flag": "high_metadata_missingness", "detail": f"{r['column']} missing rate is {r['missing_rate']:.1%}"})
    baseline_lr = summary[(summary["audit"] == "random_split") & (summary["model"] == "logistic_regression")] if not summary.empty else pd.DataFrame()
    if not baseline_lr.empty:
        base_f1 = baseline_lr.iloc[0]["f1"]
        base_auc = baseline_lr.iloc[0]["auroc"]
        for _, r in summary.iterrows():
            if r["audit"] == "random_split":
                continue
            if pd.notna(r.get("f1")) and pd.notna(base_f1):
                drop = base_f1 - r["f1"]
                if drop >= 0.15:
                    flags.append({"severity": "high", "flag": "large_f1_drop_vs_random", "detail": f"{r['audit']} F1={r['f1']:.3f}, random F1={base_f1:.3f}, drop={drop:.3f}"})
                elif drop >= 0.05:
                    flags.append({"severity": "medium", "flag": "moderate_f1_drop_vs_random", "detail": f"{r['audit']} F1={r['f1']:.3f}, random F1={base_f1:.3f}, drop={drop:.3f}"})
            if pd.notna(r.get("auroc")) and pd.notna(base_auc):
                drop = base_auc - r["auroc"]
                if drop >= 0.10:
                    flags.append({"severity": "medium", "flag": "auroc_drop_vs_random", "detail": f"{r['audit']} AUROC={r['auroc']:.3f}, random AUROC={base_auc:.3f}, drop={drop:.3f}"})
    if subgroup_perf is not None and not subgroup_perf.empty:
        low_f1 = subgroup_perf[(subgroup_perf["f1"].notna()) & (subgroup_perf["f1"] < 0.75)]
        for _, r in low_f1.head(20).iterrows():
            flags.append({"severity": "medium", "flag": "low_random_test_subgroup_f1", "detail": f"{r['group_col']}={r['group']} has F1={r['f1']:.3f} on n={int(r['n'])}"})
    if not flags:
        flags.append({"severity": "info", "flag": "no_major_flags", "detail": "No major flags triggered by default thresholds."})
    return pd.DataFrame(flags)


def write_report(path: Path, cfg: AuditConfig, dataset: pd.DataFrame, summary: pd.DataFrame, flags: pd.DataFrame) -> None:
    def fmt(x):
        if pd.isna(x):
            return "NA"
        if isinstance(x, float):
            return f"{x:.3f}"
        return str(x)
    lines = []
    lines.append("# AMR Bias Auditor Report\n")
    lines.append("## Scope\n")
    lines.append(f"- Input dataset: `{cfg.input_path}`")
    lines.append(f"- Target column: `{cfg.target_col}`")
    lines.append(f"- Genotype feature prefix: `{cfg.feature_prefix}`")
    lines.append(f"- Location column: `{cfg.location_col}`")
    lines.append(f"- Source column: `{cfg.source_col}`")
    lines.append(f"- Isolation type column: `{cfg.isolation_type_col}`")
    lines.append(f"- SNP cluster column: `{cfg.cluster_col}`")
    lines.append("\nMetadata are used for evaluation and stress-testing, not as predictor features in the genotype model.\n")
    lines.append("## Dataset summary\n")
    for _, r in dataset.iterrows():
        lines.append(f"- {r['metric']}: {fmt(r['value'])}")
    lines.append("\n## Main audit summary\n")
    if summary.empty:
        lines.append("No summary rows produced.")
    else:
        cols = ["audit", "model", "comparison_level", "n_test", "f1", "auroc", "precision", "recall", "notes"]
        present = [c for c in cols if c in summary.columns]
        lines.append(summary[present].to_markdown(index=False))
    lines.append("\n## Warning flags\n")
    lines.append(flags.to_markdown(index=False) if not flags.empty else "No flags produced.")
    lines.append("\n## Interpretation\n")
    lines.append("A large gap between random-split performance and bias-aware split performance suggests that ordinary random evaluation may overstate generalization. Stable SNP-cluster performance suggests genotype features may generalize across the subset with cluster metadata. Poor performance for held-out locations or sources suggests subgroup instability or threshold/calibration issues.\n")
    lines.append("## Limitations\n")
    lines.append("- This is an observational audit of public surveillance data, not a clinical validation study.")
    lines.append("- Metadata fields can be missing, inconsistent, or recorded at different levels of detail.")
    lines.append("- SNP-cluster-aware results apply only to isolates with SNP-cluster metadata.")
    lines.append("- Source buckets are rule-based and should be reviewed for each dataset.")
    lines.append("- The default probability threshold is 0.5; group-specific calibration was not performed.")
    path.write_text("\n".join(lines), encoding="utf-8")


def make_figures(df: pd.DataFrame, cfg: AuditConfig, summary: pd.DataFrame, paths: Dict[str, Path]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    try:
        counts = df[cfg.target_col].value_counts().sort_index()
        plt.figure(figsize=(5, 4))
        plt.bar(["susceptible (0)", "resistant (1)"], [counts.get(0, 0), counts.get(1, 0)])
        plt.ylabel("Number of isolates")
        plt.title("Ciprofloxacin phenotype class balance")
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        plt.savefig(paths["figures"] / "class_balance.png", dpi=200)
        plt.close()
    except Exception:
        pass
    try:
        if cfg.location_col in df.columns:
            top = df[cfg.location_col].value_counts().head(15).sort_values()
            plt.figure(figsize=(7, 5))
            plt.barh(top.index.astype(str), top.values)
            plt.xlabel("Number of isolates")
            plt.title("Top locations by isolate count")
            plt.tight_layout()
            plt.savefig(paths["figures"] / "top_locations.png", dpi=200)
            plt.close()
    except Exception:
        pass
    try:
        if not summary.empty and "f1" in summary.columns:
            s = summary.dropna(subset=["f1"]).copy()
            s["label"] = s["audit"] + "\n" + s["model"].astype(str)
            plt.figure(figsize=(8, 5))
            plt.barh(s["label"], s["f1"])
            plt.xlabel("F1 score")
            plt.title("Random vs bias-aware audit F1")
            plt.tight_layout()
            plt.savefig(paths["figures"] / "audit_f1_summary.png", dpi=200)
            plt.close()
    except Exception:
        pass


def run_audit(cfg: AuditConfig) -> None:
    paths = ensure_dirs(cfg.output_dir)
    df = pd.read_csv(cfg.input_path)
    df = add_audit_columns(df, cfg)
    if cfg.target_col not in df.columns:
        raise ValueError(f"Target column {cfg.target_col!r} not found in input CSV.")
    df = df[df[cfg.target_col].isin([0, 1])].copy()
    df[cfg.target_col] = df[cfg.target_col].astype(int)
    feature_cols = [c for c in df.columns if c.startswith(cfg.feature_prefix)]
    if not feature_cols:
        raise ValueError(f"No feature columns found with prefix {cfg.feature_prefix!r}.")
    for col in [cfg.location_col, cfg.source_col, cfg.isolation_type_col, cfg.cluster_col, "source_bucket", "country_proxy"]:
        if col in df.columns:
            df[col] = normalize_missing(df[col])

    ds = dataset_summary(df, cfg, feature_cols)
    write_csv(ds, paths["tables"] / "dataset_summary.csv")
    miss = missingness_table(df, [cfg.location_col, cfg.source_col, cfg.isolation_type_col, cfg.cluster_col, "country_proxy", "source_bucket"])
    write_csv(miss, paths["tables"] / "metadata_missingness.csv")
    write_csv(representation_table(df, cfg.location_col, cfg.target_col), paths["tables"] / "location_representation.csv")
    write_csv(representation_table(df, "country_proxy", cfg.target_col), paths["tables"] / "country_representation.csv")
    write_csv(representation_table(df, cfg.source_col, cfg.target_col), paths["tables"] / "raw_source_representation.csv")
    write_csv(representation_table(df, "source_bucket", cfg.target_col), paths["tables"] / "source_bucket_representation.csv")
    write_csv(representation_table(df, cfg.isolation_type_col, cfg.target_col), paths["tables"] / "isolation_type_representation.csv")
    write_csv(representation_table(df, cfg.cluster_col, cfg.target_col), paths["tables"] / "snp_cluster_representation.csv")

    baseline, random_preds = random_split_audit(df, cfg, feature_cols)
    write_csv(baseline, paths["tables"] / "baseline_random_split_metrics.csv")
    write_csv(random_preds, paths["tables"] / "random_split_predictions.csv")

    cluster = snp_cluster_audit(df, cfg, feature_cols)
    write_csv(cluster, paths["tables"] / "snp_cluster_split_results.csv")

    holdout_tables = {
        "location_holdout": leave_one_group_out_audit(df, cfg, feature_cols, cfg.location_col),
        "country_holdout": leave_one_group_out_audit(df, cfg, feature_cols, "country_proxy"),
        "source_bucket_holdout": leave_one_group_out_audit(df, cfg, feature_cols, "source_bucket"),
        "isolation_type_holdout": leave_one_group_out_audit(df, cfg, feature_cols, cfg.isolation_type_col),
    }
    write_csv(holdout_tables["location_holdout"], paths["tables"] / "location_holdout_results.csv")
    write_csv(holdout_tables["country_holdout"], paths["tables"] / "country_holdout_results.csv")
    write_csv(holdout_tables["source_bucket_holdout"], paths["tables"] / "source_bucket_holdout_results.csv")
    write_csv(holdout_tables["isolation_type_holdout"], paths["tables"] / "isolation_type_holdout_results.csv")

    subgroup = subgroup_performance_from_predictions(random_preds, [cfg.location_col, "country_proxy", "source_bucket", cfg.isolation_type_col], cfg.min_group_n)
    write_csv(subgroup, paths["tables"] / "random_test_subgroup_performance.csv")

    summary = build_main_summary(baseline, cluster, holdout_tables)
    write_csv(summary, paths["tables"] / "main_audit_summary.csv")
    flags = build_warning_flags(summary, miss, subgroup)
    write_csv(flags, paths["tables"] / "warning_flags.csv")
    make_figures(df, cfg, summary, paths)
    write_report(paths["root"] / "AUDIT_REPORT.md", cfg, ds, summary, flags)

    manifest = {
        "input_path": str(cfg.input_path),
        "output_dir": str(cfg.output_dir),
        "target_col": cfg.target_col,
        "feature_prefix": cfg.feature_prefix,
        "n_rows": int(len(df)),
        "n_features": int(len(feature_cols)),
        "random_state": cfg.random_state,
        "tables_written": sorted([p.name for p in paths["tables"].glob("*.csv")]),
    }
    (paths["root"] / "audit_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Audit complete. Report written to: {paths['root'] / 'AUDIT_REPORT.md'}")


def parse_args(argv: Optional[Sequence[str]] = None) -> AuditConfig:
    parser = argparse.ArgumentParser(description="Run AMR Bias Auditor v1.")
    parser.add_argument("--input", required=True, help="Input ML-ready isolate-level CSV.")
    parser.add_argument("--output", required=True, help="Output directory for audit results.")
    parser.add_argument("--target", required=True, help="Binary target column, e.g. ciprofloxacin_resistant.")
    parser.add_argument("--feature-prefix", default="amr__", help="Prefix for genotype feature columns.")
    parser.add_argument("--location-col", default="Location", help="Location metadata column.")
    parser.add_argument("--source-col", default="Isolation source", help="Isolation source metadata column.")
    parser.add_argument("--isolation-type-col", default="Isolation type", help="Isolation type metadata column.")
    parser.add_argument("--cluster-col", default="snp_cluster", help="SNP cluster metadata column.")
    parser.add_argument("--id-col", default="biosample", help="Isolate identifier column.")
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--min-group-n", type=int, default=50)
    parser.add_argument("--min-holdout-n", type=int, default=100)
    parser.add_argument("--min-holdout-pos", type=int, default=5)
    parser.add_argument("--max-holdout-groups", type=int, default=50)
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
        min_holdout_n=args.min_holdout_n,
        min_holdout_pos=args.min_holdout_pos,
        max_holdout_groups=args.max_holdout_groups,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    cfg = parse_args(argv)
    try:
        run_audit(cfg)
        return 0
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
