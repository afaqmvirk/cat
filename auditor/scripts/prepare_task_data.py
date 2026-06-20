#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from auditor.scripts.run_one_task import load_task_config


def parse_amr_genotypes(value: object) -> list[str]:
    if pd.isna(value):
        return []
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none"}:
        return []
    features: list[str] = []
    for item in text.split(","):
        feature = item.strip().split("=", 1)[0].strip()
        if feature:
            features.append(feature)
    return features


def encode_amr_features(df: pd.DataFrame, genotype_col: str, feature_prefix: str) -> tuple[pd.DataFrame, list[str]]:
    parsed = df[genotype_col].apply(parse_amr_genotypes)
    vocabulary = sorted({feature for row in parsed for feature in row})
    feature_matrix = pd.DataFrame(
        {
            f"{feature_prefix}{feature}": parsed.apply(lambda row, feature=feature: int(feature in row))
            for feature in vocabulary
        },
        index=df.index,
    )
    return pd.concat([df.reset_index(drop=True), feature_matrix.reset_index(drop=True)], axis=1), list(feature_matrix.columns)


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [col[1:] if col.startswith("#") else col for col in df.columns]
    return df


def first_non_missing(series: pd.Series) -> object:
    values = series.dropna()
    if values.empty:
        return pd.NA
    return values.iloc[0]


def prepare_task(config_path: Path) -> tuple[Path, Path]:
    data = load_task_config(config_path)
    input_cfg = data["input"]
    column_cfg = data["columns"]
    modeling_cfg = data.get("modeling", {})
    antibiotic = str(data["antibiotic"])
    organism_group = data.get("organism_group")
    target = column_cfg["target"]
    feature_prefix = modeling_cfg.get("feature_prefix", "amr__")

    raw_isolates = ROOT / input_cfg["raw_isolates"]
    raw_asts = ROOT / input_cfg["raw_asts"]
    merged_path = ROOT / input_cfg["merged"]
    ml_ready_path = ROOT / input_cfg["ml_ready"]
    merged_path.parent.mkdir(parents=True, exist_ok=True)
    ml_ready_path.parent.mkdir(parents=True, exist_ok=True)

    ast = clean_column_names(pd.read_csv(raw_asts, sep="\t", low_memory=False))
    isolates = clean_column_names(pd.read_csv(raw_isolates, sep="\t", low_memory=False))

    ast = ast[ast["Antibiotic"].astype("string").str.lower() == antibiotic.lower()].copy()
    if organism_group and "Organism group" in ast.columns:
        ast = ast[ast["Organism group"] == organism_group].copy()
    if organism_group and "Organism group" in isolates.columns:
        isolates = isolates[isolates["Organism group"] == organism_group].copy()

    phenotype = ast["Resistance phenotype"].astype("string").str.lower()
    ast = ast[phenotype.isin(["susceptible", "resistant"])].copy()
    ast[target] = ast["Resistance phenotype"].astype("string").str.lower().map({"susceptible": 0, "resistant": 1}).astype(int)

    label_counts = ast.groupby("BioSample")[target].nunique()
    conflicted = label_counts[label_counts > 1].index
    if len(conflicted):
        ast = ast[~ast["BioSample"].isin(conflicted)].copy()
        print(f"Dropped {len(conflicted)} BioSamples with conflicting binary labels.")

    aggregations: dict[str, str | Any] = {target: "first"}
    for column in ast.columns:
        if column not in {"BioSample", target}:
            aggregations[column] = first_non_missing
    ast = ast.groupby("BioSample", as_index=False).agg(aggregations)

    merged = ast.merge(isolates, on="BioSample", how="left", suffixes=("_ast", "_isolate"))
    merged = harmonize_columns(merged)
    merged.to_csv(merged_path, index=False)

    ml_ready, feature_cols = encode_amr_features(merged, "AMR genotypes", feature_prefix)
    ml_ready.to_csv(ml_ready_path, index=False)

    print(f"Prepared {data['task_name']}: rows={len(ml_ready)}, target={target}, features={len(feature_cols)}")
    print(f"Wrote {merged_path}")
    print(f"Wrote {ml_ready_path}")
    return merged_path, ml_ready_path


def harmonize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    rename_map = {
        "Organism group_ast": "organism_group_ast",
        "Scientific name_ast": "scientific_name",
        "Create date_ast": "Create date_ast",
        "Organism group_isolate": "organism_group",
        "SNP cluster": "snp_cluster",
    }
    df = df.rename(columns={old: new for old, new in rename_map.items() if old in df.columns})

    for column in ["Location", "Isolation source", "Isolation type"]:
        ast_col = f"{column}_ast"
        isolate_col = f"{column}_isolate"
        if ast_col in df.columns and isolate_col in df.columns:
            df[column] = df[ast_col].combine_first(df[isolate_col])
        elif ast_col in df.columns:
            df[column] = df[ast_col]
        elif isolate_col in df.columns:
            df[column] = df[isolate_col]

    if "AMR genotypes_isolate" in df.columns and "AMR genotypes" not in df.columns:
        df = df.rename(columns={"AMR genotypes_isolate": "AMR genotypes"})
    if "AMR genotypes" not in df.columns:
        raise ValueError("No AMR genotypes column found after merging.")

    if "BioSample" in df.columns:
        df = df.rename(columns={"BioSample": "biosample"})
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare merged and ML-ready CSV files for one task config.")
    parser.add_argument("--config", required=True, help="Path to task YAML config.")
    args = parser.parse_args()
    config_path = (ROOT / args.config).resolve() if not Path(args.config).is_absolute() else Path(args.config)
    prepare_task(config_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
