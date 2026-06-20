"""
Train a baseline AMR prediction model for E. coli/Shigella ciprofloxacin resistance.

Input:
    ecoli_ciprofloxacin_merged.csv

Expected important columns:
    - biosample
    - scientific_name
    - Location
    - Isolation source
    - Isolation type
    - snp_cluster
    - amr_genotypes
    - resistance_phenotype
    - ciprofloxacin_resistant

Outputs:
    - ecoli_ciprofloxacin_ml_ready.csv
    - ecoli_ciprofloxacin_baseline_metrics.csv
    - ecoli_ciprofloxacin_logistic_coefficients.csv
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)


DATA_DIR = Path("")
INPUT_FILE = DATA_DIR / "ecoli_ciprofloxacin_merged.csv"
ML_READY_FILE = DATA_DIR / "ecoli_ciprofloxacin_ml_ready.csv"
METRICS_FILE = DATA_DIR / "ecoli_ciprofloxacin_baseline_metrics.csv"
COEFFICIENTS_FILE = DATA_DIR / "ecoli_ciprofloxacin_logistic_coefficients.csv"


def parse_amr_genotypes(value: object) -> list[str]:
    """
    Convert an AMR genotype string into a list of AMR feature names.

    Example input:
        "aadA1=COMPLETE,acrF=COMPLETE,blaTEM-1=COMPLETE,gyrA_S83L=POINT"

    Example output:
        ["aadA1", "acrF", "blaTEM-1", "gyrA_S83L"]
    """
    if pd.isna(value):
        return []

    text = str(value).strip()
    if not text or text.lower() in {"nan", "none"}:
        return []

    features: list[str] = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue

        # NCBI values look like "feature=COMPLETE" or "feature=POINT".
        # The model only needs feature presence/absence, so keep the feature name.
        feature_name = item.split("=", 1)[0].strip()
        if feature_name:
            features.append(feature_name)

    return features


def encode_amr_features(df: pd.DataFrame, genotype_col: str = "amr_genotypes") -> tuple[pd.DataFrame, list[str]]:
    """
    Turn the AMR genotype column into binary 0/1 columns.

    Returns:
        ml_df: original dataframe plus binary AMR columns
        amr_feature_cols: names of the created binary columns
    """
    parsed = df[genotype_col].apply(parse_amr_genotypes)

    # Vocabulary of all observed AMR genes/mutations.
    vocabulary = sorted({feature for row in parsed for feature in row})

    # Create one binary column per AMR gene/mutation.
    feature_matrix = pd.DataFrame(
        {
            f"amr__{feature}": parsed.apply(lambda row, feature=feature: int(feature in row))
            for feature in vocabulary
        },
        index=df.index,
    )

    ml_df = pd.concat([df.reset_index(drop=True), feature_matrix.reset_index(drop=True)], axis=1)
    amr_feature_cols = list(feature_matrix.columns)
    return ml_df, amr_feature_cols


def evaluate_model(name: str, model, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float | str]:
    """Calculate standard binary-classification metrics."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    return {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "auroc": roc_auc_score(y_test, y_prob),
    }


def main() -> None:
    # ----------------------------------------------------------------------
    # 1. Load merged isolate + AST table
    # ----------------------------------------------------------------------
    df = pd.read_csv(INPUT_FILE)

    # Keep only resistant/susceptible rows with a valid binary label.
    df = df[df["ciprofloxacin_resistant"].isin([0, 1])].copy()

    print("Loaded data")
    print("Rows:", len(df))
    print("Label counts:")
    print(df["ciprofloxacin_resistant"].value_counts())

    # ----------------------------------------------------------------------
    # 2. Encode AMR genotypes into binary features
    # ----------------------------------------------------------------------
    ml_df, amr_feature_cols = encode_amr_features(df, genotype_col="amr_genotypes")

    print("\nEncoded AMR features")
    print("Number of AMR features:", len(amr_feature_cols))

    # Save the ML-ready table for later notebooks/auditing.
    ml_df.to_csv(ML_READY_FILE, index=False)
    print("Saved:", ML_READY_FILE)

    # ----------------------------------------------------------------------
    # 3. Define X and y
    # ----------------------------------------------------------------------
    X = ml_df[amr_feature_cols]
    y = ml_df["ciprofloxacin_resistant"]

    # Stratify keeps the resistant/susceptible ratio similar in train and test.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    print("\nTrain/test split")
    print("Train rows:", len(X_train))
    print("Test rows:", len(X_test))

    # ----------------------------------------------------------------------
    # 4. Train model 1: logistic regression
    # ----------------------------------------------------------------------
    # Logistic regression is the interpretable baseline.
    # class_weight="balanced" helps because susceptible isolates are more common.
    log_reg = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        solver="liblinear",
    )
    log_reg.fit(X_train, y_train)

    # ----------------------------------------------------------------------
    # 5. Train model 2: random forest
    # ----------------------------------------------------------------------
    # Random forest is a nonlinear comparison model.
    rf = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)

    # ----------------------------------------------------------------------
    # 6. Evaluate models
    # ----------------------------------------------------------------------
    metrics = [
        evaluate_model("Logistic regression", log_reg, X_test, y_test),
        evaluate_model("Random forest", rf, X_test, y_test),
    ]

    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(METRICS_FILE, index=False)

    print("\nBaseline metrics")
    print(metrics_df)
    print("Saved:", METRICS_FILE)

    print("\nLogistic regression confusion matrix")
    print(confusion_matrix(y_test, log_reg.predict(X_test)))

    print("\nLogistic regression classification report")
    print(classification_report(y_test, log_reg.predict(X_test)))

    # ----------------------------------------------------------------------
    # 7. Save logistic regression feature coefficients
    # ----------------------------------------------------------------------
    coefficients = pd.DataFrame(
        {
            "feature": amr_feature_cols,
            "logistic_regression_coefficient": log_reg.coef_[0],
        }
    ).sort_values("logistic_regression_coefficient", ascending=False)

    coefficients.to_csv(COEFFICIENTS_FILE, index=False)
    print("\nTop positive logistic regression coefficients")
    print(coefficients.head(20))
    print("Saved:", COEFFICIENTS_FILE)


if __name__ == "__main__":
    main()
