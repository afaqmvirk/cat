from sklearn.ensemble import RandomForestClassifier


def build_random_forest(random_seed: int = 42) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=random_seed,
        n_jobs=-1,
        min_samples_leaf=2,
    )
