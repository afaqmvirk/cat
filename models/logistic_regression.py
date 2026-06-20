from sklearn.linear_model import LogisticRegression


def build_logistic_regression(random_seed: int = 42) -> LogisticRegression:
    return LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        solver="liblinear",
        random_state=random_seed,
    )
