"""Extra checks on the saved model. Does not retrain it.

Run from the project root:
    python -m src.extra_checks
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src import config
from src.predict import load_model, predict_frame

N_BOOT = 1000


def auc(y_true, y_score) -> float:
    return float(roc_auc_score(y_true, y_score))


def bootstrap_auc(y_true, y_score, n_boot: int = N_BOOT) -> tuple[float, float]:
    """95% percentile interval for the AUC, resampling rows with replacement."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    rng = np.random.default_rng(config.RANDOM_STATE)
    n = len(y_true)
    scores = np.empty(n_boot)
    for i in range(n_boot):
        take = rng.integers(0, n, n)
        scores[i] = roc_auc_score(y_true[take], y_score[take])
    low, high = np.quantile(scores, [0.025, 0.975])
    return float(low), float(high)


def main() -> None:
    train = pd.read_csv(config.TRAIN_FILE)
    test = pd.read_csv(config.TEST_FILE)
    bundle = load_model()

    exposure_model = LogisticRegression(random_state=config.RANDOM_STATE)
    exposure_model.fit(train[[config.EXPOSURE_COL]], train[config.TARGET])
    exposure_score = exposure_model.predict_proba(test[[config.EXPOSURE_COL]])[:, 1]
    exposure_auc = auc(test[config.TARGET], exposure_score)

    full_score = predict_frame(bundle["model_type"], bundle["model"], test)
    full_auc = auc(test[config.TARGET], full_score)

    full_year = test[config.EXPOSURE_COL] >= 1
    full_year_auc = auc(test.loc[full_year, config.TARGET], full_score[full_year.to_numpy()])

    seen = set(train[config.POLICY_ID_COL])
    new_customer = ~test[config.POLICY_ID_COL].isin(seen)
    new_auc = auc(test.loc[new_customer, config.TARGET], full_score[new_customer.to_numpy()])

    low, high = bootstrap_auc(test.loc[full_year, config.TARGET], full_score[full_year.to_numpy()])

    print(f"Exposure-only AUC:     {exposure_auc:.3f}")
    print(f"Full model AUC:        {full_auc:.3f}")
    print(f"AUC on full-year policies: {full_year_auc:.3f}")
    print(f"AUC on new customers:  {new_auc:.3f}")
    print(f"95% bootstrap interval for the full-year AUC: {low:.3f} to {high:.3f}")
    print(f"Full-year policies: {int(full_year.sum()):,} of {len(test):,}")
    print(f"New customers: {int(new_customer.sum()):,} of {len(test):,}")


if __name__ == "__main__":
    main()
