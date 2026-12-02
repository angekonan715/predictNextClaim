"""Reset the risk-tier cutoffs from 2022–2023 without retraining.

Run from the project root:
    python -m src.update_tiers

Scores every training row at a full year of cover, takes the 1/3 and 2/3
quantiles, and writes them to src/config.py and to the saved model bundle.
The model itself is not changed.
"""
import re

import joblib
import pandas as pd

from src import config
from src.evaluate import assign_risk_tier
from src.predict import load_model, predict_claim_probability
from src.train import _tier_cutoffs


def write_config(cutoffs: dict) -> None:
    path = config.ROOT / "src" / "config.py"
    text = path.read_text(encoding="utf-8")
    text = text.replace(
        "Full-year LightGBM probabilities on the 2024 test, split into thirds.",
        "Full-year LightGBM probabilities on 2022–2023, split into thirds.",
    )
    text = re.sub(
        r'RISK_TIER_CUTOFFS = \{[^}]+\}',
        'RISK_TIER_CUTOFFS = {"Low": %.3f, "Medium": %.3f}'
        % (cutoffs["Low"], cutoffs["Medium"]),
        text,
        count=1,
    )
    path.write_text(text, encoding="utf-8")


def main() -> None:
    bundle = load_model()
    old = bundle.get("tier_cutoffs", config.RISK_TIER_CUTOFFS)
    train = pd.read_csv(config.TRAIN_FILE)
    new = _tier_cutoffs(bundle["model_type"], bundle["model"], train)

    print(f"Old cutoffs: Low {old['Low']:.6f}, Medium {old['Medium']:.6f}")
    print(f"New cutoffs: Low {new['Low']:.6f}, Medium {new['Medium']:.6f}")

    bundle["tier_cutoffs"] = new
    joblib.dump(bundle, config.MODEL_FILE)
    write_config(new)

    sample = pd.DataFrame([{
        "driver_age": 47,
        "vehicle_age": 24,
        "age_driving_licence": 20,
        "vehicle_value": 25000,
        "power_to_weight_ratio": 12.0,
        "bonus_score": "G",
        "policy_type": "CC",
        "business_type": "NB",
        "payment_frequency": "A",
        "fuel_type": "D",
        "vehicle_brand": "RENAULT",
        "circulation_area": "U",
    }])
    prob = float(predict_claim_probability(bundle, sample)[0])
    tier = assign_risk_tier([prob], new)[0]
    print(f"Sample driver: {prob:.1%} {tier}")


if __name__ == "__main__":
    main()
