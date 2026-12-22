"""
make_mock_data.py — NOT used for the real project results. This only
generates a small synthetic CSV with the same column names as the real
CFPB export, so you can run the whole pipeline once locally and confirm
nothing is broken before waiting on the full download / training run.
Delete data/sample_mock_cfpb.csv once you have the real dataset.
"""

import random
import pandas as pd
import sys, os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

random.seed(config.RANDOM_SEED)

PRODUCTS = [
    "Credit card", "Debt collection", "Mortgage", "Student loan",
    "Checking or savings account",
    "Credit reporting, credit repair services, or other personal consumer reports",
]

LOW_TEMPLATES = [
    "I have a question about a small fee on my {product} statement.",
    "I would like to update my mailing address on file for my {product}.",
    "There was a minor error on my last {product} statement, please correct it.",
    "I did not receive my monthly {product} statement this month.",
]
MED_TEMPLATES = [
    "I noticed an error on my {product} account and my credit score dropped, please investigate.",
    "I have disputed a charge on my {product} multiple times with no response.",
    "My {product} account was closed without clear explanation, this is frustrating.",
    "I was denied a request on my {product} and no one will explain why.",
]
HIGH_TEMPLATES = [
    "This company is threatening legal action and wage garnishment over my {product}, I need help immediately.",
    "I am a victim of fraud on my {product} and unauthorized transactions keep appearing.",
    "The servicer started foreclosure on my {product} without proper notice.",
    "I am being harassed daily by debt collectors about my {product}, this feels like identity theft.",
]

TIMELY = ["Yes", "No"]
DISPUTED = ["Yes", "No"]


def make_row(idx):
    product = random.choice(PRODUCTS)
    tier = random.choices(["low", "med", "high"], weights=[0.55, 0.30, 0.15])[0]
    template = random.choice({"low": LOW_TEMPLATES, "med": MED_TEMPLATES, "high": HIGH_TEMPLATES}[tier])
    narrative = template.format(product=product.split(",")[0])
    # rougher real-world outcomes correlate loosely with tier, for validate_against_outcomes()
    disputed = random.choices(DISPUTED, weights=[0.6, 0.4] if tier == "high" else [0.15, 0.85])[0]
    timely = random.choices(TIMELY, weights=[0.5, 0.5] if tier == "high" else [0.9, 0.1])[0]
    return {
        config.COL_NARRATIVE: narrative,
        config.COL_PRODUCT: product,
        config.COL_DISPUTED: disputed,
        config.COL_TIMELY: timely,
    }


if __name__ == "__main__":
    n = 400
    df = pd.DataFrame([make_row(i) for i in range(n)])
    out_path = os.path.join(os.path.dirname(__file__), "..", "data", "sample_mock_cfpb.csv")
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} synthetic rows to {out_path}")
    print(df[config.COL_PRODUCT].value_counts())
