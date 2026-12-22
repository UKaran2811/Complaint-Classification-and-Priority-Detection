"""
priority_labeling.py

The CFPB dataset has no ground-truth "priority" column, so this module
CONSTRUCTS one via a documented, rule-based weak-supervision scheme —
this is the paper's methodological contribution for Task 2.

Design principle (important — explain this in your report):
  The priority label is built ONLY from information available at the
  moment a complaint is filed: the narrative text and the Product/Issue
  category. Post-hoc outcome fields (Timely response?, Consumer disputed?,
  Company response) are intentionally EXCLUDED from the score itself,
  because a real intake system would not have them yet. Those fields are
  used later only to *validate* that the heuristic labels behave
  sensibly (see validate_against_outcomes()) — not to build them.
"""

import re
import sys
import os
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def _lexicon_score(text: str) -> float:
    """Sum of matched urgency-term weights in one complaint narrative."""
    if not isinstance(text, str) or not text.strip():
        return 0.0
    text_lower = text.lower()
    score = 0.0
    for term, weight in config.URGENCY_LEXICON.items():
        # whole-phrase match, case-insensitive
        pattern = r"\b" + re.escape(term) + r"\b"
        if re.search(pattern, text_lower):
            score += weight
    return score


def _product_risk(product: str) -> float:
    return config.PRODUCT_RISK_WEIGHT.get(product, 1.0)


def compute_priority_score(row: pd.Series) -> float:
    """Combined heuristic score for one row. Higher = more urgent."""
    text_score = _lexicon_score(row.get(config.COL_NARRATIVE, ""))
    risk_mult = _product_risk(row.get(config.COL_PRODUCT, ""))
    return text_score * risk_mult


def score_to_class(score: float) -> str:
    if score >= config.PRIORITY_THRESHOLDS["high"]:
        return "High"
    if score >= config.PRIORITY_THRESHOLDS["medium"]:
        return "Medium"
    return "Low"


def add_priority_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Adds 'priority_score' and 'priority_label' columns to df (copy)."""
    df = df.copy()
    df["priority_score"] = df.apply(compute_priority_score, axis=1)
    df["priority_label"] = df["priority_score"].apply(score_to_class)
    return df


def inspect_score_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run this on your real data BEFORE finalizing thresholds in config.py.
    A good split usually looks roughly like 60/30/10 (Low/Medium/High) for
    complaint data — heavily uneven splits mean thresholds need adjusting.
    """
    return df["priority_label"].value_counts(normalize=True).rename("proportion")


def validate_against_outcomes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Post-hoc sanity check ONLY (never used to train the model): do our
    heuristic 'High' priority complaints actually correlate with rougher
    real-world outcomes (disputes, untimely responses)? Include this table
    in your report's methodology section as evidence the heuristic isn't
    arbitrary.
    """
    cols = [c for c in [config.COL_DISPUTED, config.COL_TIMELY] if c in df.columns]
    if not cols:
        return pd.DataFrame()
    return df.groupby("priority_label")[cols].apply(
        lambda g: (g == "Yes").mean() if config.COL_DISPUTED in g else g
    )


if __name__ == "__main__":
    # quick smoke test with a couple of hand-written examples
    demo = pd.DataFrame([
        {config.COL_NARRATIVE: "I was overcharged a small late fee, please review.",
         config.COL_PRODUCT: "Credit card"},
        {config.COL_NARRATIVE: "This company is threatening to sue me and garnish my wages over an unauthorized debt.",
         config.COL_PRODUCT: "Debt collection"},
        {config.COL_NARRATIVE: "My mortgage servicer started foreclosure proceedings without notice, I need this fixed immediately.",
         config.COL_PRODUCT: "Mortgage"},
    ])
    result = add_priority_labels(demo)
    print(result[[config.COL_PRODUCT, "priority_score", "priority_label"]])
