"""
error_analysis.py — Requirement: "perform error analysis and discuss
limitations." Use this after running any of the three models to pull out
concrete misclassified examples to discuss in the report, rather than
just reporting accuracy numbers.
"""

import pandas as pd


def misclassified_examples(texts, y_true, y_pred, n=15):
    df = pd.DataFrame({"text": texts, "true": y_true, "pred": y_pred})
    wrong = df[df["true"] != df["pred"]]
    return wrong.sample(min(n, len(wrong)), random_state=42) if len(wrong) else wrong


def confusion_pairs(y_true, y_pred, top_n=5):
    """Which (true -> predicted) pairs happen most often — tells you which
    classes the model actually confuses, useful for discussing WHY (e.g.
    'Medium' vs 'High' priority boundary is inherently fuzzy)."""
    df = pd.DataFrame({"true": y_true, "pred": y_pred})
    wrong = df[df["true"] != df["pred"]]
    pair_counts = wrong.groupby(["true", "pred"]).size().sort_values(ascending=False)
    return pair_counts.head(top_n)


def class_imbalance_report(y_true) -> pd.Series:
    s = pd.Series(y_true)
    return s.value_counts(normalize=True).rename("share_of_data")


if __name__ == "__main__":
    # tiny smoke test
    texts = ["a", "b", "c", "d", "e"]
    y_true = ["Low", "High", "Medium", "Low", "High"]
    y_pred = ["Low", "Medium", "Medium", "High", "High"]
    print(misclassified_examples(texts, y_true, y_pred))
    print(confusion_pairs(y_true, y_pred))
