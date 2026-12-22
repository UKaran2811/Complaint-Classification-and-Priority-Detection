"""
baseline_model.py — Task requirement: "at least a baseline and an improved
approach." This is the baseline: TF-IDF features -> two separate classifier
heads, one per output (complaint category, priority level).

Run: python3 src/baseline_model.py --data data/sample_mock_cfpb.csv
"""

import argparse
import sys
import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from preprocessing import preprocess_series
from priority_labeling import add_priority_labels, inspect_score_distribution


def load_and_prepare(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.dropna(subset=[config.COL_NARRATIVE, config.COL_PRODUCT])
    df = add_priority_labels(df)
    df["clean_text"] = preprocess_series(df[config.COL_NARRATIVE])
    df = df[df["clean_text"].str.len() > 0]
    return df


def train_and_eval_head(X_train, X_test, y_train, y_test, label_name, model_type="logreg"):
    clf = LogisticRegression(max_iter=1000) if model_type == "logreg" else MultinomialNB()
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    f1_macro = f1_score(y_test, preds, average="macro")
    print(f"\n=== {label_name} — {model_type} ===")
    print(f"Accuracy: {acc:.3f} | Macro-F1: {f1_macro:.3f}")
    print(classification_report(y_test, preds, zero_division=0))
    return clf, {"accuracy": acc, "macro_f1": f1_macro}


def main(data_path: str, model_type: str):
    print(f"Loading {data_path} ...")
    df = load_and_prepare(data_path)
    print(f"{len(df)} usable rows after cleaning.")
    print("\nPriority label distribution (tune config.PRIORITY_THRESHOLDS if very skewed):")
    print(inspect_score_distribution(df))

    vectorizer = TfidfVectorizer(max_features=config.MAX_TFIDF_FEATURES, ngram_range=(1, 2))
    X = vectorizer.fit_transform(df["clean_text"])

    results = {}
    for target_col, label_name in [
        (config.COL_PRODUCT, "Complaint Category"),
        ("priority_label", "Priority Level"),
    ]:
        X_train, X_test, y_train, y_test = train_test_split(
            X, df[target_col], test_size=config.TEST_SIZE,
            random_state=config.RANDOM_SEED, stratify=df[target_col],
        )
        _, metrics = train_and_eval_head(X_train, X_test, y_train, y_test, label_name, model_type)
        results[label_name] = metrics

    print("\n=== Summary (record this row in your results table) ===")
    for k, v in results.items():
        print(f"{k}: accuracy={v['accuracy']:.3f}, macro_f1={v['macro_f1']:.3f}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/sample_mock_cfpb.csv")
    parser.add_argument("--model", default="logreg", choices=["logreg", "nb"])
    args = parser.parse_args()
    main(args.data, args.model)
