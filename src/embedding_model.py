"""
embedding_model.py — Improved approach #1: semantic sentence embeddings
+ SVM, per output head. No GPU required, trains fast even on the full
162K-row dataset once embeddings are computed.

NOTE ON PREPROCESSING: unlike the TF-IDF baseline, sentence-transformer
encoders are trained on natural sentences, so we deliberately do NOT
lemmatize / strip stopwords here — only light cleaning (see
preprocessing.clean_text). Document this preprocessing difference
explicitly in your report; it's a real modelling decision, not an
inconsistency.

Requires internet on first run to download the pretrained encoder
(~80MB, 'all-MiniLM-L6-v2') from Hugging Face — run this on your laptop
or Colab, not in a network-restricted sandbox.

Run: python3 src/embedding_model.py --data data/sample_mock_cfpb.csv
"""

import argparse
import sys
import os
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from preprocessing import clean_text
from priority_labeling import add_priority_labels


def load_and_prepare(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.dropna(subset=[config.COL_NARRATIVE, config.COL_PRODUCT])
    df = add_priority_labels(df)
    df["light_clean_text"] = df[config.COL_NARRATIVE].apply(clean_text)
    df = df[df["light_clean_text"].str.len() > 0]
    return df


def compute_embeddings(texts, model_name="all-MiniLM-L6-v2", batch_size=64):
    from sentence_transformers import SentenceTransformer  # imported here so
    # the rest of the script still runs / is readable without the package
    # installed in environments that only inspect the code.
    model = SentenceTransformer(model_name)
    return model.encode(list(texts), batch_size=batch_size, show_progress_bar=True)


def train_and_eval_head(X_train, X_test, y_train, y_test, label_name):
    clf = SVC(kernel="linear", C=1.0)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    f1_macro = f1_score(y_test, preds, average="macro")
    print(f"\n=== {label_name} — embeddings + SVM ===")
    print(f"Accuracy: {acc:.3f} | Macro-F1: {f1_macro:.3f}")
    print(classification_report(y_test, preds, zero_division=0))
    return clf, {"accuracy": acc, "macro_f1": f1_macro}


def main(data_path: str):
    df = load_and_prepare(data_path)
    print(f"{len(df)} usable rows. Computing sentence embeddings "
          f"(needs internet on first run) ...")
    embeddings = compute_embeddings(df["light_clean_text"])

    results = {}
    for target_col, label_name in [
        (config.COL_PRODUCT, "Complaint Category"),
        ("priority_label", "Priority Level"),
    ]:
        X_train, X_test, y_train, y_test = train_test_split(
            embeddings, df[target_col], test_size=config.TEST_SIZE,
            random_state=config.RANDOM_SEED, stratify=df[target_col],
        )
        _, metrics = train_and_eval_head(X_train, X_test, y_train, y_test, label_name)
        results[label_name] = metrics

    print("\n=== Summary ===")
    for k, v in results.items():
        print(f"{k}: accuracy={v['accuracy']:.3f}, macro_f1={v['macro_f1']:.3f}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/sample_mock_cfpb.csv")
    args = parser.parse_args()
    main(args.data)
