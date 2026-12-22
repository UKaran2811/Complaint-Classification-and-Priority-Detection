"""
Central configuration for the Automatic Complaint Classification and
Priority Detection System.

IMPORTANT: The Kaggle "Consumer Complaints Dataset for NLP" is a cleaned
export of the CFPB Consumer Complaint Database. Column names can vary
slightly between export versions. After you download the real CSV,
open it and confirm these names match — adjust below if not.
"""

# ---------------------------------------------------------------------------
# Column names in the raw CSV (CFPB standard export names — verify against
# your actual downloaded file and edit if different)
# ---------------------------------------------------------------------------
COL_NARRATIVE = "Consumer complaint narrative"   # free text — the model's INPUT
COL_PRODUCT = "Product"                          # classification TARGET #1
COL_SUBPRODUCT = "Sub-product"                   # optional, used only for the risk table
COL_ISSUE = "Issue"                              # optional, used only for the risk table
COL_SUBISSUE = "Sub-issue"                        # optional
COL_TIMELY = "Timely response?"                  # NOT a model feature — validation only
COL_DISPUTED = "Consumer disputed?"              # NOT a model feature — validation only
COL_COMPANY_RESPONSE = "Company response to consumer"  # validation only

# ---------------------------------------------------------------------------
# Priority label taxonomy
# ---------------------------------------------------------------------------
PRIORITY_CLASSES = ["Low", "Medium", "High"]

# Score thresholds that turn the continuous heuristic score into 3 classes.
# Tune these once you see the real score distribution (see priority_labeling.py
# -> inspect_score_distribution()).
PRIORITY_THRESHOLDS = {
    "medium": 2.0,   # score >= this -> at least Medium
    "high": 4.0,     # score >= this -> High
}

# ---------------------------------------------------------------------------
# Urgency lexicon for the text-based part of the priority score.
# Each term adds its weight once per complaint if it appears (case-insensitive,
# whole-word match). Keep this list documented in the paper's methodology
# section as a designed, not learned, component.
# ---------------------------------------------------------------------------
URGENCY_LEXICON = {
    # severe / time-critical (weight 2)
    "fraud": 2, "identity theft": 2, "lawsuit": 2, "sue": 2, "sued": 2,
    "foreclosure": 2, "eviction": 2, "garnish": 2, "garnishment": 2,
    "repossess": 2, "repossession": 2, "harass": 2, "harassment": 2,
    "threaten": 2, "threatened": 2, "unauthorized": 2, "stolen": 2,
    "legal action": 2, "shut off": 2, "disconnect": 2, "evict": 2,
    # moderate urgency (weight 1)
    "immediately": 1, "urgent": 1, "asap": 1, "emergency": 1,
    "deadline": 1, "overdue": 1, "late fee": 1, "credit score": 1,
    "denied": 1, "frozen": 1, "closed my account": 1, "error": 1,
    "mistake": 1, "wrong": 1, "dispute": 1,
}

# ---------------------------------------------------------------------------
# Product/Issue risk tier — a small, hand-crafted table reflecting that some
# complaint categories are inherently higher-stakes than others regardless of
# wording. This is a documented modelling assumption, not derived from data
# leakage (it only uses Product/Issue, which are known at intake time).
# Products not listed default to weight 1 (neutral).
# ---------------------------------------------------------------------------
PRODUCT_RISK_WEIGHT = {
    "Mortgage": 2,
    "Debt collection": 2,
    "Payday loan, title loan, or personal loan": 2,
    "Student loan": 1.5,
    "Credit reporting, credit repair services, or other personal consumer reports": 1.5,
    "Vehicle loan or lease": 1.5,
    "Credit card": 1,
    "Checking or savings account": 1,
    "Money transfer, virtual currency, or money service": 1,
}

# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
TEST_SIZE = 0.2
MAX_TFIDF_FEATURES = 30000
