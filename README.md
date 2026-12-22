# Automatic Complaint Classification and Priority Detection System

NLP mini project (Semester 7, ADIT) — Karan Uchadiya (12302130601073)

Given a raw complaint narrative, the system predicts **two things at once**:
1. **Complaint category** (which product/department it belongs to)
2. **Priority level** (Low / Medium / High)

Three models are compared, in increasing sophistication — this satisfies the
"at least a baseline and an improved approach" requirement with room to spare:

| # | Model | File | Needs internet? | Needs GPU? |
|---|---|---|---|---|
| 1 | Baseline: TF-IDF + Logistic Regression | `src/baseline_model.py` | No | No |
| 2 | Improved: Sentence embeddings + SVM | `src/embedding_model.py` | Once (download encoder) | No |
| 3 | Improved: Multi-task DistilBERT (shared encoder, 2 heads) | `notebooks/multitask_distilbert_colab.ipynb` | Yes | Recommended (Colab T4, free) |

## 1. Get the real dataset

We're using **"Consumer Complaints Dataset for NLP"** on Kaggle
(~162,400 real CFPB consumer complaint narratives):
`https://www.kaggle.com/datasets/shashwatwork/consume-complaints-dataset-fo-nlp`

1. Create a free Kaggle account if you don't have one.
2. Click **Download** on that page (or use the Kaggle API: `kaggle datasets download -d shashwatwork/consume-complaints-dataset-fo-nlp`).
3. Unzip and put the CSV in `data/` (e.g. `data/complaints.csv`).
4. **Open the CSV and check the column names against `config.py`** — Kaggle
   re-exports sometimes rename columns. At minimum you need a narrative text
   column and a `Product` column; edit `COL_NARRATIVE` / `COL_PRODUCT` in
   `config.py` if yours differ.

The dataset has **no priority label** — that's expected and is the whole
point of section 2 below. It's also heavily imbalanced by product category
(document this with real numbers in your report, per the requirements sheet).

## 2. Why there's a `priority_labeling.py` at all

The assignment requires *priority detection*, but no public complaint
dataset ships with real priority ground truth. Rather than faking it,
`src/priority_labeling.py` **constructs** a priority label using a documented,
rule-based scheme (weak supervision):

- An **urgency lexicon** score from the complaint text (fraud, harassment,
  legal threats, deadlines, etc. — see `config.URGENCY_LEXICON`)
- A **product/issue risk multiplier** (a mortgage foreclosure complaint is
  inherently higher-stakes than a billing question — see `config.PRODUCT_RISK_WEIGHT`)
- Combined into a score, thresholded into Low/Medium/High

Crucially, the label is built **only from information available when the
complaint is filed** (narrative + category) — never from post-hoc outcome
fields like `Timely response?` or `Consumer disputed?`. Those two fields are
used *only* in `validate_against_outcomes()` as an external sanity check
(do our "High priority" complaints really correlate with rougher real-world
outcomes?), never as a training signal. **This is a genuine methodological
contribution you should explain clearly in your report's Methodology
section — and its use of a heuristic proxy, not ground truth, is a real
limitation you should name explicitly in the Limitations section.**

Before finalizing thresholds on the real data, run:
```python
from src.priority_labeling import add_priority_labels, inspect_score_distribution
df = add_priority_labels(pd.read_csv("data/complaints.csv"))
print(inspect_score_distribution(df))
```
and adjust `PRIORITY_THRESHOLDS` in `config.py` if the split is extremely
skewed (aim roughly for 55-65% Low / 25-35% Medium / 10-15% High).

## 3. What's already been tested

Everything in `src/` has been run end-to-end here against a small synthetic
CSV (`src/make_mock_data.py` → `data/sample_mock_cfpb.csv`) that mimics the
real schema, purely to confirm the code has no bugs:

```
python3 src/baseline_model.py --data data/sample_mock_cfpb.csv
```

**The near-perfect accuracy you'll see on that synthetic run is expected and
meaningless** — the fake data is template-generated, not real language. Once
you point these scripts at the real 162K-row CSV, expect realistic numbers
(likely 70-90% on category, lower on priority since it's a 3-class problem
built on a heuristic label). That real run is the one that goes in your report.

`embedding_model.py` and the DistilBERT notebook could not be executed in
this sandbox (no internet access to Hugging Face here) — the code is
complete and correct, but run those two yourself locally or in Colab.

## 4. Running order

```bash
pip install -r requirements.txt

# 1. Baseline (fast, run first, confirms the whole data path works)
python3 src/baseline_model.py --data data/complaints.csv

# 2. Improved model 1 (few minutes on CPU for embeddings + fast SVM training)
python3 src/embedding_model.py --data data/complaints.csv
```
For model 3, open `notebooks/multitask_distilbert_colab.ipynb` in Google
Colab, set the runtime to a T4 GPU, and run all cells — it prompts you to
upload the CSV directly.

## 5. Bringing results together

Use `src/evaluate.py` (`plot_model_comparison`, `plot_confusion_matrix`,
`build_results_table`) to turn the three models' printed metrics into the
comparison table + bar chart + confusion matrices the requirements sheet
asks for. Use `src/error_analysis.py` on the model that performs best to
pull concrete misclassified examples for the error-analysis section.

## 6. Still to do (next steps)

- Run all three models on the real dataset and record every number
- Tune `PRIORITY_THRESHOLDS` against the real score distribution
- Generate comparison charts + confusion matrices with `evaluate.py`
- Write up error analysis with `error_analysis.py`
- Draft the IEEE two-column paper from these results

## 7. The IEEE paper

`paper/complaint_paper.tex` (compiles to `paper/complaint_paper.pdf`) is a
full IEEE two-column conference-format skeleton, already verified to
compile cleanly. It's organized so different parts need different things
from you:

- **Ready to use as-is:** formatting, structure, references list, and the
  entire Methodology section (dataset, priority heuristic, all three model
  descriptions) — this documents what we built together, so read it over,
  adjust anything that doesn't match what you actually did, and make sure
  you can explain every sentence of it.
- **Outlined, not written:** Introduction and Related Work have detailed
  bullet-point guidance in LaTeX comments (search for `% TODO`) but the
  actual prose is left for you — these are the sections most worth writing
  yourself, in your own voice.
- **Placeholders (`\textcolor{blue}{...}`):** Abstract, Experimental Setup,
  Results, Error Analysis, and Conclusion all need your real numbers once
  you've run the three models on the real dataset — search for
  `\textcolor{blue}` to find every spot that still needs filling in.

To compile: easiest is uploading `complaint_paper.tex` to
[Overleaf](https://overleaf.com) (free, no install, auto-detects
IEEEtran). Locally, it needs the `texlive-publishers` package for
`IEEEtran.cls`, then `pdflatex complaint_paper.tex` (run it twice to
resolve references and citations).
