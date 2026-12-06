# Tata Play Retention Analytics

An offline, reproducible Python pipeline for synthetic Tata Play subscriber data. It cleans source files into SQLite, trains a churn model, segments subscribers, prioritizes expected revenue at risk, and evaluates ticket and policy-support workflows using the local deterministic mock in `mock_llm.py`. No hosted LLM, API key, or network access is required.

All generated subscribers, transactions, tickets, and policy documents are fictional.

## Requirements

- Python 3.10 or later
- Dependencies pinned in `requirements.txt`

## Reproduce the pipeline

Run these commands from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python generate_data.py
python -m src.part_a
python -m src.part_b
python -m src.part_c
python -m src.part_d
```

The data generator has a fixed random seed. Each pipeline stage uses fixed model and split seeds, and the mock LLM is deterministic. Run the stages in order; Part D needs the priority output from Part C.

## Repository layout

```text
generate_data.py               Creates synthetic raw CSVs and policy documents
mock_llm.py                    Provided offline mock; left unmodified
src/
  part_a.py                     Data cleaning, SQLite ingestion, SQL runner
  part_b.py                     Recharge features and churn model
  part_c.py                     Behavioral clustering and retention priority
  part_d.py                     Ticket NLP, policy retrieval evaluation, briefs
sql/queries.sql                 Part A analytical queries
data/raw/                       Generated input CSVs (git-ignored)
data/clean/                     Cleaned CSVs (git-ignored)
data/policies/                  Generated policy text (git-ignored)
data/tataplay.db                SQLite database (git-ignored)
outputs/                        Model, scores, segments, and copilot outputs (git-ignored)
```

The starter mock in this checkout is named `mock_llm.py` and exposes a `post`-compatible interface; Part D uses that interface directly. It is not renamed or modified.

## Pipeline outputs

### Part A — clean data and SQL

Creates `data/clean/subscribers.csv`, `recharges.csv`, and `plans.csv`, then loads matching tables into `data/tataplay.db` and prints results for `sql/queries.sql`. Cleaning removes duplicate source IDs, normalizes city/payment/auto-renew values, handles invalid ages, parses recharge amounts and dates, and excludes recharge records without a matching subscriber.

Recharge rows are associated with each subscriber's plan at the generated snapshot because the synthetic recharge source does not contain historical plan IDs. The SQL revenue-by-plan result is therefore grouped by current plan, not historical plan-at-transaction-time.

### Part B — churn model

Trains a seeded Random Forest using tenure, successful-recharge count and spend, average successful recharge, and recency. The churn label and post-snapshot recharge value are not model features.

- `outputs/churn_model.joblib`
- `outputs/test_scores.csv`
- `outputs/churn_metrics.csv` (ROC-AUC, F1, precision, and recall)

### Part C — segmentation and prioritization

Creates four K-Means behavioral clusters from tenure, log-transformed successful-recharge spend, and recency. Cluster business labels are assigned from each cluster's profile rather than assuming K-Means cluster IDs have a fixed meaning.

- `outputs/segments.csv`
- `outputs/retention_priority.csv`

Expected annual revenue at risk is estimated as churn probability multiplied by average successful recharge and 12. High/Medium/Low risk bands and priority tiers are relative thirds of this synthetic cohort, not calibrated business thresholds.

### Part D — support copilot

- `outputs/ticket_classification.csv`: predicted and known synthetic ticket labels plus urgency.
- `outputs/ticket_extractions.jsonl`: validated extracted fields; unreadable tickets are explicitly marked.
- `outputs/rag_eval.csv`: retrieved policy, hit against the provided evaluation key, mock answer, abstention, and expected-fact faithfulness.
- `outputs/retention_briefs.jsonl`: policy-based action recommendations for the 25 highest expected-loss subscribers.

Retention recommendations are guidance only. The generated data does not contain recent-offer history, so each brief instructs the agent to check the 180-day exclusion and obtain retention-desk approval before presenting an offer.

## Limitations

This is a deterministic capstone workflow on synthetic data, not a production churn or customer-support system. The model is trained and evaluated on one random holdout; its probabilities and relative priority bands are not calibrated for real subscribers. Policy retrieval uses lightweight lexical matching, and the local mock is not a substitute for a production LLM or human review.
