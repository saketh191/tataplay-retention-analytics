# Tata Play Subscriber Retention & Support Copilot

## Overview

An offline, reproducible Python project that uses fictional Tata Play subscriber data to clean and query records, predict churn, create behavioral segments, rank retention priorities, and evaluate a deterministic ticket and policy-support copilot. It requires no API key or network connection. The supplied `generate_data.py` and `mock_llm.py` files are included unmodified.

The generated snapshot is dated March 31, 2026. Data and policies are synthetic; results are a capstone demonstration, not production guidance.

## Reproduce

Run these commands from the repository root in PowerShell with Python 3.10 or later:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python generate_data.py
python -m src.part_a
python -m src.part_b
python -m src.part_c
python copilot.py
```

The generator and model use fixed random seeds (`42`). Run the stages in order: Part B needs Part A's clean CSVs, Part C needs Part B's model, and Part D needs Part C's priority file. The required baseline outputs are committed under `outputs/`; rerunning the commands regenerates them. Raw and cleaned CSVs, policy text, and the SQLite database are generated locally and ignored by Git.

## Part A

`generate_data.py` creates synthetic source data, tickets, and policy documents. Part A normalizes the source data, removes duplicate subscriber and recharge IDs, loads three tables into SQLite, and runs the queries in `sql/queries.sql`.

The reproducible run generates 2,415 subscriber source rows (including 15 duplicates), 13,055 raw recharge rows, and 150 tickets. After cleaning and matching recharges to subscribers, the database contains 2,400 subscribers, 12,985 recharges, and 6 plans. The snapshot label has 514 churned subscribers (21.42%) and 1,886 active subscribers (78.58%).

## Part B

Part B builds five features from tenure and successful-recharge history: tenure months, successful recharge count, total spend, average recharge, and recency in days. It trains a 150-tree Random Forest with maximum depth 8, using a stratified 80/20 train/test split and random seed `42`. Churn labels and next-cycle recharge value are excluded from model features.

On the 480-subscriber holdout, the committed `outputs/churn_metrics.csv` reports ROC-AUC **0.7311**, F1 **0.4538**, precision **0.4000**, and recall **0.5243**. `outputs/churn_model.joblib` and `outputs/test_scores.csv` contain the fitted model and per-subscriber test predictions.

## Part C

Part C uses K-Means with 4 clusters over standardized tenure, log-transformed successful-recharge spend, and recency. Cluster labels are assigned from each cluster's observed profile. The 2,400 subscribers are grouped as follows:

- At-Risk Regulars: 833
- Dormant / Lapsed: 76
- Loyal High-Value: 726
- New & Low-Spend: 765

Expected annual revenue at risk is estimated as churn probability × average successful recharge × 12. Both churn-risk bands and expected-loss priority tiers are relative thirds of this cohort: 800 subscribers each in Low, Medium, and High. They are not calibrated business thresholds. `segments.csv` and `retention_priority.csv` hold the records.

## Part D

Part D classifies 150 synthetic tickets, extracts structured fields, retrieves policy documents, evaluates answers against 16 questions, and writes briefs for the 25 highest expected-loss subscribers. The deterministic mock classified 145 of 150 tickets correctly (96.67%); 4 ticket extractions are explicitly marked unreadable.

Retrieval selected the expected policy for all 12 questions with a supporting policy (12/12, 100%). It abstained on all 4 unsupported questions (4/16 total), and mean expected-fact faithfulness was 1.000. These are deterministic fixture-evaluation results, not estimates of real-world model performance.

`llm_client.py` exposes the local mock through a stable client interface; `copilot.py` is the Part D command-line entry point. The supplied `mock_llm.py` remains unchanged and performs no network requests.

## Limitations and Next Steps

This pipeline uses fully synthetic data and one seeded holdout. The churn probabilities and relative thirds are not calibrated for real subscribers. Recharge records do not preserve historical plan IDs, so revenue-by-plan SQL groups by the subscriber's snapshot plan. The policy retriever uses lightweight lexical matching, and the mock is not a production language model.

Before any real-world use, validate on representative, consented data; assess temporal and segment-level performance; calibrate probabilities and business thresholds; review privacy and retention controls; and require human approval for customer-facing actions. Retention briefs also require checking the 180-day offer exclusion and obtaining retention-desk approval.
