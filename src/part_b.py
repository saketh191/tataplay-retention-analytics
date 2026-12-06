"""Feature engineering and reproducible subscriber churn model training."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
CLEAN_DIR = ROOT / "data" / "clean"
OUTPUT_DIR = ROOT / "outputs"
FEATURE_COLUMNS = [
    "tenure_months",
    "total_recharges",
    "total_spend",
    "avg_recharge",
    "recency_days",
]


def build_feature_frame(
    subscribers: pd.DataFrame, recharges: pd.DataFrame
) -> pd.DataFrame:
    """Join successful-recharge aggregates to subscribers using snapshot-safe features."""
    successful = recharges.loc[recharges["status"].str.lower().eq("success")].copy()
    successful["recharge_date"] = pd.to_datetime(successful["recharge_date"], errors="coerce")
    successful["amount_inr"] = pd.to_numeric(successful["amount_inr"], errors="coerce").fillna(0)
    aggregates = successful.groupby("subscriber_id").agg(
        total_recharges=("recharge_id", "count"),
        total_spend=("amount_inr", "sum"),
        avg_recharge=("amount_inr", "mean"),
        last_recharge=("recharge_date", "max"),
    )
    reference_date = successful["recharge_date"].max()
    if pd.isna(reference_date):
        raise ValueError("No successful recharge dates are available for feature engineering.")
    aggregates["recency_days"] = (reference_date - aggregates["last_recharge"]).dt.days

    features = subscribers.merge(aggregates, on="subscriber_id", how="left")
    features[["total_recharges", "total_spend", "avg_recharge"]] = features[
        ["total_recharges", "total_spend", "avg_recharge"]
    ].fillna(0)
    features["recency_days"] = features["recency_days"].fillna(999)
    features[FEATURE_COLUMNS] = features[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    features[FEATURE_COLUMNS] = features[FEATURE_COLUMNS].fillna(0)
    return features


def train_churn_model() -> pd.DataFrame:
    subscribers = pd.read_csv(CLEAN_DIR / "subscribers.csv")
    recharges = pd.read_csv(CLEAN_DIR / "recharges.csv")
    features = build_feature_frame(subscribers, recharges)
    X = features[FEATURE_COLUMNS]
    y = features["churned"].astype(int)
    if y.nunique() != 2:
        raise ValueError("Churn training requires both churned and active subscribers.")

    X_train, X_test, y_train, y_test, _, ids_test = train_test_split(
        X,
        y,
        features["subscriber_id"],
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=8,
        random_state=42,
        class_weight="balanced",
        n_jobs=1,
    )
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    scores = {
        "roc_auc": roc_auc_score(y_test, probabilities),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, OUTPUT_DIR / "churn_model.joblib")
    test_scores = pd.DataFrame(
        {
            "subscriber_id": ids_test.to_numpy(),
            "actual_churn": y_test.to_numpy(),
            "churn_probability": probabilities.round(4),
            "predicted_churn": predictions,
        }
    )
    test_scores.to_csv(OUTPUT_DIR / "test_scores.csv", index=False)
    pd.DataFrame([scores]).to_csv(OUTPUT_DIR / "churn_metrics.csv", index=False)
    print("Part B complete: " + " | ".join(f"{key.upper()}={value:.4f}" for key, value in scores.items()))
    return test_scores


if __name__ == "__main__":
    train_churn_model()
