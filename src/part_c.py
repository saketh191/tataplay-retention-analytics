"""Behavioral segmentation and expected-revenue-at-risk prioritization."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src.part_b import FEATURE_COLUMNS, build_feature_frame


ROOT = Path(__file__).resolve().parents[1]
CLEAN_DIR = ROOT / "data" / "clean"
OUTPUT_DIR = ROOT / "outputs"


def _name_clusters(frame: pd.DataFrame) -> pd.Series:
    """Assign stable business labels from each cluster's observed profile."""
    profiles = frame.groupby("cluster_id").agg(
        tenure=("tenure_months", "mean"),
        spend=("total_spend", "mean"),
        recency=("recency_days", "mean"),
    )
    dormant = profiles["recency"].idxmax()
    remaining = profiles.drop(index=dormant)
    loyal = (remaining["tenure"].rank(pct=True) + remaining["spend"].rank(pct=True)).idxmax()
    remaining = remaining.drop(index=loyal)
    new_low = (remaining["tenure"].rank(pct=True) + remaining["spend"].rank(pct=True)).idxmin()
    names = {dormant: "Dormant / Lapsed", loyal: "Loyal High-Value", new_low: "New & Low-Spend"}
    names[next(cluster for cluster in profiles.index if cluster not in names)] = "At-Risk Regulars"
    return frame["cluster_id"].map(names)


def build_segments_and_priority() -> tuple[pd.DataFrame, pd.DataFrame]:
    subscribers = pd.read_csv(CLEAN_DIR / "subscribers.csv")
    recharges = pd.read_csv(CLEAN_DIR / "recharges.csv")
    model = joblib.load(OUTPUT_DIR / "churn_model.joblib")
    frame = build_feature_frame(subscribers, recharges)
    frame["churn_probability"] = model.predict_proba(frame[FEATURE_COLUMNS])[:, 1]

    segment_features = frame[["tenure_months", "total_spend", "recency_days"]].copy()
    segment_features["total_spend"] = np.log1p(segment_features["total_spend"])
    scaler = StandardScaler()
    scaled = scaler.fit_transform(segment_features)
    clusters = KMeans(n_clusters=4, random_state=42, n_init=10, algorithm="lloyd")
    frame["cluster_id"] = clusters.fit_predict(scaled)
    frame["segment_name"] = _name_clusters(frame)

    segments = frame[
        [
            "subscriber_id",
            "cluster_id",
            "segment_name",
            "tenure_months",
            "total_spend",
            "recency_days",
        ]
    ].copy()
    segments.to_csv(OUTPUT_DIR / "segments.csv", index=False)

    frame["expected_loss_inr"] = (
        frame["churn_probability"] * frame["avg_recharge"] * 12
    ).round(2)
    frame["risk_band"] = pd.qcut(
        frame["churn_probability"].rank(method="first"),
        q=3,
        labels=["Low", "Medium", "High"],
    ).astype(str)
    frame["priority_tier"] = pd.qcut(
        frame["expected_loss_inr"].rank(method="first"),
        q=3,
        labels=["Low", "Medium", "High"],
    ).astype(str)
    frame["failed_recharges_6m"] = (
        recharges.loc[recharges["status"].str.lower().eq("failed")]
        .groupby("subscriber_id")["recharge_id"]
        .count()
        .reindex(frame["subscriber_id"], fill_value=0)
        .to_numpy()
    )
    priority = frame[
        [
            "subscriber_id",
            "segment_name",
            "tenure_months",
            "failed_recharges_6m",
            "churn_probability",
            "risk_band",
            "avg_recharge",
            "expected_loss_inr",
            "priority_tier",
        ]
    ].sort_values(["expected_loss_inr", "churn_probability"], ascending=False)
    priority.to_csv(OUTPUT_DIR / "retention_priority.csv", index=False)
    print("Part C complete: saved segment and retention-priority outputs.")
    return segments, priority


if __name__ == "__main__":
    build_segments_and_priority()
