"""Clean synthetic source data, load it into SQLite, and run analytical SQL."""

import sqlite3
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "clean"
DATABASE = ROOT / "data" / "tataplay.db"
QUERY_FILE = ROOT / "sql" / "queries.sql"

CITY_ALIASES = {
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "bombay": "Mumbai",
    "calcutta": "Kolkata",
    "chennai": "Chennai",
    "delhi": "Delhi",
    "hyd": "Hyderabad",
    "hyderabad": "Hyderabad",
    "madras": "Chennai",
    "mumbai": "Mumbai",
    "new delhi": "Delhi",
    "pune": "Pune",
    "kolkata": "Kolkata",
}


def _read_raw_csv(name: str) -> pd.DataFrame:
    path = RAW_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"Required source file not found: {path}. Run generate_data.py first.")
    return pd.read_csv(path)


def clean_and_load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Normalize source data and persist clean CSVs and SQLite tables."""
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    DATABASE.parent.mkdir(parents=True, exist_ok=True)

    subscribers = _read_raw_csv("subscribers.csv").drop_duplicates("subscriber_id").copy()
    recharges = _read_raw_csv("recharges.csv").drop_duplicates("recharge_id").copy()
    plans = _read_raw_csv("plans.csv").drop_duplicates("plan_id").copy()

    subscribers["city"] = (
        subscribers["city"].astype("string").str.strip().str.lower().map(CITY_ALIASES).fillna("Unknown")
    )
    subscribers["tenure_months"] = pd.to_numeric(subscribers["tenure_months"], errors="coerce").clip(lower=0)
    subscribers["age"] = pd.to_numeric(subscribers["age"], errors="coerce")
    subscribers.loc[~subscribers["age"].between(18, 100), "age"] = pd.NA
    subscribers["age"] = subscribers["age"].fillna(subscribers["age"].median()).round().astype("int64")
    subscribers["payment_mode"] = subscribers["payment_mode"].fillna("Unknown").astype(str).str.strip()

    auto_renew = subscribers["auto_renew"].astype("string").str.strip().str.lower()
    subscribers["auto_renew"] = auto_renew.map(
        {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}
    ).fillna("Unknown")
    for column in (
        "add_on_count",
        "monthly_recharge_inr",
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched",
        "support_calls_90d",
        "next_cycle_recharge_inr",
        "churned",
    ):
        subscribers[column] = pd.to_numeric(subscribers[column], errors="coerce")
    subscribers["closure_request_logged"] = (
        subscribers["closure_request_logged"].astype("string").str.strip().str.title()
    )
    subscribers["churned"] = subscribers["churned"].fillna(0).astype("int64")

    recharges["recharge_date"] = pd.to_datetime(recharges["recharge_date"], errors="coerce")
    recharges["amount_inr"] = pd.to_numeric(
        recharges["amount_inr"].astype(str).str.replace(r"(?i)\binr\b", "", regex=True).str.strip(),
        errors="coerce",
    ).clip(lower=0)
    recharges["status"] = recharges["status"].astype("string").str.strip().str.lower()
    recharges = recharges.dropna(subset=["recharge_date", "amount_inr"])
    recharges["recharge_date"] = recharges["recharge_date"].dt.strftime("%Y-%m-%d")

    recharges = recharges.merge(
        subscribers[["subscriber_id", "plan_id"]], on="subscriber_id", how="inner", validate="many_to_one"
    )
    plans["monthly_price_inr"] = pd.to_numeric(plans["monthly_price_inr"], errors="raise")

    subscribers.to_csv(CLEAN_DIR / "subscribers.csv", index=False)
    recharges.to_csv(CLEAN_DIR / "recharges.csv", index=False)
    plans.to_csv(CLEAN_DIR / "plans.csv", index=False)

    with sqlite3.connect(DATABASE) as connection:
        subscribers.to_sql("subscribers", connection, if_exists="replace", index=False)
        recharges.to_sql("recharges", connection, if_exists="replace", index=False)
        plans.to_sql("plans", connection, if_exists="replace", index=False)
        queries = [
            query.strip()
            for query in QUERY_FILE.read_text(encoding="utf-8").split(";")
            if query.strip()
        ]
        if not queries:
            raise ValueError(f"No SELECT queries found in {QUERY_FILE}")
        for index, query in enumerate(queries, start=1):
            result = pd.read_sql_query(query, connection)
            print(f"--- SQL query {index} ---")
            print(result.head().to_string(index=False))

    print(
        f"Part A complete: {len(subscribers)} subscribers, {len(recharges)} recharges, "
        f"{len(plans)} plans."
    )
    return subscribers, recharges, plans


if __name__ == "__main__":
    clean_and_load()
