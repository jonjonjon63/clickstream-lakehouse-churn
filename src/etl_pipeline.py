import glob
import os
import duckdb
import pandas as pd

os.makedirs("data/silver", exist_ok=True)
os.makedirs("data/gold", exist_ok=True)

event_files = sorted(glob.glob("data/bronze/events/event_date=*/events.jsonl"))
if not event_files:
    raise FileNotFoundError("No bronze event files found. Run src/generate_logs.py first.")

df_raw = pd.concat([pd.read_json(p, lines=True) for p in event_files], ignore_index=True)
raw_count = len(df_raw)
null_user_count = int(df_raw["user_id"].isna().sum())

# Silver transformation: drop missing user_id, deduplicate by event_id, parse timestamps
df_clean = (
    df_raw.dropna(subset=["user_id"])
    .drop_duplicates(subset=["event_id"], keep="first")
    .copy()
)
df_clean["event_ts"] = pd.to_datetime(df_clean["event_ts"], utc=True)
df_clean["value"] = pd.to_numeric(df_clean["value"], errors="coerce").fillna(0.0)

silver_count = len(df_clean)
dupes_removed = raw_count - null_user_count - silver_count

df_clean.to_parquet("data/silver/events_clean.parquet", index=False)

users = pd.read_csv("data/bronze/users.csv")
users.to_parquet("data/silver/dim_users.parquet", index=False)

con = duckdb.connect(":memory:")
with open("sql/build_gold.sql", "r", encoding="utf-8") as f:
    con.execute(f.read())

gold_users = con.execute("SELECT COUNT(*) FROM ml_user_features").fetchone()[0]
churn_rate = con.execute("SELECT AVG(churned_30d) FROM ml_user_features").fetchone()[0]

print(f"Bronze rows:          {raw_count:,}")
print(f"Null user_id dropped: {null_user_count:,}")
print(f"Duplicates removed:   {dupes_removed:,}")
print(f"Silver clean rows:    {silver_count:,}")
print(f"Gold ML users:        {gold_users:,} (30d churn rate: {churn_rate:.1%})")