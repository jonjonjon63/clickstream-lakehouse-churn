# Clickstream Lakehouse & Churn Model

End-to-end local data engineering and ML pipeline mirroring an AWS S3/Glue/Redshift lakehouse using Python, DuckDB, Parquet, and scikit-learn.

## Pipeline
- **Bronze (`src/generate_logs.py`):** Generates 10,000 users and 90 days of partitioned JSONL clickstream logs (~2.08M raw rows) with injected null `user_id`s, duplicates, and late-window activity decay.
- **Silver (`src/etl_pipeline.py`):** Drops missing `user_id`s, deduplicates on `event_id`, normalizes types, and writes Parquet tables (`events_clean`, `dim_users`).
- **Gold (`sql/build_gold.sql`):** Builds `dim_users`, `fact_user_daily`, and a leak-free `ml_user_features` table (60-day observation window, 30-day churn label window).
- **Modeling (`src/train_churn.py`):** Compares class-weighted `LogisticRegression` and `HistGradientBoostingClassifier` using ROC-AUC, PR-AUC, and threshold tuning.