CREATE OR REPLACE TABLE dim_users AS
SELECT
    user_id,
    CAST(signup_date AS DATE) AS signup_date,
    plan,
    country
FROM read_parquet('data/silver/dim_users.parquet');

CREATE OR REPLACE TABLE fact_user_daily AS
SELECT
    user_id,
    CAST(event_ts AS DATE) AS event_date,
    COUNT(*) AS total_events,
    SUM(CASE WHEN event_type = 'page_view' THEN 1 ELSE 0 END) AS page_views,
    SUM(CASE WHEN event_type = 'search' THEN 1 ELSE 0 END) AS searches,
    SUM(CASE WHEN event_type = 'add_to_cart' THEN 1 ELSE 0 END) AS add_to_carts,
    SUM(CASE WHEN event_type = 'checkout_start' THEN 1 ELSE 0 END) AS checkout_starts,
    SUM(CASE WHEN event_type = 'purchase' THEN 1 ELSE 0 END) AS purchases,
    SUM(CASE WHEN event_type = 'support_ticket' THEN 1 ELSE 0 END) AS support_tickets,
    ROUND(SUM(value), 2) AS gross_revenue
FROM read_parquet('data/silver/events_clean.parquet')
GROUP BY 1, 2;

-- Observation window: 2026-01-01 to 2026-03-01 (60 days)
-- Label window:       2026-03-02 to 2026-03-31 (30 days; churned = 0 purchases/events in label window)
CREATE OR REPLACE TABLE ml_user_features AS
WITH obs AS (
    SELECT *
    FROM fact_user_daily
    WHERE event_date BETWEEN DATE '2026-01-01' AND DATE '2026-03-01'
),
lbl AS (
    SELECT
        user_id,
        SUM(total_events) AS future_events,
        SUM(purchases) AS future_purchases
    FROM fact_user_daily
    WHERE event_date BETWEEN DATE '2026-03-02' AND DATE '2026-03-31'
    GROUP BY 1
)
SELECT
    u.user_id,
    u.plan,
    u.country,
    COALESCE(SUM(o.total_events), 0) AS events_60d,
    COALESCE(SUM(CASE WHEN o.event_date >= DATE '2026-02-15' THEN o.total_events ELSE 0 END), 0) AS events_last_15d,
    COALESCE(SUM(CASE WHEN o.event_date <  DATE '2026-02-15' THEN o.total_events ELSE 0 END), 0) AS events_prev_45d,
    COALESCE(SUM(o.purchases), 0) AS purchases_60d,
    COALESCE(SUM(o.support_tickets), 0) AS tickets_60d,
    COALESCE(SUM(o.gross_revenue), 0.0) AS revenue_60d,
    COUNT(DISTINCT o.event_date) AS active_days_60d,
    CASE WHEN COALESCE(l.future_events, 0) = 0 THEN 1 ELSE 0 END AS churned_30d
FROM dim_users u
LEFT JOIN obs o ON u.user_id = o.user_id
LEFT JOIN lbl l ON u.user_id = l.user_id
GROUP BY 1, 2, 3, l.future_events;

COPY dim_users TO 'data/gold/dim_users.parquet' (FORMAT PARQUET);
COPY fact_user_daily TO 'data/gold/fact_user_daily.parquet' (FORMAT PARQUET);
COPY ml_user_features TO 'data/gold/ml_user_features.parquet' (FORMAT PARQUET);
