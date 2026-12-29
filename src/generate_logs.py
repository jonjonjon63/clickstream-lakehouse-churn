import json
import os
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

SEED = 42
rng = np.random.default_rng(SEED)

START_DATE = datetime(2026, 1, 1)
NUM_USERS = 10_000
NUM_DAYS = 90  # 60-day observation + 30-day churn label window

os.makedirs("data/bronze/events", exist_ok=True)

plans = ["free", "pro", "enterprise"]
countries = ["US", "CA", "UK", "DE", "IN", "JP"]
users = pd.DataFrame({
    "user_id": [f"u_{i:06d}" for i in range(NUM_USERS)],
    "signup_date": [
        (START_DATE - timedelta(days=int(d))).strftime("%Y-%m-%d")
        for d in rng.integers(1, 365, size=NUM_USERS)
    ],
    "plan": rng.choice(plans, size=NUM_USERS, p=[0.65, 0.25, 0.10]),
    "country": rng.choice(countries, size=NUM_USERS, p=[0.45, 0.10, 0.12, 0.10, 0.15, 0.08]),
    "base_activity": rng.gamma(shape=2.0, scale=1.2, size=NUM_USERS),
    "will_churn": rng.binomial(1, 0.35, size=NUM_USERS),
})

users[["user_id", "signup_date", "plan", "country"]].to_csv(
    "data/bronze/users.csv", index=False
)

event_types = ["page_view", "search", "add_to_cart", "checkout_start", "purchase", "support_ticket"]
devices = ["mobile_ios", "mobile_android", "web_desktop", "web_mobile"]

total_events = 0
for day_offset in range(NUM_DAYS):
    current_date = START_DATE + timedelta(days=day_offset)
    date_str = current_date.strftime("%Y-%m-%d")
    part_dir = f"data/bronze/events/event_date={date_str}"
    os.makedirs(part_dir, exist_ok=True)

    # Churners drop activity sharply after day 45, and near-zero in the final 30 days
    decay = np.where(
        (users["will_churn"] == 1) & (day_offset >= 60),
        0.004,
        np.where(
            (users["will_churn"] == 1) & (day_offset >= 45),
            0.18,
            np.where((users["will_churn"] == 1) & (day_offset >= 30), 0.55, 1.0),
        ),
    )
    lam = np.where(
        (users["will_churn"] == 1) & (day_offset >= 60),
        np.clip(users["base_activity"].to_numpy() * decay, 0.0005, 0.05),
        np.clip(users["base_activity"].to_numpy() * decay * 1.1, 0.05, 8.0),
    )
    counts = rng.poisson(lam)

    out_path = f"{part_dir}/events.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for idx, n in enumerate(counts):
            if n == 0:
                continue
            uid = users["user_id"].iat[idx]
            etypes = rng.choice(
                event_types, size=n, p=[0.45, 0.22, 0.14, 0.08, 0.06, 0.05]
            )
            secs = rng.integers(0, 86400, size=n)
            devs = rng.choice(devices, size=n)

            for et, s, dev in zip(etypes, secs, devs):
                ts = (current_date + timedelta(seconds=int(s))).isoformat()
                record = {
                    "event_id": f"e_{total_events:09d}",
                    "user_id": uid if rng.random() > 0.005 else None,
                    "event_type": et,
                    "event_ts": ts,
                    "device": dev,
                    "value": round(float(rng.uniform(5, 200)), 2) if et == "purchase" else 0.0,
                }
                f.write(json.dumps(record) + "\n")
                total_events += 1

                if rng.random() < 0.01:
                    f.write(json.dumps(record) + "\n")
                    total_events += 1

print(f"Generated {total_events:,} raw events across {NUM_DAYS} partitions.")
