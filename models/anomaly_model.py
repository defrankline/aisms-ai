import numpy as np
import pandas as pd
from sqlalchemy import text

from db.connection import engine

# Sales checked each night, and the history each store's "usual sale" is measured on.
CHECK_DAYS = 90
BASELINE_DAYS = 180
# Robust z on log(amount): how many typical deviations above this store's usual sale.
BIG_WARN, BIG_ALERT = 3.5, 5.0
# Discount as a share of the sale before discount.
DISCOUNT_WARN, DISCOUNT_ALERT = 0.30, 0.50


def detect_sales_anomalies(company_id: int, warehouse_id: int):
    """
    Two checks a shop owner can act on, per completed sale in the last 90 days:
      BIG_SALE      - far bigger than this store's usual sale (median and MAD of log amounts over 180 days,
                      so a few big wholesale sales do not move the yardstick)
      BIG_DISCOUNT  - discount of 30% or more of the sale
    Returns one row per sale and check that fires.
    """
    query = text("""
                 SELECT s.id                                                   AS sale_id,
                        s.reference_number,
                        DATE(s.date)                                           AS sale_date,
                        w.name                                                 AS warehouse_name,
                        COALESCE(SUM(sl.quantity * sl.unit_price), 0)         AS gross,
                        COALESCE(MAX(s.discount), 0)                           AS discount
                 FROM sales s
                          JOIN sale_lines sl ON s.id = sl.sale_id
                          JOIN warehouses w ON w.id = s.warehouse_id
                 WHERE s.company_id = :company_id
                   AND s.warehouse_id = :warehouse_id
                   AND s.status IN ('PAID', 'DELIVERED', 'CONFIRMED', 'CLOSED')
                   AND s.date >= CURRENT_DATE - CAST(:baseline_days AS int)
                 GROUP BY s.id, s.reference_number, s.date, w.name
                 """)
    df = pd.read_sql(query, engine, params={"company_id": company_id, "warehouse_id": warehouse_id,
                                            "baseline_days": BASELINE_DAYS})
    if df.empty:
        return []

    df["gross"] = df["gross"].astype(float)
    df["discount"] = df["discount"].astype(float)
    df["net"] = (df["gross"] - df["discount"]).clip(lower=0)
    df["sale_date"] = pd.to_datetime(df["sale_date"]).dt.date

    positive = df[df["net"] > 0]
    if len(positive) < 30:
        return []  # too few sales to know what is usual
    logs = np.log(positive["net"])
    median = float(np.median(logs))
    mad = float(np.median(np.abs(logs - median))) * 1.4826
    usual = float(np.exp(median))

    since = (pd.Timestamp.today().normalize() - pd.Timedelta(days=CHECK_DAYS)).date()
    recent = df[df["sale_date"] >= since]

    results = []
    for _, row in recent.iterrows():
        base = {
            "company_id": company_id,
            "warehouse_id": warehouse_id,
            "sale_id": int(row["sale_id"]),
            "reference_number": row["reference_number"],
            "sale_date": row["sale_date"],
            "warehouse_name": row["warehouse_name"],
            "total_amount": float(row["net"]),
        }
        if mad > 0 and row["net"] > 0:
            z = (np.log(row["net"]) - median) / mad
            if z >= BIG_WARN:
                times = row["net"] / usual
                results.append({**base, "policy_code": "BIG_SALE", "score": round(float(z), 4),
                                "level": "ALERT" if z >= BIG_ALERT else "WARN",
                                "reason": f"About {times:,.0f} times a usual sale here ({row['net']:,.0f} against a usual {usual:,.0f})."})
        if row["gross"] > 0:
            share = row["discount"] / row["gross"]
            if share >= DISCOUNT_WARN:
                results.append({**base, "policy_code": "BIG_DISCOUNT", "score": round(float(share * 10), 4),
                                "level": "ALERT" if share >= DISCOUNT_ALERT else "WARN",
                                "reason": f"Discount of {share:.0%}: {row['discount']:,.0f} off {row['gross']:,.0f}."})
    return results
