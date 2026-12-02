import numpy as np
import pandas as pd
from prophet import Prophet
from sqlalchemy import text

from db.connection import engine


def compute_cashflow(company_id, warehouse_id):
    """
    Compute monthly cash inflow/outflow and forecast liquidity.
    Clean + safe + robust against missing data.
    """

    # --------------------------------------------------------------------
    # INFLOWS — money actually taken on sales (sales on credit are not cash yet)
    # --------------------------------------------------------------------
    inflow_query = text("""
                        SELECT DATE_TRUNC('month', s.date)::date AS month,
                               SUM(spm.amount)                   AS inflows
                        FROM sales s
                                 JOIN sale_payment_methods spm ON s.id = spm.sale_id
                                 LEFT JOIN payment_methods pm ON pm.id = spm.payment_method_id
                        WHERE s.company_id = :company_id
                          AND s.warehouse_id = :warehouse_id
                          AND s.status IN ('PAID', 'DELIVERED', 'CONFIRMED', 'CLOSED')
                          AND COALESCE(UPPER(pm.code), '') <> 'CREDIT'
                          AND s.date >= DATE '2000-01-01' AND s.date < CURRENT_DATE + 1
                        GROUP BY DATE_TRUNC('month', s.date)
                        ORDER BY month;
                        """)

    # --------------------------------------------------------------------
    # OUTFLOWS — purchases + expenses
    # --------------------------------------------------------------------
    outflow_query = text("""
                         SELECT DATE_TRUNC('month', month)::date AS month,
                                SUM(total)                       AS outflows
                         FROM (
                                  -- PURCHASES
                                  SELECT DATE_TRUNC('month', p.date)::date        AS month,
                                         SUM(pl.quantity_received * pl.unit_cost) AS total
                                  FROM purchases p
                                           JOIN purchase_lines pl ON pl.purchase_id = p.id
                                  WHERE p.company_id = :company_id
                                    AND p.warehouse_id = :warehouse_id
                                    AND p.approved = true
                                    AND p.date >= DATE '2000-01-01' AND p.date < CURRENT_DATE + 1
                                  GROUP BY DATE_TRUNC('month', p.date)

                                  UNION ALL

                                  -- EXPENSES
                                  SELECT DATE_TRUNC('month', e.date)::date AS month,
                                         SUM(el.amount)                    AS total
                                  FROM expenses e
                                           JOIN expense_lines el ON e.id = el.expense_id
                                           LEFT JOIN expense_items ei ON ei.id = el.item_id
                                  WHERE e.company_id = :company_id
                                    AND e.store_id = :warehouse_id
                                    AND e.approved = true
                                    AND COALESCE(UPPER(ei.code), '') <> 'DISCOUNT'
                                    AND e.date >= DATE '2000-01-01' AND e.date < CURRENT_DATE + 1
                                  GROUP BY DATE_TRUNC('month', e.date)) t
                         GROUP BY DATE_TRUNC('month', month)
                         ORDER BY month;
                         """)

    # Execute queries
    inflow_df = pd.read_sql(inflow_query, engine, params={"company_id": company_id, "warehouse_id": warehouse_id})
    outflow_df = pd.read_sql(outflow_query, engine, params={"company_id": company_id, "warehouse_id": warehouse_id})

    # If no data → return empty result
    if inflow_df.empty and outflow_df.empty:
        return []

    # --------------------------------------------------------------------
    # MERGE INFLOWS + OUTFLOWS
    # --------------------------------------------------------------------
    df = pd.merge(inflow_df, outflow_df, on="month", how="outer").fillna(0)

    # Ensure month is datetime
    df["month"] = pd.to_datetime(df["month"], errors="coerce")

    df = df.sort_values("month")

    df["net_cashflow"] = df["inflows"] - df["outflows"]

    # Rolling cumulative cash balance
    df["cash_balance"] = df["net_cashflow"].cumsum()

    # --------------------------------------------------------------------
    # HEALTH & RISK SCORING (actual months)
    # --------------------------------------------------------------------
    df["cash_health_score"] = np.clip(100 - (df["outflows"] / (df["inflows"] + 1)) * 100, 0, 100)
    df["risk_level"] = pd.cut(df["cash_health_score"], bins=[-1, 40, 70, 100],
                              labels=["CRITICAL", "MODERATE", "HEALTHY"]).astype(str)
    df["forecasted_next_balance"] = np.nan

    # --------------------------------------------------------------------
    # FORECAST: the next 3 months' net cash flow, trained on complete months, carried on from the last balance.
    # Forecast rows have no inflows/outflows of their own; their balance is the projected balance.
    # --------------------------------------------------------------------
    this_month = pd.Timestamp.today().normalize().replace(day=1)
    complete = df[df["month"] < this_month]
    if complete.shape[0] >= 3:
        model = Prophet(yearly_seasonality=False, weekly_seasonality=False, daily_seasonality=False)
        model.fit(complete[["month", "net_cashflow"]].rename(columns={"month": "ds", "net_cashflow": "y"}))
        last_month = df["month"].max()
        months = pd.date_range(last_month + pd.offsets.MonthBegin(1), periods=3, freq="MS")
        predicted = model.predict(pd.DataFrame({"ds": months}))["yhat"].tolist()
        balance = float(df["cash_balance"].iloc[-1])
        future_rows = []
        for m, net in zip(months, predicted):
            balance += float(net)
            future_rows.append({"month": m, "inflows": 0.0, "outflows": 0.0, "net_cashflow": float(net),
                                "cash_balance": balance, "cash_health_score": 0.0, "risk_level": "FORECAST",
                                "forecasted_next_balance": balance})
        df = pd.concat([df, pd.DataFrame(future_rows)], ignore_index=True)

    # --------------------------------------------------------------------
    # FORMAT OUTPUT
    # --------------------------------------------------------------------
    results = []
    for _, r in df.iterrows():
        month_val = r["month"]
        if pd.isna(month_val):
            continue

        results.append({
            "company_id": company_id,
            "warehouse_id": warehouse_id,
            "month": month_val.date(),
            "cash_inflows": float(r["inflows"]),
            "cash_outflows": float(r["outflows"]),
            "net_cashflow": float(r["net_cashflow"]),
            "cash_balance": float(r["cash_balance"]),
            "cash_health_score": float(round(r["cash_health_score"], 2)),
            "risk_level": str(r["risk_level"]) if str(r["risk_level"]) not in ("nan", "None") else "UNKNOWN",
            "forecasted_next_balance":
                float(r["forecasted_next_balance"])
                if not pd.isna(r.get("forecasted_next_balance"))
                else None
        })

    return results
