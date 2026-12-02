import numpy as np
import pandas as pd
from prophet import Prophet
from sqlalchemy import text

from db.connection import engine
from utils.ai_config import MODEL_VERSION


def _slope(values: list[float]) -> float:
    """Trend slope using linear regression"""
    if len(values) < 2:
        return 0.0
    x = np.arange(len(values))
    coef = np.polyfit(x, values, 1)
    return float(coef[0])


def compute_monthly_profitability(company_id: int, warehouse_id: int):
    """
    Builds monthly P&L summary + forecast for next month.
    Returns rows ready for insertion into profitability_forecast table.
    """

    # Revenue per month: completed sales, after discount.
    q_rev = text("""
                 SELECT DATE_TRUNC('month', s.date)::date AS month,
                        SUM(COALESCE((SELECT SUM(sl.quantity * sl.unit_price) FROM sale_lines sl WHERE sl.sale_id = s.id), 0)
                            - COALESCE(s.discount, 0)) AS revenue
                 FROM sales s
                 WHERE s.company_id = :company_id
                   AND s.warehouse_id = :warehouse_id
                   AND s.status IN ('PAID', 'DELIVERED', 'CONFIRMED', 'CLOSED')
                   AND s.date >= DATE '2000-01-01' AND s.date < CURRENT_DATE + 1
                 GROUP BY DATE_TRUNC('month', s.date)
                 ORDER BY month
                 """)

    # Cost of the goods actually sold that month: stock leaving on sales at its moving-average cost.
    # (Purchases are not costs of the month they are bought in; that made restocking months look like losses.)
    q_cogs = text("""
                  SELECT DATE_TRUNC('month', sm.date)::date      AS month,
                         SUM(-sm.quantity * COALESCE(sm.unit_cost, 0)) AS cogs
                  FROM stock_movements sm
                           JOIN stock_movement_types t ON t.id = sm.movement_type_id
                  WHERE sm.company_id = :company_id
                    AND sm.warehouse_id = :warehouse_id
                    AND t.code = 'SALE_OUT'
                    AND sm.approved = true
                    AND COALESCE(sm.rejected, false) = false
                    AND sm.date >= DATE '2000-01-01' AND sm.date < CURRENT_DATE + 1
                  GROUP BY DATE_TRUNC('month', sm.date)
                  ORDER BY month
                  """)

    # Expenses per month. DISCOUNT lines are discounts given on sales, already taken off revenue.
    q_exp = text("""
                 SELECT DATE_TRUNC('month', e.date)::date AS month,
                        SUM(el.amount)                    AS expenses
                 FROM expenses e
                          JOIN expense_lines el ON el.expense_id = e.id
                          LEFT JOIN expense_items ei ON ei.id = el.item_id
                 WHERE e.company_id = :company_id
                   AND e.store_id = :warehouse_id
                   AND e.approved = true
                   AND COALESCE(UPPER(ei.code), '') <> 'DISCOUNT'
                   AND e.date >= DATE '2000-01-01' AND e.date < CURRENT_DATE + 1
                 GROUP BY DATE_TRUNC('month', e.date)
                 ORDER BY month
                 """)

    # Warehouse name lookup
    q_warehouse = text("""
                       SELECT name
                       FROM warehouses
                       WHERE id = :warehouse_id
                       LIMIT 1
                       """)

    warehouse_name = pd.read_sql(
        q_warehouse,
        engine,
        params={"warehouse_id": warehouse_id}
    )["name"].iloc[0]

    # Execute queries
    rev = pd.read_sql(q_rev, engine, params={"company_id": company_id, "warehouse_id": warehouse_id})
    cogs = pd.read_sql(q_cogs, engine, params={"company_id": company_id, "warehouse_id": warehouse_id})
    exp = pd.read_sql(q_exp, engine, params={"company_id": company_id, "warehouse_id": warehouse_id})

    if rev.empty and cogs.empty and exp.empty:
        return []

    # Merge into one table
    df = (
        rev.merge(cogs, on="month", how="outer")
        .merge(exp, on="month", how="outer")
        .fillna(0)
        .sort_values("month")
    )

    # Profit calculations
    df["net_profit"] = df["revenue"] - df["cogs"] - df["expenses"]
    df["profit_margin"] = (
            df["net_profit"] /
            df["revenue"].replace(0, np.nan)
    ).fillna(0).clip(-10, 10)

    # Trend analysis
    last_n = df[pd.to_datetime(df["month"]) < pd.Timestamp.today().normalize().replace(day=1)].tail(6)
    slope = _slope(last_n["net_profit"].tolist())
    trend = "UP" if slope > 0 else ("DOWN" if slope < 0 else "FLAT")

    # Prophet forecast for the current month, trained on complete months only (a part month would drag it down).
    this_month = pd.Timestamp.today().normalize().replace(day=1)
    complete = df[pd.to_datetime(df["month"]) < this_month]
    prophet_df = complete[["month", "net_profit"]].rename(columns={"month": "ds", "net_profit": "y"})

    if len(prophet_df) >= 3:
        model = Prophet(
            yearly_seasonality=False,
            weekly_seasonality=False,
            daily_seasonality=False
        )
        model.fit(prophet_df)
        yhat = float(model.predict(pd.DataFrame({"ds": [this_month]}))["yhat"].iloc[0])
    elif not complete.empty:
        yhat = float(complete["net_profit"].iloc[-1])
    else:
        yhat = float(df["net_profit"].iloc[-1])
    # A forecast loss is shown as a loss, not hidden as zero.

    # Build response rows
    rows = []
    for _, r in df.iterrows():
        rows.append({
            "company_id": company_id,
            "warehouse_id": warehouse_id,
            "warehouse_name": warehouse_name,
            "month": pd.to_datetime(r["month"]).date(),
            "total_revenue": float(r["revenue"]),
            "total_cogs": float(r["cogs"]),
            "total_expenses": float(r["expenses"]),
            "net_profit": float(r["net_profit"]),
            "profit_margin": float(r["profit_margin"]),
            "trend": trend,
            "forecast_profit": round(yhat, 2),
            "model_version": MODEL_VERSION
        })

    return rows
