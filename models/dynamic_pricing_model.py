import numpy as np
import pandas as pd
from sqlalchemy import text

from db.connection import engine
from utils.ai_config import MODEL_VERSION


def _safe_pct_change(new, old):
    if old == 0:
        return 100.0 if new > 0 else 0.0
    return ((new - old) / old) * 100.0


def calc_price_elasticity(df: pd.DataFrame):
    """
    Elasticity = d(log Q) / d(log P) over days that had sales. Returns None when the price never changed
    (or too little data): then nothing is known about how customers react to price, and the price is held.
    """
    df = df[(df["quantity"] > 0) & (df["unit_price"] > 0)]
    if len(df) < 5:
        return None
    x = np.log(df["unit_price"].to_numpy(dtype=float))
    y = np.log(df["quantity"].to_numpy(dtype=float))
    if np.std(x) < 1e-9:
        return None
    cov = np.cov(x, y)
    return float(cov[0, 1] / cov[0, 0])


# Largest change suggested on demand signals alone; a price below cost is lifted regardless.
MAX_CHANGE = 0.10
MIN_MARGIN = 0.05      # a price under cost + 5% is treated as selling at a loss
TARGET_MARGIN = 0.15   # ... and is lifted to cost + 15%


def recommend_prices(company_id: int, warehouse_id: int):
    """
    One suggestion per product sold in the last 90 days. Price changes need evidence from price history:
      - selling at or below cost (+5%)                    -> raise to cost + 15%
      - customers kept buying when the price went up      -> +5% (+3% more if demand is expected to rise)
      - customers react strongly and demand will fall     -> -5%, never under cost + 15%
    Otherwise (including when the price never changed) the price is held.
    """
    q_sales = text("""
                   SELECT sl.product_id,
                          DATE(s.date)                       AS day,
                          sl.unit_price,
                          SUM(sl.quantity)                   AS quantity
                   FROM sales s
                            JOIN sale_lines sl ON sl.sale_id = s.id
                   WHERE s.company_id = :company_id
                     AND s.warehouse_id = :warehouse_id
                     AND s.status IN ('PAID', 'DELIVERED', 'CONFIRMED', 'CLOSED')
                     AND s.date >= CURRENT_DATE - INTERVAL '90 days'
                     AND sl.quantity > 0
                     AND sl.unit_price > 0
                   GROUP BY sl.product_id, DATE(s.date), sl.unit_price
                   ORDER BY sl.product_id, day
                   """)
    sales_df = pd.read_sql(q_sales, engine, params={"company_id": company_id, "warehouse_id": warehouse_id})
    if sales_df.empty:
        return []
    sales_df["quantity"] = sales_df["quantity"].astype(float)
    sales_df["unit_price"] = sales_df["unit_price"].astype(float)

    # Average cost of stock received in this store, weighted by quantity (the same moving average the API uses).
    q_cost = text("""
                  SELECT sm.product_id,
                         SUM(sm.quantity * sm.unit_cost) / NULLIF(SUM(sm.quantity), 0) AS avg_unit_cost
                  FROM stock_movements sm
                  WHERE sm.company_id = :company_id
                    AND sm.warehouse_id = :warehouse_id
                    AND sm.approved = true
                    AND COALESCE(sm.rejected, false) = false
                    AND sm.quantity > 0
                    AND sm.unit_cost > 0
                  GROUP BY sm.product_id
                  """)
    cost_df = pd.read_sql(q_cost, engine, params={"company_id": company_id, "warehouse_id": warehouse_id})
    costs = {int(r.product_id): float(r.avg_unit_cost or 0) for r in cost_df.itertuples()}

    q_fc = text("""
                SELECT product_id, AVG(predicted_quantity) AS avg_forecast
                FROM sku_demand_forecast
                WHERE company_id = :company_id
                  AND warehouse_id = :warehouse_id
                  AND forecast_date >= CURRENT_DATE
                  AND forecast_date < CURRENT_DATE + INTERVAL '30 days'
                GROUP BY product_id
                """)
    fc_df = pd.read_sql(q_fc, engine, params={"company_id": company_id, "warehouse_id": warehouse_id})
    forecasts = {int(r.product_id): float(r.avg_forecast or 0) for r in fc_df.itertuples()}

    recent_from = pd.Timestamp.today().normalize() - pd.Timedelta(days=28)
    results = []
    for pid, grp in sales_df.groupby("product_id"):
        pid = int(pid)
        grp = grp.copy()
        grp["day"] = pd.to_datetime(grp["day"])
        recent = grp[grp["day"] >= recent_from]
        # The usual shelf price lately (most quantity sold at it); retail and wholesale lines are not averaged.
        basis = recent if not recent.empty else grp
        current_price = float(basis.groupby("unit_price")["quantity"].sum().idxmax())
        # Pieces per day over the last 4 weeks, days without a sale included.
        recent_qty = float(recent["quantity"].sum()) / 28.0
        avg_forecast = forecasts.get(pid, recent_qty)
        avg_cost = costs.get(pid, 0.0)

        daily = grp.groupby("day").agg(quantity=("quantity", "sum"), unit_price=("unit_price", "mean")).reset_index()
        elasticity = calc_price_elasticity(daily)

        # Demand moves alone are no reason to reprice; they only add to what price history shows.
        rising = recent_qty > 0 and avg_forecast > recent_qty * 1.2
        falling = recent_qty > 0 and avg_forecast < recent_qty * 0.8
        change = 0.0
        reasons = []
        if elasticity is not None:
            if elasticity > -0.5:
                change += 0.05
                reasons.append("Customers kept buying when the price went up")
                if rising:
                    change += 0.03
                    reasons.append("demand is expected to rise")
            elif elasticity < -1.5 and falling:
                change -= 0.05
                reasons.append("Customers react strongly to price and demand is expected to fall")
        change = max(-MAX_CHANGE, min(MAX_CHANGE, change))
        suggested = current_price * (1 + change)

        if avg_cost > 0:
            floor = avg_cost * (1 + TARGET_MARGIN)
            if current_price < avg_cost * (1 + MIN_MARGIN):
                suggested = max(suggested, floor)
                reasons.insert(0, f"Selling at or below cost (average cost {avg_cost:,.0f})")
            elif suggested < floor:
                suggested = max(current_price, floor) if current_price >= floor else current_price
        if not reasons:
            reasons.append("No clear reason to change" if elasticity is not None else "Price never changed, so no evidence yet")

        price_change_pct = _safe_pct_change(suggested, current_price)
        expected_demand_change = (elasticity * price_change_pct) if elasticity is not None else 0.0
        selling_days = int(grp["day"].nunique())
        confidence_level = 30.0 + min(50.0, selling_days * 0.6) + (15.0 if elasticity is not None else 0.0)

        results.append({
            "company_id": company_id,
            "warehouse_id": warehouse_id,
            "product_id": pid,
            "current_price": round(current_price, 2),
            "suggested_price": round(float(suggested), 2),
            "price_change_pct": round(float(price_change_pct), 2),
            "expected_demand_change": round(float(max(-100.0, min(100.0, expected_demand_change))), 2),
            "confidence_level": round(min(95.0, confidence_level), 2),
            "rationale": "; ".join(reasons)[:250],
            "model_version": MODEL_VERSION
        })

    return results
