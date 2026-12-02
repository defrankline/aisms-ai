import os
import time
from datetime import date, timedelta

import joblib
import pandas as pd
from prophet import Prophet
from sqlalchemy import text

from db.connection import engine
from utils.ai_config import MODEL_VERSION, DEFAULT_FORECAST_DAYS, MIN_TS_POINTS

MODELS_DIR = os.path.join(os.path.dirname(__file__), "saved")
os.makedirs(MODELS_DIR, exist_ok=True)


def _model_path(company_id: int, warehouse_id: int, product_id: int) -> str:
    return os.path.join(
        MODELS_DIR,
        f"forecast_company_{company_id}_warehouse_{warehouse_id}_product_{product_id}.pkl"
    )


# A saved model is refitted once it is this old, so new sales reach the forecast.
RETRAIN_AFTER_DAYS = 7


def _load_or_train(df: pd.DataFrame, model_path: str) -> Prophet:
    model = None
    fresh = os.path.exists(model_path) and (time.time() - os.path.getmtime(model_path)) < RETRAIN_AFTER_DAYS * 86400
    if fresh:
        try:
            model = joblib.load(model_path)
        except Exception:
            model = None
    if model is None:
        model = Prophet()
        model.fit(df)
        joblib.dump(model, model_path)
    return model


def train_and_predict(company_id: int, warehouse_id: int, days_ahead: int = DEFAULT_FORECAST_DAYS,
                      product_id: int | None = None):
    """
    Trains (or loads) Prophet models per product for a given company+warehouse.
    If product_id is provided, restrict to that SKU; otherwise forecast all SKUs with enough data.
    Returns list of dict rows to insert into sku_demand_forecast.
    """

    # Pull daily sales per SKU
    base_query = """
                 SELECT sl.product_id,
                        DATE(s.date)     AS ds,
                        SUM(sl.quantity) AS y
                 FROM sales s
                          JOIN sale_lines sl ON s.id = sl.sale_id
                 WHERE s.company_id = :company_id
                   AND s.warehouse_id = :warehouse_id
                   AND s.status IN ('PAID', 'DELIVERED', 'CONFIRMED', 'CLOSED')
                   AND s.date >= DATE '2000-01-01' AND s.date < CURRENT_DATE + 1 {product_filter}
                 GROUP BY sl.product_id, DATE (s.date)
                 ORDER BY sl.product_id, ds \
                 """

    product_filter = ""
    params = {"company_id": company_id, "warehouse_id": warehouse_id}
    if product_id is not None:
        product_filter = "AND sl.product_id = :product_id"
        params["product_id"] = product_id

    query = text(base_query.format(product_filter=product_filter))
    df = pd.read_sql(query, engine, params=params)

    if df.empty:
        return []

    results = []
    today = date.today()
    yesterday = pd.Timestamp(today - timedelta(days=1))
    # Always forecast from today, whenever the saved model was trained.
    future = pd.DataFrame({"ds": pd.date_range(pd.Timestamp(today), periods=days_ahead, freq="D")})
    for pid, grp in df.groupby("product_id"):
        # Prophet needs columns ds (date) and y (value)
        grp = grp[["ds", "y"]].copy()
        grp["ds"] = pd.to_datetime(grp["ds"])
        grp = grp.groupby("ds", as_index=False)["y"].sum().sort_values("ds")

        # Require enough selling days
        if len(grp) < MIN_TS_POINTS:
            continue

        # Days without a sale are zero, not missing; otherwise slow sellers look like fast ones.
        days = pd.date_range(grp["ds"].min(), max(grp["ds"].max(), yesterday), freq="D")
        grp = grp.set_index("ds").reindex(days, fill_value=0).rename_axis("ds").reset_index()

        path = _model_path(company_id, warehouse_id, int(pid))
        model = _load_or_train(grp, path)

        forecast = model.predict(future)
        tail = forecast[["ds", "yhat"]]

        for _, row in tail.iterrows():
            yhat = max(0.0, float(row["yhat"]))  # clamp negative forecasts
            results.append({
                "company_id": company_id,
                "warehouse_id": warehouse_id,
                "product_id": int(pid),
                "forecast_date": row["ds"].date(),
                "predicted_quantity": yhat,
                "model_version": MODEL_VERSION
            })

    return results
