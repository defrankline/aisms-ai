from sqlalchemy import text

INBOUND_CODES = ('RECEIPT_IN', 'RETURN_IN', 'ADJUSTMENT_IN', 'TRANSFER_IN')
OUTBOUND_CODES = ('SALE_OUT', 'ADJUSTMENT_OUT', 'TRANSFER_OUT')

# Quantities are stored signed (sales, transfers out and adjustments out are negative), the same way the
# API sums them, so stock on hand is the plain sum of approved, non-rejected movements.
SQL_STOCK_SUM_CASE = """
    COALESCE(SUM(sm.quantity), 0) AS current_stock
"""


def build_stock_balance_query():
    return text(f"""
        SELECT product_id,
               {SQL_STOCK_SUM_CASE}
        FROM stock_movements sm
        WHERE sm.company_id = :company_id
          AND sm.warehouse_id = :warehouse_id
          AND sm.approved = true
          AND COALESCE(sm.rejected, false) = false
        GROUP BY product_id
    """)
