"""Step 2 (Transform): clean the raw transactions with explicit, counted rules.

Every rule records how many rows it touched, so the quality report shows exactly what changed
between the raw file (1,067,371 rows) and the warehouse. Nothing is silently dropped.
"""
import re
from dataclasses import dataclass, field

import pandas as pd

# Stock codes that are not products: postage, fees, manual adjustments, test rows, gift vouchers.
PRODUCT_CODE = re.compile(r"^(\d{5}[A-Za-z]{0,2}|DCGS\w+)$")


@dataclass
class CleanResult:
    sales: pd.DataFrame
    returns: pd.DataFrame
    log: list[dict] = field(default_factory=list)


def _step(log: list, rule: str, before: int, after: int, note: str = "") -> None:
    log.append({"rule": rule, "rows_before": before, "rows_after": after, "removed": before - after, "note": note})


def clean(raw: pd.DataFrame) -> CleanResult:
    log: list[dict] = []
    df = raw.rename(
        columns={
            "Invoice": "invoice_no",
            "StockCode": "stock_code",
            "Description": "description",
            "Quantity": "quantity",
            "InvoiceDate": "invoice_ts",
            "Price": "unit_price",
            "Customer ID": "customer_id",
            "Country": "country",
        }
    ).copy()

    n = len(df)
    df = df.drop_duplicates()
    _step(log, "drop exact duplicate lines", n, len(df), "same invoice, product, qty, time and price twice")

    n = len(df)
    df = df[~df["invoice_no"].str.startswith("A")]
    _step(log, "drop bad-debt adjustments", n, len(df), "invoices starting with 'A' are accounting entries")

    n = len(df)
    df = df[df["stock_code"].str.match(PRODUCT_CODE, na=False)]
    _step(log, "keep real products only", n, len(df), "removes POST, DOT, M, BANK CHARGES, AMAZONFEE, TEST, gift vouchers")

    # Found by the agent evaluation: 170 products were split across codes differing only by case
    # (85123A vs 85123a), so "top products" totals came out wrong. One product = one upper-case code.
    lower = int((df["stock_code"] != df["stock_code"].str.upper()).sum())
    df["stock_code"] = df["stock_code"].str.upper()
    log.append({"rule": "upper-case stock codes", "rows_before": len(df), "rows_after": len(df), "removed": 0,
                "note": f"{lower:,} lines had a lower-case code variant of the same product (85123a -> 85123A)"})

    # Text tidy-up (no rows removed).
    df["description"] = df["description"].str.strip().str.upper()
    df["country"] = df["country"].str.strip().replace({"EIRE": "Ireland", "RSA": "South Africa", "Unspecified": pd.NA})
    df["customer_id"] = df["customer_id"].astype("Int64")

    is_cancel = df["invoice_no"].str.startswith("C")
    returns = df[is_cancel & (df["quantity"] < 0) & (df["unit_price"] > 0)].copy()
    returns["quantity"] = -returns["quantity"]
    returns["refund"] = (returns["quantity"] * returns["unit_price"]).round(2)
    n = len(df)
    df = df[~is_cancel]
    _step(log, "move cancellations to the returns table", n, len(df), f"{len(returns):,} return lines kept separately")

    n = len(df)
    df = df[(df["quantity"] > 0) & (df["unit_price"] > 0)]
    _step(log, "drop zero/negative quantity or price", n, len(df), "stock write-offs and free samples, not sales")

    # Found by the warehouse quality check: some returns are for products never sold in these two years
    # (bought before Dec 2009). They can't be linked to a product row, so they are dropped and counted.
    n = len(returns)
    returns = returns[returns["stock_code"].isin(set(df["stock_code"]))]
    _step(log, "drop returns of products never sold in the period", n, len(returns),
          "return lines only; the original sale is older than Dec 2009")

    missing_cust = int(df["customer_id"].isna().sum())
    log.append(
        {
            "rule": "keep sales with no customer ID as guest sales",
            "rows_before": len(df),
            "rows_after": len(df),
            "removed": 0,
            "note": f"{missing_cust:,} lines ({missing_cust / len(df):.1%}) are guest checkouts: counted in revenue, "
            "excluded from customer metrics",
        }
    )

    df["revenue"] = (df["quantity"] * df["unit_price"]).round(2)
    return CleanResult(sales=df.reset_index(drop=True), returns=returns.reset_index(drop=True), log=log)
