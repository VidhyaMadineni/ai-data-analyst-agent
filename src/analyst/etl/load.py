"""Step 3 (Load): build a star-schema warehouse in DuckDB and run data-quality checks.

Star schema = one fact table of sales lines surrounded by small dimension tables:

    dim_date ─┐
    dim_product ─┼── fact_sales (one row per invoice line)   fact_returns (one row per returned line)
    dim_customer ─┤
    dim_country ─┘

Two flat views (`sales`, `returns`) join everything back together; the AI agent queries those
because they are easier to write correct SQL against.
"""
import json

import duckdb
import pandas as pd

from analyst.config import QUALITY_REPORT, WAREHOUSE
from analyst.etl.clean import CleanResult

SCHEMA_SQL = """
CREATE OR REPLACE TABLE dim_date AS
SELECT
    CAST(strftime(d, '%Y%m%d') AS INTEGER) AS date_key,
    CAST(d AS DATE)                         AS date,
    year(d)                                 AS year,
    quarter(d)                              AS quarter,
    month(d)                                AS month,
    strftime(d, '%B')                       AS month_name,
    CAST(strftime(d, '%Y-%m') AS VARCHAR)   AS year_month,
    weekofyear(d)                           AS week_of_year,
    dayname(d)                              AS day_name,
    isodow(d)                               AS day_of_week,
    isodow(d) IN (6, 7)                     AS is_weekend
FROM generate_series(DATE '2009-12-01', DATE '2011-12-31', INTERVAL 1 DAY) t(d);

CREATE OR REPLACE TABLE dim_country AS
SELECT row_number() OVER (ORDER BY country) AS country_key, country
FROM (SELECT DISTINCT coalesce(country, 'Unknown') AS country FROM stg_sales);

CREATE OR REPLACE TABLE dim_product AS
WITH named AS (   -- the same stock code is sometimes typed with different descriptions: keep the most used one
    SELECT stock_code, description, count(*) AS n,
           row_number() OVER (PARTITION BY stock_code ORDER BY count(*) DESC, description) AS rk
    FROM stg_sales WHERE description IS NOT NULL GROUP BY stock_code, description
)
SELECT row_number() OVER (ORDER BY s.stock_code) AS product_key,
       s.stock_code,
       coalesce(n.description, 'UNKNOWN')        AS description,
       round(median(s.unit_price), 2)            AS typical_unit_price,
       CAST(min(s.invoice_ts) AS DATE)           AS first_sold,
       CAST(max(s.invoice_ts) AS DATE)           AS last_sold
FROM stg_sales s LEFT JOIN named n ON n.stock_code = s.stock_code AND n.rk = 1
GROUP BY s.stock_code, n.description;

CREATE OR REPLACE TABLE dim_customer AS
WITH home AS (   -- a customer's country = where most of their invoices were shipped
    SELECT customer_id, country,
           row_number() OVER (PARTITION BY customer_id ORDER BY count(*) DESC, country) AS rk
    FROM stg_sales WHERE customer_id IS NOT NULL GROUP BY customer_id, country
)
SELECT row_number() OVER (ORDER BY s.customer_id) AS customer_key,
       s.customer_id,
       coalesce(h.country, 'Unknown')            AS home_country,
       CAST(min(s.invoice_ts) AS DATE)           AS first_purchase,
       CAST(max(s.invoice_ts) AS DATE)           AS last_purchase,
       count(DISTINCT s.invoice_no)              AS lifetime_orders,
       round(sum(s.revenue), 2)                  AS lifetime_revenue
FROM stg_sales s LEFT JOIN home h ON h.customer_id = s.customer_id AND h.rk = 1
WHERE s.customer_id IS NOT NULL
GROUP BY s.customer_id, h.country;

CREATE OR REPLACE TABLE fact_sales AS
SELECT s.invoice_no,
       CAST(strftime(s.invoice_ts, '%Y%m%d') AS INTEGER) AS date_key,
       s.invoice_ts,
       p.product_key,
       c.customer_key,                 -- NULL = guest checkout
       k.country_key,
       s.quantity,
       s.unit_price,
       s.revenue
FROM stg_sales s
JOIN dim_product p ON p.stock_code = s.stock_code
JOIN dim_country k ON k.country = coalesce(s.country, 'Unknown')
LEFT JOIN dim_customer c ON c.customer_id = s.customer_id;

CREATE OR REPLACE TABLE fact_returns AS
SELECT r.invoice_no,
       CAST(strftime(r.invoice_ts, '%Y%m%d') AS INTEGER) AS date_key,
       r.invoice_ts,
       p.product_key,
       c.customer_key,
       k.country_key,
       r.quantity AS quantity_returned,
       r.unit_price,
       r.refund
FROM stg_returns r
JOIN dim_product p ON p.stock_code = r.stock_code
LEFT JOIN dim_country k ON k.country = coalesce(r.country, 'Unknown')
LEFT JOIN dim_customer c ON c.customer_id = r.customer_id;

CREATE OR REPLACE VIEW sales AS
SELECT f.invoice_no, f.invoice_ts, d.date, d.year, d.quarter, d.month, d.month_name, d.year_month,
       d.day_name, d.is_weekend, p.stock_code, p.description AS product, cu.customer_id,
       k.country, f.quantity, f.unit_price, f.revenue
FROM fact_sales f
JOIN dim_date d ON d.date_key = f.date_key
JOIN dim_product p ON p.product_key = f.product_key
JOIN dim_country k ON k.country_key = f.country_key
LEFT JOIN dim_customer cu ON cu.customer_key = f.customer_key;

CREATE OR REPLACE VIEW returns AS
SELECT f.invoice_no, f.invoice_ts, d.date, d.year, d.month, d.year_month, p.stock_code,
       p.description AS product, cu.customer_id, k.country, f.quantity_returned, f.unit_price, f.refund
FROM fact_returns f
JOIN dim_date d ON d.date_key = f.date_key
JOIN dim_product p ON p.product_key = f.product_key
LEFT JOIN dim_country k ON k.country_key = f.country_key
LEFT JOIN dim_customer cu ON cu.customer_key = f.customer_key;
"""

# Each check returns one number; the expected value decides pass/fail.
CHECKS = {
    "fact_sales rows = cleaned sales rows": ("SELECT count(*) FROM fact_sales", "stg_sales_rows"),
    "fact_returns rows = cleaned return rows": ("SELECT count(*) FROM fact_returns", "stg_returns_rows"),
    "revenue reconciles to cleaned data (pence)": ("SELECT round(sum(revenue) * 100) FROM fact_sales", "stg_revenue_pence"),
    "no sales line without a product": ("SELECT count(*) FROM fact_sales WHERE product_key IS NULL", 0),
    "no sales line without a date in dim_date": (
        "SELECT count(*) FROM fact_sales f LEFT JOIN dim_date d USING (date_key) WHERE d.date IS NULL", 0),
    "stock codes unique in dim_product": ("SELECT count(*) - count(DISTINCT stock_code) FROM dim_product", 0),
    "customer ids unique in dim_customer": ("SELECT count(*) - count(DISTINCT customer_id) FROM dim_customer", 0),
    "no negative quantity or price in sales": (
        "SELECT count(*) FROM fact_sales WHERE quantity <= 0 OR unit_price <= 0", 0),
    "sales view row count = fact_sales": ("SELECT (SELECT count(*) FROM sales) - (SELECT count(*) FROM fact_sales)", 0),
}


def load(result: CleanResult, path=WAREHOUSE, report_path=QUALITY_REPORT) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    con = duckdb.connect(str(path))
    stg_sales = result.sales  # noqa: F841  (DuckDB reads local DataFrames by variable name)
    stg_returns = result.returns  # noqa: F841
    con.execute("CREATE TABLE stg_sales AS SELECT * FROM stg_sales")
    con.execute("CREATE TABLE stg_returns AS SELECT * FROM stg_returns")
    con.execute(SCHEMA_SQL)

    expected = {
        "stg_sales_rows": len(result.sales),
        "stg_returns_rows": len(result.returns),
        "stg_revenue_pence": round(float(result.sales["revenue"].sum()) * 100),
    }
    checks = []
    for name, (sql, want) in CHECKS.items():
        want_val = expected[want] if isinstance(want, str) else want
        got = con.execute(sql).fetchone()[0]
        checks.append({"check": name, "expected": want_val, "got": got, "passed": abs(got - want_val) <= 0})

    con.execute("DROP TABLE stg_sales; DROP TABLE stg_returns;")
    tables = {t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
              for t in ["dim_date", "dim_country", "dim_product", "dim_customer", "fact_sales", "fact_returns"]}
    con.close()

    report = {"cleaning_rules": result.log, "quality_checks": checks, "table_rows": tables,
              "all_checks_passed": all(c["passed"] for c in checks)}
    report_path.write_text(json.dumps(report, indent=2, default=str))
    return report


def summary(report: dict) -> str:
    lines = ["Cleaning rules:"]
    for r in report["cleaning_rules"]:
        lines.append(f"  - {r['rule']}: removed {r['removed']:,} ({r['note']})")
    lines.append("Quality checks:")
    for c in report["quality_checks"]:
        lines.append(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['check']} (expected {c['expected']}, got {c['got']})")
    lines.append("Tables: " + ", ".join(f"{k}={v:,}" for k, v in report["table_rows"].items()))
    return "\n".join(lines)


def read_only(path=WAREHOUSE) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(path), read_only=True)


def to_df(sql: str, path=WAREHOUSE) -> pd.DataFrame:
    with read_only(path) as con:
        return con.execute(sql).df()
