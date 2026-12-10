import pytest

from analyst.agent.sql_guard import UnsafeSQL, check

SAFE = [
    "SELECT country, sum(revenue) AS r FROM sales GROUP BY 1 ORDER BY 2 DESC",
    "WITH m AS (SELECT year_month, sum(revenue) r FROM sales GROUP BY 1) SELECT * FROM m ORDER BY 1",
    "SELECT product FROM sales WHERE product = 'SET OF 3 CAKE TINS' LIMIT 1",
    "SELECT s.product, r.refund FROM sales s JOIN returns r USING (invoice_no) LIMIT 5",
    "select count(distinct customer_id) from sales where year = 2011;",
]

UNSAFE = [
    "DROP TABLE sales",
    "DELETE FROM sales",
    "UPDATE sales SET revenue = 0",
    "INSERT INTO sales VALUES (1)",
    "CREATE TABLE x AS SELECT 1",
    "SELECT 1; DELETE FROM sales",
    "SELECT * FROM read_csv('C:/secret.csv')",
    "SELECT * FROM read_parquet('x.parquet')",
    "SELECT * FROM 'C:/secret.csv'",
    "SELECT * FROM range(10)",
    "SELECT * FROM glob('*')",
    "SELECT getenv('HOME')",
    "SELECT current_setting('threads')",
    "ATTACH 'other.db'",
    "COPY sales TO 'out.csv'",
    "PRAGMA show_tables",
    "SET threads = 1",
    "SELECT * FROM secrets",
    "INSTALL httpfs",
    "",
]


@pytest.mark.parametrize("sql", SAFE)
def test_safe_queries_pass(sql):
    assert check(sql).upper().startswith(("SELECT", "WITH"))


@pytest.mark.parametrize("sql", UNSAFE)
def test_unsafe_queries_blocked(sql):
    with pytest.raises(UnsafeSQL):
        check(sql)


def test_limit_added_when_missing():
    assert "LIMIT 200" in check("SELECT * FROM sales")


def test_existing_limit_kept():
    out = check("SELECT * FROM sales LIMIT 5")
    assert "LIMIT 5" in out and "LIMIT 200" not in out
