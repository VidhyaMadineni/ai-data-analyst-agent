from analyst.agent.tools import run_sql
from analyst.etl.clean import clean
from tests.conftest import make_raw


def rule(log, name):
    return next(r for r in log if r["rule"].startswith(name))


def test_each_cleaning_rule_counts_its_rows():
    log = clean(make_raw()).log
    assert rule(log, "drop exact duplicate")["removed"] == 1
    assert rule(log, "drop bad-debt")["removed"] == 1
    assert rule(log, "keep real products")["removed"] == 1          # POST
    assert rule(log, "move cancellations")["removed"] == 2
    assert rule(log, "drop returns of products never sold")["removed"] == 1
    assert rule(log, "drop zero/negative")["removed"] == 1


def test_clean_output():
    r = clean(make_raw())
    assert len(r.sales) == 7 and len(r.returns) == 1
    assert (r.sales["revenue"] == (r.sales["quantity"] * r.sales["unit_price"]).round(2)).all()
    assert "Ireland" in set(r.sales["country"])                       # EIRE renamed
    assert r.sales["description"].str.endswith(" ").sum() == 0       # trimmed
    assert set(r.sales["stock_code"]) == {"85123A", "22423", "84879"}  # 85123a merged into 85123A


def test_all_quality_checks_pass(warehouse):
    report = warehouse["report"]
    assert report["all_checks_passed"], [c for c in report["quality_checks"] if not c["passed"]]
    assert report["table_rows"]["fact_sales"] == 7
    assert report["table_rows"]["dim_customer"] == 2


def test_views_join_correctly(warehouse):
    r = run_sql("SELECT country, round(sum(revenue), 2) AS revenue FROM sales GROUP BY 1 ORDER BY 1",
                path=warehouse["path"])
    assert r.error is None
    got = dict(zip(r.df["country"], r.df["revenue"]))
    assert got == {"France": round(12 * 2.55 + 8 * 1.69, 2), "Ireland": 51.0,
                   "United Kingdom": round(8 * 2.55 + 2 * 12.75 + 32 * 1.69, 2)}


def test_guest_sales_have_no_customer(warehouse):
    r = run_sql("SELECT count(*) AS n FROM sales WHERE customer_id IS NULL", path=warehouse["path"])
    assert r.df["n"][0] == 1
