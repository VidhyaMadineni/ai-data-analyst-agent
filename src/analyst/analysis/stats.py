"""Statistics on the warehouse: hypothesis tests, a regression and RFM customer segments.

Each function returns plain numbers plus a one-line plain-English reading, so the dashboard and
the README can show "what the test says" next to the p-value.
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from analyst.etl.load import to_df

ORDERS_SQL = """
SELECT invoice_no, any_value(customer_id) AS customer_id, any_value(country) AS country,
       any_value(year) AS year, any_value(is_weekend) AS is_weekend,
       sum(revenue) AS order_value, sum(quantity) AS items
FROM sales GROUP BY invoice_no
"""


def orders() -> pd.DataFrame:
    return to_df(ORDERS_SQL)


def _two_group_test(a: pd.Series, b: pd.Series, name_a: str, name_b: str, metric: str) -> dict:
    """Welch t-test (means) + Mann-Whitney U (medians; robust to the heavy right skew of order values)."""
    t = stats.ttest_ind(a, b, equal_var=False)
    u = stats.mannwhitneyu(a, b, alternative="two-sided")
    diff = a.median() - b.median()
    significant = u.pvalue < 0.05
    reading = (f"Median {metric}: {name_a} {a.median():,.0f} vs {name_b} {b.median():,.0f}. "
               + (f"The difference ({diff:+,.0f}) is statistically significant (p={u.pvalue:.2g})."
                  if significant else f"No significant difference (p={u.pvalue:.2g})."))
    return {"test": f"{metric}: {name_a} vs {name_b}", "n_a": len(a), "n_b": len(b),
            "mean_a": a.mean(), "mean_b": b.mean(), "median_a": a.median(), "median_b": b.median(),
            "welch_t_p": t.pvalue, "mann_whitney_p": u.pvalue, "significant": significant, "reading": reading}


def hypothesis_tests(o: pd.DataFrame | None = None) -> list[dict]:
    o = orders() if o is None else o
    known = o[o["customer_id"].notna()]
    uk = known["country"] == "United Kingdom"
    return [
        _two_group_test(known.loc[~uk, "order_value"], known.loc[uk, "order_value"],
                        "international", "UK", "order value (GBP)"),
        _two_group_test(o.loc[o["year"] == 2011, "order_value"], o.loc[o["year"] == 2010, "order_value"],
                        "2011", "2010", "order value (GBP)"),
    ]


def order_value_regression(o: pd.DataFrame | None = None) -> dict:
    """log(order value) ~ log(items) + international + year: how much does each factor move order value?"""
    o = (orders() if o is None else o).query("year in (2010, 2011)").copy()
    o["log_value"] = np.log(o["order_value"])
    o["log_items"] = np.log(o["items"])
    o["international"] = (o["country"] != "United Kingdom").astype(int)
    o["y2011"] = (o["year"] == 2011).astype(int)
    m = smf.ols("log_value ~ log_items + international + y2011", data=o).fit()
    intl = (np.exp(m.params["international"]) - 1) * 100
    return {
        "r_squared": m.rsquared, "n": int(m.nobs),
        "coef": m.params.to_dict(), "p_values": m.pvalues.to_dict(),
        "reading": (f"Basket size explains {m.rsquared:.0%} of the variation in order value. "
                    f"With the same number of items, international orders are worth {intl:+.0f}% "
                    f"(p={m.pvalues['international']:.2g})."),
        "table": m.summary2().tables[1],
    }


def rfm_segments() -> pd.DataFrame:
    """Recency, Frequency, Monetary scores (1-5 quintiles) -> named segments."""
    df = to_df("""
        SELECT customer_id,
               date_diff('day', max(date), DATE '2011-12-10') AS recency_days,
               count(DISTINCT invoice_no)                     AS frequency,
               sum(revenue)                                   AS monetary
        FROM sales WHERE customer_id IS NOT NULL GROUP BY customer_id
        ORDER BY customer_id   -- fixed order so tied ranks (and segment counts) are the same every run
    """)
    df["R"] = pd.qcut(df["recency_days"].rank(method="first"), 5, labels=[5, 4, 3, 2, 1]).astype(int)
    df["F"] = pd.qcut(df["frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    df["M"] = pd.qcut(df["monetary"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)

    def name(r: pd.Series) -> str:
        if r.R >= 4 and r.F >= 4:
            return "Champions"
        if r.R >= 3 and r.F >= 3:
            return "Loyal"
        if r.R >= 4 and r.F <= 2:
            return "New / promising"
        if r.R <= 2 and r.F >= 3:
            return "At risk"
        if r.R <= 2 and r.F <= 2:
            return "Lost"
        return "Needs attention"

    df["segment"] = df.apply(name, axis=1)
    return df


def segment_summary(rfm: pd.DataFrame | None = None) -> pd.DataFrame:
    rfm = rfm_segments() if rfm is None else rfm
    g = rfm.groupby("segment").agg(customers=("customer_id", "count"), revenue=("monetary", "sum"),
                                   avg_orders=("frequency", "mean"), avg_recency_days=("recency_days", "mean"))
    g["revenue_share"] = g["revenue"] / g["revenue"].sum()
    return g.sort_values("revenue", ascending=False).reset_index()


if __name__ == "__main__":
    o = orders()
    for t in hypothesis_tests(o):
        print(t["reading"])
    print(order_value_regression(o)["reading"])
    print(segment_summary().round(2).to_string(index=False))
