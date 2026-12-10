"""Streamlit app: dashboard, forecast, customer segments, data quality, and the "Ask your data" agent.

    streamlit run app/streamlit_app.py
"""
import json
import os
import sys
from pathlib import Path

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Make `src/` importable when the package isn't pip-installed (e.g. Streamlit Community Cloud).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from analyst import config  # noqa: E402
from analyst.etl.load import to_df  # noqa: E402

st.set_page_config(page_title="AI Data Analyst Agent", page_icon="📊", layout="wide")

# Validated categorical palette (colorblind-checked); one hue per role, used consistently.
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9c9c9c"


def ensure_warehouse() -> None:
    if not config.WAREHOUSE.exists():
        from analyst.etl.run import main as run_etl
        with st.spinner("First run: building the warehouse from the raw data (about 10 seconds)..."):
            run_etl()


ensure_warehouse()


@st.cache_data(show_spinner=False)
def q(sql: str):
    return to_df(sql)


@st.cache_data(show_spinner=False)
def forecast_result():
    from analyst.analysis import forecast
    return forecast.run()


@st.cache_data(show_spinner=False)
def stats_results():
    from analyst.analysis import stats
    o = stats.orders()
    reg = stats.order_value_regression(o)
    reg.pop("table", None)
    return stats.hypothesis_tests(o), reg, stats.segment_summary()


def gbp(v: float) -> str:
    return f"£{v / 1e6:,.2f}M" if abs(v) >= 1e6 else f"£{v:,.0f}"


def style(fig, height=340):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified",
                      legend=dict(orientation="h", y=1.12, x=0))
    fig.update_xaxes(showgrid=False)
    return fig


st.title("📊 AI Data Analyst Agent")
st.caption("UK online gift retailer, Dec 2009 - Dec 2011 · 1.0M sales lines · "
           "[UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (CC BY 4.0)")

tab_ask, tab_overview, tab_forecast, tab_customers, tab_quality = st.tabs(
    ["💬 Ask your data", "📈 Overview", "🔮 Forecast", "👥 Customers & stats", "✅ Data quality"])

# ---------------------------------------------------------------- Overview
with tab_overview:
    years = st.segmented_control("Year", ["All", "2010", "2011"], default="All")
    where = "" if years in (None, "All") else f"WHERE year = {int(years)}"
    k = q(f"""SELECT sum(revenue) rev, count(DISTINCT invoice_no) orders, count(DISTINCT customer_id) customers
              FROM sales {where}""").iloc[0]
    refunds = q(f"SELECT coalesce(sum(refund), 0) r FROM returns {where}").iloc[0]["r"]
    c = st.columns(5)
    c[0].metric("Revenue", gbp(k.rev))
    c[1].metric("Orders", f"{int(k.orders):,}")
    c[2].metric("Customers", f"{int(k.customers):,}")
    c[3].metric("Avg order value", gbp(k.rev / k.orders))
    c[4].metric("Refunded (returns)", f"{refunds / k.rev:.1%}", help=f"{gbp(refunds)} refunded")

    m = q(f"SELECT year_month AS month, sum(revenue) AS revenue FROM sales {where} GROUP BY 1 ORDER BY 1")
    fig = px.line(m, x="month", y="revenue", markers=True, title="Monthly revenue (Dec 2011 = 9 days only)",
                  color_discrete_sequence=[BLUE])
    fig.update_traces(line_width=2, marker_size=8, hovertemplate="%{x}: £%{y:,.0f}<extra></extra>")
    st.plotly_chart(style(fig), use_container_width=True)

    left, right = st.columns(2)
    countries = q(f"""SELECT country, sum(revenue) revenue FROM sales {where + (' AND' if where else 'WHERE')}
                      country <> 'United Kingdom' GROUP BY 1 ORDER BY 2 DESC LIMIT 10""")
    fig = px.bar(countries, x="revenue", y="country", orientation="h", color_discrete_sequence=[BLUE],
                 title="Top 10 countries outside the UK")
    fig.update_layout(yaxis=dict(autorange="reversed", title=None))
    fig.update_traces(hovertemplate="%{y}: £%{x:,.0f}<extra></extra>")
    left.plotly_chart(style(fig, 380), use_container_width=True)

    products = q(f"SELECT product, sum(revenue) revenue FROM sales {where} GROUP BY 1 ORDER BY 2 DESC LIMIT 10")
    fig = px.bar(products, x="revenue", y="product", orientation="h", color_discrete_sequence=[BLUE],
                 title="Top 10 products by revenue")
    fig.update_layout(yaxis=dict(autorange="reversed", title=None))
    fig.update_traces(hovertemplate="%{y}: £%{x:,.0f}<extra></extra>")
    right.plotly_chart(style(fig, 380), use_container_width=True)

    dow = q(f"""SELECT day_name AS day, any_value(dayofweek(date)) d, count(DISTINCT invoice_no) AS orders
                FROM sales {where} GROUP BY 1 ORDER BY 2""")
    fig = px.bar(dow, x="day", y="orders", color_discrete_sequence=[BLUE],
                 title="Orders by weekday (the shop barely trades on Saturdays)")
    st.plotly_chart(style(fig, 300), use_container_width=True)

# ---------------------------------------------------------------- Forecast
with tab_forecast:
    r = forecast_result()
    st.subheader("Weekly revenue: next 8 weeks")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=r.history.index, y=r.history.values, name="Actual", line=dict(color=BLUE, width=2)))
    fc = r.forecast.dropna(subset=["forecast"])
    fig.add_trace(go.Scatter(x=list(fc.week) + list(fc.week[::-1]), y=list(fc.high) + list(fc.low[::-1]),
                             fill="toself", fillcolor="rgba(244,114,48,0.18)", line=dict(width=0), mode="lines",
                             name="80% range", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fc.week, y=fc.forecast, name="Forecast", line=dict(color=ORANGE, width=2, dash="dot"),
                             mode="lines+markers", marker_size=8))
    fig.update_traces(hovertemplate="£%{y:,.0f}")
    st.plotly_chart(style(fig, 420), use_container_width=True)

    a, b = st.columns([1, 1])
    with a:
        st.markdown(f"**Method used: `{r.method}`** (lowest error in a rolling backtest)")
        scores = r.scores.rename(columns={"backtest_mape": "avg error % (MAPE)"})
        st.dataframe(scores, hide_index=True, use_container_width=True,
                     column_config={"avg error % (MAPE)": st.column_config.NumberColumn(format="%.1f")})
        st.caption("Backtest: 6 times over the last 24 weeks, pretend it's an earlier week, forecast 4 weeks "
                   "ahead, measure the error. Finding: the simple 'same week last year' baseline is hard to beat; "
                   "adjusting it for recent growth helps a little, a regression doesn't.")
    with b:
        show = r.forecast.copy()
        show["week"] = show["week"].dt.strftime("%d %b %Y")
        st.dataframe(show, hide_index=True, use_container_width=True, column_config={
            c: st.column_config.NumberColumn(format="£%,.0f") for c in ["forecast", "low", "high"]})

# ---------------------------------------------------------------- Customers & stats
with tab_customers:
    tests, reg, seg = stats_results()
    st.subheader("RFM customer segments")
    st.caption("Each customer scored 1-5 on Recency (days since last order), Frequency (orders) and "
               "Monetary (spend), then grouped.")
    seg_chart, seg_table = st.columns([3, 2])
    fig = px.bar(seg, x="segment", y="revenue_share", color_discrete_sequence=[BLUE],
                 title="Share of revenue by segment", hover_data={"customers": True},
                 labels={"revenue_share": "share of revenue", "segment": ""})
    fig.update_layout(yaxis_tickformat=".0%")
    seg_chart.plotly_chart(style(fig), use_container_width=True)
    seg_table.dataframe(seg, hide_index=True, use_container_width=True, column_config={
        "revenue": st.column_config.NumberColumn(format="£%,.0f"),
        "revenue_share": st.column_config.NumberColumn("share", format="%.2f"),
        "avg_orders": st.column_config.NumberColumn(format="%.1f"),
        "avg_recency_days": st.column_config.NumberColumn("recency (days)", format="%.0f")})
    champs = seg.set_index("segment").loc["Champions"]
    st.info(f"**Insight:** {champs.customers:,.0f} 'Champion' customers bring in {champs.revenue_share:.0%} of revenue. "
            f"The 'At risk' group (used to buy often, silent for about a year) is the first win-back target.")

    st.subheader("Hypothesis tests")
    for t in tests:
        st.markdown(f"- **{t['test']}**: {t['reading']} "
                    f"<span style='color:{GRAY}'>(Welch t-test p={t['welch_t_p']:.2g}, "
                    f"Mann-Whitney p={t['mann_whitney_p']:.2g}, n={t['n_a']:,} vs {t['n_b']:,})</span>",
                    unsafe_allow_html=True)
    st.caption("Order values are heavily skewed (a few huge wholesale orders), so the Mann-Whitney test on medians "
               "is the main one; the t-test on means is shown for comparison. With 40k+ orders even tiny "
               "differences are 'significant': look at the size of the difference, not just p.")
    st.subheader("Regression: what drives order value?")
    st.markdown(f"`log(order value) ~ log(items) + international + year 2011` · R² = {reg['r_squared']:.2f} · "
                f"n = {reg['n']:,}\n\n{reg['reading']}")

# ---------------------------------------------------------------- Data quality
with tab_quality:
    report = json.loads(config.QUALITY_REPORT.read_text())
    st.subheader("Cleaning rules (raw 1,067,371 rows → warehouse)")
    st.dataframe(report["cleaning_rules"], hide_index=True, use_container_width=True)
    st.subheader(f"Quality checks: {'all passed ✅' if report['all_checks_passed'] else 'FAILURES ❌'}")
    st.dataframe(report["quality_checks"], hide_index=True, use_container_width=True)
    st.subheader("Star schema")
    st.code("""dim_date ─────┐
dim_product ──┼──► fact_sales   (1 row per invoice line)      views: sales, returns
dim_customer ─┤    fact_returns (1 row per returned line)     (flat joins for analysts and the agent)
dim_country ──┘""", language=None)
    st.json(report["table_rows"])

# ---------------------------------------------------------------- Ask your data
with tab_ask:
    from analyst.agent.graph import ask, build_agent
    from analyst.agent.llm import NoLLMConfigured, available_provider, get_llm

    with st.sidebar:
        st.header("LLM")
        provider = available_provider()
        if provider:
            st.success(f"Using {provider} (free tier)")
        else:
            st.warning("No API key on the server. Paste a free key to try the agent (kept only in this session).")
            key = st.text_input("Groq API key (console.groq.com)", type="password")
            if key:
                os.environ["GROQ_API_KEY"] = key
                provider = "groq"
        st.markdown("**How it works**\n1. LLM writes one SQL SELECT\n2. Guardrail checks it (read-only, "
                    "allowed tables, row limit)\n3. DuckDB runs it read-only\n4. On error the LLM fixes its query "
                    "(max 3 tries)\n5. LLM explains only the returned numbers")

    st.subheader("Ask a question about the sales data")
    examples = ["Which 5 countries outside the UK spent the most?", "Show monthly revenue for 2011",
                "Who are the top 3 customers by total spend?", "Which product was returned the most?",
                "What was our profit margin?"]
    cols = st.columns(len(examples))
    pressed = [c.button(e, use_container_width=True) for c, e in zip(cols, examples)]  # draw every button
    clicked = next((e for e, p in zip(examples, pressed) if p), None)
    question = st.chat_input("e.g. What share of revenue came from guest checkouts?") or clicked

    if "history" not in st.session_state:
        st.session_state.history = []

    if question:
        try:
            agent = build_agent(get_llm(provider))
            with st.spinner("Thinking: writing SQL, checking it, running it..."):
                out = ask(agent, question)
            st.session_state.history.insert(0, (question, out))
        except NoLLMConfigured:
            st.warning("The AI agent needs an LLM key, and none is set on this server right now. "
                       "Paste a free Groq key in the sidebar (console.groq.com → API Keys) to try it; "
                       "it stays only in your browser session. The Overview, Forecast, Customers and "
                       "Data quality tabs work without a key.")
        except Exception as e:  # provider rate limit / network
            st.error(f"The LLM call failed: {type(e).__name__}: {str(e)[:200]}")

    for qtext, out in st.session_state.history:
        with st.container(border=True):
            st.markdown(f"**You:** {qtext}")
            st.markdown(out.get("answer", ""))
            df = out.get("df")
            chart = out.get("chart") or {}
            if df is not None and not df.empty:
                x, y = chart.get("x"), chart.get("y")
                if chart.get("type") in ("bar", "line") and x in df.columns and y in df.columns and len(df) > 1:
                    plot = px.bar if chart["type"] == "bar" else px.line
                    fig = plot(df, x=x, y=y, color_discrete_sequence=[BLUE])
                    st.plotly_chart(style(fig, 300), use_container_width=True)
                st.dataframe(df, hide_index=True, use_container_width=True)
            if out.get("sql"):
                with st.expander("SQL and steps"):
                    st.code(out["sql"], language="sql")
                    st.caption(" → ".join(out.get("steps", [])))
