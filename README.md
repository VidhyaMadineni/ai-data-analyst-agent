# AI Data Analyst Agent

Ask business questions in plain English and get answers backed by SQL, built on a retail sales warehouse with a dashboard, statistics and a sales forecast.

![CI](https://github.com/VidhyaMadineni/ai-data-analyst-agent/actions/workflows/ci.yml/badge.svg) [![Live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://vidhya-ai-data-analyst.streamlit.app/)

**Live demo: https://vidhya-ai-data-analyst.streamlit.app/**

> "Which 5 countries outside the UK brought in the most revenue?"
> → the agent writes a SQL query, a guardrail checks it is read-only, DuckDB runs it, and the agent explains the numbers it got back. The SQL is always shown.

![Ask your data](docs/ask.png)

## What it does

| Part | What's inside |
|---|---|
| **ETL pipeline** | 1,067,371 raw transactions → 8 counted cleaning rules → star-schema warehouse in DuckDB, plus 9 automated data-quality checks |
| **Dashboard** (Streamlit + Plotly) | KPIs, monthly revenue, top countries and products, weekday pattern |
| **Forecast** | Weekly revenue for the next 8 weeks. Three methods compared on a rolling backtest; the winner is used and its error is shown |
| **Statistics** | RFM customer segments, Mann-Whitney and Welch t-tests, OLS regression on order value |
| **AI agent** (LangGraph) | Question → SQL → guardrail → run → self-correct on errors (max 3 tries) → plain-English answer + chart. Declines questions the data can't answer |
| **MCP server** | The same read-only tools (`list_tables`, `describe_table`, `run_sql`), so any MCP client (Claude Desktop, Cursor, VS Code) can query the warehouse |
| **Evaluation** | 28 golden questions with reference SQL, scored automatically (`python -m analyst.evaluate` writes eval/RESULTS.md) |
| **Tests + CI** | 45 pytest tests (the agent is tested with a scripted fake LLM, so no API key is needed), ruff, GitHub Actions |

## Architecture

```
 UCI Online Retail II (1.07M rows)
        │  extract.py   Excel → Parquet (once)
        ▼
   clean.py   8 counted rules: duplicates, bad-debt rows, non-product codes (postage, fees), upper-case
        │     stock codes, cancellations → returns table, zero/negative qty or price, orphan returns, guests kept
        ▼
   load.py    DuckDB star schema + 9 quality checks (row counts, revenue reconciles to the penny,
        │     unique keys, no orphan facts) → data/quality_report.json
        ▼
 ┌─────────────────────────── warehouse.duckdb ───────────────────────────┐
 │ dim_date  dim_product  dim_customer  dim_country  fact_sales  fact_returns │
 │ views: sales, returns  (flat joins for analysts and the agent)          │
 └───────────────┬───────────────────────────────┬──────────────────────────┘
                 │                               │
   analysis/ forecast.py, stats.py        agent/  (LangGraph)
                 │                     write_sql ─► run_sql ─► explain
                 │                         ▲   error │
                 │                         └─────────┘ (max 3 tries)
                 ▼                               │
          Streamlit dashboard  ◄─────────────────┘      mcp_server.py (same tools over MCP)
```

### The agent graph (LangGraph)

1. **write_sql**: the LLM gets the schema, business notes and rules, and must reply in JSON: `{sql, chart, cannot_answer}`.
2. **run_sql**: guardrail check, then a read-only query. If it fails, the error text goes back to write_sql so the model can fix its own query.
3. **explain**: the LLM writes 2-4 sentences using **only** the returned rows.
4. **refuse**: for questions the data can't answer (profit, marketing spend), no SQL is run.

### Guardrail (three layers)

1. The SQL is parsed with **sqlglot**. Only one statement is allowed, and it must be a SELECT or WITH … SELECT.
2. File, network and settings functions (`read_csv`, `glob`, `ATTACH`, `COPY`, `PRAGMA`, `getenv`, …) are blocked, and only the warehouse tables are allowed. A `LIMIT 200` is added when missing.
3. DuckDB is opened **read-only** with `enable_external_access = false`.

The guardrail is covered by 27 tests ([tests/test_sql_guard.py](tests/test_sql_guard.py)).

## Findings from the data

- **Customers:** 1,463 "Champion" customers (25% of known customers) bring in **69% of revenue**. The "At risk" group bought often but has been silent for about a year, so it is the first win-back target.
- **International vs UK:** international orders have a higher median value than UK orders (£419 vs £299, Mann-Whitney p < 0.001). But the regression shows this is mostly **bigger baskets**: with the same number of items the difference is only about 4%.
- **Seasonality:** revenue peaks every November (Christmas stock for wholesalers), and the shop barely trades on Saturdays.
- **Forecasting:** a plain "same week last year" baseline is hard to beat. Adjusting it for recent growth gave the lowest backtest error (14.9% MAPE vs 15.8%); a trend + seasonality regression did not beat the baseline, so it isn't used.
- **Data quality:** 22.6% of sales lines have no customer ID (guest checkouts). They are counted in revenue but excluded from customer metrics. The quality checks caught 21 returns for products never sold in the period, and the agent evaluation caught 170 products split across upper/lower-case stock codes (85123A vs 85123a). Both became cleaning rules.

## Run it

```bash
git clone https://github.com/VidhyaMadineni/ai-data-analyst-agent
cd ai-data-analyst-agent
python -m venv .venv && .venv\Scripts\activate      # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements-dev.txt && pip install -e .

python -m analyst.etl.run                 # builds data/warehouse.duckdb in ~5 s and prints the quality checks
copy .env.example .env                    # add a FREE key: Groq or Google AI Studio (Gemini)
streamlit run app/streamlit_app.py        # dashboard + "Ask your data"

pytest -q                                 # 45 tests, no key needed
python -m analyst.evaluate                # agent accuracy on the 28 golden questions (needs a key)
python -m analyst.mcp_server              # MCP server over stdio
```

The dashboard works without a key; only "Ask your data" needs one. You can also paste a Groq key in the sidebar (kept only in that browser session).

### Use it from an MCP client (e.g. Claude Desktop)

```json
{
  "mcpServers": {
    "retail-warehouse": {
      "command": "C:/path/to/ai-data-analyst-agent/.venv/Scripts/python.exe",
      "args": ["-m", "analyst.mcp_server"]
    }
  }
}
```

### Docker

```bash
docker build -t ai-data-analyst-agent .
docker run -p 7860:7860 -e GROQ_API_KEY=... ai-data-analyst-agent
```

## Project layout

```
src/analyst/
  etl/        extract.py · clean.py · load.py · run.py
  analysis/   forecast.py · stats.py
  agent/      sql_guard.py · tools.py · prompts.py · llm.py · graph.py
  mcp_server.py · evaluate.py · config.py
app/streamlit_app.py
eval/questions.json · RESULTS.md
tests/        ETL, guardrail, agent (fake LLM), MCP server, evaluation scorer
```

## Limitations

- The data is 2009-2011 and the currency is GBP. There is no cost data, so the agent correctly refuses profit questions.
- The evaluation is 28 questions: enough to catch regressions, not a benchmark.
- Free-tier LLMs have rate limits, and model names get retired (they can be changed in `.env`).
- The forecast band comes from backtest errors, so it is a rough 80% range, not a guarantee.

## Data

[Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), UCI Machine Learning Repository (Chen, 2012), licensed **CC BY 4.0**. A Parquet copy of the raw file is included (6.9 MB) so the project builds offline.

## Tech

Python · pandas · DuckDB · SQL · sqlglot · statsmodels · SciPy · Streamlit · Plotly · LangGraph · LangChain · Gemini / Groq · MCP · pytest · ruff · GitHub Actions · Docker
