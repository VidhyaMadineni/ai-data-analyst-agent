"""Weekly revenue forecast: three candidate methods, a rolling backtest, and the winner.

Data runs 1 Dec 2009 - 9 Dec 2011 (102 full trading weeks). Partial first/last weeks and the
Christmas-closure weeks (zero sales) are left out of training.

Candidates (all simple enough to explain in an interview):
  1. seasonal_naive   next week = the same week last year
  2. seasonal_growth  same week last year x recent growth (last 8 weeks vs the same 8 weeks a year earlier)
  3. fourier_trend    regression: log(revenue) = trend + yearly seasonality (sine/cosine terms)

Rolling backtest: 6 times over the last 24 weeks we pretend "today" is an earlier week, forecast the
next 4 weeks, and measure the error (MAPE). The method with the lowest average error is used for the
real forecast. Its 80% band comes from its own backtest errors, not from a formula.

Finding on this data: the plain "same week last year" baseline beats the fancier regression; adding
the recent growth factor helps a little. A model is only worth using if it beats the baseline.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm

from analyst.etl.load import to_df

FOURIER_ORDER = 2
GROWTH_WEEKS = 8
BACKTEST_WEEKS, STEP, HORIZON = 24, 4, 4
YEAR = pd.Timedelta(weeks=52)


@dataclass
class ForecastResult:
    history: pd.Series        # weekly revenue (full trading weeks)
    scores: pd.DataFrame      # method, backtest MAPE (%), chosen
    backtest: pd.DataFrame    # week, actual, <method columns> for the last backtest windows
    method: str
    forecast: pd.DataFrame    # week, forecast, low, high (80% band)


def weekly_revenue() -> pd.Series:
    df = to_df("""
        SELECT date_trunc('week', invoice_ts) AS week, sum(revenue) AS revenue
        FROM fact_sales GROUP BY 1 ORDER BY 1
    """)
    s = df.set_index("week")["revenue"].asfreq("W-MON").fillna(0)
    s = s[(s.index > s.index.min()) & (s.index < s.index.max())]   # partial first and last weeks
    return s[s > 0]                                                 # Christmas closure weeks


def _last_year(s: pd.Series, weeks: pd.DatetimeIndex) -> np.ndarray:
    ly = s.copy()
    ly.index = ly.index + YEAR
    return ly.reindex(weeks, method="nearest", tolerance=pd.Timedelta(days=3)).to_numpy(dtype=float)


def seasonal_naive(s, train, weeks):
    return _last_year(s, weeks)


def seasonal_growth(s, train, weeks):
    recent = train[-GROWTH_WEEKS:]
    year_ago = _last_year(s, recent.index)
    ok = ~np.isnan(year_ago)
    growth = recent.to_numpy()[ok].sum() / year_ago[ok].sum()
    return _last_year(s, weeks) * growth


def _fourier_X(index, start):
    doy = index.day_of_year.to_numpy() / 365.25
    X = pd.DataFrame({"trend": (index - start).days / 7.0}, index=index)
    for k in range(1, FOURIER_ORDER + 1):
        X[f"sin{k}"], X[f"cos{k}"] = np.sin(2 * np.pi * k * doy), np.cos(2 * np.pi * k * doy)
    return sm.add_constant(X, has_constant="add")


def fourier_trend(s, train, weeks):
    start = train.index.min()
    m = sm.OLS(np.log(train), _fourier_X(train.index, start)).fit()
    return np.exp(m.predict(_fourier_X(weeks, start)).to_numpy())


METHODS = {"seasonal_naive": seasonal_naive, "seasonal_growth": seasonal_growth, "fourier_trend": fourier_trend}


def mape(actual, pred) -> float:
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    ok = ~np.isnan(pred)
    return float(np.mean(np.abs((actual[ok] - pred[ok]) / actual[ok])) * 100)


def rolling_backtest(s: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    rows, errors = [], {m: [] for m in METHODS}
    pct_errors = {m: [] for m in METHODS}
    for end in range(len(s) - BACKTEST_WEEKS, len(s) - HORIZON + 1, STEP):
        train, test = s[:end], s[end:end + HORIZON]
        row = pd.DataFrame({"week": test.index, "actual": test.to_numpy()})
        for name, fn in METHODS.items():
            pred = fn(s, train, test.index)
            row[name] = pred
            errors[name].append(mape(test, pred))
            pct_errors[name].extend(((test.to_numpy() - pred) / pred)[~np.isnan(pred)])
        rows.append(row)
    scores = pd.DataFrame({"method": list(METHODS), "backtest_mape": [np.mean(errors[m]) for m in METHODS]})
    scores = scores.sort_values("backtest_mape").reset_index(drop=True)
    scores["chosen"] = scores.index == 0
    return scores, pd.concat(rows, ignore_index=True), pct_errors


def run(horizon: int = 8) -> ForecastResult:
    s = weekly_revenue()
    scores, backtest, pct_errors = rolling_backtest(s)
    method = scores.loc[0, "method"]
    future = pd.date_range(s.index.max() + pd.Timedelta(weeks=1), periods=horizon, freq="W-MON")
    point = METHODS[method](s, s, future)
    lo_q, hi_q = np.quantile(pct_errors[method], [0.1, 0.9])
    fc = pd.DataFrame({"week": future, "forecast": point, "low": point * (1 + lo_q), "high": point * (1 + hi_q)})
    fc["note"] = np.where(np.isnan(point), "shop was closed this week last year", "")
    return ForecastResult(s, scores, backtest, method, fc)


if __name__ == "__main__":
    r = run()
    print(r.scores.round(1).to_string(index=False))
    print(f"Chosen: {r.method}")
    print(r.forecast.to_string(index=False, float_format=lambda v: f"{v:,.0f}"))
