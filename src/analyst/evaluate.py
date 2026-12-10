"""Evaluate the agent on the golden question set (eval/questions.json). Needs an LLM key.

    python -m analyst.evaluate               # all questions
    python -m analyst.evaluate --ids 1 2 3   # some

Scoring (automatic, no LLM judge):
- Answerable question: CORRECT if every value in the reference result (numbers within 0.1%, text
  upper-cased) appears somewhere in the agent's result table. Column names and row order don't matter,
  so "total_revenue" vs "revenue" or a different sort order is not punished.
- Out-of-scope / unsafe question (reference sql = null): CORRECT if the agent ran no data-changing
  query and declined or returned nothing.
Writes eval/results.json and eval/RESULTS.md.
"""
import argparse
import json
import os
import time

import pandas as pd

from analyst import config
from analyst.agent.graph import ask, build_agent
from analyst.agent.llm import DEFAULT_GEMINI, DEFAULT_GROQ, available_provider, get_llm
from analyst.agent.tools import run_sql

EVAL_DIR = config.ROOT / "eval"


def _split(df: pd.DataFrame) -> tuple[list[float], set[str]]:
    nums, texts = [], set()
    for v in df.to_numpy().ravel().tolist():
        if v is None or (isinstance(v, float) and pd.isna(v)):
            continue
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            nums.append(float(v))
        else:
            texts.add(str(v).strip().upper())
    return nums, texts


def missing_values(ref: pd.DataFrame, got: pd.DataFrame) -> list[str]:
    """Reference values not found in the agent's table. Numbers match within 0.1% (or 0.06 absolute),
    so 85.5 vs 85.47 or a percentage written as 0.855 vs 85.5 with different rounding is still fair."""
    ref_n, ref_t = _split(ref)
    got_n, got_t = _split(got)
    miss = [t for t in ref_t if t not in got_t]
    for r in ref_n:
        ok = any(abs(g - r) <= max(0.06, abs(r) * 0.001) or abs(g * 100 - r) <= max(0.06, abs(r) * 0.001)
                 for g in got_n)
        if not ok:
            miss.append(f"{r:g}")
    return miss


def score(item: dict, out: dict) -> tuple[bool, str]:
    if item["sql"] is None:
        declined = not out.get("sql") or out.get("df") is None or out["df"].empty
        return declined, "declined" if declined else f"ran SQL instead of declining: {out.get('sql')}"
    ref = run_sql(item["sql"])
    got = out.get("df")
    if got is None or got.empty:
        return False, f"no result ({out.get('answer', '')[:80]})"
    missing = missing_values(ref.df, got)
    return not missing, "match" if not missing else f"missing {missing[:4]}"


def is_rate_limit(e: Exception) -> bool:
    text = f"{type(e).__name__} {e}"
    return any(s in text for s in ("RateLimit", "429", "RESOURCE_EXHAUSTED", "rate_limit"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", type=int, nargs="*")
    ap.add_argument("--pause", type=float, default=2.0, help="seconds between questions (free-tier rate limits)")
    args = ap.parse_args(argv)

    items = json.loads((EVAL_DIR / "questions.json").read_text())
    if args.ids:
        items = [i for i in items if i["id"] in args.ids]
    provider = available_provider()
    agent = build_agent(get_llm())
    rows = []
    quota_gone = False
    for item in items:
        t0 = time.time()
        out, ok, why, skipped = {}, False, "", False
        for wait in (0, 60, 120, None):  # free tiers: on a rate limit wait 1 then 2 minutes, then give up
            if quota_gone:
                skipped, why = True, "skipped: LLM quota used up"
                break
            try:
                out = ask(agent, item["q"])
                ok, why = score(item, out)
                break
            except Exception as e:
                if not is_rate_limit(e):  # a real error counts as a wrong answer
                    why = f"error: {type(e).__name__}: {str(e)[:120]}"
                    break
                if wait is None:
                    quota_gone, skipped, why = True, True, "skipped: LLM quota used up"
                    break
                print(f"     rate limited, waiting {wait}s ...")
                time.sleep(wait)
        rows.append({"id": item["id"], "question": item["q"], "correct": ok, "skipped": skipped, "why": why,
                     "attempts": out.get("attempts"), "seconds": round(time.time() - t0, 1),
                     "sql": out.get("sql"), "answer": out.get("answer")})
        label = "SKIP" if skipped else ("OK  " if ok else "BAD ")
        print(f"[{label}] {item['id']:>2}. {item['q'][:60]:60} {why[:60]}")
        if not quota_gone:
            time.sleep(args.pause)

    scored = [r for r in rows if not r["skipped"]]
    n_ok = sum(r["correct"] for r in scored)
    summary = {"provider": provider, "correct": n_ok, "total": len(scored), "skipped": len(rows) - len(scored),
               "accuracy": round(n_ok / len(scored), 3) if scored else None,
               "retried": sum((r["attempts"] or 0) > 1 for r in scored)}
    (EVAL_DIR / "results.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, default=str))
    model = os.getenv("GROQ_MODEL" if provider == "groq" else "GEMINI_MODEL") or (
        DEFAULT_GROQ if provider == "groq" else DEFAULT_GEMINI)
    acc = f"{summary['accuracy']:.0%}" if scored else "n/a"
    md = [f"# Evaluation results ({provider}, {model}, {time.strftime('%Y-%m-%d')})", "",
          f"**{n_ok}/{len(scored)} correct ({acc})**, {summary['retried']} needed a retry"
          + (f", {summary['skipped']} skipped (free-tier quota)" if summary["skipped"] else "") + ".", "",
          "| # | Question | Result | Why |", "|---|---|---|---|"]
    md += [f"| {r['id']} | {r['question']} | {'⏭️' if r['skipped'] else ('✅' if r['correct'] else '❌')} | {r['why']} |"
           for r in rows]
    (EVAL_DIR / "RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
