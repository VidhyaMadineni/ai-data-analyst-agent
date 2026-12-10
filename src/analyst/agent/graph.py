"""The agent as a LangGraph state machine.

        ┌──────────────┐  guardrail or DB error (max 3 tries)
        ▼              │
  [write_sql] ──► [run_sql] ──► [explain] ──► END
        │
        └── question can't be answered from the data ──► END (polite refusal, no SQL run)

write_sql : LLM turns the question (+ schema) into one SELECT and a chart suggestion.
run_sql   : guardrail check + read-only execution (tools.run_sql). On error the error text goes back
            to write_sql so the LLM can fix its own query.
explain   : LLM writes a short answer using only the returned rows.
"""
import json
import re
from typing import Any, TypedDict

import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from analyst.agent import prompts, tools

MAX_ATTEMPTS = 3


class AgentState(TypedDict, total=False):
    question: str
    sql: str | None
    chart: dict
    cannot_answer: str
    error: str | None
    attempts: int
    df: pd.DataFrame
    answer: str
    steps: list[str]


def parse_json(text: str) -> dict:
    """LLMs sometimes wrap JSON in ```json fences or add a sentence; take the first {...} block."""
    text = re.sub(r"```(?:json)?", "", text)
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object in model reply: {text[:200]}")
    return json.loads(match.group(0))


def _content(msg: Any) -> str:
    c = getattr(msg, "content", msg)
    if isinstance(c, list):  # some providers return a list of content parts
        c = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
    return str(c)


def build_agent(llm, db_path=None):
    db_kwargs = {"path": db_path} if db_path else {}
    system = prompts.SQL_SYSTEM.format(data_notes=tools.DATA_NOTES, tables=tools.list_tables())

    def write_sql(state: AgentState) -> AgentState:
        attempts = state.get("attempts", 0) + 1
        messages = [SystemMessage(system), HumanMessage(state["question"])]
        if state.get("error"):
            messages.append(HumanMessage(prompts.SQL_RETRY.format(sql=state.get("sql"), error=state["error"])))
        steps = state.get("steps", [])
        try:
            out = parse_json(_content(llm.invoke(messages)))
        except (ValueError, json.JSONDecodeError) as e:
            return {"attempts": attempts, "error": f"Reply was not valid JSON: {e}", "sql": None,
                    "steps": steps + [f"attempt {attempts}: model reply was not valid JSON"]}
        sql = out.get("sql") or None
        return {"attempts": attempts, "sql": sql, "chart": out.get("chart") or {"type": "none"},
                "cannot_answer": "" if sql else (out.get("cannot_answer") or "The data can't answer that."),
                "error": None, "steps": steps + [f"attempt {attempts}: wrote SQL" if sql else "declined: out of scope"]}

    def run_sql(state: AgentState) -> AgentState:
        result = tools.run_sql(state["sql"], **db_kwargs)
        steps = state["steps"] + [f"ran query: {'error' if result.error else f'{len(result.df)} rows'}"]
        return {"sql": result.sql, "df": result.df, "error": result.error, "steps": steps}

    def explain(state: AgentState) -> AgentState:
        result = tools.QueryResult(sql=state["sql"], df=state["df"])
        reply = llm.invoke([SystemMessage(prompts.ANSWER_SYSTEM),
                            HumanMessage(prompts.ANSWER_USER.format(question=state["question"], sql=state["sql"],
                                                                    result=result.as_text()))])
        return {"answer": _content(reply).strip(), "steps": state["steps"] + ["explained result"]}

    def give_up(state: AgentState) -> AgentState:
        return {"answer": f"Sorry, I couldn't build a working query after {MAX_ATTEMPTS} tries. "
                          f"Last error: {state.get('error')}", "steps": state["steps"] + ["gave up"]}

    def refuse(state: AgentState) -> AgentState:
        return {"answer": state["cannot_answer"], "df": pd.DataFrame()}

    def after_write(state: AgentState) -> str:
        if state.get("error"):  # unparseable reply
            return "write_sql" if state["attempts"] < MAX_ATTEMPTS else "give_up"
        return "run_sql" if state.get("sql") else "refuse"

    def after_run(state: AgentState) -> str:
        if state.get("error"):
            return "write_sql" if state["attempts"] < MAX_ATTEMPTS else "give_up"
        return "explain"

    g = StateGraph(AgentState)
    for name, fn in [("write_sql", write_sql), ("run_sql", run_sql), ("explain", explain),
                     ("give_up", give_up), ("refuse", refuse)]:
        g.add_node(name, fn)
    g.add_edge(START, "write_sql")
    g.add_conditional_edges("write_sql", after_write, ["write_sql", "run_sql", "refuse", "give_up"])
    g.add_conditional_edges("run_sql", after_run, ["write_sql", "explain", "give_up"])
    for end in ("explain", "give_up", "refuse"):
        g.add_edge(end, END)
    return g.compile()


def ask(agent, question: str) -> AgentState:
    return agent.invoke({"question": question, "attempts": 0, "steps": []})
