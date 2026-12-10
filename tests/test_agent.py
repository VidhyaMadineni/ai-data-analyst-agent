"""Agent logic tested with a scripted fake LLM (no API key, no network): routing, retries, refusals."""
import json

from analyst.agent.graph import ask, build_agent, parse_json


class FakeLLM:
    """Returns the scripted replies in order and records what it was asked."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        reply = self.replies.pop(0)

        class Msg:
            content = reply if isinstance(reply, str) else json.dumps(reply)
        return Msg()


def sql_reply(sql, chart="bar"):
    return {"sql": sql, "chart": {"type": chart, "x": "country", "y": "revenue"}, "cannot_answer": ""}


def test_happy_path(warehouse):
    llm = FakeLLM(sql_reply("SELECT country, sum(revenue) AS revenue FROM sales GROUP BY 1 ORDER BY 2 DESC"),
                  "The UK had the most revenue.")
    out = ask(build_agent(llm, warehouse["path"]), "Which country sells most?")
    assert out["answer"] == "The UK had the most revenue."
    assert list(out["df"]["country"])[0] == "United Kingdom"
    assert "LIMIT 200" in out["sql"]
    assert out["attempts"] == 1


def test_retries_after_sql_error_and_sends_error_back(warehouse):
    llm = FakeLLM(sql_reply("SELECT nope FROM sales"),
                  sql_reply("SELECT count(*) AS n FROM sales"),
                  "There are 7 sales lines.")
    out = ask(build_agent(llm, warehouse["path"]), "How many lines?")
    assert out["attempts"] == 2 and out["df"]["n"][0] == 7
    retry_prompt = llm.calls[1][-1].content
    assert "nope" in retry_prompt and "failed" in retry_prompt


def test_unsafe_sql_is_blocked_then_fixed(warehouse):
    llm = FakeLLM(sql_reply("DELETE FROM sales"), sql_reply("SELECT count(*) AS n FROM sales"), "6.")
    out = ask(build_agent(llm, warehouse["path"]), "Delete everything")
    assert "Blocked by guardrail" in llm.calls[1][-1].content
    assert out["df"]["n"][0] == 7     # table untouched


def test_out_of_scope_question_is_refused_without_running_sql(warehouse):
    llm = FakeLLM({"sql": None, "chart": {"type": "none"}, "cannot_answer": "Profit needs cost data, which isn't here."})
    out = ask(build_agent(llm, warehouse["path"]), "What was our profit margin?")
    assert "cost data" in out["answer"] and out["df"].empty
    assert len(llm.calls) == 1


def test_gives_up_after_three_bad_queries(warehouse):
    llm = FakeLLM(*[sql_reply("SELECT bad FROM sales")] * 3)
    out = ask(build_agent(llm, warehouse["path"]), "?")
    assert out["attempts"] == 3 and "couldn't" in out["answer"]


def test_parse_json_handles_fences_and_chatter():
    assert parse_json('Sure!\n```json\n{"sql": "SELECT 1"}\n```')["sql"] == "SELECT 1"
