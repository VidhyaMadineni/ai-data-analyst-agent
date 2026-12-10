"""SQL guardrail: the LLM writes SQL, but only safe, read-only SELECTs ever reach the database.

Three layers (any one is enough to stop a bad query; together they cover each other's gaps):
  1. Parse the SQL with sqlglot. Exactly one statement, and it must be a SELECT (or WITH ... SELECT).
  2. Block anything that touches files, the network or settings even inside a SELECT
     (read_csv, read_parquet, glob, ATTACH, COPY, PRAGMA, SET ...).
  3. The database itself is opened read-only with external access disabled (see tools.py).
A row LIMIT is added if the query has none, so one question can't pull a million rows.
"""
import re

import sqlglot
from sqlglot import exp

from analyst.config import MAX_ROWS

ALLOWED_TABLES = {"sales", "returns", "fact_sales", "fact_returns", "dim_date", "dim_product",
                  "dim_customer", "dim_country"}
BLOCKED_FUNCTIONS = re.compile(
    r"\b(read_\w+|glob|httpfs|load_extension|install|attach|detach|copy|export|import|pragma|"
    r"call|checkpoint|set|reset|query_table|sniff_csv|getenv|current_setting)\b\s*\(?",
    re.IGNORECASE,
)
WRITE_NODES = (exp.Insert, exp.Update, exp.Delete, exp.Create, exp.Drop, exp.Alter, exp.Merge,
               exp.Command, exp.Set, exp.Pragma, exp.Copy, exp.Attach, exp.Detach)


class UnsafeSQL(ValueError):
    pass


def check(sql: str, max_rows: int = MAX_ROWS) -> str:
    """Return a safe version of `sql` (with a LIMIT) or raise UnsafeSQL with a reason the LLM can act on."""
    sql = sql.strip().rstrip(";").strip()
    if not sql:
        raise UnsafeSQL("Empty query.")
    try:
        statements = [s for s in sqlglot.parse(sql, read="duckdb") if s is not None]
    except sqlglot.errors.ParseError as e:
        raise UnsafeSQL(f"SQL could not be parsed: {str(e).splitlines()[0]}") from e
    if len(statements) != 1:
        raise UnsafeSQL("Only one statement is allowed.")
    tree = statements[0]
    if not isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        raise UnsafeSQL(f"Only SELECT queries are allowed (got {type(tree).__name__.upper()}).")
    if any(isinstance(node, WRITE_NODES) for node in tree.walk()):
        raise UnsafeSQL("The query contains a write or admin command.")

    # Function names that reach outside the database (checked on the parsed tree and the raw text).
    for fn in tree.find_all(exp.Func):
        name = (fn.sql_name() if not isinstance(fn, exp.Anonymous) else fn.name).lower()
        if BLOCKED_FUNCTIONS.fullmatch(name) or name.startswith("read_"):
            raise UnsafeSQL(f"Function {name}() is not allowed.")
    if BLOCKED_FUNCTIONS.search(re.sub(r"'[^']*'", "''", sql)):
        raise UnsafeSQL("The query uses a blocked function or command.")

    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    for table in tree.find_all(exp.Table):
        name = table.name.lower()
        if not name:  # table functions like range() show up without a plain name
            raise UnsafeSQL("Table functions are not allowed; query the warehouse tables.")
        if name not in ALLOWED_TABLES and name not in ctes:
            raise UnsafeSQL(f"Unknown table '{table.name}'. Use: {', '.join(sorted(ALLOWED_TABLES))}.")

    if tree.args.get("limit") is None:
        tree = tree.limit(max_rows)
    return tree.sql(dialect="duckdb", pretty=True)  # pretty = readable multi-line SQL in the app
