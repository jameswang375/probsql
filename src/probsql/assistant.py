import re
from collections.abc import Callable

import duckdb
from openai import OpenAI
from sqlglot.dialects.dialect import Dialect
from probsql.result import Error
from probsql.for_shell import ProbSQLError

from probsql.parser import find_constructs, parse_read_query
from probsql.planner import plan, source_table_name
from probsql.prompt import build_messages, build_retry_message, format_schema
from probsql.rewriter import _is_base_table

Messages = list[dict[str, str]]
LLM = Callable[[Messages], str]

class CannotAnswer(Exception):
    """The model said the question can't be answered within the limits."""

def split_reply(text: str) -> tuple[str, str, str]:
    """Split a reply into (note, sql, after). The sql is the first ``` block,
    the note is the text before it, and after is the text following it. With no
    code block, the whole reply is treated as SQL and note and after are empty."""
    text = text.strip()
    fenced = re.search(r"```[a-zA-Z]*\n(.*?)\n?```", text, re.DOTALL)
    if fenced is None:
        return "", text, ""
    return (
        text[: fenced.start()].strip(),
        fenced.group(1).strip(),
        text[fenced.end():].strip(),
    )

def read_schema(con: duckdb.DuckDBPyConnection) -> dict[str, list[tuple[str, str]]]:
    """Read {table: [(column, type), ...]} for the real tables in the database."""
    rows = con.execute(
        "SELECT c.table_name, c.column_name, c.data_type "
        "FROM information_schema.columns c "
        "JOIN information_schema.tables t "
        "  ON c.table_name = t.table_name AND c.table_schema = t.table_schema "
        "WHERE t.table_type = 'BASE TABLE' "
        "ORDER BY c.table_name, c.ordinal_position"
    ).fetchall()
    schema = {}
    for table_name, column_name, data_type in rows:
        schema.setdefault(table_name, []).append((column_name, data_type))
    return schema

def openai_llm(model: str) -> LLM:
    """An LLM function backed by OpenAI's chat API."""
    client = OpenAI()

    def call(messages: Messages) -> str:
        response = client.chat.completions.create(model=model, messages=messages)
        return response.choices[0].message.content or ""

    return call

def check_sql(sql: str, con: duckdb.DuckDBPyConnection, dialect: str | type[Dialect]) -> Error | None:
    """Return an Error if the engine would reject this query, else None.
    The model is not run."""
    parsed = parse_read_query(sql, dialect)
    if isinstance(parsed, Error):
        return parsed
    ast = parsed.value
    found = find_constructs(ast)
    if isinstance(found, Error):
        return found
    if found.value:
        name = source_table_name(ast)
        planned = plan(ast, name is not None and _is_base_table(con, name))
        if isinstance(planned, Error):
            return planned
    return None

def question_to_sql(question: str, con: duckdb.DuckDBPyConnection, dialect: str | type[Dialect], llm: LLM, max_retries: int = 2) -> tuple[str, str, str]:
    """Turn a question into (note, sql, after) the engine accepts. If the SQL is
    rejected, the error is sent back to the model, up to max_retries times, and
    then the last error is raised. Raises CannotAnswer if the model gives up."""
    messages = build_messages(question, format_schema(read_schema(con)))
    attempt = 0
    while True:
        reply = llm(messages)
        note, sql, after = split_reply(reply)
        if sql.startswith("CANNOT_ANSWER"):
            raise CannotAnswer(sql.removeprefix("CANNOT_ANSWER").lstrip(": ").strip())
        
        problem = check_sql(sql, con, dialect)
        if problem is None:
            return note, sql, after
        if attempt >= max_retries:
            raise ProbSQLError(problem.kind, problem.message)
        messages = messages + [
            {"role": "assistant", "content": reply},
            build_retry_message(sql, problem.message),
        ]
        attempt += 1