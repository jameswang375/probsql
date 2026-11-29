import polars as pl
import numpy as np
import duckdb


from sqlglot import exp
from probsql import constructs
from probsql.parser import find_constructs
from probsql.planner import _split, plan, source_table_name
from probsql.context import choose_columns, fit_plan, split_rows
from numpy.typing import NDArray
from probsql.models.base import ModelFactory
from probsql.planner import Group, Plan
from probsql.result import Error, Ok, Result
from probsql.for_shell import unwrap

_RID = "_psql_rid"

def _probability(grid: NDArray, levels: NDArray, threshold: float, asks_below: bool) -> Result[NDArray]:
    """Prob here means probability above a certain quantity. 
    So return prob as is if you want probability above a certain value, otherwise return the remaining probability (1 - prob), 
    which would be the probability below a certain value."""

    prob = constructs.prob_exceeds(grid, levels, threshold)
    if isinstance(prob, Error):
        return prob
    return Ok(1.0 - prob.value if asks_below else prob.value)

_CONSTRUCT_LOGIC = {
    "PSQL_PREDICT": lambda grid, levels, args: constructs.predict(grid, levels),
    "PSQL_LOW": lambda grid, levels, args: constructs.low(grid, levels, args[0]),
    "PSQL_HIGH": lambda grid, levels, args: constructs.high(grid, levels, args[0]),
    "PSQL_PROBABILITY": lambda grid, levels, args: _probability(grid, levels, args[0], args[1]),
}

def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'

def _is_base_table(con: duckdb.DuckDBPyConnection, name: str) -> bool:
    rows = con.execute(
        "SELECT 1 FROM information_schema.tables "
        "WHERE lower(table_name) = lower(?) AND table_type = 'BASE TABLE'",
        [name],
    ).fetchall()
    return bool(rows)

def compute_grid(con: duckdb.DuckDBPyConnection, table_name: str, column_name: str, model_factory: ModelFactory) -> tuple[np.ndarray, NDArray, np.ndarray]:
    """Run the model on every row. Returns (rowids, quantile grid, levels)."""
    df = con.sql(f"SELECT rowid AS {_RID}, * FROM {_quote(table_name)}").pl()
    target, features= unwrap(choose_columns(df.columns, column_name, table_name, _RID))
    X, y = df.select(features), df[target]
    known, missing = unwrap(split_rows(y, target))

    # The model side uses pandas, so convert once here.
    X_model, y_model = X.to_pandas(), y.to_pandas()

    rows = {}
    for context, query in fit_plan(known, missing):
        model = model_factory().fit(X_model.iloc[context], y_model.iloc[context])
        for i, r in zip(query, model.predict_quantiles(X_model.iloc[query])):
            rows[i] = r

    grid = np.vstack([rows[i] for i in range(len(df))])
    return df[_RID].to_numpy(), grid, model.levels

def _reduce(node: exp.Anonymous, grid: NDArray, levels: NDArray) -> Result[NDArray]:
    name = node.name.upper()
    if name == "PSQL_PROBABILITY":
        _, number, asks_below = _split(node.expressions[0])
        args = [number, asks_below]
    else:
        args = [float(a.name) for a in node.expressions[1:]]
    return _CONSTRUCT_LOGIC[name](grid, levels, args)

def _result_table(i: int) -> str:
    """Name of the results table for the i-th target column."""
    return f"_psql_pred_{i}"

def reduce_calls(group: Group, grid: NDArray, levels: NDArray) -> Result[tuple[dict[str, NDArray], list[str]]]:
    """Compute the result columns for one group of PSQL_* calls.

    Takes the model's grid for one target column and returns Ok((columns, names)):
    columns: the computed values, named v0, v1, ... with one number per row.
    names: for each call in group.nodes, the name of the column it reads.

    If the same call appears twice, it is computed once and both share a column,
    so names can repeat. Returns an Error if any call cannot be computed.
    """
    columns = {}
    slots = {}
    names = []

    for node in group.nodes:
        key = node.sql().upper()
        if key not in slots:
            reduced = _reduce(node, grid, levels)
            if isinstance(reduced, Error):
                return reduced
            slots[key] = f"v{len(slots)}"
            columns[slots[key]] = reduced.value
        names.append(slots[key])
    return Ok((columns, names))

def apply(ast: exp.Expression, work: Plan, names_per_group: list[list[str]]) -> exp.Expression:
    """Return a new tree where each PSQL_* call reads its column from a joined
    results table. The input tree is not modified.

    names_per_group[i] is the list of column names for work.groups[i].nodes.
    Calls are matched by their SQL text, so identical calls share a column.
    """
    replacements = {}
    for i, (group, names) in enumerate(zip(work.groups, names_per_group)):
        for node, column in zip(group.nodes, names):
            replacements[node.sql().upper()] = exp.column(column, table=_result_table(i))

    def swap(node: exp.Expression) -> exp.Expression:
        if isinstance(node, exp.Anonymous):
            replacement = replacements.get(node.sql().upper())
            return replacement.copy() if replacement is not None else node
        return node

    new_ast = ast.transform(swap)
    for i in range(len(work.groups)):
        table_name = _result_table(i)
        join_condition = exp.column("rowid", table=work.alias).eq(
            exp.column("rid", table=table_name)
        )
        # Technically we are mutating here, which goes against it being a pure function,
        # but since a copy is made with .transform, 
        # input is never changed, the function is deterministic, and nothing is visible to callers.
        new_ast.join(
            exp.to_table(table_name), on=join_condition, join_type="left", copy=False
        )
    return new_ast

def rewrite(ast: exp.Expression, con: duckdb.DuckDBPyConnection, model_factory: ModelFactory) -> exp.Expression:
    """Return a copy of ast with each PSQL_* call replaced by a column from a
    registered table of results, joined back on rowid. The model runs once per
    target column."""
    if not unwrap(find_constructs(ast)):
        return ast

    name = source_table_name(ast)
    work = unwrap(plan(ast, name is not None and _is_base_table(con, name)))

    names_per_group = []
    for i, group in enumerate(work.groups):
        rids, grid, levels = compute_grid(con, work.table, group.column, model_factory)
        columns, names = unwrap(reduce_calls(group, grid, levels))
        con.register(_result_table(i), pl.DataFrame({"rid": rids, **columns}))
        names_per_group.append(names)

    return apply(ast, work, names_per_group)