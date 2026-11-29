import sqlglot
from sqlglot import exp
from sqlglot.dialects.dialect import Dialect
from sqlglot.errors import SqlglotError

from probsql.constructs import REGISTRY
from probsql.result import Error, ErrorKind, Ok, Result

def find_constructs(ast: exp.Expression) -> Result[list[exp.Anonymous]]:
    """Every PSQL_* call in the tree, as Ok(list). Names are matched
    case-insensitively. Returns an Error if a call has the wrong number
    of arguments.
    """
    found = []
    for node in ast.find_all(exp.Anonymous):
        name = node.name.upper()
        if name not in REGISTRY:
            continue
        expected = REGISTRY[name].n_args
        got = len(node.expressions)
        if got != expected:
            return Error(ErrorKind.INVALID, f"{name} takes {expected} arguments, got {got}")
        found.append(node)
    return Ok(found)

def parse_read_query(sql: str, dialect: str | type[Dialect]) -> Result[exp.Query]:
    """Parse sql into a single read query, as Ok(tree), or return an Error.
    The one place a library exception is caught and turned into a value.
    """
    try:
        statements = [s for s in sqlglot.parse(sql, read=dialect) if s is not None]
    except SqlglotError as error:
        return Error(ErrorKind.PARSE, str(error))
    if len(statements) != 1:
        return Error(ErrorKind.INVALID, "Engine.query expects exactly one statement")
    ast = statements[0]
    if not isinstance(ast, exp.Query):
        return Error(ErrorKind.UNSUPPORTED, "Engine only supports read queries at this time.")
    return Ok(ast)