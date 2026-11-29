from probsql.result import Error, ErrorKind, Result, Placeholder

class ProbSQLError(ValueError):
    """An Error result turned back into an exception, at the imperative shell."""

    def __init__(self, kind: ErrorKind, message: str) -> None:
        super().__init__(message)
        self.kind = kind


def unwrap(result: Result[Placeholder]) -> Placeholder:
    """Return the value inside an Ok, or raise ProbSQLError for an Error."""
    if isinstance(result, Error):
        raise ProbSQLError(result.kind, result.message)
    return result.value