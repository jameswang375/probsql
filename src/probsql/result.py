from dataclasses import dataclass
from enum import Enum
from typing import Generic, TypeVar


Placeholder = TypeVar("Placeholder")

class ErrorKind(Enum):
    UNSUPPORTED = "unsupported" # It was a valid request, but wasn't implemented yet.
    INVALID = "invalid" # bad input (e.g., unknown column)
    PARSE = "parse" # the SQL text could not be parsed

@dataclass(frozen=True)
class Ok(Generic[Placeholder]):
    value: Placeholder

@dataclass(frozen=True)
class Error:
    kind: ErrorKind
    message: str


Result = Ok[Placeholder] | Error