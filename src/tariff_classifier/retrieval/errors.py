"""Errors raised while searching the index. Messages never hold connection details."""


class RetrievalError(Exception):
    """The search cannot run; the message says why, in words safe to show."""
