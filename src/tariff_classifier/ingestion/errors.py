"""The one error type the ingestion command reports to the user.

Its messages never carry a provider's or libpq's text, which can echo keys or URLs (rule 7).
"""


class IngestError(RuntimeError):
    """Ingestion cannot go on; the message is safe to print."""
