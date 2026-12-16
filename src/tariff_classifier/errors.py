"""The configuration error shared by the service and the command-line tools.

Its message is safe to print: it never holds a key, a URL, a provider's text or libpq's text
(rule 7).
"""


class ConfigurationError(RuntimeError):
    """Something the process needs is missing or unusable; the message says what, safely."""
