"""Which failures mean "try again later" (503) rather than a bug (500).

A failure before the provider answers raises; it is "unavailable" when the cause is outside
this process: the database, the pool, the network, or a provider that is down, overloaded,
rate limiting or slow. Once the provider has answered, nothing raises (an unreadable answer
is an abstention), so those never reach here.
"""

import anthropic
import httpx
import psycopg
import voyageai.error

from tariff_classifier.retrieval.errors import RetrievalError

_RETRYABLE_STATUS = frozenset({408, 429})

_VOYAGE_UNAVAILABLE = (
    voyageai.error.APIConnectionError,
    voyageai.error.RateLimitError,
    voyageai.error.ServerError,
    voyageai.error.ServiceUnavailableError,
    voyageai.error.Timeout,
    voyageai.error.TryAgain,
)


def is_unavailable(error: BaseException) -> bool:
    if isinstance(error, RetrievalError | psycopg.Error | httpx.HTTPError):
        return True  # psycopg.Error covers psycopg_pool.PoolTimeout
    if isinstance(error, anthropic.APIConnectionError):
        return True  # timeouts included
    if isinstance(error, anthropic.APIStatusError):
        return error.status_code in _RETRYABLE_STATUS or error.status_code >= 500
    return isinstance(error, _VOYAGE_UNAVAILABLE)
