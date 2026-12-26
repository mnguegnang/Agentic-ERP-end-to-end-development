"""Keep login tokens out of the server log.

Browsers cannot set headers on a WebSocket, so ``/ws/chat`` takes its token in
the URL, and uvicorn logs URLs. Anyone who can read the log could otherwise
reuse a token until it expires.
"""

from __future__ import annotations

import logging
import re

_TOKEN = re.compile(r"(token=)[^&\s\"']+")

#: uvicorn logs HTTP requests on the first and WebSocket handshakes on the second.
_LOGGERS = ("uvicorn.access", "uvicorn.error")


class RedactTokens(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple):
            record.args = tuple(
                _TOKEN.sub(r"\1[REDACTED]", a) if isinstance(a, str) else a for a in record.args
            )
        return True


def install() -> None:
    """Add the filter once to each uvicorn logger."""
    for name in _LOGGERS:
        logger = logging.getLogger(name)
        if not any(isinstance(f, RedactTokens) for f in logger.filters):
            logger.addFilter(RedactTokens())
