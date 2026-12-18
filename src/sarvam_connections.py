"""Space out a call's new Sarvam WebSocket connections and retry one rate-limit refusal (Phase 29).

Sarvam can refuse a burst of new connections even under its per-minute limit, for example when
several calls start together. The Sarvam STT and TTS plugins both accept an `http_session` and
open every new WebSocket with `session.ws_connect(...)`, so each call gets one PacedSession that
looks like that session. Before each new connection it waits a short random time, so calls that
start together do not connect in the same instant. If Sarvam refuses the handshake with HTTP 429,
it waits longer and tries once more. Pooled connections (the voice reuses its WebSocket) are not
new connections and are not delayed.

The random delay needs no shared state between calls: each call draws its own. The wrapper also
keeps the connections it opened, so the call can report how many are still open when it ends.
"""

from __future__ import annotations

import asyncio
import logging
import random
import weakref
from collections.abc import Awaitable, Callable
from typing import Any

import aiohttp
from livekit.agents import utils

RATE_LIMIT_STATUS = 429


def _job_or_own_session() -> tuple[aiohttp.ClientSession, bool]:
    """Use the LiveKit job's HTTP session (closed by LiveKit), or own one outside a job."""
    try:
        return utils.http_context.http_session(), False
    except RuntimeError:
        return aiohttp.ClientSession(), True


class PacedSession:
    """One call's stand-in for the aiohttp session the Sarvam plugins connect with."""

    def __init__(
        self,
        logger: logging.Logger,
        *,
        spacing_seconds: float,
        rate_limit_retry_seconds: float,
        session_factory: Callable[[], tuple[Any, bool]] = _job_or_own_session,
        sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
        rng: random.Random | None = None,
    ) -> None:
        """Bind the timings; the real session is created on first use, inside the call."""
        if spacing_seconds < 0 or rate_limit_retry_seconds < 0:
            raise ValueError("connection spacing and retry times cannot be negative")
        self._logger = logger
        self._spacing_seconds = spacing_seconds
        self._rate_limit_retry_seconds = rate_limit_retry_seconds
        self._session_factory = session_factory
        self._sleep = sleep
        self._rng = rng or random.Random()
        self._session: Any | None = None
        self._owns_session = False
        self._connections: weakref.WeakSet[Any] = weakref.WeakSet()
        self.connections_opened = 0
        self.rate_limit_retries = 0

    def _real(self) -> Any:
        """Return the underlying aiohttp session, creating it on first use."""
        if self._session is None:
            self._session, self._owns_session = self._session_factory()
        return self._session

    async def ws_connect(self, url: str, **kwargs: Any) -> Any:
        """Open a new WebSocket after a short random wait; retry once after a 429 refusal."""
        await self._sleep(self._rng.uniform(0, self._spacing_seconds))
        try:
            connection = await self._real().ws_connect(url, **kwargs)
        except aiohttp.WSServerHandshakeError as exc:
            if exc.status != RATE_LIMIT_STATUS:
                raise
            wait = self._rate_limit_retry_seconds + self._rng.uniform(0, self._spacing_seconds)
            self.rate_limit_retries += 1
            self._logger.warning(
                "sarvam_connection_rate_limited status=429 retry_in_seconds=%.2f", wait
            )
            await self._sleep(wait)
            connection = await self._real().ws_connect(url, **kwargs)
        self.connections_opened += 1
        self._connections.add(connection)
        return connection

    def open_connections(self) -> int:
        """How many WebSockets this call opened that are not closed yet."""
        return sum(1 for connection in list(self._connections) if not connection.closed)

    def __getattr__(self, name: str) -> Any:
        """Everything else (post, closed, ...) goes to the real session."""
        return getattr(self._real(), name)

    async def aclose(self) -> None:
        """Close any WebSocket still open, and the session if this call created it."""
        for connection in list(self._connections):
            if not connection.closed:
                await connection.close()
        if self._owns_session and self._session is not None and not self._session.closed:
            await self._session.close()
