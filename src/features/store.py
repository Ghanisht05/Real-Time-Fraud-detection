"""Redis connection factory.

``FRAUD_REDIS_BACKEND=fake`` runs an in-process Redis (fakeredis) that speaks
the same command set, so the full stack -- including the parity test -- runs on
a laptop with no Docker.  ``real`` points at the Redis in docker-compose.
Nothing above this module knows which one it is talking to.
"""

from __future__ import annotations

from typing import Any

from core.config import Settings, get_settings

_FAKE_SERVER: Any = None


def get_redis(settings: Settings | None = None, decode_responses: bool = True) -> Any:
    settings = settings or get_settings()
    if settings.redis_backend == "fake":
        import fakeredis

        global _FAKE_SERVER
        if _FAKE_SERVER is None:
            _FAKE_SERVER = fakeredis.FakeServer()
        return fakeredis.FakeStrictRedis(server=_FAKE_SERVER, decode_responses=decode_responses)

    import redis

    return redis.Redis.from_url(settings.redis_url, decode_responses=decode_responses)


def new_isolated_redis(decode_responses: bool = True) -> Any:
    """A private in-process Redis; used by tests that must not share state."""
    import fakeredis

    return fakeredis.FakeStrictRedis(
        server=fakeredis.FakeServer(), decode_responses=decode_responses
    )
