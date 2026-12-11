"""
Process-wide cache of SDK clients.

A provider object is built per call, but the SDK client underneath owns a
connection pool and is expensive to create. Clients are therefore shared, keyed
by provider and by a fingerprint of whatever configures them (key, base URL).
"""

import hashlib
import threading
from typing import Any, Callable

_clients: dict[tuple[str, str], Any] = {}
_lock = threading.Lock()


def fingerprint(*parts: Any) -> str:
    """Hashes configuration values so secrets are never held as dictionary keys."""
    digest = hashlib.sha256()
    for part in parts:
        digest.update(repr(part).encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()


def get_client(provider: str, config_fingerprint: str, factory: Callable[[], Any]) -> Any:
    """Returns the cached client for this configuration, creating it once."""
    key = (provider, config_fingerprint)
    client = _clients.get(key)
    if client is not None:
        return client

    with _lock:
        client = _clients.get(key)
        if client is None:
            client = factory()
            _clients[key] = client
        return client


def clear_clients() -> None:
    """Drops every cached client. Intended for tests and credential rotation."""
    with _lock:
        _clients.clear()
