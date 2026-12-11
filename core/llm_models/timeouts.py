"""
The transport timeout every SDK client is created with.

A per-request ``timeout`` on a module still wins where the SDK supports one.
This is the backstop for everything else (embeddings, uploads, listings, and
SDKs with no timeout of their own), so a hung backend cannot hold a worker
thread forever.
"""

import os

CLIENT_TIMEOUT_ENV: str = "LLM_CLIENT_TIMEOUT_SECONDS"
DEFAULT_CLIENT_TIMEOUT_SECONDS: float = 600.0


def client_timeout_seconds() -> float:
    """Returns the configured client timeout, falling back on a bad value."""
    try:
        value = float(os.getenv(CLIENT_TIMEOUT_ENV) or DEFAULT_CLIENT_TIMEOUT_SECONDS)
    except ValueError:
        return DEFAULT_CLIENT_TIMEOUT_SECONDS
    return value if value > 0 else DEFAULT_CLIENT_TIMEOUT_SECONDS
