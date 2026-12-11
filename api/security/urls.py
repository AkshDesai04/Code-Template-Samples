"""
Rules for URLs that clients place in requests.

This server never fetches them itself; the provider does. The check is purely
syntactic: a URL must be ``https``, carry no credentials, and name a host that
is not a local name (``localhost``, ``*.local``, ...), not a private, loopback
or link-local IP literal, and not an obfuscated numeric host.

What it does NOT protect against: the host name is never resolved here, so a
public name whose DNS points (or later re-points, DNS rebinding) at an internal
address passes, and so does a public URL that redirects to an internal one.
It is therefore no defence for fetchers inside the deployment's own network.
That is why remote URLs are off unless ALLOW_REMOTE_MEDIA_URLS is set, and are
refused for self-hosted providers (Ollama, vLLM) even then
(see ``api.services.module_factory``).
"""

import ipaddress
import re
from typing import Any, Iterator
from urllib.parse import urlsplit

ALLOWED_SCHEME: str = "https"
LOCAL_HOSTNAMES: frozenset[str] = frozenset({"localhost", "localhost.localdomain", "ip6-localhost", "ip6-loopback"})
LOCAL_SUFFIXES: tuple[str, ...] = (".localhost", ".local", ".internal", ".localdomain")
# Hosts like "2130706433", "0x7f000001" or "127.1" are read as IPs by many
# resolvers even though ``ipaddress`` rejects them, so any all-numeric or
# hex-looking host is refused outright.
NUMERIC_HOST_PATTERN = re.compile(r"^(0x[0-9a-f]+|[0-9.]+)$", re.IGNORECASE)
URL_LIKE_PATTERN = re.compile(r"^[a-z][a-z0-9+.-]*://", re.IGNORECASE)
MAX_SCAN_DEPTH: int = 32


class UnsafeUrlError(ValueError):
    pass


def _is_private_ip(host: str) -> bool:
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return not address.is_global or address.is_multicast


def check_public_https_url(url: str) -> None:
    """Raises UnsafeUrlError unless ``url`` is https with a public, non-numeric host."""
    try:
        parts = urlsplit(url.strip())
        host = (parts.hostname or "").rstrip(".").lower()
        _ = parts.port  # raises on a malformed port
    except ValueError as error:
        raise UnsafeUrlError("The URL is malformed.") from error

    if parts.scheme.lower() != ALLOWED_SCHEME:
        raise UnsafeUrlError("Only https URLs are accepted.")
    if not host or parts.username is not None or parts.password is not None:
        raise UnsafeUrlError("The URL must name a host and carry no credentials.")
    if host in LOCAL_HOSTNAMES or host.endswith(LOCAL_SUFFIXES):
        raise UnsafeUrlError("URLs pointing at local hosts are not accepted.")
    if _is_private_ip(host):
        raise UnsafeUrlError("URLs pointing at private, loopback or link-local addresses are not accepted.")
    if NUMERIC_HOST_PATTERN.match(host) and not _is_public_ipv4(host):
        raise UnsafeUrlError("Numeric hosts must be plain public IPv4 addresses.")


def _is_public_ipv4(host: str) -> bool:
    try:
        return ipaddress.IPv4Address(host).is_global
    except ValueError:
        return False


def looks_like_url(value: str) -> bool:
    return bool(URL_LIKE_PATTERN.match(value.strip()))


def iter_strings(value: Any, depth: int = 0) -> Iterator[str]:
    """Every string anywhere inside nested dicts and lists (keys included)."""
    if depth > MAX_SCAN_DEPTH:
        raise UnsafeUrlError("The structure is nested too deeply.")
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            if isinstance(key, str):
                yield key
            yield from iter_strings(item, depth + 1)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from iter_strings(item, depth + 1)


def check_embedded_urls(value: Any) -> None:
    """
    For opaque blobs a client may send (replayed ``provider_content``, native
    tool definitions): any string that is a URL must pass the public-https rule.
    """
    for text in iter_strings(value):
        if looks_like_url(text):
            check_public_https_url(text)
