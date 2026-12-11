"""
JSON serialisation of core result models.

``provider_content`` and ``parsed`` are typed ``Any`` and may hold SDK
objects. Pydantic models among them serialise normally; anything that cannot
be represented as JSON is dropped (``None``) rather than failing the response
or leaking a Python ``repr``.
"""

from typing import Any

from pydantic import BaseModel


def _unserialisable(_: Any) -> None:
    return None


def to_jsonable(model: BaseModel) -> dict[str, Any]:
    return model.model_dump(mode="json", fallback=_unserialisable)
