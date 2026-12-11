"""
Structured-output formats for both OpenAI text APIs.

OpenAI's strict mode guarantees schema-conformant output, but only for a subset
of JSON Schema: every object closed (``additionalProperties: false``) with all
of its properties required. A schema outside that subset (a free-form map such
as ``dict[str, int]``) is sent non-strict instead of being rejected, and the
shared layer validates the result.
"""

from typing import Any, Optional

from core.llm_models.schemas import GenerationRequest
from core.llm_models.structured import is_model_class, json_schema_for, schema_name_for

OBJECT_TYPE: str = "object"


def _is_strict_ready(node: Any) -> bool:
    """True when every object in the schema is closed and fully required."""
    if isinstance(node, list):
        return all(_is_strict_ready(item) for item in node)
    if not isinstance(node, dict):
        return True
    if node.get("type") == OBJECT_TYPE or "properties" in node:
        properties = node.get("properties") or {}
        if node.get("additionalProperties") is not False or set(node.get("required") or []) != set(properties):
            return False
    return all(_is_strict_ready(value) for value in node.values())


def strict_schema(structure: Any) -> Optional[dict]:
    """
    The strict form of ``structure``, or None when it has none. A Pydantic
    class goes through the SDK's own converter (reached via its public
    ``pydantic_function_tool``) so the result matches what the SDK's parse
    helpers send; a hand-written dict is used only if already strict.
    """
    if is_model_class(structure):
        from openai import pydantic_function_tool

        try:
            schema = pydantic_function_tool(structure)["function"]["parameters"]
        except (TypeError, ValueError):
            return None
    elif isinstance(structure, dict):
        schema = structure
    else:
        return None
    return schema if _is_strict_ready(schema) else None


def _schema_and_strictness(request: GenerationRequest) -> tuple[Optional[dict], bool]:
    strict = strict_schema(request.structure)
    if strict is not None:
        return strict, True
    return json_schema_for(request.structure), False


def wants_structure(request: GenerationRequest) -> bool:
    return request.structure is not None or request.wants_json


def chat_response_format(request: GenerationRequest) -> Optional[dict]:
    """Chat Completions ``response_format`` for the request, or None for free text."""
    schema, strict = _schema_and_strictness(request)
    if schema is not None:
        name = schema_name_for(request.structure)
        return {"type": "json_schema", "json_schema": {"name": name, "schema": schema, "strict": strict}}
    return {"type": "json_object"} if wants_structure(request) else None


def responses_text_format(request: GenerationRequest) -> Optional[dict]:
    """Responses API ``text.format`` for the request, or None for free text."""
    schema, strict = _schema_and_strictness(request)
    if schema is not None:
        return {"type": "json_schema", "name": schema_name_for(request.structure), "schema": schema, "strict": strict}
    return {"type": "json_object"} if wants_structure(request) else None
