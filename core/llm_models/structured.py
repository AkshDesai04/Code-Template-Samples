"""
Structured-output helpers shared by every provider.

``structure`` on a module may be a Pydantic model class (validated output), a
JSON-schema dict (schema-constrained output, returned as plain data), or any
other truthy value meaning "just give me JSON".
"""

import inspect
import json
import re
from typing import Any, Optional

from pydantic import BaseModel, ValidationError

from core.llm_models.errors import StructuredOutputError

DEFAULT_SCHEMA_NAME: str = "response"
CODE_FENCE_PATTERN = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


def is_model_class(structure: Any) -> bool:
    return inspect.isclass(structure) and issubclass(structure, BaseModel)


def json_schema_for(structure: Any) -> Optional[dict]:
    """Returns the JSON schema to constrain output with, or None for free-form JSON."""
    if is_model_class(structure):
        return structure.model_json_schema()
    if isinstance(structure, dict):
        return structure
    return None


def schema_name_for(structure: Any) -> str:
    if is_model_class(structure):
        return structure.__name__
    if isinstance(structure, dict) and isinstance(structure.get("title"), str):
        return re.sub(r"[^a-zA-Z0-9_-]", "_", structure["title"]) or DEFAULT_SCHEMA_NAME
    return DEFAULT_SCHEMA_NAME


def strictify_schema(schema: dict) -> dict:
    """
    Returns a copy of ``schema`` in the strict form OpenAI and Anthropic
    require: every object lists all its properties as required and forbids
    extras. Optional fields must already be nullable in the source schema.
    """
    def visit(node: Any) -> Any:
        if isinstance(node, list):
            return [visit(item) for item in node]
        if not isinstance(node, dict):
            return node

        strict = {key: visit(value) for key, value in node.items()}
        if strict.get("type") == "object" or "properties" in strict:
            strict["additionalProperties"] = False
            strict["required"] = list(strict.get("properties", {}))
        return strict

    return visit(schema)


def strip_code_fence(text: str) -> str:
    """Removes a surrounding ```json fence, which models add despite instructions."""
    match = CODE_FENCE_PATTERN.match(text)
    return match.group(1) if match else text


def parse_structured(text: str, structure: Any, *, provider: Optional[str] = None) -> Any:
    """
    Parses model output against ``structure``.

    Raises StructuredOutputError (retryable) when the text is not valid JSON or
    does not satisfy the Pydantic model.
    """
    try:
        payload = json.loads(strip_code_fence(text))
    except (TypeError, ValueError) as error:
        raise StructuredOutputError(f"Model output was not valid JSON: {error}", provider=provider) from error

    return validate_structured(payload, structure, provider=provider)


def validate_structured(payload: Any, structure: Any, *, provider: Optional[str] = None) -> Any:
    """Validates already-decoded data against ``structure`` when it is a model class."""
    if not is_model_class(structure):
        return payload
    try:
        return structure.model_validate(payload)
    except ValidationError as error:
        raise StructuredOutputError(
            f"Model output did not match {structure.__name__}: {error.error_count()} validation error(s).",
            provider=provider,
        ) from error
