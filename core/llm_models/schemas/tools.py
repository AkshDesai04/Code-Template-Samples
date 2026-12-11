"""
Provider-neutral tool (function calling) definitions.

A module's ``tools`` list may mix four kinds of entry:

* ``ToolDefinition`` - a declared function the caller executes itself.
* a Python callable - declared from its signature and executed automatically.
* a Pydantic model class - declared from its JSON schema.
* anything else - a provider-native tool (web search, code execution, ...)
  passed to that provider's SDK untouched.
"""

import inspect
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field, create_model

EMPTY_PARAMETERS: dict[str, Any] = {"type": "object", "properties": {}}
ToolChoiceMode = Literal["auto", "none", "required", "tool"]


class ToolDefinition(BaseModel):
    name: str
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=lambda: dict(EMPTY_PARAMETERS))
    strict: bool | None = None

    @classmethod
    def from_model(cls, model: type[BaseModel]) -> "ToolDefinition":
        return cls(
            name=model.__name__,
            description=(model.__doc__ or "").strip(),
            parameters=model.model_json_schema(),
        )

    @classmethod
    def from_callable(cls, function: Callable[..., Any]) -> "ToolDefinition":
        """Derives the JSON schema from the function's signature and docstring."""
        fields: dict[str, Any] = {}
        for name, parameter in inspect.signature(function).parameters.items():
            if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
                continue
            annotation = Any if parameter.annotation is parameter.empty else parameter.annotation
            default = ... if parameter.default is parameter.empty else parameter.default
            fields[name] = (annotation, default)

        schema = create_model(f"{function.__name__}_arguments", **fields).model_json_schema()
        schema.pop("title", None)
        return cls(
            name=function.__name__,
            description=inspect.getdoc(function) or "",
            parameters=schema,
        )


class ToolChoice(BaseModel):
    """
    How the model may use tools: ``auto`` (its call), ``none`` (never),
    ``required`` (must call one) or ``tool`` (must call ``name``).
    """

    mode: ToolChoiceMode = "auto"
    name: str | None = None

    @classmethod
    def coerce(cls, value: Any) -> "ToolChoice | None":
        """Accepts a ToolChoice, a mode string, a tool name, or a dict."""
        if value is None or isinstance(value, cls):
            return value
        if isinstance(value, dict):
            return cls.model_validate(value)
        if isinstance(value, str):
            if value in ("auto", "none", "required"):
                return cls(mode=value)
            return cls(mode="tool", name=value)
        raise TypeError(f"Cannot interpret {value!r} as a tool choice.")


@dataclass
class ToolSet:
    """A module's tools, sorted by how each one is handled."""

    definitions: list[ToolDefinition] = field(default_factory=list)
    native: list[Any] = field(default_factory=list)
    handlers: dict[str, Callable[..., Any]] = field(default_factory=dict)

    @classmethod
    def build(cls, tools: Any) -> "ToolSet":
        tool_set = cls()
        if tools is None:
            return tool_set

        for tool in tools if isinstance(tools, (list, tuple)) else [tools]:
            if isinstance(tool, ToolDefinition):
                tool_set.definitions.append(tool)
            elif inspect.isclass(tool) and issubclass(tool, BaseModel):
                tool_set.definitions.append(ToolDefinition.from_model(tool))
            elif callable(tool) and hasattr(tool, "__name__"):
                definition = ToolDefinition.from_callable(tool)
                tool_set.definitions.append(definition)
                tool_set.handlers[definition.name] = tool
            else:
                tool_set.native.append(tool)
        return tool_set

    def __bool__(self) -> bool:
        return bool(self.definitions or self.native)
