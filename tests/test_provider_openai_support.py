"""Shared fixtures and builders for the offline OpenAI provider tests."""

from typing import Any, Iterator, Optional
from unittest.mock import MagicMock, patch

import pytest
from openai.types.chat import ChatCompletion
from openai.types.responses import Response, ResponseStreamEvent
from pydantic import TypeAdapter

from core.llm_models.providers.openai.provider import OpenAIProvider
from core.modules.base import Base

PROVIDER_MODULE = "core.llm_models.providers.openai.provider"
API_TYPE_PATH = "core.llm_models.providers.openai.model_rules.cost_tracker.get_model_api_type"
EVENT_ADAPTER = TypeAdapter(ResponseStreamEvent)


@pytest.fixture
def client() -> MagicMock:
    return MagicMock()


@pytest.fixture
def provider(client: MagicMock) -> Iterator[OpenAIProvider]:
    # Usage recording is the cost tracker's concern, not these tests'.
    with patch(f"{PROVIDER_MODULE}.build_client", return_value=client), \
            patch("core.llm_models.base_provider.record_usage"):
        yield OpenAIProvider(api_key="dummy", base=Base(model="gpt-4o"))


@pytest.fixture
def api_type() -> Iterator[MagicMock]:
    """The pricing table's api_type; None by default so the built-in rule decides."""
    with patch(API_TYPE_PATH, return_value=None) as lookup:
        yield lookup


def completion(content: Optional[str] = "ok", *, tool_calls: Optional[list] = None, finish_reason: str = "stop",
               model: str = "gpt-4o") -> ChatCompletion:
    message: dict = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}
            for call_id, name, arguments in tool_calls
        ]
    return ChatCompletion.model_validate({
        "id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": model,
        "choices": [{"index": 0, "finish_reason": finish_reason, "message": message}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14,
                  "prompt_tokens_details": {"cached_tokens": 6}},
    })


def text_item(text: str, annotations: Optional[list] = None) -> dict:
    return {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": annotations or []}]}


def reasoning_item(*summaries: str) -> dict:
    return {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": s} for s in summaries]}


def call_item(call_id: str, name: str, arguments: str) -> dict:
    return {"type": "function_call", "id": f"fc_{call_id}", "call_id": call_id, "name": name,
            "arguments": arguments, "status": "completed"}


def response(*items: dict, status: str = "completed", incomplete: Optional[str] = None, error: Any = None,
             model: str = "gpt-5") -> Response:
    return Response.model_validate({
        "id": "resp_1", "object": "response", "created_at": 1, "model": model, "status": status,
        "output": list(items), "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
        "incomplete_details": {"reason": incomplete} if incomplete else None, "error": error,
        "usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120,
                  "input_tokens_details": {"cached_tokens": 30, "cache_write_tokens": 10},
                  "output_tokens_details": {"reasoning_tokens": 12}},
    })


def event(kind: str, **fields: Any) -> Any:
    return EVENT_ADAPTER.validate_python({"type": kind, "sequence_number": 0, **fields})


def chat_sent(client: MagicMock) -> dict:
    return client.chat.completions.create.call_args.kwargs


def responses_sent(client: MagicMock) -> dict:
    return client.responses.create.call_args.kwargs


def run(provider: OpenAIProvider, prompt: str = "hi", *, model: str = "gpt-4o", **fields: Any) -> Any:
    return provider.generate(Base(prompt=prompt, **fields), model=model)
