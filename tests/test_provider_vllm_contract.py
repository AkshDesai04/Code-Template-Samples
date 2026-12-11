"""
Offline tests for the vLLM adapter's side of the neutral contract: every
neutral option is accepted under the SDK's real parameter names, the
configured model is used when none is named, and credential errors keep their
meaning.
"""

import inspect
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import openai
import pytest
from openai.resources import Embeddings
from openai.resources.audio import Transcriptions

from core.llm_models.errors import AuthenticationError, PermissionDeniedError
from core.llm_models.schemas import MediaPart
from test_provider_vllm_support import client, provider, secrets  # noqa: F401

pytestmark = [pytest.mark.providers, pytest.mark.unit]

AUDIO = MediaPart.from_bytes(b"RIFF", "audio/wav")
REQUEST = httpx.Request("POST", "http://localhost:8000/v1/x")


def test_every_neutral_option_reaches_the_real_sdk_names(provider, client):
    client.embeddings.create.return_value = SimpleNamespace(
        data=[SimpleNamespace(embedding=[1.0])], usage=SimpleNamespace(prompt_tokens=1),
    )
    with patch("core.llm_models.providers.openai_compat.client.record_usage"):
        provider.embed_content("a", model="vllm/BAAI/bge-m3", dimensions=8, task_type="RETRIEVAL_QUERY")
    sent = client.embeddings.create.call_args.kwargs
    assert (sent["model"], sent["dimensions"]) == ("BAAI/bge-m3", 8) and "task_type" not in sent
    inspect.signature(Embeddings.create).bind(None, **sent)

    client.audio.transcriptions.create.return_value = SimpleNamespace(text="hi", language="en", duration=1.0, segments=None)
    provider.transcribe(AUDIO, model="whisper", language="en")
    sent = client.audio.transcriptions.create.call_args.kwargs
    assert (sent["model"], sent["language"]) == ("whisper", "en")
    inspect.signature(Transcriptions.create).bind(None, **sent)


def test_transcription_uses_the_configured_model(provider, client):
    client.audio.transcriptions.create.return_value = "hi"
    provider.transcribe(AUDIO)
    assert client.audio.transcriptions.create.call_args.kwargs["model"] == provider.model_name == "m"


@pytest.mark.parametrize("status, expected", [(401, AuthenticationError), (403, PermissionDeniedError)])
def test_credential_errors_keep_their_meaning(provider, status, expected):
    error = openai.APIStatusError("denied", response=httpx.Response(status, request=REQUEST), body=None)
    assert type(provider.translate_error(error)) is expected
