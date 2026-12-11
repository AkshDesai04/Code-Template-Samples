"""
Offline tests for the Ollama adapter's side of the neutral contract: every
neutral embedding option is accepted, credential errors keep their meaning,
and the SDK client is built with a transport timeout (its default is none).
"""

import inspect
from unittest.mock import patch

import ollama
import pytest

from core.llm_models.client_cache import clear_clients
from core.llm_models.errors import AuthenticationError, PermissionDeniedError
from core.llm_models.providers.ollama.provider import OllamaProvider
from core.llm_models.timeouts import client_timeout_seconds
from core.modules.base import Base
from test_provider_ollama_support import client, provider, secrets  # noqa: F401

pytestmark = [pytest.mark.providers, pytest.mark.unit]


def test_every_neutral_embedding_option_is_accepted(provider, client):
    client.embed.return_value = ollama.EmbedResponse(model="m", embeddings=[[0.5]], prompt_eval_count=1)
    with patch("core.llm_models.providers.ollama.models.record_usage"):
        vector = provider.embed_content("x", model="ollama/nomic-embed-text", dimensions=64, task_type="RETRIEVAL_QUERY")
    assert vector == [0.5]
    sent = client.embed.call_args.kwargs
    assert (sent["model"], sent["dimensions"]) == ("nomic-embed-text", 64) and "task_type" not in sent
    # The real SDK signature accepts exactly what was sent.
    inspect.signature(ollama.Client.embed).bind(None, **sent)


def test_embeddings_use_the_configured_model(provider, client):
    client.embed.return_value = ollama.EmbedResponse(model="llama3", embeddings=[[0.1]], prompt_eval_count=1)
    with patch("core.llm_models.providers.ollama.models.record_usage"):
        provider.embed_content("x")
    assert client.embed.call_args.kwargs["model"] == provider.model_name == "llama3"


@pytest.mark.parametrize("status, expected", [(401, AuthenticationError), (403, PermissionDeniedError)])
def test_credential_errors_keep_their_meaning(provider, status, expected):
    assert type(provider.translate_error(ollama.ResponseError("unauthorized", status))) is expected


def test_client_has_the_shared_timeout(secrets):
    clear_clients()
    with patch("ollama.Client") as sdk_client:
        OllamaProvider(api_key=None, base=Base(model="llama3"))
    assert sdk_client.call_args.kwargs["timeout"] == client_timeout_seconds()
    clear_clients()
