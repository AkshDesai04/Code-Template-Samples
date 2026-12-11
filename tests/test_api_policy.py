"""
Request policy: the provider_options deny-list, remote media URL rules, and
the allow-listed model reaching the provider unchanged.
"""

from unittest.mock import MagicMock, patch

import pytest

from api.services.llm import LLMGateway
from core.modules.base import Base
from tests.test_api_helpers import AUTH, make_client, make_settings

pytestmark = [pytest.mark.api, pytest.mark.unit]

SELF_HOSTED_ALLOWED: list[str] = ["openai/*", "ollama/*", "vllm/*", "gemini/*"]
REMOTE_URL: str = "https://example.com/cat.png"


def _post(client, body):
    return client.post("/v1/chat", headers=AUTH, json=body)


@pytest.mark.parametrize("options", [
    {"max_tokens": 100_000}, {"maxOutputTokens": 9}, {"max-completion-tokens": 9}, {"num_predict": 9},
    {"max_new_tokens": 9}, {"n": 8}, {"candidate_count": 8}, {"number_of_images": 8},
    {"tools": []}, {"mcp_servers": []}, {"betas": ["x"]}, {"container": "c"}, {"model": "o1-pro"},
    {"models": ["x"]}, {"api_base": "x"}, {"service_tier": "priority"}, {"speed": "fast"},
    {"thinking": {"budget_tokens": 1}}, {"reasoning": {"effort": "max"}}, {"output_config": {}},
    {"keep_alive": -1}, {"num_ctx": 1_000_000}, {"num_gpu": 99}, {"store": True}, {"background": True},
    {"previous_response_id": "r"}, {"conversation": "c"}, {"cached_content": "c"}, {"safety_settings": []},
    {"extra_body": {"max_tokens": 9}}, {"generation": {"max_tokens": 9}}, {"list": [{"MAX_TOKENS": 9}]},
])
def test_cap_and_policy_keys_are_always_refused(options):
    client, fake = make_client(make_settings(allow_provider_options=True))
    response = _post(client, {"prompt": "hi", "provider_options": options})
    assert response.status_code == 400 and fake.modules == []


def test_nested_denied_key_is_named():
    client, _ = make_client(make_settings(allow_provider_options=True))
    response = _post(client, {"prompt": "hi", "provider_options": {"generation": {"max_tokens": 9}}})
    assert "max_tokens" in response.json()["error"]["message"]


def _media_message(**source):
    return {"messages": [{"role": "user", "content": [{"type": "image", "mime_type": "image/png", **source}]}]}


def _replay_message(url):
    replay = {"role": "assistant", "content": "x", "provider": "google",
              "provider_content": {"parts": [{"file_data": {"file_uri": url}}]}}
    return {"messages": [replay, {"role": "user", "content": "more"}]}


@pytest.mark.parametrize("body", [
    _media_message(url=REMOTE_URL), _media_message(file_id=REMOTE_URL), _replay_message(REMOTE_URL),
])
def test_remote_references_are_refused_when_the_flag_is_off(body):
    client, fake = make_client()
    response = _post(client, body)
    assert response.status_code == 403 and response.json()["error"]["type"] == "feature_disabled"
    assert fake.modules == []


def test_plain_file_ids_are_not_remote_references():
    client, _ = make_client()
    assert _post(client, _media_message(file_id="files/abc123")).status_code == 200


@pytest.mark.parametrize("chain", [
    {"model": "ollama/llava"}, {"model": "vllm/qwen-vl"}, {"models": ["openai/gpt-4o", "ollama/llava"]},
])
@pytest.mark.parametrize("source", [{"url": REMOTE_URL}, {"file_id": REMOTE_URL}])
def test_remote_references_never_reach_self_hosted_models(chain, source):
    settings = make_settings(allow_remote_media_urls=True, allowed_models=SELF_HOSTED_ALLOWED)
    client, fake = make_client(settings)
    response = _post(client, {**_media_message(**source), **chain})
    assert response.status_code == 403 and "self-hosted" in response.json()["error"]["message"]
    assert fake.modules == []


def test_remote_references_reach_hosted_models_when_enabled():
    settings = make_settings(allow_remote_media_urls=True, allowed_models=SELF_HOSTED_ALLOWED)
    client, fake = make_client(settings)
    assert _post(client, {**_media_message(file_id=REMOTE_URL), "model": "gemini/gemini-2.5-pro"}).status_code == 200
    assert fake.modules[0].messages[0].media[0].file_id == REMOTE_URL


def test_gateway_embed_names_the_allow_listed_model():
    module = Base(model="openai/text-embedding-3-small", models=[])
    with patch("api.services.llm.router") as router:
        LLMGateway().embed("hi", module, dimensions=8)
    router.embed_content.assert_called_once_with("hi", module=module, dimensions=8,
                                                 model="openai/text-embedding-3-small")


def test_gateway_provider_is_configured_with_the_bare_allow_listed_model():
    provider_class = MagicMock()
    with patch("api.services.llm.get_provider_class", return_value=provider_class) as lookup:
        LLMGateway().provider("openai", Base(model="openai/gpt-image-1", models=[]))
    lookup.assert_called_once_with("openai")
    assert provider_class.call_args.args[1].model == "gpt-image-1"


def test_embeddings_endpoint_passes_only_the_allow_listed_model():
    client, fake = make_client()
    body = {"model": "gemini/text-embedding-004", "input": "hi"}
    assert client.post("/v1/embeddings", headers=AUTH, json=body).status_code == 200
    assert (fake.modules[0].model, fake.modules[0].models) == ("google/text-embedding-004", [])
