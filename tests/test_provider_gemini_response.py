"""
Offline unit tests for Gemini response parsing and streaming.
"""

import pytest
from google.genai import types

from core.llm_models.errors import ContentFilterError
from core.llm_models.providers.gemini.response_handler import map_finish_reason, parse_response
from core.llm_models.providers.gemini.stream_handler import stream_events
from core.modules.base import Base
from tests.test_provider_gemini_support import make_provider, response, usage

pytestmark = [pytest.mark.providers, pytest.mark.unit]


def test_text_thoughts_and_usage_normalisation():
    parsed = parse_response(response(
        types.Part(text="Let me think.", thought=True), types.Part(text="Answer"),
        usage_metadata=usage(prompt=100, cached=30, candidates=20, thoughts=12, tool_use=5),
    ))
    assert parsed.text == "Answer" and parsed.reasoning == "Let me think."
    usage_out = parsed.usage
    assert (usage_out.input_tokens, usage_out.cached_tokens) == (75, 30)
    assert (usage_out.output_tokens, usage_out.reasoning_tokens) == (32, 12)
    assert parsed.response_id == "resp-1" and parsed.finish_reason == "stop"


def test_function_calls_get_ids_and_message_keeps_native_content():
    parsed = parse_response(response(
        types.Part(function_call=types.FunctionCall(name="a", args={"x": 1}), thought_signature=b"sig"),
        types.Part(function_call=types.FunctionCall(id="call-2", name="b", args={})),
    ))
    first, second = parsed.tool_calls
    assert first.id.startswith("gemini-call-") and first.arguments == {"x": 1}
    assert second.id == "call-2" and parsed.finish_reason == "tool_calls"
    assert parsed.message.tool_calls == parsed.tool_calls
    native = parsed.message.provider_content
    assert native["role"] == "model" and native["parts"][0]["thought_signature"] == "c2ln"
    assert types.Content.model_validate(native).parts[0].thought_signature == b"sig"


def test_code_execution_and_generated_media():
    parsed = parse_response(response(
        types.Part(executable_code=types.ExecutableCode(code="print(1)", language="PYTHON")),
        types.Part(code_execution_result=types.CodeExecutionResult(outcome="OUTCOME_OK", output="1")),
        types.Part(inline_data=types.Blob(data=b"\x89PNG", mime_type="image/png")),
    ))
    assert "```python\nprint(1)\n```" in parsed.text and "```output\n1\n```" in parsed.text
    assert parsed.media[0].type == "image" and parsed.media[0].to_bytes() == b"\x89PNG"


@pytest.mark.parametrize("reason, expected", [
    ("STOP", "stop"), ("MAX_TOKENS", "length"), ("SAFETY", "content_filter"), ("RECITATION", "content_filter"),
    ("MALFORMED_FUNCTION_CALL", "other"), (types.FinishReason.PROHIBITED_CONTENT, "content_filter"), (None, None),
])
def test_finish_reason_mapping(reason, expected):
    assert map_finish_reason(reason) == expected


def test_citations_from_grounding_recitation_and_url_context():
    grounding = types.GroundingMetadata(
        grounding_chunks=[
            types.GroundingChunk(web=types.GroundingChunkWeb(uri="https://a", title="A")),
            types.GroundingChunk(web=types.GroundingChunkWeb(uri="https://b", title="B")),
        ],
        grounding_supports=[
            types.GroundingSupport(segment=types.Segment(text="fact", start_index=0, end_index=4),
                                   grounding_chunk_indices=[0, 0]),
        ],
    )
    parsed = parse_response(response(
        types.Part(text="fact"), grounding_metadata=grounding,
        citation_metadata=types.CitationMetadata(citations=[types.Citation(uri="https://c", start_index=1)]),
        url_context_metadata=types.UrlContextMetadata(url_metadata=[
            types.UrlMetadata(retrieved_url="https://d", url_retrieval_status="URL_RETRIEVAL_STATUS_SUCCESS"),
            types.UrlMetadata(retrieved_url="https://e", url_retrieval_status="URL_RETRIEVAL_STATUS_ERROR"),
        ]),
    ))
    urls = [citation.url for citation in parsed.citations]
    assert urls == ["https://a", "https://b", "https://c", "https://d"]
    assert parsed.citations[0].cited_text == "fact" and parsed.citations[0].end_index == 4


def test_logprobs_are_flattened():
    logprobs = types.LogprobsResult(
        chosen_candidates=[types.LogprobsResultCandidate(token="Hi", log_probability=-0.1)],
        top_candidates=[types.LogprobsResultTopCandidates(candidates=[
            types.LogprobsResultCandidate(token="Hi", log_probability=-0.1),
            types.LogprobsResultCandidate(token="Hey", log_probability=-2.0),
        ])],
    )
    parsed = parse_response(response(types.Part(text="Hi"), logprobs_result=logprobs))
    assert parsed.logprobs[0]["token"] == "Hi" and parsed.logprobs[0]["top_logprobs"][1]["token"] == "Hey"


def test_stream_emits_events_and_assembles_response():
    chunks = [
        response(types.Part(text="Hmm ", thought=True), finish=None),
        response(types.Part(text="Hel"), finish=None),
        response(types.Part(text="lo", thought_signature=b"sig"), finish=None),
        response(types.Part(function_call=types.FunctionCall(name="f", args={})),
                 usage_metadata=usage(prompt=8, candidates=4)),
    ]
    events = list(stream_events(iter(chunks), "gemini-2.5-flash"))
    kinds = [event.type for event in events]
    assert kinds == ["reasoning", "text", "text", "tool_call", "usage", "done"]

    final = events[-1].response
    assert final.text == "Hello" and final.reasoning == "Hmm" and final.finish_reason == "tool_calls"
    assert final.usage.input_tokens == 8 and final.response_id == "resp-1"
    native = types.Content.model_validate(final.message.provider_content)
    assert [part.text for part in native.parts[:2]] == ["Hmm ", "Hello"]
    assert native.parts[1].thought_signature == b"sig" and native.parts[2].function_call.name == "f"


def test_stream_through_provider_and_blocked_prompt():
    provider, client = make_provider()
    client.models.generate_content_stream.return_value = iter([
        response(types.Part(text="Hi"), finish="MAX_TOKENS", usage_metadata=usage()),
    ])
    events = list(provider.stream(Base(prompt="hello")))
    assert events[-1].response.text == "Hi" and events[-1].response.finish_reason == "length"

    blocked = types.GenerateContentResponse(
        prompt_feedback=types.GenerateContentResponsePromptFeedback(block_reason="SAFETY"),
    )
    with pytest.raises(ContentFilterError):
        list(stream_events(iter([blocked]), "gemini-2.5-flash"))
