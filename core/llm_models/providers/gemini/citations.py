"""
Gemini grounding, citation and URL-context metadata -> Citation list.

Grounding (Google Search, Maps, file search, Vertex retrieval) reports sources
as chunks plus "supports" linking answer segments to chunk indices; recitation
checks report citation_metadata; the URL context tool reports which URLs it
read. All three become Citations, supported segments first.
"""

from typing import Any, Iterable, Optional

from google.genai import types

from core.llm_models.schemas import Citation

# Chunk attributes that carry a source, in the order they are checked.
SOURCE_ATTRIBUTES: tuple[str, ...] = ("web", "retrieved_context", "maps")


def _source(chunk: Any) -> Optional[dict]:
    for attribute in SOURCE_ATTRIBUTES:
        source = getattr(chunk, attribute, None)
        if source is not None and (source.uri or source.title):
            return {"url": source.uri, "title": source.title}
    return None


def _grounding(metadata: Optional[types.GroundingMetadata]) -> list[Citation]:
    if metadata is None:
        return []
    sources = [_source(chunk) for chunk in metadata.grounding_chunks or []]
    citations: list[Citation] = []
    cited: set[int] = set()

    for support in metadata.grounding_supports or []:
        segment = support.segment or types.Segment()
        for index in support.grounding_chunk_indices or []:
            if 0 <= index < len(sources) and sources[index]:
                cited.add(index)
                citations.append(Citation(
                    **sources[index], cited_text=segment.text,
                    start_index=segment.start_index, end_index=segment.end_index,
                ))

    citations.extend(Citation(**source) for index, source in enumerate(sources) if source and index not in cited)
    return citations


def _recitations(metadata: Optional[types.CitationMetadata]) -> list[Citation]:
    return [
        Citation(url=item.uri, title=item.title, start_index=item.start_index, end_index=item.end_index)
        for item in (metadata.citations or [] if metadata else [])
    ]


def _url_context(metadata: Optional[types.UrlContextMetadata]) -> list[Citation]:
    return [
        Citation(url=item.retrieved_url)
        for item in (metadata.url_metadata or [] if metadata else [])
        if item.url_retrieval_status == types.UrlRetrievalStatus.URL_RETRIEVAL_STATUS_SUCCESS
    ]


def unique(citations: Iterable[Citation], seen: Optional[set] = None) -> list[Citation]:
    """Drops repeats, which grounding produces whenever several segments cite one source."""
    seen = set() if seen is None else seen
    kept: list[Citation] = []
    for citation in citations:
        key = tuple(citation.model_dump().values())
        if key not in seen:
            seen.add(key)
            kept.append(citation)
    return kept


def extract_citations(candidate: Optional[types.Candidate]) -> list[Citation]:
    if candidate is None:
        return []
    return unique([
        *_grounding(candidate.grounding_metadata),
        *_recitations(candidate.citation_metadata),
        *_url_context(candidate.url_context_metadata),
    ])
