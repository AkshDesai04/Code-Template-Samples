"""
The Anthropic endpoints beside message generation: token counting, the Models
API and the Files API (generally available, so the non-beta ``client.files``).
"""

from typing import Any, Optional

from core.llm_models.providers.anthropic.media_handler import PROVIDER_NAME
from core.llm_models.schemas.results import FileReference, ModelInfo

# Fields count_tokens shares with messages.create; generation-only ones such
# as max_tokens, stop_sequences or metadata are not part of its signature.
COUNT_TOKENS_FIELDS: frozenset = frozenset({
    "model", "messages", "system", "tools", "tool_choice", "thinking", "output_config",
    "mcp_servers", "context_management", "betas",
})
BETAS_OPTION: str = "betas"
DEFAULT_UPLOAD_NAME: str = "upload"


def messages_api(client: Any, kwargs: dict) -> Any:
    """Beta features ride on ``client.beta.messages``, which accepts ``betas``."""
    return client.beta.messages if kwargs.get(BETAS_OPTION) else client.messages


def count_tokens(client: Any, kwargs: dict) -> int:
    payload = {key: value for key, value in kwargs.items() if key in COUNT_TOKENS_FIELDS}
    return messages_api(client, payload).count_tokens(**payload).input_tokens


def list_models(client: Any) -> list[ModelInfo]:
    # Iterating the page object auto-paginates across every page.
    return [
        ModelInfo(
            id=model.id,
            provider=PROVIDER_NAME,
            display_name=getattr(model, "display_name", None),
            context_window=getattr(model, "max_input_tokens", None),
            max_output_tokens=getattr(model, "max_tokens", None),
            details={"capabilities": getattr(model, "capabilities", None) or {}},
        )
        for model in client.models.list()
    ]


def upload_file(client: Any, file_bytes: bytes, mime_type: str, name: Optional[str]) -> FileReference:
    stored = client.files.upload(file=(name or DEFAULT_UPLOAD_NAME, file_bytes, mime_type))
    return FileReference(
        id=stored.id,
        provider=PROVIDER_NAME,
        name=getattr(stored, "filename", None) or name,
        mime_type=getattr(stored, "mime_type", None) or mime_type,
        size_bytes=getattr(stored, "size_bytes", None),
    )


def delete_file(client: Any, file_id: str) -> None:
    client.files.delete(file_id)
