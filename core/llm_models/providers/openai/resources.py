"""
Account-level resources: the model list and the Files API.
"""

from typing import Any, List, Optional

from core.llm_models.providers.openai.client import PROVIDER_NAME
from core.llm_models.schemas import FileReference, ModelInfo

# "user_data" is the purpose for files later passed to a model as input
# (input_file / input_image by file_id); fine-tuning and batch use others.
DEFAULT_FILE_PURPOSE: str = "user_data"
DEFAULT_FILE_NAME: str = "upload"


def list_models(client: Any) -> List[ModelInfo]:
    return [
        ModelInfo(id=model.id, provider=PROVIDER_NAME, details={"owned_by": model.owned_by, "created": model.created})
        for model in client.models.list()
    ]


def upload_file(client: Any, file_bytes: bytes, mime_type: str, name: Optional[str] = None,
                purpose: str = DEFAULT_FILE_PURPOSE) -> FileReference:
    stored = client.files.create(file=(name or DEFAULT_FILE_NAME, file_bytes, mime_type), purpose=purpose)
    return FileReference(
        id=stored.id, provider=PROVIDER_NAME, name=stored.filename, mime_type=mime_type, size_bytes=stored.bytes,
    )


def delete_file(client: Any, file_id: str) -> None:
    client.files.delete(file_id)
