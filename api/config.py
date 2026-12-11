"""
Runtime configuration of the HTTP layer, read from the environment and ``.env``.

Defaults are chosen to fail closed: an unset ``ENVIRONMENT`` is treated as
production, the model allow-list denies everything outside development, and
every client-controlled escape hatch (provider options, native tools, remote
media URLs) is off until an operator turns it on.
"""

from functools import lru_cache
from typing import Annotated, Literal

from fastapi import Request
from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

ENV_FILE: str = ".env"
LIST_SEPARATOR: str = ","
WILDCARD_ORIGIN: str = "*"
DEFAULT_UPLOAD_MIME_TYPES: tuple[str, ...] = (
    "image/png", "image/jpeg", "image/webp", "image/gif",
    "application/pdf", "text/plain", "text/markdown", "text/csv",
    "audio/mpeg", "audio/mp3", "audio/wav", "audio/x-wav", "audio/webm", "audio/ogg", "audio/flac", "audio/mp4",
    "video/mp4", "video/webm",
)

Environment = Literal["development", "staging", "production"]
CommaList = Annotated[list[str], NoDecode]


class Settings(BaseSettings):
    # populate_by_name: Python callers keep using field names despite the alias below.
    model_config = SettingsConfigDict(env_file=ENV_FILE, extra="ignore", frozen=True, populate_by_name=True)

    environment: Environment = "production"

    # Authentication. ``api_keys`` is normally left unset so the keys are
    # resolved through utils.env.get_secret (and so AWS Secrets Manager).
    api_keys: SecretStr | None = None
    api_auth_disabled: bool = False

    # Models and cost controls.
    default_model: str | None = None
    allowed_models: CommaList = Field(default_factory=list)
    max_output_tokens: int = Field(default=4096, ge=1)
    max_messages: int = Field(default=100, ge=1)
    max_tools: int = Field(default=32, ge=0)
    max_embedding_inputs: int = Field(default=128, ge=1)
    max_candidate_count: int = Field(default=1, ge=1)
    max_image_count: int = Field(default=4, ge=1)
    llm_timeout_seconds: float = Field(default=120.0, gt=0)
    # LLM_MAX_RETRIES is the deprecated name of the same setting, still read.
    llm_max_attempts: int = Field(
        default=2, ge=1,
        validation_alias=AliasChoices("llm_max_attempts", "llm_max_retries"),
        description="Total attempts per model call, the first one included (1 = no retry).",
    )

    # Abuse controls.
    rate_limit_per_minute: int = Field(default=60, ge=0)
    rate_limit_max_clients: int = Field(default=10_000, ge=1)
    auth_failures_per_minute: int = Field(
        default=10, ge=0,
        description="Failed authentications allowed per client IP per minute before 429 (0 = unlimited).",
    )
    max_request_bytes: int = Field(default=26_214_400, ge=1024)
    max_upload_bytes: int = Field(default=10_485_760, ge=1)
    max_upload_files: int = Field(default=4, ge=1)
    allowed_upload_mime_types: CommaList = Field(default_factory=lambda: list(DEFAULT_UPLOAD_MIME_TYPES))

    # Client-controlled escape hatches, all off by default.
    allow_remote_media_urls: bool = False
    allow_provider_options: bool = Field(
        default=False,
        description=(
            "Trusted callers only: forwards provider_options to the SDK call as-is. Cap- and "
            "policy-bearing keys are refused, but the deny-list cannot anticipate every SDK option."
        ),
    )
    allow_native_tools: bool = False

    # HTTP hardening.
    cors_allow_origins: CommaList = Field(default_factory=list)
    cors_allow_credentials: bool = False
    allowed_hosts: CommaList = Field(default_factory=list)
    trust_proxy_headers: bool = False
    docs_enabled: bool | None = None

    @field_validator("allowed_models", "allowed_upload_mime_types", "cors_allow_origins", "allowed_hosts", mode="before")
    @classmethod
    def _split_comma_list(cls, value: object) -> object:
        """Env vars arrive as "a,b,c"; Python callers may pass a real list."""
        if isinstance(value, str):
            return [item.strip() for item in value.split(LIST_SEPARATOR) if item.strip()]
        return value

    @model_validator(mode="after")
    def _reject_unsafe_combinations(self) -> "Settings":
        if self.api_auth_disabled and self.is_production:
            raise ValueError("API_AUTH_DISABLED cannot be used when ENVIRONMENT=production.")
        if self.cors_allow_credentials and WILDCARD_ORIGIN in self.cors_allow_origins:
            raise ValueError("CORS_ALLOW_ORIGINS='*' cannot be combined with CORS_ALLOW_CREDENTIALS=true.")
        return self

    @property
    def is_production(self) -> bool:
        return self.environment == "production"

    @property
    def is_development(self) -> bool:
        return self.environment == "development"

    @property
    def docs_visible(self) -> bool:
        return self.docs_enabled if self.docs_enabled is not None else not self.is_production


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings, read once."""
    return Settings()


def settings_dependency(request: Request) -> Settings:
    """The settings the running app was built with (not the global ones), so tests can inject their own."""
    return request.app.state.settings
