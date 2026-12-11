"""
The single entry point for calling a model.

``ModelRouter`` reads the provider off the "provider/model" name, builds that
provider lazily, and walks the module's fallback chain when a model fails.
Application code should call models through here rather than instantiating a
provider directly.
"""

import time
from typing import Any, Callable, Iterator, List, Optional, TypeVar, Union

from utils.logging import get_logger
from core.llm_models.base_provider import JudgeResult, LLMProvider
from core.llm_models.cost_tracker import cost_tracker
from core.llm_models.errors import AllModelsFailedError
from core.llm_models.model_names import infer_provider, split_model_name
from core.llm_models.registry import get_provider_class
from core.llm_models.schemas import LLMResponse, StreamEvent
from core.modules.base import Base as BaseModule

logger = get_logger("ModelRouter")

DEFAULT_FALLBACK_INDEX = 0
T = TypeVar("T")


class ModelRouter:
    def __init__(self, module: Optional[BaseModule] = None, fallback_index: int = DEFAULT_FALLBACK_INDEX):
        self._default_module = module
        self._default_fallback_index = fallback_index
        if module is not None:
            self.extract_model_chain(module, fallback_index)

    # ------------------------------------------------------------------
    # Model names and providers
    # ------------------------------------------------------------------

    @staticmethod
    def extract_model_chain(module: BaseModule, fallback_index: int = DEFAULT_FALLBACK_INDEX) -> List[str]:
        """Returns the primary model followed by its ordered fallbacks."""
        chain = list(getattr(module, "models", None) or [])
        model = getattr(module, "model", None)
        if model:
            chain.insert(0, model)

        if not chain:
            raise ValueError("Module must specify at least 'model' or 'models'.")
        if not 0 <= fallback_index < len(chain):
            raise ValueError(f"Fallback index {fallback_index} is out of range for chain of length {len(chain)}.")
        return chain[fallback_index:]

    @property
    def _model_chain(self) -> List[str]:
        return self.extract_model_chain(self._resolve_module(None), self._default_fallback_index)

    @staticmethod
    def strip_routing_prefix(model_name: str) -> str:
        return split_model_name(model_name)[1]

    @staticmethod
    def get_provider_by_model_name(model_name: str) -> str:
        provider, _ = split_model_name(model_name)
        if provider:
            return provider

        provider = infer_provider(model_name)
        if provider is None:
            raise ValueError(
                f"Could not determine provider for model '{model_name}'. "
                f"Prefix with provider e.g. 'gemini/{model_name}'."
            )
        logger.warning(f"Model '{model_name}' has no provider prefix; inferred '{provider}'.")
        return provider

    def _build_provider(self, model_name: str, module: BaseModule) -> LLMProvider:
        provider_key = self.get_provider_by_model_name(model_name)
        bare_model = self.strip_routing_prefix(model_name)
        scoped_module = LLMProvider.prepare_module(module.model_copy(update={"model": bare_model}))
        logger.info(f"Routing to provider '{provider_key}' for model '{bare_model}'.")
        return get_provider_class(provider_key)(None, scoped_module)

    def _resolve_module(self, module: Optional[BaseModule]) -> BaseModule:
        target = module if module is not None else self._default_module
        if target is None:
            raise ValueError("A prompt module must be provided.")
        return target

    def _primary_provider(self, module: Optional[BaseModule] = None) -> LLMProvider:
        target = self._resolve_module(module)
        return self._build_provider(self.extract_model_chain(target, self._default_fallback_index)[0], target)

    # ------------------------------------------------------------------
    # Generation, with fallback
    # ------------------------------------------------------------------

    def _run(self, module: Optional[BaseModule], call: Callable[[LLMProvider, dict], T], kwargs: dict) -> T:
        """
        Runs ``call`` against each model in the chain until one succeeds. An
        explicit ``model=`` kwarg targets that model alone. A single-model chain
        raises the provider's own error; a longer one raises AllModelsFailedError.
        """
        target = self._resolve_module(module)
        fallback_index = kwargs.pop("fallback_index", self._default_fallback_index)
        explicit_model = kwargs.pop("model", None)
        chain = [explicit_model] if explicit_model else self.extract_model_chain(target, fallback_index)
        module_name = type(target).__name__
        last_error: Optional[Exception] = None

        for model_name in chain:
            bare_model = self.strip_routing_prefix(model_name)
            started = time.monotonic()
            try:
                provider = self._build_provider(model_name, target)
                return call(provider, {**kwargs, "model": bare_model})
            except Exception as error:
                # With nothing to fall back to, the caller gets the real error.
                if len(chain) == 1:
                    raise
                last_error = error
                duration = time.monotonic() - started
                cost_tracker.record_failed_attempt(module_name, bare_model, duration, error=error)
                logger.warning(f"Model '{model_name}' failed after {duration:.2f}s; trying next fallback.")

        raise AllModelsFailedError(
            f"Failed to get response after trying all models in chain {chain}. Last error: {last_error}"
        ) from last_error

    def generate(self, module: Optional[BaseModule] = None, uploaded_file: Any = None, **kwargs: Any) -> LLMResponse:
        """Returns the full normalised response (text, tool calls, usage, ...)."""
        target = self._resolve_module(module)
        return self._run(target, lambda provider, kw: provider.generate(target, uploaded_file, **kw), kwargs)

    def stream(self, module: Optional[BaseModule] = None, uploaded_file: Any = None, **kwargs: Any) -> Iterator[StreamEvent]:
        """Streams normalised events. Fallback applies until the first event arrives."""
        target = self._resolve_module(module)
        return self._run(target, lambda provider, kw: provider.stream(target, uploaded_file, **kw), kwargs)

    def model_response(self, module: Optional[BaseModule] = None, uploaded_file: Optional[Any] = None, **kwargs: Any) -> Any:
        """Returns text, a parsed object, or a stream. See LLMProvider.model_response."""
        target = self._resolve_module(module)
        return self._run(target, lambda provider, kw: provider.model_response(target, uploaded_file, **kw), kwargs)

    # ------------------------------------------------------------------
    # Everything else goes to the primary model's provider
    # ------------------------------------------------------------------

    provider_for = _primary_provider  # public name, for capability-specific calls

    def upload_media(self, file_bytes: bytes, mime_type: str, module: Optional[BaseModule] = None) -> Any:
        return self._primary_provider(module).upload_media(file_bytes, mime_type)

    def embed_content(self, input_content: Union[str, List[str]], module: Optional[BaseModule] = None, **kwargs: Any) -> Union[List[float], List[List[float]]]:
        if kwargs.get("model"):
            kwargs["model"] = self.strip_routing_prefix(kwargs["model"])
        return self._primary_provider(module).embed_content(input_content, **kwargs)

    def count_tokens(self, module: Optional[BaseModule] = None, uploaded_file: Any = None, **kwargs: Any) -> int:
        return self._primary_provider(module).count_tokens(self._resolve_module(module), uploaded_file, **kwargs)

    def evaluate_response(self, input_prompt: str, generated_output: str, rubric: Optional[str] = None, module: Optional[BaseModule] = None) -> JudgeResult:
        return self._primary_provider(module).evaluate_response(input_prompt, generated_output, rubric)


# Singleton instance
router = ModelRouter()


def router_response(module: BaseModule, uploaded_file: Optional[Any] = None, **kwargs: Any) -> Any:
    """Execute a prompt module using the singleton router."""
    return router.model_response(module, uploaded_file=uploaded_file, **kwargs)


model_response = router_response


def generate(module: BaseModule, uploaded_file: Optional[Any] = None, **kwargs: Any) -> LLMResponse:
    """Execute a prompt module and return the full normalised response."""
    return router.generate(module, uploaded_file=uploaded_file, **kwargs)


def stream(module: BaseModule, uploaded_file: Optional[Any] = None, **kwargs: Any) -> Iterator[StreamEvent]:
    """Execute a prompt module as a stream of normalised events."""
    return router.stream(module, uploaded_file=uploaded_file, **kwargs)


def upload_media(module: BaseModule, file_bytes: bytes, mime_type: str) -> Any:
    """Upload media using the provider defined by the module."""
    return router.upload_media(file_bytes, mime_type, module=module)


def embed_content(module: BaseModule, input_content: Union[str, List[str]], **kwargs: Any) -> Union[List[float], List[List[float]]]:
    """Embed content using the provider defined by the module."""
    return router.embed_content(input_content, module=module, **kwargs)


def evaluate_response(module: BaseModule, input_prompt: str, generated_output: str, rubric: Optional[str] = None) -> JudgeResult:
    """Evaluate response using the provider defined by the module."""
    return router.evaluate_response(input_prompt, generated_output, rubric=rubric, module=module)
