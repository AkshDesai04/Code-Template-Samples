"""
Turns a prompt module class or instance into a ready-to-use instance.
"""

import inspect
import os
from typing import Any

from utils.io import read_file
from utils.logging import get_logger
from core.modules.base import Base as BaseModule

logger = get_logger("ModuleLoader")


def prepare_module(module: Any) -> BaseModule:
    """
    Instantiates ``module`` if it is a class and loads its prompt from
    ``prompt_path`` when no prompt is set.

    ``prompt_path`` is developer configuration and is read from disk as given.
    Never populate it from user input.
    """
    if inspect.isclass(module):
        try:
            instance = module()
        except Exception as error:
            raise RuntimeError(f"Failed to instantiate module class '{module.__name__}': {error}") from error
    elif isinstance(module, BaseModule):
        instance = module
    else:
        raise TypeError(f"Module must be a subclass or instance of core.modules.base.Base, got {type(module)}")

    prompt_path = getattr(instance, "prompt_path", None)
    if not getattr(instance, "prompt", None) and prompt_path:
        try:
            instance.prompt = read_file(os.path.abspath(prompt_path))
        except Exception as error:
            raise FileNotFoundError(
                f"Could not load prompt for module '{type(instance).__name__}' from '{prompt_path}': {error}"
            ) from error

    # The module itself is never logged: it carries the prompt.
    logger.debug(f"Prepared module {type(instance).__name__}.")
    return instance
