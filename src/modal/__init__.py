"""Modal wrappers for remote model execution."""

from .encoder import ModalEncoder
from .llm import ModalLanguageModel

__all__ = ["ModalEncoder", "ModalLanguageModel"]
