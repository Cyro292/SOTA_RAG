"""Modal-backed language-model wrapper."""

import pickle
from collections.abc import Sequence
from importlib import import_module
from typing import Any, cast

from src.llm import BaseLanguageModel, StructuredOutput


class ModalLanguageModel(BaseLanguageModel):
    """Run another language model in a deployed Modal container."""

    def __init__(
        self,
        language_model: BaseLanguageModel,
        app_name: str = "sota-rag-modal",
        class_name: str = "RemoteLanguageModel",
    ) -> None:
        serialized = pickle.dumps(language_model)
        if len(serialized) > 16 * 1024:
            raise ValueError(
                "language model is already loaded or too large for a Modal parameter; "
                "wrap a newly constructed lazy language model"
            )
        modal: Any = import_module("modal")
        remote_class = modal.Cls.from_name(app_name, class_name)
        self._remote = remote_class(model_bytes=serialized)

    def generate(self, prompt: str) -> str:
        """Generate text remotely."""
        return cast(str, self._remote.generate.remote(prompt))

    def generate_many(self, prompts: Sequence[str]) -> tuple[str, ...]:
        """Generate a prompt batch in one remote invocation."""
        result = self._remote.generate_many.remote(list(prompts))
        return cast(tuple[str, ...], result)

    def generate_structured(self, prompt: str) -> StructuredOutput:
        """Generate structured output remotely."""
        return cast(StructuredOutput, self._remote.generate_structured.remote(prompt))

    def generate_structured_many(
        self, prompts: Sequence[str]
    ) -> tuple[StructuredOutput, ...]:
        """Generate a structured-output batch in one remote invocation."""
        result = self._remote.generate_structured_many.remote(list(prompts))
        return cast(tuple[StructuredOutput, ...], result)
