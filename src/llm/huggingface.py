"""Small local Hugging Face language model."""

import json
from importlib import import_module
from typing import Any, Protocol, cast

from .base import BaseLanguageModel, StructuredOutput


class _TextGenerationPipeline(Protocol):
    def __call__(
        self,
        prompt: str,
        max_new_tokens: int,
        do_sample: bool,
        return_full_text: bool,
    ) -> list[dict[str, Any]]: ...


class HuggingFaceLanguageModel(BaseLanguageModel):
    """Generate text locally with a compact FLAN-T5 model."""

    def __init__(
        self,
        model_name: str,
        max_new_tokens: int,
    ) -> None:
        transformers = import_module("transformers")
        pipeline_factory: Any = transformers.pipeline
        self._pipeline = cast(
            _TextGenerationPipeline,
            pipeline_factory("text-generation", model=model_name),
        )
        self.max_new_tokens = max_new_tokens

    def generate(self, prompt: str) -> str:
        """Generate deterministic plain text from a prompt."""
        outputs = self._pipeline(
            prompt,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            return_full_text=False,
        )
        if not outputs or not isinstance(outputs[0].get("generated_text"), str):
            raise RuntimeError("Hugging Face model returned no generated text")
        return cast(str, outputs[0]["generated_text"]).strip()

    def generate_structured(self, prompt: str) -> StructuredOutput:
        """Generate a JSON object and parse it."""
        generated = self.generate(
            f"{prompt}\nReturn only one valid JSON object without Markdown."
        )
        value = json.loads(generated)
        if not isinstance(value, dict):
            raise TypeError("language model output must be a JSON object")
        return cast(StructuredOutput, value)
