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
        temperature: float | None = None,
    ) -> list[dict[str, Any]]: ...


class HuggingFaceLanguageModel(BaseLanguageModel):
    """Generate text locally with a compact FLAN-T5 model."""

    def __init__(
        self,
        model_name: str,
        max_new_tokens: int,
        do_sample: bool = False,
        temperature: float = 0.7,
    ) -> None:
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.do_sample = do_sample
        self.temperature = temperature
        self._pipeline: _TextGenerationPipeline | None = None

    def _load(self) -> _TextGenerationPipeline:
        if self._pipeline is not None:
            return self._pipeline
        transformers = import_module("transformers")
        pipeline_factory: Any = transformers.pipeline
        self._pipeline = cast(
            _TextGenerationPipeline,
            pipeline_factory("text-generation", model=self.model_name),
        )
        return self._pipeline

    def generate(self, prompt: str) -> str:
        """Generate deterministic plain text from a prompt."""
        outputs = self._load()(
            prompt,
            max_new_tokens=self.max_new_tokens,
            do_sample=self.do_sample,
            return_full_text=False,
            temperature=self.temperature if self.do_sample else None,
        )
        if not outputs or not isinstance(outputs[0].get("generated_text"), str):
            raise RuntimeError("Hugging Face model returned no generated text")
        return cast(str, outputs[0]["generated_text"]).strip()

    def generate_structured(self, prompt: str) -> StructuredOutput:
        """Generate a JSON object and parse it."""
        generated = self.generate(
            f"{prompt}\nReturn only one valid JSON object without Markdown."
        )
        start = generated.find("{")
        end = generated.rfind("}")
        if start < 0 or end < start:
            raise ValueError("language model output does not contain a JSON object")
        value = json.loads(generated[start : end + 1])
        if not isinstance(value, dict):
            raise TypeError("language model output must be a JSON object")
        return cast(StructuredOutput, value)
