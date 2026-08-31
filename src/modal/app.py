"""Deploy remote Modal encoder and language-model services."""

import os
import pickle
import sys
from importlib import import_module
from typing import Any, cast

from src.db import MultiVector
from src.llm import BaseLanguageModel, StructuredOutput
from src.rag.encoding import BaseEncoder

modal: Any = import_module("modal")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_requirements("requirements.txt")
    .add_local_python_source("src")
    .add_local_python_source("scripts")
)
app = modal.App("sota-rag-modal")
benchmark_volume = modal.Volume.from_name("sota-rag-benchmarks", create_if_missing=True)


@app.cls(image=image, gpu="A10G", scaledown_window=300, timeout=600)
class RemoteEncoder:
    """Keep one serialized encoder warm in a Modal container."""

    encoder_bytes: bytes = modal.parameter()
    encoder: BaseEncoder

    @modal.enter()
    def load(self) -> None:
        """Deserialize and initialize the encoder on first use."""
        self.encoder = cast(BaseEncoder, pickle.loads(self.encoder_bytes))

    @modal.method()
    def encode_query(self, text: str) -> MultiVector:
        """Encode one query."""
        return self.encoder.encode_query(text)

    @modal.method()
    def encode_document(self, text: str) -> MultiVector:
        """Encode one document."""
        return self.encoder.encode_document(text)

    @modal.method()
    def encode_queries(self, texts: list[str]) -> tuple[MultiVector, ...]:
        """Encode a query batch."""
        return self.encoder.encode_queries(texts)

    @modal.method()
    def encode_documents(self, texts: list[str]) -> tuple[MultiVector, ...]:
        """Encode a document batch."""
        return self.encoder.encode_documents(texts)


@app.cls(image=image, gpu="A10G", scaledown_window=300, timeout=600)
class RemoteLanguageModel:
    """Keep one serialized language model warm in a Modal container."""

    model_bytes: bytes = modal.parameter()
    model: BaseLanguageModel

    @modal.enter()
    def load(self) -> None:
        """Deserialize and initialize the language model on first use."""
        self.model = cast(BaseLanguageModel, pickle.loads(self.model_bytes))

    @modal.method()
    def generate(self, prompt: str) -> str:
        """Generate text for one prompt."""
        return self.model.generate(prompt)

    @modal.method()
    def generate_many(self, prompts: list[str]) -> tuple[str, ...]:
        """Generate text for a prompt batch."""
        return self.model.generate_many(prompts)

    @modal.method()
    def generate_structured(self, prompt: str) -> StructuredOutput:
        """Generate structured output for one prompt."""
        return self.model.generate_structured(prompt)

    @modal.method()
    def generate_structured_many(
        self, prompts: list[str]
    ) -> tuple[StructuredOutput, ...]:
        """Generate structured output for a prompt batch."""
        return self.model.generate_structured_many(prompts)


@app.function(
    image=image,
    gpu="A10G",
    cpu=8,
    memory=32768,
    timeout=86400,
    volumes={"/data": benchmark_volume},
)
def run_benchmark(method: str) -> None:
    """Run one retrieval method against the 4,000-document benchmark."""
    supported = {
        "bm25",
        "dense",
        "hyde",
        "tags",
        "colbertv2",
        "colbertv2-hyde",
        "colbertv2-tags",
        "literag-local",
        "literag-global",
        "literag-hybrid",
    }
    if method not in supported:
        raise ValueError(f"unsupported benchmark method: {method}")
    workdir = f"/data/benchmark-4000/{method}"
    os.makedirs(workdir, exist_ok=True)
    os.chdir(workdir)
    sys.argv = [
        "benchmark_retrieval.py",
        "--documents",
        "4000",
        "--queries",
        "699",
        "--limit",
        "10",
        "--token-limit",
        "128",
        "--indexing-batch-size",
        "128",
        "--database",
        "indices/benchmark.sqlite3",
        "--backend",
        "ivfpq",
        "--device",
        "cuda",
        "--colbert-document-length",
        "128",
        "--torch-threads",
        "8",
        "--language-model",
        "Qwen/Qwen2.5-1.5B-Instruct",
        "--methods",
        method,
    ]
    from scripts.benchmark_retrieval import main

    main()
    benchmark_volume.commit()
