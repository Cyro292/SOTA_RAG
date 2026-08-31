"""ColBERTv2 multi-vector encoder."""

import string
from importlib import import_module
from typing import Any, cast

from src.db import MultiVector

from .base import BaseEncoder


class ColBERTv2Encoder(BaseEncoder):
    """Own the ColBERTv2 model and apply role-specific encoding."""

    def __init__(
        self,
        model_name: str,
        query_max_length: int,
        document_max_length: int,
        device: str,
        torch_threads: int,
    ) -> None:
        if query_max_length < 3 or document_max_length < 3:
            raise ValueError("ColBERT sequence lengths must be at least 3")
        if torch_threads <= 0:
            raise ValueError("torch_threads must be positive")
        self.model_name = model_name
        self.query_max_length = query_max_length
        self.document_max_length = document_max_length
        self.device = device
        self.torch_threads = torch_threads
        self._loaded = False

    def _load(self) -> None:
        if self._loaded:
            return
        self._torch: Any = import_module("torch")
        self._torch.set_num_threads(self.torch_threads)
        self._torch.set_num_interop_threads(1)
        transformers: Any = import_module("transformers")
        huggingface_hub: Any = import_module("huggingface_hub")
        safetensors: Any = import_module("safetensors")
        self._tokenizer = transformers.AutoTokenizer.from_pretrained(self.model_name)
        self._punctuation_token_ids = {
            token_id
            for symbol in string.punctuation
            for token_id in self._tokenizer.encode(symbol, add_special_tokens=False)
        }
        self._model = transformers.BertModel.from_pretrained(self.model_name).to(
            self.device
        )
        checkpoint = huggingface_hub.hf_hub_download(
            self.model_name, "model.safetensors"
        )
        with safetensors.safe_open(checkpoint, framework="pt", device="cpu") as weights:
            projection_weight = weights.get_tensor("linear.weight")
        self._projection = self._torch.nn.Linear(
            int(projection_weight.shape[1]),
            int(projection_weight.shape[0]),
            bias=False,
        ).to(self.device)
        self._projection.load_state_dict({"weight": projection_weight})
        self._model.eval()
        self._projection.eval()
        self._loaded = True

    def encode_query(self, text: str) -> MultiVector:
        """Encode query tokens with mask-token expansion."""
        return self._encode(text, "[unused0]", self.query_max_length, True, False)

    def encode_document(self, text: str) -> MultiVector:
        """Encode document tokens without padding or punctuation vectors."""
        return self._encode(
            text, "[unused1]", self.document_max_length, False, True
        )

    def _encode(
        self,
        text: str,
        marker: str,
        max_length: int,
        expand_padding: bool,
        remove_punctuation: bool,
    ) -> MultiVector:
        self._load()
        inputs = self._tokenizer(
            f"{marker} {text}",
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        if expand_padding:
            padding = input_ids == self._tokenizer.pad_token_id
            input_ids[padding] = self._tokenizer.mask_token_id
        model_inputs = {
            "input_ids": input_ids.to(self.device),
            "attention_mask": attention_mask.to(self.device),
        }
        with self._torch.no_grad():
            hidden = self._model(**model_inputs).last_hidden_state
            projected = self._projection(hidden)
            normalized = self._torch.nn.functional.normalize(projected, p=2, dim=2)
        if expand_padding:
            token_mask = self._torch.ones_like(
                model_inputs["attention_mask"][0], dtype=self._torch.bool
            )
        else:
            token_mask = model_inputs["attention_mask"][0].bool()
        if remove_punctuation:
            for token_id in self._punctuation_token_ids:
                token_mask &= model_inputs["input_ids"][0] != token_id
        vectors = normalized[0][token_mask]
        values = cast(list[list[float]], vectors.detach().cpu().tolist())
        return tuple(tuple(float(value) for value in vector) for vector in values)
