"""Modal-backed encoder wrapper."""

import pickle
from collections.abc import Sequence
from importlib import import_module
from typing import Any, cast

from src.db import MultiVector
from src.rag.encoding import BaseEncoder


class ModalEncoder(BaseEncoder):
    """Run another encoder in a deployed Modal container."""

    def __init__(
        self,
        encoding: BaseEncoder,
        app_name: str = "sota-rag-modal",
        class_name: str = "RemoteEncoder",
    ) -> None:
        serialized = pickle.dumps(encoding)
        if len(serialized) > 16 * 1024:
            raise ValueError(
                "encoding is already loaded or too large for a Modal parameter; "
                "wrap a newly constructed lazy encoder"
            )
        modal: Any = import_module("modal")
        remote_class = modal.Cls.from_name(app_name, class_name)
        self._remote = remote_class(encoder_bytes=serialized)

    def encode_query(self, text: str) -> MultiVector:
        """Encode one query remotely."""
        return cast(MultiVector, self._remote.encode_query.remote(text))

    def encode_document(self, text: str) -> MultiVector:
        """Encode one document remotely."""
        return cast(MultiVector, self._remote.encode_document.remote(text))

    def encode_queries(self, texts: Sequence[str]) -> tuple[MultiVector, ...]:
        """Encode a query batch in one remote invocation."""
        result = self._remote.encode_queries.remote(list(texts))
        return cast(tuple[MultiVector, ...], result)

    def encode_documents(self, texts: Sequence[str]) -> tuple[MultiVector, ...]:
        """Encode a document batch in one remote invocation."""
        result = self._remote.encode_documents.remote(list(texts))
        return cast(tuple[MultiVector, ...], result)
