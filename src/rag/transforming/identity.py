"""Identity text transformation."""

from .base import BaseTextTransformer


class IdentityTextTransformer(BaseTextTransformer):
    """Leave text unchanged."""

    def transform(self, text: str) -> str:
        """Return the original text."""
        return text
