"""Tag-based text transformation."""

from src.llm import BaseLanguageModel

from .base import BaseTextTransformer


class TagsTextTransformer(BaseTextTransformer):
    """Append generated retrieval tags to text."""

    def __init__(self, language_model: BaseLanguageModel, tag_count: int = 5) -> None:
        if tag_count < 1:
            raise ValueError("tag_count must be at least 1")
        self.language_model = language_model
        self.tag_count = tag_count

    def transform(self, text: str) -> str:
        """Return the original text followed by generated tags."""
        tags = self.language_model.generate(
            f"Generate exactly {self.tag_count} concise retrieval tags for the "
            "following text. Return only the tags, separated by commas. Do not "
            "include numbering, explanations, or a 'Tags:' prefix.\n\n"
            f"Text: {text}\n\nTags:"
        ).strip()
        return f"{text}\n\nTags: {tags}"
