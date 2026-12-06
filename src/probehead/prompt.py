"""The prompt decides where the classifier reads the model.

The prompt ends with an *answer opener* such as ``{"decision": "`` so that the
last prompt token is exactly where the model is about to write its answer.
Its hidden state is what the heads read.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from .ids import short_hash


@dataclass(frozen=True)
class Prompt:
    question: str
    answer_opener: str = '{"decision": "'
    system: str | None = None
    include_text: bool = True   # include the record's text (input for text models, side text for VLMs)
    text_label: str = "Text"

    @property
    def hash(self) -> str:
        return short_hash(asdict(self))

    def render(self, text: str | None = None) -> str:
        """The user message: the question, then the record's text if any."""
        if isinstance(text, float) and text != text:   # NaN from pandas
            text = None
        if self.include_text and text:
            return f"{self.question}\n\n{self.text_label}:\n{text}"
        return self.question
