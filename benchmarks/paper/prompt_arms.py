"""Shared-prompt wordings for the prompt ablation (fixed in PROMPT_ABLATION_PLAN.md)."""
from __future__ import annotations

from dataclasses import dataclass

import probehead as ph

LABEL_OPENER = '{"label": "'


@dataclass(frozen=True)
class TemplatePrompt(ph.Prompt):
    """A prompt whose user message is ``template`` with ``{text}`` replaced by the record's text."""
    template: str = "{text}"

    def render(self, text: str | None = None) -> str:
        return self.template.replace("{text}", str(text or ""))


ARMS = {
    "classify": ph.Prompt(question="Read the following text and classify it.", answer_opener=LABEL_OPENER),
    "describe": ph.Prompt(question="Read the following text and describe its topic, tone, sentiment and intent.",
                          answer_opener=LABEL_OPENER),
    "none": TemplatePrompt(question="", answer_opener=LABEL_OPENER, template="{text}"),
    "oneword": TemplatePrompt(question="", answer_opener='"', template='This text: "{text}" means in one word:'),
    "meta-topic": ph.Prompt(question="Read the following text and identify its topic.", answer_opener=LABEL_OPENER),
    "meta-sentiment": ph.Prompt(question="Read the following text and identify its sentiment.", answer_opener=LABEL_OPENER),
    "meta-intent": ph.Prompt(question="Read the following text and identify its intent.", answer_opener=LABEL_OPENER),
    # added in the plan's addendum, before any score was seen
    "describe-generic": ph.Prompt(question="Read the following text and describe it.", answer_opener=LABEL_OPENER),
    "classify-attr": ph.Prompt(question="Read the following text and classify it by its topic, tone, sentiment and intent.",
                               answer_opener=LABEL_OPENER),
    "meta-joint": ph.Prompt(question="Read the following text and identify its topic, sentiment and intent.",
                            answer_opener=LABEL_OPENER),
}
META = ("meta-topic", "meta-sentiment", "meta-intent")      # averaged into the arm "meta-avg"
