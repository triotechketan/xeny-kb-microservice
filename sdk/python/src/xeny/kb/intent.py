"""Adapter-side intent gate. Greetings and bare acknowledgements skip retrieval."""

from __future__ import annotations

import re

_SKIP = re.compile(
    r"^(hi|hello|hey|thanks|thank you|ok|okay|yes|no|yeah|yep|sure|bye|goodbye|"
    r"good morning|good evening|namaste|shukriya|theek hai|مرحبا|شكرا)[.!\s]*$",
    re.IGNORECASE,
)


def should_retrieve(utterance: str) -> bool:
    text = " ".join(utterance.strip().split())
    if not text:
        return False
    return _SKIP.fullmatch(text) is None
