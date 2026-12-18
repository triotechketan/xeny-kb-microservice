"""Build chat messages from the caller's prompt and the retrieved passages.

Retrieve does not call a chat model and does not insert a prompt of its own.
"""

from __future__ import annotations

from prompts.evidence import wrap_evidence


def evidence_messages(
    query: str,
    results: list[dict],
    *,
    system_prompt: str | None = None,
    rules: list[str] | None = None,
    max_tokens: int = 1200,
) -> list[dict[str, str]]:
    evidence = wrap_evidence(results, max_tokens=max_tokens, rules=rules)
    messages: list[dict[str, str]] = []
    prompt = (system_prompt or "").strip()
    if prompt:
        messages.append({"role": "system", "content": prompt})
    messages.append({"role": "user", "content": f"{evidence}\n\nQuestion: {query}"})
    return messages
