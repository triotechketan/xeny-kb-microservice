"""Wrap cited passages. Rules are whatever the caller passes in."""

from __future__ import annotations

from collections.abc import Callable


def wrap_evidence(
    results: list[dict],
    *,
    max_tokens: int = 1200,
    rules: list[str] | None = None,
    count_tokens: Callable[[str], int] | None = None,
) -> str:
    counter = count_tokens or (lambda text: max(1, len(text) // 4))
    blocks: list[str] = []
    used = 0
    for index, hit in enumerate(results, start=1):
        citation = hit.get("citation") or {}
        filename = citation.get("filename", "")
        page_from = citation.get("pageFrom", "")
        page_to = citation.get("pageTo", "")
        block = (
            f'<passage id="{index}" file="{filename}" pages="{page_from}-{page_to}">\n'
            f'{hit.get("text", "")}\n'
            "</passage>"
        )
        tokens = counter(block)
        if blocks and used + tokens > max_tokens:
            break
        blocks.append(block)
        used += tokens
    inner = "\n".join(blocks)
    evidence = f"<retrieved_evidence>\n{inner}\n</retrieved_evidence>"
    lines = [rule.strip() for rule in (rules or []) if rule and rule.strip()]
    if not lines:
        return evidence
    return "<caller_rules>\n" + "\n".join(lines) + "\n</caller_rules>\n" + evidence
