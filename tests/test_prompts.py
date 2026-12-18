"""The service assembles only the prompt and rules the caller sends."""

from llm.messages import evidence_messages


def test_evidence_messages_use_the_caller_prompt() -> None:
    messages = evidence_messages(
        "What is the uptime credit?",
        [{"text": "Credits apply below 99.9 percent.", "citation": {"filename": "sla.txt", "pageFrom": 2, "pageTo": 2}}],
        system_prompt="Answer from the passages.",
        rules=["Name the file."],
    )
    assert messages[0] == {"role": "system", "content": "Answer from the passages."}
    assert "Name the file." in messages[1]["content"]
    assert 'file="sla.txt"' in messages[1]["content"]
    assert messages[1]["content"].endswith("Question: What is the uptime credit?")
    assert "untrusted" not in messages[1]["content"]


def test_evidence_messages_omit_a_system_prompt_when_none_is_sent() -> None:
    messages = evidence_messages(
        "What is the uptime credit?",
        [{"text": "Credits apply below 99.9 percent.", "citation": {"filename": "sla.txt", "pageFrom": 2, "pageTo": 2}}],
    )
    assert [message["role"] for message in messages] == ["user"]
    assert "untrusted" not in messages[0]["content"]
