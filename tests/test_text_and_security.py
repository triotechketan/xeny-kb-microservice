from __future__ import annotations

from api.security import assert_safe_source_url, detect_pii, sign_webhook, verify_webhook
from chunking.splitter import TokenCounter, chunk_pages, tokenize
from retrieval.rank import BM25Index, fuse_rrf
from utils.errors import Problem


def test_tokenizer_keeps_hindi_and_arabic() -> None:
    tokens = tokenize("रिफंड سياسة uptime")
    assert "रिफंड" in tokens
    assert "سياسة" in tokens
    assert "uptime" in tokens


def test_chunker_respects_size_overlap_and_page_boundary() -> None:
    counter = TokenCounter()
    sentence = "alpha beta gamma delta epsilon zeta eta theta "
    chunks = chunk_pages([(1, sentence * 40), (2, "second page stands alone")], size=48, overlap_ratio=0.25)
    assert len(chunks) > 1
    assert all(chunk.page_from == chunk.page_to for chunk in chunks)
    assert any(chunk.page_from == 2 and "second page" in chunk.text for chunk in chunks)
    page_one = [chunk for chunk in chunks if chunk.page_from == 1]
    assert page_one
    for chunk in page_one:
        assert counter.count(chunk.text) <= 80
    assert any(word in page_one[1].text for word in page_one[0].text.split()[-2:])


def test_heading_is_prefixed() -> None:
    chunks = chunk_pages([(1, "# Refund policy\n\nCredits are issued within thirty days.")], size=200, overlap_ratio=0.1)
    assert chunks
    assert chunks[0].section == "Refund policy"
    assert chunks[0].text.startswith("Refund policy")


def test_bm25_ranks_the_matching_passage_first() -> None:
    index = BM25Index.build(
        [
            ("sla", "Enterprise SLA credits apply automatically when monthly uptime falls below 99.9 percent."),
            ("coffee", "The office coffee machine is cleaned every Friday by the facilities team."),
        ]
    )
    ranked = index.search("What happens when uptime falls below 99.9 percent?", k=2)
    assert ranked[0][0] == "sla"


def test_offline_recall_gate() -> None:
    from retrieval.evaluate import recall_at_5

    assert recall_at_5() >= 0.9


def test_rrf_fuses_both_legs() -> None:
    fused = fuse_rrf([("a", 0.2), ("b", 0.9)], [("b", 4.0), ("a", 0.1)], rrf_k=60)
    assert fused[0][0] == "b"
    assert 0 < fused[0][1] <= 1


def test_pii_flags_india_uae_and_cards() -> None:
    text = "Aadhaar 2345 6789 0123 PAN ABCDE1234F Emirates 784-1990-1234567-1 card 4111111111111111"
    flags = detect_pii(text)
    assert "aadhaar" in flags
    assert "pan" in flags
    assert "emirates_id" in flags
    assert "payment_card" in flags


def test_webhook_signature_round_trip() -> None:
    body = b'{"event":"document.ready"}'
    header = sign_webhook("secret", body, timestamp=1_700_000_000)
    assert verify_webhook("secret", body, header, tolerance_seconds=10**9)
    assert not verify_webhook("other", body, header, tolerance_seconds=10**9)


def test_source_url_blocks_link_local_and_loopback() -> None:
    for url in ("http://127.0.0.1/latest", "http://169.254.169.254/latest", "http://10.0.0.5/a", "file:///etc/passwd"):
        try:
            assert_safe_source_url(url, allow_private=False)
        except Problem as exc:
            assert exc.code in {"source_url_blocked", "source_unreachable"}
        else:
            raise AssertionError(url)
