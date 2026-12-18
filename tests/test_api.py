from __future__ import annotations

import asyncio
from decimal import Decimal

from tests.conftest import auth

SLA = (
    "Enterprise SLA credits apply automatically when monthly uptime falls below 99.9 percent. "
    "Customers receive service credits on the next invoice."
)
COFFEE = "The office coffee machine is cleaned every Friday by the facilities team."


async def _corpus(client, key: str = "key-a", name: str = "Enterprise SLA") -> str:
    response = await client.post(
        "/v1/corpora",
        headers=auth(key, f"corpus-{name}-{key}"),
        json={"name": name, "orgId": "org_other"},
    )
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["orgId"] == ("org_b" if key == "key-b" else "org_a")
    assert "org_id" not in body
    return body["id"]


async def _upload(client, corpus_id: str, filename: str, content: bytes, key: str = "key-a", mime: str = "text/plain") -> dict:
    response = await client.post(
        f"/v1/corpora/{corpus_id}/documents",
        headers=auth(key, f"doc-{filename}-{corpus_id}"),
        files={"file": (filename, content, mime)},
    )
    assert response.status_code == 202, response.text
    return response.json()


async def test_openapi_lists_section_8_contracts(api) -> None:
    _app, client = api
    spec = (await client.get("/openapi.json")).json()
    paths = spec["paths"]
    for path in (
        "/v1/corpora",
        "/v1/corpora/{corpus_id}/documents",
        "/v1/jobs/{job_id}",
        "/v1/documents/{document_id}",
        "/v1/retrieve",
        "/v1/agents/{agent_id}/bindings",
        "/v1/usage",
    ):
        assert path in paths
    assert "Problem" in spec["components"]["schemas"]


async def test_ingest_retrieve_usage_and_gateway(api) -> None:
    _app, client = api
    corpus_id = await _corpus(client)
    accepted = await _upload(client, corpus_id, "enterprise_msa_2026.txt", SLA.encode())
    job = await client.get(f"/v1/jobs/{accepted['jobId']}", headers=auth("key-a"))
    assert job.status_code == 200
    body = job.json()
    assert body["state"] == "ready"
    assert body["metrics"]["chunks"] >= 1
    assert body["metrics"]["embedTokens"] > 0

    other = await _upload(client, corpus_id, "facilities.txt", COFFEE.encode())
    other_job = await client.get(f"/v1/jobs/{other['jobId']}", headers=auth("key-a"))
    assert other_job.json()["state"] == "ready"

    found = await client.post(
        "/v1/retrieve",
        headers=auth("key-a", "retrieve-1"),
        json={"query": "What happens when uptime falls below 99.9%?", "corpusId": corpus_id, "timeoutMs": 350},
    )
    assert found.status_code == 200, found.text
    payload = found.json()
    assert payload["degraded"] is False
    assert payload["searchMode"] == "hybrid_rrf"
    assert payload["corpusId"] == corpus_id
    assert payload["model"] == "local-hash@1"
    assert payload["results"]
    assert "99.9" in payload["results"][0]["text"]
    assert payload["retrieval"] == {
        "dense": "cosine",
        "sparse": "okapi_bm25",
        "fusion": "reciprocal_rank_fusion",
        "rrfK": 60,
    }
    citation = payload["results"][0]["citation"]
    assert citation["filename"] == "enterprise_msa_2026.txt"
    assert citation["pageFrom"] >= 1
    assert citation["pageTo"] >= citation["pageFrom"]
    assert payload["usage"]["billableUnits"] == 1
    assert payload["cached"] is False
    assert payload["usage"]["returned"] >= 1
    assert payload["messages"][0]["role"] == "user"
    assert "untrusted" not in payload["messages"][0]["content"]

    prompted = await client.post(
        "/v1/retrieve",
        headers=auth("key-a", "retrieve-prompt"),
        json={
            "query": "What happens when uptime falls below 99.9%?",
            "corpusId": corpus_id,
            "timeoutMs": 15000,
            "systemPrompt": "Answer from the passages.",
            "rules": ["Name the file."],
            "denseK": 5,
            "sparseK": 5,
            "rrfK": 60,
        },
    )
    assert prompted.status_code == 200, prompted.text
    prompted_body = prompted.json()
    assert prompted_body["cached"] is True
    assert prompted_body["messages"][0] == {"role": "system", "content": "Answer from the passages."}
    assert "Name the file." in prompted_body["messages"][1]["content"]
    assert prompted_body["results"] == payload["results"]

    replay = await client.post(
        "/v1/retrieve",
        headers=auth("key-a", "retrieve-1"),
        json={"query": "What happens when uptime falls below 99.9%?", "corpusId": corpus_id, "timeoutMs": 350},
    )
    assert replay.json()["requestId"] == payload["requestId"]

    repeated = await client.post(
        "/v1/retrieve",
        headers=auth("key-a", "retrieve-2"),
        json={"query": "  what happens when uptime falls below 99.9%?  ", "corpusId": corpus_id, "timeoutMs": 350},
    )
    assert repeated.status_code == 200
    again = repeated.json()
    assert again["cached"] is True
    assert again["requestId"] != payload["requestId"]
    assert again["results"] == payload["results"]
    assert again["usage"]["billableUnits"] == 0

    usage = await client.get("/v1/usage", headers=auth("key-a"))
    meters = {item["meter"] for item in usage.json()["series"]}
    assert "retrieve" in meters
    assert "ingest" in meters
    assert usage.json()["totalCredits"] > 0

    gateway = await client.post(
        "/api/v1/kb/corpora",
        headers=auth("key-a", "gateway-corpus"),
        json={"name": "Gateway"},
    )
    assert gateway.status_code == 201
    assert gateway.json()["id"].startswith("crp_")


async def test_tenant_isolation(api) -> None:
    _app, client = api
    corpus_id = await _corpus(client)
    accepted = await _upload(client, corpus_id, "secret.txt", b"ALPHA-ONLY-PHRASE is confidential to org A.")
    assert (await client.get(f"/v1/jobs/{accepted['jobId']}", headers=auth("key-a"))).json()["state"] == "ready"

    leaked = await client.post(
        "/v1/retrieve",
        headers=auth("key-b"),
        json={"query": "ALPHA-ONLY-PHRASE", "corpusId": corpus_id},
    )
    assert leaked.status_code == 404
    assert leaked.headers["content-type"].startswith("application/problem+json")
    assert leaked.json()["code"] == "corpus_not_found"

    assert (await client.get(f"/v1/corpora/{corpus_id}", headers=auth("key-b"))).status_code == 404
    assert (await client.get(f"/v1/jobs/{accepted['jobId']}", headers=auth("key-b"))).status_code == 404
    assert (await client.get(f"/v1/documents/{accepted['id']}", headers=auth("key-b"))).status_code == 404
    listing = await client.get("/v1/corpora", headers=auth("key-b"))
    assert all(item["id"] != corpus_id for item in listing.json()["items"])

    owner = await client.post(
        "/v1/retrieve",
        headers=auth("key-a"),
        json={"query": "ALPHA-ONLY-PHRASE", "corpusId": corpus_id},
    )
    assert owner.status_code == 200
    assert "ALPHA-ONLY-PHRASE" in owner.json()["results"][0]["text"]


async def test_delete_purges_retrieval(api) -> None:
    _app, client = api
    corpus_id = await _corpus(client)
    accepted = await _upload(client, corpus_id, "gone.txt", b"DELETE-ME-PHRASE should not survive.")
    document_id = accepted["id"]
    removed = await client.delete(f"/v1/documents/{document_id}", headers=auth("key-a"))
    assert removed.status_code == 204
    assert (await client.get(f"/v1/documents/{document_id}", headers=auth("key-a"))).status_code == 404
    found = await client.post(
        "/v1/retrieve",
        headers=auth("key-a"),
        json={"query": "DELETE-ME-PHRASE", "corpusId": corpus_id},
    )
    assert found.status_code == 200
    assert found.json()["results"] == []


async def test_idempotency_and_scope(api) -> None:
    _app, client = api
    first = await client.post("/v1/corpora", headers=auth("key-a", "same-key"), json={"name": "One"})
    second = await client.post("/v1/corpora", headers=auth("key-a", "same-key"), json={"name": "One"})
    assert first.json()["id"] == second.json()["id"]
    conflict = await client.post("/v1/corpora", headers=auth("key-a", "same-key"), json={"name": "Two"})
    assert conflict.status_code == 409
    assert conflict.json()["code"] == "idempotency_conflict"
    missing = await client.post("/v1/corpora", headers=auth("key-a"), json={"name": "No key"})
    assert missing.status_code == 400
    assert missing.json()["code"] == "idempotency_key_required"
    forbidden = await client.post("/v1/corpora", headers=auth("key-retrieve", "ret"), json={"name": "Nope"})
    assert forbidden.status_code == 403
    assert forbidden.json()["code"] == "insufficient_scope"


async def test_wallet_fail_open_and_upload_payment_required(api) -> None:
    app, client = api
    corpus_id = await _corpus(client)
    org = await app.state.ctx.db.get_org("org_a")
    assert org is not None
    org.credits_balance = Decimal("0")
    await app.state.ctx.db.save_org(org)
    upload = await client.post(
        f"/v1/corpora/{corpus_id}/documents",
        headers=auth("key-a", "broke"),
        files={"file": ("a.txt", b"hello credits", "text/plain")},
    )
    assert upload.status_code == 402
    assert upload.json()["code"] == "insufficient_credits"
    found = await client.post(
        "/v1/retrieve",
        headers=auth("key-a"),
        json={"query": "hello credits", "corpusId": corpus_id},
    )
    assert found.status_code == 200
    assert found.json()["degraded"] is True
    assert found.json()["degradeReason"] == "insufficient_credits"
    assert found.json()["usage"]["billableUnits"] == 0


async def test_retrieve_deadline_fails_open(api) -> None:
    app, client = api
    corpus_id = await _corpus(client)
    await _upload(client, corpus_id, "sla.txt", SLA.encode())
    original = app.state.ctx.embedder.embed

    async def slow(*args, **kwargs):
        await asyncio.sleep(1)
        return await original(*args, **kwargs)

    app.state.ctx.embedder.embed = slow
    found = await client.post(
        "/v1/retrieve",
        headers=auth("key-a"),
        json={"query": "uptime credit rule", "corpusId": corpus_id, "timeoutMs": 80},
    )
    assert found.status_code == 200, found.text
    assert found.json()["degraded"] is True
    assert found.json()["degradeReason"] == "deadline"
    assert found.json()["results"] == []


async def test_agent_binding_retrieves_bound_corpus(api) -> None:
    _app, client = api
    corpus_id = await _corpus(client)
    await _upload(client, corpus_id, "sla.txt", SLA.encode())
    bound = await client.post(
        "/v1/agents/agent_voice_1/bindings",
        headers=auth("key-a", "bind-1"),
        json={"corpusIds": [corpus_id], "retrieveDefaults": {"topK": 5, "minScore": 0, "maxContextTokens": 1200}},
    )
    assert bound.status_code == 200, bound.text
    found = await client.post(
        "/v1/retrieve",
        headers=auth("key-a"),
        json={"query": "uptime below 99.9", "agentId": "agent_voice_1"},
    )
    assert found.status_code == 200
    assert "99.9" in found.json()["results"][0]["text"]


async def test_embedding_version_mismatch(api) -> None:
    _app, client = api
    corpus_id = await _corpus(client)
    found = await client.post(
        "/v1/retrieve",
        headers=auth("key-a"),
        json={"query": "uptime", "corpusId": corpus_id, "model": "text-embedding-3-small@2024-02"},
    )
    assert found.status_code == 409
    assert found.json()["code"] == "embedding_version_mismatch"


async def test_docx_ingest(api) -> None:
    import io

    import docx

    document = docx.Document()
    document.add_heading("Refund policy", level=1)
    document.add_paragraph("Refunds are issued within thirty days of the request.")
    buffer = io.BytesIO()
    document.save(buffer)
    _app, client = api
    corpus_id = await _corpus(client, name="Policies")
    accepted = await _upload(
        client,
        corpus_id,
        "policy.docx",
        buffer.getvalue(),
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )
    job = await client.get(f"/v1/jobs/{accepted['jobId']}", headers=auth("key-a"))
    assert job.json()["state"] == "ready"
    found = await client.post(
        "/v1/retrieve",
        headers=auth("key-a"),
        json={"query": "When are refunds issued?", "corpusId": corpus_id},
    )
    assert "thirty days" in found.json()["results"][0]["text"]
