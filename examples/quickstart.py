"""Upload a short policy and retrieve it.

Run the API first (`python main.py`), then:

    python examples/quickstart.py
"""

from __future__ import annotations

import time

from xeny.kb import XenyKB, wrap_evidence

BASE_URL = "http://localhost:8000"
API_KEY = "xeny_dev_local"
POLICY = (
    "Enterprise SLA credits apply automatically when monthly uptime falls below 99.9 percent. "
    "Customers receive service credits on the next invoice."
)


def main() -> None:
    with XenyKB(BASE_URL, API_KEY) as kb:
        corpus = kb.create_corpus("Enterprise SLA quickstart")
        accepted = kb.upload_document(corpus["id"], filename="sla.txt", content=POLICY.encode())
        deadline = time.monotonic() + 30
        job = {"state": "queued"}
        while time.monotonic() < deadline and job.get("state") not in {"ready", "failed"}:
            job = kb.get_job(accepted["jobId"])
            time.sleep(0.2)
        if job.get("state") != "ready":
            raise SystemExit(f"ingest did not finish: {job}")
        found = kb.retrieve_or_fallback(
            query="What happens when uptime falls below 99.9%?",
            corpus_id=corpus["id"],
            timeout_ms=350,
        )
        print(found["degraded"], found["usage"])
        print(wrap_evidence(found["results"]))


if __name__ == "__main__":
    main()
