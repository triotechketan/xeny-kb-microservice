"use client";

import { useEffect, useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";

type Probe = "checking" | "ok" | "down";

type Citation = {
  filename?: string;
  pageFrom?: number;
  pageTo?: number;
  section?: string | null;
};

type RetrieveHit = {
  documentId?: string;
  text?: string;
  hybridScore?: number;
  citation?: Citation;
};

type ChatMessage = { role: string; content: string };

type RetrieveBody = {
  requestId?: string;
  degraded?: boolean;
  degradeReason?: string | null;
  cached?: boolean;
  model?: string;
  results?: RetrieveHit[];
  messages?: ChatMessage[];
  usage?: { billableUnits?: number };
};

type JobBody = {
  id: string;
  state: string;
  errorCode?: string | null;
  metrics?: { chunks?: number; embedTokens?: number };
};

const KEY_STORAGE = "xeny.apiKey";
const CORPUS_STORAGE = "xeny.corpusId";

function problemText(body: unknown, fallback: string) {
  if (!body || typeof body !== "object") return fallback;
  const record = body as Record<string, unknown>;
  if (typeof record.detail === "string" && record.detail) return record.detail;
  if (Array.isArray(record.detail)) {
    return record.detail
      .map((item) => {
        if (item && typeof item === "object" && "msg" in item) return String(item.msg);
        return String(item);
      })
      .join("\n");
  }
  if (typeof record.title === "string" && record.title) return record.title;
  return fallback;
}

async function readBody(response: Response) {
  const text = await response.text();
  if (!text) return {};
  try {
    return JSON.parse(text) as unknown;
  } catch {
    return { detail: text };
  }
}

export function Studio() {
  const [apiKey, setApiKey] = useState("xeny_dev_local");
  const [corpusName, setCorpusName] = useState("Tester corpus");
  const [corpusId, setCorpusId] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [query, setQuery] = useState("What is this document about?");
  const [systemPrompt, setSystemPrompt] = useState("");
  const [rules, setRules] = useState("");
  const [topK, setTopK] = useState("5");
  const [timeoutMs, setTimeoutMs] = useState("15000");
  const [health, setHealth] = useState<Probe>("checking");
  const [ready, setReady] = useState<Probe>("checking");
  const [corpusNote, setCorpusNote] = useState("Create one, or paste an id from an earlier run.");
  const [jobNote, setJobNote] = useState("PDF, DOCX, HTML, TXT, or Markdown. Up to 20 MB.");
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState<"corpus" | "upload" | "ask" | null>(null);
  const [answer, setAnswer] = useState<RetrieveBody | null>(null);

  useEffect(() => {
    const savedKey = localStorage.getItem(KEY_STORAGE);
    const savedCorpus = localStorage.getItem(CORPUS_STORAGE);
    if (savedKey) setApiKey(savedKey);
    if (savedCorpus) setCorpusId(savedCorpus);
  }, []);

  useEffect(() => {
    let cancelled = false;
    async function probe(path: string, setProbe: (value: Probe) => void) {
      try {
        const response = await fetch(path);
        if (!cancelled) setProbe(response.ok ? "ok" : "down");
      } catch {
        if (!cancelled) setProbe("down");
      }
    }
    void probe("/health", setHealth);
    void probe("/ready", setReady);
    return () => {
      cancelled = true;
    };
  }, []);

  function remember(nextKey = apiKey, nextCorpus = corpusId) {
    localStorage.setItem(KEY_STORAGE, nextKey.trim());
    localStorage.setItem(CORPUS_STORAGE, nextCorpus.trim());
  }

  async function callApi(path: string, options: RequestInit & { idempotent?: boolean }) {
    const headers = new Headers(options.headers);
    headers.set("X-API-Key", apiKey.trim());
    if (options.idempotent && !headers.has("Idempotency-Key")) {
      headers.set("Idempotency-Key", crypto.randomUUID());
    }
    const { idempotent: _idempotent, ...init } = options;
    const response = await fetch(path, { ...init, headers });
    const body = await readBody(response);
    if (!response.ok) {
      throw new Error(problemText(body, response.statusText || "Request failed"));
    }
    return body;
  }

  async function createCorpus() {
    setError("");
    setBusy("corpus");
    try {
      const corpus = (await callApi("/v1/corpora", {
        method: "POST",
        idempotent: true,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: corpusName.trim() || "Tester corpus" }),
      })) as {
        id: string;
        name: string;
        embeddingModel: string;
        embeddingDim: number;
      };
      setCorpusId(corpus.id);
      setCorpusNote(`${corpus.name} · ${corpus.embeddingModel} · dim ${corpus.embeddingDim}`);
      remember(apiKey, corpus.id);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Could not create the corpus.");
    } finally {
      setBusy(null);
    }
  }

  async function upload() {
    setError("");
    const id = corpusId.trim();
    if (!id || !file) {
      setError("Choose a corpus id and a file first.");
      return;
    }
    setBusy("upload");
    try {
      const form = new FormData();
      form.append("file", file, file.name);
      const accepted = (await callApi(`/v1/corpora/${encodeURIComponent(id)}/documents`, {
        method: "POST",
        idempotent: true,
        body: form,
      })) as { id: string; jobId: string };
      setJobNote(`Accepted ${accepted.id}. Waiting for ${accepted.jobId}.`);
      let job: JobBody | null = null;
      for (let attempt = 0; attempt < 40; attempt += 1) {
        job = (await callApi(`/v1/jobs/${accepted.jobId}`, { method: "GET" })) as JobBody;
        setJobNote(`Job ${job.id} is ${job.state}.`);
        if (job.state === "ready" || job.state === "failed") break;
        await new Promise((resolve) => setTimeout(resolve, 750));
      }
      if (!job || (job.state !== "ready" && job.state !== "failed")) {
        throw new Error("The job is still running. Check it again in a moment.");
      }
      if (job.state === "failed") {
        throw new Error(`Ingest failed: ${job.errorCode || "unknown"}`);
      }
      const chunks = job.metrics?.chunks ?? 0;
      const tokens = job.metrics?.embedTokens ?? 0;
      setJobNote(`Ready. ${chunks} chunks, ${tokens} embed tokens.`);
      remember();
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Upload failed.");
    } finally {
      setBusy(null);
    }
  }

  async function ask() {
    setError("");
    const id = corpusId.trim();
    const question = query.trim();
    if (!id || !question) {
      setError("Enter a corpus id and a question.");
      return;
    }
    setBusy("ask");
    setStatus("Retrieving…");
    try {
      const ruleLines = rules
        .split("\n")
        .map((line) => line.trim())
        .filter(Boolean);
      const payload: Record<string, unknown> = {
        query: question,
        corpusId: id,
        timeoutMs: Number(timeoutMs) || 15000,
        topK: Number(topK) || 5,
        rules: ruleLines,
      };
      const prompt = systemPrompt.trim();
      if (prompt) payload.systemPrompt = prompt;
      const body = (await callApi("/v1/retrieve", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      })) as RetrieveBody;
      setAnswer(body);
      setStatus(body.requestId ?? "");
      remember();
    } catch (caught) {
      setStatus("");
      setError(caught instanceof Error ? caught.message : "Retrieve failed.");
    } finally {
      setBusy(null);
    }
  }

  const bits = answer
    ? [
        answer.degraded ? `Degraded: ${answer.degradeReason || "yes"}` : "",
        answer.cached ? "Cached" : "",
        answer.model ?? "",
        answer.usage ? `billable ${answer.usage.billableUnits}` : "",
      ].filter(Boolean)
    : [];

  return (
    <div className="mx-auto flex w-full max-w-6xl flex-1 flex-col gap-8 px-5 py-8 sm:px-8">
      <header className="flex flex-wrap items-end justify-between gap-6">
        <div className="flex items-center gap-4">
          <span className="grid size-9 place-items-center rounded-lg bg-foreground text-sm font-semibold text-background">
            X
          </span>
          <div>
            <p className="text-xl font-semibold tracking-tight">Xeny studio</p>
            <p className="mt-1 max-w-xl text-sm text-muted-foreground">
              Upload a document, then ask a question. The service returns cited passages, not a written answer.
            </p>
          </div>
        </div>
        <div className="flex gap-2">
          <StatusBadge label="Health" state={health} />
          <StatusBadge label="Ready" state={ready} />
        </div>
      </header>

      <main className="grid items-start gap-6 lg:grid-cols-[340px_minmax(0,1fr)]">
        <div className="flex flex-col gap-4">
          <Card>
            <CardHeader>
              <CardTitle>Connection</CardTitle>
              <CardDescription>Calls stay on this page and are forwarded to the knowledge service.</CardDescription>
            </CardHeader>
            <CardContent className="flex flex-col gap-3">
              <Label htmlFor="apiKey">API key</Label>
              <Input
                id="apiKey"
                className="h-10"
                autoComplete="off"
                value={apiKey}
                onChange={(event) => setApiKey(event.target.value)}
              />
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Corpus</CardTitle>
              <CardDescription>{corpusNote}</CardDescription>
            </CardHeader>
            <CardContent className="flex flex-col gap-3">
              <Label htmlFor="corpusName">New corpus name</Label>
              <Input
                id="corpusName"
                className="h-10"
                value={corpusName}
                onChange={(event) => setCorpusName(event.target.value)}
              />
              <Button disabled={busy !== null} onClick={() => void createCorpus()}>
                {busy === "corpus" ? "Creating…" : "Create corpus"}
              </Button>
              <Label htmlFor="corpusId">Corpus id</Label>
              <Input
                id="corpusId"
                className="h-10 font-mono text-xs"
                placeholder="crp_…"
                value={corpusId}
                onChange={(event) => setCorpusId(event.target.value)}
              />
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Document</CardTitle>
              <CardDescription>{jobNote}</CardDescription>
            </CardHeader>
            <CardContent className="flex flex-col gap-3">
              <Label htmlFor="file">File</Label>
              <Input
                id="file"
                className="h-10"
                type="file"
                onChange={(event) => setFile(event.target.files?.[0] ?? null)}
              />
              <Button variant="secondary" disabled={busy !== null} onClick={() => void upload()}>
                {busy === "upload" ? "Waiting for ingest…" : "Upload and wait"}
              </Button>
            </CardContent>
          </Card>
        </div>

        <div className="flex flex-col gap-4">
          <Card>
            <CardHeader>
              <CardTitle>Question</CardTitle>
              <CardDescription>
                Leave the system prompt empty to send no system message. Rules are optional, one per line.
              </CardDescription>
            </CardHeader>
            <CardContent className="flex flex-col gap-3">
              <Label htmlFor="query">Question</Label>
              <Textarea
                id="query"
                className="min-h-28 text-base md:text-base"
                value={query}
                onChange={(event) => setQuery(event.target.value)}
              />
              <Label htmlFor="systemPrompt">System prompt</Label>
              <Textarea
                id="systemPrompt"
                placeholder="Leave empty to send no system message."
                value={systemPrompt}
                onChange={(event) => setSystemPrompt(event.target.value)}
              />
              <Label htmlFor="rules">Rules, one per line</Label>
              <Textarea
                id="rules"
                placeholder="Quote the file name."
                value={rules}
                onChange={(event) => setRules(event.target.value)}
              />
              <div className="grid gap-3 sm:grid-cols-2">
                <div className="flex flex-col gap-2">
                  <Label htmlFor="topK">Top K</Label>
                  <Input
                    id="topK"
                    className="h-10"
                    type="number"
                    min={1}
                    max={20}
                    value={topK}
                    onChange={(event) => setTopK(event.target.value)}
                  />
                </div>
                <div className="flex flex-col gap-2">
                  <Label htmlFor="timeoutMs">Timeout ms</Label>
                  <Input
                    id="timeoutMs"
                    className="h-10"
                    type="number"
                    min={50}
                    max={60000}
                    value={timeoutMs}
                    onChange={(event) => setTimeoutMs(event.target.value)}
                  />
                </div>
              </div>
              <Button className="mt-1" disabled={busy !== null} onClick={() => void ask()}>
                {busy === "ask" ? "Retrieving…" : "Ask"}
              </Button>
              {status ? <p className="font-mono text-xs text-muted-foreground">{status}</p> : null}
              {error ? (
                <p className="rounded-xl bg-destructive/15 px-3 py-2 text-sm whitespace-pre-wrap text-destructive">
                  {error}
                </p>
              ) : null}
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Passages</CardTitle>
              <CardDescription>{bits.length ? bits.join(" · ") : "Nothing retrieved yet."}</CardDescription>
            </CardHeader>
            <CardContent className="flex flex-col gap-4">
              {answer && (answer.results?.length ?? 0) === 0 ? (
                <p className="text-sm text-muted-foreground">No passages came back.</p>
              ) : null}
              {answer?.results?.map((hit, index) => {
                const cite = hit.citation;
                const name = cite?.filename || hit.documentId || "Passage";
                return (
                  <article key={`${hit.documentId ?? "hit"}-${index}`} className="border-t border-border pt-4 first:border-0 first:pt-0">
                    <div className="mb-2 flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
                      <span>{name}</span>
                      <span>
                        pages {cite?.pageFrom ?? "—"}–{cite?.pageTo ?? "—"}
                      </span>
                      {cite?.section ? <span>{cite.section}</span> : null}
                      <Badge variant="secondary">
                        score {typeof hit.hybridScore === "number" ? hit.hybridScore.toFixed(4) : "—"}
                      </Badge>
                    </div>
                    <p className="text-sm leading-6 whitespace-pre-wrap">{hit.text}</p>
                  </article>
                );
              })}
              {answer?.messages?.length ? (
                <pre className="overflow-auto rounded-xl bg-background/70 p-3 font-mono text-xs leading-5 whitespace-pre-wrap text-muted-foreground">
                  {answer.messages.map((message) => `${message.role}\n${message.content}`).join("\n\n")}
                </pre>
              ) : null}
            </CardContent>
          </Card>
        </div>
      </main>
    </div>
  );
}

function StatusBadge({ label, state }: { label: string; state: Probe }) {
  const tone =
    state === "ok"
      ? "border-transparent bg-emerald-50 text-emerald-700"
      : state === "down"
        ? "border-transparent bg-red-50 text-red-700"
        : "";
  const word = state === "ok" ? "ok" : state === "down" ? "down" : "…";
  return (
    <Badge variant="outline" className={`h-7 px-3 ${tone}`}>
      <span className="size-1.5 rounded-full bg-current" />
      {label} {word}
    </Badge>
  );
}
