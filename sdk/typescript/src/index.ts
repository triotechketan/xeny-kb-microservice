/**
 * Thin client for the Xeny Knowledge Base API.
 * Voice turns should call `retrieveOrFallback` so a miss becomes an empty evidence list.
 */

export const API_PATHS = [
  "/v1/corpora",
  "/v1/corpora/{corpus_id}/documents",
  "/v1/jobs/{job_id}",
  "/v1/documents/{document_id}",
  "/v1/retrieve",
  "/v1/agents/{agent_id}/bindings",
  "/v1/usage",
] as const;

export interface Citation {
  filename: string;
  pageFrom: number;
  pageTo: number;
}

export interface RetrieveHit {
  chunkId: string;
  documentId: string;
  text: string;
  hybridScore: number;
  citation: Citation;
}

export interface RetrieveResponse {
  requestId: string;
  corpusId: string;
  model: string;
  searchMode: string;
  latencyMs: number;
  degraded: boolean;
  degradeReason: string | null;
  results: RetrieveHit[];
  usage: {
    embedTokens: number;
    candidatesEvaluated: number;
    returned: number;
    billableUnits: number;
  };
  failOpen?: boolean;
}

export class XenyKBError extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    readonly detail: string,
  ) {
    super(detail);
  }
}

const SKIP =
  /^(hi|hello|hey|thanks|thank you|ok|okay|yes|no|yeah|yep|sure|bye|goodbye|good morning|good evening|namaste|shukriya|theek hai|مرحبا|شكرا)[.!\s]*$/i;

export function shouldRetrieve(utterance: string): boolean {
  const text = utterance.trim().replace(/\s+/g, " ");
  if (!text) return false;
  return !SKIP.test(text);
}

export function wrapEvidence(results: RetrieveHit[], maxTokens = 1200, rules: string[] = []): string {
  const blocks: string[] = [];
  let used = 0;
  results.forEach((hit, index) => {
    const block =
      `<passage id="${index + 1}" file="${hit.citation.filename}" pages="${hit.citation.pageFrom}-${hit.citation.pageTo}">\n` +
      `${hit.text}\n</passage>`;
    const tokens = Math.max(1, Math.floor(block.length / 4));
    if (blocks.length > 0 && used + tokens > maxTokens) return;
    blocks.push(block);
    used += tokens;
  });
  const evidence = `<retrieved_evidence>\n${blocks.join("\n")}\n</retrieved_evidence>`;
  const lines = rules.map((rule) => rule.trim()).filter((rule) => rule.length > 0);
  if (lines.length === 0) return evidence;
  return `<caller_rules>\n${lines.join("\n")}\n</caller_rules>\n${evidence}`;
}

async function hmacSha256Hex(secret: string, message: string): Promise<string> {
  const key = await crypto.subtle.importKey(
    "raw",
    new TextEncoder().encode(secret),
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign"],
  );
  const signature = await crypto.subtle.sign("HMAC", key, new TextEncoder().encode(message));
  return [...new Uint8Array(signature)].map((byte) => byte.toString(16).padStart(2, "0")).join("");
}

export async function verifyWebhook(
  secret: string,
  body: string,
  header: string,
  toleranceSeconds = 300,
): Promise<boolean> {
  const parts = Object.fromEntries(header.split(",").map((piece) => piece.split("=")));
  const issued = Number(parts.t);
  const given = parts.v1;
  if (!issued || !given) return false;
  if (Math.abs(Date.now() / 1000 - issued) > toleranceSeconds) return false;
  const expected = await hmacSha256Hex(secret, `${issued}.${body}`);
  return expected === given;
}

export interface XenyKBOptions {
  baseUrl: string;
  apiKey: string;
  timeoutMs?: number;
  fetchImpl?: typeof fetch;
}

export class XenyKB {
  private readonly baseUrl: string;
  private readonly apiKey: string;
  readonly timeoutMs: number;
  private readonly fetchImpl: typeof fetch;

  constructor(options: XenyKBOptions) {
    this.baseUrl = options.baseUrl.replace(/\/$/, "");
    this.apiKey = options.apiKey;
    this.timeoutMs = options.timeoutMs ?? 350;
    this.fetchImpl = options.fetchImpl ?? fetch;
  }

  async createCorpus(name: string, idempotencyKey = crypto.randomUUID()): Promise<Record<string, unknown>> {
    return this.request("POST", "/v1/corpora", { name }, idempotencyKey);
  }

  async uploadDocument(
    corpusId: string,
    file: Blob,
    filename: string,
    idempotencyKey = crypto.randomUUID(),
  ): Promise<Record<string, unknown>> {
    const form = new FormData();
    form.append("file", file, filename);
    const response = await this.fetchImpl(`${this.baseUrl}/v1/corpora/${corpusId}/documents`, {
      method: "POST",
      headers: { "X-API-Key": this.apiKey, "Idempotency-Key": idempotencyKey },
      body: form,
    });
    return this.parse(response);
  }

  async getJob(jobId: string): Promise<Record<string, unknown>> {
    return this.request("GET", `/v1/jobs/${jobId}`);
  }

  async retrieve(input: {
    query: string;
    corpusId?: string;
    agentId?: string;
    timeoutMs?: number;
    topK?: number;
    denseK?: number;
    sparseK?: number;
    rrfK?: number;
    bm25K1?: number;
    bm25B?: number;
    systemPrompt?: string;
    rules?: string[];
    idempotencyKey?: string;
  }): Promise<RetrieveResponse> {
    const timeoutMs = input.timeoutMs ?? this.timeoutMs;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      return (await this.request(
        "POST",
        "/v1/retrieve",
        {
          query: input.query,
          corpusId: input.corpusId,
          agentId: input.agentId,
          timeoutMs,
          topK: input.topK,
          denseK: input.denseK,
          sparseK: input.sparseK,
          rrfK: input.rrfK,
          bm25K1: input.bm25K1,
          bm25B: input.bm25B,
          systemPrompt: input.systemPrompt,
          rules: input.rules,
        },
        input.idempotencyKey ?? crypto.randomUUID(),
        controller.signal,
      )) as unknown as RetrieveResponse;
    } finally {
      clearTimeout(timer);
    }
  }

  async retrieveOrFallback(input: {
    query: string;
    corpusId?: string;
    agentId?: string;
    timeoutMs?: number;
  }): Promise<RetrieveResponse> {
    try {
      return await this.retrieve(input);
    } catch {
      return {
        requestId: "",
        corpusId: input.corpusId ?? "",
        model: "",
        searchMode: "hybrid_rrf",
        latencyMs: input.timeoutMs ?? this.timeoutMs,
        degraded: true,
        degradeReason: "deadline",
        results: [],
        usage: { embedTokens: 0, candidatesEvaluated: 0, returned: 0, billableUnits: 0 },
        failOpen: true,
      };
    }
  }

  private async request(
    method: string,
    path: string,
    body?: unknown,
    idempotencyKey?: string,
    signal?: AbortSignal,
  ): Promise<Record<string, unknown>> {
    const headers: Record<string, string> = { "X-API-Key": this.apiKey };
    if (body !== undefined) headers["Content-Type"] = "application/json";
    if (idempotencyKey) headers["Idempotency-Key"] = idempotencyKey;
    const response = await this.fetchImpl(`${this.baseUrl}${path}`, {
      method,
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
      signal,
    });
    return this.parse(response);
  }

  private async parse(response: Response): Promise<Record<string, unknown>> {
    if (response.status === 204) return {};
    const payload = (await response.json().catch(() => ({}))) as Record<string, unknown>;
    if (!response.ok) {
      throw new XenyKBError(response.status, String(payload.code ?? ""), String(payload.detail ?? response.statusText));
    }
    return payload;
  }
}
