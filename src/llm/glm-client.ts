import OpenAI from "openai";
import type { ChatCompletionAssistantMessageParam, ChatCompletionMessageParam, ChatCompletionTool } from "openai/resources/index.js";
import type { ModelInfo, Usage } from "@agentclientprotocol/sdk";
import { Agent, fetch as undiciFetch, type Dispatcher } from "undici";
import { TOOL_DEFINITIONS, type ToolDefinition } from "../tools/definitions.js";
import { resolveModelBaseUrl } from "./coding-plan-region.js";
import { resolveApiKey } from "./credentials.js";
import { debug, error, warn } from "./logger.js";
import { IncompleteModelStreamError, validateStreamCompletion } from "./stream-state.js";

/**
 * Reasoning effort levels exposed to ACP clients via the `thought_level`
 * SessionConfigOption. These map onto Z.AI's `thinking` / `reasoning_effort`
 * request parameters (see {@link buildThinkingParams}).
 *
 * GLM-5.4 and GLM-5.3 (and GLM-5.2 / GLM-5.1, which the Coding Plan endpoint
 * serves with 5.3) support the full effort ladder: `minimal | low | medium |
 * high | xhigh | max`. GLM-5.3-Flash only honours `low | high | max`. Other
 * thinking-capable models (5-turbo, 4.7, …) only distinguish thinking on vs.
 * off, so they use `none` and `on`.
 */
export type ThoughtLevel =
  | "none"
  | "on"
  | "minimal"
  | "low"
  | "medium"
  | "high"
  | "xhigh"
  | "max";

/**
 * Levels shown for the models that honour `reasoning_effort` — the endpoint's
 * full validated ladder minus `none`.
 *
 * Deliberately has no `none`: Z.AI docs say GLM-5.3 / GLM-5.3-Flash only
 * accept `thinking.type: "enabled"` — sending `"disabled"` errors — so an
 * "Off" option would advertise something the model cannot do. GLM-5.4 accepts
 * `disabled` and `reasoning_effort: "none"` without an error, but keeps
 * reasoning at about its `low` level, so "Off" would be just as wrong there.
 */
const LEVELS_REASONING_EFFORT: ThoughtLevel[] = [
  "minimal",
  "low",
  "medium",
  "high",
  "xhigh",
  "max",
];

/**
 * GLM-5.3-Flash's advertised ladder. Z.AI's Chat Completions schema for
 * vision models only accepts `low | high | max`; other values do not provide
 * the requested effort.
 */
const LEVELS_FLASH: ThoughtLevel[] = ["low", "high", "max"];

/** Levels shown for every other thinking-capable model. */
const LEVELS_DEFAULT: ThoughtLevel[] = ["none", "on"];

/**
 * Whether a model id honours `reasoning_effort` on the Coding Plan endpoint
 * (case-insensitive): GLM-5.4, plus the ids the endpoint serves with GLM-5.3.
 *
 * GLM-5.4 is served under its own name. A probe on 2026-11-23 with 16 samples
 * per level measured a clear low < medium < max spread in reasoning tokens.
 *
 * `glm-5.2` and `glm-5.1` are included because the endpoint routes both to 5.3
 * (confirmed by probe: either request comes back with `"model": "glm-5.3"`).
 * They are no longer advertised, but a user can still reach them through
 * `ACP_GLM_AVAILABLE_MODELS` or a persisted session — and when they do, the
 * levels must describe the model that actually answers.
 */
function isReasoningEffortModel(model: string): boolean {
  const id = model.toLowerCase();
  return (
    id.startsWith("glm-5.4") ||
    id.startsWith("glm-5.3") ||
    id.startsWith("glm-5.2") ||
    id.startsWith("glm-5.1")
  );
}

function isFlashModel(model: string): boolean {
  return model.toLowerCase() === "glm-5.3-flash";
}

/** The complete set of thought levels the agent understands. */
const ALL_THOUGHT_LEVELS: readonly ThoughtLevel[] = [
  "none",
  "on",
  ...LEVELS_REASONING_EFFORT,
];

/** Type guard: whether an arbitrary string is a known ThoughtLevel. */
export function isThoughtLevel(value: string): value is ThoughtLevel {
  return (ALL_THOUGHT_LEVELS as readonly string[]).includes(value);
}

/**
 * Resolve which thought-level options a model supports.
 *
 * GLM-5.4 and the GLM-5.3 family honour `reasoning_effort`; on `glm-5-turbo`
 * and `glm-4.7` the endpoint accepts the field without validating it and the
 * response depth does not change, so those models only get on/off.
 * GLM-5.3-Flash is a 5.3-family model but only the three documented levels.
 */
export function getThoughtLevels(model: string): ThoughtLevel[] {
  if (isFlashModel(model)) return LEVELS_FLASH;
  return isReasoningEffortModel(model) ? LEVELS_REASONING_EFFORT : LEVELS_DEFAULT;
}

/**
 * Resolve a stored ThoughtLevel to one that's valid for the given model.
 * Used when switching models or restoring a persisted session: if the old
 * level isn't in the new model's option list, fall back to the model's
 * default, which is the last entry in the list (`max` on 5.4 / 5.3 / Flash,
 * `on` for everything else). Switching from GLM-5.3 onto Flash maps the
 * six-rung ladder onto Flash's three documented values rather than
 * collapsing everything to max.
 */
export function resolveThoughtLevel(model: string, level: ThoughtLevel): ThoughtLevel {
  const valid = getThoughtLevels(model);
  if (valid.includes(level)) return level;
  if (isFlashModel(model)) {
    if (level === "minimal") return "low";
    if (level === "medium") return "high";
    return "max";
  }
  return valid[valid.length - 1]!;
}

/**
 * A single message in the GLM conversation history.
 */
export type GlmAssistantMessage = ChatCompletionAssistantMessageParam & { reasoning_content?: string };
export type GlmMessage = Exclude<ChatCompletionMessageParam, ChatCompletionAssistantMessageParam> | GlmAssistantMessage;

/**
 * A streamed chunk from the GLM API.
 */
export interface GlmStreamChunk {
  /** Incremental assistant text */
  text?: string;
  /** Incremental reasoning/thinking text */
  thinking?: string;
  /** A complete tool call (assembled from streaming deltas) */
  toolCall?: {
    id: string;
    name: string;
    arguments: string;
  };
  /** Token usage reported when the stream finishes */
  usage?: Usage;
  /** Set when the stream is done */
  done?: boolean;
  /** Stop reason when done */
  stopReason?: string;
  /**
   * Model that served the request, as the provider reports it in its stream
   * chunks. Lets callers confirm which model actually answered when the
   * requested id is an alias or gets routed (e.g. `glm-5.2` → `glm-5.3`).
   */
  model?: string;
}

/** Options applied to a single `streamChat` call. */
export interface StreamChatOptions {
  /** GLM model identifier to use for this call. */
  model: string;
  /**
   * Tool schemas available in this specific session. `undefined` falls back
   * to the built-in tools; `null` sends no tool-calling fields at all, for
   * side queries that must not use tools (the goal evaluator).
   */
  tools?: ToolDefinition[] | null;
  /** Reasoning effort for this call, or undefined to use the model defaults. */
  reasoningEffort?: ThoughtLevel;
  /** Maximum silence while awaiting one provider stream item. */
  idleTimeoutMs?: number;
}

/** A provider stream stopped yielding while its next item was being read. */
export class ModelStreamIdleTimeoutError extends Error {
  override name = "ModelStreamIdleTimeoutError";
}

/**
 * Retries on one provider request. This is the OpenAI client's `maxRetries`:
 * the initial open plus two retries, for connection failures and for HTTP
 * 408, 409, 429, and 5xx. There is no second loop around the client — that
 * would run this policy again on every open.
 */
export const PROVIDER_MAX_RETRIES = 2;

const TRANSPORT_CAUSE_CODES = new Set([
  "ECONNRESET",
  "ECONNREFUSED",
  "ETIMEDOUT",
  "ENOTFOUND",
  "EAI_AGAIN",
  "EPIPE",
  "UND_ERR_SOCKET",
  "UND_ERR_CONNECT_TIMEOUT",
  "UND_ERR_HEADERS_TIMEOUT",
  "UND_ERR_BODY_TIMEOUT",
]);

/**
 * A provider call failed before any HTTP status arrived.
 *
 * `APIConnectionError` is the OpenAI SDK's message for that case ("Connection
 * error."). A socket reset while the body is already streaming surfaces as the
 * raw cause code instead, and still means this client should not be reused.
 * An error that carries an HTTP status is a provider response, not a drop.
 * Status is checked first: `APIConnectionError` is an `APIError` and can
 * carry a numeric `status`, and that response must not be treated as a drop.
 */
export function isRecoverableTransportError(err: unknown): boolean {
  if (!err || typeof err !== "object") return false;
  if (numericHttpStatus(err) !== undefined) return false;
  if (err instanceof OpenAI.APIConnectionError) return true;
  let current: unknown = err;
  for (let depth = 0; depth < 6 && current && typeof current === "object"; depth++) {
    if (numericHttpStatus(current) !== undefined) return false;
    const code = (current as { code?: unknown }).code;
    if (typeof code === "string" && TRANSPORT_CAUSE_CODES.has(code)) return true;
    current = (current as { cause?: unknown }).cause;
  }
  return false;
}

function numericHttpStatus(err: object): number | undefined {
  if (!("status" in err)) return undefined;
  const status = (err as { status?: unknown }).status;
  return typeof status === "number" ? status : undefined;
}

function readRetryCount(init: RequestInit | undefined): number {
  const raw = headerValue(init?.headers, "x-stainless-retry-count");
  const parsed = raw === undefined ? Number.NaN : Number(raw);
  return Number.isInteger(parsed) && parsed >= 0 ? parsed : 0;
}

function headerValue(headers: HeadersInit | undefined, name: string): string | undefined {
  if (!headers) return undefined;
  if (headers instanceof Headers) return headers.get(name) ?? undefined;
  if (Array.isArray(headers)) {
    const found = headers.find(([key]) => key.toLowerCase() === name);
    return found?.[1];
  }
  const record = headers as Record<string, string>;
  return record[name] ?? record[name.toLowerCase()];
}

function transportCauseCode(err: unknown): string | undefined {
  let current: unknown = err;
  for (let depth = 0; depth < 6 && current && typeof current === "object"; depth++) {
    const code = (current as { code?: unknown }).code;
    if (typeof code === "string" && code.length > 0) return code;
    current = (current as { cause?: unknown }).cause;
  }
  return undefined;
}

/** Statuses the OpenAI client retries when `maxRetries` is still remaining. */
function isSdkRetryableStatus(status: number): boolean {
  return status === 408 || status === 409 || status === 429 || status >= 500;
}

/** One undici pool and the fetches currently inside it. */
interface ProviderPool {
  inflight: number;
  /** A newer pool has taken over. Close this one when `inflight` hits zero. */
  retired: boolean;
  closed: boolean;
}

const DEFAULT_STREAM_IDLE_TIMEOUT_MS = 300_000;

/** Default GLM model when neither client nor user has chosen one. */
export const DEFAULT_MODEL = "glm-5.4";

/**
 * Curated list of GLM models the agent advertises to ACP clients via
 * `SessionModelState.availableModels`. Users can override this list via the
 * `ACP_GLM_AVAILABLE_MODELS` environment variable (comma-separated model ids).
 *
 * The descriptions are intentionally short — clients render them in compact
 * model pickers.
 *
 * Only models the Coding Plan endpoint actually serves under their own name
 * are listed. Probing on 2026-08-15 showed `glm-5.2` and `glm-5.1` come back
 * as `glm-5.3`, `glm-4.5-air` comes back as `glm-4.7`, and `glm-5v-turbo` is
 * rejected with business code 1311 ("subscription plan does not yet include
 * access"). Advertising those would report a model the user is not talking to.
 * All of them remain selectable via `ACP_GLM_AVAILABLE_MODELS`.
 *
 * `glm-5.4` is served under its own name. A probe on 2026-11-23 confirmed that
 * the response echoes `"model": "glm-5.4"`. It is the default and comes
 * first, followed by the rest newest first.
 */
const BUILTIN_AVAILABLE_MODELS: ModelInfo[] = [
  {
    modelId: "glm-5.4",
    name: "GLM-5.4",
    description: "Newest flagship: native-vision 1M-context model with thinking mode",
  },
  {
    modelId: "glm-5.3",
    name: "GLM-5.3",
    description: "1M-context coding model with thinking mode",
  },
  {
    modelId: "glm-5.3-flash",
    name: "GLM-5.3 Flash",
    description: "Native-vision 1M-context model; cheaper Coding Plan quota",
  },
  {
    modelId: "glm-5-turbo",
    name: "GLM-5 Turbo",
    description: "Faster Coding Plan reasoning model",
  },
  {
    modelId: "glm-4.7",
    name: "GLM-4.7",
    description: "200K-context reasoning model",
  },
];

/**
 * Z.AI / Zhipu AI error code returned when the total prompt length (messages +
 * tools) exceeds the model's context window.
 */
export const ERR_CONTEXT_OVERFLOW = 1261;

/**
 * Context window sizes (in tokens) for GLM series models.
 *
 * De-listed ids are kept here so `ACP_GLM_AVAILABLE_MODELS` users still get an
 * accurate window, and they report the window of the model that actually
 * answers them rather than their own historical spec.
 */
const MODEL_METADATA: Record<string, { contextWindow: number }> = {
  "glm-5.3": { contextWindow: 1_000_000 },
  // Z.AI's model card lists a 1M context and 128K maximum output for glm-5.4.
  "glm-5.4": { contextWindow: 1_000_000 },
  "glm-5.3-flash": { contextWindow: 1_000_000 },
  "glm-5-turbo": { contextWindow: 128_000 },
  "glm-4.7": { contextWindow: 200_000 },
  // Routed to glm-5.3 by the Coding Plan endpoint.
  "glm-5.2": { contextWindow: 1_000_000 },
  "glm-5.1": { contextWindow: 1_000_000 },
  // Routed to glm-4.7 by the Coding Plan endpoint.
  "glm-4.5-air": { contextWindow: 200_000 },
  // Not Coding Plan accessible, but the native-vision path still supports it.
  "glm-5v-turbo": { contextWindow: 200_000 },
};

/**
 * Models that accept image content parts directly through chat completions.
 *
 * Z.AI's model page lists image input for glm-5.4. A probe on 2026-11-23
 * confirmed the Coding Plan endpoint accepts both base64 data URIs and HTTPS
 * URLs as `image_url` parts for it, and that it reads their content. The same
 * request is rejected with code 1210 on glm-5.3, which only accepts text.
 */
const VISION_NATIVE_MODELS = new Set(["glm-5.4", "glm-5.3-flash", "glm-5v-turbo"]);

export function isVisionNativeModel(modelId: string): boolean {
  return VISION_NATIVE_MODELS.has(modelId.toLowerCase());
}

/**
 * Resolve the context window size for a given model ID. Falls back to a safe
 * default (128K) for uncatalogued models.
 */
export function getContextWindow(modelId: string): number {
  return MODEL_METADATA[modelId]?.contextWindow ?? 128_000;
}

/**
 * Resolve the list of advertised models, allowing the user to override the
 * built-in list via `ACP_GLM_AVAILABLE_MODELS`.
 */
export function getAvailableModels(): ModelInfo[] {
  const override = process.env["ACP_GLM_AVAILABLE_MODELS"];
  if (!override) return BUILTIN_AVAILABLE_MODELS;
  const ids = override
    .split(",")
    .map((s) => s.trim())
    .filter((s) => s.length > 0);
  if (ids.length === 0) return BUILTIN_AVAILABLE_MODELS;
  return ids.map((id) => {
    const builtin = BUILTIN_AVAILABLE_MODELS.find((m) => m.modelId === id);
    return builtin ?? { modelId: id, name: id };
  });
}

/** Default model for new sessions: env override → built-in default. */
export function getDefaultModel(): string {
  return process.env["ACP_GLM_MODEL"] ?? DEFAULT_MODEL;
}

/**
 * Wrapper around the OpenAI-compatible Zhipu AI (Z.AI) API.
 *
 * Uses the standard `openai` npm package pointed at `https://api.z.ai/api/paas/v4`
 * so no Zhipu-specific SDK is required. The Z.AI service speaks the OpenAI
 * Chat Completions wire format, plus a few GLM-specific extras (like the
 * `thinking` field and `delta.reasoning_content` for reasoning tokens).
 *
 * Each instance owns an undici connection pool. `new OpenAI({ apiKey, baseURL })`
 * alone uses `globalThis.fetch` and Node's shared pool, so replacing the
 * wrapper would not open a new connection. After a dropped connection the
 * next request uses a new pool immediately. Every attempt, including an SDK
 * retry that was already waiting, resolves that live pool. The previous pool
 * is closed once its own fetches have returned, so a response another session
 * is still reading can finish; it is not destroyed, which would abort that read.
 */
export class GlmClient {
  private client: OpenAI;
  private dispatcher: Dispatcher;
  /** Fetches currently inside each pool. A retired pool closes at zero. */
  private readonly pools = new Map<Dispatcher, ProviderPool>();
  private readonly baseURL: string;
  private maxTokens: number;
  /** Resolved once at construction; later env changes cannot affect a running client. */
  private readonly streamIdleTimeoutMs: number;

  constructor() {
    this.baseURL = resolveModelBaseUrl();
    // 32768 leaves room for whole-file writes and GLM thinking tokens in the
    // same turn; reasoning counts against this cap, so a small value starves
    // the actual content and trips finish_reason=length ("output limit
    // reached"). Override with ACP_GLM_MAX_TOKENS.
    this.maxTokens = parseIntEnv("ACP_GLM_MAX_TOKENS", 32_768);
    // Default silence bound for one provider stream item (see
    // StreamChatOptions.idleTimeoutMs). Resolved once at construction so
    // env re-reads cannot change behaviour mid-session.
    this.streamIdleTimeoutMs = parseIntEnv("ACP_GLM_STREAM_IDLE_TIMEOUT_MS", DEFAULT_STREAM_IDLE_TIMEOUT_MS);

    const transport = this.buildClient();
    this.client = transport.client;
    this.dispatcher = transport.dispatcher;
  }

  /**
   * Build a new HTTP client with its own connection pool. Called at startup
   * and after a transport failure so the next request cannot reuse a socket
   * from the pool that just failed.
   */
  private buildClient(): { client: OpenAI; dispatcher: Dispatcher } {
    const apiKey = resolveApiKey();
    if (!apiKey) {
      throw new Error(
        "No API key found. Set the Z_AI_API_KEY environment variable, or run `glm-acp-agent --setup` to store one."
      );
    }
    const dispatcher = new Agent();
    try {
      const client = new OpenAI({
        apiKey,
        baseURL: this.baseURL,
        maxRetries: PROVIDER_MAX_RETRIES,
        // Resolve the dispatcher on each attempt. The SDK retries through this
        // same function, including after another session has replaced the pool.
        fetch: (input, init) => this.fetchUsingLivePool(input, init),
      });
      this.pools.set(dispatcher, { inflight: 0, retired: false, closed: false });
      return { client, dispatcher };
    } catch (err) {
      void this.destroyDispatcher(dispatcher);
      throw err;
    }
  }

  /**
   * Route later requests to a new pool immediately. Fetches already on the
   * previous pool finish there; the pool is closed when the last of them
   * returns, so a body still being read is not aborted. One GlmClient is
   * shared by every session, and destroy() would abort the healthy ones
   * with `TypeError: terminated`. If a replacement cannot be built, the
   * current client stays.
   */
  private discardTransport(): void {
    const previousClient = this.client;
    const previousDispatcher = this.dispatcher;
    try {
      const next = this.buildClient();
      this.client = next.client;
      this.dispatcher = next.dispatcher;
      const previous = this.pools.get(previousDispatcher);
      if (previous) previous.retired = true;
      this.closePoolIfIdle(previousDispatcher);
    } catch (err) {
      this.client = previousClient;
      this.dispatcher = previousDispatcher;
      warn(
        `could not replace the provider client after a connection failure; keeping the existing client: ${
          err instanceof Error ? err.message : String(err)
        }`
      );
    }
  }

  /** A pool that never served a request can be torn down immediately. */
  private destroyDispatcher(dispatcher: Dispatcher): Promise<void> {
    return dispatcher.destroy(new Error("discarded provider connection")).catch((err: unknown) => {
      warn(
        `could not close the discarded provider connection: ${
          err instanceof Error ? err.message : String(err)
        }`
      );
    });
  }

  /**
   * Count this attempt against the pool it will actually use. The OpenAI
   * client sleeps between retries with no request on the wire; those later
   * attempts must take the replacement pool instead of one already closed.
   */
  private fetchUsingLivePool(
    input: string | URL | Request,
    init?: RequestInit,
  ): Promise<Response> {
    const dispatcher = this.dispatcher;
    const state = this.pools.get(dispatcher);
    if (!state) return this.fetchWithDispatcher(dispatcher, input, init);
    state.inflight += 1;
    return this.fetchWithDispatcher(dispatcher, input, init).finally(() => {
      state.inflight -= 1;
      this.closePoolIfIdle(dispatcher);
    });
  }

  /**
   * Stop new requests on a pool and let the ones already running finish.
   * Not awaited: the session that hit the failure must not wait for every
   * other session still reading this pool. A pool that still has a fetch
   * in progress stays open until that fetch returns.
   */
  private closePoolIfIdle(dispatcher: Dispatcher): void {
    const state = this.pools.get(dispatcher);
    if (!state || !state.retired || state.closed || state.inflight > 0) return;
    state.closed = true;
    this.pools.delete(dispatcher);
    void dispatcher.close().catch((err: unknown) => {
      warn(
        `could not close the discarded provider connection: ${
          err instanceof Error ? err.message : String(err)
        }`
      );
    });
  }

  private assertSameCodingPlanHost(input: string | URL | Request): void {
    const raw = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
    const target = new URL(raw, this.baseURL);
    const allowed = new URL(this.baseURL);
    if (
      target.protocol !== allowed.protocol ||
      target.hostname !== allowed.hostname ||
      target.port !== allowed.port ||
      target.username !== "" ||
      target.password !== "" ||
      target.pathname.includes("/api/paas/")
    ) {
      throw new Error(
        "Coding Plan refused a model request to a different host. There is no cross-region or pay-as-you-go fallback.",
      );
    }
  }

  private async fetchWithDispatcher(
    dispatcher: Dispatcher,
    input: string | URL | Request,
    init?: RequestInit,
  ): Promise<Response> {
    this.assertSameCodingPlanHost(input);
    const attempt = readRetryCount(init) + 1;
    try {
      const response = await undiciFetch(
        input as Parameters<typeof undiciFetch>[0],
        { ...init, dispatcher, redirect: "error" } as Parameters<typeof undiciFetch>[1],
      );
      if (!response.ok && isSdkRetryableStatus(response.status)) {
        warn(`provider request attempt ${attempt} failed: status=${response.status}`);
      }
      return response as unknown as Response;
    } catch (err) {
      const code = transportCauseCode(err);
      warn(`provider request attempt ${attempt} failed: code=${code ?? "unknown"}`);
      throw err;
    }
  }

  /** The same resolved reservation used in the outgoing `max_tokens` field. */
  getMaxOutputTokens(): number {
    return this.maxTokens;
  }

  /**
   * Stream a chat completion from the GLM model, yielding chunks as they arrive.
   *
   * Reasoning/thinking tokens (from GLM "thinking" mode) are mapped to
   * `thinking` chunks so the ACP agent can forward them as `agent_thought_chunk`
   * blocks.
   */
  async *streamChat(
    messages: GlmMessage[],
    signal?: AbortSignal,
    options?: StreamChatOptions
  ): AsyncGenerator<GlmStreamChunk> {
    const model = options?.model ?? getDefaultModel();
    const thinkingParams = buildThinkingParams(model, options?.reasoningEffort);
    // `tools: null` is a plain completion with no tool-calling fields at all
    // (side queries such as the goal evaluator); undefined falls back to the
    // built-in tools, and an explicit [] is sent as-is.
    const toolDefinitions = options?.tools === null ? null : (options?.tools ?? TOOL_DEFINITIONS);
    const tools: ChatCompletionTool[] | null = toolDefinitions === null ? null : toolDefinitions.map((t) => ({
      type: "function" as const,
      function: {
        name: t.function.name,
        description: t.function.description,
        parameters: t.function.parameters as Record<string, unknown>,
      },
    }));

    debug(
      `streamChat: model=${model} baseURL=${this.client.baseURL} messages=${messages.length} tools=${tools?.length ?? 0} thinking=${JSON.stringify(thinkingParams)}`
    );

    // The OpenAI SDK forwards unknown extra body fields verbatim, so we use
    // that to pass GLM-specific fields like `thinking` and `reasoning_effort`.
    const extraBody: Record<string, unknown> = { ...thinkingParams };

    // One retry policy, on the client: connection errors and HTTP 408/409/429/5xx
    // share `PROVIDER_MAX_RETRIES`. A body that has already started is outside
    // that loop; a mid-stream socket reset discards the pool below and is not
    // opened again.
    let stream: Awaited<ReturnType<typeof this.client.chat.completions.create>>;
    try {
      stream = await this.client.chat.completions.create(
        {
          model,
          messages,
          ...(tools ? { tools, tool_choice: "auto" as const } : {}),
          stream: true,
          // Always ask the API to include final usage in the streaming response.
          stream_options: { include_usage: true },
          max_tokens: this.maxTokens,
          ...extraBody,
        },
        { signal }
      );
    } catch (err) {
      // Replace the client after the retry budget is spent, so a later prompt
      // in this same process does not reuse the pool that just failed.
      if (isRecoverableTransportError(err)) this.discardTransport();
      const status = (err as { status?: number })?.status;
      const body = (err as { error?: unknown })?.error;
      error(`streamChat request failed: status=${status}`, JSON.stringify(body) ?? String(err));
      throw err;
    }

    const requestedIdleTimeout = options?.idleTimeoutMs;
    const idleTimeoutMs = requestedIdleTimeout !== undefined && requestedIdleTimeout > 0
      ? requestedIdleTimeout
      : this.streamIdleTimeoutMs;
    const idleBoundedStream = readWithIdleTimeout(
      stream as AsyncIterable<unknown> & { controller?: AbortController },
      signal,
      idleTimeoutMs,
    );

    // Tool call deltas arrive interleaved across chunks; assemble by index.
    const pendingToolCalls: Map<
      number,
      { id: string; name: string; arguments: string }
    > = new Map();

    let lastFinishReason: string | undefined;
    let servedModel: string | undefined;
    let terminalChoiceSeen = false;

    try {
      for await (const rawChunk of idleBoundedStream) {
        const chunk = rawChunk as {
          choices: Array<{ delta: unknown; finish_reason?: string | null }>;
          usage?: unknown;
        };
        if (chunk.choices.length > 1) {
          throw new IncompleteModelStreamError(
            "Incomplete model stream: received multiple model choices for one completion."
          );
        }
        if (terminalChoiceSeen && chunk.choices.length > 0) {
          throw new IncompleteModelStreamError(
            "Incomplete model stream: received a model frame after terminal completion."
          );
        }
        const choice = chunk.choices[0];

        if (choice) {
          const delta = choice.delta as Record<string, unknown>;

          // Reasoning / thinking tokens (GLM "thinking" mode).
          const reasoning = delta["reasoning_content"];
          if (typeof reasoning === "string" && reasoning.length > 0) {
            yield { thinking: reasoning };
          }

          // Regular assistant text.
          const content = delta["content"];
          if (typeof content === "string" && content.length > 0) {
            yield { text: content };
          }

          // Tool call deltas.
          const toolCallDeltas = delta["tool_calls"] as
            | Array<{
                index: number;
                id?: string;
                function?: { name?: string; arguments?: string };
              }>
            | undefined;

          if (Array.isArray(toolCallDeltas)) {
            for (const tc of toolCallDeltas) {
              let pending = pendingToolCalls.get(tc.index);
              if (!pending) {
                pending = { id: "", name: "", arguments: "" };
                pendingToolCalls.set(tc.index, pending);
              }
              if (tc.id) pending.id = tc.id;
              if (tc.function?.name) pending.name = tc.function.name;
              if (tc.function?.arguments) pending.arguments += tc.function.arguments;
            }
          }

          if (choice.finish_reason) {
            lastFinishReason = choice.finish_reason;
            terminalChoiceSeen = true;
          }
        }

        // Providers stamp every chunk with the model that is answering; keep
        // the last value so the final chunk can report it.
        const chunkModel = (chunk as { model?: unknown }).model;
        if (typeof chunkModel === "string" && chunkModel.length > 0) servedModel = chunkModel;

        // The final chunk on most providers (GLM included when
        // include_usage: true) ships only a `usage` object with no choices.
        const rawUsage = (chunk as { usage?: unknown }).usage as
          | {
              prompt_tokens?: number;
              completion_tokens?: number;
              total_tokens?: number;
              prompt_tokens_details?: { cached_tokens?: number };
              completion_tokens_details?: { reasoning_tokens?: number };
            }
          | null
          | undefined;

        if (rawUsage) {
          const usage: Usage = {
            inputTokens: rawUsage.prompt_tokens ?? 0,
            outputTokens: rawUsage.completion_tokens ?? 0,
            totalTokens: rawUsage.total_tokens ?? 0,
          };
          if (typeof rawUsage.prompt_tokens_details?.cached_tokens === "number") {
            usage.cachedReadTokens = rawUsage.prompt_tokens_details.cached_tokens;
          }
          if (
            typeof rawUsage.completion_tokens_details?.reasoning_tokens === "number"
          ) {
            usage.thoughtTokens = rawUsage.completion_tokens_details.reasoning_tokens;
          }
          debug(`streamChat usage: input=${usage.inputTokens} output=${usage.outputTokens} total=${usage.totalTokens}`);
          yield { usage };
        }
      }
    } catch (err) {
      if (isRecoverableTransportError(err)) this.discardTransport();
      throw err;
    }

    signal?.throwIfAborted();
    const calls = [...pendingToolCalls.entries()].sort(([a], [b]) => a - b).map(([, call]) => call);
    const stopReason = validateStreamCompletion(lastFinishReason, calls);
    if (stopReason === "tool_calls") {
      for (const call of calls) yield { toolCall: call };
    }
    debug(`streamChat done: model=${servedModel ?? model} stop=${stopReason}`);
    yield { done: true, stopReason, ...(servedModel ? { model: servedModel } : {}) };
  }
}

/**
 * Parse an integer environment variable, falling back to a default. A set but
 * invalid value (not a finite positive integer) logs a stderr warning first, so
 * a typo never silently changes behaviour.
 */
function parseIntEnv(name: string, fallback: number): number {
  const raw = process.env[name];
  if (!raw) return fallback;
  const n = Number.parseInt(raw, 10);
  if (Number.isFinite(n) && n > 0) return n;
  warn(`invalid ${name} value "${raw}"; falling back to ${fallback}`);
  return fallback;
}
/** Bound only provider reads; yielded items leave the timer stopped during ACP backpressure. */
async function* readWithIdleTimeout<T>(
  stream: AsyncIterable<T> & { controller?: AbortController },
  signal: AbortSignal | undefined,
  timeoutMs: number,
): AsyncGenerator<T> {
  const iterator = stream[Symbol.asyncIterator]();
  let completed = false;
  try {
    while (true) {
      if (signal?.aborted) throw abortError(signal);
      const next = Promise.resolve().then(() => iterator.next());
      const result = await new Promise<IteratorResult<T>>((resolve, reject) => {
        let settled = false;
        const cleanup = () => {
          clearTimeout(timer);
          signal?.removeEventListener("abort", onAbort);
        };
        const rejectForAbort = () => settleReject(abortError(signal!));
        const settleResolve = (value: IteratorResult<T>) => {
          if (settled) return;
          settled = true;
          cleanup();
          if (signal?.aborted) reject(abortError(signal));
          else resolve(value);
        };
        const settleReject = (reason: unknown) => {
          if (settled) return;
          settled = true;
          cleanup();
          reject(signal?.aborted ? abortError(signal) : reason);
        };
        const onAbort = () => rejectForAbort();
        const timer = setTimeout(() => {
          if (signal?.aborted) {
            rejectForAbort();
            return;
          }
          settleReject(new ModelStreamIdleTimeoutError(`No provider stream data for ${timeoutMs}ms`));
        }, timeoutMs);
        signal?.addEventListener("abort", onAbort, { once: true });
        if (signal?.aborted) rejectForAbort();
        next.then(settleResolve, settleReject);
      });
      if (result.done) {
        completed = true;
        return;
      }
      yield result.value;
    }
  } finally {
    if (!completed) {
      stream.controller?.abort();
      try {
        const cleanup = iterator.return?.();
        if (cleanup) void Promise.resolve(cleanup).catch(() => undefined);
      } catch {
        // Stream cancellation is best-effort while unwinding an error or abort.
      }
    }
  }
}

function abortError(signal: AbortSignal): unknown {
  return signal.reason ?? new Error("Model stream aborted");
}


/**
 * Decide whether a model supports GLM "thinking" mode based on its name
 * (the GLM-4.5 / GLM-4.6 / GLM-4.7 / GLM-5.x families).
 */
function modelSupportsThinking(model: string): boolean {
  return /^glm-(?:4\.[567]|5)/i.test(model);
}

/**
 * Parse the `ACP_GLM_THINKING` env override into an explicit boolean, or
 * `undefined` when the variable is unset. `true`/`1` force thinking on;
 * anything else forces it off.
 */
function thinkingOverride(): boolean | undefined {
  const override = process.env["ACP_GLM_THINKING"];
  if (override !== undefined) {
    return override.toLowerCase() === "true" || override === "1";
  }
  return undefined;
}

/**
 * Build the Z.AI `thinking` / `reasoning_effort` extra-body params for a call.
 *
 * Z.AI exposes two parameters:
 * - `thinking` — an on/off gate: `{"type":"enabled"}` or `{"type":"disabled"}`
 * - `reasoning_effort` — controls thinking depth. On the GLM-5.3 family the
 *   endpoint validates it against `none | minimal | low | medium | high |
 *   xhigh | max` (an invalid value returns business code 1210). GLM-5.4 acts
 *   on it too but does not validate it: an unknown value returns HTTP 200 and
 *   runs at the default level, `max`. glm-5-turbo and glm-4.7 ignore it.
 *
 * {@link ThoughtLevel} values map as follows:
 * - `none` → thinking disabled
 * - `on`   → thinking enabled (no reasoning_effort)
 * - `minimal` … `max` → thinking enabled + reasoning_effort=<level>
 *   (GLM-5.4 and the 5.3 family only)
 *
 * Caveat: GLM-5.3 and GLM-5.3-Flash reject `thinking: { type: "disabled" }`
 * (it is no longer a silent no-op). GLM-5.4 accepts `disabled` and
 * `reasoning_effort: "none"`, but keeps reasoning at about its `low` level.
 * `none` is therefore not offered as a level for any of them (see
 * {@link getThoughtLevels}), and `ACP_GLM_THINKING=false` leaves thinking
 * enabled rather than sending `disabled`.
 *
 * The `ACP_GLM_THINKING` env override still wins for models that accept it:
 * `false` forces thinking off, `true` forces it on (ignoring a `none` level).
 * When `effort` is unset the model defaults are used, preserving the
 * pre-thought-level behaviour.
 */
export function buildThinkingParams(
  model: string,
  effort?: ThoughtLevel
): Record<string, unknown> {
  const params: Record<string, unknown> = {};

  const override = thinkingOverride();
  const modelCanThink = modelSupportsThinking(model);
  // GLM-5.4, GLM-5.3 / Flash (and aliases routed to them) cannot turn thinking
  // off: 5.3 and Flash error on thinking.type=disabled, and GLM-5.4 accepts it
  // but keeps reasoning at about its low level.
  const thinkingLockedOn = isReasoningEffortModel(model);

  // Explicit env override to disable wins, except on models that cannot turn
  // thinking off.
  if (override === false && !thinkingLockedOn) {
    if (modelCanThink) params["thinking"] = { type: "disabled" };
    return params;
  }

  const canThink = override === true || modelCanThink;

  // A `none` level disables thinking, unless the env override forces it on
  // or the model cannot turn thinking off.
  if (effort === "none" && override !== true && !thinkingLockedOn) {
    if (canThink) params["thinking"] = { type: "disabled" };
    return params;
  }

  if (!canThink) return params;

  params["thinking"] = { type: "enabled" };

  // reasoning_effort is only meaningful for GLM-5.4 and the GLM-5.3 family.
  // glm-5-turbo and glm-4.7 accept it without validating it and answer
  // identically either way. Flash only honours low/high/max, so we send the
  // advertised ladder rather than the full 5.3 set. The remaining levels
  // ("on", and "none" when thinking is force-enabled via the env override)
  // carry no valid effort, so we omit the field.
  if (
    effort !== undefined &&
    isReasoningEffortModel(model) &&
    getThoughtLevels(model).includes(effort)
  ) {
    params["reasoning_effort"] = effort;
  }

  return params;
}
