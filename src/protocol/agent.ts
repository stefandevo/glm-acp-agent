import { randomUUID } from "node:crypto";
import { join as pathJoin } from "node:path";
import { PACKAGE_VERSION } from "../package-version.js";
import type { ChatCompletionContentPart } from "openai/resources/index.js";
import type {
  Agent,
  AgentSideConnection,
  ClientCapabilities,
  InitializeRequest,
  InitializeResponse,
  NewSessionRequest,
  NewSessionResponse,
  PromptRequest,
  PromptResponse,
  CancelNotification,
  AuthenticateRequest,
  AuthenticateResponse,
  SetSessionModeRequest,
  SetSessionModeResponse,
  CloseSessionRequest,
  ListSessionsRequest,
  ListSessionsResponse,
  LoadSessionRequest,
  LoadSessionResponse,
  ForkSessionRequest,
  ForkSessionResponse,
  ResumeSessionRequest,
  ResumeSessionResponse,
  SetSessionModelRequest,
  SetSessionModelResponse,
  SetSessionConfigOptionRequest,
  SetSessionConfigOptionResponse,
  SessionConfigOption,
  AvailableCommand,
  ModelInfo,
  StopReason,
  Usage,
} from "@agentclientprotocol/sdk";
import { PROTOCOL_VERSION as VERSION, RequestError } from "@agentclientprotocol/sdk";
import {
  GlmClient,
  getAvailableModels,
  getDefaultModel,
  getContextWindow,
  isVisionNativeModel,
  ERR_CONTEXT_OVERFLOW,
  isRecoverableTransportError,
  getThoughtLevels,
  resolveThoughtLevel,
  isThoughtLevel,
  type GlmMessage,
  type GlmStreamChunk,
  type StreamChatOptions,
  type ThoughtLevel,
} from "../llm/glm-client.js";
import { ToolExecutor, INTERRUPTED_TOOL_RESULT, isUserRejectedToolResult, planEntriesFor, type TodoItem, type ToolExecutionOutcome } from "../tools/executor.js";
import { ProcessSupervisor } from "../tools/process-supervisor.js";
import { readLocalTextPrefix } from "../tools/file-reader.js";
import { TOOL_DEFINITIONS, type ToolDefinition } from "../tools/definitions.js";
import { connectSessionMcpServers, type SessionMcpTools } from "../tools/session-mcp-client.js";
import { SessionStore, type PersistedSession } from "./session-store.js";
import { SessionLifecycle, type TransitionLease } from "./session-lifecycle.js";
import { checkModelTransition } from "./model-transition.js";
import { buildSystemPrompt } from "./system-prompt.js";
import {
  discoverSlashCommands,
  parseSlashCommand,
  renderSlashCommand,
  type SlashCommand,
} from "./slash-commands.js";
import { preprocessImageBlocks, buildPromptBlockDiagnosticLines } from "./image-preprocessor.js";
import {
  DEFAULT_GOAL_MAX_ROUNDS,
  GOAL_NO_PROGRESS_ROUNDS,
  GOAL_USAGE,
  addGoalTokens,
  formatTurnLimit,
  createGoal,
  formatGoalStatus,
  goalAchievedNotice,
  goalBlockedNotice,
  mergeUsage,
  goalClearedNotice,
  goalContinuationDisplayText,
  goalInterruptedDisplayText,
  goalPausedNotice,
  goalPauseNotice,
  parseGoalCommand,
  parseGoalInvocation,
  parseTurnLimit,
  renderGoalDirective,
  renderGoalContinuation,
  renderGoalInterrupted,
  renderGoalResume,
  resumeGoalState,
  restoreGoal,
  turnLimitForLoop,
  type GoalCommand,
  type GoalPauseReason,
  type GoalState,
  type GoalTurnLimit,
} from "./goal.js";
import { GoalJudgeUnavailableError, evaluateGoal } from "./goal-evaluator.js";
import { isDeclinedAskResult } from "../tools/ask-question.js";
import { StdioVisionMcpClient, type VisionMcpClient } from "../tools/vision-mcp-client.js";
import { resolveApiKey } from "../llm/credentials.js";
import { QuotaClient, formatQuotaUsage } from "../llm/quota-client.js";
import { debug, error, isDebugEnabled } from "../llm/logger.js";
import { validateStreamCompletion } from "../llm/stream-state.js";
import { SessionCost } from "../llm/usage-cost.js";
import {
  appendCompactionNote,
  assertValidHistory,
  compactToBudget,
  estimateMessagesTokens,
  ToolSchemaTokenCache,
  type ContextBudget,
} from "./context-budget.js";

/**
 * Maximum bytes of AGENTS.md / CLAUDE.md to embed in the system prompt.
 * Caps the input-token cost of a single project's context. Z.AI prompt
 * caching will absorb repeated reads across turns of the same session, but
 * this still bounds the worst case for projects that ship enormous spec
 * files in their AGENTS.md.
 */
const PROJECT_CONTEXT_CAP_CHARS = 8 * 1024;
// Four UTF-8 bytes per character bounds disk I/O while retaining the existing
// character cap even for non-ASCII project instructions.
const PROJECT_CONTEXT_CAP_BYTES = PROJECT_CONTEXT_CAP_CHARS * 4;

/**
 * ACP session mode identifiers. These control when the agent requests user
 * permission for tool calls that mutate state.
 */
export type SessionModeId = "default" | "accept_edits" | "bypass_permissions";

/**
 * The session modes we advertise, in the order clients should display them.
 *
 * Single source of truth for both the ACP `modes` state (`session/set_mode`)
 * and the `mode`-category SessionConfigOption. Clients like Zed suppress the
 * legacy mode selector as soon as an agent advertises any config option, so
 * the same list has to reach the UI through both channels.
 */
const SESSION_MODES: ReadonlyArray<{
  id: SessionModeId;
  name: string;
  description: string;
}> = [
  {
    id: "default",
    name: "Ask for permission",
    description: "Prompt before edits and commands.",
  },
  {
    id: "accept_edits",
    name: "Auto-approve edits",
    description: "Edits run without prompting. Commands still prompt.",
  },
  {
    id: "bypass_permissions",
    name: "Bypass all permissions",
    description: "Edits and commands run without prompting.",
  },
];

const SESSION_MODE_IDS: SessionModeId[] = SESSION_MODES.map((mode) => mode.id);

function isSessionModeId(value: unknown): value is SessionModeId {
  return typeof value === "string" && SESSION_MODE_IDS.includes(value as SessionModeId);
}

/**
 * Display names for thought levels shown in client UIs. Kept as an exhaustive
 * map (not capitalize-first-letter) so `xhigh` renders as "X-High" and adding
 * a level forces a conscious naming decision here.
 */
const THOUGHT_LEVEL_NAMES: Record<ThoughtLevel, string> = {
  none: "Off",
  on: "On",
  minimal: "Minimal",
  low: "Low",
  medium: "Medium",
  high: "High",
  xhigh: "X-High",
  max: "Max",
};

/** Per-session state */
interface SessionState {
  cwd: string;
  messages: GlmMessage[];
  abortController: AbortController | null;
  /**
   * Promise that resolves once the currently-running prompt loop has fully
   * unwound. Tracking this lets a follow-up prompt wait for the previous loop
   * to observe its abort before mutating shared session state.
   */
  promptPromise: Promise<void> | null;
  /**
   * A deferred timeout checkpoint scheduled after this prompt drains. Set at
   * most once per session state (by a timed-out fork/restore drain) and
   * awaited by the drained prompt's cleanup so its ACP response cannot outrun
   * the checkpoint it triggered. Deliberately never reset: a later await on
   * the settled promise is a no-op, and a replacement session state installs
   * its own field.
   */
  drainCheckpointPromise?: Promise<void> | null;
  /** True while closeSession is waiting for the active prompt to unwind. */
  closing: boolean;
  /** True after closeSession has disposed and removed this session. */
  closed: boolean;
  /** De-duplicates MCP cleanup between closeSession and agent shutdown. */
  disposePromise: Promise<void> | null;
  title: string | null;
  updatedAt: string;
  /** Active model for this session (clients can change via `session/set_model`). */
  model: string;
  /** Per-session tool schemas, including client-supplied MCP tools. */
  toolDefinitions: ToolDefinition[];
  /** Connected client-supplied MCP tools for this session. */
  mcpTools: SessionMcpTools | null;
  /** Active permission mode for this session (clients can change via `session/set_mode`). */
  mode: SessionModeId;
  /** Reasoning effort for this session, controlled via the `thought_level` config option. */
  thoughtLevel: ThoughtLevel;
  /** Slash commands discovered under this session's cwd, advertised to the client. */
  commands: SlashCommand[];
  /** The session's `/goal`, or `null` when none is set. */
  goal: GoalState | null;
  /**
   * The session's latest task list, whole-list replaced by each `todowrite`.
   * Persisted so a reloaded thread can replay its checklist as a plan update;
   * empty when no list was ever written.
   */
  todos: TodoItem[];
  /**
   * Cumulative spend at API rates for this live session, sent as `cost` on
   * `usage_update` when `ACP_GLM_REPORT_COST` is on. Not persisted: a session
   * restored from disk starts a new total.
   */
  cost: SessionCost;
  /**
   * The `used` and `size` of the last `usage_update` this live session sent,
   * repeated once an evaluator call moves the session cost. Not persisted.
   */
  lastUsageUpdate?: { used: number; size: number };
  /**
   * Replay text for user messages whose stored content is not what the user
   * typed — a slash command expanded into its body, an image swapped for its
   * vision annotation. The model reads `messages`; the client's transcript
   * reads this.
   *
   * Keyed by message identity rather than by position: `compactMessages`
   * evicts whole turns from `messages`, and an index-keyed map would then
   * point at the wrong message. A WeakMap also drops evicted entries on its
   * own. Serialized to indices at save time and rebuilt on load.
   */
  displayText: WeakMap<GlmMessage, string>;
  /**
   * Message list from before this prompt's compaction. Restored when a
   * cancelled or dropped turn produced no assistant or tool output, so the
   * shortened transcript is not saved. The user prompt stays in that list.
   * Not persisted.
   */
  messagesBeforeCompaction?: GlmMessage[];
  /** Synchronous gate for replacement and close transitions. */
  lifecycle: SessionLifecycle;
}

interface SessionTransition {
  lifecycle: SessionLifecycle;
  promise: Promise<unknown> | null;
  closePromise: Promise<void> | null;
  original: SessionState | null;
  restoreAbortController: AbortController | null;
}

/** A connected MCP client that remains agent-owned until its session installs it. */
interface PendingMcpSetup {
  tools: Promise<SessionMcpTools>;
  release: () => void;
  dispose: () => Promise<void>;
}

/** ACP stop reasons that the prompt loop can produce internally. */
type InternalStopReason = StopReason;

/**
 * What the prompt loop reports back to the goal loop: the tool calls the
 * model issued, and whether the user dismissed an `ask_user_question` form
 * mid-round, which #154's batch handling turns into a cancelled round without
 * an abort.
 */
interface PromptLoopMetrics {
  toolCalls: number;
  questionDismissed: boolean;
}

/**
 * Slash commands the agent answers itself, with no model call. In ACP every
 * prompt is a turn, so each of these must deliver its reply through
 * {@link goalPickupAfterReply}: a round the command interrupted then picks
 * back up when a goal is active. The list exists so tests can exercise every
 * local command the same way; add to it when adding a command.
 */
const LOCAL_COMMANDS = ["goal", "usage"] as const;
export type LocalCommand = (typeof LOCAL_COMMANDS)[number];

/** Extract the text after a leading `/usage` in a prompt block, or `undefined`. */
function parseUsageInvocation(text: string): string | undefined {
  const match = /^\/usage(?:\s+([\s\S]*))?$/.exec(text.trim());
  return match ? (match[1] ?? "") : undefined;
}

/**
 * After a local command's reply, the pickup that lets an interrupted goal
 * round continue through the normal prompt flow: a user-role message that
 * restates the condition, shown to the client as the pickup line. `null`
 * when no goal is active and the reply was the whole prompt.
 */
function goalPickupAfterReply(
  session: SessionState,
  interruptedBy: string
): { blocks: PromptRequest["prompt"]; display: string } | null {
  const goal = session.goal;
  if (!goal || goal.status !== "active") return null;
  return {
    blocks: [{ type: "text", text: renderGoalInterrupted(goal.condition, interruptedBy) }],
    display: goalInterruptedDisplayText(interruptedBy),
  };
}

/**
 * Optional dependencies for tests.
 */
export interface GlmAcpAgentOptions {
  /** Account quota reader shared by /usage and the _glm/usage extension. */
  quotaClient?: Pick<QuotaClient, "getUsage">;
  /** Override the GLM client (used in tests). */
  glm?: {
    streamChat: (
      messages: GlmMessage[],
      signal?: AbortSignal,
      options?: StreamChatOptions
    ) => AsyncIterable<GlmStreamChunk>;
    getMaxOutputTokens?: () => number;
  };
  /**
   * Maximum number of model/tool turns per single prompt. Default 100,
   * overridable via `$ACP_GLM_MAX_TURNS`.
   */
  maxTurns?: number;
  /**
   * Maximum continuation rounds a `/goal` may run before it pauses itself.
   * Default 20, overridable via `$ACP_GLM_GOAL_MAX_ROUNDS`.
   */
  goalMaxRounds?: number;
  /**
   * Model/tool turns each `/goal` round may take before it pauses on
   * `max_turn_requests`. Defaults to the agent's `maxTurns`; overridable via
   * `$ACP_GLM_GOAL_MAX_TURNS`, and per goal with `--turns`.
   */
  goalMaxTurns?: GoalTurnLimit;
  /**
   * Override the session store (used in tests). When undefined the agent
   * uses an on-disk store rooted at `$ACP_GLM_SESSION_DIR` /
   * `$XDG_STATE_HOME/glm-acp-agent/sessions` / `~/.local/state/glm-acp-agent/sessions`.
   * Pass `null` to disable persistence entirely.
   */
  sessionStore?: SessionStore | null;
  /**
   * Vision MCP client used to analyze ACP image blocks via @z_ai/mcp-server.
   * Pass `null` to disable vision entirely (image blocks degrade to a text
   * placeholder). When undefined the agent lazy-creates a StdioVisionMcpClient
   * on first use.
   */
  visionClient?: VisionMcpClient | null;
  /** Test-only override for the bounded live-restore prompt drain. */
  sessionDrainTimeoutMs?: number;
  /** Override session MCP setup for deterministic lifecycle tests. */
  connectSessionMcpServers?: typeof connectSessionMcpServers;
  /** Override session MCP setup for shutdown/lifecycle tests. */
  mcpConnector?: (servers: Parameters<typeof connectSessionMcpServers>[0], signal?: AbortSignal) => Promise<SessionMcpTools>;
  /** Test-only override for the bounded shutdown prompt-drain deadline. */
  shutdownDrainTimeoutMs?: number;
}

/**
 * GlmAcpAgent implements the ACP `Agent` interface.
 *
 * It bridges the ACP protocol (via `AgentSideConnection`) and the Zhipu AI
 * GLM series models (via `GlmClient`), providing a full prompt loop with
 * tool-calling and streaming support.
 */
// 20 turns is a handful of tool calls; real editing sessions routinely need
// more, and hitting the cap mid-task surfaces as Zed's "reached the turn
// limit — send a message to continue". The cap does not cancel the final
// turn's tools; their real results are saved. Still overridable via
// ACP_GLM_MAX_TURNS.
export const DEFAULT_MAX_TURNS = 100;

function interruptedToolHistory(partial: string): string {
  if (partial.length === 0) return INTERRUPTED_TOOL_RESULT;
  return `${partial}\n\n${INTERRUPTED_TOOL_RESULT}`;
}

/**
 * Resolve the fallback maxTurns from `$ACP_GLM_MAX_TURNS` when the caller did
 * not pass an explicit value. Returns `undefined` when unset or invalid (the
 * constructor then applies the default, and logs a warning on invalid input).
 * Values that floor below 1 (e.g. 0.5) count as invalid — flooring them to 0
 * would just be silently replaced by the default in the constructor.
 */
function envMaxTurns(): number | undefined {
  const raw = process.env["ACP_GLM_MAX_TURNS"];
  if (raw === undefined || raw === "") return undefined;
  const parsed = Number(raw);
  if (!Number.isFinite(parsed) || Math.floor(parsed) < 1) {
    process.stderr.write(
      `glm-acp-agent: ignoring invalid ACP_GLM_MAX_TURNS="${raw}"\n`
    );
    return undefined;
  }
  return Math.floor(parsed);
}

/**
 * Resolve the `/goal` round budget from `$ACP_GLM_GOAL_MAX_ROUNDS`. Returns
 * `undefined` when unset or invalid, so the constructor can apply the default
 * and warn on invalid input.
 */
function envGoalMaxRounds(): number | undefined {
  const raw = process.env["ACP_GLM_GOAL_MAX_ROUNDS"];
  if (raw === undefined || raw === "") return undefined;
  const parsed = Number(raw);
  if (!Number.isFinite(parsed) || Math.floor(parsed) < 1) {
    process.stderr.write(
      `glm-acp-agent: ignoring invalid ACP_GLM_GOAL_MAX_ROUNDS="${raw}"\n`
    );
    return undefined;
  }
  return Math.floor(parsed);
}

/**
 * Resolve the per-round turn limit for `/goal` from
 * `$ACP_GLM_GOAL_MAX_TURNS`: a positive integer or `unlimited`. Returns
 * `undefined` when unset or invalid, so the constructor can fall back to the
 * agent's own `maxTurns` and warn on invalid input.
 */
function envGoalMaxTurns(): GoalTurnLimit | undefined {
  const raw = process.env["ACP_GLM_GOAL_MAX_TURNS"]?.trim();
  if (!raw) return undefined;
  const parsed = parseTurnLimit(raw);
  if (parsed === undefined) {
    process.stderr.write(
      `glm-acp-agent: ignoring invalid ACP_GLM_GOAL_MAX_TURNS="${raw}" (expected a positive number or "unlimited")\n`
    );
    return undefined;
  }
  return parsed;
}

/**
 * Resolve an evaluator model id against the advertised catalog
 * (case-insensitive), so `--judge GLM-5.3-Flash` lands on `glm-5.3-flash`.
 * Returns `undefined` for anything else; the agent never sends an
 * unrecognised id to the provider for a goal evaluation.
 */
function resolveJudgeModel(raw: string): string | undefined {
  const wanted = raw.trim().toLowerCase();
  return getAvailableModels().find((model) => model.modelId.toLowerCase() === wanted)?.modelId;
}

function advertisedJudgeModels(): string {
  return getAvailableModels().map((model) => model.modelId).join(", ");
}

/**
 * Agent-wide default evaluator model for `/goal`, from
 * `$ACP_GLM_GOAL_JUDGE_MODEL`. `undefined` means the session's own model
 * judges; a goal's `--judge` flag takes precedence over this. An id that is
 * not an advertised model is ignored with a stderr warning, like the other
 * environment settings.
 */
function envGoalJudgeModel(): string | undefined {
  const raw = process.env["ACP_GLM_GOAL_JUDGE_MODEL"]?.trim();
  if (!raw) return undefined;
  const resolved = resolveJudgeModel(raw);
  if (!resolved) {
    process.stderr.write(
      `glm-acp-agent: ignoring ACP_GLM_GOAL_JUDGE_MODEL="${raw}": not an advertised model (${advertisedJudgeModels()}).\n`
    );
    return undefined;
  }
  return resolved;
}

/**
 * ACP StopReason has no value for a dropped provider connection. These
 * sentences are the user-facing reason. The no-reply sentence is also stored
 * as assistant text when the turn produced nothing, so a later load or fork
 * shows the same fact. Padding newlines are added only on the live update.
 * The stored note is not a retry id: a later prompt with the same text is a
 * new user turn.
 */
const CONNECTION_LOST_NO_REPLY =
  "Connection lost before a reply was saved. Your message is still in the session. Send another message to continue.";
const CONNECTION_LOST_KEEP_WORK =
  "Connection lost. Send a message to continue.";

export class GlmAcpAgent implements Agent {
  private sessions: Map<string, SessionState> = new Map();
  private readonly sessionSaveRevisions = new WeakMap<SessionState, number>();
  private sessionTodos: Map<string, TodoItem[]> = new Map();
  private _glm: NonNullable<GlmAcpAgentOptions["glm"]> | null;
  private maxTurns: number;
  /** Continuation rounds a `/goal` may run before it pauses itself. */
  private goalMaxRounds: number;
  /** Model/tool turns each `/goal` round may take; "unlimited" for no cap. */
  private goalMaxTurns: GoalTurnLimit;
  /** Forward GLM reasoning to the client as agent_thought_chunk. Default on; disable with ACP_GLM_STREAM_THINKING=false. */
  private streamThinking: boolean;
  /** Send the session's cumulative spend at API rates as `cost` on `usage_update`. Default off; enable with ACP_GLM_REPORT_COST=true. */
  private reportCost: boolean;
  private clientCapabilities: ClientCapabilities | null = null;
  private sessionStore: SessionStore | null;
  private _visionClient: VisionMcpClient | null;
  private visionClientExplicit: boolean;
  private sessionDrainTimeoutMs: number;
  private connectMcpServers: typeof connectSessionMcpServers;
  private transitions = new Map<string, SessionTransition>();
  private readonly mcpConnector: NonNullable<GlmAcpAgentOptions["mcpConnector"]>;
  private readonly pendingSetups = new Set<PendingMcpSetup>();
  private readonly processSupervisor = new ProcessSupervisor();
  private readonly toolSchemaTokenCache = new ToolSchemaTokenCache();
  private shuttingDown = false;
  private readonly quotaClient: Pick<QuotaClient, "getUsage">;
  private shutdownPromise: Promise<void> | null = null;
  private readonly shutdownDrainTimeoutMs: number;

  constructor(
    private connection: AgentSideConnection,
    options: GlmAcpAgentOptions = {}
  ) {
    // The SDK's connection signal is not initialized until its agent factory returns.
    this.quotaClient = options.quotaClient ?? new QuotaClient({ signal: () => connection.signal });
    this._glm = options.glm ?? null;
    const candidateMaxTurns = options.maxTurns ?? envMaxTurns() ?? DEFAULT_MAX_TURNS;
    const floored = Math.floor(candidateMaxTurns);
    this.maxTurns =
      Number.isFinite(floored) && floored >= 1 ? floored : DEFAULT_MAX_TURNS;
    const candidateGoalRounds = options.goalMaxRounds ?? envGoalMaxRounds() ?? DEFAULT_GOAL_MAX_ROUNDS;
    const flooredGoalRounds = Math.floor(candidateGoalRounds);
    this.goalMaxRounds =
      Number.isFinite(flooredGoalRounds) && flooredGoalRounds >= 1
        ? flooredGoalRounds
        : DEFAULT_GOAL_MAX_ROUNDS;
    this.goalMaxTurns = options.goalMaxTurns ?? envGoalMaxTurns() ?? this.maxTurns;
    this.sessionStore =
      options.sessionStore === null
        ? null
        : (options.sessionStore ?? new SessionStore());
    this.visionClientExplicit = "visionClient" in options;
    this._visionClient = options.visionClient ?? null;
    this.sessionDrainTimeoutMs = options.sessionDrainTimeoutMs ?? 30_000;
    this.mcpConnector = options.mcpConnector ?? options.connectSessionMcpServers ?? connectSessionMcpServers;
    this.connectMcpServers = this.mcpConnector;
    this.shutdownDrainTimeoutMs = options.shutdownDrainTimeoutMs ?? 4_000;
    this.streamThinking = process.env["ACP_GLM_STREAM_THINKING"]?.toLowerCase() !== "false";
    this.reportCost = process.env["ACP_GLM_REPORT_COST"] === "true" || process.env["ACP_GLM_REPORT_COST"] === "1";
  }

  private get glm(): NonNullable<GlmAcpAgentOptions["glm"]> {
    if (this._glm === null) {
      this._glm = new GlmClient();
    }
    return this._glm;
  }

  private get visionClient(): VisionMcpClient | null {
    if (this.visionClientExplicit) return this._visionClient;
    if (!this._visionClient) {
      const apiKey = resolveApiKey();
      if (!apiKey) return null;
      this._visionClient = new StdioVisionMcpClient({ apiKey });
    }
    return this._visionClient;
  }

  // ---------------------------------------------------------------------------
  // ACP Lifecycle
  // ---------------------------------------------------------------------------

  async initialize(params: InitializeRequest): Promise<InitializeResponse> {
    // Negotiate the lowest version both sides support.
    const negotiatedVersion =
      params.protocolVersion <= VERSION ? params.protocolVersion : VERSION;

    // Keep client capabilities for compatibility with ACP initialize payloads.
    // Built-in local tools run in this agent process and are not gated on
    // client fs/terminal support.
    this.clientCapabilities = params.clientCapabilities ?? null;

    return {
      protocolVersion: negotiatedVersion,
      agentInfo: {
        name: "glm-acp-agent",
        version: PACKAGE_VERSION,
      },
      // Advertise auth methods so the ACP registry verifier and capable
      // clients can discover how to configure us. The `agent`-default method
      // (no `type` discriminator) signals that the agent reads its credentials
      // itself at startup; the experimental `env_var` method gives clients
      // that support it the metadata to prompt the user for the right var.
      authMethods: [
        {
          id: "z-ai-api-key",
          name: "Z.AI API key",
          description:
            "Set Z_AI_API_KEY in the environment, or run `glm-acp-agent --setup` once to store the key on disk. Generate one at https://z.ai/manage-apikey/apikey-list",
        },
        {
          type: "env_var",
          id: "z_ai_api_key",
          name: "Z.AI API key",
          description:
            "API key for the Z.AI / Zhipu AI service. Generate one at https://z.ai/manage-apikey/apikey-list",
          link: "https://z.ai/manage-apikey/apikey-list",
          vars: [
            {
              name: "Z_AI_API_KEY",
              label: "Z.AI API key",
              secret: true,
              optional: false,
            },
          ],
        },
      ],
      agentCapabilities: {
        _meta: {
          "glm-acp-agent/usage": { version: 1, method: "_glm/usage" },
        },
        loadSession: true,
        mcpCapabilities: {
          http: true,
        },
        promptCapabilities: {
          // Baseline (text + resource_link) is implicit; we additionally accept
          // embedded resources for inline file context, plus images for
          // glm-5v-turbo native vision and the Vision MCP fallback path.
          // Set ACP_GLM_PROMPT_IMAGES=false (or =0) to stop advertising image
          // support so clients like Zed won't offer the image-attachment UI.
          embeddedContext: true,
          image: process.env["ACP_GLM_PROMPT_IMAGES"] !== "false" &&
                 process.env["ACP_GLM_PROMPT_IMAGES"] !== "0",
        },
        sessionCapabilities: {
          close: {},
          list: {},
          fork: {},
          resume: {},
        },
      },
    };
  }

  async authenticate(
    params: AuthenticateRequest
  ): Promise<AuthenticateResponse> {
    // Authentication is configured externally — either via Z_AI_API_KEY in the
    // environment or via the credentials file written by `glm-acp-agent --setup`.
    // The agent has nothing to do here; failures will surface when the model
    // is first called.
    void params;
    return {};
  }

  /** Custom account-level quota query; separate from ACP context-window usage. */
  async extMethod(method: string, params: Record<string, unknown>): Promise<Record<string, unknown>> {
    if (method !== "_glm/usage") throw RequestError.methodNotFound(method);
    if (!params || typeof params !== "object" || Array.isArray(params) || Object.keys(params).length > 0) {
      throw RequestError.invalidParams(undefined, "_glm/usage takes an empty object.");
    }
    if (this.shuttingDown) throw RequestError.internalError({ details: "Agent is shutting down" });
    const snapshot = await this.quotaClient.getUsage();
    return { ...snapshot };
  }

  async newSession(params: NewSessionRequest): Promise<NewSessionResponse> {
    if (this.shuttingDown) throw new Error("Agent is shutting down");
    const sessionId = randomUUID();
    debug(`newSession: id=${sessionId} cwd=${params.cwd} model=${getDefaultModel()}`);
    const setup = this.connectMcpForSession(params.mcpServers);
    try {
      const mcpTools = await setup.tools;
      const toolDefinitions = this.availableToolDefinitions(mcpTools);
      const agentsMd = await loadProjectContext(params.cwd);
      if (this.shuttingDown) throw new Error("Agent is shutting down");

    const systemPrompt: GlmMessage = {
      role: "system",
      content: buildSystemPrompt({
        cwd: params.cwd,
        tools: toolDefinitions.map((tool) => tool.function.name),
        agentsMd,
      }),
    };

    const model = getDefaultModel();
    // Default to the model's own default effort ("max" on GLM-5.4 and the 5.3
    // family, "on" otherwise) so out-of-the-box behaviour matches the
    // pre-thought-level default (thinking on, no explicit reasoning_effort).
    const thoughtLevel = resolveThoughtLevel(model, "max");

    const lifecycle = new SessionLifecycle();
    this.transitions.set(sessionId, {
      lifecycle,
      promise: null,
      closePromise: null,
      original: null,
      restoreAbortController: null,
    });
    this.sessions.set(sessionId, {
      cwd: params.cwd,
      messages: [systemPrompt],
      abortController: null,
      promptPromise: null,
      closing: false,
      closed: false,
      disposePromise: null,
      title: null,
      updatedAt: new Date().toISOString(),
      model,
      toolDefinitions,
      mcpTools,
      mode: "default",
      thoughtLevel,
      commands: discoverSlashCommands(params.cwd),
      goal: null,
      todos: [],
      cost: new SessionCost(this.reportCost),
      displayText: new WeakMap(),
      lifecycle,
      });

      this.scheduleAvailableCommands(sessionId);

      return {
        sessionId,
        models: this.modelsState(model),
        modes: this.modesState("default"),
        configOptions: this.configOptionsState(model, thoughtLevel, "default"),
      };
    } catch (error) {
      await setup.dispose();
      throw error;
    } finally {
      setup.release();
    }
  }

  /**
   * Queue an `available_commands_update` snapshot for a session.
   *
   * The notification is the only channel ACP gives us for slash-command
   * autocomplete — it is not part of any method's response — so every session
   * entry point (create / load / fork / resume) has to send one.
   *
   * It is deliberately *deferred* rather than awaited inline: a client learns a
   * session's id from the `session/new` / `session/fork` response, so a
   * notification written ahead of that response arrives for a session the client
   * has never heard of, and clients drop those. Sending on the next macrotask
   * puts it behind the response the caller is about to return (and, on load,
   * behind the replayed transcript), which is also when a client is ready to
   * paint the menu. Each send replaces the previous list wholesale.
   */
  private scheduleAvailableCommands(sessionId: string): void {
    setTimeout(() => {
      const session = this.sessions.get(sessionId);
      if (!session) return;
      void safeSessionUpdate(this.connection, {
        sessionId,
        update: {
          sessionUpdate: "available_commands_update",
          availableCommands: availableCommandsState(session.commands),
        },
      });
    }, 0);
  }

  async unstable_setSessionModel(
    params: SetSessionModelRequest
  ): Promise<SetSessionModelResponse> {
    const session = this.sessions.get(params.sessionId);
    if (!session) {
      throw new Error(`Session not found: ${params.sessionId}`);
    }
    this.assertConfigurable(params.sessionId, session);
    await this.applySessionModel(params.sessionId, session, params.modelId);
    return {};
  }

  /**
   * Switch a session to a new model id — shared by `session/set_model` and the
   * `model` config option. Uncatalogued ids are allowed on purpose (Z.AI may
   * offer models we haven't catalogued), but log a stderr hint. Persists,
   * notifies clients via `session_info_update`, and pushes a
   * `config_option_update` because the valid thought levels may differ between
   * models (e.g. switching from 5.3 to 4.7 drops the effort ladder).
   */
  private async applySessionModel(
    sessionId: string,
    session: SessionState,
    modelId: string
  ): Promise<void> {
    if (session.closing || session.closed) throw new Error(`Session is closing: ${sessionId}`);
    const compatibility = checkModelTransition(session.messages, modelId);
    if (!compatibility.ok) throw new Error(compatibility.message);
    // A native-image prompt may still be preprocessing and not yet appear in
    // history. Keep its selected input capability fixed through that turn.
    if (session.promptPromise && isVisionNativeModel(session.model) && !isVisionNativeModel(modelId)) {
      throw new Error("Cannot switch away from an image-capable model during an active prompt. Wait for the prompt to finish and try again.");
    }
    const available = getAvailableModels();
    const known = available.find((m) => m.modelId === modelId);
    if (!known) {
      process.stderr.write(
        `[glm-acp-agent] warning: model "${modelId}" is not in the advertised list; using as-is.\n`
      );
    }
    session.model = modelId;
    // The valid thought levels differ per model, so clamp the current level to
    // what the new model supports.
    session.thoughtLevel = resolveThoughtLevel(modelId, session.thoughtLevel);
    session.updatedAt = new Date().toISOString();
    // Persist immediately so a fork/reload before the next prompt doesn't
    // resurrect the previous model or thought level.
    await this.persistSession(sessionId, session);
    // Notify clients so any UI that displays the active model refreshes
    // immediately, instead of waiting for the next prompt to complete.
    await safeSessionUpdate(this.connection, {
      sessionId,
      update: {
        sessionUpdate: "session_info_update",
        updatedAt: session.updatedAt,
      },
    });
    await safeSessionUpdate(this.connection, {
      sessionId,
      update: {
        sessionUpdate: "config_option_update",
        configOptions: this.configOptionsState(
          session.model,
          session.thoughtLevel,
          session.mode
        ),
      },
    });
  }

  /**
   * Build the SessionConfigOptions we advertise: `thought_level` (levels depend
   * on the model, see {@link getThoughtLevels}), `mode`, and `model`.
   *
   * The `mode` option mirrors {@link modesState} as a `category: "mode"`
   * selector. Clients that render config options (Zed) suppress the legacy mode
   * selector once any config option is advertised, so the permission mode would
   * otherwise be unreachable from their UI. `currentMode` is always read from
   * the live session state, so a mode set through `session/set_mode` shows up
   * here too.
   *
   * The `model` option mirrors {@link modelsState} as a `category: "model"`
   * selector for the same reason: clients that render config options suppress
   * the legacy model selector too, so the active model would otherwise be
   * unreachable. `currentModel` is read from the live session state, so a model
   * set through `session/set_model` shows up here as well.
   */
  private configOptionsState(
    model: string,
    thoughtLevel: ThoughtLevel,
    currentMode: SessionModeId
  ): SessionConfigOption[] {
    const levels = getThoughtLevels(model);
    const modelOptions = availableModelsWith(model);
    return [
      {
        id: "thought_level",
        name: "Thinking",
        description: "Reasoning effort",
        category: "thought_level",
        type: "select" as const,
        currentValue: thoughtLevel,
        options: levels.map((level) => ({
          value: level,
          name: THOUGHT_LEVEL_NAMES[level],
        })),
      },
      {
        id: "mode",
        name: "Mode",
        description: "Tool permission mode",
        category: "mode",
        type: "select" as const,
        currentValue: currentMode,
        options: SESSION_MODES.map((mode) => ({
          value: mode.id,
          name: mode.name,
        })),
      },
      {
        id: "model",
        name: "Model",
        description: "GLM model for this session",
        category: "model",
        type: "select" as const,
        currentValue: model,
        options: modelOptions.map((m) => ({
          value: m.modelId,
          name: m.name,
        })),
      },
    ];
  }

  async setSessionConfigOption(
    params: SetSessionConfigOptionRequest
  ): Promise<SetSessionConfigOptionResponse> {
    const session = this.sessions.get(params.sessionId);
    if (!session) {
      throw new Error(`Session not found: ${params.sessionId}`);
    }
    this.assertConfigurable(params.sessionId, session);
    if (params.configId === "mode") {
      // Same reject-don't-coerce policy as thought_level below.
      if (!isSessionModeId(params.value)) {
        throw new Error(`Invalid mode value: ${String(params.value)}`);
      }
      session.mode = params.value;
      session.updatedAt = new Date().toISOString();
      await this.persistSession(params.sessionId, session);
      // Mirror setSessionMode so clients tracking the ACP mode state (rather
      // than the config option) stay in sync with the dropdown.
      await safeSessionUpdate(this.connection, {
        sessionId: params.sessionId,
        update: {
          sessionUpdate: "current_mode_update",
          currentModeId: session.mode,
        },
      });
      return {
        configOptions: this.configOptionsState(
          session.model,
          session.thoughtLevel,
          session.mode
        ),
      };
    }
    if (params.configId === "model") {
      // Same reject-don't-coerce policy as thought_level below, but only for
      // values that aren't model ids at all. Uncatalogued ids are allowed on
      // purpose, mirroring unstable_setSessionModel / ACP_GLM_MODEL.
      if (typeof params.value !== "string" || params.value.length === 0) {
        throw new Error(`Invalid model value: ${String(params.value)}`);
      }
      await this.applySessionModel(params.sessionId, session, params.value);
      return {
        configOptions: this.configOptionsState(
          session.model,
          session.thoughtLevel,
          session.mode
        ),
      };
    }
    if (params.configId !== "thought_level") {
      throw new Error(`Unknown config option: ${params.configId}`);
    }
    // Reject values that aren't a thought level at all (typos, stale ids from
    // another agent version) rather than silently coercing them.
    if (typeof params.value !== "string" || !isThoughtLevel(params.value)) {
      throw new Error(`Invalid thought_level value: ${String(params.value)}`);
    }
    // Auto-resolve a *known* level that isn't valid for the current model to
    // that model's default. This happens when a client caches a thoughtLevel
    // from a previous session (or model) and re-sends it for a model with a
    // different level set (e.g. "max" from glm-5.3 sent while on glm-4.7).
    session.thoughtLevel = resolveThoughtLevel(session.model, params.value);
    session.updatedAt = new Date().toISOString();
    await this.persistSession(params.sessionId, session);
    return {
      configOptions: this.configOptionsState(
        session.model,
        session.thoughtLevel,
        session.mode
      ),
    };
  }

  /**
   * Build the SessionModelState we advertise on session create/load/resume/fork.
   *
   * The active model is always included in `availableModels`, even when it
   * isn't in the advertised list — a session restored from disk can be pinned
   * to a de-listed id (`glm-5.2` was the previous default), and `ACP_GLM_MODEL`
   * / `session/set_model` both accept uncatalogued ids on purpose. Returning a
   * `currentModelId` outside the advertised set leaves pickers unable to
   * represent the selection the agent is actually using.
   */
  private modelsState(currentModelId: string): {
    availableModels: ModelInfo[];
    currentModelId: string;
  } {
    return { availableModels: availableModelsWith(currentModelId), currentModelId };
  }

  /** Build the SessionModeState we advertise on session create/load/resume/fork. */
  private modesState(currentModeId: SessionModeId): {
    availableModes: Array<{ id: SessionModeId; name: string; description: string }>;
    currentModeId: SessionModeId;
  } {
    return {
      availableModes: SESSION_MODES.map((mode) => ({ ...mode })),
      currentModeId,
    };
  }

  async setSessionMode(
    params: SetSessionModeRequest
  ): Promise<SetSessionModeResponse> {
    const session = this.sessions.get(params.sessionId);
    if (!session) {
      throw new Error(`Session not found: ${params.sessionId}`);
    }
    this.assertConfigurable(params.sessionId, session);
    if (!isSessionModeId(params.modeId)) {
      throw new Error(
        `Invalid modeId: ${params.modeId}. Valid modes are: ${SESSION_MODE_IDS.join(", ")}`
      );
    }
    const newMode = params.modeId;
    session.mode = newMode;
    session.updatedAt = new Date().toISOString();
    await this.persistSession(params.sessionId, session);
    await safeSessionUpdate(this.connection, {
      sessionId: params.sessionId,
      update: {
        sessionUpdate: "current_mode_update",
        currentModeId: newMode,
      },
    });
    // Config options are a separate state channel: re-publish them so a mode
    // dropdown (category "mode") doesn't keep a stale currentValue when the
    // mode changes through the classic ACP path.
    await safeSessionUpdate(this.connection, {
      sessionId: params.sessionId,
      update: {
        sessionUpdate: "config_option_update",
        configOptions: this.configOptionsState(
          session.model,
          session.thoughtLevel,
          session.mode
        ),
      },
    });
    return {};
  }

  // ---------------------------------------------------------------------------
  // Prompt Turn
  // ---------------------------------------------------------------------------

  async prompt(params: PromptRequest): Promise<PromptResponse> {
    const session = this.sessions.get(params.sessionId);
    if (!session || session.closing || session.closed) {
      throw new Error(`Session not found: ${params.sessionId}`);
    }
    if (!session.lifecycle.acceptsPrompts()) {
      throw new Error(`Session transition in progress: ${params.sessionId}`);
    }
    const generation = session.lifecycle.generation;
    const ownsPrompt = () => this.ownsSession(params.sessionId, session, generation);
    const preservesDrainingHistory = () => this.isDrainingOriginal(params.sessionId, session);

    // Reserve this lifecycle synchronously, before preprocessing can await.
    // Every queued prompt gets a distinct promise and chains behind the prompt
    // that was current when it arrived; otherwise several callers can all
    // resume from one old promise and enter the model concurrently.
    const predecessor = session.promptPromise;
    session.abortController?.abort();
    const abortController = new AbortController();
    const promptConnection = this.ownedPromptConnection(ownsPrompt, abortController.signal);
    session.abortController = abortController;
    let resolvePromptPromise!: () => void;
    const promptPromise = new Promise<void>((resolve) => {
      resolvePromptPromise = resolve;
    });
    session.promptPromise = promptPromise;

    // Abort the prompt automatically if the underlying connection closes.
    const onConnectionClose = () => abortController.abort();
    const connSignal = this.connection.signal;
    if (connSignal && !connSignal.aborted) {
      connSignal.addEventListener("abort", onConnectionClose, { once: true });
    } else if (connSignal?.aborted) {
      abortController.abort();
    }

    // Echo back the client-supplied messageId on every response (success,
    // cancelled, or error) so the client can correlate the turn.
    const userMessageId = params.messageId ?? undefined;

    let preprocessed: { blocks: PromptRequest["prompt"]; cleanups: Array<() => Promise<void>> } | undefined;
    const cancelledResponse = (): PromptResponse => {
      const cancelled: PromptResponse = { stopReason: "cancelled" };
      if (userMessageId) cancelled.userMessageId = userMessageId;
      return cancelled;
    };
    let userMessage: GlmMessage | undefined;

    try {
      if (predecessor) {
        try {
          await predecessor;
        } catch {
          // A previous loop's failure is already reported to its caller.
        }
      }
      if (abortController.signal.aborted || !ownsPrompt()) {
        return cancelledResponse();
      }

      // Local commands — answered by the agent with no model call — are
      // `/usage` and `/goal`. Each replies directly and, when a goal is
      // active, the round this prompt interrupted picks back up afterwards
      // (`goalPickupAfterReply`), so a quota or status check never leaves
      // the goal active but idle.
      let goalBlocks = params.prompt;
      /** Client-side text for the model-facing message, when it should differ from what was typed. */
      let goalDisplay: string | undefined;
      /** The condition titles a goal thread better than the typed command does. */
      let goalTitle: string | undefined;

      // Reserve /usage before file-backed command expansion and image preprocessing.
      // This informational command never calls the model or changes model history.
      const firstText = params.prompt.find(block => block.type === "text" && block.text.trim());
      const usageArgs = firstText?.type === "text" ? parseUsageInvocation(firstText.text) : undefined;
      if (usageArgs !== undefined) {
        const standalone = params.prompt.every(block => block.type === "text") &&
          params.prompt.map(block => block.type === "text" ? block.text : "").join("\n").trim() === "/usage";
        const text = standalone
          ? formatQuotaUsage(await waitForAbort(this.quotaClient.getUsage(), abortController.signal, "Quota lookup cancelled"))
          : "Usage: /usage (send without arguments or attachments)";
        if (abortController.signal.aborted || !ownsPrompt()) return cancelledResponse();
        await promptConnection.sessionUpdate({
          sessionId: params.sessionId,
          update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text } },
        });
        if (abortController.signal.aborted || !ownsPrompt()) return cancelledResponse();
        const pickup = goalPickupAfterReply(session, "/usage");
        if (!pickup) return { stopReason: "end_turn", ...(userMessageId ? { userMessageId } : {}) };
        goalBlocks = pickup.blocks;
        goalDisplay = pickup.display;
      }

      // `/goal` is reserved the same way. Its control words answer directly
      // with no model call; setting or resuming a goal mutates session state
      // and replaces the typed text with the directive the model acts on.
      const goalArgs = usageArgs === undefined && firstText?.type === "text" ? parseGoalInvocation(firstText.text) : undefined;
      if (goalArgs !== undefined) {
        const command = parseGoalCommand(goalArgs);
        const applied = this.applyGoalCommand(session, command);
        if ("reply" in applied) {
          if (abortController.signal.aborted || !ownsPrompt()) return cancelledResponse();
          await promptConnection.sessionUpdate({
            sessionId: params.sessionId,
            update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: applied.reply } },
          });
          if (abortController.signal.aborted || !ownsPrompt()) return cancelledResponse();
          if (applied.mutated) {
            session.updatedAt = new Date().toISOString();
            await this.persistSession(params.sessionId, session);
          }
          // A status check or a mistyped command interrupted a running round
          // only because ACP makes every prompt a turn; `/usage` above takes
          // the same path. Mutating commands (pause, clear, resume) never get
          // here with an active goal.
          const pickup = goalPickupAfterReply(
            session,
            command.kind === "status" ? "/goal status" : "an invalid /goal command"
          );
          if (!pickup) return { stopReason: "end_turn", ...(userMessageId ? { userMessageId } : {}) };
          goalBlocks = pickup.blocks;
          goalDisplay = pickup.display;
        } else {
          goalBlocks = this.armGoal(params.prompt, session, applied.arm);
          if (applied.arm.kind === "set") goalTitle = applied.arm.condition;
        }
      } else {
        const paused = session.goal;
        if (paused?.status === "paused" && paused.pauseReason === "awaiting_input") {
          // The user is answering the agent's question. Resume and tell the
          // model so, next to the answer itself; the client shows the typed
          // reply. Every other pause still needs an explicit /goal resume.
          resumeGoalState(paused, new Date().toISOString());
          goalBlocks = [
            ...params.prompt,
            { type: "text", text: renderGoalResume(paused.condition, 0, paused.maxRounds, this.hasAskTool()) },
          ];
        }
      }

      // Convert ACP content blocks into a GLM user message. Most models receive
      // plain text, with images preprocessed through Vision MCP. Native vision
      // models receive OpenAI-style multimodal content parts when the prompt
      // carries a supported image, and the same plain text otherwise.
      if (isDebugEnabled()) {
        for (const line of buildPromptBlockDiagnosticLines(params.prompt)) {
          debug(line);
        }
      }
      // Clients invoke an advertised command by sending `/name …` as ordinary
      // prompt text, so expand it here into the instructions its definition
      // holds. Unknown `/foo` is left alone and reaches the model as prose.
      const promptBlocks = expandPromptCommand(goalBlocks, session.commands);
      const visionNative = isVisionNativeModel(session.model);
      preprocessed = visionNative
        ? { blocks: promptBlocks, cleanups: [] }
        : await preprocessImageBlocks(
            promptBlocks,
            this.visionClient,
            abortController.signal
          );
      if (abortController.signal.aborted || !ownsPrompt()) {
        return cancelledResponse();
      }
      const userContent = visionNative
        ? renderVisionNativePromptBlocks(preprocessed.blocks)
        : renderPromptBlocks(preprocessed.blocks).content;
      userMessage = { role: "user", content: userContent };
      session.messages.push(userMessage);

      // What the user typed, rendered from the blocks as they arrived — before
      // command expansion and image analysis rewrote them for the model. Kept
      // separately so `session/load` replays the conversation the user had.
      const displayText = renderPromptBlocks(params.prompt).plainText;
      if (goalDisplay !== undefined) session.displayText.set(userMessage, goalDisplay);
      else if (displayText !== stringifyUserMessage(userContent)) {
        session.displayText.set(userMessage, displayText);
      }
      // A local command's pickup is a new user-role message the client has not
      // seen (it shows the command the user typed instead), so announce it.
      if (goalDisplay !== undefined) {
        await promptConnection.sessionUpdate({
          sessionId: params.sessionId,
          update: { sessionUpdate: "user_message_chunk", content: { type: "text", text: goalDisplay } },
        });
        if (abortController.signal.aborted || !ownsPrompt()) return cancelledResponse();
      }

      // Tool-call count for the goal loop's no-progress check; it reads it
      // after each round and resets it before the next.
      const toolCallCount: PromptLoopMetrics = { toolCalls: 0, questionDismissed: false };
      let loopResult = await this.runPromptLoop(
        params.sessionId,
        session,
        abortController.signal,
        ownsPrompt,
        preservesDrainingHistory,
        this.processSupervisor,
        toolCallCount,
        session.goal?.status === "active"
          ? turnLimitForLoop(session.goal.turnLimit, this.goalMaxTurns)
          : undefined
      );
      // While a goal is active the turn is judged when the model stops, and
      // a "not met" verdict starts another round inside this same prompt.
      if (session.goal?.status === "active") {
        loopResult = await this.runGoalLoop(
          params.sessionId,
          session,
          loopResult,
          toolCallCount,
          abortController.signal,
          promptPromise,
          promptConnection,
          ownsPrompt,
          preservesDrainingHistory
        );
      }
      const { stopReason, usage } = loopResult;

      // A queued prompt aborts this turn. The loop then reports cancellation
      // instead of the connection error, and the following save would replace
      // the checkpoint with the shortened transcript. Restoring keeps the
      // prompt, matching a cancel that never compacted.
      const turnCancelled = abortController.signal.aborted || stopReason === "cancelled";
      const restoredHistory = turnCancelled ? this.restoreCompactedHistory(session) : "none";
      if (!ownsPrompt()) {
        if (restoredHistory === "restored") {
          session.updatedAt = new Date().toISOString();
          await this.persistSession(params.sessionId, session);
        }
        return cancelledResponse();
      }
      session.updatedAt = new Date().toISOString();

      // Emit a session_info_update with the (possibly first-set) title and
      // updated timestamp so clients can show fresh metadata.
      const titleUpdate: { title?: string | null } =
        session.title === null
          ? (() => {
              const derived = (goalTitle ?? displayText)
                .slice(0, 80)
                .replace(/\s+/g, " ")
                .trim();
              session.title = derived.length > 0 ? derived : "New conversation";
              return { title: session.title };
            })()
          : {};

      await promptConnection.sessionUpdate({
        sessionId: params.sessionId,
        update: {
          sessionUpdate: "session_info_update",
          updatedAt: session.updatedAt,
          ...titleUpdate,
        },
      });

      await this.persistSession(params.sessionId, session);

      const response: PromptResponse = {
        stopReason: abortController.signal.aborted || !ownsPrompt() ? "cancelled" : stopReason,
      };
      if (usage) response.usage = usage;
      if (userMessageId) response.userMessageId = userMessageId;
      return response;
    } catch (err) {
      error(`prompt error: session=${params.sessionId}`, err instanceof Error ? err.message : String(err));
      // A goal round that died on a thrown error must not stay active, or the
      // next ordinary message would restart autonomous work without
      // /goal resume. A superseded round is the successor's to continue and a
      // closing session is not ours to touch; both are covered by the owner
      // check. The error itself is reported below as for any prompt.
      const failedGoal = session.goal?.status === "active" && ownsPrompt() && session.promptPromise === promptPromise
        ? session.goal
        : undefined;
      if (failedGoal) {
        failedGoal.status = "paused";
        failedGoal.pauseReason = abortController.signal.aborted ? "cancelled" : "error";
        session.updatedAt = new Date().toISOString();
        await this.persistSession(params.sessionId, session);
      }
      const goalPausedNote = failedGoal && !abortController.signal.aborted
        ? "\n\nGoal paused — send /goal resume to continue, or /goal clear to drop the goal."
        : "";
      // If the abort happened concurrently with another error, prefer the
      // cancelled stop reason – that's what the spec asks for.
      if (abortController.signal.aborted || !ownsPrompt()) {
        if (this.restoreCompactedHistory(session) === "restored") {
          session.updatedAt = new Date().toISOString();
          await this.persistSession(params.sessionId, session);
        }
        return cancelledResponse();
      }
      // A dropped provider connection must not fail the JSON-RPC prompt.
      // Paseo and other clients turn a thrown error into -32603 and then keep
      // sending later prompts through the same dead HTTP client. End the turn
      // as cancelled, keep the user prompt and any text or tool result already
      // in history, and leave the session idle so the next message opens a
      // new connection.
      //
      // ACP StopReason has no transport-failure value. `refusal` would tell
      // the client to drop this prompt from the next turn. `cancelled` is the
      // incomplete-turn reason already returned for a client cancel; the
      // notice below is what says this one was a dropped connection. The
      // echoed userMessageId, when the client sent one, confirms the prompt
      // was recorded.
      if (isRecoverableTransportError(err) && userMessage) {
        // Compaction replaces the live user message with a new object before
        // the provider call. Roll the shortened transcript back when this
        // turn produced no assistant or tool output. The prompt stays.
        this.restoreCompactedHistory(session);
        const keptWork = turnHasProviderOutput(session.messages);
        if (!keptWork) {
          // Durable copy of the live notice, and the assistant turn the next
          // request needs so the kept prompt is not a dangling user message.
          // No tool_calls and no reasoning_content: nothing ran, and a
          // fabricated reasoning block would be replayed as preserved thinking.
          // This note does not identify a retry. A later prompt with the same
          // text is another user turn.
          session.messages.push({ role: "assistant", content: CONNECTION_LOST_NO_REPLY });
        }
        session.updatedAt = new Date().toISOString();
        await this.persistSession(params.sessionId, session);
        // A close or cancel that arrived while the checkpoint was written
        // must not wait on the notice. Delivery below is also abortable.
        if (abortController.signal.aborted || !ownsPrompt()) {
          return cancelledResponse();
        }
        const notice = keptWork ? CONNECTION_LOST_KEEP_WORK : CONNECTION_LOST_NO_REPLY;
        await safeSessionUpdate(promptConnection, {
          sessionId: params.sessionId,
          update: {
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: `\n\n${notice}\n${goalPausedNote}` },
          },
        });
        return cancelledResponse();
      }
      // Surface the error to the user as an agent message so the IDE displays
      // something instead of a silent JSON-RPC error.
      const message = err instanceof Error ? err.message : String(err);
      if (ownsPrompt()) {
        await safeSessionUpdate(promptConnection, {
          sessionId: params.sessionId,
          update: {
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: `\n\n[error] ${message}${goalPausedNote}` },
          },
        });
      }
      if (abortController.signal.aborted || !ownsPrompt()) return cancelledResponse();
      throw err;
    } finally {
      connSignal?.removeEventListener("abort", onConnectionClose);
      for (const cleanup of preprocessed?.cleanups ?? []) {
        try { await cleanup(); } catch { /* best effort */ }
      }
      // A newer queued prompt may own these fields already. Only the owner
      // may clear them, and resolution follows all preprocessing/cleanup.
      if (session.abortController === abortController) session.abortController = null;
      if (session.promptPromise === promptPromise) session.promptPromise = null;
      // Release the pre-compaction list only after this prompt has used it.
      // The next prompt does not run until this one resolves.
      session.messagesBeforeCompaction = undefined;
      resolvePromptPromise();
      // A timed-out fork/restore attaches its durable checkpoint to the prompt
      // drain. Signal the chain first (the checkpoint depends on it), then keep
      // the owning prompt call pending until that checkpoint is durable.
      if (session.drainCheckpointPromise) await session.drainCheckpointPromise;
    }
  }

  async cancel(params: CancelNotification): Promise<void> {
    const session = this.sessions.get(params.sessionId);
    session?.abortController?.abort();
  }

  async closeSession(params: CloseSessionRequest): Promise<void> {
    const transition = this.transitions.get(params.sessionId);
    const initial = this.sessions.get(params.sessionId);
    if (!transition && !initial) return;
    const record = transition ?? this.registerTransition(params.sessionId, initial!.lifecycle);
    if (record.closePromise) return record.closePromise;

    if (record.lifecycle.phase === "open") {
      record.lifecycle.begin("closing");
    } else {
      // This also records a close for an unloaded session: the record exists
      // even while restore has not yet installed its replacement state.
      record.lifecycle.requestClose();
    }
    record.restoreAbortController?.abort();
    initial?.abortController?.abort();
    const closePromise = (async () => {
      const pendingTransition = record.promise;
      if (pendingTransition) {
        try { await pendingTransition; } catch { /* close owns final cleanup */ }
      }

      // Restore may have swapped while this close was waiting. Resolve the
      // current map entry now; never dispose or delete a stale captured state.
      const current = this.sessions.get(params.sessionId);
      if (current) {
        current.closing = true;
        current.abortController?.abort();
        if (current.promptPromise) {
          try { await current.promptPromise; } catch { /* resolves in prompt finally */ }
        }
        await this.persistSession(params.sessionId, current, undefined, true);
        current.closed = true;
        await this.disposeSessionTools(current);
        if (this.sessions.get(params.sessionId) === current) {
          this.sessions.delete(params.sessionId);
        }
        this.sessionTodos.delete(params.sessionId);
      }
      if (this.transitions.get(params.sessionId) === record) {
        this.transitions.delete(params.sessionId);
      }
    })();
    record.closePromise = closePromise;
    // A failed checkpoint retains the closing state and its resources. Clear
    // the completed attempt so another close can retry the durable write.
    const clearClose = () => {
      if (record.closePromise === closePromise) record.closePromise = null;
    };
    void closePromise.then(clearClose, clearClose);
    return closePromise;
  }

  /**
   * Stop admitting work and release all resources owned by this ACP runtime.
   * Concurrent close/signal paths share one promise so disposals and process
   * termination happen once.
   */
  shutdown(_reason: "disconnect" | "sigterm" | "sigint" | "fatal"): Promise<void> {
    void _reason;
    if (this.shutdownPromise) return this.shutdownPromise;
    this.shuttingDown = true;
    this.shutdownPromise = (async () => {
      const sessions = [...this.sessions.entries()];

      // Close the lifecycle gates synchronously before aborting prompts. This
      // makes the in-flight loop retain canonical partial history while its
      // owned connection suppresses all late UI chunks.
      for (const [sessionId, record] of this.transitions) {
        if (record.lifecycle.phase === "open") record.lifecycle.begin("closing");
        else record.lifecycle.requestClose();
        record.restoreAbortController?.abort();
        void sessionId;
      }
      for (const [, session] of sessions) {
        const record = [...this.transitions.values()].find((candidate) => candidate.lifecycle === session.lifecycle);
        if (record && record.lifecycle.phase === "open") record.lifecycle.begin("closing");
        else record?.lifecycle.requestClose();
        record?.restoreAbortController?.abort();
        session.closing = true;
        session.abortController?.abort();
      }

      await this.processSupervisor.terminateAll();
      // One budget for the whole shutdown, not per stage: the CLI gives
      // shutdown five seconds before it force-exits, and the default drain
      // window below stays inside it so a late persistence flush can never be
      // cut off mid-write by process.exit().
      const deadlineAt = Date.now() + this.shutdownDrainTimeoutMs;
      const remainingMs = () => Math.max(0, deadlineAt - Date.now());
      const promptsSettled = await Promise.all(sessions.map(([, session]) =>
        session.promptPromise
          ? settlesWithin(session.promptPromise, remainingMs())
          : Promise.resolve(true),
      ));

      const transitions = [...this.transitions.values()]
        .map((record) => record.promise)
        .filter((promise): promise is Promise<unknown> => promise !== null);
      const closes = [...this.transitions.values()]
        .map((record) => record.closePromise)
        .filter((close): close is Promise<void> => close !== null);
      const setups = [...this.pendingSetups].map((setup) => setup.dispose());
      const auxDrained = await settlesWithin(
        Promise.allSettled([...transitions, ...closes, ...setups]),
        remainingMs(),
      );

      const resourceDisposals: Promise<void>[] = [];
      const persistenceWrites: Promise<void>[] = [];
      const persistenceErrors: unknown[] = [];
      for (let index = 0; index < sessions.length; index += 1) {
        const [sessionId, session] = sessions[index]!;
        session.closed = true;
        // A prompt that missed the drain deadline may still hold an unmatched
        // assistant tool call. Leave the last valid on-disk checkpoint intact.
        if (promptsSettled[index] === true) {
          // Observe failure immediately while the independent resource cleanup
          // proceeds; a durable-write rejection must not abandon cleanup.
          persistenceWrites.push(this.persistSession(sessionId, session, undefined, true).catch((error) => {
            persistenceErrors.push(error);
          }));
        }
        resourceDisposals.push(this.disposeSessionTools(session));
        if (this.sessions.get(sessionId) === session) this.sessions.delete(sessionId);
        this.sessionTodos.delete(sessionId);
      }
      this.transitions.clear();
      if (this._visionClient) resourceDisposals.push(this._visionClient.dispose());
      const resourceCleanupErrors: unknown[] = [];
      const resourcesDrained = await settlesWithin(
        Promise.allSettled(resourceDisposals).then((results) => {
          for (const result of results) {
            if (result.status === "rejected") resourceCleanupErrors.push(result.reason);
          }
        }),
        remainingMs(),
      );

      let persistenceDrained: boolean;
      let shutdownError: unknown;
      try {
        if (this.processSupervisor.hasActiveProcesses()) {
          await this.processSupervisor.forceTerminateAll();
        }
        if (this.processSupervisor.hasActiveProcesses()) {
          throw new Error("Agent shutdown left active command processes");
        }
        if (!resourcesDrained) {
          throw new Error("Agent shutdown timed out waiting for resource cleanup");
        }
        if (resourceCleanupErrors.length === 1) throw resourceCleanupErrors[0];
        if (resourceCleanupErrors.length > 1) throw new AggregateError(resourceCleanupErrors, "Agent shutdown resource cleanup failed");
        if (!auxDrained || promptsSettled.some((settled) => !settled)) {
          throw new Error("Agent shutdown timed out waiting for prompt cleanup");
        }
      } catch (error) {
        shutdownError = error;
      } finally {
        // Queued checkpoints must reach disk on every exit path, not only the
        // clean one: an earlier throw skips straight here, the bounded drain
        // below still waits for the writes, and the original error rethrows.
        persistenceDrained = await settlesWithin(
          Promise.all([...persistenceWrites, (this.sessionStore?.flush() ?? Promise.resolve()).catch((error) => {
            // flush() reports each retained save failure inside its AggregateError,
            // and the direct save catch above already recorded that same error
            // object; only add elements shutdown has not seen yet.
            const reported = error instanceof AggregateError ? error.errors : [error];
            for (const item of reported) {
              if (!persistenceErrors.includes(item)) persistenceErrors.push(item);
            }
          })]),
          remainingMs(),
        );
        if (!persistenceDrained) {
          process.stderr.write(
            "[glm-acp-agent] warning: shutdown returned before queued session checkpoints were durable\n"
          );
        }
      }
      if (!persistenceDrained) {
        persistenceErrors.push(new Error("Agent shutdown timed out waiting for session persistence"));
      }
      const failures = [...new Set([...(shutdownError ? [shutdownError] : []), ...persistenceErrors])];
      if (failures.length === 1) throw failures[0];
      if (failures.length > 1) throw new AggregateError(failures, "Agent shutdown cleanup and session persistence failed");
    })();
    return this.shutdownPromise;
  }

  /** Used by the CLI deadline path before reporting a nonzero exit. */
  async forceShutdown(): Promise<void> {
    await this.processSupervisor.forceTerminateAll();
    if (this.processSupervisor.hasActiveProcesses()) {
      throw new Error("Agent shutdown left active command processes");
    }
  }

  async listSessions(params: ListSessionsRequest): Promise<ListSessionsResponse> {
    // Merge in-memory sessions with anything previously persisted to disk. The
    // store is the source of truth for closed/restarted sessions; in-memory
    // state takes precedence when both exist (it has the freshest title /
    // updatedAt before persistence has fired).
    //
    // We use the metadata-only store API so we don't load every conversation's
    // full message history just to render a session picker.
    const merged = new Map<
      string,
      { cwd: string; title: string | null; updatedAt: string }
    >();

    if (this.sessionStore) {
      for (const meta of await this.sessionStore.listMetadataAsync()) {
        merged.set(meta.sessionId, {
          cwd: meta.cwd,
          title: meta.title,
          updatedAt: meta.updatedAt,
        });
      }
    }
    for (const [sessionId, s] of this.sessions) {
      merged.set(sessionId, {
        cwd: s.cwd,
        title: s.title,
        updatedAt: s.updatedAt,
      });
    }

    const all = Array.from(merged.entries());
    const filtered = params.cwd
      ? all.filter(([, s]) => s.cwd === params.cwd)
      : all;
    // Newest-first so clients can render the picker without re-sorting.
    filtered.sort(([, a], [, b]) =>
      a.updatedAt < b.updatedAt ? 1 : a.updatedAt > b.updatedAt ? -1 : 0
    );

    return {
      sessions: filtered.map(([sessionId, s]) => ({
        sessionId,
        cwd: s.cwd,
        title: s.title ?? undefined,
        updatedAt: s.updatedAt,
      })),
    };
  }

  // ---------------------------------------------------------------------------
  // Session load / fork / resume
  // ---------------------------------------------------------------------------

  async loadSession(params: LoadSessionRequest): Promise<LoadSessionResponse> {
    return this.restoreSession(params, true);
  }

  async unstable_forkSession(
    params: ForkSessionRequest
  ): Promise<ForkSessionResponse> {
    if (this.shuttingDown) throw new Error("Agent is shutting down");
    const source = this.sessions.get(params.sessionId);
    const record = this.transitions.get(params.sessionId)
      ?? this.registerTransition(params.sessionId, source?.lifecycle ?? new SessionLifecycle());
    const lifecycle = record.lifecycle;
    const lease = lifecycle.begin("snapshotting");
    record.original = source ?? null;
    // Install the prompt's checkpoint owner before any abort can complete its
    // cleanup, including an abort performed synchronously by a caller.
    const promptDrain = source
      ? this.drainPrompt(params.sessionId, source, lifecycle, lease, record)
      : Promise.resolve(true);
    // Abort before a queued prompt continuation can start new work under
    // the snapshotting generation, with its checkpoint owner installed.
    source?.abortController?.abort();
    const forkAbortController = new AbortController();
    record.restoreAbortController = forkAbortController;
    let deferLeaseRelease = false;
    const transition = Promise.resolve().then(async (): Promise<ForkSessionResponse> => {
      let provisional: SessionMcpTools | null = null;
      let provisionalDisposal: Promise<void> | null = null;
      const disposeProvisional = (tools: SessionMcpTools): Promise<void> => {
        if (!provisionalDisposal) provisionalDisposal = tools.dispose();
        return provisionalDisposal;
      };
      try {
        if (source) {
          const drained = await promptDrain;
          if (!drained) {
            deferLeaseRelease = true;
            throw new Error(`Session fork timed out waiting for prompt cleanup: ${lease.generation}`);
          }
        }
        if (!lifecycle.owns(lease) || lifecycle.closeRequested || this.sessions.get(params.sessionId) !== source) {
          throw new Error(`Session fork cancelled: ${params.sessionId}`);
        }
        const persisted = source
          ? this.snapshot(params.sessionId, source)
          : await this.requirePersisted(params.sessionId);
        assertSettledToolHistory(persisted.messages);
        // A draining prompt deliberately suppresses its normal final save:
        // the fork owns its lifecycle while it settles. Checkpoint the exact
        // settled parent snapshot before any child setup, so a restart cannot
        // recover the older (and possibly unmatched) tool-call history.
        if (source) await this.persistSession(params.sessionId, source, persisted, true);
        const setup = this.connectMcpServers(params.mcpServers ?? [], forkAbortController.signal);
        void setup.then(
          (tools) => {
            if (forkAbortController.signal.aborted) {
              void disposeProvisional(tools).catch(() => undefined);
            }
          },
          () => undefined
        );
        provisional = await waitForAbort(
          setup,
          forkAbortController.signal,
          `Session fork cancelled: ${params.sessionId}`
        );
        if (!lifecycle.owns(lease) || lifecycle.closeRequested || this.sessions.get(params.sessionId) !== source) {
          throw new Error(`Session fork cancelled: ${params.sessionId}`);
        }
        const agentsMd = await loadProjectContext(params.cwd, forkAbortController.signal);
        if (this.shuttingDown) throw new Error("Agent is shutting down");
        if (!lifecycle.owns(lease) || lifecycle.closeRequested || this.sessions.get(params.sessionId) !== source) {
          throw new Error(`Session fork cancelled: ${params.sessionId}`);
        }
        const response = await this.createFork(params, persisted, provisional, agentsMd, forkAbortController.signal);
        provisional = null;
        return response;
      } catch (primaryError) {
        try {
          if (provisional) await disposeProvisional(provisional);
        } catch (disposalError) {
          const message = primaryError instanceof Error ? primaryError.message : String(primaryError);
          throw new AggregateError([primaryError, disposalError],
            `Session fork failed and provisional MCP disposal failed: ${message}`,
            { cause: disposalError });
        }
        throw primaryError;
      } finally {
        if (!deferLeaseRelease) lease.release();
      }
    });
    record.promise = transition;
    try {
      return await transition;
    } finally {
      if (record.promise === transition) record.promise = null;
      if (!deferLeaseRelease && record.original === (source ?? null)) record.original = null;
      if (record.restoreAbortController === forkAbortController) {
        record.restoreAbortController = null;
      }
    }
  }

  private async createFork(
    params: ForkSessionRequest,
    persisted: PersistedSession,
    mcpTools: SessionMcpTools,
    agentsMd: string | undefined,
    signal: AbortSignal,
  ): Promise<ForkSessionResponse> {
    const toolDefinitions = this.availableToolDefinitions(mcpTools);

    const newSessionId = randomUUID();
    const forkedTitle =
      persisted.title === null ? null : `${persisted.title} (fork)`;
    const forkedMessages = rebuildRestoredMessages(
      structuredClone(persisted.messages),
      params.cwd,
      toolDefinitions,
      agentsMd,
    );
    const forkLifecycle = new SessionLifecycle();
    const forked: SessionState = {
      cwd: params.cwd,
      // Deep-clone messages so the fork doesn't share state with the parent.
      messages: forkedMessages,
      abortController: null,
      promptPromise: null,
      closing: false,
      closed: false,
      disposePromise: null,
      title: forkedTitle,
      updatedAt: new Date().toISOString(),
      model: persisted.model,
      toolDefinitions,
      mcpTools,
      mode: persisted.mode,
      thoughtLevel: resolveThoughtLevel(persisted.model, persisted.thoughtLevel ?? "max"),
      commands: discoverSlashCommands(params.cwd),
      goal: restoreGoal(persisted.goal, new Date().toISOString()),
      todos: persisted.todos ?? [],
      cost: new SessionCost(this.reportCost),
      // Re-key onto the cloned messages: the parent's map is keyed by the
      // originals, which the fork no longer holds.
      displayText: deserializeRestoredDisplayText(
        persisted.messages,
        forkedMessages,
        persisted.displayText
      ),
      lifecycle: forkLifecycle,
    };
    // Keep the child provisional until its checkpoint succeeds; the caller
    // still owns and disposes its MCP resources if saving fails or close wins.
    await this.saveSnapshot(this.snapshot(newSessionId, forked), true);
    if (this.shuttingDown || signal.aborted) {
      const cancellation = new Error(`Session fork cancelled: ${params.sessionId}`);
      try {
        await this.sessionStore?.remove(newSessionId);
      } catch (rollbackError) {
        throw new AggregateError([cancellation, rollbackError],
          `Session fork cancelled; provisional child rollback failed: ${newSessionId}`,
          { cause: rollbackError });
      }
      throw cancellation;
    }
    this.sessions.set(newSessionId, forked);
    this.transitions.set(newSessionId, {
      lifecycle: forkLifecycle,
      promise: null,
      closePromise: null,
      original: null,
      restoreAbortController: null,
    });

    // Notify on the *created* session id — the parent thread's command list is
    // unchanged and a notify there would repaint the wrong menu.
    this.scheduleAvailableCommands(newSessionId);

    return {
      sessionId: newSessionId,
      models: this.modelsState(forked.model),
      modes: this.modesState(forked.mode),
      configOptions: this.configOptionsState(
        forked.model,
        forked.thoughtLevel,
        forked.mode
      ),
    };
  }

  async resumeSession(
    params: ResumeSessionRequest
  ): Promise<ResumeSessionResponse> {
    return this.restoreSession(params, false);
  }

  private async restoreSession(
    params: { sessionId: string; cwd: string; mcpServers?: LoadSessionRequest["mcpServers"] },
    replay: boolean
  ): Promise<LoadSessionResponse> {
    if (this.shuttingDown) throw new Error("Agent is shutting down");
    const original = this.sessions.get(params.sessionId);
    const record = this.transitions.get(params.sessionId)
      ?? this.registerTransition(params.sessionId, original?.lifecycle ?? new SessionLifecycle());
    const lifecycle = record.lifecycle;
    const lease = lifecycle.begin("restoring");
    record.original = original ?? null;
    const promptDrain = original
      ? this.drainPrompt(params.sessionId, original, lifecycle, lease, record)
      : Promise.resolve(true);
    // Reserve the durable drain before synchronous source cancellation;
    // already-active operations still settle through that checkpoint owner.
    original?.abortController?.abort();
    const restoreAbortController = new AbortController();
    record.restoreAbortController = restoreAbortController;
    let deferLeaseRelease = false;

    const transition = Promise.resolve().then(async (): Promise<LoadSessionResponse> => {
      let provisional: SessionMcpTools | null = null;
      let provisionalDisposal: Promise<void> | null = null;
      let swapped = false;
      const disposeProvisional = (tools: SessionMcpTools): Promise<void> => {
        if (!provisionalDisposal) provisionalDisposal = tools.dispose();
        return provisionalDisposal;
      };
      try {
        let persisted: PersistedSession;
        if (original) {
          const drained = await promptDrain;
          if (!drained) {
            deferLeaseRelease = true;
            throw new Error(`Session restore timed out waiting for prompt cleanup: ${lease.generation}`);
          }
          this.assertRestoreOwner(lifecycle, lease);
          // This must be taken only after the reserved prompt chain settles:
          // disk can be older than a just-finished live turn.
          persisted = this.snapshot(params.sessionId, original);
        } else {
          persisted = await this.requirePersisted(params.sessionId);
        }

        this.assertRestoreOwner(lifecycle, lease);
        const setup = this.connectMcpServers(params.mcpServers ?? [], restoreAbortController.signal);
        void setup.then(
          (tools) => {
            if (restoreAbortController.signal.aborted) {
              void disposeProvisional(tools).catch(() => undefined);
            }
          },
          () => undefined
        );
        provisional = await waitForAbort(
          setup,
          restoreAbortController.signal,
          `Session restore cancelled: ${params.sessionId}`
        );
        if (this.shuttingDown) throw new Error("Agent is shutting down");
        if (!lifecycle.owns(lease) || lifecycle.closeRequested) {
          throw new Error(`Session restore cancelled: ${params.sessionId}`);
        }

        const toolDefinitions = this.availableToolDefinitions(provisional);
        const agentsMd = await loadProjectContext(params.cwd, restoreAbortController.signal);
        this.assertRestoreOwner(lifecycle, lease);
        // Configuration updates remain responsive while MCP setup is in
        // flight. Prompts are gated, so this second live projection keeps
        // those latest settings without reopening the history race.
        const restoreSource = original ? this.snapshot(params.sessionId, original) : persisted;
        const restoredMessages = rebuildRestoredMessages(
          restoreSource.messages,
          params.cwd,
          toolDefinitions,
          agentsMd,
        );
        const restored: SessionState = {
          cwd: params.cwd,
          messages: restoredMessages,
          abortController: null,
          promptPromise: null,
          closing: false,
          closed: false,
          disposePromise: null,
          title: restoreSource.title,
          updatedAt: restoreSource.updatedAt,
          model: restoreSource.model,
          toolDefinitions,
          mcpTools: provisional,
          mode: restoreSource.mode,
          thoughtLevel: resolveThoughtLevel(restoreSource.model, restoreSource.thoughtLevel ?? "max"),
          commands: discoverSlashCommands(params.cwd),
          goal: restoreGoal(restoreSource.goal, new Date().toISOString()),
          todos: restoreSource.todos ?? [],
          // The client keeps the session id, so the running total carries over.
          cost: original?.cost ?? new SessionCost(this.reportCost),
          displayText: deserializeRestoredDisplayText(
            restoreSource.messages,
            restoredMessages,
            restoreSource.displayText
          ),
          lifecycle,
        };

        // Replaying a load is part of preparing the replacement. If the
        // client rejects a replay notification, leave the live original in
        // place and dispose the provisional resources below.
        if (replay) {
          await this.replayMessages(
            params.sessionId,
            restoredMessages,
            restored.displayText,
            restoreAbortController.signal,
          );
          // The checklist is session state, not a message: replay it after
          // the transcript so a reloaded thread renders its task list again
          // without waiting for the model's next todowrite. A resume keeps
          // the client's own thread state, so it is not re-sent there.
          if (restored.todos.length > 0) {
            await waitForAbort(
              this.connection.sessionUpdate({
                sessionId: params.sessionId,
                update: {
                  sessionUpdate: "plan",
                  entries: planEntriesFor(restored.todos),
                },
              }),
              restoreAbortController.signal,
              `Session replay cancelled: ${params.sessionId}`
            );
          }
        }
        if (this.shuttingDown) throw new Error("Agent is shutting down");
        if (lifecycle.closeRequested) {
          throw new Error(`Session restore cancelled: ${params.sessionId}`);
        }
        const mergeConfiguration = () => {
          if (!original || this.sessions.get(params.sessionId) !== original) return;
          // Configuration setters stay responsive while a load replays, and
          // they mutate the still-installed original. Carry those latest
          // values into the replacement instead of installing the values
          // captured before replay started.
          restored.model = original.model;
          restored.mode = original.mode;
          restored.thoughtLevel = original.thoughtLevel;
          restored.updatedAt = original.updatedAt;
        };
        // Save before transferring resource ownership. A configuration update
        // during the write may queue a newer original snapshot, so checkpoint
        // that merged configuration again before installing the replacement.
        // Equal values/timestamps do not imply that no snapshot was queued.
        let originalSaveRevision: number;
        do {
          mergeConfiguration();
          originalSaveRevision = original ? this.sessionSaveRevisions.get(original) ?? 0 : 0;
          await this.saveSnapshot(this.snapshot(params.sessionId, restored), true);
          if (this.shuttingDown) throw new Error("Agent is shutting down");
          this.assertRestoreOwner(lifecycle, lease);
        } while (original && (
          (this.sessionSaveRevisions.get(original) ?? 0) !== originalSaveRevision ||
          restored.model !== original.model || restored.mode !== original.mode ||
          restored.thoughtLevel !== original.thoughtLevel || restored.updatedAt !== original.updatedAt
        ));
        this.sessions.set(params.sessionId, restored);
        this.sessionTodos.delete(params.sessionId);
        swapped = true;
        // Ownership transfers only after the replacement is installed. The
        // old resources are released afterwards, so setup and replay failures
        // still retain a valid original session.
        if (original) await this.disposeSessionTools(original);
        if (this.shuttingDown) throw new Error("Agent is shutting down");
        if (lifecycle.closeRequested) {
          throw new Error(`Session restore cancelled: ${params.sessionId}`);
        }
        this.scheduleAvailableCommands(params.sessionId);
        return {
          models: this.modelsState(restored.model),
          modes: this.modesState(restored.mode),
          configOptions: this.configOptionsState(restored.model, restored.thoughtLevel, restored.mode),
        };
      } catch (err) {
        let primaryError = err;
        if (!swapped && original && !deferLeaseRelease) {
          try {
            await this.persistOriginalIfOwned(params.sessionId, original, lifecycle, lease, record);
          } catch (checkpointError) {
            primaryError = new AggregateError([err, checkpointError], "Session restore failed and original checkpoint failed", { cause: checkpointError });
          }
        }
        try {
          if (!swapped && provisional) await disposeProvisional(provisional);
        } catch (disposalError) {
          const message = primaryError instanceof Error ? primaryError.message : String(primaryError);
          throw new AggregateError([primaryError, disposalError],
            `Session restore failed and provisional MCP disposal failed: ${message}`,
            { cause: disposalError });
        }
        throw primaryError;
      } finally {
        if (!deferLeaseRelease) lease.release();
      }
    });
    record.promise = transition;
    try {
      return await transition;
    } finally {
      if (record.promise === transition) record.promise = null;
      if (!deferLeaseRelease && record.original === original) record.original = null;
      if (record.restoreAbortController === restoreAbortController) {
        record.restoreAbortController = null;
      }
      if (
        this.transitions.get(params.sessionId) === record &&
        !record.closePromise &&
        !record.promise &&
        !this.sessions.has(params.sessionId)
      ) {
        this.transitions.delete(params.sessionId);
      }
    }
  }

  private async drainPrompt(
    sessionId: string,
    session: SessionState,
    lifecycle: SessionLifecycle,
    lease: TransitionLease,
    record: SessionTransition
  ): Promise<boolean> {
    const pending = session.promptPromise;
    if (!pending) return true;
    let decide!: (timedOut: boolean) => void;
    const decision = new Promise<boolean>(resolve => { decide = resolve; });
    // The internal latch resolves before prompt finally awaits this promise.
    // Decide who owns persistence only after the drain race, while installing
    // the promise synchronously so prompt cleanup cannot miss its error owner.
    const checkpoint = pending.then(async () => {
      try {
        if (await decision) {
          try {
            await this.persistOriginalIfOwned(sessionId, session, lifecycle, lease, record);
          } finally {
            if (!lifecycle.closeRequested) lease.release();
            if (record.original === session) record.original = null;
          }
        }
      } finally {
        if (session.drainCheckpointPromise === checkpoint) session.drainCheckpointPromise = null;
      }
    });
    session.drainCheckpointPromise = checkpoint;
    let timer: NodeJS.Timeout | undefined;
    const timeout = new Promise<"timeout">((resolve) => {
      if (this.sessionDrainTimeoutMs <= 0) queueMicrotask(() => resolve("timeout"));
      else timer = setTimeout(() => resolve("timeout"), this.sessionDrainTimeoutMs);
    });
    const outcome = await Promise.race([
      pending.then(() => "drained" as const),
      timeout,
    ]);
    if (timer) clearTimeout(timer);
    decide(outcome === "timeout");
    return outcome === "drained";
  }

  private async persistOriginalIfOwned(
    sessionId: string,
    session: SessionState,
    lifecycle: SessionLifecycle,
    lease: TransitionLease,
    record: SessionTransition,
  ): Promise<void> {
    if (!lifecycle.owns(lease)) return;
    if (record.original !== session) return;
    if (this.sessions.get(sessionId) !== session) return;
    await this.persistSession(sessionId, session, undefined, true);
  }

  private registerTransition(sessionId: string, lifecycle: SessionLifecycle): SessionTransition {
    const record: SessionTransition = {
      lifecycle,
      promise: null,
      closePromise: null,
      original: null,
      restoreAbortController: null,
    };
    this.transitions.set(sessionId, record);
    return record;
  }

  private assertRestoreOwner(lifecycle: SessionLifecycle, lease: TransitionLease): void {
    if (!lifecycle.owns(lease) || lifecycle.closeRequested) {
      throw new Error("Session restore cancelled");
    }
  }

  // ---------------------------------------------------------------------------
  // Persistence helpers
  // ---------------------------------------------------------------------------

  /**
   * A cancelled or dropped prompt can leave the shortened transcript in
   * memory. Put the pre-compaction messages back before any save when the
   * turn produced no assistant or tool output. The user prompt stays, which
   * is also what a cancel does when compaction did not run. Output that
   * already arrived was generated against the compacted transcript, so that
   * shortened list is the one that stays.
   */
  private restoreCompactedHistory(session: SessionState): "restored" | "kept" | "none" {
    const prior = session.messagesBeforeCompaction;
    if (!prior) return "none";
    if (turnHasProviderOutput(session.messages)) return "kept";
    session.messages = prior.slice();
    return "restored";
  }

  private ownsSession(sessionId: string, session: SessionState, generation: number): boolean {
    return this.sessions.get(sessionId) === session
      && !session.closing
      && !session.closed
      && session.lifecycle.phase === "open"
      && session.lifecycle.generation === generation;
  }

  private isDrainingOriginal(sessionId: string, session: SessionState): boolean {
    const record = this.transitions.get(sessionId);
    if (record?.original === session &&
        (record.lifecycle.phase === "restoring" || record.lifecycle.phase === "snapshotting")) return true;
    // A normal close aborts the prompt and waits for it before persisting. The
    // closing generation must still finish its canonical history (without UI
    // notifications), otherwise already-received text or an in-flight tool
    // result disappears from the final checkpoint.
    return this.sessions.get(sessionId) === session
      && record?.lifecycle === session.lifecycle
      && record.lifecycle.phase === "closing"
      && !session.closed;
  }

  private ownedPromptConnection(ownsPrompt: () => boolean, signal: AbortSignal): AgentSideConnection {
    const connection = this.connection;
    return new Proxy(connection, {
      get(target, property, receiver) {
        if (property === "sessionUpdate") {
          return async (params: Parameters<AgentSideConnection["sessionUpdate"]>[0]) => {
            const update = params.update;
            // These notifications follow an already-known outcome. Losing
            // their delivery on cancellation must not turn a completed
            // side effect into an execution error in canonical history.
            const terminal = update.sessionUpdate === "session_info_update" ||
              ((update.sessionUpdate === "tool_call" || update.sessionUpdate === "tool_call_update") &&
                (update.status === "completed" || update.status === "failed"));
            if (!ownsPrompt() || (signal.aborted && !terminal)) {
              if (!terminal) throw new Error("Prompt notification cancelled");
              return;
            }
            try {
              // A cancelled prompt that still owns the session can settle its
              // cards. The aborted wait detaches delivery without changing
              // an already-known result or delaying prompt cancellation.
              await waitForAbort(connection.sessionUpdate(params), signal, "Prompt notification cancelled");
              // Delivery can win the race just before cancellation, with the
              // await continuation still queued. Check the owner again before
              // allowing another chunk or operation to start.
              if (!terminal && (!ownsPrompt() || signal.aborted)) {
                throw new Error("Prompt notification cancelled");
              }
            } catch (err) {
              if (!signal.aborted || !terminal) throw err;
            }
          };
        }
        const value = Reflect.get(target, property, receiver);
        return typeof value === "function" ? value.bind(target) : value;
      },
    });
  }

  private assertConfigurable(sessionId: string, session: SessionState): void {
    // Fail fast like newSession does: a config setter admitted while shutdown
    // is draining would race the final persistence flush.
    if (this.shuttingDown) throw new Error(`Agent is shutting down: ${sessionId}`);
    if (session.closing || session.closed || session.lifecycle.closeRequested) {
      throw new Error(`Session is closing: ${sessionId}`);
    }
  }

  /** Track MCP setup until it installs into a session or shutdown disposes it. */
  private connectMcpForSession(
    servers: Parameters<typeof connectSessionMcpServers>[0]
  ): PendingMcpSetup {
    let disposePromise: Promise<void> | null = null;
    const source = Promise.resolve().then(() => this.mcpConnector(servers));
    const setup: PendingMcpSetup = {
      tools: source.then(async (mcpTools) => {
        if (this.shuttingDown) {
          await setup.dispose();
          throw new Error("Agent is shutting down");
        }
        return mcpTools;
      }),
      release: () => this.pendingSetups.delete(setup),
      dispose: () => {
        if (!disposePromise) {
          disposePromise = source.then(
            (mcpTools) => mcpTools.dispose(),
            () => undefined,
          ).finally(() => setup.release());
        }
        return disposePromise;
      },
    };
    this.pendingSetups.add(setup);
    void source.catch(() => setup.release());
    return setup;
  }

  private disposeSessionTools(session: SessionState): Promise<void> {
    if (!session.disposePromise) {
      session.disposePromise = session.mcpTools?.dispose() ?? Promise.resolve();
    }
    return session.disposePromise;
  }

  private snapshot(sessionId: string, session: SessionState): PersistedSession {
    const displayText = serializeDisplayText(session.messages, session.displayText);
    return {
      sessionId,
      cwd: session.cwd,
      messages: session.messages,
      title: session.title,
      updatedAt: session.updatedAt,
      model: session.model,
      mode: session.mode,
      thoughtLevel: session.thoughtLevel,
      // Absent for the common case where nothing diverges, so an ordinary
      // session gains no on-disk weight.
      ...(displayText ? { displayText } : {}),
      ...(session.goal ? { goal: session.goal } : {}),
      ...(session.todos.length > 0 ? { todos: session.todos } : {}),
    };
  }

  private async persistSession(
    sessionId: string,
    session: SessionState,
    persisted = this.snapshot(sessionId, session),
    required = false,
  ): Promise<void> {
    if (this.sessions.get(sessionId) !== session) return;
    this.sessionSaveRevisions.set(session, (this.sessionSaveRevisions.get(session) ?? 0) + 1);
    await this.saveSnapshot(persisted, required);
  }

  /** Optional UI/config saves warn; transition and side-effect checkpoints reject. */
  private async saveSnapshot(persisted: PersistedSession, required: boolean): Promise<void> {
    if (!this.sessionStore) return;
    try {
      await this.sessionStore.save(persisted);
    } catch (err) {
      if (required) throw err;
      const msg = err instanceof Error ? err.message : String(err);
      process.stderr.write(
        `[glm-acp-agent] warning: failed to persist session ${persisted.sessionId}: ${msg}\n`
      );
    }
  }

  private async requirePersisted(sessionId: string): Promise<PersistedSession> {
    if (!this.sessionStore) {
      throw new Error("Session persistence is disabled");
    }
    const persisted = await this.sessionStore.loadAsync(sessionId);
    if (!persisted) {
      throw new Error(`Session not found: ${sessionId}`);
    }
    return persisted;
  }

  private async replayMessages(
    sessionId: string,
    messages: GlmMessage[],
    displayText: SessionState["displayText"],
    signal?: AbortSignal,
  ): Promise<void> {
    const replayUpdate = (update: Parameters<AgentSideConnection["sessionUpdate"]>[0]) =>
      signal
        ? waitForAbort(this.connection.sessionUpdate(update), signal, `Session replay cancelled: ${sessionId}`)
        : this.connection.sessionUpdate(update);
    for (const msg of messages) {
      if (msg.role === "user") {
        const text = displayText.get(msg) ?? stringifyUserMessage(msg.content);
        if (text.length === 0) continue;
        await replayUpdate({
          sessionId,
          update: {
            sessionUpdate: "user_message_chunk",
            content: { type: "text", text },
          },
        });
      } else if (msg.role === "assistant") {
        const content = msg.content;
        const text =
          typeof content === "string"
            ? content
            : Array.isArray(content)
              ? content
                  .filter(
                    (p): p is { type: "text"; text: string } =>
                      typeof p === "object" &&
                      p !== null &&
                      (p as { type?: unknown }).type === "text" &&
                      typeof (p as { text?: unknown }).text === "string"
                  )
                  .map((p) => p.text)
                  .join("")
              : "";
        if (text.length === 0) continue;
        await replayUpdate({
          sessionId,
          update: {
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text },
          },
        });
      }
      // system / tool messages are not replayed — they're internal.
    }
  }

  // ---------------------------------------------------------------------------
  // Goal (/goal)
  // ---------------------------------------------------------------------------

  /**
   * Apply a `/goal` command's control side and report what to do: a `reply`
   * is shown to the user with no model call (`mutated` says whether session
   * state changed and must be persisted), while an `arm` sets or resumes the
   * goal and has to reach the model. Nothing here calls the model or touches
   * model history.
   */
  private applyGoalCommand(
    session: SessionState,
    command: GoalCommand
  ): { reply: string; mutated: boolean } | { arm: Extract<GoalCommand, { kind: "set" | "resume" }> } {
    const goal = session.goal;
    switch (command.kind) {
      case "status":
        return { reply: formatGoalStatus(goal, session.model, Date.now(), this.goalMaxTurns), mutated: false };
      case "pause":
        if (!goal) return { reply: `No goal set.\n\n${GOAL_USAGE}`, mutated: false };
        if (goal.status === "paused") {
          return {
            reply: `Goal already paused: ${goal.condition}\nSend /goal resume to continue, or /goal clear to drop the goal.`,
            mutated: false,
          };
        }
        if (goal.status !== "active") {
          return { reply: `Goal is ${goal.status}; /goal pause applies to an active goal.`, mutated: false };
        }
        goal.status = "paused";
        goal.pauseReason = "user";
        return { reply: goalPauseNotice(goal), mutated: true };
      case "clear":
        if (!goal) return { reply: "No goal set.", mutated: false };
        session.goal = null;
        return { reply: goalClearedNotice(goal.condition), mutated: true };
      case "resume":
        if (!goal) return { reply: "No goal set. Start one with /goal <condition>.", mutated: false };
        if (goal.status === "achieved") {
          return {
            reply: `Goal already achieved: ${goal.condition}\nSend /goal <condition> to set a new goal.`,
            mutated: false,
          };
        }
        // Options on resume update the existing goal; an unknown model is an
        // error that leaves the goal untouched, exactly as for a new goal.
        if (command.judgeModel !== undefined) {
          const resolved = resolveJudgeModel(command.judgeModel);
          if (!resolved) {
            return {
              reply: `Unknown evaluator model "${command.judgeModel}". Advertised models: ${advertisedJudgeModels()} (extend the list with ACP_GLM_AVAILABLE_MODELS).\n${GOAL_USAGE}`,
              mutated: false,
            };
          }
          return { arm: { ...command, judgeModel: resolved } };
        }
        return { arm: command };
      case "set":
        if (command.judgeModel !== undefined) {
          const resolved = resolveJudgeModel(command.judgeModel);
          if (!resolved) {
            return {
              reply: `Unknown evaluator model "${command.judgeModel}". Advertised models: ${advertisedJudgeModels()} (extend the list with ACP_GLM_AVAILABLE_MODELS).\n${GOAL_USAGE}`,
              mutated: false,
            };
          }
          return { arm: { ...command, judgeModel: resolved } };
        }
        return { arm: command };
      case "invalid":
        return { reply: command.message, mutated: false };
    }
  }

  /**
   * Install a freshly parsed `/goal <condition>` or `/goal resume` and
   * replace the typed block with the directive the model acts on. The caller
   * derives replay text from the original blocks, so the client transcript
   * still shows what the user typed.
   */
  private armGoal(
    blocks: PromptRequest["prompt"],
    session: SessionState,
    command: Extract<GoalCommand, { kind: "set" | "resume" }>
  ): PromptRequest["prompt"] {
    const now = new Date().toISOString();
    const askTool = this.hasAskTool();
    let text: string;
    if (command.kind === "set") {
      // The flag's id was validated in applyGoalCommand; the environment's
      // is validated by envGoalJudgeModel.
      const judgeModel = command.judgeModel ?? envGoalJudgeModel();
      session.goal = createGoal({
        condition: command.condition,
        maxRounds: this.goalMaxRounds,
        judgeModel,
        turnLimit: command.turnLimit,
        now,
      });
      text = renderGoalDirective(command.condition, askTool);
    } else {
      const goal = session.goal;
      if (!goal) return blocks;
      if (command.turnLimit !== undefined) goal.turnLimit = command.turnLimit;
      if (command.judgeModel) goal.judgeModel = command.judgeModel;
      resumeGoalState(goal, now);
      text = renderGoalResume(goal.condition, 0, goal.maxRounds, askTool);
    }
    const index = blocks.findIndex((block) => block.type === "text" && block.text.trim().length > 0);
    const typed = blocks[index];
    if (!typed || typed.type !== "text") return blocks;
    const expanded = [...blocks];
    expanded[index] = { ...typed, text };
    return expanded;
  }

  /** Whether the session's tool list includes `ask_user_question` (a client-form question). */
  private hasAskTool(): boolean {
    return this.availableToolDefinitions().some((tool) => tool.function.name === "ask_user_question");
  }

  /** Slash commands the agent answers itself (no model call); each keeps a running goal going. */
  listLocalCommands(): readonly LocalCommand[] {
    return LOCAL_COMMANDS;
  }

  /**
   * Judge each finished turn against the active goal and start another round
   * while the evaluator says it is not met. Runs inside the `prompt()` call
   * because ACP gives the agent no way to start a turn on its own; the client
   * sees one long turn and `session/cancel` is the escape hatch.
   *
   * Leaves the goal untouched when a newer prompt superseded this one — the
   * successor re-enters the loop with the same goal. A user cancel pauses the
   * goal instead (Kimi Code semantics): a stop button should stop autonomous
   * work, and `/goal resume` restarts it.
   */
  private async runGoalLoop(
    sessionId: string,
    session: SessionState,
    initial: { stopReason: InternalStopReason; usage?: Usage },
    toolCalls: PromptLoopMetrics,
    signal: AbortSignal,
    promptPromise: Promise<void>,
    promptConnection: AgentSideConnection,
    ownsPrompt: () => boolean,
    preservesDrainingHistory: () => boolean
  ): Promise<{ stopReason: InternalStopReason; usage?: Usage }> {
    const goal = session.goal;
    if (!goal || goal.status !== "active") return initial;
    const superseded = (): boolean => session.promptPromise !== promptPromise;
    const maxTurns = turnLimitForLoop(goal.turnLimit, this.goalMaxTurns);
    let usage = initial.usage;
    addGoalTokens(goal, initial.usage);
    let result = initial;

    while (true) {
      const toolCallsThisRound = toolCalls.toolCalls;
      const questionDismissed = toolCalls.questionDismissed;
      toolCalls.toolCalls = 0;
      toolCalls.questionDismissed = false;

      // Every exit carries the usage accumulated across rounds and evaluations,
      // not just the last round's.
      const exited = (): { stopReason: InternalStopReason; usage?: Usage } => ({ stopReason: result.stopReason, usage });
      // A turn that did not end on its own terms pauses the goal. A superseded
      // turn is not a pause: the newer prompt continues the same goal.
      if (result.stopReason !== "end_turn") {
        if (superseded() || !ownsPrompt()) return exited();
        // The user dismissed the agent's question form: say so, rather than
        // reporting a bare "cancelled".
        if (questionDismissed) {
          return this.pauseGoal(sessionId, session, promptConnection, signal, "question_dismissed", undefined, exited());
        }
        if (result.stopReason === "max_turn_requests") {
          return this.pauseGoal(sessionId, session, promptConnection, signal, "turn_limit", formatTurnLimit(maxTurns), exited());
        }
        return this.pauseGoal(
          sessionId, session, promptConnection, signal,
          signal.aborted ? "cancelled" : "error",
          signal.aborted ? undefined : `stop reason ${result.stopReason}`,
          exited()
        );
      }
      if (!ownsPrompt()) return exited();

      let verdict;
      const judgeModel = goal.judgeModel ?? session.model;
      const costBefore = session.cost.reported?.amount;
      try {
        verdict = await evaluateGoal(this.glm, {
          condition: goal.condition,
          rounds: goal.rounds,
          maxRounds: goal.maxRounds,
          messages: session.messages,
          model: judgeModel,
          signal,
          // Each attempt is billed once it reports usage, even if a cancel ends the evaluation.
          onAttemptUsage: (attemptUsage) => session.cost.record(judgeModel, attemptUsage),
        });
      } catch (err) {
        if (superseded() || !ownsPrompt()) return exited();
        // Failed attempts were billed too; count what they reported.
        const spent = err instanceof GoalJudgeUnavailableError ? err.usage : undefined;
        addGoalTokens(goal, spent);
        usage = mergeUsage(usage, spent);
        await this.reportCostUpdate(sessionId, session, promptConnection, costBefore);
        if (superseded() || !ownsPrompt()) return exited();
        return this.pauseGoal(
          sessionId, session, promptConnection, signal,
          signal.aborted ? "cancelled" : "judge_unavailable",
          signal.aborted ? undefined : err instanceof Error ? err.message : String(err),
          exited()
        );
      }
      addGoalTokens(goal, verdict.usage);
      usage = mergeUsage(usage, verdict.usage);
      await this.reportCostUpdate(sessionId, session, promptConnection, costBefore);
      // The evaluation and its cost update both waited, so the prompt may have
      // been cancelled or superseded before its verdict could be applied. A
      // superseded prompt leaves the goal to its successor; a cancelled one pauses.
      if (superseded() || !ownsPrompt()) return exited();
      if (signal.aborted) {
        return this.pauseGoal(sessionId, session, promptConnection, signal, "cancelled", undefined, exited());
      }
      goal.lastVerdict = verdict.verdict;
      goal.lastReason = verdict.reason;
      if (verdict.model) goal.lastJudgeModel = verdict.model;

      // The agent ended its turn on a question: wait for the user instead of
      // feeding back a "not met" continuation. No round is spent, and the
      // user's reply resumes the goal (see prompt()).
      if (verdict.verdict === "needs_input") {
        return this.pauseGoal(sessionId, session, promptConnection, signal, "awaiting_input", verdict.reason, exited());
      }

      if (verdict.verdict === "met" || verdict.verdict === "impossible") {
        goal.status = verdict.verdict === "met" ? "achieved" : "blocked";
        if (verdict.verdict === "met") delete goal.pauseReason;
        else goal.pauseReason = "blocked";
        session.updatedAt = new Date().toISOString();
        await this.persistSession(sessionId, session);
        await this.announce(promptConnection, sessionId,
          verdict.verdict === "met" ? goalAchievedNotice(goal, verdict.reason) : goalBlockedNotice(verdict.reason));
        return { stopReason: result.stopReason, usage };
      }

      // Budget first, and before counting: a continuation that would exceed it
      // does not run, so the counter only ever counts rounds that started
      // (maxRounds 20 runs 20 continuations, maxRounds 1 runs one).
      if (goal.rounds >= goal.maxRounds) {
        return this.pauseGoal(sessionId, session, promptConnection, signal, "budget", undefined, exited());
      }
      goal.rounds += 1;
      goal.noProgressRounds = toolCallsThisRound === 0 ? goal.noProgressRounds + 1 : 0;
      if (goal.noProgressRounds >= GOAL_NO_PROGRESS_ROUNDS) {
        return this.pauseGoal(sessionId, session, promptConnection, signal, "no_progress", undefined, exited());
      }

      // Another round. A plain user-role message keeps the system prompt
      // untouched (prompt-cache friendly) and restates the condition, so
      // compaction dropping the first directive is harmless. The finished
      // round is canonical history now: drop any rollback checkpoint taken
      // before it, so a cancel in a later round cannot restore a transcript
      // that lacks it.
      session.messagesBeforeCompaction = undefined;
      const message: GlmMessage = {
        role: "user",
        content: renderGoalContinuation(goal.condition, goal.rounds, goal.maxRounds, verdict.reason, this.hasAskTool()),
      };
      session.messages.push(message);
      const display = goalContinuationDisplayText(goal.rounds, goal.maxRounds, verdict.reason);
      session.displayText.set(message, display);
      session.updatedAt = new Date().toISOString();
      await this.persistSession(sessionId, session);
      try {
        await promptConnection.sessionUpdate({
          sessionId,
          update: { sessionUpdate: "user_message_chunk", content: { type: "text", text: display } },
        });
      } catch (err) {
        if (!signal.aborted && ownsPrompt()) throw err;
        // Cancelled or superseded while announcing: let the loop top classify.
        result = { stopReason: "cancelled", usage };
        continue;
      }

      result = await this.runPromptLoop(
        sessionId, session, signal, ownsPrompt, preservesDrainingHistory, this.processSupervisor, toolCalls, maxTurns
      );
      addGoalTokens(goal, result.usage);
      usage = mergeUsage(usage, result.usage);
    }
  }

  /**
   * Pause the goal, persist it, and tell the user why. After a cancel the
   * owned connection refuses further updates, so the notice then goes through
   * the raw connection on a best-effort basis.
   */
  private async pauseGoal(
    sessionId: string,
    session: SessionState,
    promptConnection: AgentSideConnection,
    signal: AbortSignal,
    reason: GoalPauseReason,
    detail: string | undefined,
    result: { stopReason: InternalStopReason; usage?: Usage }
  ): Promise<{ stopReason: InternalStopReason; usage?: Usage }> {
    const goal = session.goal;
    if (goal) {
      goal.status = "paused";
      goal.pauseReason = reason;
    }
    session.updatedAt = new Date().toISOString();
    await this.persistSession(sessionId, session);
    const text = goal ? goalPausedNotice(goal, detail) : "Goal paused.";
    await this.announce(signal.aborted ? this.connection : promptConnection, sessionId, text);
    return result;
  }

  /**
   * Report how an evaluator call moved the session cost. The evaluator runs
   * after the last `usage_update` of its round, so that update's `used` and
   * `size` are repeated: the evaluator adds no context. Nothing is sent while
   * cost reporting is off, no update was sent before, or the total did not
   * move. An evaluator that leaves the total incomplete is reported the way
   * the main loop reports it, by leaving `cost` out.
   *
   * Callers re-check cancellation and prompt ownership once it returns: the
   * wait lets either land between an evaluation and its verdict.
   */
  private async reportCostUpdate(
    sessionId: string,
    session: SessionState,
    promptConnection: AgentSideConnection,
    costBefore: number | undefined
  ): Promise<void> {
    const cost = session.cost.reported;
    const last = session.lastUsageUpdate;
    if (!last || cost?.amount === costBefore) return;
    await safeSessionUpdate(promptConnection, {
      sessionId,
      update: { sessionUpdate: "usage_update", ...last, ...(cost ? { cost } : {}) },
    });
  }

  /** Agent message that must not mask the outcome it describes when the transport dropped. */
  private async announce(connection: AgentSideConnection, sessionId: string, text: string): Promise<void> {
    await safeSessionUpdate(connection, {
      sessionId,
      update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: `\n\n${text}\n` } },
    });
  }

  // ---------------------------------------------------------------------------
  // Internal prompt loop
  // ---------------------------------------------------------------------------

  /**
   * Runs the full prompt/tool-calling loop until the model stops or is cancelled.
   *
   * Returns the ACP stop reason and optional token usage reported by the model.
   */
  private async runPromptLoop(
    sessionId: string,
    session: SessionState,
    signal: AbortSignal,
    ownsPrompt: () => boolean,
    preservesDrainingHistory: () => boolean,
    processSupervisor: ProcessSupervisor,
    /** Receives the number of tool calls the model issued across this loop. */
    metrics?: PromptLoopMetrics,
    /** Turn bound for this loop; a goal round may raise or remove the agent default. */
    maxTurns: number = this.maxTurns
  ): Promise<{ stopReason: InternalStopReason; usage?: Usage }> {
    const promptConnection = this.ownedPromptConnection(ownsPrompt, signal);
    const executor = new ToolExecutor(
      promptConnection,
      sessionId,
      this.clientCapabilities,
      signal,
      this.visionClient,
      session.mcpTools,
      session.cwd,
      // Use a thunk so mode changes mid-turn take effect on the next tool call.
      () => this.sessions.get(sessionId)?.mode ?? "default",
      (todos) => {
        if (ownsPrompt()) {
          this.sessionTodos.set(sessionId, todos);
          // Stored on the session so the next persist flush rides it to disk
          // with the tool results, and a later session/load can replay it.
          session.todos = todos;
        }
      },
      undefined,
      processSupervisor
    );

    let totalUsage: Usage | undefined;
    let overflowRetryCount = 0;

    const addUsage = (usage: Usage | undefined): void => {
      if (!usage) return;
      if (!totalUsage) {
        totalUsage = { inputTokens: 0, outputTokens: 0, totalTokens: 0 };
      }
      totalUsage.inputTokens += usage.inputTokens;
      totalUsage.outputTokens += usage.outputTokens;
      totalUsage.totalTokens += usage.totalTokens;
      for (const key of ["cachedReadTokens", "cachedWriteTokens", "thoughtTokens"] as const) {
        const value = usage[key];
        if (typeof value !== "number") continue;
        totalUsage[key] = (totalUsage[key] ?? 0) + value;
      }
    };

    for (let turn = 0; turn < maxTurns; turn++) {
      if (signal.aborted || !ownsPrompt()) return { stopReason: "cancelled", usage: totalUsage };
      const compatibility = checkModelTransition(session.messages, session.model);
      if (!compatibility.ok) throw new Error(compatibility.message);

      this.compactSessionForRequest(session, false);

      debug(`promptLoop: turn=${turn} session=${sessionId} model=${session.model} messages=${session.messages.length}`);

      const toolCalls: Array<{
        id: string;
        name: string;
        arguments: string;
      }> = [];

      let assistantText = "";
      let assistantReasoning = "";
      let lastStopReason: string | undefined;
      let turnUsage: Usage | undefined;
      let usageCommitted = false;
      let cancelledDuringStream = false;
      const requestModel = session.model;
      // Each call owns the context snapshot an evaluation may repeat; an older call's must not outlive it.
      session.lastUsageUpdate = undefined;
      const commitTurnUsage = (): void => {
        if (usageCommitted) return;
        usageCommitted = true;
        addUsage(turnUsage);
        session.cost.record(requestModel, turnUsage);
      };

      let retryTurn = false;
      try {
        // Stream the GLM response. The session's currently-selected model wins;
        // it's mutated by `unstable_setSessionModel` between turns.
        for await (const chunk of this.glm.streamChat(session.messages, signal, {
          model: session.model,
          tools: session.toolDefinitions,
          reasoningEffort: session.thoughtLevel,
        })) {
          if (signal.aborted || !ownsPrompt()) {
            cancelledDuringStream = true;
            break;
          }

          if (chunk.thinking) assistantReasoning += chunk.thinking;
          if (chunk.thinking && this.streamThinking && ownsPrompt()) {
            await promptConnection.sessionUpdate({
              sessionId,
              update: {
                sessionUpdate: "agent_thought_chunk",
                content: { type: "text", text: chunk.thinking },
              },
            });
            if (signal.aborted || !ownsPrompt()) {
              cancelledDuringStream = true;
              break;
            }
          }

          if (chunk.text && ownsPrompt()) {
            assistantText += chunk.text;
            await promptConnection.sessionUpdate({
              sessionId,
              update: {
                sessionUpdate: "agent_message_chunk",
                content: { type: "text", text: chunk.text },
              },
            });
            if (signal.aborted || !ownsPrompt()) {
              cancelledDuringStream = true;
              break;
            }
          }

          if (chunk.toolCall) {
            debug(`promptLoop: toolCall id=${chunk.toolCall.id} name=${chunk.toolCall.name}`);
            toolCalls.push(chunk.toolCall);
          }

          if (chunk.usage) {
            // A streamed response can repeat its final usage snapshot. Keep
            // the last snapshot for this model call and merge it once below.
            turnUsage = chunk.usage;
          }

          if (chunk.done) {
            lastStopReason = chunk.stopReason;
          }
        }
        if (!signal.aborted) {
          lastStopReason = validateStreamCompletion(lastStopReason, toolCalls);
          if (lastStopReason === "length" || lastStopReason === "content_filter") {
            toolCalls.length = 0;
          }
        }
      } catch (err) {
        commitTurnUsage();
        if (signal.aborted) {
          cancelledDuringStream = true;
        }

        const body = (err as { error?: { code?: string | number } })?.error;
        const isOverflow =
          body?.code === ERR_CONTEXT_OVERFLOW ||
          body?.code === String(ERR_CONTEXT_OVERFLOW);

        if (!cancelledDuringStream && isOverflow && overflowRetryCount < 1) {
          debug(`promptLoop: context overflow (1261) detected, performing emergency compaction`);
          const rejectedBytes = this.requestPayloadBytes(session);
          const changed = this.compactSessionForRequest(session, true);
          const retryBytes = this.requestPayloadBytes(session);
          if (!changed || retryBytes >= rejectedBytes) {
            throw new Error("Context overflow could not reduce the request payload; narrow the current request or start a new session.", { cause: err });
          }
          overflowRetryCount++;
          retryTurn = true;
        } else if (!cancelledDuringStream && isOverflow) {
          throw new Error("Context overflow persisted after emergency compaction", { cause: err });
        } else if (!cancelledDuringStream) {
          // Keep text the client has already seen, but never retain an
          // incomplete executable tool batch from an interrupted stream.
          if (assistantText.length > 0) {
            session.messages.push({ role: "assistant", content: assistantText });
          }
          throw err;
        }
      }

      if (retryTurn) {
        turn--; // Re-run the same turn index
        continue;
      }

      commitTurnUsage();
      if (turnUsage && turnUsage.inputTokens > 0 && ownsPrompt() && !signal.aborted) {
        // Context now held for the next request: its prompt plus the reply just generated.
        // Unlike the summed `usage` on the prompt response, this does not re-count history.
        // Skipped without a prompt count (partial usage), which would under-report `used`.
        // Best-effort: a cancel during delivery must not skip recording the streamed reply.
        const used = turnUsage.inputTokens + turnUsage.outputTokens;
        const size = getContextWindow(session.model);
        const cost = session.cost.reported;
        session.lastUsageUpdate = { used, size };
        await safeSessionUpdate(promptConnection, {
          sessionId,
          update: {
            sessionUpdate: "usage_update",
            used,
            size,
            ...(cost ? { cost } : {}),
          },
        });
      }

      // Provider continuity is independent of the client's thought display.
      // Never replay reasoning from a cancelled or truncated response as a
      // completed reasoning chain.
      const reasoning = assistantReasoning.length > 0 && !cancelledDuringStream && !signal.aborted &&
        (lastStopReason === "stop" || lastStopReason === "tool_calls")
        ? { reasoning_content: assistantReasoning } : {};

      const retainDrainedHistory = preservesDrainingHistory();
      if (!ownsPrompt() && !retainDrainedHistory) {
        return { stopReason: "cancelled", usage: totalUsage };
      }

      // Tool-call turns are retained locally until every declared call has a
      // terminal result. This prevents a thrown executor error from leaving an
      // assistant tool batch unmatched in provider or persisted history.
      const assistantToolMessage: GlmMessage | undefined = toolCalls.length > 0
        ? {
          role: "assistant",
          content: assistantText.length > 0 ? assistantText : null,
          ...reasoning,
          tool_calls: toolCalls.map((tc) => ({
            id: tc.id,
            type: "function" as const,
            function: { name: tc.name, arguments: tc.arguments },
          })),
        }
        : undefined;
      if (!assistantToolMessage && (assistantText.length > 0 || reasoning.reasoning_content !== undefined)) {
        session.messages.push({ role: "assistant", content: assistantText || null, ...reasoning });
      }

      // Abort before any call runs: never persist the assistant tool_calls
      // message. Text already delivered stays as a plain assistant message.
      // Reasoning from a cancelled stream is not a completed chain, and
      // dropping every tool call also drops reasoning_content.
      if (cancelledDuringStream || signal.aborted) {
        if (assistantToolMessage && (ownsPrompt() || retainDrainedHistory) && assistantText.length > 0) {
          session.messages.push({ role: "assistant", content: assistantText });
        }
        return { stopReason: "cancelled", usage: totalUsage };
      }

      // No tool calls => model is done.
      if (toolCalls.length === 0) {
        return { stopReason: this.mapStopReason(lastStopReason), usage: totalUsage };
      }
      if (metrics) metrics.toolCalls += toolCalls.length;

      // Execute tool calls in declaration order and feed each result back.
      // A user abort keeps only calls that started, in their original order.
      // The same rule applies while load/resume/close is draining this prompt.
      let cancellationObserved = false;
      // A call that never started means the user pulled the plug on this turn:
      // an abort, or a dismissed question form. Later calls in the same batch
      // must not run either; the partial-batch trim below drops them from
      // history alongside the unstarted call.
      let stoppedByUnstartedCall = false;
      // A question the user declined, or a call the user rejected at the
      // permission prompt, completed normally but moved nothing forward:
      // neither counts as progress for the goal's no-progress check.
      let nonProgressCalls = 0;
      const startedCalls: typeof toolCalls = [];
      const toolResults: GlmMessage[] = [];
      let toolFailure: Error | undefined;
      const keepHistory = (): boolean => ownsPrompt() || preservesDrainingHistory();
      const keepCall = (tc: (typeof toolCalls)[number], content: string): void => {
        startedCalls.push(tc);
        toolResults.push({ role: "tool", tool_call_id: tc.id, content });
      };
      for (const tc of toolCalls) {
        if (toolFailure) {
          keepCall(tc, "Tool call not started because an earlier tool's outcome is unknown.");
          continue;
        }
        if (signal.aborted || !ownsPrompt() || stoppedByUnstartedCall) {
          cancellationObserved = true;
          continue;
        }

        let result: { content: string; outcome: ToolExecutionOutcome };
        try {
          result = await executor.execute(tc.id, tc.name, tc.arguments);
        } catch (cause) {
          if (signal.aborted || !ownsPrompt()) {
            if (keepHistory()) keepCall(tc, INTERRUPTED_TOOL_RESULT);
            cancellationObserved = true;
            continue;
          }
          result = {
            content: "Error: tool execution failed unexpectedly; its outcome may be unknown. Inspect the current state before repeating any side effect.",
            outcome: "completed",
          };
          // An executor can fail after an operation has started (for example,
          // while publishing a client notification). Do not replay it; give
          // the model one terminal result and state that its side effect is
          // uncertain so the provider history remains structurally valid.
          toolFailure = new Error(result.content, { cause });
        }
        debug(`promptLoop: toolResult id=${tc.id} name=${tc.name} outcome=${result.outcome} contentLength=${result.content.length}`);

        if (!keepHistory()) {
          cancellationObserved = true;
          continue;
        }
        // not_started: the executor already published a failed tool card when
        // the client had seen the call. Omit it from history.
        if (result.outcome === "not_started") {
          cancellationObserved = true;
          stoppedByUnstartedCall = true;
          // The form was dismissed (not a turn abort, which sets signal.aborted
          // before returning here): the goal loop pauses on this explicitly.
          if (metrics && tc.name === "ask_user_question" && !signal.aborted) metrics.questionDismissed = true;
          continue;
        }
        const content = result.outcome === "interrupted"
          ? interruptedToolHistory(result.content)
          : result.content;
        keepCall(tc, content);
        if (metrics && ((tc.name === "ask_user_question" && isDeclinedAskResult(content)) || isUserRejectedToolResult(content))) {
          nonProgressCalls += 1;
        }
        if (signal.aborted || !ownsPrompt() || result.outcome === "interrupted") cancellationObserved = true;
      }
      if (metrics) metrics.toolCalls = Math.max(0, metrics.toolCalls - nonProgressCalls);

      if (keepHistory()) {
        if (startedCalls.length === 0) {
          if (assistantText.length > 0) {
            session.messages.push({ role: "assistant", content: assistantText });
          }
        } else if (startedCalls.length === toolCalls.length) {
          session.messages.push(assistantToolMessage!, ...toolResults);
        } else {
          // Trimming tool_calls drops reasoning_content so a partial batch is
          // not replayed as the completed reasoning chain for the calls removed.
          session.messages.push({
            role: "assistant",
            content: assistantText.length > 0 ? assistantText : null,
            tool_calls: startedCalls.map((tc) => ({
              id: tc.id,
              type: "function" as const,
              function: { name: tc.name, arguments: tc.arguments },
            })),
          }, ...toolResults);
        }
        // Complete and uncertain effects must survive a failure of the next
        // provider request. Incomplete text streams keep their prior checkpoint.
        await this.persistSession(sessionId, session, undefined, true);
        if (toolFailure) throw toolFailure;
      }

      if (cancellationObserved || signal.aborted || !ownsPrompt()) {
        return { stopReason: "cancelled", usage: totalUsage };
      }

      // Loop and continue – GLM expects a follow-up completion now that it has
      // tool results.
    }

    // Reached MAX_TURNS without resolution. Tell the user why we stopped —
    // without this, hitting the cap is indistinguishable from a normal end.
    if (signal.aborted || !ownsPrompt()) return { stopReason: "cancelled", usage: totalUsage };
    try {
      await promptConnection.sessionUpdate({
        sessionId,
        update: {
          sessionUpdate: "agent_message_chunk",
          content: {
            type: "text",
            text: `\n[stopped: reached the ${maxTurns}-turn limit — send a message to continue (the last turn's tool results were saved)]`,
          },
        },
      });
    } catch (err) {
      // A cancelled notice follows a settled tool turn. Keep its usage and
      // return through prompt finalization so the completed history is saved.
      if (signal.aborted || !ownsPrompt()) return { stopReason: "cancelled", usage: totalUsage };
      throw err;
    }
    return { stopReason: "max_turn_requests", usage: totalUsage };
  }

  private mapStopReason(stopReason: string | undefined): InternalStopReason {
    switch (stopReason) {
      case "length":
        return "max_tokens";
      case "content_filter":
        return "refusal";
      case "stop":
      case "tool_calls":
      case undefined:
      case null:
      case "":
        return "end_turn";
      default:
        return "end_turn";
    }
  }

  /** Tool schemas we expose for agent-owned local tools plus session MCP tools. */
  private contextBudget(session: SessionState): ContextBudget {
    const contextWindow = getContextWindow(session.model);
    const maxOutputTokens = this.glm.getMaxOutputTokens?.() ?? 32_768;
    // Session catalogs are immutable after assembly; a replacement catalog has a new identity.
    const toolSchemaTokens = this.toolSchemaTokenCache.get(session.toolDefinitions);
    return {
      contextWindow,
      maxOutputTokens,
      toolSchemaTokens,
      safetyTokens: Math.max(4096, Math.floor(contextWindow * 0.05)),
    };
  }

  /**
   * Compact before every provider request. The estimate is a heuristic, so a
   * provider overflow gets one forceful retry with a byte-level progress test.
   */
  private compactSessionForRequest(session: SessionState, force: boolean): boolean {
    const budget = this.contextBudget(session);
    const indispensable = estimateMessagesTokens([
      session.messages[0]!,
      ...(session.messages.filter(message => message.role === "user").slice(-1)),
    ]) + budget.maxOutputTokens + budget.toolSchemaTokens + budget.safetyTokens;
    if (indispensable > budget.contextWindow) {
      throw new Error("Context too large: system context, current user request, tool schemas, output reservation, and safety margin exceed this model's context window. Narrow the request or choose a larger-context model.");
    }
    const result = compactToBudget(session.messages, budget, force);
    if (!result.changed) return false;
    if (session.messagesBeforeCompaction === undefined) {
      session.messagesBeforeCompaction = session.messages;
    }
    let lastUser = -1;
    for (let index = result.messages.length - 1; index >= 0; index--) {
      if (result.messages[index]?.role === "user") { lastUser = index; break; }
    }
    const messages = result.messages.map((message, index) => {
      if (index !== lastUser) return message;
      const replacement = appendCompactionNote(message, result.removedExchanges, result.reducedToolResults);
      // Compaction notes are model-facing metadata. Keep the original
      // user-visible rendering for replay even when the message had no
      // pre-existing display sidecar.
      session.displayText.set(replacement, session.displayText.get(message) ?? stringifyUserMessage(message.content));
      return replacement;
    });
    assertValidHistory(messages);
    session.messages = messages;
    debug(`context budget: heuristic=${result.estimatedTokens} schemas=${budget.toolSchemaTokens} output=${budget.maxOutputTokens} removed=${result.removedExchanges} reducedTools=${result.reducedToolResults}`);
    return true;
  }

  private requestPayloadBytes(session: SessionState): number {
    return Buffer.byteLength(JSON.stringify({
      messages: session.messages,
      tools: session.toolDefinitions,
      max_tokens: this.glm.getMaxOutputTokens?.() ?? 32_768,
    }), "utf8");
  }

  private availableToolDefinitions(mcpTools: SessionMcpTools | null = null): ToolDefinition[] {
    const names = ["read_file", "write_file", "edit_file", "todowrite", "list_files", "run_command", "web_search", "web_reader", "ask_user_question"];
    if (this.visionClientExplicit ? this._visionClient !== null : true) {
      names.push("image_analysis");
    }
    const allowed = new Set(names);
    return [
      ...TOOL_DEFINITIONS.filter((tool) => allowed.has(tool.function.name)),
      ...(mcpTools?.toolDefinitions ?? []),
    ];
  }
}

/**
 * Rebuild the leading system prompt for a session entering a new process or
 * working directory while retaining the conversation messages that follow it.
 * The returned array is always new so a fork can refresh its prompt without
 * changing the source session's message history.
 */
function rebuildRestoredMessages(
  messages: GlmMessage[],
  cwd: string,
  toolDefinitions: ReadonlyArray<ToolDefinition>,
  agentsMd: string | undefined,
): GlmMessage[] {
  const systemPrompt: GlmMessage = {
    role: "system",
    content: buildSystemPrompt({
      cwd,
      tools: toolDefinitions.map((tool) => tool.function.name),
      agentsMd,
    }),
  };
  return messages[0]?.role === "system"
    ? [systemPrompt, ...messages.slice(1)]
    : [systemPrompt, ...messages];
}

/**
 * Render a list of ACP content blocks (after image preprocessing) into the
 * plain-string user message we send to the chat-completions endpoint.
 *
 * `plainText` mirrors `content` and is used by the agent to derive a session
 * title.
 */
function renderPromptBlocks(blocks: ReadonlyArray<PromptRequest["prompt"][number]>): {
  content: string;
  plainText: string;
} {
  const textParts: string[] = [];
  for (const block of blocks) {
    switch (block.type) {
      case "text":
        textParts.push(block.text);
        break;
      case "resource_link":
        textParts.push(`[${block.name}](${block.uri})`);
        break;
      case "resource": {
        const res = block.resource;
        if ("text" in res && typeof res.text === "string") {
          textParts.push(`<resource uri="${res.uri}">\n${res.text}\n</resource>`);
        } else if ("blob" in res) {
          textParts.push(`[binary resource](${res.uri})`);
        }
        break;
      }
      case "image": {
        // Only the display-text pass sees these; the model-facing pass has had
        // its images preprocessed into `<image_analysis>` annotations upstream.
        textParts.push(`[image: ${block.mimeType}]`);
        break;
      }
      case "audio":
        textParts.push("[unsupported audio block]");
        break;
      default:
        textParts.push(`[unknown block type ${(block as { type: string }).type}]`);
    }
  }
  const plainText = textParts.join("\n");
  return { content: plainText, plainText };
}

/**
 * Render a list of ACP content blocks for a native-vision model.
 *
 * A supported image becomes an `image_url` part next to the text. That is the
 * only case that needs multimodal content. A prompt without one is returned as
 * the same plain string that `renderPromptBlocks` gives every other model, so
 * a text-only request keeps its shape when a session moves between a text-only
 * and a native-vision model, or when the default model changes.
 */
function renderVisionNativePromptBlocks(
  blocks: ReadonlyArray<PromptRequest["prompt"][number]>
): ChatCompletionContentPart[] | string {
  const content: ChatCompletionContentPart[] = [];
  let imageIndex = 0;

  const pushText = (text: string) => {
    if (text.length === 0) return;
    content.push({ type: "text", text });
  };

  for (const block of blocks) {
    switch (block.type) {
      case "text":
        pushText(block.text);
        break;
      case "resource_link":
        pushText(`[${block.name}](${block.uri})`);
        break;
      case "resource": {
        const res = block.resource;
        if ("text" in res && typeof res.text === "string") {
          pushText(`<resource uri="${res.uri}">\n${res.text}\n</resource>`);
        } else if ("blob" in res) {
          pushText(`[binary resource](${res.uri})`);
        }
        break;
      }
      case "image": {
        imageIndex += 1;
        const imageUrl = toVisionNativeImageUrl(block);
        if (imageUrl) {
          content.push({ type: "image_url", image_url: { url: imageUrl } });
        } else {
          pushText(
            `<image_unsupported_format index="${imageIndex}" mime="${escapeAttribute(block.mimeType)}">Only image/jpeg, image/jpg, image/png inputs can be sent to the native vision model. Attach a supported HTTPS image URL or supported base64 image data.</image_unsupported_format>`
          );
        }
        break;
      }
      case "audio":
        pushText("[unsupported audio block]");
        break;
      default:
        pushText(`[unknown block type ${(block as { type: string }).type}]`);
    }
  }

  if (!content.some((part) => part.type === "image_url")) {
    // Every remaining part is a text part (see pushText above).
    return content
      .map((part) => (part as Extract<ChatCompletionContentPart, { type: "text" }>).text)
      .join("\n");
  }
  return content;
}

function toVisionNativeImageUrl(block: Extract<PromptRequest["prompt"][number], { type: "image" }>): string | null {
  if (!isSupportedVisionMime(block.mimeType)) return null;

  if (typeof block.uri === "string" && block.uri.length > 0) {
    if (block.uri.startsWith("data:")) return block.uri;
    try {
      const url = new URL(block.uri);
      if (url.protocol === "https:") return block.uri;
    } catch {
      // Fall through to inline data when available.
    }
  }

  if (typeof block.data === "string" && block.data.length > 0) {
    return `data:${block.mimeType.toLowerCase()};base64,${block.data}`;
  }

  return null;
}

function isSupportedVisionMime(mimeType: string): boolean {
  switch (mimeType.toLowerCase()) {
    case "image/jpeg":
    case "image/jpg":
    case "image/png":
      return true;
    default:
      return false;
  }
}

function escapeAttribute(value: string): string {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll('"', "&quot;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

/**
 * Project the identity-keyed display map onto indices into `messages`, ready
 * to persist. Returns `undefined` when nothing diverges so the field can be
 * left off the record entirely.
 */
function serializeDisplayText(
  messages: ReadonlyArray<GlmMessage>,
  displayText: SessionState["displayText"]
): Record<string, string> | undefined {
  let out: Record<string, string> | undefined;
  for (const [index, message] of messages.entries()) {
    const text = displayText.get(message);
    if (text === undefined) continue;
    out ??= {};
    out[String(index)] = text;
  }
  return out;
}

/** Rebuild the identity-keyed display map from a persisted index map. */
function deserializeDisplayText(
  messages: ReadonlyArray<GlmMessage>,
  persisted: Record<string, string> | undefined
): SessionState["displayText"] {
  const out = new WeakMap<GlmMessage, string>();
  if (!persisted) return out;
  for (const [key, text] of Object.entries(persisted)) {
    const message = messages[Number(key)];
    // A hand-edited or truncated record can point past the end of the array;
    // dropping the entry just falls back to replaying the stored content.
    if (message) out.set(message, text);
  }
  return out;
}

/** Re-key display text when restoring a record that needed a new system message prepended. */
function deserializeRestoredDisplayText(
  sourceMessages: ReadonlyArray<GlmMessage>,
  restoredMessages: ReadonlyArray<GlmMessage>,
  persisted: Record<string, string> | undefined
): SessionState["displayText"] {
  const offset = restoredMessages.length - sourceMessages.length;
  if (!persisted || offset === 0) {
    return deserializeDisplayText(restoredMessages, persisted);
  }
  const shifted = Object.fromEntries(
    Object.entries(persisted).map(([index, text]) => [String(Number(index) + offset), text])
  );
  return deserializeDisplayText(restoredMessages, shifted);
}

function lastUserIndex(messages: readonly GlmMessage[]): number {
  for (let index = messages.length - 1; index >= 0; index--) {
    if (messages[index]?.role === "user") return index;
  }
  return -1;
}

function turnHasProviderOutput(messages: readonly GlmMessage[]): boolean {
  const start = lastUserIndex(messages);
  return start >= 0 && messages.slice(start + 1).some(
    (message) => message.role === "assistant" || message.role === "tool"
  );
}

/** Flatten the `content` of a user message into a plain string for replay. */
function stringifyUserMessage(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .map((part) => {
      if (
        typeof part === "object" &&
        part !== null &&
        (part as { type?: unknown }).type === "text" &&
        typeof (part as { text?: unknown }).text === "string"
      ) {
        return (part as { text: string }).text;
      }
      if (
        typeof part === "object" &&
        part !== null &&
        (part as { type?: unknown }).type === "image_url"
      ) {
        return "[image]";
      }
      return "";
    })
    .filter((text) => text.length > 0)
    .join("\n");
}

/**
 * The advertised model list, always including `currentModelId` — a session
 * restored from disk can be pinned to a de-listed id (`glm-5.2` was the
 * previous default), and `ACP_GLM_MODEL` / `session/set_model` / the `model`
 * config option all accept uncatalogued ids on purpose. Dropping the active id
 * from the list would leave pickers unable to represent the selection in use.
 */
function availableModelsWith(currentModelId: string): ModelInfo[] {
  const available = getAvailableModels();
  return available.some((m) => m.modelId === currentModelId)
    ? available
    : [...available, { modelId: currentModelId, name: currentModelId }];
}

/**
 * Map discovered commands onto the ACP wire shape. Names are sent *without* a
 * leading slash — the client prepends it for display and sends `/name …` back
 * as prompt text. `input` is omitted for commands that declare no
 * `argument-hint`, which is how a client learns the command takes no extra text.
 *
 * `usage` and `goal` are built in and reserved: a file-backed command or skill
 * with either name is shadowed, since the agent answers them before file
 * expansion runs.
 */
function availableCommandsState(
  commands: ReadonlyArray<SlashCommand>
): AvailableCommand[] {
  return [...commands.filter(command => command.name !== "usage" && command.name !== "goal").map((command) => ({
    name: command.name,
    description: command.description,
    ...(command.argumentHint !== undefined
      ? { input: { hint: command.argumentHint } }
      : {}),
  })), {
    name: "goal",
    description: "Keep working toward a condition across turns until an evaluator confirms it is met, judges it impossible, or you pause it.",
    input: { hint: "<condition | status | pause | resume | clear>" },
  }, { name: "usage", description: "Show GLM Coding Plan quota and reset times (no model call)." }]
    .sort((a, b) => a.name.localeCompare(b.name));
}

/**
 * Expand a leading `/name` in the prompt's first written text into the
 * command's body.
 *
 * The target is the first text block that actually has content, not block 0:
 * a client may place an image or resource block ahead of what the user typed,
 * and the command would otherwise reach the model as a literal `/name`.
 *
 * Returns the blocks unchanged when that text does not start with an
 * advertised command. The caller keeps the original blocks around to derive
 * the replay/title text, so nothing here needs to report the typed form back.
 */
function expandPromptCommand(
  blocks: PromptRequest["prompt"],
  commands: ReadonlyArray<SlashCommand>
): PromptRequest["prompt"] {
  const index = blocks.findIndex(
    (block) => block.type === "text" && block.text.trim().length > 0
  );
  const typed = blocks[index];
  if (typed?.type !== "text") return blocks;
  const parsed = parseSlashCommand(typed.text, commands);
  if (!parsed) return blocks;
  const expanded = [...blocks];
  expanded[index] = { ...typed, text: renderSlashCommand(parsed) };
  return expanded;
}

/**
 * Read an `AGENTS.md` (preferred) or `CLAUDE.md` from the session's cwd, returning
 * its asynchronously read prefix capped to {@link PROJECT_CONTEXT_CAP_CHARS}
 * characters and {@link PROJECT_CONTEXT_CAP_BYTES} bytes consumed. Read errors
 * (file missing, no permission, directory missing) are intentionally swallowed —
 * project context is optional, and a missing file is the common case.
 *
 * Called once at `newSession` time (not per prompt) so the project context is
 * stable across the conversation.
 */
async function loadProjectContext(cwd: string, signal?: AbortSignal): Promise<string | undefined> {
  for (const filename of ["AGENTS.md", "CLAUDE.md"] as const) {
    let contents: string;
    try {
      contents = await readLocalTextPrefix(pathJoin(cwd, filename), PROJECT_CONTEXT_CAP_BYTES, signal);
    } catch {
      if (signal?.aborted) throw new Error("The operation was aborted");
      continue;
    }
    if (contents.length > PROJECT_CONTEXT_CAP_CHARS) {
      contents = contents.slice(0, PROJECT_CONTEXT_CAP_CHARS);
      if (/[\uD800-\uDBFF]$/.test(contents)) contents = contents.slice(0, -1);
    }
    return contents;
  }
  return undefined;
}

/** sessionUpdate that swallows transport errors during error reporting. */
async function safeSessionUpdate(
  connection: AgentSideConnection,
  params: Parameters<AgentSideConnection["sessionUpdate"]>[0]
): Promise<void> {
  try {
    await connection.sessionUpdate(params);
  } catch {
    // best-effort
  }
}

/** Reject the owner immediately while retaining a handler for a late setup result. */
function waitForAbort<T>(promise: Promise<T>, signal: AbortSignal, message: string): Promise<T> {
  if (signal.aborted) {
    // Dispatch itself may synchronously abort its owner before this helper
    // receives the promise. Still own the operation's eventual rejection.
    void promise.catch(() => undefined);
    return Promise.reject(new Error(message));
  }
  return new Promise<T>((resolve, reject) => {
    let settled = false;
    const claim = (): boolean => {
      if (settled) return false;
      settled = true;
      signal.removeEventListener("abort", onAbort);
      return true;
    };
    const onAbort = () => {
      if (claim()) reject(new Error(message));
    };
    signal.addEventListener("abort", onAbort, { once: true });
    promise.then(
      (value) => {
        if (claim()) resolve(value);
      },
      (error) => {
        if (claim()) reject(error);
      }
    );
  });
}
async function settlesWithin(promise: Promise<unknown>, timeoutMs: number): Promise<boolean> {
  let timer: NodeJS.Timeout | undefined;
  try {
    return await Promise.race([
      promise.then(() => true, () => true),
      new Promise<false>((resolve) => { timer = setTimeout(() => resolve(false), timeoutMs); }),
    ]);
  } finally {
    if (timer) clearTimeout(timer);
  }
}

/** Reject a fork source whose assistant/tool suffix is not provider-ready. */
function assertSettledToolHistory(messages: readonly GlmMessage[]): void {
  let pending: Set<string> | null = null;
  for (const message of messages) {
    if (pending) {
      if (message.role !== "tool" || !pending.has(message.tool_call_id)) {
        throw new Error(`Cannot fork session: missing tool result for ${[...pending].join(", ")}`);
      }
      pending.delete(message.tool_call_id);
      if (pending.size === 0) pending = null;
      continue;
    }
    if (message.role === "tool") {
      throw new Error(`Cannot fork session: orphan tool result ${message.tool_call_id}`);
    }
    if (message.role === "assistant" && message.tool_calls?.length) {
      const ids = message.tool_calls.map((call) => call.id);
      if (new Set(ids).size !== ids.length) {
        throw new Error("Cannot fork session: duplicate tool call ids");
      }
      pending = new Set(ids);
    }
  }
  if (pending) {
    throw new Error(`Cannot fork session: missing tool result for ${[...pending].join(", ")}`);
  }
}
