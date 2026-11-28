import type {
  AgentSideConnection,
  ClientCapabilities,
} from "@agentclientprotocol/sdk";
import { spawn } from "node:child_process";
import type { Dirent } from "node:fs";
import { lstat, opendir, realpath, writeFile } from "node:fs/promises";
import { basename, dirname, isAbsolute, join as pathJoin, relative, resolve as pathResolve, sep as pathSeparator } from "node:path";
import { resolveApiKey } from "../llm/credentials.js";
import {
  callZaiMcpTool,
  ZAI_WEB_READER_MCP_ENDPOINT,
  ZAI_WEB_SEARCH_MCP_ENDPOINT,
} from "./zai-mcp-client.js";
import type { SessionMcpTools } from "./session-mcp-client.js";
import type { VisionMcpClient } from "./vision-mcp-client.js";
import type { SessionModeId } from "../protocol/agent.js";
import {
  readCommandLimits,
  type CommandLimits,
} from "./command-limits.js";
import { ProcessSupervisor } from "./process-supervisor.js";
import { readResourceLimits, type ResourceLimits } from "./resource-limits.js";
import { boundToolResult, takeUtf8Prefix } from "./tool-output.js";
import { readLocalTextFileBounded, readLocalTextPage, type TextPage } from "./file-reader.js";
import { validateToolArguments } from "./argument-validation.js";
import {
  ASK_DECLINE_OPTION_ID,
  buildAskElicitation,
  foldAskResponse,
  parseAskQuestions,
  type AskAnnotations,
  type AskQuestion,
} from "./ask-question.js";

/**
 * A call that was announced, or was waiting on permission, but whose operation
 * never ran. History must omit it. The text is the card/result the executor
 * used before the prompt loop drops the call.
 */
export const CANCELLED_BEFORE_EXECUTION = "Tool call cancelled before execution.";

/**
 * Marker appended when a call was already running at abort. Partial command
 * output, when any was captured, is kept ahead of this marker.
 */
export const INTERRUPTED_TOOL_RESULT =
  "Interrupted: the user cancelled this turn while this tool was running. Its outcome is unknown and may be partial; inspect state before relying on or repeating it.";

/** How far a tool call got before it returned to the prompt loop. */
export type ToolExecutionOutcome = "not_started" | "interrupted" | "completed";

/**
 * Whether a completed tool result records that the user rejected or dismissed
 * the permission prompt ("`edit_file rejected by user.`"). Autonomous loops
 * use it to keep a rejected call from counting as progress.
 */
export function isUserRejectedToolResult(content: string): boolean {
  return / (?:rejected|cancelled) by user\.$/.test(content);
}

/**
 * Result returned after executing a tool call against the ACP client.
 *
 * `outcome` is optional on internal returns and means `completed` when absent.
 * `execute()` always sets it.
 */
export interface ToolResult {
  content: string;
  outcome?: ToolExecutionOutcome;
}

/**
 * Executes GLM tool calls from inside the agent process.
 *
 * Permission is requested from the user before any write or execute operation,
 * while read/list operations and approved writes/commands run locally with
 * paths resolved relative to the ACP session cwd.
 */
export interface TodoItem {
  content: string;
  status: "pending" | "in_progress" | "completed";
  activeForm?: string;
}

/** Default page size for read_file results fed back to the model. */
const DEFAULT_READ_LIMIT = 2000;
/** Upper bound for an explicit limit — keeps one call from flooding the context. */
const HARD_READ_LIMIT = 5000;
/** Valid ACP line number that is beyond any practical editor buffer. */
const EDITOR_EOF_PROBE_LINE = 0xffffffff;
/** Strings longer than this are elided in client-facing previews (UI cards), never in tool results. */
const PREVIEW_STRING_LIMIT = 240;
const PREVIEW_HEAD = 120;
const PREVIEW_PAYLOAD_LIMIT_BYTES = 16_384;
/**
 * Longest label one todo contributes to a plan update. Zed renders each plan
 * entry as one compact markdown row inside a fixed-height, scrollable list and
 * reuses the same text as the row's tooltip, so rows must stay one bounded
 * line. The full, unmodified list still reaches the model via the tool result.
 */
const PLAN_ENTRY_LABEL_LIMIT = 120;
/**
 * Location entries survive well past preview-string lengths so file/URL links
 * keep working; only absurd paths are dropped from the card.
 */
const LOCATION_STRING_LIMIT = 4096;
/** Depth at which the preview walker stops descending and emits "[nested]" instead. */
const PREVIEW_MAX_DEPTH = 32;
/** Marker replacing anything below PREVIEW_MAX_DEPTH or beyond the walk budget. */
const PREVIEW_DEPTH_MARKER = "[nested]";
/** Running charge (approximate bytes of visited material) after which the preview walk stops early. */
const PREVIEW_WALK_BUDGET_BYTES = 262_144;
/** Marker charged into objects/arrays when the walk budget is exhausted mid-container. */
const PREVIEW_ELIDED_KEY = "[elided]";
/** Message carried by read-path abort errors; matches Node's conventional abort text. */
const ABORTED_MESSAGE = "The operation was aborted";

/**
 * Skip approval only for clearly local paths. The Vision MCP owns source
 * parsing, so alternate schemes, network-style paths, and parser-sensitive
 * controls must not silently reach it. A Windows drive is not a URL scheme.
 */
function isLocalImagePath(source: string): boolean {
  for (let index = 0; index < source.length; index++) {
    const code = source.charCodeAt(index);
    if (code <= 0x1f || code === 0x7f) return false;
  }
  if (/^[\\\\/]{2}/.test(source)) return false;
  return /^[a-z]:[\\\\/]/i.test(source) || !/^[a-z][a-z0-9+.-]*:/i.test(source);
}

/** Fresh abort error per throw site so each gets its own stack trace. */
function abortedError(): Error {
  return new Error(ABORTED_MESSAGE);
}

/** Count non-overlapping literal matches; snippet must be non-empty. */
function countNonOverlappingMatches(text: string, snippet: string): number {
  let count = 0;
  for (
    let index = text.indexOf(snippet);
    index !== -1;
    index = text.indexOf(snippet, index + snippet.length)
  ) {
    count += 1;
  }
  return count;
}

/** Format a bounded listing while measuring each candidate line only once. */
export function formatDirectoryListing(
  header: string,
  lines: readonly string[],
  byteLimit: number,
  marker: string,
  entriesTruncated = false,
  byteLength: (text: string) => number = text => Buffer.byteLength(text, "utf8"),
): string {
  const outputLines = [header];
  let usedBytes = byteLength(header);
  let byteLimitReached = usedBytes > byteLimit;
  if (!byteLimitReached) {
    for (const line of lines) {
      const candidateBytes = usedBytes + 1 + byteLength(line);
      if (candidateBytes > byteLimit) {
        byteLimitReached = true;
        break;
      }
      outputLines.push(line);
      usedBytes = candidateBytes;
    }
  }
  if (!entriesTruncated && !byteLimitReached) return outputLines.join("\n");

  const markerBytes = byteLength(marker);
  const prefixBudget = Math.max(0, byteLimit - markerBytes - 1);
  const prefix = takeUtf8Prefix(outputLines.join("\n"), prefixBudget);
  return `${prefix ? `${prefix}\n` : ""}${marker}`;
}

/**
 * Elide a single long string for client-facing display (UI cards, read
 * previews) — never for tool results or permission prompts.
 */
function elideStringForPreview(value: string): string {
  if (value.length <= PREVIEW_STRING_LIMIT) return value;
  return `${value.slice(0, PREVIEW_HEAD)}… [${value.length} chars]`;
}

/**
 * Collapse a todo label to the single line a plan-entry row renders: line
 * separators and tabs become spaces, other control characters (including ANSI
 * escapes and C1 bytes) are dropped, and space runs collapse. Zed passes entry
 * content straight into a markdown element, so multi-line text would render
 * as block markdown inside a one-row flex item.
 */
function planEntryLine(text: string): string {
  return text
    .replace(/[\t\n\v\f\r\u2028\u2029]+/g, " ")
    .replace(/[\u0000-\u0008\u000e-\u001f\u007f-\u009f]/g, "")
    .replace(/ {2,}/g, " ")
    .trim();
}

/**
 * The label one todo contributes to the plan update. A running task shows its
 * present-progressive `activeForm` — reference-adapter behavior, and what
 * Zed's collapsed "Current:" line names — with the content as fallback when
 * the active form is blank. Oversized labels elide like card previews, backed
 * off one unit so a surrogate pair is never split mid-character.
 */
function planEntryLabel(todo: TodoItem): string {
  const active =
    todo.status === "in_progress" && todo.activeForm ? planEntryLine(todo.activeForm) : "";
  const line = active || planEntryLine(todo.content) || todo.content;
  if (line.length <= PLAN_ENTRY_LABEL_LIMIT) return line;
  let end = PLAN_ENTRY_LABEL_LIMIT;
  if (line.charCodeAt(end - 1) >= 0xd800 && line.charCodeAt(end - 1) < 0xdc00) end -= 1;
  return `${line.slice(0, end).trimEnd()}… [${line.length} chars]`;
}

/**
 * Elide long strings in a rawInput/rawOutput payload so client UI cards stay
 * compact (a whole-file write would otherwise render the entire file in chat).
 * The full payload still reaches the model through the tool result channel.
 */
function elideForPreview(value: unknown): unknown {
  try {
    const preview = elidePreviewStrings(value, 0, { remaining: PREVIEW_WALK_BUDGET_BYTES });
    const serialized = JSON.stringify(preview);
    if (serialized !== undefined && Buffer.byteLength(serialized, "utf8") > PREVIEW_PAYLOAD_LIMIT_BYTES) {
      return { truncated: `Preview exceeds ${PREVIEW_PAYLOAD_LIMIT_BYTES}-byte limit` };
    }
    return preview;
  } catch {
    // Preview construction is best-effort display data: a pathological input
    // (throwing getter, exotic proxy, …) must never flip a tool call that
    // already executed to "failed", so degrade to the same `truncated` shape.
    return { truncated: "Preview unavailable" };
  }
}

/**
 * Walk `value` for preview rendering, eliding long strings. The walk is bounded
 * so an untrusted result can never drive unbounded recursion or CPU:
 * - deeper than PREVIEW_MAX_DEPTH, or any visit once the running byte budget
 *   is spent, collapses to PREVIEW_DEPTH_MARKER;
 * - each visited node charges the budget (elided string characters, keys,
 *   scalar/element nodes) and the walk stops early once it is exhausted.
 * The PREVIEW_PAYLOAD_LIMIT_BYTES check in elideForPreview still decides
 * whether the finished preview fits; the bounds here only stop the work.
 */
function elidePreviewStrings(value: unknown, depth: number, budget: { remaining: number }): unknown {
  if (depth > PREVIEW_MAX_DEPTH || budget.remaining <= 0) return PREVIEW_DEPTH_MARKER;
  if (typeof value === "string") {
    const out = elideStringForPreview(value);
    budget.remaining -= out.length + 2;
    return out;
  }
  if (Array.isArray(value)) {
    const out: unknown[] = [];
    for (const item of value) {
      out.push(elidePreviewStrings(item, depth + 1, budget));
      budget.remaining -= 1;
      if (budget.remaining <= 0) {
        out.push(PREVIEW_DEPTH_MARKER);
        break;
      }
    }
    return out;
  }
  if (typeof value === "object" && value !== null) {
    const out: Record<string, unknown> = {};
    for (const [key, item] of Object.entries(value as Record<string, unknown>)) {
      out[key] = elidePreviewStrings(item, depth + 1, budget);
      budget.remaining -= key.length + 2;
      if (budget.remaining <= 0) {
        out[PREVIEW_ELIDED_KEY] = PREVIEW_DEPTH_MARKER;
        break;
      }
    }
    return out;
  }
  budget.remaining -= 8;
  return value;
}

/**
 * One budget for every completed/failed tool-card `content` text (the text a
 * user reads in the client UI). Within PREVIEW_PAYLOAD_LIMIT_BYTES the text
 * passes through unchanged so results stay readable; beyond it a UTF-8-safe
 * prefix is kept plus an elision marker. The full, unbounded text still
 * reaches the model through the tool result channel (boundToolResult at the
 * execute() boundary).
 */
function boundCardText(text: string): string {
  const totalBytes = Buffer.byteLength(text, "utf8");
  if (totalBytes <= PREVIEW_PAYLOAD_LIMIT_BYTES) return text;
  const prefix = takeUtf8Prefix(text, PREVIEW_PAYLOAD_LIMIT_BYTES);
  const elidedBytes = totalBytes - Buffer.byteLength(prefix, "utf8");
  return `${prefix}\n\n[… ${elidedBytes} bytes elided in preview; full result sent to model]`;
}

/** Decision returned by a permission request. */
type PermissionDecision =
  | { type: "allow" }
  | { type: "reject" }
  | { type: "cancelled" }
  | { type: "aborted" }
  | { type: "error"; message: string };

/** Only raised at a notification boundary before an operation is dispatched. */
class ToolCallCancelledBeforeExecutionError extends Error {
  constructor() {
    super(CANCELLED_BEFORE_EXECUTION);
  }
}

export class ToolExecutor {
  constructor(
    private connection: AgentSideConnection,
    private sessionId: string,
    private clientCapabilities: ClientCapabilities | null = null,
    private signal?: AbortSignal,
    private visionClient: VisionMcpClient | null = null,
    private sessionMcpTools: SessionMcpTools | null = null,
    private sessionCwd: string = process.cwd(),
    private getMode: () => SessionModeId = () => "default",
    private setTodos: (todos: TodoItem[]) => void = () => undefined,
    private resourceLimits: ResourceLimits = readResourceLimits(),
    private processSupervisor: ProcessSupervisor | null = null,
  ) {}

  /**
   * Dispatch a tool call from GLM to the appropriate ACP Client method.
   *
   * Returns a plain text result that can be fed back to GLM as a tool message.
   */
  async execute(
    toolCallId: string,
    toolName: string,
    rawArguments: string
  ): Promise<ToolResult & { outcome: ToolExecutionOutcome }> {
    const validation = validateToolArguments(toolName, rawArguments);
    if (!validation.ok) {
      const message = `Error: ${validation.message}`;
      await this.failedToolCall(toolCallId, toolName, {}, message);
      return { content: boundToolResult(message, this.resourceLimits.toolResultBytes), outcome: "completed" };
    }
    const args = validation.value;

    const result = await (async (): Promise<ToolResult> => { switch (toolName) {
      case "read_file":
        return this.readFile(toolCallId, args);
      case "write_file":
        return this.writeFile(toolCallId, args);
      case "edit_file":
        return this.editFile(toolCallId, args);
      case "list_files":
        return this.listFiles(toolCallId, args);
      case "run_command":
        return this.runCommand(toolCallId, args);
      case "web_search":
        return this.webSearch(toolCallId, args);
      case "web_reader":
        return this.webReader(toolCallId, args);
      case "image_analysis":
        return this.imageAnalysis(toolCallId, args);
      case "todowrite":
        return this.todoWrite(toolCallId, args);
      case "ask_user_question":
        return this.askUserQuestion(toolCallId, args);
      default: {
        if (this.sessionMcpTools?.hasTool(toolName)) {
          return this.sessionMcpTool(toolCallId, toolName, args);
        }
        const message = `Error: unknown tool "${toolName}"`;
        await this.failedToolCall(toolCallId, toolName, args, message);
        return { content: message };
      }
    }} )().catch(async (cause: unknown): Promise<ToolResult> => {
      if (!(cause instanceof ToolCallCancelledBeforeExecutionError)) throw cause;
      return this.notStarted(toolCallId, cause.message, cause.message);
    });
    // This is the sole boundary before a result becomes a model-history tool
    // message. Permission arguments and write payloads never cross this path.
    return {
      content: boundToolResult(result.content, this.resourceLimits.toolResultBytes),
      outcome: result.outcome ?? "completed",
    };
  }

  /** An interrupted announcement proves its following operation never started. */
  private async announceToolCall(
    params: Parameters<AgentSideConnection["sessionUpdate"]>[0]
  ): Promise<void> {
    try {
      await this.connection.sessionUpdate(params);
    } catch (cause) {
      if (!this.signal?.aborted) throw cause;
      throw new ToolCallCancelledBeforeExecutionError();
    }
    if (this.signal?.aborted) throw new ToolCallCancelledBeforeExecutionError();
  }

  // ---------------------------------------------------------------------------
  // Private tool implementations
  // ---------------------------------------------------------------------------

  private async readFile(
    toolCallId: string,
    args: Record<string, unknown>
  ): Promise<ToolResult> {
    const path = String(args["path"] ?? "").trim();
    if (!path) {
      return this.failAndReturn(toolCallId, "read_file", args, "Error: `path` is required.");
    }
    const offset = Math.max(1, Math.floor(Number(args["offset"] ?? 1)) || 1);
    const limitArg = Number(args["limit"] ?? DEFAULT_READ_LIMIT);
    const limit = Math.min(
      HARD_READ_LIMIT,
      Math.max(1, Math.floor(limitArg) || DEFAULT_READ_LIMIT)
    );

    await this.announceToolCall({
      sessionId: this.sessionId,
      update: {
        sessionUpdate: "tool_call",
        toolCallId,
        title: elideStringForPreview(`Read file: ${path}`),
        kind: "read",
        status: "in_progress",
        locations: path.length <= LOCATION_STRING_LIMIT ? [{ path }] : [],
        rawInput: elideForPreview(args),
      },
    });

    if (this.signal?.aborted) throw new ToolCallCancelledBeforeExecutionError();
    try {
      const absolutePath = await this.resolveConfinedReadPath(path, {
        clientRead: this.clientCapabilities?.fs?.readTextFile === true,
      });
      if (this.signal?.aborted) throw abortedError();
      const page = await this.readTextPage(absolutePath, offset, limit);
      if (this.signal?.aborted) throw abortedError();
      if (page.eof) {
        const content = `[end of file: offset ${offset} is beyond the end of ${path}]`;
        await this.connection.sessionUpdate({
          sessionId: this.sessionId,
          update: {
            sessionUpdate: "tool_call_update",
            toolCallId,
            status: "completed",
            content: [{ type: "content", content: { type: "text", text: boundCardText(content) } }],
            rawOutput: elideForPreview({ content }),
          },
        });
        return { content };
      }
      if (page.totalLines !== undefined && offset > page.totalLines) {
        const content = `[end of file: offset ${offset} is beyond the last line of ${path} (${page.totalLines} line${page.totalLines === 1 ? "" : "s"})]`;
        await this.connection.sessionUpdate({
          sessionId: this.sessionId,
          update: {
            sessionUpdate: "tool_call_update",
            toolCallId,
            status: "completed",
            content: [{ type: "content", content: { type: "text", text: boundCardText(content) } }],
            rawOutput: elideForPreview({ content }),
          },
        });
        return { content };
      }

      let content = page.text;
      const shown = page.lastCompleteLine >= page.firstLine
        ? `${page.firstLine}-${page.lastCompleteLine}`
        : "none";
      if (page.incompleteLine !== undefined) {
        content += `${content ? "\n" : ""}[showing complete lines ${shown}; line ${page.incompleteLine} is incomplete because the ${this.resourceLimits.fileReadBytes}-byte scan limit was reached. Narrow the input or use an explicitly bounded command for byte-level inspection.]`;
      } else if (page.truncated) {
        content += `\n[scan stopped at the ${this.resourceLimits.fileReadBytes}-byte read limit after line ${page.lastCompleteLine}; total lines are unknown${page.nextLine === undefined ? ". Narrow the input or use an explicitly bounded command for byte-level inspection." : `; pass offset=${page.nextLine} to continue`} ]`;
      } else if (page.nextLine !== undefined) {
        content += `\n[showing lines ${shown}${page.totalLines === undefined ? " (total unknown)" : ` of ${page.totalLines}`}; pass offset=${page.nextLine} to read the next chunk]`;
      } else if (page.totalLines !== undefined && offset > 1) {
        content += `\n[showing lines ${shown} of ${page.totalLines}; end of file]`;
      }

      await this.connection.sessionUpdate({
        sessionId: this.sessionId,
        update: {
          sessionUpdate: "tool_call_update",
          toolCallId,
          status: "completed",
          content: [
            { type: "content", content: { type: "text", text: boundCardText(content) } },
          ],
          rawOutput: elideForPreview({ content }),
        },
      });

      return { content };
    } catch (err) {
      return this.operationFailure(toolCallId, err, (message) => `Error reading file: ${message}`);
    }
  }

  private async todoWrite(
    toolCallId: string,
    args: Record<string, unknown>
  ): Promise<ToolResult> {
    const rawTodos = args["todos"];
    if (!Array.isArray(rawTodos)) {
      return this.failAndReturn(
        toolCallId,
        "todowrite",
        args,
        "Error: `todos` must be an array of { content, status, activeForm? }."
      );
    }
    const todos: TodoItem[] = [];
    for (const raw of rawTodos) {
      if (typeof raw !== "object" || raw === null) {
        return this.failAndReturn(toolCallId, "todowrite", args, "Error: each todo must be an object.");
      }
      const content = String((raw as Record<string, unknown>)["content"] ?? "").trim();
      const status = String((raw as Record<string, unknown>)["status"] ?? "");
      const activeFormRaw = (raw as Record<string, unknown>)["active_form"] ?? (raw as Record<string, unknown>)["activeForm"];
      const activeForm = activeFormRaw === undefined ? undefined : String(activeFormRaw);
      if (!content) {
        return this.failAndReturn(toolCallId, "todowrite", args, "Error: each todo requires non-empty `content`.");
      }
      if (status !== "pending" && status !== "in_progress" && status !== "completed") {
        return this.failAndReturn(
          toolCallId,
          "todowrite",
          args,
          "Error: `status` must be one of pending, in_progress, completed."
        );
      }
      todos.push({ content, status, activeForm });
    }
    if (todos.length === 0) {
      return this.failAndReturn(toolCallId, "todowrite", args, "Error: `todos` must not be empty.");
    }
    this.setTodos(todos);

    const rendered = todos
      .map((todo, index) => {
        const marker =
          todo.status === "completed" ? "[x]" : todo.status === "in_progress" ? "[>]" : "[ ]";
        return `${index + 1}. ${marker} ${todo.content}${todo.activeForm ? ` (${todo.activeForm})` : ""}`;
      })
      .join("\n");

    await this.connection.sessionUpdate({
      sessionId: this.sessionId,
      update: {
        sessionUpdate: "tool_call",
        toolCallId,
        title: elideStringForPreview(todos.some((t) => t.status === "in_progress")
          ? `Task list: ${todos.find((t) => t.status === "in_progress")?.activeForm ?? todos.find((t) => t.status === "in_progress")?.content ?? ""}`
          : `Task list: ${todos.length} item${todos.length === 1 ? "" : "s"}`),
        kind: "other",
        status: "completed",
        rawInput: elideForPreview(args),
        rawOutput: elideForPreview({ todos }),
      },
    });

    // Clients with a native checklist (Zed's plan UI) replace their previous
    // list with each plan update, so resend the complete list on every call:
    // every entry, since the client's progress counts ("N left", "C/N") are
    // computed from exactly what is sent, and its list scrolls rather than
    // growing the panel. The tool_call card above still carries the call for
    // clients that do not render plan updates. Like a terminal card, losing
    // this notification to a cancelled or draining turn must not fail the
    // already-stored list.
    try {
      await this.connection.sessionUpdate({
        sessionId: this.sessionId,
        update: {
          sessionUpdate: "plan",
          entries: todos.map((todo) => ({
            content: planEntryLabel(todo),
            priority: "medium",
            status: todo.status,
          })),
        },
      });
    } catch (cause) {
      if (!this.signal?.aborted) throw cause;
    }

    return { content: `Todo list updated:\n${rendered}` };
  }

  // ---------------------------------------------------------------------------
  // ask_user_question: the user answers through the client's UI
  // ---------------------------------------------------------------------------

  private async askUserQuestion(
    toolCallId: string,
    args: Record<string, unknown>
  ): Promise<ToolResult> {
    const questions = parseAskQuestions(args);
    if (typeof questions === "string") {
      return this.failAndReturn(toolCallId, "ask_user_question", args, `Error: ${questions}`);
    }
    const first = questions[0];
    await this.announceToolCall({
      sessionId: this.sessionId,
      update: {
        sessionUpdate: "tool_call",
        toolCallId,
        title: elideStringForPreview(
          questions.length === 1 ? `Ask: ${first.header || first.question}` : `Ask (${questions.length} questions)`
        ),
        kind: "other",
        status: "pending",
        rawInput: elideForPreview(args),
      },
    });

    if (this.clientCapabilities?.elicitation?.form) {
      return this.askViaElicitation(toolCallId, args, questions);
    }
    return this.askViaPermissionButtons(toolCallId, args, questions);
  }

  /** The interactive form: what Claude Code's AskUserQuestion shows in Zed. */
  private async askViaElicitation(
    toolCallId: string,
    args: Record<string, unknown>,
    questions: AskQuestion[]
  ): Promise<ToolResult> {
    const request = buildAskElicitation(questions, this.sessionId, toolCallId);
    let folded;
    try {
      const outcome = await this.awaitWithAbort(
        this.connection.unstable_createElicitation(request)
      );
      if (outcome.kind === "aborted") {
        return this.notStarted(toolCallId, "Cancelled by turn.");
      }
      folded = foldAskResponse(outcome.response, questions);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      return this.announcedFailure(
        toolCallId,
        `Error: could not present the question to the user: ${message}`
      );
    }
    if (folded.action === "cancelled") {
      return this.notStarted(
        toolCallId,
        "The user dismissed the question without answering."
      );
    }
    return this.completeAsk(toolCallId, folded.answers, folded.annotations);
  }

  /**
   * Clients without form elicitation: the options render as permission
   * buttons, one single-select question only. A question is user input, not
   * an operation, so the session mode never bypasses it. A declined button
   * or dismissed prompt completes the call with empty answers and a
   * "dismissed" annotation, like the form's Decline.
   */
  private async askViaPermissionButtons(
    toolCallId: string,
    args: Record<string, unknown>,
    questions: AskQuestion[]
  ): Promise<ToolResult> {
    const question = questions[0];
    if (questions.length !== 1 || question.multiSelect) {
      return this.announcedFailure(
        toolCallId,
        "Error: this client cannot show questions interactively; ask the user in plain text and end the turn."
      );
    }
    try {
      const outcome = await this.awaitWithAbort(
        this.connection.requestPermission({
          sessionId: this.sessionId,
          toolCall: {
            toolCallId,
            // Full text, like every other permission request: the user is
            // choosing from this question, so nothing may be elided on the
            // approval channel — card elision stays on sessionUpdate.
            title: question.question,
            kind: "other",
            status: "pending",
            rawInput: args,
          },
          options: [
            ...question.options.map((option) => ({
              kind: "allow_once" as const,
              name: option.label,
              optionId: option.label,
            })),
            { kind: "reject_once" as const, name: "None of these", optionId: ASK_DECLINE_OPTION_ID },
          ],
        })
      );
      if (outcome.kind === "aborted") {
        return this.notStarted(toolCallId, "Cancelled by turn.");
      }
      const decision = outcome.response.outcome;
      if (decision.outcome === "selected" && decision.optionId !== ASK_DECLINE_OPTION_ID) {
        return this.completeAsk(toolCallId, { [question.question]: String(decision.optionId) }, {});
      }
      // "None of these" or a dismissed prompt: the user declined to pick.
      return this.completeAsk(toolCallId, {}, {
        [question.question]: { unanswered: "dismissed" },
      });
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      return this.announcedFailure(
        toolCallId,
        `Error: could not present the question to the user: ${message}`
      );
    }
  }

  private async completeAsk(
    toolCallId: string,
    answers: Record<string, string>,
    annotations: AskAnnotations
  ): Promise<ToolResult> {
    const payload: Record<string, unknown> = { answers };
    if (Object.keys(annotations).length > 0) {
      payload["annotations"] = annotations;
    }
    await this.connection.sessionUpdate({
      sessionId: this.sessionId,
      update: {
        sessionUpdate: "tool_call_update",
        toolCallId,
        status: "completed",
        rawOutput: elideForPreview(payload),
      },
    });
    return { content: JSON.stringify(payload) };
  }

  /** Await a client request, resolving `aborted` when the turn's signal fires first. */
  private async awaitWithAbort<T>(
    promise: Promise<T>
  ): Promise<{ kind: "response"; response: T } | { kind: "aborted" }> {
    if (!this.signal) {
      return { kind: "response", response: await promise };
    }
    let abortHandler: (() => void) | undefined;
    const abortPromise = new Promise<"aborted">((resolve) => {
      abortHandler = () => resolve("aborted");
      this.signal!.addEventListener("abort", abortHandler, { once: true });
      if (this.signal!.aborted) abortHandler();
    });
    try {
      return await Promise.race([
        promise.then((response) => ({ kind: "response" as const, response })),
        abortPromise.then(() => ({ kind: "aborted" as const })),
      ]);
    } finally {
      if (abortHandler) this.signal!.removeEventListener("abort", abortHandler);
    }
  }

  private async writeFile(
    toolCallId: string,
    args: Record<string, unknown>
  ): Promise<ToolResult> {
    const path = String(args["path"] ?? "").trim();
    const content = String(args["content"] ?? "");
    if (!path) {
      return this.failAndReturn(toolCallId, "write_file", args, "Error: `path` is required.");
    }
    const absolutePath = this.resolvePath(path);

    // Step 1: announce the pending tool call so the client can show it.
    await this.announceToolCall({
      sessionId: this.sessionId,
      update: {
        sessionUpdate: "tool_call",
        toolCallId,
        title: elideStringForPreview(`Write file: ${path}`),
        kind: "edit",
        status: "pending",
        locations: path.length <= LOCATION_STRING_LIMIT ? [{ path }] : [],
        rawInput: elideForPreview(args),
      },
    });

    if (this.signal?.aborted) throw new ToolCallCancelledBeforeExecutionError();

    // Step 2: request user permission based on the current session mode. The
    // prompt must show the full payload: an approval decides on exactly what
    // will run, so elision is reserved for sessionUpdate UI cards (step 1).
    const permissionResult = await this.maybeRequestPermission({
      toolCallId,
      kind: "write",
      rawInput: args,
      title: `Write file: ${path}`,
      locations: [{ path }],
    });

    // Fail closed: every outcome that is not an explicit allow (including any
    // future variant) stops here instead of reaching the write below.
    if (permissionResult.type !== "allow") {
      return this.permissionDenialResult(toolCallId, "Write", permissionResult);
    }
    if (this.signal?.aborted) {
      return this.cancelledEditOutcome(toolCallId, "Write cancelled by turn.");
    }

    // Step 3: move to in_progress and execute.
    await this.announceToolCall({
      sessionId: this.sessionId,
      update: {
        sessionUpdate: "tool_call_update",
        toolCallId,
        status: "in_progress",
      },
    });

    try {
      if (this.signal?.aborted) {
        return this.cancelledEditOutcome(toolCallId, "Write cancelled by turn.");
      }
      await this.performWrite(absolutePath, content);

      await this.connection.sessionUpdate({
        sessionId: this.sessionId,
        update: {
          sessionUpdate: "tool_call_update",
          toolCallId,
          status: "completed",
          rawOutput: { success: true },
        },
      });

      return { content: `File written successfully: ${path}` };
    } catch (err) {
      return this.operationFailure(toolCallId, err, (message) => `Error writing file: ${message}`);
    }
  }

  /**
   * Route the actual write through the ACP client when it advertises
   * `fs.writeTextFile` (e.g. Zed), so edits land in the client's buffer and
   * render as native editor diffs. Fall back to writing from the agent process
   * when the client has no fs capability.
   */
  private async performWrite(path: string, content: string): Promise<void> {
    if (this.clientCapabilities?.fs?.writeTextFile) {
      await this.connection.writeTextFile({ sessionId: this.sessionId, path, content });
      return;
    }
    await writeFile(path, content, "utf8");
  }

  /**
   * Mirror of performWrite for reads, used by edit_file: when the client
   * advertises BOTH `fs.readTextFile` and `fs.writeTextFile`, read through the
   * client so the edit is computed against the same contents the user sees (a
   * dirty editor buffer). Reading a client buffer we cannot write back would
   * leave the editor showing stale content while disk diverges, so a
   * read-without-write capability falls back to plain agent-process disk I/O.
   */
  private async performRead(path: string): Promise<string> {
    if (
      this.clientCapabilities?.fs?.readTextFile &&
      this.clientCapabilities?.fs?.writeTextFile
    ) {
      const response = await this.connection.readTextFile({ sessionId: this.sessionId, path });
      if (Buffer.byteLength(response.content, "utf8") > this.resourceLimits.fileReadBytes) {
        throw new Error(`editor buffer exceeds the ${this.resourceLimits.fileReadBytes}-byte read/edit limit`);
      }
      return response.content;
    }
    return readLocalTextFileBounded(path, this.resourceLimits.fileReadBytes, this.signal);
  }

  private async readTextPage(path: string, offset: number, limit: number): Promise<TextPage> {
    if (this.clientCapabilities?.fs?.readTextFile) {
      // ACP's line/limit form makes the editor responsible for paging. One
      // lookahead line tells us whether to advertise another request; no page
      // is misrepresented as a whole-buffer line count.
      const readEditorLines = async (line: number, pageLimit: number): Promise<string[]> => {
        const signal = this.signal;
        if (signal?.aborted) throw abortedError();
        const readPromise = this.connection.readTextFile({
          sessionId: this.sessionId, path, line, limit: pageLimit,
        } as never);
        let abortHandler: (() => void) | undefined;
        try {
          // Stop waiting on abort, not the already-admitted remote read. The
          // race keeps its late rejection observed and discards late content.
          const response = await (signal ? Promise.race([
            readPromise,
            new Promise<never>((_resolve, reject) => {
              abortHandler = () => reject(abortedError());
              signal.addEventListener("abort", abortHandler, { once: true });
              if (signal.aborted) abortHandler();
            }),
          ]) : readPromise);
          if (signal?.aborted) throw abortedError();
          if (Buffer.byteLength(response.content, "utf8") > this.resourceLimits.fileReadBytes) {
            throw new Error(`editor buffer exceeds the ${this.resourceLimits.fileReadBytes}-byte read/edit limit`);
          }
          const lines = response.content.split("\n");
          if (lines.length > 0 && lines.at(-1) === "") lines.pop();
          return lines;
        } finally {
          if (abortHandler) signal!.removeEventListener("abort", abortHandler);
        }
      };
      let lines = await readEditorLines(offset, limit + 1);
      let legacyFullBuffer = false;
      if (offset > 1 && lines.length > 0 && lines.length <= limit + 1) {
        // A few older ACP clients ignore line/limit and return a short full
        // buffer. A short file is indistinguishable from a conforming page,
        // so probe a far-beyond-EOF line before deciding which line numbers
        // the response represents. ACP defines line as a uint32, so this is
        // valid for conforming clients and cannot be a real file line here.
        const probe = await readEditorLines(EDITOR_EOF_PROBE_LINE, 1);
        if (probe.length > 0) {
          lines = probe;
          legacyFullBuffer = true;
        }
      }
      // Older ACP clients ignore line/limit and return the complete buffer.
      // Retain their correct local pagination instead of treating the first
      // lines as the requested offset; conforming clients stay on the bounded
      // lookahead path below.
      if (legacyFullBuffer || lines.length > limit + 1) {
        const totalLines = lines.length;
        if (offset > totalLines) return { text: "", firstLine: offset, lastCompleteLine: totalLines, totalLines, truncated: false };
        const visible = lines.slice(offset - 1, offset - 1 + limit);
        const end = offset + visible.length - 1;
        return { text: visible.join("\n"), firstLine: offset, lastCompleteLine: end, totalLines,
          ...(end < totalLines ? { nextLine: end + 1 } : {}), truncated: false };
      }
      const hasNext = lines.length > limit;
      const visible = lines.slice(0, limit);
      const atEof = !hasNext && visible.length === 0;
      const totalLines = hasNext || atEof ? undefined : offset - 1 + visible.length;
      return { text: visible.join("\n"), firstLine: offset, lastCompleteLine: offset + visible.length - 1,
        ...(totalLines === undefined ? {} : { totalLines }),
        ...(hasNext ? { nextLine: offset + visible.length } : {}), truncated: false,
        ...(atEof ? { eof: true } : {}), };
    }
    return readLocalTextPage(path, offset, limit, this.resourceLimits.fileReadBytes, this.signal);
  }

  private async editFile(
    toolCallId: string,
    args: Record<string, unknown>
  ): Promise<ToolResult> {
    const path = String(args["path"] ?? "").trim();
    const oldText = String(args["old_text"] ?? "");
    const newText = String(args["new_text"] ?? "");
    if (!path) {
      return this.failAndReturn(toolCallId, "edit_file", args, "Error: `path` is required.");
    }
    if (oldText.length === 0) {
      return this.failAndReturn(
        toolCallId,
        "edit_file",
        args,
        "Error: `old_text` is required and must be a non-empty exact snippet from the file."
      );
    }
    const absolutePath = this.resolvePath(path);

    await this.announceToolCall({
      sessionId: this.sessionId,
      update: {
        sessionUpdate: "tool_call",
        toolCallId,
        title: elideStringForPreview(`Edit file: ${path}`),
        kind: "edit",
        status: "pending",
        locations: path.length <= LOCATION_STRING_LIMIT ? [{ path }] : [],
        rawInput: elideForPreview(args),
      },
    });

    if (this.signal?.aborted) throw new ToolCallCancelledBeforeExecutionError();

    let current: string;
    try {
      current = await this.performRead(absolutePath);
    } catch (err) {
      return this.operationFailure(toolCallId, err, (message) => `Error editing file: cannot read ${path}: ${message}`);
    }

    const occurrences = countNonOverlappingMatches(current, oldText);
    if (occurrences === 0) {
      await this.markFailed(toolCallId, "old_text not found in file");
      return {
        content: `Error editing file: \`old_text\` was not found in ${path}. Re-read the file and copy the snippet exactly, including whitespace.`,
      };
    }
    if (occurrences > 1) {
      await this.markFailed(toolCallId, `old_text matches ${occurrences} locations`);
      return {
        content: `Error editing file: \`old_text\` occurs ${occurrences} times in ${path}. Add surrounding lines to make it unique, then retry.`,
      };
    }

    // Full payload in the prompt — the user approves the exact edit (see
    // writeFile; elision is for sessionUpdate cards only).
    const permissionResult = await this.maybeRequestPermission({
      toolCallId,
      kind: "write",
      rawInput: args,
      title: `Edit file: ${path}`,
      locations: [{ path }],
    });

    // Fail closed: every outcome that is not an explicit allow (including any
    // future variant) stops here instead of reaching the write below.
    if (permissionResult.type !== "allow") {
      return this.permissionDenialResult(toolCallId, "Edit", permissionResult);
    }
    if (this.signal?.aborted) {
      return this.cancelledEditOutcome(toolCallId, "Edit cancelled by turn.");
    }

    await this.announceToolCall({
      sessionId: this.sessionId,
      update: {
        sessionUpdate: "tool_call_update",
        toolCallId,
        status: "in_progress",
      },
    });
    if (this.signal?.aborted) {
      return this.cancelledEditOutcome(toolCallId, "Edit cancelled by turn.");
    }

    // Both permission and progress delivery can wait on the client. Re-read
    // after those waits so the edit includes changes already in the buffer.
    // ACP writes replace the whole buffer without a version precondition;
    // this remains an optimistic read/write, not an atomic compare-and-swap.
    let latest: string;
    try {
      latest = await this.performRead(absolutePath);
    } catch (err) {
      return this.operationFailure(toolCallId, err, (message) => `Error editing file: cannot re-read ${path}: ${message}`);
    }
    const latestOccurrences = countNonOverlappingMatches(latest, oldText);
    if (latestOccurrences !== 1) {
      const reason =
        latestOccurrences === 0
          ? "`old_text` is no longer present"
          : `\`old_text\` now occurs ${latestOccurrences} times`;
      await this.markFailed(toolCallId, `file changed while waiting for permission or progress delivery (${reason})`);
      return {
        content: `Error editing file: ${path} changed while waiting for permission or progress delivery (${reason}). Re-read the file and retry.`,
      };
    }

    try {
      if (this.signal?.aborted) {
        return this.cancelledEditOutcome(toolCallId, "Edit cancelled by turn.");
      }
      await this.performWrite(absolutePath, latest.replace(oldText, () => newText));

      await this.connection.sessionUpdate({
        sessionId: this.sessionId,
        update: {
          sessionUpdate: "tool_call_update",
          toolCallId,
          status: "completed",
          rawOutput: { success: true },
        },
      });

      return { content: `File edited successfully: ${path}` };
    } catch (err) {
      return this.operationFailure(toolCallId, err, (message) => `Error editing file: ${message}`);
    }
  }

  private async listFiles(
    toolCallId: string,
    args: Record<string, unknown>
  ): Promise<ToolResult> {
    const rawPath = args["path"];
    if (typeof rawPath !== "string" || rawPath.trim().length === 0) {
      return this.failAndReturn(
        toolCallId,
        "list_files",
        args,
        "Error listing files: `path` must be a non-empty string."
      );
    }
    const path = rawPath.trim();

    await this.announceToolCall({
      sessionId: this.sessionId,
      update: {
        sessionUpdate: "tool_call",
        toolCallId,
        title: elideStringForPreview(`List files: ${path}`),
        kind: "read",
        status: "in_progress",
        locations: path.length <= LOCATION_STRING_LIMIT ? [{ path }] : [],
        rawInput: elideForPreview(args),
      },
    });

    if (this.signal?.aborted) throw new ToolCallCancelledBeforeExecutionError();
    try {
      const absolutePath = await this.resolveConfinedReadPath(path);
      const directory = await opendir(absolutePath);
      const entries: Dirent[] = [];
      let entryLimitReached = false;
      try {
        for await (const entry of directory) {
          if (entries.length >= this.resourceLimits.listEntries) {
            entryLimitReached = true;
            break;
          }
          entries.push(entry);
        }
      } finally {
        await directory.close().catch(() => undefined);
      }
      const sorted = entries.sort((a, b) => a.name.localeCompare(b.name));
      const lines = await mapWithConcurrency(sorted, this.resourceLimits.fsConcurrency, async entry => {
        const info = await lstat(pathJoin(absolutePath, entry.name));
        const type = entry.isDirectory() ? "dir" : entry.isSymbolicLink() ? "link" : "file";
        return `${type}\t${info.size}\t${entry.name}`;
      });
      const header = `Listing for ${path} (${absolutePath})`;
      const marker = `[listing truncated: returned a subset; entries=${this.resourceLimits.listEntries}, bytes=${this.resourceLimits.listBytes}]`;
      const output = formatDirectoryListing(
        header,
        lines,
        this.resourceLimits.listBytes,
        marker,
        entryLimitReached,
      );

      await this.connection.sessionUpdate({
        sessionId: this.sessionId,
        update: {
          sessionUpdate: "tool_call_update",
          toolCallId,
          status: "completed",
          content: [{ type: "content", content: { type: "text", text: boundCardText(output) } }],
          rawOutput: elideForPreview({ output }),
        },
      });

      return { content: output };
    } catch (err) {
      return this.operationFailure(toolCallId, err, (message) => `Error listing files: ${message}`);
    }
  }

  private async runCommand(
    toolCallId: string,
    args: Record<string, unknown>
  ): Promise<ToolResult> {
    const command = String(args["command"] ?? "").trim();
    if (!command) {
      return this.failAndReturn(
        toolCallId,
        "run_command",
        args,
        "Error running command: command must be a non-empty string."
      );
    }

    // Step 1: announce.
    await this.announceToolCall({
      sessionId: this.sessionId,
      update: {
        sessionUpdate: "tool_call",
        toolCallId,
        title: elideStringForPreview(`Run command: ${command}`),
        kind: "execute",
        status: "pending",
        locations: [],
        rawInput: elideForPreview(args),
      },
    });

    // Step 2: request permission based on the current session mode. Full
    // payload again: the approval must see the whole command line.
    const permissionResult = await this.maybeRequestPermission({
      toolCallId,
      kind: "execute",
      rawInput: args,
      title: `Run command: ${command}`,
      locations: [],
    });

    // Fail closed: every outcome that is not an explicit allow (including any
    // future variant) stops here instead of reaching the command below.
    if (permissionResult.type !== "allow") {
      return this.permissionDenialResult(toolCallId, "Command", permissionResult);
    }

    return this.runLocalCommand(toolCallId, command);
  }

  private async runLocalCommand(
    toolCallId: string,
    command: string
  ): Promise<ToolResult> {
    await this.announceToolCall({
      sessionId: this.sessionId,
      update: {
        sessionUpdate: "tool_call_update",
        toolCallId,
        status: "in_progress",
      },
    });

    if (this.signal?.aborted) {
      return this.notStarted(toolCallId, "Command cancelled by turn.");
    }

    try {
      const limits = readCommandLimits();
      const result = await runShellCommand(
        command,
        this.sessionCwd,
        this.signal,
        limits,
        this.processSupervisor
      );
      const output = formatCommandOutput(result, limits);

      if (result.aborted) {
        try {
          await this.connection.sessionUpdate({
            sessionId: this.sessionId,
            update: {
              sessionUpdate: "tool_call_update",
              toolCallId,
              status: "failed",
              content: [{ type: "content", content: { type: "text", text: boundCardText(output) } }],
              rawOutput: elideForPreview({ ...result, interrupted: true }),
            },
          });
        } catch (err) {
          if (!this.signal?.aborted) throw err;
        }
        return { content: output, outcome: "interrupted" };
      }

      if (result.timedOut) {
        await this.connection.sessionUpdate({
          sessionId: this.sessionId,
          update: {
            sessionUpdate: "tool_call_update",
            toolCallId,
            status: "failed",
            content: [{ type: "content", content: { type: "text", text: boundCardText(output) } }],
            rawOutput: elideForPreview(result),
          },
        });
        return { content: output };
      }

      await this.connection.sessionUpdate({
        sessionId: this.sessionId,
        update: {
          sessionUpdate: "tool_call_update",
          toolCallId,
          status: "completed",
          content: [{ type: "content", content: { type: "text", text: boundCardText(output) } }],
          rawOutput: elideForPreview(result),
        },
      });

      return { content: output };
    } catch (err) {
      if (this.signal?.aborted && (err instanceof Error ? err.message : String(err)) === ABORTED_MESSAGE) {
        return this.notStarted(toolCallId, "Command cancelled by turn.");
      }
      return this.operationFailure(toolCallId, err, (message) => `Error running command: ${message}`);
    }
  }

  private resolvePath(path: string): string {
    return pathResolve(this.sessionCwd, path);
  }

  /**
   * Resolve a read path and confine it to the session workspace.
   *
   * The canonicalized target must sit inside the canonicalized workspace:
   * parent traversal and symlinks that resolve outside are rejected, while
   * absolute paths that stay inside remain valid. Only an explicit client
   * read preserves the caller's absolute alias and permits a missing editor
   * buffer. Agent-side callers always require an existing canonical target,
   * regardless of the client's capabilities. Local reads use that path so the
   * open lands on the same file the containment check validated. This
   * realpath preflight closes static symlink escapes; it is containment
   * hardening, not a race-proof sandbox - a concurrent swap between check
   * and open can still redirect a local read.
   */
  private async resolveConfinedReadPath(
    path: string,
    { clientRead }: { clientRead: boolean } = { clientRead: false },
  ): Promise<string> {
    const workspace = await realpath(this.sessionCwd);
    const absolutePath = this.resolvePath(path);
    let target: string;
    try {
      target = await realpath(absolutePath);
    } catch (error) {
      if (
        !clientRead ||
        (error as NodeJS.ErrnoException).code !== "ENOENT"
      ) {
        throw error;
      }
      // A new editor buffer may have no disk file yet. Only permit a missing
      // leaf in an existing, confined parent; a dangling symlink is still an
      // existing entry and must never use this fallback.
      const entry = await lstat(absolutePath).catch((statError: NodeJS.ErrnoException) => {
        if (statError.code === "ENOENT") return null;
        throw statError;
      });
      if (entry) throw error;
      target = pathJoin(await realpath(dirname(absolutePath)), basename(absolutePath));
    }
    const relativeTarget = relative(workspace, target);
    if (
      isAbsolute(relativeTarget) ||
      relativeTarget === ".." ||
      relativeTarget.startsWith(`..${pathSeparator}`)
    ) {
      throw new Error("path must remain inside the session workspace");
    }
    return clientRead ? absolutePath : target;
  }

  private async webSearch(
    toolCallId: string,
    args: Record<string, unknown>
  ): Promise<ToolResult> {
    const query = String(args["query"] ?? "").trim();
    const count = typeof args["count"] === "number" ? args["count"] : undefined;
    if (!query) {
      return this.failAndReturn(
        toolCallId,
        "web_search",
        args,
        "Error: `query` is required."
      );
    }

    await this.announceToolCall({
      sessionId: this.sessionId,
      update: {
        sessionUpdate: "tool_call",
        toolCallId,
        title: elideStringForPreview(`Web search: ${query}`),
        kind: "fetch",
        status: "in_progress",
        locations: [],
        rawInput: elideForPreview(args),
      },
    });

    if (this.signal?.aborted) throw new ToolCallCancelledBeforeExecutionError();
    try {
      const apiKey = requireResolvedApiKey();
      const toolArgs: Record<string, unknown> = { query };
      if (count !== undefined) toolArgs["count"] = count;

      const mcpResult = await callZaiMcpTool({
        endpoint: ZAI_WEB_SEARCH_MCP_ENDPOINT,
        toolName: "webSearchPrime",
        arguments: toolArgs,
        apiKey,
        signal: this.signal,
      });

      const { output, resultCount } = formatSearchOutput(mcpResult);

      await this.connection.sessionUpdate({
        sessionId: this.sessionId,
        update: {
          sessionUpdate: "tool_call_update",
          toolCallId,
          status: "completed",
          content: [{ type: "content", content: { type: "text", text: boundCardText(output) } }],
          rawOutput: elideForPreview({ resultCount }),
        },
      });

      return { content: output };
    } catch (err) {
      return this.operationFailure(toolCallId, err, (message) => `Error performing web search: ${message}`);
    }
  }

  private async webReader(
    toolCallId: string,
    args: Record<string, unknown>
  ): Promise<ToolResult> {
    const url = String(args["url"] ?? "").trim();
    const returnFormat = String(args["return_format"] ?? "markdown");
    if (!url) {
      return this.failAndReturn(
        toolCallId,
        "web_reader",
        args,
        "Error: `url` is required."
      );
    }

    // Step 1: announce the read as pending; approval follows before traffic.
    await this.announceToolCall({
      sessionId: this.sessionId,
      update: {
        sessionUpdate: "tool_call",
        toolCallId,
        title: elideStringForPreview(`Read URL: ${url}`),
        kind: "fetch",
        status: "pending",
        locations: url.length <= LOCATION_STRING_LIMIT ? [{ path: url }] : [],
        rawInput: elideForPreview(args),
      },
    });

    // Step 2: ask before any reader traffic. The permission payload is the
    // full arguments - the URL can carry sensitive data in its path or query,
    // so the user must approve exactly what will be sent to the Z.AI reader.
    const permissionResult = await this.maybeRequestPermission({
      toolCallId,
      kind: "fetch",
      rawInput: args,
      title: `Read URL: ${url}`,
      locations: [{ path: url }],
    });

    // Fail closed: every outcome that is not an explicit allow (including any
    // future variant) stops here instead of reaching the network below.
    if (permissionResult.type !== "allow") {
      return this.permissionDenialResult(toolCallId, "URL read", permissionResult);
    }

    // Step 3: announce in_progress; an interrupted announcement proves the
    // reader request below never started.
    await this.announceToolCall({
      sessionId: this.sessionId,
      update: {
        sessionUpdate: "tool_call_update",
        toolCallId,
        status: "in_progress",
      },
    });

    if (this.signal?.aborted) throw new ToolCallCancelledBeforeExecutionError();
    try {
      const apiKey = requireResolvedApiKey();

      const mcpResult = await callZaiMcpTool({
        endpoint: ZAI_WEB_READER_MCP_ENDPOINT,
        toolName: "webReader",
        arguments: { url, return_format: returnFormat },
        apiKey,
        signal: this.signal,
      });

      const { output, title, resultUrl } = formatReaderOutput(mcpResult);

      await this.connection.sessionUpdate({
        sessionId: this.sessionId,
        update: {
          sessionUpdate: "tool_call_update",
          toolCallId,
          status: "completed",
          content: [{ type: "content", content: { type: "text", text: boundCardText(output) } }],
          rawOutput: elideForPreview({ title, url: resultUrl }),
        },
      });

      return { content: output };
    } catch (err) {
      return this.operationFailure(toolCallId, err, (message) => `Error reading URL: ${message}`);
    }
  }

  private async imageAnalysis(
    toolCallId: string,
    args: Record<string, unknown>
  ): Promise<ToolResult> {
    const imageSource = String(args["image_source"] ?? "").trim();
    const prompt = typeof args["prompt"] === "string" ? args["prompt"] : undefined;
    if (!imageSource) {
      return this.failAndReturn(
        toolCallId,
        "image_analysis",
        args,
        "Error: `image_source` is required."
      );
    }
    if (!this.visionClient) {
      return this.failAndReturn(
        toolCallId,
        "image_analysis",
        args,
        "Error: vision is not configured on this agent process. Vision MCP requires `npx` and the Z.AI Coding Plan."
      );
    }

    const isLocalSource = isLocalImagePath(imageSource);
    // Every source gets an initial card before confinement or Vision dispatch.
    // Only clearly local paths skip approval; all other forms fail closed.
    await this.announceToolCall({
      sessionId: this.sessionId,
      update: {
        sessionUpdate: "tool_call",
        toolCallId,
        title: elideStringForPreview(`Analyze image: ${imageSource}`),
        kind: "fetch",
        status: isLocalSource ? "in_progress" : "pending",
        locations: imageSource.length <= LOCATION_STRING_LIMIT ? [{ path: imageSource }] : [],
        rawInput: elideForPreview(args),
      },
    });

    if (!isLocalSource) {
      // Ask before dispatching a non-local source. Keep the full arguments so
      // the user approves exactly what will be sent to the Vision MCP.
      const permissionResult = await this.maybeRequestPermission({
        toolCallId,
        kind: "fetch",
        rawInput: args,
        title: `Analyze image: ${imageSource}`,
        locations: [{ path: imageSource }],
      });

      // Fail closed: every outcome that is not an explicit allow (including any
      // future variant) stops here instead of reaching the network below.
      if (permissionResult.type !== "allow") {
        return this.permissionDenialResult(toolCallId, "Image analysis", permissionResult);
      }

      // Step 3: announce in_progress; an interrupted announcement proves the
      // vision request below never started.
      await this.announceToolCall({
        sessionId: this.sessionId,
        update: {
          sessionUpdate: "tool_call_update",
          toolCallId,
          status: "in_progress",
        },
      });
    }

    if (this.signal?.aborted) throw new ToolCallCancelledBeforeExecutionError();
    try {
      // The Vision MCP subprocess opens the image from disk itself, so a local
      // path is resolved and confined before any upload happens: an
      // outside-workspace path is rejected here and the subprocess never runs.
      // URL sources skip this check - they are approval-gated above instead.
      const confinedPath = isLocalSource
        ? await this.resolveConfinedReadPath(imageSource)
        : imageSource;
      const visionArgs: Record<string, unknown> = { image_source: confinedPath };
      if (prompt) visionArgs["prompt"] = prompt;
      const mcpResult = await this.visionClient.callTool("image_analysis", visionArgs, this.signal);
      const text = unwrapVisionText(mcpResult);

      await this.connection.sessionUpdate({
        sessionId: this.sessionId,
        update: {
          sessionUpdate: "tool_call_update",
          toolCallId,
          status: "completed",
          content: [{ type: "content", content: { type: "text", text: boundCardText(text) } }],
          rawOutput: elideForPreview({ text }),
        },
      });
      return { content: text };
    } catch (err) {
      return this.operationFailure(toolCallId, err, (message) => `Error analyzing image: ${message}`);
    }
  }

  private async sessionMcpTool(
    toolCallId: string,
    toolName: string,
    args: Record<string, unknown>
  ): Promise<ToolResult> {
    await this.announceToolCall({
      sessionId: this.sessionId,
      update: {
        sessionUpdate: "tool_call",
        toolCallId,
        title: elideStringForPreview(toolName),
        kind: "other",
        status: "in_progress",
        locations: [],
        rawInput: elideForPreview(args),
      },
    });

    if (this.signal?.aborted) throw new ToolCallCancelledBeforeExecutionError();
    try {
      const mcpResult = await this.sessionMcpTools!.callTool(toolName, args, this.signal);
      const text = unwrapToolText(mcpResult);
      await this.connection.sessionUpdate({
        sessionId: this.sessionId,
        update: {
          sessionUpdate: "tool_call_update",
          toolCallId,
          status: "completed",
          content: [{ type: "content", content: { type: "text", text: boundCardText(text) } }],
          rawOutput: elideForPreview(mcpResult),
        },
      });
      return { content: text };
    } catch (err) {
      return this.operationFailure(toolCallId, err, (message) => `Error calling MCP tool ${toolName}: ${message}`);
    }
  }

  // ---------------------------------------------------------------------------
  // Notification helpers
  // ---------------------------------------------------------------------------

  /**
   * Request permission from the user based on the current session mode.
   *
   * Returns a result indicating whether to allow, reject, or cancel the operation,
   * or whether a transport error occurred.
   */
  private async maybeRequestPermission(args: {
    toolCallId: string;
    kind: "write" | "execute" | "fetch";
    rawInput: unknown;
    title: string;
    locations?: Array<{ path: string }>;
  }): Promise<PermissionDecision> {
    const mode = this.getMode();

    if (this.signal?.aborted) {
      return { type: "aborted" };
    }

    // bypass_permissions: allow everything without prompting
    if (mode === "bypass_permissions") {
      return { type: "allow" };
    }

    // accept_edits: allow writes without prompting, still prompt for commands
    if (mode === "accept_edits" && args.kind === "write") {
      return { type: "allow" };
    }

    // default mode (or accept_edits with execute): prompt for permission
    try {
      const permissionPromise = this.connection.requestPermission({
        sessionId: this.sessionId,
        toolCall: {
          toolCallId: args.toolCallId,
          title: args.title,
          kind: args.kind === "write" ? "edit" : args.kind,
          status: "pending",
          locations: args.locations ?? [],
          // Passed through verbatim: callers hand us the full payload so the
          // approval prompt shows exactly what will run. UI-card elision
          // happens on the sessionUpdate channel, never here.
          rawInput: args.rawInput,
        },
        options: [
          { kind: "allow_once", name: "Allow", optionId: "allow" },
          { kind: "reject_once", name: "Skip", optionId: "reject" },
        ],
      });

      if (!this.signal) {
        return this.permissionOutcome(await permissionPromise);
      }

      let abortHandler: (() => void) | undefined;
      const abortPromise = new Promise<"aborted">((resolve) => {
        abortHandler = () => resolve("aborted");
        this.signal!.addEventListener("abort", abortHandler, { once: true });
        if (this.signal!.aborted) abortHandler();
      });
      try {
        const outcome = await Promise.race([
          permissionPromise.then((response) => ({ kind: "response" as const, response })),
          abortPromise.then(() => ({ kind: "aborted" as const })),
        ]);
        if (outcome.kind === "aborted") {
          return { type: "aborted" };
        }
        return this.permissionOutcome(outcome.response);
      } finally {
        if (abortHandler) this.signal.removeEventListener("abort", abortHandler);
      }
    } catch (err) {
      // Transport failure: return error so caller can handle appropriately
      const message = err instanceof Error ? err.message : String(err);
      return { type: "error", message };
    }
  }

  private permissionOutcome(permissionResponse: {
    outcome: { outcome: string; optionId?: string };
  }): { type: "allow" } | { type: "reject" } | { type: "cancelled" } {
    if (permissionResponse?.outcome?.outcome === "cancelled") {
      return { type: "cancelled" };
    }
    return permissionResponse?.outcome?.outcome === "selected" &&
      permissionResponse.outcome.optionId === "allow"
      ? { type: "allow" }
      : { type: "reject" };
  }

  /**
   * Settle every non-"allow" permission outcome. Fails closed: `default`
   * catches any future outcome variant and rejects it rather than letting the
   * write/execute proceed. Messages match the previous per-branch handling.
   */
  private async permissionDenialResult(
    toolCallId: string,
    action: "Write" | "Edit" | "Command" | "URL read" | "Image analysis",
    permissionResult: Exclude<PermissionDecision, { type: "allow" }>
  ): Promise<ToolResult> {
    switch (permissionResult.type) {
      case "error": {
        const message = `Error requesting permission: ${permissionResult.message}`;
        await this.markFailed(toolCallId, message);
        return { content: message };
      }
      case "cancelled":
        await this.markFailed(toolCallId, "Cancelled by user.");
        return { content: `${action} cancelled by user.` };
      case "aborted":
        return this.notStarted(toolCallId, `${action} cancelled by turn.`);
      case "reject":
      default:
        await this.markFailed(toolCallId, "Rejected by user.");
        return { content: `${action} rejected by user.` };
    }
  }

  /** Mark an in-progress tool call as failed. */
  /**
   * A failure after the pending card was announced: close that card (a second
   * `tool_call` for the same id would leave the client two cards to
   * reconcile) and return the error text for the model.
   */
  private async announcedFailure(toolCallId: string, message: string): Promise<ToolResult> {
    await this.markFailed(toolCallId, message);
    return { content: message };
  }

  private async markFailed(toolCallId: string, message: string): Promise<void> {
    await this.connection.sessionUpdate({
      sessionId: this.sessionId,
      update: {
        sessionUpdate: "tool_call_update",
        toolCallId,
        status: "failed",
        rawOutput: elideForPreview({ error: message }),
      },
    });
  }

  /**
   * Shared abort outcome for write_file and edit_file: mark the call failed
   * and return the cancelled result. Callers still gate on
   * `this.signal?.aborted` so the check itself stays inline.
   */
  private async cancelledEditOutcome(toolCallId: string, content: string): Promise<ToolResult> {
    return this.notStarted(toolCallId, content);
  }

  /**
   * A card the client may already be showing must end failed. A turn abort
   * can reject that update; the not-started outcome still has to win so the
   * prompt loop can drop the call.
   */
  private async notStarted(toolCallId: string, content: string, cardMessage = "Cancelled by turn."): Promise<ToolResult> {
    try {
      await this.markFailed(toolCallId, cardMessage);
    } catch (cause) {
      if (!this.signal?.aborted) throw cause;
    }
    return { content, outcome: "not_started" };
  }

  /** An in-flight operation aborted by the turn. Content stays empty so history uses the interrupted marker instead of an I/O error. */
  private async operationFailure(
    toolCallId: string,
    err: unknown,
    format: (message: string) => string,
  ): Promise<ToolResult> {
    const message = err instanceof Error ? err.message : String(err);
    // Fetch and MCP abort with "This operation was aborted" or AbortError, not
    // only Node's "The operation was aborted". Any failure while the turn is
    // already aborted is the same unknown in-flight outcome.
    if (this.signal?.aborted || (err instanceof Error && err.name === "AbortError")) {
      try {
        await this.markFailed(toolCallId, "Cancelled by turn.");
      } catch (cause) {
        if (!this.signal?.aborted) throw cause;
      }
      return { content: "", outcome: "interrupted" };
    }
    await this.markFailed(toolCallId, message);
    return { content: format(message) };
  }

  /**
   * Emit a brand new failed tool_call (for situations where we never made it
   * to in_progress, e.g. invalid arguments / missing capabilities).
   */
  private async failedToolCall(
    toolCallId: string,
    toolName: string,
    rawInput: Record<string, unknown>,
    message: string
  ): Promise<void> {
    await this.connection.sessionUpdate({
      sessionId: this.sessionId,
      update: {
        sessionUpdate: "tool_call",
        toolCallId,
        title: elideStringForPreview(toolName),
        kind: "other",
        status: "failed",
        locations: [],
        rawInput: elideForPreview(rawInput),
        rawOutput: elideForPreview({ error: message }),
      },
    });
  }

  private async failAndReturn(
    toolCallId: string,
    toolName: string,
    args: Record<string, unknown>,
    message: string
  ): Promise<ToolResult> {
    await this.failedToolCall(toolCallId, toolName, args, message);
    return { content: message };
  }
}

/** Resolve the API key from env or stored credentials, throwing a clear error if missing. */
function requireResolvedApiKey(): string {
  const apiKey = resolveApiKey();
  if (!apiKey) {
    throw new Error(
      "No API key found. Set Z_AI_API_KEY, or run `glm-acp-agent --setup` to store one."
    );
  }
  return apiKey;
}

function formatSearchOutput(mcpResult: unknown): { output: string; resultCount: number } {
  const payload = unwrapMcpPayload(mcpResult);
  const results = isRecord(payload) && Array.isArray(payload["search_result"])
    ? payload["search_result"]
    : [];

  if (results.length === 0) {
    return {
      output: typeof payload === "string" && payload.length > 0 ? payload : "No results found.",
      resultCount: 0,
    };
  }

  const output = results
    .map((raw, i) => {
      const r = isRecord(raw) ? raw : {};
      const lines = [`[${i + 1}] ${stringValue(r["title"]) ?? "(no title)"}`];
      const link = stringValue(r["link"]);
      const media = stringValue(r["media"]);
      const publishDate = stringValue(r["publish_date"]);
      const content = stringValue(r["content"]);
      if (link) lines.push(`URL: ${link}`);
      if (media) lines.push(`Source: ${media}`);
      if (publishDate) lines.push(`Date: ${publishDate}`);
      if (content) lines.push(`Summary: ${content}`);
      return lines.join("\n");
    })
    .join("\n\n");

  return { output, resultCount: results.length };
}

function formatReaderOutput(mcpResult: unknown): {
  output: string;
  title?: string;
  resultUrl?: string;
} {
  const payload = unwrapMcpPayload(mcpResult);
  const result = isRecord(payload) && isRecord(payload["reader_result"])
    ? payload["reader_result"]
    : undefined;

  if (!result) {
    return {
      output: typeof payload === "string" && payload.length > 0 ? payload : "No content returned.",
    };
  }

  const title = stringValue(result["title"]);
  const resultUrl = stringValue(result["url"]);
  const description = stringValue(result["description"]);
  const content = stringValue(result["content"]);
  const lines: string[] = [];
  if (title) lines.push(`# ${title}`);
  if (resultUrl) lines.push(`URL: ${resultUrl}`);
  if (description) lines.push(`\n${description}`);
  if (content) lines.push(`\n${content}`);

  return { output: lines.join("\n") || "No content returned.", title, resultUrl };
}

function unwrapMcpPayload(mcpResult: unknown): unknown {
  if (!isRecord(mcpResult)) return mcpResult;
  const content = mcpResult["content"];
  if (!Array.isArray(content)) return mcpResult;

  const texts = content
    .map((entry) => {
      if (!isRecord(entry)) return undefined;
      const text = entry["text"];
      return typeof text === "string" ? text : undefined;
    })
    .filter((text): text is string => typeof text === "string");

  if (texts.length === 0) return mcpResult;
  if (texts.length === 1) return parseJsonIfPossible(texts[0]);
  return texts.join("\n");
}

function parseJsonIfPossible(text: string): unknown {
  try {
    return JSON.parse(text) as unknown;
  } catch {
    return text;
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function stringValue(value: unknown): string | undefined {
  return typeof value === "string" && value.length > 0 ? value : undefined;
}

async function mapWithConcurrency<T, R>(items: readonly T[], concurrency: number, mapper: (item: T) => Promise<R>): Promise<R[]> {
  const results = new Array<R>(items.length);
  let next = 0;
  const workers = Array.from({ length: Math.min(concurrency, items.length) }, async () => {
    while (true) {
      const index = next++;
      if (index >= items.length) return;
      results[index] = await mapper(items[index]!);
    }
  });
  await Promise.all(workers);
  return results;
}

function runShellCommand(
  command: string,
  cwd: string,
  signal?: AbortSignal,
  limits: CommandLimits = readCommandLimits(),
  processSupervisor: ProcessSupervisor | null = null
): Promise<ShellCommandResult> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new Error("The operation was aborted"));
      return;
    }
    const child = spawn("sh", ["-c", command], {
      cwd,
      // Run the shell in its own process group so that background processes
      // (nohup, disown, &) survive after the main sh -c exits and don't
      // receive signals aimed at this agent. The child must stay ref'd: while
      // the tool call is in flight it is real pending work, and an unref'd
      // child let the event loop drain mid-await whenever nothing else was
      // pending (#82). Combined with the post-"exit" stream destroy below,
      // daemons that inherit the pipes still can't keep this process alive
      // after the shell exits.
      detached: true,
      stdio: ["ignore", "pipe", "pipe"],
    });
    // Register synchronously, before any cancellation listener can observe
    // the command. A normal shell exit releases background descendants; an
    // aborted/timed-out command stays owned through TERM/KILL escalation.
    const managed = processSupervisor?.register(child) ?? null;
    const stdout: Buffer[] = [];
    const stderr: Buffer[] = [];
    let capturedBytes = 0;
    let outputTruncated = false;
    let settled = false;
    let abortRequested = false;
    let timedOut = false;
    let streamDestroyTimer: NodeJS.Timeout | undefined;

    const capture = (target: Buffer[], chunk: Buffer | Uint8Array) => {
      const buffer = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
      const remaining = limits.outputLimitBytes - capturedBytes;
      if (remaining <= 0) {
        if (buffer.length > 0) outputTruncated = true;
        return;
      }
      const bytes = Math.min(remaining, buffer.length);
      if (bytes > 0) {
        // Copy the retained prefix. A subarray would keep the entire incoming
        // chunk alive, allowing one noisy write to bypass the memory bound.
        target.push(Buffer.from(buffer.subarray(0, bytes)));
        capturedBytes += bytes;
      }
      if (bytes < buffer.length) outputTruncated = true;
    };

    const terminateAndEscalate = () => {
      if (managed) {
        void managed.terminate(abortRequested ? "abort" : "timeout");
        return;
      }
      terminateProcessTree(child);
      setTimeout(() => {
        if (!isProcessGroupAlive(child.pid)) return;
        terminateProcessTree(child, true);
      }, 250);
    };

    const onAbort = () => {
      if (settled) return;
      abortRequested = true;
      terminateAndEscalate();
    };
    const onTimeout = () => {
      if (settled) return;
      timedOut = true;
      terminateAndEscalate();
    };
    const cleanup = () => {
      if (timeoutTimer) clearTimeout(timeoutTimer);
      if (streamDestroyTimer) clearTimeout(streamDestroyTimer);
      signal?.removeEventListener("abort", onAbort);
    };

    const timeoutTimer = setTimeout(onTimeout, limits.timeoutMs);
    signal?.addEventListener("abort", onAbort, { once: true });
    if (signal?.aborted) onAbort();

    child.stdout.on("data", (chunk: Buffer) => capture(stdout, chunk));
    child.stderr.on("data", (chunk: Buffer) => capture(stderr, chunk));
    child.on("error", (err) => {
      if (settled) return;
      settled = true;
      cleanup();
      // A failed spawn owns no live group; release the registration so a later
      // runtime shutdown cannot wait on a child that never existed.
      managed?.releaseAfterNormalExit();
      reject(err);
    });
    child.on("exit", (_exitCode, exitSignal) => {
      // The shell is the command's foreground process. Once it exits normally,
      // only inherited pipes from intentionally backgrounded work may remain;
      // do not let the deadline kill that work during the short drain grace.
      clearTimeout(timeoutTimer);
      if (!abortRequested && !timedOut && exitSignal === null) managed?.releaseAfterNormalExit();
      // The shell exited. Normal commands will close their streams immediately,
      // firing "close" within milliseconds. For daemons that inherit stdio and
      // keep pipes open, forcefully destroy the streams after a brief grace
      // period so "close" fires and the Promise can resolve.
      streamDestroyTimer = setTimeout(() => {
        if (!settled) {
          child.stdout.destroy();
          child.stderr.destroy();
        }
      }, 50);
    });
    child.on("close", (exitCode, closeSignal) => {
      if (settled) return;
      settled = true;
      cleanup();
      resolve({
        stdout: decodeCapturedOutput(stdout),
        stderr: decodeCapturedOutput(stderr),
        exitCode,
        signal: closeSignal,
        outputTruncated,
        timedOut,
        aborted: abortRequested,
      });
    });
  });
}

export function isProcessGroupAlive(pid: number | undefined): boolean {
  if (!pid) return false;
  if (process.platform === "win32") {
    // No POSIX process groups here: keep the previous behavior of leaving the
    // escalation timer armed (taskkill on a dead pid fails harmlessly).
    return true;
  }
  try {
    process.kill(-pid, 0);
    return true;
  } catch (err) {
    // ESRCH: the process group no longer exists. EPERM: it exists but is owned
    // by another user — still alive, so leave escalation armed.
    return (err as NodeJS.ErrnoException).code !== "ESRCH";
  }
}

interface ShellCommandResult {
  stdout: string;
  stderr: string;
  exitCode: number | null;
  signal: NodeJS.Signals | null;
  outputTruncated: boolean;
  timedOut: boolean;
  aborted: boolean;
}

function terminateProcessTree(child: ReturnType<typeof spawn>, force = false): void {
  if (!child.pid) return;
  const signal: NodeJS.Signals = force ? "SIGKILL" : "SIGTERM";
  if (process.platform === "win32") {
    const killer = spawn("taskkill", ["/pid", String(child.pid), "/t", "/f"], {
      stdio: "ignore",
      windowsHide: true,
    });
    killer.on("error", () => {
      try {
        child.kill(signal);
      } catch {
        /* already exited */
      }
    });
    killer.unref();
    return;
  }

  try {
    // detached=true makes the shell the process-group leader. A negative PID
    // targets the whole group, including foreground descendants.
    process.kill(-child.pid, signal);
  } catch {
    // The shell may have exited between the abort event and this call. Fall
    // back to the direct child so the cancellation still settles promptly.
    try {
      child.kill(signal);
    } catch {
      /* already exited */
    }
  }
}

function formatCommandOutput(result: {
  stdout: string;
  stderr: string;
  exitCode: number | null;
  signal: NodeJS.Signals | null;
  outputTruncated?: boolean;
  timedOut?: boolean;
}, limits?: CommandLimits): string {
  const lines = [`Exit code: ${result.exitCode ?? "unknown"}`];
  if (result.signal) lines.push(`Signal: ${result.signal}`);
  if (result.timedOut && limits) lines.push(`Command timed out after ${limits.timeoutMs} ms.`);
  if (result.outputTruncated && limits) {
    lines.push(`Output truncated: command output exceeded ${limits.outputLimitBytes} bytes.`);
  }
  lines.push("", "STDOUT:", result.stdout.length > 0 ? result.stdout : "(empty)");
  lines.push("", "STDERR:", result.stderr.length > 0 ? result.stderr : "(empty)");
  return lines.join("\n");
}

/**
 * Decode captured bytes without allowing malformed or partial UTF-8 to turn
 * into a replacement character that is larger than the bytes we retained.
 * Invalid bytes are discarded; valid UTF-8 sequences are copied unchanged.
 */
function decodeCapturedOutput(chunks: Buffer[]): string {
  const bytes = Buffer.concat(chunks);
  const valid: number[] = [];
  let index = 0;
  while (index < bytes.length) {
    const first = bytes[index]!;
    let length = 0;
    if (first <= 0x7f) {
      length = 1;
    } else if (first >= 0xc2 && first <= 0xdf) {
      length = validUtf8Continuation(bytes, index, 2) ? 2 : 0;
    } else if (first === 0xe0) {
      length = validUtf8Continuation(bytes, index, 3, 0xa0) ? 3 : 0;
    } else if (first >= 0xe1 && first <= 0xec) {
      length = validUtf8Continuation(bytes, index, 3) ? 3 : 0;
    } else if (first === 0xed) {
      length = validUtf8Continuation(bytes, index, 3, undefined, 0x9f) ? 3 : 0;
    } else if (first >= 0xee && first <= 0xef) {
      length = validUtf8Continuation(bytes, index, 3) ? 3 : 0;
    } else if (first === 0xf0) {
      length = validUtf8Continuation(bytes, index, 4, 0x90) ? 4 : 0;
    } else if (first >= 0xf1 && first <= 0xf3) {
      length = validUtf8Continuation(bytes, index, 4) ? 4 : 0;
    } else if (first === 0xf4) {
      length = validUtf8Continuation(bytes, index, 4, undefined, 0x8f) ? 4 : 0;
    }

    if (length > 0) {
      for (let offset = 0; offset < length; offset++) valid.push(bytes[index + offset]!);
      index += length;
    } else {
      index++;
    }
  }
  return Buffer.from(valid).toString("utf8");
}

function validUtf8Continuation(
  bytes: Buffer,
  start: number,
  length: number,
  minimumSecond?: number,
  maximumSecond?: number
): boolean {
  if (start + length > bytes.length) return false;
  const second = bytes[start + 1]!;
  if (minimumSecond !== undefined && second < minimumSecond) return false;
  if (maximumSecond !== undefined && second > maximumSecond) return false;
  if (second < 0x80 || second > 0xbf) return false;
  for (let offset = 2; offset < length; offset++) {
    const value = bytes[start + offset]!;
    if (value < 0x80 || value > 0xbf) return false;
  }
  return true;
}

function unwrapVisionText(mcpResult: unknown): string {
  if (!isRecord(mcpResult)) return typeof mcpResult === "string" ? mcpResult : "";
  const content = mcpResult["content"];
  if (Array.isArray(content)) {
    const texts = content
      .map((entry) => (isRecord(entry) && typeof entry["text"] === "string" ? (entry["text"] as string) : ""))
      .filter((s) => s.length > 0);
    if (texts.length > 0) return texts.join("\n");
  }
  return JSON.stringify(mcpResult);
}

function unwrapToolText(mcpResult: unknown): string {
  if (typeof mcpResult === "string") return mcpResult;
  if (isRecord(mcpResult)) {
    const content = mcpResult["content"];
    if (Array.isArray(content)) {
      const texts = content
        .map((entry) => (isRecord(entry) && typeof entry["text"] === "string" ? (entry["text"] as string) : ""))
        .filter((s) => s.length > 0);
      if (texts.length > 0) return texts.join("\n");
    }
  }
  return JSON.stringify(mcpResult);
}
