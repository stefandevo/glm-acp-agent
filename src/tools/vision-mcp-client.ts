import { spawnSync as nodeSpawnSync, type ChildProcessWithoutNullStreams } from "node:child_process";
import { resolveModelBaseUrl, resolveVision } from "../llm/coding-plan-region.js";
import { remapArguments, resolveToolName, type DiscoveredTool } from "./mcp-arg-remap.js";
import {
  collectToolPages,
  assertValidToolPage,
  DEFAULT_MCP_MAX_PAGES,
  DEFAULT_MCP_MAX_SCHEMA_BYTES,
  DEFAULT_MCP_MAX_TOOLS,
} from "./mcp-pagination.js";
import { exceedsMcpResponseLimit } from "./mcp-response-limit.js";

const MCP_PROTOCOL_VERSION = "2025-06-18";
const DEFAULT_INITIALIZATION_TIMEOUT_MS = 30_000;
const DEFAULT_REQUEST_TIMEOUT_MS = 120_000;
const CHILD_TERM_GRACE_MS = 250;
const CHILD_KILL_SETTLE_MS = 500;
const STDERR_TAIL_LIMIT = 16_384;
const VISION_ENDPOINT_OVERRIDES = [
  "Z_AI_BASE_URL",
  "Z_AI_API_BASE",
  "Z_AI_API_URL",
  "ZHIPUAI_BASE_URL",
  "ZHIPU_API_BASE",
  "OPENAI_BASE_URL",
  "OPENAI_API_BASE",
  "ACP_GLM_BASE_URL",
  "ACP_GLM_REGION",
  "HTTP_PROXY",
  "HTTPS_PROXY",
  "ALL_PROXY",
  "http_proxy",
  "https_proxy",
  "all_proxy",
];

/** The vision child gets the selected mode and key, not a parent endpoint override. */
export function visionChildEnvironment(
  parent: NodeJS.ProcessEnv,
  apiKey: string,
  mode: string | undefined,
): NodeJS.ProcessEnv {
  resolveModelBaseUrl(parent);
  const resolved = mode ?? resolveVision(parent).mode;
  if (!resolved) {
    throw new Error("Vision MCP requires the selected Coding Plan region. It does not default to another region's mode.");
  }
  const env: NodeJS.ProcessEnv = { ...parent };
  for (const name of VISION_ENDPOINT_OVERRIDES) delete env[name];
  env["Z_AI_API_KEY"] = apiKey;
  env["Z_AI_MODE"] = resolved;
  return env;
}

export interface VisionMcpClient {
  callTool(toolName: string, args: Record<string, unknown>, signal?: AbortSignal): Promise<unknown>;
  dispose(): Promise<void>;
}

export interface StdioVisionMcpClientOptions {
  apiKey: string;
  /** Official platform switch. China Coding Plan is ZHIPU; Z.ai Coding Plan is ZAI. */
  mode?: "ZHIPU" | "ZAI";
  /** Test-only package spec. Production never spawns this package. */
  packageSpec?: string;
  /** Maximum time for Vision MCP initialization and tool discovery. */
  initializationTimeoutMs?: number;
  /** Maximum time for an individual Vision MCP request. */
  requestTimeoutMs?: number;
  maxPages?: number;
  maxTools?: number;
  maxSchemaBytes?: number;
  /** Platform override for tests. */
  platform?: NodeJS.Platform;
  /** Windows command interpreter override for tests. */
  comSpec?: string;
  /** Windows process-tree terminator override for tests. */
  killProcessTree?: (pid: number) => boolean;
  /** Override the spawn function for tests. */
  spawn?: (command: string, args: string[], options: { env: NodeJS.ProcessEnv; windowsHide?: boolean }) => ChildProcessWithoutNullStreams;
}

interface PendingRequest {
  resolve: (value: unknown) => void;
  reject: (reason: Error) => void;
  method: string;
}

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function closeChildPipes(child: ChildProcessWithoutNullStreams): void {
  for (const stream of [child.stdin, child.stdout, child.stderr]) {
    try { stream.destroy(); } catch { /* already closed */ }
  }
}

export class StdioVisionMcpClient implements VisionMcpClient {
  private child: ChildProcessWithoutNullStreams | null = null;
  private initialized: Promise<void> | null = null;
  private initializingChild: ChildProcessWithoutNullStreams | null = null;
  private initializationWaiters = 0;
  private nextId = 1;
  private pending = new Map<number, PendingRequest>();
  private buffer = "";
  private exited = false;
  private exitReason: string | null = null;
  private disposed = false;
  private discoveredTools: DiscoveredTool[] = [];
  private stderrTail = "";

  constructor(private opts: StdioVisionMcpClientOptions) {}

  async callTool(toolName: string, args: Record<string, unknown>, signal?: AbortSignal): Promise<unknown> {
    if (signal?.aborted) throw new Error("Vision MCP call cancelled");
    const initialization = this.ensureInitialized();
    const waitingForInitialization = this.initializingChild !== null;
    if (waitingForInitialization) this.initializationWaiters += 1;
    try {
      await waitForAbort(initialization, signal, "Vision MCP call cancelled");
    } catch (err) {
      const child = this.initializingChild;
      if (signal?.aborted && waitingForInitialization && this.initializationWaiters === 1 && child) {
        this.failConnection(new Error("initialization aborted"), child, true);
      }
      throw err;
    } finally {
      if (waitingForInitialization) this.initializationWaiters -= 1;
    }
    return this.callToolInternal(toolName, args, signal);
  }

  private async callToolInternal(toolName: string, args: Record<string, unknown>, signal?: AbortSignal): Promise<unknown> {
    const { name: resolvedName, args: remappedArgs } = this.resolveAndRemap(toolName, args);
    try {
      return await this.request("tools/call", { name: resolvedName, arguments: remappedArgs }, `Vision MCP ${toolName}`, signal);
    } catch (err) {
      if (!isVisionRetryableError(err)) throw err;
      await this.rediscoverTools(signal);
      const { name: resolvedName2, args: remappedArgs2 } = this.resolveAndRemap(toolName, args);
      return this.request("tools/call", { name: resolvedName2, arguments: remappedArgs2 }, `Vision MCP ${toolName}`, signal);
    }
  }

  private resolveAndRemap(toolName: string, args: Record<string, unknown>): { name: string; args: Record<string, unknown> } {
    const toolNames = this.discoveredTools.map((t) => t.name);
    const resolvedName = resolveToolName(toolName, toolNames, "@z_ai/mcp-server");
    const toolSchema = this.discoveredTools.find((t) => t.name === resolvedName);
    return { name: resolvedName, args: remapArguments(args, toolSchema?.properties ?? []) };
  }

  private async rediscoverTools(signal?: AbortSignal, timeoutMs?: number): Promise<void> {
    const deadline = timeoutMs === undefined ? undefined : Date.now() + timeoutMs;
    const rawTools = await collectToolPages({
      signal: signal ?? new AbortController().signal,
      maxPages: this.opts.maxPages ?? DEFAULT_MCP_MAX_PAGES,
      maxTools: this.opts.maxTools ?? DEFAULT_MCP_MAX_TOOLS,
      maxSchemaBytes: this.opts.maxSchemaBytes ?? DEFAULT_MCP_MAX_SCHEMA_BYTES,
      requestPage: async (cursor, pageSignal) => {
        const remaining = deadline === undefined ? undefined : Math.max(1, deadline - Date.now());
        const result = await this.request(
          "tools/list",
          cursor === undefined ? {} : { cursor },
          "Vision MCP tools/list",
          pageSignal,
          remaining,
        );
        return parseToolPage(result);
      },
    });
    const tools = rawTools.map((tool) => ({
      name: tool.name,
      properties: tool.inputSchema?.properties ? Object.keys(tool.inputSchema.properties) : [],
    }));
    assertUniqueToolNames(tools);
    this.discoveredTools = tools;
  }

  async dispose(): Promise<void> {
    const child = this.child;
    this.disposed = true;
    this.child = null;
    this.initialized = null;
    this.initializingChild = null;
    this.discoveredTools = [];
    this.exited = true;
    this.exitReason = "client disposed";
    this.rejectAllPending(new Error("cancelled (client disposed)"));
    if (child) {
      await this.terminateChildAndWait(child);
    }
  }

  private ensureInitialized(): Promise<void> {
    if (this.disposed) throw new Error("Vision MCP client disposed");
    if (this.initialized && this.child && !this.exited) return this.initialized;
    const initialization = this.startAndInitialize();
    this.initialized = initialization;
    void initialization.catch(() => {
      if (this.initialized === initialization) this.initialized = null;
    });
    return initialization;
  }

  private async startAndInitialize(): Promise<void> {
    if (this.opts.spawn === undefined) {
      throw new Error(
        "Vision MCP is disabled. @z_ai/mcp-server is not pinned to a verified release, so a floating package is not started.",
      );
    }
    const packageSpec = this.opts.packageSpec ?? "test-local@0.0.0";
    const spawnFn = this.opts.spawn;
    const platform = this.opts.platform ?? process.platform;
    const isWindows = platform === "win32";
    if (isWindows && !isSafeNpmPackageSpec(packageSpec)) {
      throw new Error(`Vision MCP startup failed: unsafe npm package spec for Windows: ${packageSpec}`);
    }
    const command = isWindows ? (this.opts.comSpec ?? process.env.ComSpec ?? "cmd.exe") : "npx";
    const args = isWindows
      ? ["/d", "/s", "/c", "npx", "-y", packageSpec]
      : ["-y", packageSpec];
    this.exited = false;
    this.exitReason = null;
    this.buffer = "";
    this.stderrTail = "";
    let child: ChildProcessWithoutNullStreams;
    try {
      child = spawnFn(command, args, {
        env: visionChildEnvironment(process.env, this.opts.apiKey, this.opts.mode),
        windowsHide: true,
      });
    } catch (err) {
      const code = (err as { code?: string }).code;
      if (code === "ENOENT") {
        throw new Error("Vision MCP startup failed: `npx` not found on PATH. Install Node.js / npm 9+ and ensure `npx` is available.", {
          cause: err,
        });
      }
      throw new Error(`Vision MCP startup failed: ${(err as Error).message}`, {
        cause: err,
      });
    }
    this.child = child;
    this.initializingChild = child;
    // Keep owning pipe errors through teardown, including late EPIPE events.
    child.stdin.on("error", (err) => {
      this.failConnection(new Error(`stdin error: ${err.message}`, { cause: err }), child, true);
    });
    child.stdout.setEncoding("utf8");
    child.stdout.on("data", (chunk: string) => {
      if (this.child === child) this.handleStdout(chunk);
    });
    child.stderr.setEncoding("utf8");
    child.stderr.on("data", (chunk: string) => {
      if (this.child === child) this.handleStderr(chunk);
    });
    child.on("exit", (code, sig) => {
      const reason = `exit code=${code} signal=${sig ?? "(none)"}`;
      this.failConnection(new Error(`server exited (${reason}).`), child, false);
    });
    child.on("error", (err) => {
      const startupError = (err as NodeJS.ErrnoException).code === "ENOENT"
        ? new Error("Vision MCP startup failed: could not launch npx. Ensure Node.js/npm are installed and npx is on PATH.", { cause: err })
        : new Error(`Vision MCP startup failed: ${err.message}`, { cause: err });
      this.failConnection(startupError, child, true);
    });

    const initializationTimeoutMs = this.opts.initializationTimeoutMs ?? DEFAULT_INITIALIZATION_TIMEOUT_MS;
    const deadline = Date.now() + initializationTimeoutMs;
    const remaining = () => Math.max(1, deadline - Date.now());
    try {
      await this.request("initialize", {
        protocolVersion: MCP_PROTOCOL_VERSION,
        capabilities: {},
        clientInfo: { name: "glm-acp-agent", version: "1.0.0" },
      }, "Vision MCP initialize", undefined, remaining());
      this.send({ jsonrpc: "2.0", method: "notifications/initialized" });
      await this.rediscoverTools(undefined, remaining());
      if (this.initializingChild === child) this.initializingChild = null;
    } catch (err) {
      this.failConnection(err instanceof Error ? err : new Error(String(err)), child, true);
      throw err;
    }
  }

  private request(
    method: string,
    params: Record<string, unknown>,
    label: string,
    signal?: AbortSignal,
    timeoutMs = this.opts.requestTimeoutMs ?? DEFAULT_REQUEST_TIMEOUT_MS,
  ): Promise<unknown> {
    return new Promise((resolve, reject) => {
      const id = this.nextId++;
      let settled = false;
      const onAbort = () => {
        const pending = this.pending.get(id);
        if (pending) {
          this.pending.delete(id);
          pending.reject(new Error("aborted"));
        }
      };
      const cleanup = () => {
        if (timer) clearTimeout(timer);
        signal?.removeEventListener("abort", onAbort);
      };
      const settle = (fn: (value: unknown) => void, value: unknown) => {
        if (settled) return;
        settled = true;
        cleanup();
        fn(value);
      };
      this.pending.set(id, {
        method: label,
        resolve: (value) => settle(resolve, value),
        reject: (err) => settle(reject, new Error(`${label} failed: ${this.withStderr(err.message)}`)),
      });
      const timer = setTimeout(() => {
        const pending = this.pending.get(id);
        if (!pending) return;
        const timeout = new Error(`request timed out after ${timeoutMs}ms`);
        const child = this.child;
        if (child) {
          this.failConnection(timeout, child, true);
          return;
        }
        this.pending.delete(id);
        pending.reject(timeout);
      }, timeoutMs);
      signal?.addEventListener("abort", onAbort, { once: true });
      if (signal?.aborted) {
        onAbort();
        return;
      }
      try {
        this.send({ jsonrpc: "2.0", id, method, params });
      } catch (err) {
        const pending = this.pending.get(id);
        this.pending.delete(id);
        pending?.reject(err instanceof Error ? err : new Error(String(err)));
      }
    });
  }

  private rejectAllPending(error: Error): void {
    const pending = [...this.pending.values()];
    this.pending.clear();
    for (const request of pending) request.reject(error);
  }

  private failConnection(error: Error, child: ChildProcessWithoutNullStreams, kill: boolean): void {
    if (this.child !== child || this.exited) return;
    this.child = null;
    if (this.initializingChild === child) this.initializingChild = null;
    this.exited = true;
    this.exitReason = error.message;
    this.initialized = null;
    this.buffer = "";
    this.rejectAllPending(error);
    if (kill) {
      this.terminateChild(child);
    }
  }

  private terminateChild(child: ChildProcessWithoutNullStreams): void {
    void this.terminateChildAndWait(child).catch(() => undefined);
  }

  private async terminateChildAndWait(child: ChildProcessWithoutNullStreams): Promise<void> {
    if (child.exitCode !== null) {
      closeChildPipes(child);
      return;
    }
    let settled = false;
    let resolveExit!: () => void;
    const exited = new Promise<void>((resolve) => { resolveExit = resolve; });
    const onExit = () => {
      if (settled) return;
      settled = true;
      resolveExit();
    };
    child.once("exit", onExit);
    child.once("close", onExit);
    child.once("error", onExit);
    closeChildPipes(child);
    if (this.sendChildSignal(child, "SIGTERM")) settled = true;
    await Promise.race([exited, delay(CHILD_TERM_GRACE_MS)]);
    if (!settled) {
      this.sendChildSignal(child, "SIGKILL");
      await Promise.race([exited, delay(CHILD_KILL_SETTLE_MS)]);
    }
    child.removeListener("exit", onExit);
    child.removeListener("close", onExit);
    child.removeListener("error", onExit);
    closeChildPipes(child);
    if (!settled) throw new Error("Vision MCP child process did not exit after termination");
  }

  private sendChildSignal(child: ChildProcessWithoutNullStreams, signal: NodeJS.Signals): boolean {
    const platform = this.opts.platform ?? process.platform;
    if (platform === "win32" && child.pid && child.exitCode === null && (!this.opts.spawn || this.opts.killProcessTree)) {
      try {
        const killed = this.opts.killProcessTree
            ? this.opts.killProcessTree(child.pid)
            : nodeSpawnSync("taskkill", ["/pid", String(child.pid), "/t", "/f"], {
                stdio: "ignore",
                windowsHide: true,
              }).status === 0;
        if (killed) return true;
      } catch {
        // fall back to the direct child below
      }
    }
    try {
      child.kill(signal);
    } catch {
      // ignore
    }
    return false;
  }

  private handleStderr(chunk: string): void {
    const tail = chunk.length >= STDERR_TAIL_LIMIT ? chunk.slice(-STDERR_TAIL_LIMIT) : this.stderrTail + chunk;
    this.stderrTail = tail.slice(-STDERR_TAIL_LIMIT);
  }

  private withStderr(message: string): string {
    let stderr = this.stderrTail.trim();
    if (this.opts.apiKey) stderr = stderr.split(this.opts.apiKey).join("[REDACTED]");
    stderr = stderr.replace(/\s+/g, " ").slice(-2_000);
    return stderr ? `${message}; stderr: ${stderr}` : message;
  }

  private send(message: Record<string, unknown>): void {
    if (!this.child || this.exited) {
      throw new Error(`Vision MCP server is not running${this.exitReason ? ` (${this.exitReason})` : ""}.`);
    }
    this.child.stdin.write(JSON.stringify(message) + "\n");
  }

  private handleStdout(chunk: string): void {
    this.buffer += chunk;
    let idx: number;
    while ((idx = this.buffer.indexOf("\n")) !== -1) {
      const raw = this.buffer.slice(0, idx);
      if (exceedsMcpResponseLimit(raw)) {
        const child = this.child;
        if (child) this.failConnection(new Error("Vision MCP response exceeds byte limit"), child, true);
        return;
      }
      this.buffer = this.buffer.slice(idx + 1);
      const line = raw.trim();
      if (!line) continue;
      let decoded: unknown;
      try {
        decoded = JSON.parse(line);
      } catch {
        continue;
      }
      if (decoded === null || typeof decoded !== "object" || Array.isArray(decoded)) continue;
      const parsed = decoded as { jsonrpc?: string; id?: number; result?: unknown; error?: { code?: string | number; message?: string } };
      if (typeof parsed.id !== "number" || !Number.isFinite(parsed.id)) continue;
      if (parsed.jsonrpc !== undefined && parsed.jsonrpc !== "2.0") continue;
      if (Object.hasOwn(parsed, "result") === Object.hasOwn(parsed, "error")) continue;
      const error = parsed.error;
      if (Object.hasOwn(parsed, "error")) {
        if (error === null || typeof error !== "object" || Array.isArray(error)) continue;
        // An error object without a usable message or code would reject the
        // call with a garbage message; skip it so the valid reply settles.
        const hasUsableMessage = typeof error.message === "string";
        const hasUsableCode = typeof error.code === "string" || typeof error.code === "number";
        if (!hasUsableMessage && !hasUsableCode) continue;
      }
      const pending = this.pending.get(parsed.id);
      if (!pending) continue;
      this.pending.delete(parsed.id);
      if (parsed.error) {
        pending.reject(new Error(parsed.error.message ?? `code ${parsed.error.code ?? "?"}`));
      } else {
        pending.resolve(parsed.result);
      }
    }
    if (exceedsMcpResponseLimit(this.buffer)) {
      const child = this.child;
      if (child) this.failConnection(new Error("Vision MCP response exceeds byte limit"), child, true);
    }
  }
}

function waitForAbort<T>(promise: Promise<T>, signal: AbortSignal | undefined, message: string): Promise<T> {
  if (!signal) return promise;
  if (signal.aborted) return Promise.reject(new Error(message));
  return new Promise<T>((resolve, reject) => {
    let settled = false;
    const cleanup = () => signal.removeEventListener("abort", onAbort);
    const onAbort = () => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(new Error(message));
    };
    signal.addEventListener("abort", onAbort, { once: true });
    promise.then(
      (value) => {
        if (settled) return;
        settled = true;
        cleanup();
        resolve(value);
      },
      (error) => {
        if (settled) return;
        settled = true;
        cleanup();
        reject(error);
      },
    );
  });
}

function isSafeNpmPackageSpec(packageSpec: string): boolean {
  return /^(?:@[a-z0-9._-]+\/)?[a-z0-9._-]+(?:@[a-z0-9._-]+)?$/i.test(packageSpec);
}

interface RawVisionTool {
  name: string;
  inputSchema?: { properties?: Record<string, unknown> };
  [key: string]: unknown;
}

function parseToolPage(result: unknown): { tools: RawVisionTool[]; nextCursor?: string | null } {
  assertValidToolPage(result);
  const record = result as Record<string, unknown>;
  const tools = Array.isArray(record.tools)
    ? record.tools.filter((tool): tool is RawVisionTool =>
        Boolean(tool) && typeof tool === "object" && typeof (tool as Record<string, unknown>).name === "string"
      )
    : [];
  const nextCursor = record.nextCursor;
  return {
    tools,
    nextCursor: nextCursor === undefined || nextCursor === null || typeof nextCursor === "string"
      ? nextCursor
      : nextCursor as never,
  };
}

function assertUniqueToolNames(tools: DiscoveredTool[]): void {
  const seen = new Set<string>();
  for (const tool of tools) {
    if (seen.has(tool.name)) {
      throw new Error(`Vision MCP returned duplicate tool name "${tool.name}"`);
    }
    seen.add(tool.name);
  }
}

function isVisionRetryableError(error: unknown): boolean {
  if (!(error instanceof Error)) return false;
  const msg = error.message.toLowerCase();
  if (/-32601/.test(msg)) return true;
  if (/tool.*not.*found|not.*found.*tool|unknown.*tool/.test(msg)) return true;
  return false;
}
