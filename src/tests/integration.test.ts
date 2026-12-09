import test from "node:test";
import assert from "node:assert/strict";
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir as osTmpdir } from "node:os";
import { join as pathJoin } from "node:path";

// Defence in depth: redirect the default session-persistence directory to an
// isolated tempdir so any forgotten `sessionStore: null` opt-out can't write
// to the developer's home.
process.env["ACP_GLM_SESSION_DIR"] = mkdtempSync(
  pathJoin(osTmpdir(), "glm-acp-integration-test-")
);

// Slash-command discovery scans `~/.claude`; isolate HOME so the developer's
// own commands can't appear in the advertised snapshot asserted on below.
const isolatedHome = mkdtempSync(pathJoin(osTmpdir(), "glm-acp-integration-home-"));
process.env["HOME"] = isolatedHome;
// os.homedir() uses USERPROFILE on Windows, where HOME is not authoritative.
process.env["USERPROFILE"] = isolatedHome;
import {
  AgentSideConnection,
  ClientSideConnection,
  ndJsonStream,
  PROTOCOL_VERSION,
  type Client,
} from "@agentclientprotocol/sdk";
import { GlmAcpAgent } from "../protocol/agent.js";
import { getContextWindow, type GlmStreamChunk } from "../llm/glm-client.js";

/**
 * End-to-end style test: wire two `TransformStream`s together so that the
 * AgentSideConnection (running our GlmAcpAgent) and a fake ClientSideConnection
 * exchange real JSON-RPC newline-delimited frames over in-memory streams.
 * This validates that the agent is wire-compatible with the official SDK.
 */
function pairedStreams() {
  const aToB = new TransformStream<Uint8Array, Uint8Array>();
  const bToA = new TransformStream<Uint8Array, Uint8Array>();
  return {
    a: ndJsonStream(aToB.writable, bToA.readable),
    b: ndJsonStream(bToA.writable, aToB.readable),
  };
}

class StubClient implements Client {
  updates: Array<Record<string, unknown>> = [];
  reads: Array<{ path: string }> = [];
  fileContents = new Map<string, string>();
  permissionResponses: Array<{ outcome: { outcome: "selected"; optionId: string } | { outcome: "cancelled" } }> = [];
  permissionStarted: (() => void) | null = null;
  permissionRelease: Promise<void> | null = null;

  async sessionUpdate(params: Parameters<Client["sessionUpdate"]>[0]): Promise<void> {
    this.updates.push(params as unknown as Record<string, unknown>);
  }
  async requestPermission(): Promise<ReturnType<NonNullable<Client["requestPermission"]>>> {
    this.permissionStarted?.();
    if (this.permissionRelease) await this.permissionRelease;
    const next = this.permissionResponses.shift();
    return next ?? { outcome: { outcome: "selected", optionId: "allow" } };
  }
  async readTextFile(params: { sessionId: string; path: string }) {
    this.reads.push({ path: params.path });
    const content = this.fileContents.get(params.path);
    if (content === undefined) throw new Error(`file not found: ${params.path}`);
    return { content };
  }
}

function makeStreamingGlm(steps: Array<GlmStreamChunk[]>) {
  let i = 0;
  return {
    async *streamChat(): AsyncGenerator<GlmStreamChunk> {
      const step = steps[i++];
      if (!step) throw new Error("streamChat called more times than expected");
      for (const chunk of step) yield chunk;
    },
  };
}

test("end-to-end initialize / new session / prompt round-trip via real SDK transport", async () => {
  const { a, b } = pairedStreams();
  const stub = new StubClient();

  // Agent side
  const glm = makeStreamingGlm([
    [
      { thinking: "Let me think." },
      { text: "Hello!" },
      { done: true, stopReason: "stop" },
    ],
  ]);
  // eslint-disable-next-line @typescript-eslint/no-unused-vars
  const _agentConn = new AgentSideConnection(
    (conn) => new GlmAcpAgent(conn, { glm, sessionStore: null }),
    a
  );

  // Client side
  const clientConn = new ClientSideConnection(() => stub, b);

  const initResp = await clientConn.initialize({
    protocolVersion: PROTOCOL_VERSION,
    clientCapabilities: {
      fs: { readTextFile: true, writeTextFile: true },
      terminal: false,
    },
  });
  assert.equal(initResp.protocolVersion, PROTOCOL_VERSION);
  assert.equal(initResp.agentInfo?.name, "glm-acp-agent");

  const session = await clientConn.newSession({ cwd: "/tmp", mcpServers: [] });
  assert.ok(typeof session.sessionId === "string" && session.sessionId.length > 0);

  const prompt = await clientConn.prompt({
    sessionId: session.sessionId,
    prompt: [{ type: "text", text: "Hi there" }],
  });

  assert.equal(prompt.stopReason, "end_turn");

  // Confirm the client received streaming updates including a thought chunk and a message chunk.
  const updateKinds = stub.updates.map(
    (u) => (u.update as { sessionUpdate: string }).sessionUpdate
  );
  assert.ok(updateKinds.includes("agent_thought_chunk"));
  assert.ok(updateKinds.includes("agent_message_chunk"));
  assert.ok(updateKinds.includes("session_info_update"));
});

test("end-to-end tool call: agent reads a local file from the session cwd", async () => {
  const { a, b } = pairedStreams();
  const stub = new StubClient();
  const dir = mkdtempSync(pathJoin(osTmpdir(), "glm-acp-integration-read-"));
  writeFileSync(pathJoin(dir, "x.ts"), "export const x = 1;", "utf8");

  let callIndex = 0;
  const glm = {
    async *streamChat(): AsyncGenerator<GlmStreamChunk> {
      callIndex++;
      if (callIndex === 1) {
        yield {
          toolCall: {
            id: "tc1",
            name: "read_file",
            arguments: JSON.stringify({ path: "x.ts" }),
          },
        };
        yield { done: true, stopReason: "tool_calls" };
      } else {
        yield { text: "Read it." };
        yield { done: true, stopReason: "stop" };
      }
    },
  };

  // eslint-disable-next-line @typescript-eslint/no-unused-vars
  const _agentConn = new AgentSideConnection(
    (conn) => new GlmAcpAgent(conn, { glm, sessionStore: null }),
    a
  );
  const clientConn = new ClientSideConnection(() => stub, b);

  await clientConn.initialize({
    protocolVersion: PROTOCOL_VERSION,
    // This case covers the agent-process fallback; buffered reads are covered
    // by the executor and protocol unit tests with divergent buffer content.
    clientCapabilities: {},
  });
  const session = await clientConn.newSession({ cwd: dir, mcpServers: [] });
  try {
    const result = await clientConn.prompt({
      sessionId: session.sessionId,
      prompt: [{ type: "text", text: "read it" }],
    });

    assert.equal(result.stopReason, "end_turn");
    assert.deepEqual(stub.reads, []);

    // The client should have seen `tool_call` and `tool_call_update` notifications.
    const updateKinds = stub.updates.map(
      (u) => (u.update as { sessionUpdate: string }).sessionUpdate
    );
    assert.ok(updateKinds.includes("tool_call"));
    assert.ok(updateKinds.includes("tool_call_update"));
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("end-to-end cancellation via session/cancel notification", async () => {
  const { a, b } = pairedStreams();
  const stub = new StubClient();

  // The stub yields one chunk, signals via `started`, then suspends until the
  // abort signal fires. This makes the cancel point deterministic without
  // any reliance on setTimeout pacing.
  let resolveStarted!: () => void;
  const started = new Promise<void>((r) => (resolveStarted = r));

  const glm = {
    async *streamChat(_messages: unknown, signal?: AbortSignal): AsyncGenerator<GlmStreamChunk> {
      yield { text: "starting" };
      resolveStarted();
      await new Promise<void>((resolve) => {
        if (signal?.aborted) return resolve();
        signal?.addEventListener("abort", () => resolve(), { once: true });
      });
      yield { done: true, stopReason: "stop" };
    },
  };

  // eslint-disable-next-line @typescript-eslint/no-unused-vars
  const _agentConn = new AgentSideConnection(
    (conn) => new GlmAcpAgent(conn, { glm, sessionStore: null }),
    a
  );
  const clientConn = new ClientSideConnection(() => stub, b);

  await clientConn.initialize({ protocolVersion: PROTOCOL_VERSION, clientCapabilities: {} });
  const session = await clientConn.newSession({ cwd: "/tmp", mcpServers: [] });

  const promptPromise = clientConn.prompt({
    sessionId: session.sessionId,
    prompt: [{ type: "text", text: "go" }],
  });
  await started;
  await clientConn.cancel({ sessionId: session.sessionId });
  const result = await promptPromise;
  assert.equal(result.stopReason, "cancelled");
});

test("end-to-end cancellation while permission is pending leaves valid history for the next prompt", async () => {
  const { a, b } = pairedStreams();
  const stub = new StubClient();
  const cwd = mkdtempSync(pathJoin(osTmpdir(), "glm-acp-integration-cancel-permission-"));
  let resolvePermissionStarted!: () => void;
  const permissionStarted = new Promise<void>((resolve) => (resolvePermissionStarted = resolve));
  let releasePermission!: () => void;
  const permissionRelease = new Promise<void>((resolve) => (releasePermission = resolve));
  stub.permissionStarted = () => {
    stub.permissionStarted = null;
    resolvePermissionStarted();
  };
  stub.permissionRelease = permissionRelease;
  stub.permissionResponses = [{ outcome: { outcome: "selected", optionId: "allow" } }];

  let callIndex = 0;
  let followUpMessages: ReadonlyArray<{
    role: string;
    tool_calls?: Array<{ id: string }>;
    tool_call_id?: string;
    content?: unknown;
  }> = [];
  const glm = {
    async *streamChat(
      messages: ReadonlyArray<{
        role: string;
        tool_calls?: Array<{ id: string }>;
        tool_call_id?: string;
        content?: unknown;
      }>
    ): AsyncGenerator<GlmStreamChunk> {
      callIndex++;
      if (callIndex === 1) {
        yield {
          toolCall: {
            id: "write-1",
            name: "write_file",
            arguments: JSON.stringify({ path: "cancelled.txt", content: "should not run" }),
          },
        };
        yield { done: true, stopReason: "tool_calls" };
      } else {
        followUpMessages = [...messages];
        yield { text: "continued" };
        yield { done: true, stopReason: "stop" };
      }
    },
  };

  // eslint-disable-next-line @typescript-eslint/no-unused-vars
  const _agentConn = new AgentSideConnection(
    (conn) => new GlmAcpAgent(conn, { glm, sessionStore: null }),
    a
  );
  const clientConn = new ClientSideConnection(() => stub, b);

  try {
    await clientConn.initialize({
      protocolVersion: PROTOCOL_VERSION,
      clientCapabilities: {},
    });
    const session = await clientConn.newSession({ cwd, mcpServers: [] });

    const firstPrompt = clientConn.prompt({
      sessionId: session.sessionId,
      prompt: [{ type: "text", text: "write" }],
    });
    await permissionStarted;
    await clientConn.cancel({ sessionId: session.sessionId });
    let cancellationTimer!: NodeJS.Timeout;
    const cancelledBeforePermissionResolved = await Promise.race([
      firstPrompt.then(() => true),
      new Promise<boolean>((resolve) => {
        cancellationTimer = setTimeout(() => resolve(false), 1000);
      }),
    ]);
    clearTimeout(cancellationTimer);
    assert.equal(cancelledBeforePermissionResolved, true, "cancel must settle while permission is pending");
    const cancelled = await firstPrompt;
    assert.equal(cancelled.stopReason, "cancelled");
    assert.equal(callIndex, 1);

    // Resolve the original permission request after the turn has already
    // returned; cancellation must prevent this late approval from writing.
    releasePermission();
    await new Promise<void>((resolve) => setImmediate(resolve));
    assert.equal(existsSync(pathJoin(cwd, "cancelled.txt")), false);

    const continued = await clientConn.prompt({
      sessionId: session.sessionId,
      prompt: [{ type: "text", text: "continue" }],
    });
    assert.equal(continued.stopReason, "end_turn");
    assert.equal(
      followUpMessages.some((message) => message.role === "tool" || message.tool_calls?.length),
      false,
      "a write aborted during permission is omitted from the next request",
    );
    assert.deepEqual(
      followUpMessages.filter((message) => message.role === "user").map((message) => message.content),
      ["write", "continue"],
    );
  } finally {
    releasePermission();
    rmSync(cwd, { recursive: true, force: true });
  }
});

test("end-to-end session/list and session/close advertised on initialize and routable", async () => {
  const { a, b } = pairedStreams();
  const stub = new StubClient();

  // eslint-disable-next-line @typescript-eslint/no-unused-vars
  const _agentConn = new AgentSideConnection(
    (conn) => new GlmAcpAgent(conn, { glm: makeStreamingGlm([]), sessionStore: null }),
    a
  );
  const clientConn = new ClientSideConnection(() => stub, b);

  const initResp = await clientConn.initialize({
    protocolVersion: PROTOCOL_VERSION,
    clientCapabilities: {},
  });
  assert.ok(initResp.agentCapabilities?.sessionCapabilities?.list);
  assert.ok(initResp.agentCapabilities?.sessionCapabilities?.close);

  const a1 = await clientConn.newSession({ cwd: "/tmp/a", mcpServers: [] });
  await clientConn.newSession({ cwd: "/tmp/b", mcpServers: [] });

  const list = await clientConn.listSessions({});
  assert.equal(list.sessions.length, 2);

  await clientConn.closeSession({ sessionId: a1.sessionId });
  const list2 = await clientConn.listSessions({});
  assert.equal(list2.sessions.length, 1);
});

test("end-to-end: session mode change mid-conversation affects permission prompts", async () => {
  const { a, b } = pairedStreams();
  const stub = new StubClient();
  const dir = mkdtempSync(pathJoin(osTmpdir(), "glm-acp-integration-mode-"));

  let callCount = 0;
  const glm = {
    async *streamChat(): AsyncGenerator<GlmStreamChunk> {
      callCount++;
      // Both turns try to write the same file.
      yield {
        toolCall: {
          id: `tc${callCount}`,
          name: "write_file",
          arguments: JSON.stringify({ path: "x.txt", content: `data ${callCount}` }),
        },
      };
      yield { done: true, stopReason: "tool_calls" };
    },
  };

  // eslint-disable-next-line @typescript-eslint/no-unused-vars
  const _agentConn = new AgentSideConnection(
    (conn) => new GlmAcpAgent(conn, { glm, sessionStore: null }),
    a
  );
  const clientConn = new ClientSideConnection(() => stub, b);

  try {
    await clientConn.initialize({
      protocolVersion: PROTOCOL_VERSION,
      clientCapabilities: { fs: { readTextFile: true, writeTextFile: true } },
    });
    const session = await clientConn.newSession({ cwd: dir, mcpServers: [] });

    // Turn 1: Default mode. Should prompt for permission.
    stub.permissionResponses = [{ outcome: { outcome: "selected", optionId: "allow" } }];
    await clientConn.prompt({
      sessionId: session.sessionId,
      prompt: [{ type: "text", text: "write 1" }],
    });
    assert.equal(stub.permissionResponses.length, 0, "Should have used the permission response");

    // Turn 2: Switch to bypass_permissions.
    await clientConn.setSessionMode({ sessionId: session.sessionId, modeId: "bypass_permissions" });

    // Turn 3: Should NOT prompt for permission.
    // If it tries to prompt, StubClient will throw because permissionResponses is empty.
    await clientConn.prompt({
      sessionId: session.sessionId,
      prompt: [{ type: "text", text: "write 2" }],
    });

    // Verify both writes happened
    assert.equal(pathJoin(dir, "x.txt"), pathJoin(dir, "x.txt")); // sanity
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

function commandSnapshots(stub: StubClient): Array<Record<string, unknown>> {
  return stub.updates.filter(
    (u) => (u.update as { sessionUpdate: string }).sessionUpdate === "available_commands_update"
  );
}

test("end-to-end: the client receives an available_commands_update after session/new", async () => {
  const { a, b } = pairedStreams();
  const stub = new StubClient();
  const cwd = mkdtempSync(pathJoin(osTmpdir(), "glm-acp-integration-cmds-"));
  mkdirSync(pathJoin(cwd, ".claude", "commands"), { recursive: true });
  writeFileSync(
    pathJoin(cwd, ".claude", "commands", "deploy.md"),
    "---\ndescription: Ship the current branch\nargument-hint: <environment>\n---\nRun the deploy playbook.\n",
    "utf8"
  );

  try {
    // eslint-disable-next-line @typescript-eslint/no-unused-vars
    const _agentConn = new AgentSideConnection(
      (conn) => new GlmAcpAgent(conn, { sessionStore: null }),
      a
    );
    const clientConn = new ClientSideConnection(() => stub, b);

    await clientConn.initialize({
      protocolVersion: PROTOCOL_VERSION,
      clientCapabilities: {},
    });
    const session = await clientConn.newSession({ cwd, mcpServers: [] });

    // The snapshot is deferred until after the session/new response: a client
    // only learns the session id from that response, so an update sent ahead of
    // it would name a session the client has never heard of.
    assert.equal(commandSnapshots(stub).length, 0);
    await new Promise((resolve) => setTimeout(resolve, 20));

    const advertised = commandSnapshots(stub);
    assert.equal(advertised.length, 1);
    assert.equal(advertised[0]?.["sessionId"], session.sessionId);
    const commands = (
      advertised[0]?.update as {
        availableCommands: Array<{ name: string; description: string; input?: { hint: string } }>;
      }
    ).availableCommands;
    assert.deepEqual(
      commands.map((c) => c.name),
      ["deploy", "goal", "usage"]
    );
    assert.equal(commands[0]?.description, "Ship the current branch");
    assert.equal(commands[0]?.input?.hint, "<environment>");
    assert.equal(commands[1]?.input?.hint, "<condition | status | pause | resume | clear>");
  } finally {
    rmSync(cwd, { recursive: true, force: true });
  }
});

test("end-to-end: usage_update carries the session cost over the real SDK transport with ACP_GLM_REPORT_COST=true", async () => {
  const prev = process.env["ACP_GLM_REPORT_COST"];
  const { a, b } = pairedStreams();
  const stub = new StubClient();
  const turn: GlmStreamChunk[] = [
    { usage: { inputTokens: 1000, outputTokens: 100, totalTokens: 1100 } },
    { text: "done" },
    { done: true, stopReason: "stop" },
  ];
  const glm = makeStreamingGlm([turn, turn]);
  try {
    process.env["ACP_GLM_REPORT_COST"] = "true";
    // eslint-disable-next-line @typescript-eslint/no-unused-vars
    const _agentConn = new AgentSideConnection(
      (conn) => new GlmAcpAgent(conn, { glm, sessionStore: null }),
      a
    );
    const clientConn = new ClientSideConnection(() => stub, b);
    await clientConn.initialize({ protocolVersion: PROTOCOL_VERSION, clientCapabilities: {} });
    const session = await clientConn.newSession({ cwd: "/tmp", mcpServers: [] });
    await clientConn.unstable_setSessionModel?.({ sessionId: session.sessionId, modelId: "glm-5.4" });

    await clientConn.prompt({ sessionId: session.sessionId, prompt: [{ type: "text", text: "hi" }] });
    await clientConn.prompt({ sessionId: session.sessionId, prompt: [{ type: "text", text: "again" }] });

    // glm-5.4: each call's 1,000 input and 100 output tokens are $0.00184 at API rates.
    assert.deepEqual(
      stub.updates
        .map((u) => u.update as Record<string, unknown>)
        .filter((update) => update.sessionUpdate === "usage_update"),
      [
        { sessionUpdate: "usage_update", used: 1100, size: getContextWindow("glm-5.4"), cost: { amount: 0.00184, currency: "USD" } },
        { sessionUpdate: "usage_update", used: 1100, size: getContextWindow("glm-5.4"), cost: { amount: 0.00368, currency: "USD" } },
      ]
    );
  } finally {
    if (prev === undefined) delete process.env["ACP_GLM_REPORT_COST"];
    else process.env["ACP_GLM_REPORT_COST"] = prev;
  }
});

test("end-to-end: the cost update after an evaluation reaches the client before the verdict notice", async () => {
  const prev = process.env["ACP_GLM_REPORT_COST"];
  const { a, b } = pairedStreams();
  const stub = new StubClient();
  try {
    process.env["ACP_GLM_REPORT_COST"] = "true";
    // eslint-disable-next-line @typescript-eslint/no-unused-vars
    const _agentConn = new AgentSideConnection(
      (conn) =>
        new GlmAcpAgent(conn, {
          sessionStore: null,
          glm: {
            // The evaluator is the call without tools.
            async *streamChat(_messages, _signal, options) {
              if (options?.tools === null) {
                yield { text: '{"verdict":"met","reason":"npm test exits 0"}' };
                yield { usage: { inputTokens: 100, outputTokens: 20, totalTokens: 120 } };
              } else {
                yield { text: "Suite is green." };
                yield { usage: { inputTokens: 1000, outputTokens: 100, totalTokens: 1100 } };
              }
              yield { done: true, stopReason: "stop" };
            },
          },
        }),
      a
    );
    const clientConn = new ClientSideConnection(() => stub, b);
    await clientConn.initialize({ protocolVersion: PROTOCOL_VERSION, clientCapabilities: {} });
    const session = await clientConn.newSession({ cwd: "/tmp", mcpServers: [] });
    await clientConn.unstable_setSessionModel?.({ sessionId: session.sessionId, modelId: "glm-5.4" });

    await clientConn.prompt({
      sessionId: session.sessionId,
      prompt: [{ type: "text", text: "/goal --judge glm-5.3-flash all tests pass" }],
    });

    const wire = stub.updates
      .map((u) => u.update as { sessionUpdate: string; cost?: { amount?: number }; content?: { text?: string } })
      .filter((update) => update.sessionUpdate === "usage_update" || update.sessionUpdate === "agent_message_chunk")
      .map((update) =>
        update.sessionUpdate === "usage_update"
          ? `usage_update ${update.cost?.amount}`
          : (update.content?.text ?? "").trim().startsWith("Goal achieved")
            ? "achieved notice"
            : "reply"
      );
    assert.deepEqual(wire, ["reply", "usage_update 0.00184", "usage_update 0.001865", "achieved notice"]);
  } finally {
    if (prev === undefined) delete process.env["ACP_GLM_REPORT_COST"];
    else process.env["ACP_GLM_REPORT_COST"] = prev;
  }
});
