import assert from "node:assert/strict";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { credentialsPath } from "../llm/credentials.js";
import {
  CODING_PLAN_PROFILES,
  codingPlanToolStatus,
  redactSecrets,
  resolveModelBaseUrl,
  resolveQuotaUrl,
  resolveVision,
  resolveWebReaderTool,
  resolveWebSearchTool,
} from "../llm/coding-plan-region.js";
import { warn } from "../llm/logger.js";
import { QuotaClient } from "../llm/quota-client.js";
import { resolveSessionDir } from "../protocol/session-store.js";

const CN = CODING_PLAN_PROFILES.cn.modelBaseUrl;
const GLOBAL = CODING_PLAN_PROFILES.global.modelBaseUrl;
const SECRET = "cn-secret-key-should-not-leak";

function withEnv(values: Record<string, string | undefined>, run: () => void): void {
  const saved = new Map<string, string | undefined>();
  for (const key of Object.keys(values)) saved.set(key, process.env[key]);
  try {
    for (const [key, value] of Object.entries(values)) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
    run();
  } finally {
    for (const [key, value] of saved) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
  }
}

test("default region stays on the Z.ai Coding Plan endpoint", () => {
  withEnv({ ACP_GLM_REGION: undefined, ACP_GLM_BASE_URL: undefined }, () => {
    assert.equal(resolveModelBaseUrl(), GLOBAL);
    assert.equal(resolveWebSearchTool().endpoint, CODING_PLAN_PROFILES.global.webSearchMcp);
    assert.equal(resolveWebReaderTool().endpoint, CODING_PLAN_PROFILES.global.webReaderMcp);
    assert.equal(resolveVision().enabled, false);
  });
});

test("cn region uses the verified BigModel Coding Plan endpoints and ZHIPU vision mode", () => {
  withEnv({ ACP_GLM_REGION: "cn", ACP_GLM_BASE_URL: undefined }, () => {
    assert.equal(resolveModelBaseUrl(), CN);
    assert.equal(resolveQuotaUrl(resolveModelBaseUrl()), "https://open.bigmodel.cn/api/monitor/usage/quota/limit");
    assert.equal(resolveWebSearchTool().endpoint, "https://open.bigmodel.cn/api/mcp/web_search_prime/mcp");
    assert.equal(resolveWebReaderTool().endpoint, "https://open.bigmodel.cn/api/mcp/web_reader/mcp");
    assert.equal(resolveVision().enabled, false);
    assert.equal(codingPlanToolStatus().find((tool) => tool.id === "zread")?.enabled, false);
  });
});

test("a China key is not configured against the international model, web, or quota host", () => {
  withEnv({ ACP_GLM_REGION: "cn", ACP_GLM_BASE_URL: GLOBAL, Z_AI_API_KEY: SECRET }, () => {
    assert.throws(() => resolveModelBaseUrl(), /does not match the cn Coding Plan endpoint/);
    assert.throws(() => resolveModelBaseUrl(), (error: Error) => !error.message.includes(SECRET));
  });
  withEnv({
    ACP_GLM_REGION: "cn",
    ACP_GLM_BASE_URL: undefined,
    ACP_GLM_WEB_SEARCH_MCP_ENDPOINT: CODING_PLAN_PROFILES.global.webSearchMcp,
    Z_AI_API_KEY: SECRET,
  }, () => {
    assert.throws(() => resolveWebSearchTool(), /Cross-region tools are refused/);
  });
});

test("pay-as-you-go endpoints are refused with no fallback", () => {
  for (const base of [
    "https://open.bigmodel.cn/api/paas/v4",
    "https://api.z.ai/api/paas/v4",
    "https://open.bigmodel.cn/api/paas/v4/chat/completions",
  ]) {
    withEnv({ ACP_GLM_REGION: "cn", ACP_GLM_BASE_URL: base }, () => {
      assert.throws(() => resolveModelBaseUrl(), /pay-as-you-go/);
      assert.throws(() => resolveQuotaUrl(base), /pay-as-you-go|Coding Plan/);
    });
  }
});

test("loopback mocks require test mode and do not send web tools to a public host", () => {
  withEnv({
    ACP_GLM_REGION: "cn",
    ACP_GLM_BASE_URL: "http://127.0.0.1:9/v4",
    ACP_GLM_TEST_MODE: undefined,
    Z_AI_API_KEY: SECRET,
  }, () => {
    assert.throws(() => resolveModelBaseUrl(), /production key is not sent/);
    assert.throws(() => resolveModelBaseUrl(), (error: Error) => !error.message.includes(SECRET));
  });
  withEnv({
    ACP_GLM_REGION: "cn",
    ACP_GLM_BASE_URL: "http://127.0.0.1:9/v4",
    ACP_GLM_TEST_MODE: "1",
    ACP_GLM_WEB_SEARCH_MCP_ENDPOINT: undefined,
  }, () => {
    assert.equal(resolveModelBaseUrl(), "http://127.0.0.1:9/v4");
    assert.equal(resolveQuotaUrl(resolveModelBaseUrl()), "http://127.0.0.1:9/api/monitor/usage/quota/limit");
    const search = resolveWebSearchTool();
    assert.equal(search.enabled, false);
    assert.match(search.reason ?? "", /local mock/);
    assert.equal(resolveVision().enabled, false);
  });
});

test("quota requests stay on the selected origin and surface 401 and 429 without another host", async () => {
  const seen: string[] = [];
  const client = new QuotaClient({
    baseUrl: () => CN,
    resolveKey: () => SECRET,
    resolveTeam: () => ({}),
    cacheMs: 0,
    fetch: async (url) => {
      const href = String(url);
      seen.push(href);
      assert.equal(href.includes("api.z.ai"), false);
      assert.equal(href.includes(SECRET), false);
      return new Response(JSON.stringify({ code: 401 }), { status: 401 });
    },
  });
  const denied = await client.getUsage();
  assert.equal(denied.unavailable?.reason, "authenticationFailed");
  assert.equal(seen.length, 1);
  assert.match(seen[0]!, /^https:\/\/open\.bigmodel\.cn\//);

  const limited = new QuotaClient({
    baseUrl: () => GLOBAL,
    resolveKey: () => "global-key",
    resolveTeam: () => ({}),
    cacheMs: 0,
    fetch: async () => new Response("busy", { status: 429 }),
  });
  const exhausted = await limited.getUsage();
  assert.equal(exhausted.unavailable?.reason, "requestFailed");
  assert.match(exhausted.unavailable?.message ?? "", /429/);
});

test("logs redact the API key and bearer tokens", () => {
  const chunks: string[] = [];
  const original = process.stderr.write.bind(process.stderr);
  process.stderr.write = ((chunk: string | Uint8Array) => {
    chunks.push(String(chunk));
    return true;
  }) as typeof process.stderr.write;
  try {
    withEnv({ Z_AI_API_KEY: SECRET }, () => {
      warn(`Authorization: Bearer ${SECRET} failed`);
    });
  } finally {
    process.stderr.write = original;
  }
  const text = chunks.join("");
  assert.equal(text.includes(SECRET), false);
  assert.match(text, /Bearer \*\*\*\*/);
  assert.equal(redactSecrets(`key ${SECRET}`, { Z_AI_API_KEY: SECRET }).includes(SECRET), false);
});

test("instance id isolates credentials and sessions without sharing the default directory", () => {
  const xdg = mkdtempSync(join(tmpdir(), "glm-region-"));
  withEnv({
    XDG_CONFIG_HOME: xdg,
    XDG_STATE_HOME: xdg,
    ACP_GLM_INSTANCE_ID: "cn-plan",
    ACP_GLM_SESSION_DIR: undefined,
  }, () => {
    assert.match(credentialsPath(), /instances[\\/]cn-plan[\\/]credentials\.json$/);
    assert.match(resolveSessionDir(), /instances[\\/]cn-plan[\\/]sessions$/);
  });
});
