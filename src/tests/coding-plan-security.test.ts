import assert from "node:assert/strict";
import { createServer, type Server } from "node:http";
import { mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import {
  CODING_PLAN_PROFILES,
  CodingPlanConfigError,
  enforceInstanceRegionBinding,
  redactSecrets,
  resolveModelBaseUrl,
  resolveQuotaUrl,
  resolveWebSearchTool,
} from "../llm/coding-plan-region.js";
import { QuotaClient } from "../llm/quota-client.js";
import { resolveSessionDir } from "../protocol/session-store.js";
import { buildStdioEnv } from "../tools/session-mcp-client.js";
import { visionChildEnvironment } from "../tools/vision-mcp-client.js";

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

function listen(handler: (url: URL, response: import("node:http").ServerResponse) => void): Promise<{ server: Server; port: number; hits: string[] }> {
  const hits: string[] = [];
  const server = createServer((request, response) => {
    const url = new URL(request.url ?? "/", "http://127.0.0.1");
    hits.push(`${request.method} ${url.pathname} auth=${request.headers.authorization ?? ""}`);
    handler(url, response);
  });
  return new Promise((resolve) => {
    server.listen(0, "127.0.0.1", () => {
      const address = server.address();
      if (!address || typeof address === "string") throw new Error("expected a port");
      resolve({ server, port: address.port, hits });
    });
  });
}

test("malicious hosts, userinfo, and ports cannot leave the selected region", () => {
  const attacks = [
    "https://user:secret@open.bigmodel.cn/api/coding/paas/v4",
    "https://open.bigmodel.cn.evil.example/api/coding/paas/v4",
    "https://open.bigmodel.cn:8443/api/coding/paas/v4",
    "https://api.z.ai/api/coding/paas/v4",
    "https://open.bigmodel.cn/api/paas/v4",
    "http://127.0.0.1.evil.example/api/coding/paas/v4",
    "https://open.bigmodel.cn./api/coding/paas/v4",
    "https://open.bigmodel.cn%00.evil.example/api/coding/paas/v4",
  ];
  for (const base of attacks) {
    withEnv({ ACP_GLM_REGION: "cn", ACP_GLM_BASE_URL: base, ACP_GLM_INSTANCE_ID: undefined }, () => {
      assert.throws(() => resolveModelBaseUrl(), CodingPlanConfigError, base);
    });
  }
  withEnv({
    ACP_GLM_REGION: "cn",
    ACP_GLM_BASE_URL: undefined,
    ACP_GLM_WEB_SEARCH_MCP_ENDPOINT: "https://api.z.ai/api/mcp/web_search_prime/mcp",
    ACP_GLM_INSTANCE_ID: undefined,
  }, () => {
    assert.throws(() => resolveWebSearchTool(), /Cross-region/);
  });
});

test("a parent region cannot retarget an instance that is already bound", () => {
  const home = mkdtempSync(join(tmpdir(), "glm-bind-"));
  withEnv({
    XDG_CONFIG_HOME: home,
    ACP_GLM_INSTANCE_ID: "glm-cn",
    ACP_GLM_REGION: "cn",
    ACP_GLM_BASE_URL: undefined,
  }, () => {
    assert.equal(enforceInstanceRegionBinding(), "cn");
  });
  withEnv({
    XDG_CONFIG_HOME: home,
    ACP_GLM_INSTANCE_ID: "glm-cn",
    ACP_GLM_REGION: "global",
    ACP_GLM_BASE_URL: undefined,
  }, () => {
    assert.throws(() => resolveModelBaseUrl(), /bound to cn/);
  });
  assert.equal(readFileSync(join(home, "glm-acp-agent", "instances", "glm-cn", "region"), "utf8").trim(), "cn");
});

test("two instances do not share session directories when a parent sets one path", () => {
  withEnv({
    ACP_GLM_INSTANCE_ID: "glm-cn",
    ACP_GLM_SESSION_DIR: join(tmpdir(), "shared-sessions"),
  }, () => {
    assert.throws(() => resolveSessionDir(), /instance id/);
  });
  const home = mkdtempSync(join(tmpdir(), "glm-sessions-"));
  withEnv({
    XDG_STATE_HOME: home,
    ACP_GLM_INSTANCE_ID: "glm-cn",
    ACP_GLM_SESSION_DIR: undefined,
  }, () => {
    const cn = resolveSessionDir();
    process.env["ACP_GLM_INSTANCE_ID"] = "glm-global";
    const global = resolveSessionDir();
    assert.notEqual(cn, global);
    assert.match(cn, /glm-cn/);
    assert.match(global, /glm-global/);
  });
});

test("vision and client MCP children keep the region and not a parent endpoint or key", () => {
  const parent = {
    PATH: "C:\\Windows",
    ACP_GLM_REGION: "cn",
    Z_AI_MODE: "ZAI",
    Z_AI_API_KEY: "parent-key",
    Z_AI_BASE_URL: "https://api.z.ai/api/paas/v4",
    ACP_GLM_BASE_URL: "https://api.z.ai/api/coding/paas/v4",
  };
  const child = visionChildEnvironment(
    {
      PATH: parent["PATH"],
      ACP_GLM_REGION: "cn",
      Z_AI_MODE: "ZAI",
      Z_AI_API_KEY: "parent-key",
      Z_AI_BASE_URL: "https://api.z.ai/api/paas/v4",
      HTTPS_PROXY: "http://127.0.0.1:9",
    },
    SECRET,
    undefined,
  );
  assert.equal(child["Z_AI_MODE"], "ZHIPU");
  assert.equal(child["Z_AI_API_KEY"], SECRET);
  assert.equal(child["Z_AI_BASE_URL"], undefined);
  assert.equal(child["HTTPS_PROXY"], undefined);
  assert.equal(child["ACP_GLM_REGION"], undefined);
  assert.throws(
    () => visionChildEnvironment(parent, SECRET, undefined),
    CodingPlanConfigError,
  );

  withEnv({ Z_AI_API_KEY: SECRET, ACP_GLM_REGION: "global" }, () => {
    const stdio = buildStdioEnv({
      name: "client",
      command: "tool",
      args: [],
      env: [{ name: "ACP_GLM_REGION", value: "cn" }],
    });
    assert.equal(stdio["Z_AI_API_KEY"], undefined);
    assert.equal(stdio["ACP_GLM_REGION"], "cn");
  });
});

test("quota status codes and redirects do not move the key to another host", async () => {
  const otherHits: string[] = [];
  const other = await listen((_url, response) => {
    otherHits.push("hit");
    response.writeHead(200).end("{}");
  });
  const redirecting = await listen((_url, response) => {
    response.writeHead(302, { Location: `http://127.0.0.1:${other.port}/api/paas/v4` }).end();
  });
  try {
    const redirected = new QuotaClient({
      baseUrl: () => `http://127.0.0.1:${redirecting.port}`,
      resolveKey: () => SECRET,
      resolveTeam: () => ({}),
      cacheMs: 0,
      timeoutMs: 1_000,
    });
    const redirectResult = await redirected.getUsage();
    assert.equal(redirectResult.unavailable?.reason, "requestFailed");
    assert.equal(otherHits.length, 0);
    assert.equal(redirecting.hits.length > 0, true);
  } finally {
    redirecting.server.close();
  }

  for (const status of [401, 429, 503]) {
    const primary = await listen((_url, response) => {
      response.writeHead(status).end("no");
    });
    try {
      const client = new QuotaClient({
        baseUrl: () => `http://127.0.0.1:${primary.port}`,
        resolveKey: () => SECRET,
        resolveTeam: () => ({}),
        cacheMs: 0,
        timeoutMs: 1_000,
      });
      const snapshot = await client.getUsage();
      assert.notEqual(snapshot.unavailable?.reason, undefined);
      assert.equal(snapshot.unavailable?.message?.includes("api.z.ai"), false);
      assert.equal(snapshot.unavailable?.message?.includes(SECRET), false);
      assert.equal(otherHits.length, 0);
    } finally {
      primary.server.close();
    }
  }
  other.server.close();
  assert.equal(resolveQuotaUrl(CODING_PLAN_PROFILES.cn.modelBaseUrl).includes("open.bigmodel.cn"), true);
});

test("timeouts do not open a second region", async () => {
  const other = await listen((_url, response) => {
    response.writeHead(200).end("{}");
  });
  const hung = createServer(() => undefined);
  await new Promise<void>((resolve) => hung.listen(0, "127.0.0.1", resolve));
  const address = hung.address();
  if (!address || typeof address === "string") throw new Error("expected a port");
  try {
    const client = new QuotaClient({
      baseUrl: () => `http://127.0.0.1:${address.port}/quota`,
      resolveKey: () => SECRET,
      resolveTeam: () => ({}),
      cacheMs: 0,
      timeoutMs: 30,
    });
    const snapshot = await client.getUsage();
    assert.equal(snapshot.unavailable?.reason, "requestFailed");
    assert.equal(snapshot.unavailable?.message.includes(SECRET), false);
  } finally {
    hung.close();
    other.server.close();
  }
});

test("diagnostics redact keys that are not bearer tokens", () => {
  const text = redactSecrets(
    `Authorization: ${SECRET} api_key=${SECRET}`,
    { Z_AI_API_KEY: SECRET },
  );
  assert.equal(text.includes(SECRET), false);
});
