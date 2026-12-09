import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join } from "node:path";

/**
 * GLM Coding Plan regions.
 *
 * Official endpoints, verified 2026-12-08. Do not substitute hosts.
 * China: https://docs.bigmodel.cn/cn/coding-plan/quick-start
 *        https://docs.bigmodel.cn/cn/coding-plan/mcp/search-mcp-server
 *        https://docs.bigmodel.cn/cn/coding-plan/mcp/reader-mcp-server
 *        https://docs.bigmodel.cn/cn/coding-plan/mcp/vision-mcp-server
 *        Vision mode on that page is Z_AI_MODE=ZHIPU.
 * International: https://docs.z.ai/devpack/quick-start
 *        https://docs.z.ai/devpack/mcp/search-mcp-server
 *        https://docs.z.ai/devpack/mcp/reader-mcp-server
 *        https://docs.z.ai/devpack/mcp/vision-mcp-server
 *        Vision mode on that page is Z_AI_MODE=ZAI.
 *
 * Pay-as-you-go paths such as /api/paas/v4 are refused. There is no fallback
 * from one region to the other, and no fallback onto a metered endpoint.
 */

export type CodingPlanRegionId = "cn" | "global";
export type VisionPlatformMode = "ZHIPU" | "ZAI";

export interface CodingPlanProfile {
  readonly id: CodingPlanRegionId;
  readonly label: string;
  readonly modelBaseUrl: string;
  readonly webSearchMcp: string;
  readonly webReaderMcp: string;
  readonly visionMode: VisionPlatformMode;
}

export const CODING_PLAN_PROFILES = {
  cn: {
    id: "cn",
    label: "GLM China Coding Plan",
    modelBaseUrl: "https://open.bigmodel.cn/api/coding/paas/v4",
    webSearchMcp: "https://open.bigmodel.cn/api/mcp/web_search_prime/mcp",
    webReaderMcp: "https://open.bigmodel.cn/api/mcp/web_reader/mcp",
    visionMode: "ZHIPU",
  },
  global: {
    id: "global",
    label: "GLM Z.ai Coding Plan",
    modelBaseUrl: "https://api.z.ai/api/coding/paas/v4",
    webSearchMcp: "https://api.z.ai/api/mcp/web_search_prime/mcp",
    webReaderMcp: "https://api.z.ai/api/mcp/web_reader/mcp",
    visionMode: "ZAI",
  },
} as const satisfies Record<CodingPlanRegionId, CodingPlanProfile>;

const PAY_AS_YOU_GO = /^\/api\/paas\/v4(?:\/|$)/;
const INSTANCE_ID = /^[A-Za-z0-9._-]{1,64}$/;
export const CODING_PLAN_REGION_CAPABILITY = "glm-coding-plan-region-v1";
/** Parent of the region patch. This is not the commit that should be compiled. */
export const CODING_PLAN_PATCH_PARENT = "358acd0e337e679ac640b19225868c0243cabbac";
/** @deprecated Same value as CODING_PLAN_PATCH_PARENT. Not a build SHA. */
export const CODING_PLAN_PATCH_BASE = CODING_PLAN_PATCH_PARENT;

export class CodingPlanConfigError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "CodingPlanConfigError";
  }
}

export interface ResolvedModelEndpoint {
  readonly region: CodingPlanRegionId;
  readonly profile: CodingPlanProfile;
  readonly href: string;
  readonly loopback: boolean;
}

export interface WebToolResolution {
  readonly enabled: boolean;
  readonly endpoint?: string;
  readonly reason?: string;
}

export interface VisionResolution {
  readonly enabled: boolean;
  readonly mode?: VisionPlatformMode;
  readonly reason?: string;
}

export interface CodingPlanToolStatus {
  readonly id: "web_search" | "web_reader" | "vision" | "zread";
  readonly enabled: boolean;
  readonly reason: string;
}

function envOf(env: NodeJS.ProcessEnv | undefined): NodeJS.ProcessEnv {
  return env ?? process.env;
}

function trim(value: string | undefined): string | undefined {
  const text = value?.trim();
  return text ? text : undefined;
}

export function parseCodingPlanRegion(value: string | undefined): CodingPlanRegionId {
  const raw = value?.trim().toLowerCase();
  if (!raw || raw === "global" || raw === "zai" || raw === "z.ai") return "global";
  if (raw === "cn" || raw === "china" || raw === "zhipu" || raw === "bigmodel") return "cn";
  throw new CodingPlanConfigError(
    "ACP_GLM_REGION must be cn or global. Unknown regions stay disabled.",
  );
}

export function resolveCodingPlanRegion(env?: NodeJS.ProcessEnv): CodingPlanRegionId {
  return parseCodingPlanRegion(envOf(env)["ACP_GLM_REGION"]);
}

export function codingPlanProfile(region: CodingPlanRegionId): CodingPlanProfile {
  return CODING_PLAN_PROFILES[region];
}

function parseUrl(value: string, label: string): URL {
  const probe = value.toLowerCase();
  if (/[\s\\@]/.test(value) || probe.includes("%00") || probe.includes("%0a") || probe.includes("%0d")) {
    throw new CodingPlanConfigError(`${label} contains a hostname or credential bypass.`);
  }
  let url: URL;
  try {
    url = new URL(value);
  } catch {
    throw new CodingPlanConfigError(`${label} is not a valid URL.`);
  }
  if (url.username || url.password) {
    throw new CodingPlanConfigError(`${label} must not embed credentials.`);
  }
  if (url.hostname.endsWith(".") || url.hostname.includes("%")) {
    throw new CodingPlanConfigError(`${label} uses a hostname that can bypass the region check.`);
  }
  return url;
}

export function isLoopbackUrl(url: URL): boolean {
  return (
    (url.protocol === "http:" || url.protocol === "https:") &&
    (url.hostname === "127.0.0.1" || url.hostname === "localhost" || url.hostname === "[::1]" || url.hostname === "::1")
  );
}

export function isPayAsYouGoUrl(url: URL): boolean {
  return PAY_AS_YOU_GO.test(url.pathname);
}

function withoutSlash(value: string): string {
  return value.endsWith("/") ? value.slice(0, -1) : value;
}

function assertNotPayAsYouGo(url: URL, label: string): void {
  if (isPayAsYouGoUrl(url)) {
    throw new CodingPlanConfigError(
      `${label} is a pay-as-you-go endpoint. Coding Plan does not call it and does not fall back to it.`,
    );
  }
}

/** Model calls. Explicit ACP_GLM_BASE_URL must be this region's Coding Plan URL or a loopback mock. */
export function resolveModelEndpoint(env?: NodeJS.ProcessEnv): ResolvedModelEndpoint {
  const source = envOf(env);
  const region = enforceInstanceRegionBinding(source);
  const profile = codingPlanProfile(region);
  const override = trim(source["ACP_GLM_BASE_URL"]);
  if (!override) {
    return { region, profile, href: profile.modelBaseUrl, loopback: false };
  }
  const url = parseUrl(override, "ACP_GLM_BASE_URL");
  assertNotPayAsYouGo(url, "ACP_GLM_BASE_URL");
  if (isLoopbackUrl(url)) {
    if (trim(source["ACP_GLM_TEST_MODE"]) !== "1") {
      throw new CodingPlanConfigError(
        "ACP_GLM_BASE_URL loopback is only allowed when ACP_GLM_TEST_MODE=1. A production key is not sent to a local mock.",
      );
    }
    return { region, profile, href: withoutSlash(url.href), loopback: true };
  }
  if (url.protocol !== "https:" || url.port) {
    throw new CodingPlanConfigError(
      "ACP_GLM_BASE_URL must be the selected Coding Plan HTTPS endpoint, or a loopback URL for a local mock.",
    );
  }
  const official = new URL(profile.modelBaseUrl);
  if (url.hostname !== official.hostname || withoutSlash(url.pathname) !== withoutSlash(official.pathname)) {
    throw new CodingPlanConfigError(
      `ACP_GLM_BASE_URL does not match the ${region} Coding Plan endpoint. The key is not sent to another region, and there is no automatic fallback.`,
    );
  }
  return { region, profile, href: profile.modelBaseUrl, loopback: false };
}

export function resolveModelBaseUrl(env?: NodeJS.ProcessEnv): string {
  return resolveModelEndpoint(env).href;
}

/**
 * Quota lookup follows the already accepted model endpoint.
 * Only that endpoint's origin is contacted. Pay-as-you-go paths are refused.
 */
export function resolveQuotaUrl(modelBaseUrl: string): string {
  const url = parseUrl(modelBaseUrl, "Coding Plan model endpoint");
  assertNotPayAsYouGo(url, "Coding Plan model endpoint");
  if (isLoopbackUrl(url)) {
    return new URL("/api/monitor/usage/quota/limit", url.origin).href;
  }
  if (url.protocol !== "https:" || url.port) {
    throw new CodingPlanConfigError("Quota lookup requires the selected Coding Plan HTTPS origin.");
  }
  const region = (Object.values(CODING_PLAN_PROFILES) as CodingPlanProfile[]).find(
    (profile) => new URL(profile.modelBaseUrl).hostname === url.hostname,
  );
  if (!region) {
    throw new CodingPlanConfigError(
      "Quota lookup is refused for this host. Only the selected Coding Plan origin is allowed.",
    );
  }
  return new URL("/api/monitor/usage/quota/limit", url.origin).href;
}

function resolveWebTool(
  kind: "search" | "reader",
  env?: NodeJS.ProcessEnv,
): WebToolResolution {
  const source = envOf(env);
  const model = resolveModelEndpoint(source);
  if (trim(source["ACP_GLM_DISABLE_WEB_TOOLS"]) === "1") {
    return { enabled: false, reason: "Web tools are disabled by ACP_GLM_DISABLE_WEB_TOOLS." };
  }
  const official = kind === "search" ? model.profile.webSearchMcp : model.profile.webReaderMcp;
  const overrideName = kind === "search"
    ? "ACP_GLM_WEB_SEARCH_MCP_ENDPOINT"
    : "ACP_GLM_WEB_READER_MCP_ENDPOINT";
  const override = trim(source[overrideName]);
  if (model.loopback) {
    if (!override) {
      return {
        enabled: false,
        reason: "Web tools stay off while the model endpoint is a local mock, so the key is not sent to a public MCP host.",
      };
    }
    const url = parseUrl(override, overrideName);
    if (!isLoopbackUrl(url)) {
      throw new CodingPlanConfigError(
        `${overrideName} must be a loopback URL while ACP_GLM_BASE_URL is a local mock.`,
      );
    }
    return { enabled: true, endpoint: withoutSlash(url.href) };
  }
  if (!override) return { enabled: true, endpoint: official };
  const url = parseUrl(override, overrideName);
  assertNotPayAsYouGo(url, overrideName);
  if (isLoopbackUrl(url)) return { enabled: true, endpoint: withoutSlash(url.href) };
  if (withoutSlash(url.href) !== withoutSlash(official)) {
    throw new CodingPlanConfigError(
      `${overrideName} must be the verified ${model.region} Coding Plan MCP endpoint. Cross-region tools are refused.`,
    );
  }
  return { enabled: true, endpoint: official };
}

export function resolveWebSearchTool(env?: NodeJS.ProcessEnv): WebToolResolution {
  return resolveWebTool("search", env);
}

export function resolveWebReaderTool(env?: NodeJS.ProcessEnv): WebToolResolution {
  return resolveWebTool("reader", env);
}

export function resolveVision(env?: NodeJS.ProcessEnv): VisionResolution {
  let mode: VisionPlatformMode | undefined;
  try {
    mode = CODING_PLAN_PROFILES[resolveCodingPlanRegion(envOf(env))].visionMode;
  } catch {
    mode = undefined;
  }
  return {
    enabled: false,
    ...(mode ? { mode } : {}),
    reason:
      "Vision MCP stays off. @z_ai/mcp-server has no verified pinned release, so the agent does not run a floating npx package. Model, quota, web search, and web reader are unchanged.",
  };
}

/** Zread is documented by Z.AI but is not wired here, so it stays disabled. */
export function codingPlanToolStatus(env?: NodeJS.ProcessEnv): readonly CodingPlanToolStatus[] {
  const search = resolveWebSearchTool(env);
  const reader = resolveWebReaderTool(env);
  const vision = resolveVision(env);
  return [
    { id: "web_search", enabled: search.enabled, reason: search.reason ?? "Verified Coding Plan web search MCP." },
    { id: "web_reader", enabled: reader.enabled, reason: reader.reason ?? "Verified Coding Plan web reader MCP." },
    { id: "vision", enabled: vision.enabled, reason: vision.reason ?? `Vision MCP mode ${vision.mode}.` },
    { id: "zread", enabled: false, reason: "Zread is not enabled. Its Coding Plan wiring has not been added." },
  ];
}

function configHome(env: NodeJS.ProcessEnv): string {
  const xdg = trim(env["XDG_CONFIG_HOME"]);
  return xdg && xdg.length > 0 ? xdg : join(homedir(), ".config");
}

export function instanceRegionPath(env?: NodeJS.ProcessEnv): string | undefined {
  const source = envOf(env);
  const instance = codingPlanInstanceId(source);
  return instance
    ? join(configHome(source), "glm-acp-agent", "instances", instance, "region")
    : undefined;
}

/**
 * An instance directory is bound to one region on first use.
 * A later ACP_GLM_REGION, including one inherited from a parent process, cannot retarget that key.
 */
export function enforceInstanceRegionBinding(env?: NodeJS.ProcessEnv): CodingPlanRegionId {
  const source = envOf(env);
  const region = resolveCodingPlanRegion(source);
  const path = instanceRegionPath(source);
  if (!path) return region;
  mkdirSync(dirname(path), { recursive: true });
  let stored: string | undefined;
  try {
    stored = readFileSync(path, "utf8").trim();
  } catch {
    stored = undefined;
  }
  if (!stored) {
    try {
      writeFileSync(path, `${region}\n`, { flag: "wx" });
      return region;
    } catch {
      stored = readFileSync(path, "utf8").trim();
    }
  }
  if (stored !== region) {
    throw new CodingPlanConfigError(
      `Instance ${codingPlanInstanceId(source)} is bound to ${stored}. ACP_GLM_REGION=${region} is refused, including a value inherited from a parent process.`,
    );
  }
  return region;
}

export function codingPlanInstanceId(env?: NodeJS.ProcessEnv): string | undefined {
  const raw = trim(envOf(env)["ACP_GLM_INSTANCE_ID"]);
  if (!raw) return undefined;
  if (!INSTANCE_ID.test(raw)) {
    throw new CodingPlanConfigError(
      "ACP_GLM_INSTANCE_ID must be 1-64 letters, numbers, dots, underscores, or hyphens.",
    );
  }
  return raw;
}

export function codingPlanRegionCapability(): {
  readonly id: typeof CODING_PLAN_REGION_CAPABILITY;
  readonly regions: readonly CodingPlanRegionId[];
  readonly zread: false;
  readonly vision: "disabled";
  readonly patchParent: typeof CODING_PLAN_PATCH_PARENT;
  readonly patchBase: typeof CODING_PLAN_PATCH_PARENT;
} {
  return {
    id: CODING_PLAN_REGION_CAPABILITY,
    regions: ["cn", "global"],
    zread: false,
    vision: "disabled",
    patchParent: CODING_PLAN_PATCH_PARENT,
    patchBase: CODING_PLAN_PATCH_PARENT,
  };
}

/** Replace the live API key and bearer tokens before anything is written to stderr. */
export function redactSecrets(text: string, env?: NodeJS.ProcessEnv): string {
  const source = envOf(env);
  let out = text;
  for (const name of ["Z_AI_API_KEY", "Z_AI_ORGANIZATION_ID", "Z_AI_PROJECT_ID"]) {
    const secret = source[name];
    if (secret && secret.length > 0) out = out.split(secret).join("****");
  }
  return out
    .replace(/Bearer\s+\S+/gi, "Bearer ****")
    .replace(/((?:api[_-]?key|access[_-]?token|secret)=)[^&\s]+/gi, "$1****");
}
