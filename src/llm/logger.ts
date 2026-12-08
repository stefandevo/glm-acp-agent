/**
 * Debug logging for the GLM ACP agent.
 *
 * Set `ACP_GLM_DEBUG=true` to enable verbose logging to stderr.
 * `warn()` and `error()` always write to stderr regardless of the debug flag.
 */

import { redactSecrets } from "./coding-plan-region.js";

const DEBUG_ENABLED =
  typeof process === "object" &&
  typeof process.env === "object" &&
  (process.env["ACP_GLM_DEBUG"] === "true" || process.env["ACP_GLM_DEBUG"] === "1");

function timestamp(): string {
  return new Date().toISOString().slice(11, 23);
}

function write(level: string, ...args: unknown[]): void {
  const prefix = `[glm-acp-agent] ${timestamp()} [${level}]`;
  const text = redactSecrets(args.map((arg) => typeof arg === "string" ? arg : String(arg)).join(" "));
  process.stderr.write(`${prefix} ${text}\n`);
}

/** Log a debug message. Only writes when `ACP_GLM_DEBUG=true`. */
export function debug(...args: unknown[]): void {
  if (DEBUG_ENABLED) write("DEBUG", ...args);
}

/** Log a warning. Always written to stderr. */
export function warn(...args: unknown[]): void {
  write("WARN", ...args);
}

/** Log an error. Always written to stderr. */
export function error(...args: unknown[]): void {
  write("ERROR", ...args);
}

/** Mask all but the last 4 characters of a string (e.g. API key). */
export function maskSecret(s: string): string {
  if (s.length <= 4) return "****";
  return "****" + s.slice(-4);
}

/** Returns true when debug logging is active (`ACP_GLM_DEBUG=true`). */
export function isDebugEnabled(): boolean {
  return DEBUG_ENABLED;
}

/** Reset the DEBUG_ENABLED flag (used in tests). */
export function _resetDebugEnabled(): void {
  // no-op in production; tests monkey-patch this module's internals.
}
