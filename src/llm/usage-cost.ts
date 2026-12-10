import type { Usage } from "@agentclientprotocol/sdk";

/** Z.AI's price for one model, in USD per 1M tokens. */
interface ApiRate {
  input: number;
  cachedInput: number;
  output: number;
}

/**
 * Z.AI's published API prices for the advertised models that the pricing page
 * lists (https://docs.z.ai/guides/overview/pricing). A model missing here —
 * `glm-5-turbo`, which that page does not list, or a custom
 * `ACP_GLM_AVAILABLE_MODELS` id — is never priced. Every rate is a whole
 * thousandth of a dollar, which keeps it a whole number of nano-dollars per token.
 */
const API_RATES = new Map<string, ApiRate>([
  ["glm-5.4", { input: 1.4, cachedInput: 0.26, output: 4.4 }],
  ["glm-5.3", { input: 1.4, cachedInput: 0.26, output: 4.4 }],
  ["glm-5.3-flash", { input: 0.15, cachedInput: 0.03, output: 0.5 }],
  ["glm-4.7", { input: 0.6, cachedInput: 0.11, output: 2.2 }],
]);

/**
 * What one model call would have cost at API rates, in whole nano-dollars, or
 * `undefined` for a model without a published rate.
 */
export function usageCostNanoUsd(model: string, usage: Usage): number | undefined {
  const rate = API_RATES.get(model);
  if (!rate) return undefined;
  // `inputTokens` includes the cached tokens, which bill at the lower rate.
  const cached = usage.cachedReadTokens ?? 0;
  // A count the provider mangled would price badly, so it counts as no rate at
  // all. That includes a frame with no prompt count, which would price as free
  // input, and one whose total exceeds its parts, which hides some output.
  const counts = [usage.inputTokens, usage.outputTokens, cached];
  if (
    cached > usage.inputTokens ||
    (usage.inputTokens === 0 && usage.outputTokens > 0) ||
    usage.totalTokens > usage.inputTokens + usage.outputTokens ||
    !counts.every((count) => Number.isSafeInteger(count) && count >= 0)
  ) {
    return undefined;
  }
  const nanoUsdPerToken = (usdPerMtok: number): number => Math.round(usdPerMtok * 1_000);
  return (
    (usage.inputTokens - cached) * nanoUsdPerToken(rate.input) +
    cached * nanoUsdPerToken(rate.cachedInput) +
    usage.outputTokens * nanoUsdPerToken(rate.output)
  );
}

/**
 * A live session's cumulative spend at API rates, sent as the `cost` on
 * `usage_update` when `ACP_GLM_REPORT_COST` is on. Held in whole
 * nano-dollars so the running total stays exact.
 */
export class SessionCost {
  private nanoUsd = 0;
  private complete = true;

  constructor(private readonly enabled: boolean) {}

  /**
   * Count one model call. A call on a model without a published rate leaves
   * the session total unknowable, so it is no longer reported.
   */
  record(model: string, usage: Usage | undefined): void {
    if (!this.enabled || !usage) return;
    const nanoUsd = usageCostNanoUsd(model, usage);
    if (nanoUsd === undefined) this.complete = false;
    else this.nanoUsd += nanoUsd;
  }

  /**
   * Note a call that completed without reporting any usage. Its spend is
   * missing from the total, so the total is no longer reported. A call that
   * was cancelled or failed is not one: that is documented as not counted.
   */
  unreported(): void {
    if (this.enabled) this.complete = false;
  }

  /** The `cost` to send on `usage_update`, or `undefined` to leave it out. */
  get reported(): { amount: number; currency: string } | undefined {
    if (!this.enabled || !this.complete) return undefined;
    return { amount: this.nanoUsd / 1_000_000_000, currency: "USD" };
  }
}
