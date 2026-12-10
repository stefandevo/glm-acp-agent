import test from "node:test";
import assert from "node:assert/strict";
import type { Usage } from "@agentclientprotocol/sdk";
import { SessionCost, usageCostNanoUsd } from "../llm/usage-cost.js";

function usage(inputTokens: number, outputTokens: number, cachedReadTokens?: number): Usage {
  return {
    inputTokens,
    outputTokens,
    totalTokens: inputTokens + outputTokens,
    ...(cachedReadTokens === undefined ? {} : { cachedReadTokens }),
  };
}

test("a call is priced at its model's input, cached-input and output rates", () => {
  // 600K uncached input at $1.40, 400K cached input at $0.26 and 1K output at $4.40 per 1M tokens.
  assert.equal(usageCostNanoUsd("glm-5.4", usage(1_000_000, 1_000, 400_000)), 948_400_000);
  assert.equal(usageCostNanoUsd("glm-5.3", usage(1_000_000, 1_000, 400_000)), 948_400_000);
  // 1M uncached input at $0.15, 1M cached input at $0.03 and 1M output at $0.50.
  assert.equal(usageCostNanoUsd("glm-5.3-flash", usage(2_000_000, 1_000_000, 1_000_000)), 680_000_000);
  // 1M input at $0.60 and 1M output at $2.20.
  assert.equal(usageCostNanoUsd("glm-4.7", usage(1_000_000, 1_000_000)), 2_800_000_000);
});

test("cached input bills at the cached rate, and unreported caching at the full rate", () => {
  const uncached = usageCostNanoUsd("glm-5.4", usage(1_000_000, 0));
  assert.equal(uncached, 1_400_000_000);
  assert.equal(usageCostNanoUsd("glm-5.4", usage(1_000_000, 0, 400_000)), 944_000_000);
  assert.equal(usageCostNanoUsd("glm-5.4", usage(1_000_000, 0, 1_000_000)), 260_000_000);
  assert.equal(usageCostNanoUsd("glm-5.4", { ...usage(1_000_000, 0), cachedReadTokens: null }), uncached);
});

test("a model without a published rate is never priced", () => {
  assert.equal(usageCostNanoUsd("glm-5-turbo", usage(1_000_000, 1_000)), undefined);
  assert.equal(usageCostNanoUsd("my-custom-glm", usage(1_000_000, 1_000)), undefined);
});

test("a count the provider mangled is left unpriced rather than priced badly", () => {
  const mangled: Usage[] = [
    // The client passes a non-numeric prompt count through untouched.
    { inputTokens: "many" as unknown as number, outputTokens: 100, totalTokens: 1100 },
    // A frame with no prompt count at all reads as zero input.
    { inputTokens: 0, outputTokens: 100, totalTokens: 100 },
    // A frame with no completion count reads as zero output, but its total gives it away.
    { inputTokens: 1000, outputTokens: 0, totalTokens: 1100 },
    { inputTokens: -100, outputTokens: 100, totalTokens: 0 },
    { inputTokens: 1000, outputTokens: 0.5, totalTokens: 1000 },
    { inputTokens: 1000, outputTokens: 100, totalTokens: 1100, cachedReadTokens: 2000 },
  ];
  for (const bad of mangled) {
    assert.equal(usageCostNanoUsd("glm-5.4", bad), undefined);
  }
  // A call that reports nothing cost nothing.
  assert.equal(usageCostNanoUsd("glm-5.4", usage(0, 0)), 0);
  // Like a model with no rate, it ends cost reporting for the session.
  const cost = new SessionCost(true);
  cost.record("glm-5.4", mangled[0]);
  cost.record("glm-5.4", usage(1000, 100));
  assert.equal(cost.reported, undefined);
});

test("the session cost adds every call to one cumulative USD total", () => {
  const cost = new SessionCost(true);
  assert.deepEqual(cost.reported, { amount: 0, currency: "USD" });
  cost.record("glm-5.4", usage(1_000, 100));
  assert.deepEqual(cost.reported, { amount: 0.00184, currency: "USD" });
  cost.record("glm-5.3-flash", usage(100, 20));
  assert.deepEqual(cost.reported, { amount: 0.001865, currency: "USD" });
  cost.record("glm-5.4", undefined);
  assert.deepEqual(cost.reported, { amount: 0.001865, currency: "USD" });
});

test("one unpriced call leaves the session cost unreported from then on", () => {
  const cost = new SessionCost(true);
  cost.record("glm-5.4", usage(1_000, 100));
  cost.record("glm-5-turbo", usage(1_000, 100));
  assert.equal(cost.reported, undefined);
  cost.record("glm-5.4", usage(1_000, 100));
  assert.equal(cost.reported, undefined);
});

test("nothing is reported while cost reporting is off", () => {
  const cost = new SessionCost(false);
  cost.record("glm-5.4", usage(1_000, 100));
  assert.equal(cost.reported, undefined);
});

test("a completed call that reports no usage ends cost reporting", () => {
  const cost = new SessionCost(true);
  cost.record("glm-5.4", usage(1_000, 100));
  cost.unreported();
  cost.record("glm-5.4", usage(1_000, 100));
  assert.equal(cost.reported, undefined);
});
