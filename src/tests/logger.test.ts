import test from "node:test";
import assert from "node:assert/strict";
import { maskSecret } from "../llm/logger.js";

test("maskSecret does not keep a suffix of the key", () => {
  assert.equal(maskSecret("abcdefgh"), "****");
  assert.equal(maskSecret("abcde"), "****");
  assert.equal(maskSecret("ab"), "****");
  assert.equal(maskSecret(""), "");
});
