import test from "node:test";
import assert from "node:assert/strict";
import { ConnectionLoss, waitForReply } from "./src/queue.ts";

test("lost reads back off, then recover the original result", async () => {
  const states = [],
    delays = [];
  const replies = [
    new ConnectionLoss(),
    new ConnectionLoss(),
    { state: "running" },
    { state: "done", response: 42 },
  ];
  const result = await waitForReply(
    async () => {
      const reply = replies.shift();
      if (reply instanceof Error) throw reply;
      return reply;
    },
    (s) => states.push(s),
    async (ms) => delays.push(ms),
  );
  assert.equal(result, 42);
  assert.deepEqual(delays, [1000, 2000, 4000, 1000]);
  assert.deepEqual(states, [
    "Waiting",
    "Reconnecting",
    "Reconnecting",
    "Running",
    "Replied",
  ]);
});
test("access denial, missing requests and worker errors stop immediately", async () => {
  for (const reply of [
    new Error("denied"),
    undefined,
    { state: "error", response: "invalid" },
  ]) {
    let reads = 0;
    await assert.rejects(
      waitForReply(
        async () => {
          reads++;
          if (reply instanceof Error) throw reply;
          return reply;
        },
        () => {},
        async () => {},
      ),
      /denied|unavailable|invalid/,
    );
    assert.equal(reads, 1);
  }
});
test("prolonged disconnection has a deadline", async () => {
  let clock = 0;
  await assert.rejects(
    waitForReply(
      async () => {
        throw new ConnectionLoss();
      },
      () => {},
      async (ms) => {
        clock += ms;
      },
      () => clock,
    ),
    ConnectionLoss,
  );
  assert.ok(clock >= 110000 && clock < 115000);
});
