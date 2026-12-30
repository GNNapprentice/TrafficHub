export class ConnectionLoss extends Error {}
export type Signal =
  | "Waiting"
  | "Running"
  | "Reconnecting"
  | "Replied"
  | "No reply"
  | "Access error";

export async function waitForReply(
  read: () => Promise<{ state: string; response: unknown } | undefined>,
  signal: (state: Signal) => void,
  pause = (ms: number) =>
    new Promise<void>((resolve) => setTimeout(resolve, ms)),
  now = Date.now,
) {
  const deadline = now() + 110000;
  let failures = 0;
  signal("Waiting");
  while (now() < deadline) {
    await pause(Math.min(1000 * 2 ** failures, 5000));
    let row;
    try {
      row = await read();
    } catch (e) {
      if (!(e instanceof ConnectionLoss)) {
        signal("Access error");
        throw e;
      }
      failures++;
      signal("Reconnecting");
      continue;
    }
    failures = 0;
    if (!row) {
      signal("No reply");
      throw Error("Request unavailable. Check saved studies before retrying.");
    }
    if (row.state === "error" || row.state === "done") {
      signal("Replied");
      if (row.state === "error") throw Error(String(row.response));
      return row.response;
    }
    signal(row.state === "running" ? "Running" : "Waiting");
  }
  signal("No reply");
  throw new ConnectionLoss(
    "No reply. Check the worker and saved studies before resubmitting.",
  );
}
