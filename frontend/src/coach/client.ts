import type { CoachEvent, CoachRequest } from "./types";

export class CoachOffline extends Error {}

export async function coachName(): Promise<string | null> {
  try {
    const response = await fetch("/health");
    if (!response.ok) return null;
    return ((await response.json()) as { coach: string }).coach;
  } catch {
    return null;
  }
}

/** Sends a question and yields the answer as it is written. */
export async function* askCoach(
  request: CoachRequest,
  signal: AbortSignal,
): AsyncGenerator<CoachEvent> {
  let response: Response;
  try {
    response = await fetch("/api/coach/messages", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(request),
      signal,
    });
  } catch (error) {
    if (signal.aborted) throw error;
    throw new CoachOffline();
  }
  if (response.status >= 500) throw new CoachOffline();
  if (!response.ok || !response.body) {
    throw new Error("The coach couldn't read that question. Try rephrasing it.");
  }

  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { done, value } = await reader.read();
    buffer += value ?? "";
    const rows = buffer.split("\n");
    buffer = done ? "" : rows.pop()!;
    for (const row of rows) if (row.trim()) yield JSON.parse(row) as CoachEvent;
    if (done) return;
  }
}
