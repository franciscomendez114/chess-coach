export interface ChessComGame {
  id: string;
  url: string;
  pgn: string;
  white: { username: string; rating: number | null };
  black: { username: string; rating: number | null };
  result: string;
  time_class: string;
  end_time: number;
}

export interface ChessComMonth {
  username: string;
  months: string[];
  month: string | null;
  games: ChessComGame[];
}

const UNREACHABLE = "The server isn't reachable, so Chess.com games can't be loaded.";

/** "2024-02" as a person would write it. */
export const monthName = (month: string) =>
  new Date(`${month}-15T12:00`).toLocaleDateString(undefined, { month: "long", year: "numeric" });

/** Reads one month of games, the latest by default. `refresh` skips the server's cache. */
export async function fetchMonth(
  username: string,
  month?: string,
  refresh = false,
): Promise<ChessComMonth> {
  const query = new URLSearchParams();
  if (month) query.set("month", month);
  if (refresh) query.set("refresh", "true");
  let response: Response;
  try {
    response = await fetch(`/api/games/chesscom/${encodeURIComponent(username)}?${query}`);
  } catch {
    throw new Error(UNREACHABLE);
  }
  if (response.ok) return (await response.json()) as ChessComMonth;
  if (response.status === 422) throw new Error("That doesn't look like a Chess.com username.");
  const body = (await response.json().catch(() => null)) as { detail?: unknown } | null;
  throw new Error(typeof body?.detail === "string" ? body.detail : UNREACHABLE);
}
