import { create } from "zustand";
import { openPgn, resume } from "../store";
import { fetchMonth, type ChessComGame } from "./chesscom";

/** The player's own Chess.com account: a remembered public username, not a login. */
interface Account {
  username: string | null;
  /** Newest first. */
  games: ChessComGame[];
  /** Every month with games, newest first. */
  months: string[];
  loaded: string[];
  status: "idle" | "loading" | "earlier";
  error: string | null;
  checkedAt: number;
}

const KEY = "chess-coach:username";
const ENOUGH = 15;
const FIRST_MONTHS = 3;
const STALE_AFTER = 5 * 60_000;

const empty: Omit<Account, "username"> = {
  games: [],
  months: [],
  loaded: [],
  status: "idle",
  error: null,
  checkedAt: 0,
};

export const useAccount = create<Account>()(() => ({
  ...empty,
  username: localStorage.getItem(KEY),
}));
const get = useAccount.getState;
const set = useAccount.setState;

const sameName = (a: string, b: string) => a.toLowerCase() === b.toLowerCase();

/** Loads a month into the list. Results for an account that was since changed are dropped. */
async function load(username: string, month?: string, refresh = false) {
  const found = await fetchMonth(username, month, refresh);
  if (get().username !== username) return;
  set((s) => {
    const games = new Map([...s.games, ...found.games].map((g) => [g.id, g]));
    return {
      games: [...games.values()].sort((a, b) => b.end_time - a.end_time),
      months: found.months,
      loaded: found.month ? [...new Set([...s.loaded, found.month])] : s.loaded,
    };
  });
}

export const earlierMonth = ({ months, loaded }: Account) => months.find((m) => !loaded.includes(m));

/** Shows progress while `work` runs and keeps its error, unless the account changes meanwhile. */
async function during(
  status: "loading" | "earlier",
  username: string,
  work: () => Promise<void>,
) {
  set({ status, error: null });
  try {
    await work();
  } catch (e) {
    if (get().username === username) set({ error: (e as Error).message });
  } finally {
    if (get().username === username) set({ status: "idle" });
  }
}

/** Looks for new games. Early in a month, also reaches back so the list is not nearly empty. */
export async function refreshGames(force = false) {
  const { username, status } = get();
  if (!username || status !== "idle") return;
  await during("loading", username, async () => {
    await load(username, undefined, force);
    while (
      get().username === username &&
      get().games.length < ENOUGH &&
      get().loaded.length < FIRST_MONTHS
    ) {
      const month = earlierMonth(get());
      if (!month) break;
      await load(username, month);
    }
    if (get().username === username) set({ checkedAt: Date.now() });
  });
}

export async function loadEarlier() {
  const { username, status } = get();
  const month = earlierMonth(get());
  if (!username || !month || status !== "idle") return;
  await during("earlier", username, () => load(username, month));
}

/** Remembers a username once Chess.com confirms it. Throws a readable error otherwise. */
export async function connect(username: string) {
  const found = await fetchMonth(username);
  localStorage.setItem(KEY, username);
  set({
    ...empty,
    username,
    games: found.games,
    months: found.months,
    loaded: found.month ? [found.month] : [],
  });
  void refreshGames();
}

/** Forgets the username. Games already opened stay saved. */
export function disconnect() {
  localStorage.removeItem(KEY);
  set({ ...empty, username: null });
}

window.addEventListener("focus", () => {
  if (Date.now() - get().checkedAt > STALE_AFTER) void refreshGames();
});

/** A game as seen by one of its players. */
export function perspective(game: ChessComGame, username: string) {
  const color = sameName(game.black.username, username) ? "black" : "white";
  const won = game.result === (color === "black" ? "0-1" : "1-0");
  return {
    color,
    opponent: color === "black" ? game.white : game.black,
    result: game.result === "1/2-1/2" ? "Draw" : won ? "Won" : "Lost",
  } as const;
}

/** Opens a game, or returns to it if it was opened before. */
export async function openChessComGame(game: ChessComGame, username: string) {
  if (resume(game.url)) return;
  const { color } = perspective(game, username);
  const mine = get().username;
  await openPgn(game.pgn, {
    source: game.url,
    orientation: color,
    // Looking through someone else's games does not make the player that person.
    playerColor: !mine || sameName(mine, username) ? color : null,
  });
}
