import { openDB, type DBSchema, type IDBPDatabase } from "idb";
import type { Message } from "../coach/types";
import type { Review } from "../engine/review";
import { START_FEN, type Tree } from "../game/tree";

/** One analysis: a game, its variations, and the conversation about it. */
export interface Session {
  id: string;
  /** Where it came from, so opening the same game twice resumes the same session. */
  source: string | null;
  headers: Record<string, string>;
  tree: Tree;
  current: string;
  orientation: "white" | "black";
  playerColor: "white" | "black" | null;
  messages: Message[];
  review: Review;
  createdAt: number;
  updatedAt: number;
}

interface Schema extends DBSchema {
  sessions: { key: string; value: Session; indexes: { updatedAt: number } };
}

let connection: Promise<IDBPDatabase<Schema>> | undefined;
const forget = () => (connection = undefined);

/** One shared connection. If it fails or closes, the next call opens another. */
function db() {
  if (!connection) {
    connection = openDB<Schema>("chess-coach", 1, {
      upgrade(database) {
        database.createObjectStore("sessions", { keyPath: "id" }).createIndex("updatedAt", "updatedAt");
      },
      terminated: forget,
    });
    connection.catch(forget);
  }
  return connection;
}

export async function saveSession(session: Session): Promise<void> {
  await (await db()).put("sessions", session);
}

/** Newest first. */
export async function listSessions(): Promise<Session[]> {
  return (await (await db()).getAllFromIndex("sessions", "updatedAt")).reverse();
}

export async function deleteSession(id: string): Promise<void> {
  await (await db()).delete("sessions", id);
}

/** Nothing worth keeping: a fresh board with no moves or questions. */
export function isBlank({ source, tree, messages }: Session): boolean {
  const root = tree.nodes[tree.root];
  return !source && !messages.length && !root?.children.length && root?.fen === START_FEN;
}

export function sessionTitle({ headers }: Pick<Session, "headers">): string {
  const { White, Black } = headers;
  const known = (name?: string) => name && name !== "?";
  if (known(White) || known(Black)) return `${White ?? "White"} – ${Black ?? "Black"}`;
  return headers.Event && headers.Event !== "?" ? headers.Event : "Free analysis";
}
