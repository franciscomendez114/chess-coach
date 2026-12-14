import type { Line } from "../engine/score";
import type { Severity } from "../engine/review";

/** The coach contract. Mirrors backend/app/schemas/coach.py. */

export interface PositionPayload {
  fen: string;
  initial_fen: string | null;
  moves: string[];
}

export interface CoachRequest {
  version: 1;
  question: string;
  position: PositionPayload;
  game: { pgn: string; headers: Record<string, string> };
  analysis: { engine: string; depth: number; lines: Line[] } | null;
  references: {
    text: string;
    position: PositionPayload;
    move: string;
    line: Line | null;
    alternatives: Line[];
  }[];
  unresolved: string[];
  moments: {
    position: PositionPayload;
    move: string;
    best: Line | null;
    severity: Severity;
    win_before: number;
    win_after: number;
  }[];
  conversation: {
    role: "player" | "coach";
    text: string;
    fen: string | null;
    lines: { from_moves: string[]; moves: string[] }[];
  }[];
  player: { color: "white" | "black" | null; rating: number | null; weaknesses: string[] };
}

export type CoachEvent =
  | { type: "text"; text: string }
  | { type: "line"; from_moves: string[]; moves: string[] }
  | { type: "suggestions"; questions: string[] }
  | { type: "error"; message: string }
  | { type: "done" };

export type Part =
  | { type: "text"; text: string }
  | { type: "line"; from: string[]; moves: string[] };

export interface Message {
  id: string;
  role: "player" | "coach";
  /** Moves from the root to the position the message is about. */
  path: string[];
  fen: string;
  parts: Part[];
  status: "checking" | "waiting" | "streaming" | "done" | "error";
  error?: string;
  suggestions?: string[];
}
