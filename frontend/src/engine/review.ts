import { Chess } from "chess.js";
import type { Node } from "../game/tree";
import { winPercent, type Line } from "./score";

export type Severity = "inaccuracy" | "mistake" | "blunder";

/** Evaluation of one position in the game. */
export interface Evaluation {
  /** White's winning chances in percent. */
  win: number;
  best: Line | null;
}

export type Review = Record<string, Evaluation>;

export interface Moment {
  node: Node;
  before: Node;
  severity: Severity;
  best: Line | null;
  /** Winning chances of the player who moved. */
  winBefore: number;
  winAfter: number;
}

export const GLYPH: Record<Severity, string> = { inaccuracy: "?!", mistake: "?", blunder: "??" };

export function evaluateEnd(fen: string): Evaluation | null {
  const chess = new Chess(fen);
  if (!chess.isGameOver()) return null;
  if (chess.isCheckmate()) return { win: chess.turn() === "w" ? 0 : 100, best: null };
  return { win: 50, best: null };
}

export function evaluationOf(line: Line): Evaluation {
  return { win: winPercent(line.score), best: line };
}

export function severityOf(drop: number): Severity | null {
  return drop >= 15 ? "blunder" : drop >= 10 ? "mistake" : drop >= 5 ? "inaccuracy" : null;
}

/** Moves in the game that cost the player who made them winning chances. */
export function findMoments(line: Node[], review: Review): Moment[] {
  const moments: Moment[] = [];
  for (let i = 1; i < line.length; i++) {
    const before = line[i - 1]!;
    const after = line[i]!;
    const a = review[before.id];
    const b = review[after.id];
    if (!a || !b || a.best?.moves[0] === after.uci) continue;
    const white = before.fen.split(" ")[1] === "w";
    const winBefore = white ? a.win : 100 - a.win;
    const winAfter = white ? b.win : 100 - b.win;
    const severity = severityOf(winBefore - winAfter);
    if (severity) moments.push({ node: after, before, severity, best: a.best, winBefore, winAfter });
  }
  return moments;
}

export function criticalMoments(moments: Moment[]): Moment[] {
  return moments.filter((m) => m.severity !== "inaccuracy");
}
