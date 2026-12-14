/** Scores are always from White's point of view. */
export interface Score {
  type: "cp" | "mate";
  value: number;
}

export interface Line {
  moves: string[];
  score: Score;
}

export interface Analysis {
  depth: number;
  lines: Line[];
}

export const NO_ANALYSIS: Analysis = { depth: 0, lines: [] };

/** White's winning chances in percent, using the curve Lichess fitted to real games. */
export function winPercent(score: Score): number {
  if (score.type === "mate") return score.value > 0 ? 100 : 0;
  return 100 / (1 + Math.exp(-0.00368208 * score.value));
}

export function formatScore(score: Score): string {
  if (score.type === "mate") return `${score.value < 0 ? "-" : ""}M${Math.abs(score.value)}`;
  const pawns = score.value / 100;
  const digits = Math.abs(pawns) >= 10 ? 0 : 1;
  const text = pawns.toFixed(digits);
  return Number(text) > 0 ? `+${text}` : Number(text) === 0 ? "0.0" : text;
}

/** Reads a UCI info line. Returns null for anything without an exact score and a line. */
export function parseInfo(
  text: string,
  whiteToMove: boolean,
): { depth: number; rank: number; line: Line } | null {
  if (!text.startsWith("info ") || / (lower|upper)bound /.test(text)) return null;
  const depth = / depth (\d+)/.exec(text);
  const score = / score (cp|mate) (-?\d+)/.exec(text);
  const pv = / pv (.+)$/.exec(text);
  if (!depth || !score || !pv) return null;
  const value = Number(score[2]) * (whiteToMove ? 1 : -1);
  return {
    depth: Number(depth[1]),
    rank: Number(/ multipv (\d+)/.exec(text)?.[1] ?? 1),
    line: {
      moves: pv[1]!.trim().split(/\s+/),
      score: { type: score[1] as Score["type"], value: value || 0 },
    },
  };
}
