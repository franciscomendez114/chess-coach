import { Chess, type Move } from "chess.js";
import { playUci } from "./tree";

/** A line already shown in the conversation. */
export interface ShownLine {
  from: string[];
  moves: string[];
}

export interface Mention {
  text: string;
  /** Moves from the root to the position the move would be played in. */
  path: string[];
  fen: string;
  move: string;
}

const MENTION =
  /\b(?:O-O-O|O-O|0-0-0|0-0|[KQRBNkqrbn][a-h]?[1-8]?x?[a-h][1-8]|[a-h]x[a-h][1-8](?:=?[QRBN])?|[a-h][1-8](?:=?[QRBN])?)(?![a-z0-9])[+#]?/g;

/** Finds the legal move a piece of notation refers to, tolerating loose spelling. */
export function matchMove(fen: string, text: string): Move | null {
  const token = text.trim().replace(/[+#!?]+$/, "").replace(/0/g, "O");
  const moves = new Chess(fen).moves({ verbose: true });
  if (/^O-O(-O)?$/i.test(token)) {
    return moves.find((m) => m.san.replace(/[+#]/, "") === token.toUpperCase()) ?? null;
  }
  if (/^[a-h][1-8][a-h][1-8][qrbn]?$/.test(token)) {
    const exact = moves.find((m) => m.lan === token);
    if (exact) return exact;
  }
  const exact = moves.find((m) => m.san.replace(/[+#]/, "") === token);
  if (exact) return exact;
  const parts = /^([KQRBNkqrbn])?([a-h])?([1-8])?x?([a-h][1-8])(?:=?([QRBNqrbn]))?$/.exec(token);
  if (parts) {
    const [, piece, file, rank, to, promotion] = parts;
    const found = moves.find(
      (m) =>
        m.to === to &&
        m.piece === (piece?.toLowerCase() ?? "p") &&
        (!file || m.from[0] === file) &&
        (!rank || m.from[1] === rank) &&
        (!m.promotion || m.promotion === (promotion?.toLowerCase() ?? "q")),
    );
    if (found) return found;
  }
  // "bxc3" in lower case reads as a bishop above, but may be a pawn.
  const pawn = /^([a-h])x([a-h][1-8])$/.exec(token);
  return pawn
    ? (moves.find((m) => m.piece === "p" && m.from[0] === pawn[1] && m.to === pawn[2]) ?? null)
    : null;
}

const startsWith = (path: string[], prefix: string[]) => prefix.every((m, i) => path[i] === m);

/**
 * Works out which moves a question names, and in which position each would be played.
 * "What if Black replies Re8?" belongs after the move under discussion; "would Bg5 be
 * better?" belongs before it. Only legal readings are accepted.
 */
export function resolveMentions(
  question: string,
  rootFen: string,
  current: string[],
  shown: ShownLine[],
): { mentions: Mention[]; unresolved: string[] } {
  const replying = /\b(what if|what happens|respon\w+|repl\w+|answers?|after|then)\b/i.test(question);
  const replacing = /\b(instead|better|worse|rather|why not|alternative)\b/i.test(question);

  const focus = shown.find(
    (line) => line.moves.length && (startsWith(current, line.from) || startsWith(line.from, current)),
  );
  const focusAfter = focus && [...focus.from, focus.moves[0]!];
  const parent = current.length ? current.slice(0, -1) : undefined;

  const mentions: Mention[] = [];
  const unresolved: string[] = [];

  for (const match of question.matchAll(MENTION)) {
    const text = match[0];
    const lead = question.slice(0, match.index);
    const square = /^[a-h][1-8]$/.test(text);
    if (square && /\b(on|at|from|to|the|square|of|control\w*|weak)\s+$/i.test(lead)) continue;
    const side = /\b(white|black)(?:'s)?(?:\s+\w+){0,3}\s*$/i.exec(lead)?.[1]?.toLowerCase();

    const previous = mentions.at(-1);
    const previousAfter = previous && [...previous.path, previous.move];
    const deeper = focus ? focus.moves.slice(1).map((_, i) => [...focus.from, ...focus.moves.slice(0, i + 2)]) : [];
    const movedOn = focus && current.length > focus.from.length;

    let order: (string[] | undefined)[];
    if (replying) {
      order = movedOn
        ? [previousAfter, current, focusAfter, parent, focus?.from, ...deeper]
        : [previousAfter, focusAfter, current, focus?.from, parent, ...deeper];
    } else if (replacing) {
      order = [previous?.path, focus?.from, current, parent, previousAfter, focusAfter, ...deeper];
    } else {
      order = [previous?.path, current, focus?.from, parent, previousAfter, focusAfter, ...deeper];
    }

    const find = (path: string[] | undefined): Mention | null => {
      if (!path) return null;
      const chess = new Chess(rootFen);
      for (const uci of path) playUci(chess, uci);
      const toMove = chess.turn() === "w" ? "white" : "black";
      if (side && side !== toMove) return null;
      const move = matchMove(chess.fen(), text);
      return move && { text, path, fen: chess.fen(), move: move.lan };
    };

    // "Why is Be6 good?" asked while looking at the position after Be6.
    const played = !previous && parent ? find(parent) : null;
    const justPlayed = played?.move === current.at(-1) ? played : null;
    let found = justPlayed;
    for (const path of order) {
      if (found) break;
      found = find(path);
    }
    if (!found) {
      if (!square && !unresolved.includes(text)) unresolved.push(text);
    } else if (!mentions.some((m) => m.move === found.move && m.fen === found.fen)) {
      mentions.push(found);
    }
  }
  return { mentions: mentions.slice(0, 6), unresolved: unresolved.slice(0, 6) };
}
