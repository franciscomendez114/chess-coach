import { Chess } from "chess.js";
import { addMove, createTree, moveNumber, node, START_FEN, type Tree } from "./tree";

export interface ParsedGame {
  headers: Record<string, string>;
  tree: Tree;
}

const TOKEN =
  /\[\s*(\w+)\s+"((?:[^"\\]|\\.)*)"\s*\]|\{([^}]*)\}|;[^\n]*|^%[^\n]*|[()]|\$\d+|[^\s(){};[\]]+/gm;
const RESULT = /^(1-0|0-1|1\/2-1\/2|\*)$/;

/** Reads every game in a PGN, with variations and comments. Throws a readable error. */
export function parsePgn(text: string): ParsedGame[] {
  const games: ParsedGame[] = [];
  let headers: Record<string, string> = {};
  let tree: Tree | null = null;
  let at = "";
  let stack: string[] = [];

  const begin = () => {
    if (!tree) {
      tree = createTree(headers.FEN ? validFen(headers.FEN) : START_FEN);
      at = tree.root;
      stack = [];
    }
    return tree;
  };
  const finish = () => {
    if (tree || Object.keys(headers).length) games.push({ headers, tree: begin() });
    headers = {};
    tree = null;
  };

  for (const match of text.matchAll(TOKEN)) {
    const [token, key, value, comment] = match;
    if (key !== undefined) {
      if (tree) finish();
      headers[key] = (value ?? "").replace(/\\(.)/g, "$1");
      continue;
    }
    if (comment !== undefined) {
      const clean = comment.replace(/\[%[^\]]*\]/g, "").replace(/\s+/g, " ").trim();
      if (clean && tree) tree = withComment(tree, at, clean);
      continue;
    }
    if (token === "(") {
      const current = begin();
      stack.push(at);
      at = node(current, at).parent ?? current.root;
      continue;
    }
    if (token === ")") {
      at = stack.pop() ?? at;
      continue;
    }
    if (/^[;%$]/.test(token)) continue;
    if (RESULT.test(token)) {
      headers.Result ??= token;
      finish();
      continue;
    }
    const san = token
      .replace(/^\d+\.*/, "")
      .replace(/^\.+/, "")
      .replace(/[!?]+$/, "")
      .replace(/^0-0-0/, "O-O-O")
      .replace(/^0-0/, "O-O");
    if (!san || san === "e.p.") continue;

    let current = begin();
    const before = node(current, at).fen;
    let uci: string;
    try {
      uci = new Chess(before).move(san).lan;
    } catch {
      throw new Error(`I couldn't read ${moveNumber(before).text} ${san}. Check the PGN near that move.`);
    }
    [current, at] = addMove(current, at, uci, stack.length === 0);
    tree = current;
  }
  finish();
  return games;
}

function withComment(tree: Tree, id: string, comment: string): Tree {
  const at = node(tree, id);
  const joined = at.comment ? `${at.comment} ${comment}` : comment;
  return { ...tree, nodes: { ...tree.nodes, [id]: { ...at, comment: joined } } };
}

export function validFen(fen: string): string {
  try {
    return new Chess(fen.trim()).fen();
  } catch {
    throw new Error("That FEN doesn't describe a legal position.");
  }
}

export function toPgn(headers: Record<string, string>, tree: Tree): string {
  const rootFen = node(tree, tree.root).fen;
  const all: Record<string, string> = { ...headers };
  if (rootFen !== START_FEN) Object.assign(all, { SetUp: "1", FEN: rootFen });
  const tags = Object.entries(all).map(
    ([key, value]) => `[${key} "${value.replace(/["\\]/g, "\\$&")}"]`,
  );

  const write = (id: string, numbered: boolean): string[] => {
    const out: string[] = [];
    let parent = node(tree, id);
    let needsNumber = numbered;
    while (parent.children[0]) {
      const [main, ...others] = parent.children;
      out.push(...one(main!, needsNumber));
      needsNumber = Boolean(node(tree, main!).comment) || others.length > 0;
      for (const other of others) {
        const inner = [...one(other, true), ...write(other, Boolean(node(tree, other).comment))];
        out.push(`(${inner.join(" ")})`);
      }
      parent = node(tree, main!);
    }
    return out;
  };
  const one = (id: string, needsNumber: boolean): string[] => {
    const at = node(tree, id);
    const { text, white } = moveNumber(node(tree, at.parent!).fen);
    const out = white || needsNumber ? [text, at.san] : [at.san];
    if (at.comment) out.push(`{${at.comment}}`);
    return out;
  };

  const moves = [...write(tree.root, true), headers.Result ?? "*"].join(" ");
  return tags.length ? `${tags.join("\n")}\n\n${moves}\n` : `${moves}\n`;
}
