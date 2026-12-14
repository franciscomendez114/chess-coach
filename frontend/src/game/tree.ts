import { Chess, type Move } from "chess.js";

export const START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

export interface Node {
  id: string;
  parent: string | null;
  /** The first child continues the line; the others are variations. */
  children: string[];
  san: string;
  uci: string;
  fen: string;
  /** Part of the game as it was played. These nodes are never changed or removed. */
  game: boolean;
  comment?: string;
}

/** Immutable: every operation returns a new tree. */
export interface Tree {
  root: string;
  next: number;
  nodes: Record<string, Node>;
}

export function createTree(fen = START_FEN): Tree {
  const root: Node = { id: "0", parent: null, children: [], san: "", uci: "", fen, game: true };
  return { root: root.id, next: 1, nodes: { [root.id]: root } };
}

export function node(tree: Tree, id: string): Node {
  const found = tree.nodes[id];
  if (!found) throw new Error(`no node ${id}`);
  return found;
}

export function playUci(chess: Chess, uci: string): Move {
  return chess.move({ from: uci.slice(0, 2), to: uci.slice(2, 4), promotion: uci[4] });
}

/** The board after `moves`. Throws if one is illegal. */
export function replay(rootFen: string, moves: string[]): Chess {
  const chess = new Chess(rootFen);
  for (const uci of moves) playUci(chess, uci);
  return chess;
}

/** The position the tree starts from. */
export const startFen = (tree: Tree): string => node(tree, tree.root).fen;

export const whiteToMove = (fen: string): boolean => fen.split(" ")[1] !== "b";

/** Adds a move after `parent`, or finds it if it is already there. Throws if illegal. */
export function addMove(tree: Tree, parent: string, uci: string, game = false): [Tree, string] {
  const from = node(tree, parent);
  const existing = from.children.find((id) => node(tree, id).uci === uci);
  if (existing) return [tree, existing];
  const move = playUci(new Chess(from.fen), uci);
  const id = String(tree.next);
  const child: Node = {
    id,
    parent,
    children: [],
    san: move.san,
    uci: move.lan,
    fen: move.after,
    game,
  };
  return [
    {
      ...tree,
      next: tree.next + 1,
      nodes: {
        ...tree.nodes,
        [parent]: { ...from, children: [...from.children, id] },
        [id]: child,
      },
    },
    id,
  ];
}

/** Plays a list of moves from the root, creating variations where needed. */
export function addPath(tree: Tree, path: string[]): [Tree, string] {
  let id = tree.root;
  for (const uci of path) [tree, id] = addMove(tree, id, uci);
  return [tree, id];
}

/** Moves from the root to a node, in UCI. */
export function pathTo(tree: Tree, id: string): string[] {
  const path: string[] = [];
  for (let at = node(tree, id); at.parent !== null; at = node(tree, at.parent)) path.push(at.uci);
  return path.reverse();
}

/** The node and everything after it along first children. */
export function lineFrom(tree: Tree, id: string): Node[] {
  const line: Node[] = [];
  for (let at: Node | undefined = node(tree, id); at; ) {
    line.push(at);
    const next: string | undefined = at.children[0];
    at = next ? node(tree, next) : undefined;
  }
  return line;
}

export function gameLine(tree: Tree): Node[] {
  return lineFrom(tree, tree.root).filter((n) => n.game);
}

export function hasGame(tree: Tree): boolean {
  return gameLine(tree).length > 1;
}

/** The last position of the original game before a variation began. */
export function gameAncestor(tree: Tree, id: string): string {
  let at = node(tree, id);
  while (!at.game && at.parent !== null) at = node(tree, at.parent);
  return at.id;
}

/** Removes the variation containing `id`, back to where it left its parent line. */
export function removeVariation(tree: Tree, id: string): [Tree, string] {
  let at = node(tree, id);
  if (at.game || at.parent === null) return [tree, id];
  while (at.parent !== null) {
    const parent = node(tree, at.parent);
    if (parent.game || parent.children[0] !== at.id) break;
    if (parent.parent === null) break;
    at = parent;
  }
  const parent = node(tree, at.parent!);
  const nodes = { ...tree.nodes };
  const drop = [at.id];
  for (let next = drop.pop(); next; next = drop.pop()) {
    drop.push(...(nodes[next]?.children ?? []));
    delete nodes[next];
  }
  nodes[parent.id] = { ...parent, children: parent.children.filter((c) => c !== at.id) };
  return [{ ...tree, nodes }, parent.id];
}

/** "17." before a White move, "17..." before a Black one. Takes the position before the move. */
export function moveNumber(fenBefore: string): { text: string; white: boolean } {
  const white = whiteToMove(fenBefore);
  return { text: `${fenBefore.split(" ")[5] ?? 1}${white ? "." : "..."}`, white };
}

/** How a position is named in conversation, such as "17...Be6" or "the starting position". */
export function positionName(tree: Tree, id: string): string {
  const at = node(tree, id);
  if (at.parent === null) return "the starting position";
  return moveNumber(node(tree, at.parent).fen).text + at.san;
}

export interface LineMove {
  san: string;
  number: string | null;
}

const lineCache = new Map<string, LineMove[]>();

/** Notation for a line. Returns what is legal and stops at the first move that is not. */
export function describeLine(rootFen: string, from: string[], moves: string[]): LineMove[] {
  const key = `${rootFen}|${from.join(" ")}|${moves.join(" ")}`;
  const cached = lineCache.get(key);
  if (cached) return cached;
  const result: LineMove[] = [];
  try {
    const chess = replay(rootFen, from);
    for (const uci of moves) {
      const { text, white } = moveNumber(chess.fen());
      const { san } = playUci(chess, uci);
      result.push({ san, number: white || result.length === 0 ? text : null });
    }
  } catch {
    // Keep the legal part.
  }
  if (lineCache.size > 2000) lineCache.clear();
  lineCache.set(key, result);
  return result;
}
