import { describe, expect, it } from "vitest";
import { DEFAULTS, parseAppearance } from "./appearance/options";
import { findMoments } from "./engine/review";
import { formatScore, parseInfo, winPercent } from "./engine/score";
import { parsePgn, toPgn } from "./game/pgn";
import { matchMove, resolveMentions } from "./game/resolve";
import { timeClassesIn, withTimeClass } from "./library/timeControl";
import {
  addMove, addPath, describeLine, gameAncestor, gameLine, node, pathTo,
  positionName, removeVariation, START_FEN,
} from "./game/tree";

const load = (pgn: string) => parsePgn(pgn)[0]!.tree;

describe("appearance", () => {
  it("keeps valid choices and replaces the rest with defaults", () => {
    const saved = JSON.stringify({ theme: "navy", board: "plaid", chatSize: 4, extra: "x" });
    expect(parseAppearance(saved)).toEqual({ ...DEFAULTS, theme: "navy" });
  });

  it("survives missing or damaged settings", () => {
    for (const saved of [null, "", "{", "null", "3", "[]"]) {
      expect(parseAppearance(saved)).toEqual(DEFAULTS);
    }
  });
});

describe("pgn", () => {
  it("keeps variations and comments through a round trip", () => {
    const text = `[White "A \\"B\\""]\n\n1. e4 {Best [%clk 0:01]} e5 (1... c5 2. Nf3 (2. c3 d5) 2... d6) 2. Nf3! $1 Nc6 1/2-1/2`;
    const game = parsePgn(text)[0]!;
    expect(gameLine(game.tree).map((n) => n.san).slice(1)).toEqual(["e4", "e5", "Nf3", "Nc6"]);
    const again = parsePgn(toPgn(game.headers, game.tree))[0]!;
    expect(again).toEqual(game);
    expect(toPgn(game.headers, game.tree)).toContain("(1... c5 2. Nf3 (2. c3 d5) 2... d6)");
  });

  it("splits files with several games, with and without headers", () => {
    expect(parsePgn(`[White "A"]\n\n1. e4 *\n\n[White "B"]\n\n1. d4 d5 *`)).toHaveLength(2);
    expect(parsePgn("1. e4 e5 1-0 1. d4 *")).toHaveLength(2);
    expect(parsePgn("")).toHaveLength(0);
  });

  it("names the move it cannot read", () => {
    expect(() => parsePgn("1. e4 e5 2. Ke3")).toThrow("2. Ke3");
  });
});

describe("tree", () => {
  it("branches without touching the game", () => {
    const tree = load("1. e4 e5 2. Nf3 *");
    const [branched, id] = addPath(tree, ["e2e4", "c7c5", "g1f3"]);
    expect(gameLine(branched).map((n) => n.san)).toEqual(["", "e4", "e5", "Nf3"]);
    expect(positionName(branched, id)).toBe("2.Nf3");
    expect(node(branched, gameAncestor(branched, id)).san).toBe("e4");
    expect(pathTo(branched, id)).toEqual(["e2e4", "c7c5", "g1f3"]);
    const [pruned, at] = removeVariation(branched, id);
    expect(node(pruned, at).san).toBe("e4");
    expect(Object.keys(pruned.nodes)).toHaveLength(4);
    expect(removeVariation(tree, "1")).toEqual([tree, "1"]);
  });

  it("finds existing moves and rejects illegal ones", () => {
    const tree = load("1. e4 *");
    expect(addMove(tree, "0", "e2e4")).toEqual([tree, "1"]);
    expect(() => addMove(tree, "0", "e2e5")).toThrow();
  });

  it("numbers lines", () => {
    const text = describeLine(START_FEN, ["e2e4"], ["e7e5", "g1f3", "b8c6"]);
    expect(text.map((m) => (m.number ?? "") + m.san)).toEqual(["1...e5", "2.Nf3", "Nc6"]);
  });
});

describe("resolving moves in questions", () => {
  // After 17. Kf1; Black's 17...Be6 follows.
  const century = load(
    "1. Nf3 Nf6 2. c4 g6 3. Nc3 Bg7 4. d4 O-O 5. Bf4 d5 6. Qb3 dxc4 7. Qxc4 c6 8. e4 Nbd7 " +
      "9. Rd1 Nb6 10. Qc5 Bg4 11. Bg5 Na4 12. Qa3 Nxc3 13. bxc3 Nxe4 14. Bxe7 Qb6 15. Bc4 Nxc3 " +
      "16. Bc5 Rfe8+ 17. Kf1 Be6 *",
  );
  const line = gameLine(century);
  const before = pathTo(century, line[33]!.id);
  const after = pathTo(century, line[34]!.id);
  const be6 = { from: before, moves: ["g4e6", "c5b6", "e6c4", "f1g1"] };
  const ask = (q: string, at = before, shown = [be6]) => {
    const { mentions, unresolved } = resolveMentions(q, START_FEN, at, shown);
    return [...mentions.map((m) => `${m.path.length}:${m.move}`), ...unresolved.map((u) => `?${u}`)];
  };

  it("reads a move in the current position", () => {
    expect(ask("Why is Be6 recommended here?", before, [])).toEqual(["33:g4e6"]);
  });
  it("reads the move that was just played", () => {
    expect(ask("Why is Be6 good?", after, [])).toEqual(["33:g4e6"]);
  });
  it("puts replies after the move under discussion", () => {
    expect(ask("What happens if White responds with Bxe6?")).toEqual(["34:c4e6"]);
    expect(ask("What if White replies Bxe6?", after)).toEqual(["34:c4e6"]);
  });
  it("puts alternatives before it", () => {
    expect(ask("Would Qc7 be better instead?")).toEqual(["33:b6c7"]);
    expect(ask("Would Qc7 be better instead?", after)).toEqual(["33:b6c7"]);
  });
  it("follows a sequence and a choice", () => {
    expect(ask("What happens after Be6 Bxe6?", before, [])).toEqual(["33:g4e6", "34:c4e6"]);
    expect(ask("Be6 or Qc7?", before, [])).toEqual(["33:g4e6", "33:b6c7"]);
  });
  it("reports illegal moves and ignores squares", () => {
    expect(ask("Why not Qh8?")).toEqual(["?Qh8"]);
    expect(ask("Is the pawn on d4 weak?")).toEqual([]);
    expect(ask("Can a better player explain this?")).toEqual([]);
  });
  it("accepts loose notation", () => {
    expect(matchMove(START_FEN, "nf3")?.lan).toBe("g1f3");
    expect(matchMove(START_FEN, "Ngf3")?.lan).toBe("g1f3");
    expect(matchMove(START_FEN, "e2e4")?.lan).toBe("e2e4");
    expect(matchMove("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a8=N")?.lan).toBe("a7a8n");
    expect(matchMove("4k3/8/8/8/8/8/8/4K2R w K - 0 1", "0-0")?.lan).toBe("e1g1");
  });
});

describe("evaluation", () => {
  it("parses engine output from White's point of view", () => {
    const text = "info depth 9 seldepth 12 multipv 2 score cp 35 nodes 1 nps 1 time 1 pv e7e5 g1f3";
    expect(parseInfo(text, false)).toEqual({
      depth: 9, rank: 2, line: { moves: ["e7e5", "g1f3"], score: { type: "cp", value: -35 } },
    });
    expect(parseInfo("info depth 9 score cp 35 lowerbound nodes 1 pv e7e5", true)).toBeNull();
  });
  it("formats scores", () => {
    expect(formatScore({ type: "cp", value: -4 })).toBe("0.0");
    expect(formatScore({ type: "cp", value: 134 })).toBe("+1.3");
    expect(formatScore({ type: "mate", value: -3 })).toBe("-M3");
    expect(winPercent({ type: "cp", value: 0 })).toBe(50);
  });
  it("finds the moves that lost winning chances", () => {
    const moves = gameLine(load("1. e4 e5 2. Ke2 *"));
    const evaluation = (win: number) => ({ win, best: null });
    const review = Object.fromEntries(moves.map((n, i) => [n.id, evaluation([52, 53, 54, 40][i]!)]));
    const found = findMoments(moves, review);
    expect(found.map((m) => [m.node.san, m.severity])).toEqual([["Ke2", "mistake"]]);
  });
});

describe("time control filter", () => {
  const games = ["rapid", "bullet", "blitz", "rapid", "daily", ""].map((time_class, id) => ({
    id,
    time_class,
  }));

  it("offers the time classes present, fastest first", () => {
    expect(timeClassesIn(games)).toEqual(["bullet", "blitz", "rapid", "daily"]);
    expect(timeClassesIn([{ time_class: "blitz" }])).toEqual(["blitz"]);
  });

  it("keeps the chosen class on offer even when no game has it", () => {
    expect(timeClassesIn([{ time_class: "blitz" }], "rapid")).toEqual(["blitz", "rapid"]);
  });

  it("shows only games of the chosen class, or all of them", () => {
    expect(withTimeClass(games, "rapid").map((g) => g.id)).toEqual([0, 3]);
    expect(withTimeClass(games, null)).toBe(games);
  });
});
