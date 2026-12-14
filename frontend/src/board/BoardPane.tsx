import { Chess, type Move, type Square } from "chess.js";
import { useMemo, useState, type CSSProperties } from "react";
import { Chessboard, defaultPieces } from "react-chessboard";
import { useAppearance } from "../appearance/appearance";
import { BOARDS } from "../appearance/options";
import { hasGame, positionName } from "../game/tree";
import { currentNode, dropVariation, flip, play, returnToGame, step, useApp } from "../store";
import { EvalBar } from "./EvalBar";
import { EvalGraph } from "./EvalGraph";

const FILL = "inset 0 0 0 100px";
const PIECES: Record<string, string> = { q: "queen", n: "knight", r: "rook", b: "bishop" };

export function BoardPane() {
  const session = useApp((s) => s.session);
  const at = useApp(currentNode);
  const live = useApp((s) => s.live);
  const showEngine = useApp((s) => s.showEngine);
  const engineError = useApp((s) => s.engineError);
  const colors = BOARDS[useAppearance((s) => s.board)];
  const [selected, setSelected] = useState<{ square: string; node: string } | null>(null);
  const [promotion, setPromotion] = useState<{ moves: Move[]; node: string } | null>(null);

  const chess = useMemo(() => new Chess(at.fen), [at.fen]);
  const moves = useMemo(() => chess.moves({ verbose: true }), [chess]);
  const turn = chess.turn();
  const origin = selected?.node === at.id ? selected.square : null;

  const attempt = (from: string, to: string): boolean => {
    const options = moves.filter((m) => m.from === from && m.to === to);
    if (!options[0]) return false;
    setSelected(null);
    if (options[0].promotion) {
      const order = Object.keys(PIECES);
      options.sort((a, b) => order.indexOf(a.promotion!) - order.indexOf(b.promotion!));
      setPromotion({ moves: options, node: at.id });
      return false;
    }
    play(options[0].lan);
    return true;
  };

  const onSquare = (square: string) => {
    if (origin && moves.some((m) => m.from === origin && m.to === square)) {
      attempt(origin, square);
      return;
    }
    const own = chess.get(square as Square)?.color === turn;
    setSelected(own && square !== origin ? { square, node: at.id } : null);
  };

  const squareStyles: Record<string, CSSProperties> = {};
  if (at.uci) {
    for (const square of [at.uci.slice(0, 2), at.uci.slice(2, 4)]) {
      squareStyles[square] = { boxShadow: `${FILL} ${colors.lastMove}` };
    }
  }
  if (chess.isCheck()) {
    const king = chess.findPiece({ type: "k", color: turn })[0];
    if (king) {
      squareStyles[king] = {
        background: "radial-gradient(circle, #e5402e 25%, rgb(229 64 46 / 0.5) 55%, transparent 80%)",
      };
    }
  }
  if (origin) {
    squareStyles[origin] = { boxShadow: `${FILL} ${colors.picked}` };
    for (const move of moves.filter((m) => m.from === origin)) {
      squareStyles[move.to] = {
        ...squareStyles[move.to],
        backgroundImage: move.captured
          ? "radial-gradient(circle, transparent 62%, rgb(29 19 22 / 0.4) 63%)"
          : "radial-gradient(circle, rgb(29 19 22 / 0.4) 17%, transparent 18%)",
      };
    }
  }

  const best = showEngine && live.fen === at.fen ? live.lines[0] : undefined;
  const hint = best?.moves[0];
  const offGame = !at.game && hasGame(session.tree);
  const { orientation } = session;

  return (
    <section className="board-pane" aria-label="Board">
      <PlayerStrip color={orientation === "white" ? "black" : "white"} />
      <div className="board-row">
        <EvalBar
          score={best?.score}
          active={showEngine && !engineError && !chess.isGameOver()}
          orientation={orientation}
        />
        <div className="board">
          <Chessboard
            options={{
              id: "main",
              position: at.fen,
              boardOrientation: orientation,
              animationDurationInMs: 160,
              lightSquareStyle: { backgroundColor: colors.light },
              darkSquareStyle: { backgroundColor: colors.dark },
              lightSquareNotationStyle: { color: colors.onLight },
              darkSquareNotationStyle: { color: colors.onDark },
              dropSquareStyle: { boxShadow: `inset 0 0 0 4px ${colors.picked}` },
              squareStyles,
              arrows: hint
                ? [{ startSquare: hint.slice(0, 2), endSquare: hint.slice(2, 4), color: colors.arrow }]
                : [],
              canDragPiece: ({ piece }) => piece.pieceType[0] === turn,
              onPieceDrag: ({ square }) => square && setSelected({ square, node: at.id }),
              onPieceDrop: ({ sourceSquare, targetSquare }) => {
                setSelected(null);
                return targetSquare !== null && attempt(sourceSquare, targetSquare);
              },
              onSquareClick: ({ square }) => onSquare(square),
            }}
          />
          {promotion?.node === at.id && (
            <div className="promotion" role="dialog" aria-label="Choose a piece">
              {promotion.moves.map((move) => {
                const kind = move.promotion!;
                return (
                  <button
                    type="button"
                    key={kind}
                    autoFocus={kind === "q"}
                    aria-label={`Promote to ${PIECES[kind]}`}
                    onClick={() => {
                      setPromotion(null);
                      play(move.lan);
                    }}
                  >
                    {defaultPieces[move.color + kind.toUpperCase()]?.()}
                  </button>
                );
              })}
              <button type="button" className="cancel" onClick={() => setPromotion(null)}>
                Cancel
              </button>
            </div>
          )}
        </div>
      </div>
      <PlayerStrip color={orientation} />
      <div className="controls">
        <button type="button" aria-label="First move" title="First move (↑)" onClick={() => step("start")}>
          <Icon path="M6 5v14M19 5l-9 7 9 7z" />
        </button>
        <button type="button" aria-label="Previous move" title="Previous move (←)" onClick={() => step("back")}>
          <Icon path="M16 5l-9 7 9 7z" />
        </button>
        <button type="button" aria-label="Next move" title="Next move (→)" onClick={() => step("forward")}>
          <Icon path="M8 5l9 7-9 7z" />
        </button>
        <button type="button" aria-label="Last move" title="Last move (↓)" onClick={() => step("end")}>
          <Icon path="M18 5v14M5 5l9 7-9 7z" />
        </button>
        <button type="button" aria-label="Flip board" title="Flip board (F)" onClick={flip}>
          <Icon path="M7 20V5M3 9l4-4 4 4M17 4v15M13 15l4 4 4-4" line />
        </button>
        <div className="where">
          {offGame ? (
            <>
              <button type="button" onClick={dropVariation}>
                Remove line
              </button>
              <button type="button" className="primary" onClick={returnToGame}>
                Back to game
              </button>
            </>
          ) : (
            <span>
              {at.parent ? `${positionName(session.tree, at.id)}, ` : ""}
              {chess.isCheckmate()
                ? "checkmate"
                : chess.isGameOver()
                  ? "draw"
                  : `${turn === "w" ? "White" : "Black"} to move`}
            </span>
          )}
        </div>
      </div>
      <EvalGraph />
    </section>
  );
}

function PlayerStrip({ color }: { color: "white" | "black" }) {
  const headers = useApp((s) => s.session.headers);
  const you = useApp((s) => s.session.playerColor === color);
  const won = headers.Result === (color === "white" ? "1-0" : "0-1");
  const name = headers[color === "white" ? "White" : "Black"];
  const rating = headers[color === "white" ? "WhiteElo" : "BlackElo"];
  return (
    <div className="player">
      <span className={`swatch ${color}`} />
      <strong>{name && name !== "?" ? name : color === "white" ? "White" : "Black"}</strong>
      {rating && rating !== "?" && <span className="dim">{rating}</span>}
      {you && <span className="dim">You</span>}
      {won && <span className="won">Won</span>}
    </div>
  );
}

function Icon({ path, line = false }: { path: string; line?: boolean }) {
  return (
    <svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true">
      <path
        d={path}
        fill={line ? "none" : "currentColor"}
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}
