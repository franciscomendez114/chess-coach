import { currentPath, showPath, useApp } from "../store";
import { describeLine, startFen } from "./tree";

/** Notation where every move can be clicked to see it on the board. */
export function LineMoves({ from, moves }: { from: string[]; moves: string[] }) {
  const rootFen = useApp((s) => startFen(s.session.tree));
  const here = useApp(currentPath);
  return (
    <span className="line-moves">
      {describeLine(rootFen, from, moves).map((move, i) => {
        const path = [...from, ...moves.slice(0, i + 1)];
        return (
          <button
            type="button"
            key={i}
            aria-current={here === path.join() || undefined}
            onClick={() => showPath(path)}
          >
            {move.number}
            {move.san}
          </button>
        );
      })}
    </span>
  );
}
