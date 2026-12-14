import { LineMoves } from "../game/LineMoves";
import { pathTo } from "../game/tree";
import { currentNode, toggleEngine, useApp } from "../store";
import { evaluateEnd } from "./review";
import { formatScore } from "./score";

export function EnginePanel() {
  const showEngine = useApp((s) => s.showEngine);
  const live = useApp((s) => s.live);
  const error = useApp((s) => s.engineError);
  const at = useApp(currentNode);
  const tree = useApp((s) => s.session.tree);

  let body;
  if (error) body = <p>{error} Reload the page to try again.</p>;
  else if (!showEngine) body = <p>Hidden, so you can think first. The coach can still use it.</p>;
  else if (evaluateEnd(at.fen)) body = <p>The game is over in this position.</p>;
  else if (live.fen !== at.fen || !live.lines.length) body = <p>Thinking…</p>;
  else {
    const path = pathTo(tree, at.id);
    body = live.lines.map((line) => (
      <div className="engine-line" key={line.moves[0]}>
        <span className={`score ${line.score.value < 0 ? "black" : "white"}`}>
          {formatScore(line.score)}
        </span>
        <LineMoves from={path} moves={line.moves.slice(0, 10)} />
      </div>
    ));
  }

  return (
    <div className="engine">
      <div className="engine-head">
        <h2>Stockfish</h2>
        {showEngine && live.depth > 0 && <span className="dim">Depth {live.depth}</span>}
        <label className="switch">
          <input type="checkbox" checked={showEngine} onChange={toggleEngine} />
          Show
        </label>
      </div>
      <div className="engine-lines">{body}</div>
    </div>
  );
}
