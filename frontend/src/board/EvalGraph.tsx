import { useMemo, type MouseEvent } from "react";
import { criticalMoments, GLYPH, type Moment } from "../engine/review";
import { gameAncestor, gameLine, positionName } from "../game/tree";
import { gameMoments, goTo, useApp } from "../store";

const W = 600;
const H = 64;

/** White's winning chances across the game, with the moments that changed it. */
export function EvalGraph() {
  const session = useApp((s) => s.session);
  const reviewed = useApp((s) => s.reviewed);
  const showEngine = useApp((s) => s.showEngine);
  const { tree, review, current } = session;
  const line = useMemo(() => gameLine(tree), [tree]);
  const critical = useMemo(() => criticalMoments(gameMoments(session)), [tree, review]);
  if (reviewed === null || line.length < 2) return null;
  if (!showEngine) return <p className="graph-note">The game graph is hidden along with the engine.</p>;

  const x = (i: number) => (i / (line.length - 1)) * W;
  const points = line.flatMap((n, i) => {
    const found = review[n.id];
    return found ? [`${x(i).toFixed(1)},${(H - (found.win / 100) * H).toFixed(1)}`] : [];
  });
  const start = points[0]?.split(",")[0];
  const end = points.at(-1)?.split(",")[0];
  const here = line.findIndex((n) => n.id === gameAncestor(tree, current));

  const pick = (event: MouseEvent<SVGSVGElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    const index = Math.round(((event.clientX - box.left) / box.width) * (line.length - 1));
    const target = line[Math.max(0, Math.min(line.length - 1, index))];
    if (target) goTo(target.id);
  };

  return (
    <div className="graph">
      <div className="graph-plot">
        {/* Mouse shortcut only: the move list and buttons below do the same job. */}
        <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" onClick={pick} aria-hidden="true">
          <rect width={W} height={H} className="graph-black" />
          {points.length > 1 && (
            <path d={`M${start},${H} L${points.join(" L")} L${end},${H}Z`} className="graph-white" />
          )}
          <line x1="0" x2={W} y1={H / 2} y2={H / 2} className="graph-mid" />
          <line x1={x(here)} x2={x(here)} y1="0" y2={H} className="graph-here" />
        </svg>
        {critical.map((m) => (
          <span
            key={m.node.id}
            className={`graph-dot ${m.severity}`}
            style={{
              left: `${(line.indexOf(m.node) / (line.length - 1)) * 100}%`,
              top: `${100 - (review[m.node.id]?.win ?? 50)}%`,
            }}
          />
        ))}
      </div>
      <div className="moments">
        <span className="dim">
          {reviewed < 1
            ? `Reviewing the game, ${Math.round(reviewed * 100)}%`
            : critical.length
              ? "Critical moments"
              : "No mistakes or blunders found"}
        </span>
        {critical.map((m) => (
          <button
            type="button"
            key={m.node.id}
            className={m.severity}
            aria-pressed={current === m.node.id}
            title={describe(m)}
            onClick={() => goTo(m.node.id)}
          >
            {positionName(tree, m.node.id)}
            {GLYPH[m.severity]}
          </button>
        ))}
      </div>
    </div>
  );
}

const describe = ({ severity, winBefore, winAfter }: Moment) =>
  `${severity === "blunder" ? "Blunder" : "Mistake"}: winning chances went from ` +
  `${winBefore.toFixed(0)}% to ${winAfter.toFixed(0)}%`;
