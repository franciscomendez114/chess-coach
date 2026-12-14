import { useState } from "react";
import { formatScore, winPercent, type Score } from "../engine/score";

interface Props {
  score: Score | undefined;
  /** Whether a score is shown or on its way. Otherwise the number is hidden. */
  active: boolean;
  orientation: "white" | "black";
}

export function EvalBar({ score, active, orientation }: Props) {
  // Hold the last score between positions so the bar does not jump through the middle.
  const [held, setHeld] = useState(score);
  if (score && score !== held) setHeld(score);
  return (
    <div
      className={`eval-bar ${orientation}`}
      role="img"
      aria-label={score ? `Evaluation ${formatScore(score)}` : "No evaluation shown"}
    >
      <div style={{ height: `${held ? winPercent(held) : 50}%` }} />
      {active && held && (
        <span className={held.value < 0 ? "black" : "white"}>{formatScore(held)}</span>
      )}
    </div>
  );
}
