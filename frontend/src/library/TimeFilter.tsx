import { timeClassesIn, timeClassName, type TimeFilter } from "./timeControl";

interface Props {
  games: { time_class: string }[];
  value: TimeFilter;
  onChange: (value: TimeFilter) => void;
}

/** Narrows a list of games to one time control. Hidden while there is nothing to choose between. */
export function TimeFilterBar({ games, value, onChange }: Props) {
  const classes = timeClassesIn(games, value);
  if (classes.length < 2 && !value) return null;
  const count = (timeClass: string) => games.filter((g) => g.time_class === timeClass).length;
  const options: [TimeFilter, string, number][] = [
    [null, "All", games.length],
    ...classes.map((c): [TimeFilter, string, number] => [c, timeClassName(c), count(c)]),
  ];
  return (
    <div className="time-filter" role="group" aria-label="Time control">
      {options.map(([id, label, n]) => (
        <button
          type="button"
          key={id ?? "all"}
          aria-pressed={value === id}
          aria-label={`${label}, ${n} ${n === 1 ? "game" : "games"}`}
          onClick={() => onChange(id)}
        >
          {label} <span>{n}</span>
        </button>
      ))}
    </div>
  );
}
