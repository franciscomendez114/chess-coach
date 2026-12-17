/** Chess.com's time classes, fastest first. */
const ORDER = ["bullet", "blitz", "rapid", "daily"];

/** `null` shows every game. */
export type TimeFilter = string | null;

const rank = (timeClass: string) => {
  const index = ORDER.indexOf(timeClass);
  return index === -1 ? ORDER.length : index;
};

/** The time classes to offer: those among the games, plus the chosen one so it can be cleared. */
export function timeClassesIn(games: { time_class: string }[], chosen: TimeFilter = null) {
  const found = new Set(games.map((g) => g.time_class).filter(Boolean));
  if (chosen) found.add(chosen);
  return [...found].sort((a, b) => rank(a) - rank(b) || a.localeCompare(b));
}

export const withTimeClass = <T extends { time_class: string }>(games: T[], chosen: TimeFilter) =>
  chosen ? games.filter((g) => g.time_class === chosen) : games;

export const timeClassName = (timeClass: string) =>
  timeClass.charAt(0).toUpperCase() + timeClass.slice(1);
