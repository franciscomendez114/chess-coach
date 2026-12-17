import { useEffect, useState, type FormEvent } from "react";
import { useApp } from "../store";
import {
  connect, disconnect, earlierMonth, loadEarlier, openChessComGame, perspective, refreshGames,
  useAccount,
} from "./account";
import { monthName } from "./chesscom";
import { TimeFilterBar } from "./TimeFilter";
import { timeClassName, withTimeClass, type TimeFilter } from "./timeControl";

const TIME = "chess-coach:time-class";

const shortDate = (seconds: number) => {
  const date = new Date(seconds * 1000);
  const thisYear = date.getFullYear() === new Date().getFullYear();
  return date.toLocaleDateString(undefined, {
    month: "short",
    day: "numeric",
    year: thisYear ? undefined : "numeric",
  });
};

/** The player's Chess.com games, ready to open. */
export function RecentGames({ search, onOpen }: { search: string; onOpen: () => void }) {
  const account = useAccount();
  const saved = useApp((s) => s.saved);
  const current = useApp((s) => s.session.source);
  const [failed, setFailed] = useState<string | null>(null);
  const [timeClass, setTimeClass] = useState<TimeFilter>(() => localStorage.getItem(TIME));
  const { username, games, status, error } = account;

  useEffect(() => {
    if (username && !useAccount.getState().checkedAt) void refreshGames();
  }, [username]);

  if (!username) return <Connect />;

  const opened = new Set(saved.map((s) => s.source));
  const pickTime = (next: TimeFilter) => {
    setTimeClass(next);
    if (next) localStorage.setItem(TIME, next);
    else localStorage.removeItem(TIME);
  };
  const found = withTimeClass(games, timeClass).filter((g) =>
    `${perspective(g, username).opponent.username} ${g.time_class}`.toLowerCase().includes(search),
  );
  const earlier = earlierMonth(account);

  return (
    <div className="sidebar-list">
      <div className="account">
        <strong title={username}>{username}</strong>
        <button type="button" disabled={status !== "idle"} onClick={() => void refreshGames(true)}>
          {status === "loading" ? "Checking…" : "Refresh"}
        </button>
        <button type="button" title="Use a different Chess.com username" onClick={disconnect}>
          Change
        </button>
      </div>
      <TimeFilterBar games={games} value={timeClass} onChange={pickTime} />
      {(error ?? failed) && (
        <p className="error" role="alert">
          {error ?? failed}
        </p>
      )}
      {found.length === 0 && !error && (
        <p className="dim">
          {status === "loading"
            ? "Loading your games…"
            : search
              ? "Nothing matches that search."
              : timeClass && games.length > 0
                ? `No ${timeClassName(timeClass).toLowerCase()} games${earlier ? " in the months loaded so far" : ""}.`
                : "No standard games found yet."}
        </p>
      )}
      <ul>
        {found.map((g) => {
          const { color, opponent, result } = perspective(g, username);
          return (
            <li key={g.id}>
              <button
                type="button"
                className="entry"
                aria-current={g.url === current || undefined}
                title={`You played ${color === "white" ? "White" : "Black"}`}
                onClick={() =>
                  openChessComGame(g, username).then(onOpen, (e: Error) => setFailed(e.message))
                }
              >
                <strong>
                  <span className={`swatch ${color}`} />
                  {opponent.username} <span className="dim">{opponent.rating}</span>
                </strong>
                <span>
                  <span className={result.toLowerCase()}>{result}</span>, {g.time_class},{" "}
                  {shortDate(g.end_time)}
                  {opened.has(g.url) && ", opened"}
                </span>
              </button>
            </li>
          );
        })}
      </ul>
      {earlier && (
        <button
          type="button"
          className="earlier"
          disabled={status !== "idle"}
          onClick={() => void loadEarlier()}
        >
          {status === "earlier" ? "Loading…" : `Show ${monthName(earlier)}`}
        </button>
      )}
    </div>
  );
}

function Connect() {
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (!name.trim()) return;
    setBusy(true);
    setError(null);
    try {
      await connect(name.trim());
    } catch (e) {
      setError((e as Error).message);
      setBusy(false);
    }
  };
  return (
    <form className="connect" onSubmit={submit}>
      <label htmlFor="account">Your Chess.com username</label>
      <input
        id="account"
        autoComplete="off"
        spellCheck={false}
        value={name}
        onChange={(e) => {
          setName(e.target.value);
          setError(null);
        }}
      />
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      <button type="submit" className="primary" disabled={busy || !name.trim()}>
        {busy ? "Finding your games…" : "Show my games"}
      </button>
      <p className="dim">
        Your recent games will stay listed here. Only public games are read, so there is no password.
      </p>
    </form>
  );
}
