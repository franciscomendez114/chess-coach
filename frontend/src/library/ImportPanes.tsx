import { useState, type FormEvent } from "react";
import { openBoard, openPgn } from "../store";
import { openChessComGame, perspective } from "./account";
import { fetchMonth, monthName, type ChessComGame, type ChessComMonth } from "./chesscom";
import { TimeFilterBar } from "./TimeFilter";
import { timeClassName, withTimeClass, type TimeFilter } from "./timeControl";

const longDate = (time: number) =>
  new Date(time).toLocaleDateString(undefined, { dateStyle: "medium" });

export function ChessComPane({ onOpen }: { onOpen: () => void }) {
  const [username, setUsername] = useState("");
  const [data, setData] = useState<ChessComMonth | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [timeClass, setTimeClass] = useState<TimeFilter>(null);
  const shown = data ? withTimeClass(data.games, timeClass) : [];

  const load = async (name: string, month?: string) => {
    setLoading(true);
    setError(null);
    try {
      setData(await fetchMonth(name, month));
    } catch (e) {
      if (!month) setData(null);
      setError((e as Error).message);
    } finally {
      setLoading(false);
    }
  };
  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (username.trim()) void load(username.trim());
  };
  const open = async (game: ChessComGame, player: string) => {
    try {
      await openChessComGame(game, player);
      onOpen();
    } catch (e) {
      setError((e as Error).message);
    }
  };

  return (
    <>
      <form className="username" onSubmit={submit}>
        <label htmlFor="username">Chess.com username</label>
        <div>
          <input
            id="username"
            autoComplete="off"
            spellCheck={false}
            value={username}
            onChange={(e) => setUsername(e.target.value)}
          />
          <button type="submit" className="primary" disabled={loading || !username.trim()}>
            {loading ? "Loading…" : "Find games"}
          </button>
        </div>
      </form>
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      {!data && !error && <p className="dim">Look up any player. Your own games are in the sidebar under Recent.</p>}
      {data && data.months.length > 0 && (
        <label className="month">
          Month
          <select
            value={data.month ?? ""}
            disabled={loading}
            onChange={(e) => void load(data.username, e.target.value)}
          >
            {data.months.map((m) => (
              <option key={m} value={m}>
                {monthName(m)}
              </option>
            ))}
          </select>
        </label>
      )}
      {data && <TimeFilterBar games={data.games} value={timeClass} onChange={setTimeClass} />}
      {data && data.games.length === 0 && <p className="dim">No standard games here.</p>}
      {data && data.games.length > 0 && shown.length === 0 && timeClass && (
        <p className="dim">No {timeClassName(timeClass).toLowerCase()} games this month.</p>
      )}
      <ul className="game-list">
        {data && shown.map((g) => {
          const { color, opponent, result } = perspective(g, data.username);
          return (
            <li key={g.id}>
              <button
                type="button"
                className="game"
                onClick={() => void open(g, data.username)}
              >
                <strong>
                  <span
                    className={`swatch ${color}`}
                    title={`${data.username} played ${color === "white" ? "White" : "Black"}`}
                  />
                  {opponent.username} <span className="dim">{opponent.rating}</span>
                </strong>
                <span>
                  <span className={result.toLowerCase()}>{result}</span>, {g.time_class},{" "}
                  {longDate(g.end_time * 1000)}
                </span>
              </button>
            </li>
          );
        })}
      </ul>
    </>
  );
}

const FEN = /^([pnbrqkPNBRQK1-8]+\/){7}[pnbrqkPNBRQK1-8]+\s+[wb]\b/;

export function PastePane({ onOpen }: { onOpen: () => void }) {
  const [text, setText] = useState("");
  const [error, setError] = useState<string | null>(null);
  const submit = async (event: FormEvent) => {
    event.preventDefault();
    try {
      if (FEN.test(text.trim())) openBoard(text.trim());
      else await openPgn(text);
      onOpen();
    } catch (e) {
      setError((e as Error).message);
    }
  };
  return (
    <form className="paste" onSubmit={submit}>
      <label htmlFor="paste">Paste a game (PGN) or a position (FEN)</label>
      <textarea
        id="paste"
        rows={9}
        spellCheck={false}
        placeholder="1. e4 e5 2. Nf3 Nc6 3. Bb5 a6"
        value={text}
        onChange={(e) => {
          setText(e.target.value);
          setError(null);
        }}
      />
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      <div className="actions">
        <label className="file">
          Choose a PGN file
          <input
            type="file"
            accept=".pgn,.txt"
            onChange={async (e) => {
              const file = e.target.files?.[0];
              if (file) setText(await file.text());
              setError(null);
            }}
          />
        </label>
        <button type="submit" className="primary" disabled={!text.trim()}>
          Open
        </button>
      </div>
      <p className="dim">If a file has several games, the first one opens and the rest are added to your games.</p>
    </form>
  );
}
