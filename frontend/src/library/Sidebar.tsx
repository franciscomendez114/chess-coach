import { useEffect, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import type { Message } from "../coach/types";
import { gameLine } from "../game/tree";
import { openBoard, openSession, removeSession, useApp } from "../store";
import { AddMenu } from "./AddMenu";
import type { LibraryPane } from "./Library";
import { sessionTitle, type Session } from "./db";
import { RecentGames } from "./RecentGames";
import { useAccount } from "./account";

const VIEWS = [
  ["recent", "Recent"],
  ["games", "Saved"],
  ["conversations", "Chats"],
] as const;
type View = (typeof VIEWS)[number][0];

const VIEW = "chess-coach:sidebar-view";
const WIDTH = "chess-coach:sidebar-width";
const DEFAULT_WIDTH = 250;
const MIN_WIDTH = 224;
const maxWidth = () => Math.max(MIN_WIDTH, Math.min(460, Math.round(window.innerWidth * 0.34)));
const clampWidth = (width: number) =>
  Math.round(Math.max(MIN_WIDTH, Math.min(maxWidth(), width)));

const questionsIn = (session: Session) => session.messages.filter((m) => m.role === "player");
const textOf = (message?: Message) =>
  message?.parts[0]?.type === "text" ? message.parts[0].text : "";

/** Newest activity first, under headings a person would use. */
function groupByAge(sessions: Session[]): [string, Session[]][] {
  const midnight = new Date();
  midnight.setHours(0, 0, 0, 0);
  const daysAgo = (days: number) => new Date(midnight).setDate(midnight.getDate() - days);
  const labels: [string, number][] = [
    ["Today", daysAgo(0)],
    ["Yesterday", daysAgo(1)],
    ["Last 7 days", daysAgo(7)],
    ["Older", -Infinity],
  ];
  const groups = new Map<string, Session[]>();
  for (const session of sessions) {
    const label = labels.find(([, from]) => session.updatedAt >= from)![0];
    groups.set(label, [...(groups.get(label) ?? []), session]);
  }
  return [...groups];
}

interface Props {
  /** Shown over the page instead of beside it. */
  overlay: boolean;
  onClose: () => void;
  /** Opens the dialog for adding a game. */
  onAdd: (pane: LibraryPane) => void;
  onAppearance: () => void;
}

export function Sidebar({ overlay, onClose, onAdd, onAppearance }: Props) {
  const saved = useApp((s) => s.saved);
  const current = useApp((s) => s.session.id);
  const connected = useAccount((s) => s.username !== null);
  const [view, setView] = useState<View>(
    () => VIEWS.find(([id]) => id === localStorage.getItem(VIEW))?.[0] ?? "recent",
  );
  const [search, setSearch] = useState("");
  const [confirming, setConfirming] = useState<string | null>(null);
  const panel = useRef<HTMLElement>(null);
  const [width, setWidth] = useState(() =>
    clampWidth(Number(localStorage.getItem(WIDTH)) || DEFAULT_WIDTH),
  );

  /** Gets out of the way once something is chosen, if it covers the page. */
  const dismiss = () => {
    if (overlay) onClose();
  };
  const resize = (next: number) => {
    const clamped = clampWidth(next);
    setWidth(clamped);
    localStorage.setItem(WIDTH, String(clamped));
  };
  const onDrag = (event: PointerEvent<HTMLDivElement>) => {
    if (!event.currentTarget.hasPointerCapture(event.pointerId)) return;
    resize(event.clientX - panel.current!.getBoundingClientRect().left);
  };
  const onResizeKey = (event: KeyboardEvent) => {
    const next = {
      ArrowLeft: width - 16,
      ArrowRight: width + 16,
      Home: MIN_WIDTH,
      End: maxWidth(),
    }[event.key];
    if (next === undefined) return;
    // The arrow keys step through the game everywhere else.
    event.preventDefault();
    event.stopPropagation();
    resize(next);
  };

  useEffect(() => {
    if (overlay) panel.current?.focus();
  }, [overlay]);

  const pick = (next: View) => {
    setView(next);
    localStorage.setItem(VIEW, next);
  };
  const needle = search.trim().toLowerCase();
  const pool = view === "games" ? saved : saved.filter((s) => s.messages.length > 0);
  const found = pool.filter((s) =>
    [sessionTitle(s), s.headers.Event ?? "", ...questionsIn(s).map(textOf)].some((text) =>
      text.toLowerCase().includes(needle),
    ),
  );

  return (
    <>
      {overlay && <div className="sidebar-backdrop" onClick={onClose} />}
      <aside
        className={overlay ? "sidebar overlay" : "sidebar"}
        aria-label="Past games and conversations"
        ref={panel}
        tabIndex={-1}
        style={overlay ? undefined : { width }}
        onKeyDown={(e) => overlay && e.key === "Escape" && onClose()}
      >
        <div className="sidebar-views">
          {VIEWS.map(([id, label]) => (
            <button type="button" key={id} aria-pressed={view === id} onClick={() => pick(id)}>
              {label}
            </button>
          ))}
          <AddMenu
            onBoard={() => {
              openBoard();
              dismiss();
            }}
            onPane={(pane) => {
              onAdd(pane);
              dismiss();
            }}
          />
        </div>
        {(view !== "recent" || connected) && (
          <input
            id="sidebar-search"
            type="search"
            aria-label="Search players, events, and questions"
            placeholder="Search"
            autoComplete="off"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
          />
        )}
        {view === "recent" ? (
          <RecentGames search={needle} onOpen={dismiss} />
        ) : (
          <div className="sidebar-list">
            {found.length === 0 && (
              <p className="dim">
                {needle
                  ? "Nothing matches that search."
                  : view === "games"
                    ? "Games you open are kept here."
                    : "Ask the coach something and the conversation is kept here."}
              </p>
            )}
            {groupByAge(found).map(([label, sessions]) => (
              <section key={label}>
                <h2>{label}</h2>
                <ul>
                  {sessions.map((s) => {
                    const { title, detail } = describe(s, view);
                    const sure = confirming === s.id;
                    return (
                      <li key={s.id} className={sure ? "confirming" : ""}>
                        <button
                          type="button"
                          className="entry"
                          aria-current={s.id === current || undefined}
                          title={title}
                          onClick={() => {
                            if (s.id !== current) openSession(s);
                            dismiss();
                          }}
                        >
                          <strong>{title}</strong>
                          <span>{detail}</span>
                        </button>
                        <button
                          type="button"
                          className={sure ? "remove danger" : "remove"}
                          aria-label={
                            sure
                              ? `Confirm: delete ${sessionTitle(s)} and its conversation`
                              : `Delete ${sessionTitle(s)}`
                          }
                          title="Delete the game and its conversation"
                          onBlur={() => setConfirming(null)}
                          onClick={() => {
                            setConfirming(sure ? null : s.id);
                            if (sure) removeSession(s.id);
                          }}
                        >
                          {sure ? "Delete" : "×"}
                        </button>
                      </li>
                    );
                  })}
                </ul>
              </section>
            ))}
          </div>
        )}
        <button
          type="button"
          className="appearance-open"
          onClick={() => {
            onAppearance();
            dismiss();
          }}
        >
          <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true">
            <circle cx="12" cy="12" r="8.5" fill="none" stroke="currentColor" strokeWidth="2" />
            <path d="M12 3.5a8.5 8.5 0 0 1 0 17z" fill="currentColor" />
          </svg>
          Appearance
        </button>
      </aside>
      {!overlay && (
        <div
          className="sidebar-handle"
          role="separator"
          aria-orientation="vertical"
          aria-label="Sidebar width"
          aria-valuenow={width}
          aria-valuemin={MIN_WIDTH}
          aria-valuemax={maxWidth()}
          tabIndex={0}
          title="Drag to resize, double-click to reset"
          onPointerDown={(e) => {
            if (e.button !== 0) return;
            e.preventDefault();
            e.currentTarget.setPointerCapture(e.pointerId);
          }}
          onPointerMove={onDrag}
          onDoubleClick={() => resize(DEFAULT_WIDTH)}
          onKeyDown={onResizeKey}
        />
      )}
    </>
  );
}

function describe(session: Session, view: View): { title: string; detail: string } {
  const questions = questionsIn(session);
  const asked = questions.length === 1 ? "1 question" : `${questions.length} questions`;
  if (view === "conversations") {
    return { title: textOf(questions.at(-1)), detail: sessionTitle(session) };
  }
  const { Result } = session.headers;
  const moves = Math.ceil((gameLine(session.tree).length - 1) / 2);
  const detail = [
    Result && Result !== "*" && Result.replace("-", "–").replaceAll("1/2", "½"),
    moves > 0 && `${moves} moves`,
    questions.length > 0 && asked,
  ].filter(Boolean);
  return { title: sessionTitle(session), detail: detail.join(", ") || "Your own analysis" };
}
