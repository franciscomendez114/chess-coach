import { useEffect, useState } from "react";
import { AppearancePanel } from "./appearance/AppearancePanel";
import { BoardPane } from "./board/BoardPane";
import { CoachPanel } from "./coach/CoachPanel";
import { EnginePanel } from "./engine/EnginePanel";
import { Notation } from "./game/Notation";
import { sessionTitle } from "./library/db";
import { Library, type LibraryPane } from "./library/Library";
import { Sidebar } from "./library/Sidebar";
import { flip, step, useApp } from "./store";

const SIDEBAR = "chess-coach:sidebar";
const narrow = window.matchMedia("(max-width: 1160px)");

const KEYS: Record<string, () => void> = {
  ArrowLeft: () => step("back"),
  ArrowRight: () => step("forward"),
  ArrowUp: () => step("start"),
  ArrowDown: () => step("end"),
  f: flip,
  "/": () => document.getElementById("question")?.focus(),
};

function onKey(event: KeyboardEvent) {
  const target = event.target as HTMLElement;
  if (event.ctrlKey || event.metaKey || event.altKey) return;
  if (target.closest("input, textarea, select, dialog")) return;
  const action = KEYS[event.key];
  if (action) {
    event.preventDefault();
    action();
  }
}

export function App() {
  const ready = useApp((s) => s.ready);
  const session = useApp((s) => s.session);
  const saveFailed = useApp((s) => s.saveFailed);
  const [library, setLibrary] = useState<LibraryPane | null>(null);
  const [styling, setStyling] = useState(false);
  const [tab, setTab] = useState<"coach" | "moves">("coach");

  const [overlay, setOverlay] = useState(narrow.matches);
  const [sidebar, setSidebar] = useState(
    () => !narrow.matches && localStorage.getItem(SIDEBAR) !== "closed",
  );

  const toggleSidebar = () => {
    setSidebar(!sidebar);
    if (!overlay) localStorage.setItem(SIDEBAR, sidebar ? "closed" : "open");
  };

  useEffect(() => {
    const onResize = () => {
      setOverlay(narrow.matches);
      setSidebar(!narrow.matches && localStorage.getItem(SIDEBAR) !== "closed");
    };
    narrow.addEventListener("change", onResize);
    return () => narrow.removeEventListener("change", onResize);
  }, []);

  useEffect(() => {
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  if (!ready) return null;
  const { Event, Date: date } = session.headers;
  const detail = [Event, date?.slice(0, 4)].filter((t) => t && !t.startsWith("?")).join(", ");

  return (
    <div className="app">
      <header className="topbar">
        <button
          type="button"
          className="sidebar-toggle"
          aria-label="Past games and conversations"
          title="Past games and conversations"
          aria-expanded={sidebar}
          onClick={toggleSidebar}
        >
          <svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true">
            <path
              d="M4 5h16v14H4zM10 5v14"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinejoin="round"
            />
          </svg>
        </button>
        <div className="brand">
          <img src="/favicon.svg" alt="" width="24" height="24" />
          Motif
        </div>
        <div className="title">
          <h1>{sessionTitle(session)}</h1>
          <p>{saveFailed ? "Not saved: this browser is blocking storage" : detail}</p>
        </div>
      </header>
      <div className="body">
        {sidebar && (
          <Sidebar
            overlay={overlay}
            onClose={() => setSidebar(false)}
            onAdd={setLibrary}
            onAppearance={() => setStyling(true)}
          />
        )}
        <div className="workspace">
          <main data-tab={tab}>
            <BoardPane />
            <div className="tabs">
              {(["coach", "moves"] as const).map((name) => (
                <button
                  type="button"
                  key={name}
                  aria-pressed={tab === name}
                  onClick={() => setTab(name)}
                >
                  {name === "coach" ? "Coach" : "Moves and engine"}
                </button>
              ))}
            </div>
            <section className="panel moves-panel" aria-label="Moves and engine">
              <EnginePanel />
              <Notation />
            </section>
            <CoachPanel key={session.id} />
          </main>
        </div>
      </div>
      {library && <Library pane={library} onClose={() => setLibrary(null)} />}
      {styling && <AppearancePanel onClose={() => setStyling(false)} />}
    </div>
  );
}
