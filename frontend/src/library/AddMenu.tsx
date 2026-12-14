import { useEffect, useRef, useState } from "react";
import type { LibraryPane } from "./Library";

interface Props {
  onBoard: () => void;
  onPane: (pane: LibraryPane) => void;
}

/** The plus button: everything that starts a new analysis. */
export function AddMenu({ onBoard, onPane }: Props) {
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  const toggle = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!open) return;
    root.current?.querySelector<HTMLElement>(".add-menu button")?.focus();
    const onPointerDown = (event: PointerEvent) => {
      if (!root.current?.contains(event.target as Node)) setOpen(false);
    };
    document.addEventListener("pointerdown", onPointerDown);
    return () => document.removeEventListener("pointerdown", onPointerDown);
  }, [open]);

  const item = (label: string, action: () => void) => (
    <button
      type="button"
      onClick={() => {
        setOpen(false);
        action();
      }}
    >
      {label}
    </button>
  );

  return (
    <div
      className="add"
      ref={root}
      onKeyDown={(e) => {
        if (!open || e.key !== "Escape") return;
        e.stopPropagation();
        setOpen(false);
        toggle.current?.focus();
      }}
    >
      <button
        type="button"
        className="add-toggle primary"
        ref={toggle}
        aria-label="Add a game or board"
        title="Add a game or board"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
      >
        <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true">
          <path d="M12 5v14M5 12h14" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" />
        </svg>
      </button>
      {open && (
        <div className="add-menu">
          {item("New board", onBoard)}
          {item("Paste a PGN or FEN", () => onPane("paste"))}
          {item("Look up a player", () => onPane("player"))}
        </div>
      )}
    </div>
  );
}
