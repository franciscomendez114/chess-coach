import { useEffect, useMemo, useRef, useState, type FormEvent, type ReactNode } from "react";
import { GLYPH } from "../engine/review";
import { currentNode, gameMoments, goTo, play, useApp } from "../store";
import { toPgn } from "./pgn";
import { matchMove } from "./resolve";
import { lineFrom, moveNumber, node, type Node, type Tree } from "./tree";

type RenderMove = (n: Node, label?: string) => ReactNode;

export function Notation() {
  const session = useApp((s) => s.session);
  const showEngine = useApp((s) => s.showEngine);
  const { tree, current, headers, review } = session;
  const list = useRef<HTMLDivElement>(null);
  const [copied, setCopied] = useState(false);

  const severities = useMemo(
    () => new Map(gameMoments(session).map((m) => [m.node.id, m.severity])),
    [tree, review],
  );

  // Scroll the list itself, never the page.
  useEffect(() => {
    const box = list.current;
    const active = box?.querySelector("[aria-current]");
    if (!box) return;
    if (!active) {
      box.scrollTop = 0;
      return;
    }
    const a = active.getBoundingClientRect();
    const b = box.getBoundingClientRect();
    if (a.top < b.top + 8 || a.bottom > b.bottom - 8) box.scrollTop += a.top - b.top - b.height / 2;
  }, [current]);

  const move: RenderMove = (n, label = n.san) => {
    const severity = showEngine ? severities.get(n.id) : undefined;
    return (
      <button
        type="button"
        className={`move ${severity ?? ""}`}
        aria-current={n.id === current || undefined}
        title={severity}
        onClick={() => goTo(n.id)}
      >
        {label}
        {severity && GLYPH[severity]}
      </button>
    );
  };

  const copy = async () => {
    await navigator.clipboard.writeText(toPgn(headers, tree));
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1500);
  };

  return (
    <div className="notation">
      <div className="move-list" ref={list}>
        {node(tree, tree.root).children.length === 0 ? (
          <p className="dim">Play a move on the board to begin.</p>
        ) : (
          <MainLine tree={tree} move={move} />
        )}
        {headers.Result && headers.Result !== "*" && (
          <p className="result">{headers.Result.replace("-", " – ").replaceAll("1/2", "½")}</p>
        )}
      </div>
      <div className="notation-foot">
        <MoveInput />
        <button type="button" onClick={copy}>
          {copied ? "Copied" : "Copy PGN"}
        </button>
      </div>
    </div>
  );
}

function MainLine({ tree, move }: { tree: Tree; move: RenderMove }) {
  const rows: ReactNode[] = [];
  const row = (key: string, number: string, white: ReactNode, black: ReactNode) =>
    rows.push(
      <div className="row" key={key}>
        <span className="number">{number}</span>
        {white}
        {black}
      </div>,
    );
  const blank = <span />;
  const skipped = <span className="skipped">…</span>;
  let pending: { key: string; number: string; white: ReactNode } | null = null;

  for (const n of lineFrom(tree, tree.root).slice(1)) {
    const parent = node(tree, n.parent!);
    const { white, text } = moveNumber(parent.fen);
    const number = text.replace(/\.+$/, "");
    const others = parent.children.filter((id) => id !== n.id);
    const interrupted = others.length > 0 || n.comment !== undefined;

    if (!white) {
      row(pending?.key ?? n.id, number, pending?.white ?? skipped, move(n));
      pending = null;
    } else if (interrupted) {
      row(n.id, number, move(n), blank);
    } else {
      pending = { key: n.id, number, white: move(n) };
    }
    if (interrupted) {
      rows.push(
        <div className="aside" key={`${n.id}-aside`}>
          {n.comment && <p>{n.comment}</p>}
          {others.map((id) => (
            <div key={id}>
              <Variation tree={tree} id={id} move={move} />
            </div>
          ))}
        </div>,
      );
    }
  }
  if (pending) row(pending.key, pending.number, pending.white, blank);
  return rows;
}

function Variation({ tree, id, move }: { tree: Tree; id: string; move: RenderMove }) {
  return lineFrom(tree, id).map((n, i) => {
    const parent = node(tree, n.parent!);
    const { white, text } = moveNumber(parent.fen);
    const others = i === 0 ? [] : parent.children.filter((c) => c !== n.id);
    return (
      <span key={n.id}>
        {move(n, (white || i === 0 ? text : "") + n.san)}
        {n.comment && <em> {n.comment} </em>}
        {others.map((other) => (
          <span key={other}>
            (<Variation tree={tree} id={other} move={move} />)
          </span>
        ))}
      </span>
    );
  });
}

/** Lets players enter moves without using the board. */
function MoveInput() {
  const fen = useApp((s) => currentNode(s).fen);
  const [text, setText] = useState("");
  const [illegal, setIllegal] = useState(false);
  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (!text.trim()) return;
    const found = matchMove(fen, text);
    setIllegal(!found);
    if (found) {
      play(found.lan);
      setText("");
    }
  };
  return (
    <form onSubmit={submit}>
      <input
        id="move"
        aria-label="Type a move"
        aria-invalid={illegal}
        placeholder="Type a move"
        autoComplete="off"
        spellCheck={false}
        value={text}
        onChange={(e) => {
          setText(e.target.value);
          setIllegal(false);
        }}
      />
      {illegal && <span role="alert">Not legal here</span>}
    </form>
  );
}
