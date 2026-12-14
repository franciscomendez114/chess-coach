import { useEffect, useLayoutEffect, useRef, useState, type KeyboardEvent } from "react";
import { useAppearance } from "../appearance/appearance";
import { LineMoves } from "../game/LineMoves";
import { describeLine, hasGame, node, pathTo, positionName } from "../game/tree";
import { ask, checkCoach, currentNode, retry, showPath, stopAnswer, useApp } from "../store";
import type { Message } from "./types";

export function CoachPanel() {
  const session = useApp((s) => s.session);
  const coach = useApp((s) => s.coach);
  const asking = useApp((s) => s.asking);
  const at = useApp(currentNode);
  const { chatTheme, bubble, chatFont, chatSize } = useAppearance();
  const scroller = useRef<HTMLDivElement>(null);
  const following = useRef(true);
  const sent = useRef(false);
  const { messages, tree } = session;

  useEffect(() => {
    if (coach) return;
    const timer = window.setInterval(() => void checkCoach(), 10_000);
    return () => window.clearInterval(timer);
  }, [coach]);

  // Follow the answer as it grows, unless the player has scrolled up to read.
  useLayoutEffect(() => {
    const box = scroller.current;
    if (!box || !following.current) return;
    box.scrollTop = box.scrollHeight;
    // On phones the page scrolls instead of the panel.
    const page = document.documentElement;
    const left = page.scrollHeight - page.scrollTop - page.clientHeight;
    if (sent.current || (asking && left < 200)) page.scrollTop = page.scrollHeight;
    sent.current = false;
  }, [messages, asking]);

  const send = (question: string) => {
    following.current = true;
    sent.current = true;
    void ask(question);
  };
  const here = positionName(tree, at.id);
  const starters = [
    "What's going on here?",
    at.san && `Why ${at.san}?`,
    `What should ${at.fen.split(" ")[1] === "w" ? "White" : "Black"} play?`,
    "Give me a hint",
    hasGame(tree) && "Where did this game go wrong?",
  ].filter((q): q is string => Boolean(q));
  const last = messages.at(-1);
  const suggestions = messages.length === 0 ? starters : last?.status === "done" && last.suggestions;

  return (
    <section
      className="panel coach"
      aria-label="Coach"
      data-theme={chatTheme === "match" ? undefined : chatTheme}
      data-bubble={bubble}
      data-font={chatFont}
      data-size={chatSize}
    >
      <div className="coach-head">
        <h2>Coach</h2>
        <span className={coach ? "dim" : "offline"}>
          {coach === "mock" ? "Stand-in until our model is ready" : coach ? "Ready" : "Offline"}
        </span>
      </div>
      <div
        className="messages"
        ref={scroller}
        onScroll={(e) => {
          const box = e.currentTarget;
          following.current = box.scrollHeight - box.scrollTop - box.clientHeight < 60;
        }}
      >
        {messages.length === 0 && (
          <div className="prose">
            Let's look at this together. Ask about the position on the board, name a move you would
            have played, or tell me why you disagree.
          </div>
        )}
        {messages.map((m, i) => (
          <MessageView
            key={m.id}
            message={m}
            showPosition={messages[i - 1]?.path.join() !== m.path.join()}
          />
        ))}
      </div>
      <div className="ask">
        {!asking && suggestions && (
          <div className="suggestions">
            {suggestions.map((q) => (
              <button type="button" key={q} onClick={() => send(q)}>
                {q}
              </button>
            ))}
          </div>
        )}
        <Composer position={here} asking={asking} onSend={send} />
      </div>
    </section>
  );
}

function MessageView({ message, showPosition }: { message: Message; showPosition: boolean }) {
  const rootFen = useApp((s) => node(s.session.tree, s.session.tree.root).fen);
  const here = useApp((s) => pathTo(s.session.tree, s.session.current).join());
  const { path, parts, status } = message;

  if (message.role === "player") {
    const move = describeLine(rootFen, path.slice(0, -1), path.slice(-1))[0];
    return (
      <div className="player-message">
        {showPosition && (
          <button
            type="button"
            className="position-chip"
            aria-current={here === path.join() || undefined}
            title="Show this position"
            onClick={() => showPath(path)}
          >
            {move ? `After ${move.number}${move.san}` : "Starting position"}
          </button>
        )}
        <p>{parts[0]?.type === "text" && parts[0].text}</p>
      </div>
    );
  }

  return (
    <div className="coach-message" aria-live="polite" aria-busy={status !== "done" && status !== "error"}>
      {parts.length > 0 && (
        <div className="prose">
          {parts.map((part, i) =>
            part.type === "text" ? (
              <span key={i}>{part.text}</span>
            ) : (
              <LineMoves key={i} from={part.from} moves={part.moves} />
            ),
          )}
        </div>
      )}
      {status === "checking" && <p className="working">Checking the moves with Stockfish</p>}
      {status === "waiting" && <p className="working">Thinking it over</p>}
      {status === "error" && (
        <div className="failure">
          <p>{message.error}</p>
          <button type="button" onClick={() => retry(message.id)}>
            Ask again
          </button>
        </div>
      )}
      {status === "done" && parts.length === 0 && <p className="dim">Stopped before answering.</p>}
    </div>
  );
}

interface ComposerProps {
  position: string;
  asking: boolean;
  onSend: (question: string) => void;
}

function Composer({ position, asking, onSend }: ComposerProps) {
  const [text, setText] = useState("");
  const submit = () => {
    if (asking || !text.trim()) return;
    onSend(text);
    setText("");
  };
  const onKeyDown = (event: KeyboardEvent) => {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      submit();
    }
  };
  return (
    <form
      className="composer"
      onSubmit={(e) => {
        e.preventDefault();
        submit();
      }}
    >
      <label htmlFor="question">
        Asking about <strong>{position}</strong>
      </label>
      <div>
        <textarea
          id="question"
          rows={1}
          maxLength={2000}
          placeholder="Ask a question"
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={onKeyDown}
        />
        {asking ? (
          <button type="button" onClick={stopAnswer}>
            Stop
          </button>
        ) : (
          <button type="submit" className="primary" disabled={!text.trim()}>
            Ask
          </button>
        )}
      </div>
    </form>
  );
}
