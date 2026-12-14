import { create } from "zustand";
import { askCoach, coachName, CoachOffline } from "./coach/client";
import type { CoachRequest, Message, Part, PositionPayload } from "./coach/types";
import { criticalMoments, evaluateEnd, evaluationOf, findMoments } from "./engine/review";
import { NO_ANALYSIS, type Analysis } from "./engine/score";
import { Engine, type Job } from "./engine/stockfish";
import { parsePgn, toPgn, validFen, type ParsedGame } from "./game/pgn";
import { resolveMentions } from "./game/resolve";
import {
  addMove, addPath, createTree, describeLine, gameAncestor, gameLine, hasGame, lineFrom, node,
  pathTo, removeVariation, replay, startFen, type Tree,
} from "./game/tree";
import { deleteSession, isBlank, listSessions, saveSession, type Session } from "./library/db";

const LIVE_DEPTH = 20;
const LIVE_LINES = 3;
const REVIEW_DEPTH = 12;
const COACH_DEPTH = 14;

interface State {
  session: Session;
  /** Every stored session, most recently changed first. */
  saved: Session[];
  ready: boolean;
  saveFailed: boolean;
  showEngine: boolean;
  /** Analysis of the position on the board. */
  live: Analysis & { fen: string };
  engineError: string | null;
  /** Share of the game reviewed, from 0 to 1. Null when there is nothing to review. */
  reviewed: number | null;
  coach: string | null;
  asking: boolean;
}

const uid = () => crypto.randomUUID();

function createSession(game: ParsedGame, extra: Partial<Session> = {}): Session {
  const now = Date.now();
  return {
    id: uid(),
    source: null,
    headers: game.headers,
    tree: game.tree,
    current: game.tree.root,
    orientation: "white",
    playerColor: null,
    messages: [],
    review: {},
    createdAt: now,
    updatedAt: now,
    ...extra,
  };
}

const boardSession = (fen?: string) =>
  createSession({ headers: {}, tree: createTree(fen) });

export const useApp = create<State>()(() => ({
  session: boardSession(),
  saved: [],
  ready: false,
  saveFailed: false,
  showEngine: true,
  live: { fen: "", ...NO_ANALYSIS },
  engineError: null,
  reviewed: null,
  coach: null,
  asking: false,
}));

const get = useApp.getState;
const set = useApp.setState;

export const currentNode = (s: State) => node(s.session.tree, s.session.current);

let lastPath: { tree: Tree; current: string; key: string } | null = null;

/** The moves to the position on the board, joined for comparing. Every clickable line reads this. */
export function currentPath({ session: { tree, current } }: State): string {
  if (lastPath?.tree !== tree || lastPath.current !== current) {
    lastPath = { tree, current, key: pathTo(tree, current).join() };
  }
  return lastPath.key;
}

function patch(change: Partial<Session>) {
  set((s) => ({ session: { ...s.session, ...change, updatedAt: Date.now() } }));
}

/** Changes what is shown without counting as activity, so browsing does not reorder the list. */
function look(change: Partial<Pick<Session, "current" | "orientation">>) {
  set((s) => ({ session: { ...s.session, ...change } }));
}

function moveTo(tree: Tree, current: string) {
  if (tree === get().session.tree) look({ current });
  else patch({ tree, current });
}

// --- Navigation and moves ---------------------------------------------------

export function goTo(id: string) {
  if (get().session.tree.nodes[id]) look({ current: id });
}

export function step(direction: "back" | "forward" | "start" | "end") {
  const { tree, current } = get().session;
  const at = node(tree, current);
  if (direction === "back" && at.parent) goTo(at.parent);
  if (direction === "forward" && at.children[0]) goTo(at.children[0]);
  if (direction === "start") goTo(tree.root);
  if (direction === "end") goTo(lineFrom(tree, current).at(-1)!.id);
}

/** Plays a legal move from the current position, branching if it differs from the game. */
export function play(uci: string) {
  const { tree, current } = get().session;
  moveTo(...addMove(tree, current, uci));
}

/** Goes to the position after `moves`, adding any that are new as a variation. */
export function showPath(moves: string[]) {
  moveTo(...addPath(get().session.tree, moves));
}

export function returnToGame() {
  const { tree, current } = get().session;
  goTo(gameAncestor(tree, current));
}

export function dropVariation() {
  const { tree, current } = get().session;
  moveTo(...removeVariation(tree, current));
}

export function flip() {
  look({ orientation: get().session.orientation === "white" ? "black" : "white" });
}

export function toggleEngine() {
  set((s) => ({ showEngine: !s.showEngine }));
}

// --- Sessions -----------------------------------------------------------------

export function openSession(session: Session) {
  asking?.abort();
  set({
    session: {
      ...session,
      // An answer interrupted by closing the page will never finish.
      messages: session.messages.map((m) =>
        m.status === "done" || m.status === "error" ? m : { ...m, status: "done" },
      ),
    },
    asking: false,
  });
}

/** Resumes the session a game was opened in before, if there is one. */
export function resume(source: string): boolean {
  const { session, saved } = get();
  if (session.source === source) return true;
  const known = saved.find((s) => s.source === source);
  if (known) openSession(known);
  return Boolean(known);
}

export function openBoard(fen?: string) {
  openSession(boardSession(fen && validFen(fen)));
}

/** Opens the first game in a PGN and saves the rest. */
export async function openPgn(text: string, extra: Partial<Session> = {}): Promise<void> {
  const games = parsePgn(text).filter((g) => gameLine(g.tree).length > 1 || g.headers.FEN);
  if (!games.length) throw new Error("There are no moves in that PGN.");
  const [first, ...rest] = games.map((game) => createSession(game, extra));
  for (const session of rest) await store(session);
  openSession(first!);
}

// --- Engine ---------------------------------------------------------------------

const liveEngine = new Engine();
const workEngine = new Engine();
const cache = new Map<string, Analysis>();
let liveJob: AbortController | null = null;
let reviewJob: AbortController | null = null;

const engineFailed = (error: unknown) =>
  set({ engineError: error instanceof Error ? error.message : "Stockfish stopped working." });

async function analyseLive(fen: string) {
  liveJob?.abort();
  const job = (liveJob = new AbortController());
  const known = cache.get(fen);
  set({ live: { fen, ...(known ?? NO_ANALYSIS) } });
  if (!get().showEngine || (known && known.depth >= LIVE_DEPTH) || evaluateEnd(fen)) return;

  let latest: Analysis | null = null;
  let timer: number | undefined;
  const flush = () => {
    timer = undefined;
    // Shallow first results would replace deeper ones from an earlier visit.
    if (latest && !job.signal.aborted && latest.depth >= (cache.get(fen)?.depth ?? 0)) {
      if (cache.size > 1000) cache.clear();
      cache.set(fen, latest);
      set({ live: { fen, ...latest } });
    }
  };
  try {
    await liveEngine.analyse({
      fen,
      depth: LIVE_DEPTH,
      lines: LIVE_LINES,
      signal: job.signal,
      onUpdate: (analysis) => {
        latest = analysis;
        timer ??= window.setTimeout(flush, 120);
      },
    });
    flush();
  } catch (error) {
    engineFailed(error);
  }
}

async function reviewGame(session: Session) {
  reviewJob?.abort();
  const job = (reviewJob = new AbortController());
  if (!hasGame(session.tree)) return set({ reviewed: null });
  const line = gameLine(session.tree);
  const review = { ...session.review };
  const todo = line.filter((n) => !review[n.id]);
  set({ reviewed: 1 - todo.length / line.length });
  try {
    for (const [index, at] of todo.entries()) {
      const end = evaluateEnd(at.fen);
      if (end) {
        review[at.id] = end;
      } else {
        const found = await workEngine.analyse({
          fen: at.fen,
          depth: REVIEW_DEPTH,
          signal: job.signal,
        });
        if (job.signal.aborted) return;
        if (found.lines[0]) review[at.id] = evaluationOf(found.lines[0]);
      }
      set((s) => ({
        session: { ...s.session, review: { ...review } },
        reviewed: 1 - (todo.length - index - 1) / line.length,
      }));
    }
  } catch (error) {
    engineFailed(error);
  }
}

export function gameMoments(session: Session) {
  return findMoments(gameLine(session.tree), session.review);
}

// --- Coach ------------------------------------------------------------------------

let asking: AbortController | null = null;

function updateMessage(id: string, change: (message: Message) => Partial<Message>) {
  const { messages } = get().session;
  if (messages.some((m) => m.id === id)) {
    patch({ messages: messages.map((m) => (m.id === id ? { ...m, ...change(m) } : m)) });
  }
}

export async function ask(question: string, at?: string[]) {
  if (get().asking || !question.trim()) return;
  const { tree, current, messages } = get().session;
  const path = at ?? pathTo(tree, current);
  const fen = replay(startFen(tree), path).fen();
  const base = { path, fen, parts: [] as Part[] };
  const text = question.trim();
  const answer: Message = { ...base, id: uid(), role: "coach", status: "checking" };
  const asked: Message = {
    ...base,
    id: uid(),
    role: "player",
    parts: [{ type: "text", text }],
    status: "done",
  };
  patch({ messages: [...messages, asked, answer] });

  const job = (asking = new AbortController());
  set({ asking: true });
  try {
    const request = await buildRequest(text, path, messages, job.signal);
    job.signal.throwIfAborted();
    updateMessage(answer.id, () => ({ status: "waiting" }));
    for await (const event of askCoach(request, job.signal)) {
      if (event.type === "error") throw new Error(event.message);
      if (event.type === "suggestions") {
        updateMessage(answer.id, () => ({ suggestions: event.questions }));
      } else if (event.type === "text") {
        updateMessage(answer.id, (m) => ({ status: "streaming", parts: append(m.parts, event.text) }));
      } else if (event.type === "line") {
        const line: Part = { type: "line", from: event.from_moves, moves: event.moves };
        updateMessage(answer.id, (m) => ({ status: "streaming", parts: [...m.parts, line] }));
      }
    }
    updateMessage(answer.id, () => ({ status: "done" }));
    if (!get().coach) void checkCoach();
  } catch (error) {
    if (job.signal.aborted) {
      updateMessage(answer.id, () => ({ status: "done" }));
      return;
    }
    const offline = error instanceof CoachOffline;
    if (offline) set({ coach: null });
    updateMessage(answer.id, () => ({
      status: "error",
      error: offline
        ? "The coach is offline. The board and engine still work. Start the backend, then try again."
        : error instanceof Error
          ? error.message
          : "Something went wrong.",
    }));
  } finally {
    if (asking === job) {
      asking = null;
      set({ asking: false });
    }
  }
}

export function stopAnswer() {
  asking?.abort();
}

/** Asks the question behind a failed answer again, about the same position. */
export function retry(id: string) {
  const { messages } = get().session;
  const index = messages.findIndex((m) => m.id === id);
  const question = messages[index - 1];
  const part = question?.parts[0];
  if (!question || part?.type !== "text") return;
  patch({ messages: messages.filter((_, i) => i !== index && i !== index - 1) });
  void ask(part.text, question.path);
}

function append(parts: Part[], text: string): Part[] {
  const last = parts.at(-1);
  return last?.type === "text"
    ? [...parts.slice(0, -1), { type: "text", text: last.text + text }]
    : [...parts, { type: "text", text }];
}

async function analyseFor(job: Omit<Job, "depth">): Promise<Analysis> {
  const known = job.only ? undefined : cache.get(job.fen);
  if (known && known.depth >= COACH_DEPTH) return known;
  if (evaluateEnd(job.fen)) return NO_ANALYSIS;
  return workEngine.analyse({ ...job, depth: COACH_DEPTH, urgent: true });
}

async function buildRequest(
  question: string,
  path: string[],
  history: Message[],
  signal: AbortSignal,
): Promise<CoachRequest> {
  const { session } = get();
  const { tree, headers } = session;
  const rootFen = startFen(tree);
  const position = (moves: string[], fen = replay(rootFen, moves).fen()): PositionPayload => ({
    fen,
    initial_fen: rootFen,
    moves,
  });
  const here = position(path);

  const lastAnswer = history.findLast((m) => m.role === "coach" && m.parts.length > 0);
  const shown = (lastAnswer?.parts ?? []).filter((p) => p.type === "line");
  const { mentions, unresolved } = resolveMentions(question, rootFen, path, shown);

  let analysis = NO_ANALYSIS;
  const references: CoachRequest["references"] = [];
  try {
    analysis = await analyseFor({ fen: here.fen, lines: LIVE_LINES, signal });
    for (const mention of mentions) {
      const { lines } = await analyseFor({ fen: mention.fen, lines: LIVE_LINES, signal });
      const line =
        lines.find((l) => l.moves[0] === mention.move) ??
        (await analyseFor({ fen: mention.fen, only: mention.move, signal })).lines[0] ??
        null;
      references.push({
        text: mention.text,
        position: position(mention.path, mention.fen),
        move: mention.move,
        line,
        alternatives: lines,
      });
    }
  } catch (error) {
    // The coach can still answer from the board alone.
    engineFailed(error);
  }

  const moments = gameMoments(session);
  const serious = criticalMoments(moments);
  const rating = Number(headers[session.playerColor === "black" ? "BlackElo" : "WhiteElo"]);
  return {
    version: 1,
    question,
    position: here,
    game: { pgn: toPgn(headers, tree), headers },
    analysis: analysis.lines.length ? { engine: "stockfish", ...analysis } : null,
    references,
    unresolved,
    moments: (serious.length ? serious : moments).slice(0, 60).map((m) => ({
      position: position(pathTo(tree, m.before.id), m.before.fen),
      move: m.node.uci,
      best: m.best,
      severity: m.severity,
      win_before: m.winBefore,
      win_after: m.winAfter,
    })),
    conversation: history.slice(-12).map((m) => ({
      role: m.role,
      text: plainText(m, rootFen),
      fen: m.fen,
      lines: m.parts
        .filter((p) => p.type === "line")
        .map((p) => ({ from_moves: p.from, moves: p.moves })),
    })),
    player: {
      color: session.playerColor,
      rating: session.playerColor && rating > 0 ? rating : null,
      weaknesses: [],
    },
  };
}

function plainText(message: Message, rootFen: string): string {
  return message.parts
    .map((part) =>
      part.type === "text"
        ? part.text
        : describeLine(rootFen, part.from, part.moves)
            .map((m) => (m.number ?? "") + m.san)
            .join(" "),
    )
    .join("");
}

export async function checkCoach() {
  set({ coach: await coachName() });
}

// --- Startup and persistence ------------------------------------------------------

const LAST = "chess-coach:last";
let saveTimer: number | undefined;

function cancelSave() {
  window.clearTimeout(saveTimer);
  saveTimer = undefined;
}

/** Writes a session and updates the list of saved ones. */
async function store(session: Session) {
  if (isBlank(session)) return;
  set(({ saved }) => ({
    saved: [...saved.filter((s) => s.id !== session.id), session].sort(
      (a, b) => b.updatedAt - a.updatedAt,
    ),
  }));
  try {
    await saveSession(session);
    if (get().saveFailed) set({ saveFailed: false });
  } catch {
    set({ saveFailed: true });
  }
}

function save() {
  cancelSave();
  void store(get().session);
}

/** Deletes a game with its conversation. If it is open, the next one takes its place. */
export function removeSession(id: string) {
  const saved = get().saved.filter((s) => s.id !== id);
  if (get().session.id === id) {
    // A pending save would bring it back.
    cancelSave();
    if (saved[0]) openSession(saved[0]);
    else openBoard();
  }
  set({ saved });
  deleteSession(id).catch(() => set({ saveFailed: true }));
}

export async function start() {
  try {
    const saved = await listSessions();
    set({ saved });
    const last = saved.find((s) => s.id === localStorage.getItem(LAST)) ?? saved[0];
    if (last) openSession(last);
  } catch {
    set({ saveFailed: true });
  }

  useApp.subscribe((state, previous) => {
    const { session } = state;
    if (session.id !== previous.session.id) {
      if (saveTimer !== undefined) {
        cancelSave();
        void store(previous.session);
      }
      localStorage.setItem(LAST, session.id);
      void store(session);
      void reviewGame(session);
    }
    if (session !== previous.session) {
      // Not a debounce: reviews and answers change the session without a pause.
      saveTimer ??= window.setTimeout(save, 400);
    }
    const fen = currentNode(state).fen;
    if (fen !== currentNode(previous).fen || state.showEngine !== previous.showEngine) {
      void analyseLive(fen);
    }
  });
  window.addEventListener("pagehide", () => saveTimer !== undefined && save());

  set({ ready: true });
  void store(get().session);
  void checkCoach();
  void analyseLive(currentNode(get()).fen);
  void reviewGame(get().session);
}
