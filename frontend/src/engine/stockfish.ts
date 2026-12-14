import { whiteToMove } from "../game/tree";
import { NO_ANALYSIS, parseInfo, type Analysis } from "./score";

const SCRIPT = `${import.meta.env.BASE_URL}engine/stockfish-19-lite-single.js`;

export interface Job {
  fen: string;
  depth: number;
  /** Number of candidate lines. */
  lines?: number;
  /** Only consider this move. */
  only?: string;
  urgent?: boolean;
  signal?: AbortSignal;
  onUpdate?: (analysis: Analysis) => void;
}

interface Pending extends Job {
  resolve: (analysis: Analysis) => void;
  reject: (error: Error) => void;
}

/** One Stockfish worker that runs one job at a time. Aborted jobs resolve with what they have. */
export class Engine {
  private worker: Worker | null = null;
  private ready = false;
  private failed: Error | null = null;
  private queue: Pending[] = [];
  private active: { job: Pending; analysis: Analysis } | null = null;

  analyse(job: Job): Promise<Analysis> {
    return new Promise((resolve, reject) => {
      if (this.failed) return reject(this.failed);
      if (job.signal?.aborted) return resolve(NO_ANALYSIS);
      const pending = { ...job, resolve, reject };
      job.signal?.addEventListener("abort", () => this.abort(pending), { once: true });
      if (job.urgent) {
        const index = this.queue.findIndex((other) => !other.urgent);
        this.queue.splice(index < 0 ? this.queue.length : index, 0, pending);
      } else {
        this.queue.push(pending);
      }
      this.start();
      this.next();
    });
  }

  private start() {
    if (this.worker) return;
    const worker = new Worker(SCRIPT);
    this.worker = worker;
    worker.onmessage = (event: MessageEvent<unknown>) => {
      for (const line of String(event.data).split("\n")) this.receive(line);
    };
    worker.onerror = () => this.fail(new Error("Stockfish could not be loaded."));
    this.send("uci");
    this.send("isready");
  }

  private send(command: string) {
    this.worker?.postMessage(command);
  }

  private abort(job: Pending) {
    if (this.active?.job === job) {
      this.send("stop");
      return;
    }
    const index = this.queue.indexOf(job);
    if (index >= 0) {
      this.queue.splice(index, 1);
      job.resolve(NO_ANALYSIS);
    }
  }

  private next() {
    if (!this.ready || this.active) return;
    const job = this.queue.shift();
    if (!job) return;
    this.active = { job, analysis: NO_ANALYSIS };
    this.send(`setoption name MultiPV value ${job.lines ?? 1}`);
    this.send(`position fen ${job.fen}`);
    this.send(`go depth ${job.depth}${job.only ? ` searchmoves ${job.only}` : ""}`);
  }

  private receive(text: string) {
    if (text === "readyok") {
      this.ready = true;
      return this.next();
    }
    if (!this.active) return;
    const { job, analysis } = this.active;
    if (text.startsWith("bestmove")) {
      this.active = null;
      job.resolve(analysis);
      return this.next();
    }
    const info = parseInfo(text, whiteToMove(job.fen));
    if (!info) return;
    const lines = [...analysis.lines];
    lines[info.rank - 1] = info.line;
    this.active.analysis = { depth: info.depth, lines: lines.filter(Boolean) };
    job.onUpdate?.(this.active.analysis);
  }

  private fail(error: Error) {
    this.failed = error;
    for (const job of [...(this.active ? [this.active.job] : []), ...this.queue]) job.reject(error);
    this.active = null;
    this.queue = [];
  }
}
