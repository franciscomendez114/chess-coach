# Chess Coach

A personal chess coach that understands your games, remembers your weaknesses, and talks through positions with you.

Ask why a move is good, suggest an alternative, challenge the answer, and explore the variation on the board. The coach always knows which position you mean.

> **Player:** Why is Nf4 recommended here?
> **Coach:** *Explains the positional and tactical ideas.*
> **Player:** What happens if Black responds with Re8?
> **Coach:** *Explores that continuation on the board.*
> **Player:** Would Bg5 be better instead?
> **Coach:** *Compares the two variations.*

**Status:** planning. Nothing described below is built yet, and the stack choices are proposals. The first release will use real Stockfish analysis with mock coaching responses. Our own chess-language model comes later.

## Architecture

The project has three parts, each able to change without breaking the others:

| Part | Responsibility | Proposed stack |
| --- | --- | --- |
| [`frontend/`](#frontend) | Board, variations, engine analysis, chat | React, TypeScript, Vite |
| [`backend/`](#backend) | Game import, coach API, later accounts and history | Python, FastAPI |
| [`models/`](#models) | Data, training, evaluation, and serving of the coach model | Python, PyTorch, Lc0 |

```text
Browser                        Backend                     Models
┌─────────────────────┐        ┌───────────────────┐       ┌──────────────────┐
│ Board + move tree   │        │ Game import       │──────▶ Chess.com API
│ Stockfish (WASM)    │──────▶│ Coach API         │       │                  │
│ Coach chat          │◀──────│  ├ mock provider  │       │                  │
│ Saved sessions      │ stream │  └ model provider │──────▶│ Inference server │
└─────────────────────┘        └───────────────────┘       └──────────────────┘
```

### Principles

1. **Chess rules are deterministic.** Legality, board state, and variations come from a chess library, never from a language model.
2. **Evaluations come from Stockfish.** The coach explains engine output; it does not invent it.
3. **The original game is never overwritten.** Exploration creates branches in a move tree.
4. **Every question is tied to a position.** Each message records the position it was asked about.
5. **The coach is replaceable.** The frontend knows only the coach API, not which model is behind it.
6. **No account required.** Analysis works immediately, even when the coach is unavailable.

### Planned layout

```text
chess-coach/
├── frontend/
│   └── src/
│       ├── board/        # Board, arrows, highlights
│       ├── game/         # Move tree, PGN and FEN handling
│       ├── engine/       # Stockfish worker, evaluations, critical moments
│       ├── coach/        # Chat, clickable moves, API client
│       └── library/      # Imported games and saved sessions
├── backend/
│   ├── app/
│   │   ├── api/          # HTTP routes
│   │   ├── coach/        # Provider interface, mock and model providers
│   │   ├── games/        # Chess.com import
│   │   └── schemas/      # Request and response types
│   └── tests/
└── models/
    ├── data/             # Dataset preparation (datasets are not committed)
    ├── encoders/         # Lc0 position representations
    ├── training/
    ├── evaluation/
    └── serving/          # Inference server used by the backend
```

## Frontend

The board, move list, engine analysis, and conversation form one workspace and share one current position. Selecting a move anywhere updates all of them.

### Features

**Games**
- Import by PGN, FEN, or Chess.com username
- Browse imported games
- Save analysis sessions and reopen their conversations

**Board and variations**
- Play moves directly on the board, with legality checks
- Navigate by mouse, keyboard, or touch
- Branch into variations and return to the original game in one step

**Analysis**
- Evaluation bar, evaluation graph, and top candidate moves
- Critical moments detected from evaluation swings, with one-click navigation

**Coach**
- Streaming conversation about the current position
- Clickable moves and lines that play out on the board
- A visible marker of the position each message refers to

### Technical notes

- **Rules:** `chess.js` validates moves. Our own move tree handles variations.
- **Engine:** Stockfish runs as WebAssembly in a Web Worker, so analysis stays responsive and needs no server. Multi-threaded builds require cross-origin isolation headers; a single-threaded build is the fallback.
- **Storage:** Games and sessions are stored in IndexedDB until accounts exist.
- **Design:** A distinct visual identity with the board as the focus. It should be responsive, keyboard accessible, and never rely on color alone to convey move quality.

## Backend

The backend is a thin layer between the website and external services. It starts without a database.

### Responsibilities

- Fetch and cache public games from Chess.com
- Validate coach requests, including the legality of every move and line
- Route requests to the configured coach provider and stream the response
- Check moves returned by the model before they become clickable
- Later: accounts, synced sessions, and player profiles

### Proposed API

| Method | Route | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Service status and active coach provider |
| `GET` | `/api/games/chesscom/{username}` | List a player's games by month |
| `POST` | `/api/coach/messages` | Ask a question and stream the answer |

### Coach contract

This is the boundary between the website and the AI. Mock and real providers implement the same contract. Evaluations below are illustrative and given in centipawns from White's perspective.

**Request**

```json
{
  "version": 1,
  "question": "Why not take on c6?",
  "position": {
    "fen": "r1bqkbnr/1ppp1ppp/p1n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4",
    "initial_fen": null,
    "moves": ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"]
  },
  "game": { "pgn": "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 *" },
  "analysis": {
    "engine": "stockfish",
    "depth": 20,
    "lines": [
      { "moves": ["b5a4", "g8f6", "e1g1"], "score": { "type": "cp", "value": 30 } },
      { "moves": ["b5c6", "d7c6", "e1g1"], "score": { "type": "cp", "value": 20 } }
    ]
  },
  "conversation": [],
  "player": { "rating": 1500, "weaknesses": [] }
}
```

`moves` contains the full path to the current position, including any variation being explored. Moves use UCI notation. `game`, `analysis`, and `player` are optional.

**Response:** a stream of events

```json
{ "type": "text", "text": "Taking is playable. After " }
{ "type": "line", "label": "Bxc6 dxc6", "from_fen": "r1bqkbnr/1ppp1ppp/p1n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4", "moves": ["b5c6", "d7c6"] }
{ "type": "text", "text": " Black has doubled pawns but gains the bishop pair." }
{ "type": "done" }
```

Moves are sent as structured `line` events so the frontend never has to parse them from prose. Failures are sent as an `error` event.

## Models

The long-term goal is a specialized chess-language model that explains positions as a strong human coach would. This is active research, and the website does not depend on it.

### Research direction

- **Architecture:** inspired by Princeton's QUEEN
- **Position understanding:** representations from Leela Chess Zero (Lc0) connected to a language model
- **Comparing moves:** potentially several Stockfish continuations as input, so the model can explain why one move is better than another
- **Training data:** human explanations from annotated games and instructional material

### Model inputs

| Input | Purpose |
| --- | --- |
| Current and previous positions | Ground the answer in the board |
| Game history | Explain how the position arose |
| Candidate moves and variations | Compare alternatives |
| Engine evaluations | Keep judgments accurate |
| Question and conversation history | Handle follow-ups such as "what about Re8?" |
| Rating and past weaknesses | Adjust depth and personalize advice |

### Evaluation

- **Correctness:** are the moves legal, and do claims agree with the board and engine?
- **Relevance:** does the answer address the question and the right position?
- **Teaching quality:** do human reviewers find it clear and useful at the player's level?
- **Baselines:** does it beat a general-purpose language model given the same engine data?

### Integration

1. Serve the model from `models/serving/`.
2. Implement the backend's provider interface to call it.
3. Switch providers through configuration. The frontend does not change.

## Roadmap

- [ ] **1. Analysis board:** PGN and FEN import, move tree, Stockfish, critical moments
- [ ] **2. Coaching experience:** coach contract, mock provider, clickable lines, saved sessions
- [ ] **3. Game library:** Chess.com import and game browsing
- [ ] **4. Model integration:** connect and evaluate the first chess-language model
- [ ] **5. Personalization:** accounts, recurring weaknesses, improvement over time

## Open questions

- **Licensing:** Stockfish and Lc0 are GPL-licensed. We need to settle our obligations before distributing them, including Stockfish in the browser bundle.
- **Training data:** which annotated games and books do we have the right to train on?
- **Weakness tracking:** which categories are useful to players and can be detected reliably?

## Getting started

There is nothing to run yet. Setup instructions will be added with the first code in each directory.
