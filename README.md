# Motif

A personal chess coach that understands your games, remembers your weaknesses, and talks through positions with you.

Ask why a move is good, suggest an alternative, challenge the answer, and explore the variation on the board. The coach always knows which position you mean.

> **Player:** Why is Nf4 recommended here?
> **Coach:** *Explains the positional and tactical ideas.*
> **Player:** What happens if Black responds with Re8?
> **Coach:** *Explores that continuation on the board.*
> **Player:** Would Bg5 be better instead?
> **Coach:** *Compares the two variations.*

**Status:** the website and backend work, with real Stockfish analysis and a rule-based stand-in for the coach. Our own chess-language model comes later, so `models/` is still empty.

## Getting started

You need Node 22 or newer and Python 3.12 or newer. Run the two parts in separate terminals.

**Backend**

```bash
cd backend
python -m venv .venv
.venv/Scripts/activate        # macOS and Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload
```

**Frontend**

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. The board and engine work without the backend; the coach and Chess.com import need it.

**Tests:** run `pytest` in `backend/` and `npm test` in `frontend/`.

## Architecture

The project has three parts, each able to change without breaking the others:

| Part | Responsibility | Stack |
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

### Layout

```text
chess-coach/
├── frontend/
│   └── src/
│       ├── board/        # Board, arrows, highlights
│       ├── game/         # Move tree, PGN and FEN handling
│       ├── engine/       # Stockfish worker, evaluations, critical moments
│       ├── coach/        # Chat, clickable moves, API client
│       ├── library/      # Imported games and saved sessions
│       └── appearance/   # Themes, board colors, and chat style
├── backend/
│   ├── app/
│   │   ├── api/          # HTTP routes
│   │   ├── coach/        # Provider interface, mock and model providers, legality guard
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
- Connect a Chess.com username once; recent games stay listed in the sidebar, ready to open
- Start a new board, paste a PGN or FEN, or look up any Chess.com player from the sidebar's plus button
- Browse imported games
- Sidebar of past games and conversations, searchable by player, event, or question
- Everything is saved automatically and reopens where you left it

**Board and variations**
- Play moves directly on the board, with legality checks
- Navigate by mouse, keyboard, or touch
- Branch into variations and return to the original game in one step

**Analysis**
- Evaluation bar, evaluation graph, and top candidate moves
- Critical moments detected from evaluation swings, with one-click navigation
- The engine can be hidden, so players can think first

**Coach**
- Streaming conversation about the current position
- Clickable moves and lines that play out on the board
- A visible marker of the position each message refers to
- Suggested follow-up questions

**Appearance**
- Ten light and dark background themes, nine highlight colors, and nine board palettes
- The chat can have its own background, message style, font, and text size

### Technical notes

- **Rules:** `chess.js` validates moves. Our own move tree handles variations.
- **Engine:** Stockfish 19 runs as WebAssembly in Web Workers, so analysis needs no server. We use the single-threaded lite build: it is under 2 MB and needs no special headers. One worker follows the board; the other reviews games and checks moves for the coach.
- **Moves in questions:** `game/resolve.ts` works out which move a player means and in which position. "What if Black replies Re8?" belongs after the move under discussion; "Would Bg5 be better?" belongs before it. Stockfish then evaluates that move before the coach is asked.
- **Storage:** Games and sessions are stored in IndexedDB until accounts exist.
- **Design:** A distinct visual identity with the board as the focus. It should be responsive, keyboard accessible, and never rely on color alone to convey move quality.

## Backend

The backend is a thin layer between the website and external services. It has no database yet.

### Responsibilities

- Fetch and cache public games from Chess.com
- Validate coach requests, including the legality of every move and line
- Route requests to the configured coach provider and stream the response
- Check moves returned by the model before they become clickable
- Later: accounts, synced sessions, and player profiles

### API

| Method | Route | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Service status and active coach provider |
| `GET` | `/api/games/chesscom/{username}?month=YYYY-MM` | List a player's games for a month, the latest by default. `refresh=true` skips the five-minute cache |
| `POST` | `/api/coach/messages` | Ask a question and stream the answer |

### Coach contract

This is the boundary between the website and the AI. Every provider implements it. The source of truth is `backend/app/schemas/coach.py`, mirrored in `frontend/src/coach/types.ts`.

**Request** (evaluations are illustrative, in centipawns from White's perspective)

```json
{
  "version": 1,
  "question": "Why not take on c6 with Bxc6?",
  "position": {
    "fen": "r1bqkbnr/1ppp1ppp/p1n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4",
    "initial_fen": null,
    "moves": ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"]
  },
  "game": { "pgn": "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 *", "headers": {} },
  "analysis": {
    "engine": "stockfish",
    "depth": 14,
    "lines": [
      { "moves": ["b5a4", "g8f6", "e1g1"], "score": { "type": "cp", "value": 30 } }
    ]
  },
  "references": [
    {
      "text": "Bxc6",
      "position": {
        "fen": "r1bqkbnr/1ppp1ppp/p1n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4",
        "moves": ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"]
      },
      "move": "b5c6",
      "line": { "moves": ["b5c6", "d7c6", "e1g1"], "score": { "type": "cp", "value": 20 } },
      "alternatives": [
        { "moves": ["b5a4", "g8f6", "e1g1"], "score": { "type": "cp", "value": 30 } }
      ]
    }
  ],
  "unresolved": [],
  "moments": [],
  "conversation": [],
  "player": { "color": "white", "rating": 1500, "weaknesses": [] }
}
```

- `position.moves` is the full path to the position, including any variation being explored. The backend replays it and rejects illegal input.
- `references` are the moves named in the question, each with the position it belongs to and engine analysis.
- `unresolved` lists named moves that are not legal in any position under discussion.
- `moments` are the mistakes and blunders found in the game, with winning chances before and after.
- Only `question` and `position` are required.

**Response:** newline-delimited JSON events

```json
{ "type": "text", "text": "Taking is playable. After " }
{ "type": "line", "from_moves": ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"], "moves": ["b5c6", "d7c6"] }
{ "type": "text", "text": " Black has doubled pawns but gains the bishop pair." }
{ "type": "suggestions", "questions": ["What if Black replies bxc6?"] }
{ "type": "done" }
```

Moves are sent as structured `line` events, so the frontend never has to parse them from prose. The backend drops any line that is not legal. Failures are sent as an `error` event with a `message`.

### Coach providers

| `COACH_PROVIDER` | Behavior |
| --- | --- |
| `mock` (default) | Builds answers from templates, board facts, and the engine lines in the request. Temporary: `mock.py` and `facts.py` go away once the model is ready. |
| `model` | Forwards each request to `COACH_MODEL_URL` and relays the events it returns |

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

1. Serve the model from `models/serving/`, accepting the request above and streaming the same events.
2. Start the backend with `COACH_PROVIDER=model` and `COACH_MODEL_URL` set to that server.

Neither the frontend nor the backend code has to change.

## Roadmap

- [x] **1. Analysis board:** PGN and FEN import, move tree, Stockfish, critical moments
- [x] **2. Coaching experience:** coach contract, mock provider, clickable lines, saved sessions
- [x] **3. Game library:** Chess.com import and game browsing
- [ ] **4. Model integration:** connect and evaluate the first chess-language model
- [ ] **5. Personalization:** accounts, recurring weaknesses, improvement over time

## Open questions

- **Licensing:** Stockfish, Lc0, and the backend's `chess` library (python-chess) are GPL-licensed. Stockfish is already sent to every visitor's browser. We need to settle our obligations before releasing anything.
- **Name:** A motif is a recurring pattern in chess, such as a pin or a fork. Domains, app stores, and trademarks still need checking before launch.
- **Training data:** which annotated games and books do we have the right to train on?
- **Weakness tracking:** which categories are useful to players and can be detected reliably?
