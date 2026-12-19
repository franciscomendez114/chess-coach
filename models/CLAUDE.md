# CLAUDE.md

Context for Claude working in `models/`. The README covers the public description; this file covers decisions, the data pipeline, and how to write code here. When something here conflicts with a general best practice, follow this file unless told otherwise.

## Goal

Fine-tune a small open model (Gemma 4 E4B, LoRA) into a chess coach that runs on a laptop or phone. Given a position it answers:
- "What is the best move and why?" / "Why is line 1 better than line 2?"
- "Why is this pawn move bad?" / "What is my opponent threatening?" / "What is the plan here?"
- simple board questions ("What is on e4?", "Is my knight defended?")
- short multi-turn conversations about the same position

Target: explanation quality close to much larger systems (including Princeton's QUEEN), plus a write-up with measured results.

## Core principle

The chess comes from tools, the language comes from the model.
- Stockfish and python-chess decide what is true: best moves, evals, threats, captures, hanging pieces, pins, forks.
- The model never calculates chess. It reads a fact sheet and explains the facts in it.
- The same fact sheet goes in at training and at inference (in the app, code builds the sheet, then the model explains it).
- Every claim in a training answer must be supported by the fact sheet, otherwise we teach hallucination.

## Pipeline

```
Positions (Lichess puzzles, Lichess games, annotated PGNs)
        |
        v
Fact sheet (Stockfish + python-chess, built by code)
        |
        +--> Factual Q&A       (written by code, always correct)
        +--> Human comments    (annotated PGNs, checked against the engine)
        +--> Teacher answers   (cheap teacher model, verified by code)
        |
        v
Training set (fact sheet + question + answer, chat JSONL)
        |
        v
Fine-tune (Gemma 4 E4B, LoRA)
        |
        v
Evaluate (vs base Gemma, the teacher, and QUEEN, on held-out positions)
```

## Datasets

### For positions and training data

Lichess puzzle database (main source for v1)
- Kaggle `lichess/chess-puzzles` (~6M, monthly) or https://database.lichess.org/ (CC0).
- Columns: PuzzleId, FEN, Moves, Rating, RatingDeviation, Popularity, NbPlays, Themes, GameUrl, OpeningTags (newer: DailyDate).
- Gotcha: the FEN is before the opponent's move. Apply the first move in `Moves` to get the position the player faces; the rest is the solution.
- Limitation: every puzzle has a winning tactic. Trained on puzzles alone, the coach assumes there is always a tactic. Quiet game positions must be added before the full run.

Lichess standard games (done: `sample_games.py`)
- https://database.lichess.org/ (CC0 PGN, monthly `.pgn.zst`). Streamed, never stored: 50K games from 2026-11 took ~1.1M games read, ~5 min.
- Only games Lichess analysed (`[%eval]` on every move, a few percent of all games), so game sheets need no full-game Stockfish run. Lichess also writes `?`, `?!`, `??` NAGs into those games; `clean_pgn()` strips them before the model sees the moves.
- `Termination` values seen: Normal (mate, resignation, or agreed draw), Time forfeit, Abandoned, Rules infraction.

Annotated PGNs with human comments (to add)
- HF `Waterhorse/chess_data` (Apache 2.0), folders `chessgpt_data/annotated_pgn` and `chessclip_data/annotated_pgn`. Code: https://github.com/waterhorse1/ChessGPT
- `hf download Waterhorse/chess_data --repo-type dataset --include "chessclip_data/annotated_pgn/*" --local-dir data/raw/chess_data`
- Inspect the format first: other files there are `.jsonl.zst`, so PGN text may be a JSON field. The HF Data Studio preview shows the StackExchange subset, not the PGNs; use the Files tab.
- Per annotated move: position, move, NAGs (`$1` = !, `$2` = ?, ...), comment, variations (often refutations).

### Optional, later
- Lichess studies via API (PGN with comments). Check terms, respect rate limits, curated authors.
- GameKnot commentary (Jhamtani et al. 2018), ~298K noisy pairs. Low priority.
- MATE (MIT) and Chess-Nut-Engine/chess-sft-data (Apache 2.0): a little, for board literacy only.
- YouTube commentary: transcripts cannot be redistributed. Research idea only.

### Eval or reference only
- QUEEN: `princeton-nlp/queen_pawn-8`, `princeton-nlp/queen_hce-4`. Weights have no explicit license, so eval baseline only, never a teacher for published data unless the authors agree. Needs Linux + CUDA (H100), so Rice only.
- ACT-Eval style (GM annotations checked against the engine): model for a human-written eval subset.

### Do not train on
- `khoilamalphaai/chess-coach-v6` (CC-BY-NC). Prompt format reference only.
- `aicrowd/ChessExplained` (template text, poor quality).

Always inspect the real schema (print a few rows) before writing a parser. Do not assume column names.

## Tools and models

- Stockfish (`brew install stockfish`) via `chess.engine`. python-chess 2.0: `node.comments` is a list; `[%eval]` / `[%clk]` stay inside comments, strip with a regex and read with `node.eval()` / `node.clock()`.
- Student: `google/gemma-4-E4B-it` (Apache 2.0); `gemma-4-E2B-it` for quick pilots. LoRA with peft + trl `SFTTrainer`. Thinking off. Loss on assistant turns only.
- Teacher: chosen by a bake-off on the eval set, cheapest acceptable one wins.
  - Muse Glimmer 30B (Apache 2.0, free). Mac: `mlx-community/Muse-Glimmer-30B-4bit` with `mlx_lm.server`, or GGUF `meta-models/Muse-Glimmer-30B-GGUF`. Rice: full weights with vLLM.
  - Ling 3.2 Flash (MIT), very cheap API.
  - Kimi K3.1 Pro or GPT-6.3 Astra: strongest, expensive; small subset or quality reference only.
  - All teacher code targets an OpenAI-compatible API (`base_url` + `model`) so MLX, vLLM and hosted APIs are interchangeable.
- Budget: well under $1K total. GPT-6.3 Astra by API for the full dataset is ruled out, but `teacher.py` runs it through the user's Codex CLI subscription (no per-token cost, subject to plan limits and terms).

## What is built (run each script from its own folder)

Data and eval scripts are in `models/scripts/`, training in `models/training/`.

`fact_sheet.py` (done, tested)
- Single: `python fact_sheet.py --fen "<fen>" --depth 18`. Import: `from fact_sheet import fact_sheet`.
- Batch: `python fact_sheet.py --input <fens.txt> --output <sheets.jsonl> --workers N`. One single-threaded Stockfish per worker; only the main process writes, in input order. A failed position becomes `{"fen", "error"}` and the run continues. Output is overwritten, no resume, so chunk big runs (~10K).
- Row: FEN, piece lists, side to move, phase, material, top 3 lines (SAN, evals, `mate_in`, win%, per-line facts), gap with label (small / moderate / large / only_mate), null-move threat, hanging pieces, pins, themes, plus `text` (the rendered sheet the model reads).

`sample_puzzles.py` (done, tested)
- Downloads Kaggle puzzles into `data/raw/chess-puzzles` (skips if present).
- Filters NbPlays >= 100, Popularity >= 50, one puzzle per game. Picks 200 eval positions first, then 100K training positions from other games, even across rating bands (<1000, 1000-1400, 1400-1800, 1800-2200, 2200+). Applies the opponent's first move.
- Writes `data/processed/puzzles/positions.{jsonl,txt}` and `eval_positions.{jsonl,txt}`. The `.txt` files are plain FENs in the same order as the `.jsonl` rows.

Sheet v2 (added after the first LoRA run). All sheets are now v2: puzzles (`positions_sheets.jsonl`, `eval_sheets.jsonl`; v1 kept as `*_v1.jsonl`) and game positions. The puzzle factual Q&A files are still v1 (built from v1 sheets) until `factual_qa.py` is rerun:
- `concepts.py`: pawn structure (passed, isolated, backward, doubled), open and half-open files, rooks and queens on them, outposts, bishop pair, king safety (shield, enemy pieces aiming at the king zone, files next to the king without its own pawn, king still in the center; skipped in endgames), pawn space, mobility.
- In `fact_sheet.py`: every capture and check searched with `root_moves` at depth 12 ("Captures now: Nxe5 wins 3 points (...)"), "Tempting but bad" (the biggest-looking capture or check that is 15+ win% worse than line 1, with its refutation), and a "Quiet position" line (`is_quiet`) when the line 1 vs line 2 gap is small or moderate and there is no winning capture, hanging piece, threat, mate or check. The gap condition matters: without it 17% of puzzles were called quiet, because their winning move is a quiet move that sets up a tactic. Result: 0.05% of puzzles and 38% of game positions are quiet.
- Cost: 399 positions in 75 s at depth 18 with the default 16 workers (~0.19 s wall time each), so 100K positions is ~5 h on the Mac.

`sample_games.py` (done): streams the Lichess dump, keeps analysed games with Termination Normal or Time forfeit, speed blitz or slower (base + 40 * increment >= 180), both players 1000 to 2400, 20+ moves. Four bands by average rating (1000-1300, 1300-1600, 1600-1900, 1900-2400) filled equally. 200 eval games first. 2 positions per game from ply 10 on, each from the phase picked least so far (endgames come out ~28%). Writes `data/processed/games/{games,positions}.jsonl`, `positions.txt` and the `eval_` versions. Position rows carry `ply` and `move_played`.

`game_sheet.py` (done): PGN in, game facts out, from the PGN's own `[%eval]` and `[%clk]`. Players' ratings (never usernames), speed, opening, how it ended, eval at the end of each phase, per side inaccuracy/mistake/blunder counts by win% drop (Lichess thresholds 10/20/30), the 3 costliest mistakes with a depth-14 better move, turning point (the move after which the winner stayed at +1.5 or more), time trouble (under 30 s). 200 games in 7 s.

`game_qa.py` (done): one position per game. Context = game sheet + "You played X" + clean moves + "In the game N. Move was played here (eval a -> b, a mistake)" + position sheet. "I" is always the side to move, so position questions from `factual_qa.py` stay consistent. 10 types: result, opening, biggest mistake, opponent's mistake, mistake counts, turning point, time trouble, eval at end of a phase, the move played here, and one position question. Writes `game_contexts.jsonl` (inputs for teacher answers) and `game_factual_qa.jsonl`. Rows are ~1,500 tokens median, 2,161 max, so training needs `max_length` ~2560.

Pipeline for games (from `models/scripts/`, `D=../data/processed/games`):
```
python sample_games.py
python fact_sheet.py --input $D/positions.txt --output $D/positions_sheets.jsonl
python game_sheet.py --input $D/games.jsonl --output $D/game_sheets.jsonl
python game_qa.py          # --eval for the eval_ files
```

`factual_qa.py` (done)
- Reads a sheets JSONL, writes chat rows `{"type", "fen", "messages": [system, user = sheet text + "\n\nQuestion: ...", assistant]}`, 3 questions per position.
- 11 question types answered by python-chess: piece on a square, false-premise ("Is there a king on h7?" "No, a pawn"), what a piece attacks, attackers and defenders, undefended attacked pieces, check status, captures (from the sheet's "Captures now", with what each does to material), mate in one, material, pins, castling rights. Legal moves was dropped (not in the sheet, the LoRA got it wrong).
- Outputs: `data/processed/puzzles/eval_factual_qa.jsonl` (600 rows) and `positions_factual_qa.jsonl` (300K rows).
- To do: several phrasings per type, engine-based types (best move, eval, is X a blunder, threat), multi-turn follow-ups.

`score_factual_qa.py` (done): scores a JSONL of factual Q&A rows plus `response`. Per type: correct (headline answer), false claims (piece or move claims that contradict the board), clean (both). `--show-wrong` prints failures.

Conversations (teacher data; two bake-offs of 50 done):
- `conversations.py --num N --output <file> [--eval]`: 1 to 3 turn chats (40/40/20), half game mode (game context from `game_qa.py`), half position only (puzzle or game position sheet). Recipes are fixed turn sequences that read in order, e.g. top lines -> why line 1 -> plan. Code writes factual turns (top lines, best move, board questions, game facts); teacher turns (why best, compare lines, plan, tempting, concept, threat, why not my move, what went wrong, my mistake, turning point, focus, tip, off topic at 3%) are left as `None` and listed in `teacher_turns` (message index + type). `effort`: high if any explanation turn, low for off topic only. 300 conversations take ~4 min (Stockfish for tool calls and extra sheets).
- Tool `check_move` (`TOOLS` in `conversations.py`, `check_move()` in `fact_sheet.py`): "what if I play X?" for a move not in the current sheet or an earlier check becomes a tool call (Gemma 4's native `tool_calls` + `role: tool`), the check result (eval against line 1, win% drop and label, engine line with `line_facts`), then the teacher's explanation. 20% of X are illegal (an opponent's move), answered by code. `what_if_known` asks about a move the sheet covers, answered without the tool. Test: `python fact_sheet.py --fen ... --move Rg1`.
- Position switches (30% of game chats): "switch" in a recipe moves to the next position of the same game where I am to move (the 2 sampled ones, plus the position before my biggest mistake, its sheet built on the fly). The new block goes in front of the next question; nothing is replaced. `view(messages)` is what the model sees: newest block CURRENT, the one before EARLIER in full, older ones one line ("EARLIER POSITION (Black to move): 6... Bc5 was played here; the engine's top move was Nc6 (+0.30)"). The app must apply the same `view()`.
- `teacher.py --input --output [--num]`: fills teacher turns with GPT-6.3 Astra via one-off `codex exec --ephemeral --ignore-user-config` in an empty temp folder (no sessions saved; checked). Each prompt is the `view()` of the conversation so far, with ENGINE CHECK blocks. 4 conversations at a time, resumable, stops after 3 failures in a row. ~5 to 10 s per call, plus ~12K tokens of Codex's own agent prompt per call (mostly cached).
- `check_answers.py --input --output [--show-failures]`: per teacher turn, against its `view()`: every piece move/capture and eval must be written there, piece-on-square claims must match the current board or be written there (skipped for game-wide and multi-position questions), no markdown. Writes passing conversations, `<output>_failed.jsonl`, and `<output>_rows.jsonl`: one training row per assistant turn (tool calls included) with `prompt` = `view()` before it, `completion`, `tools`. `train.py` reads these rows as they are. Pawn pushes and material claims ("you win a pawn") are not checked yet.
- Bake-offs: `bakeoff*.jsonl` (first format, before tools) and `bakeoff2*.jsonl` (25 switch + 25 what-if chats, 92 teacher turns, ~3.5 min). Both passed every check; by hand the answers are grounded, explain the engine check against line 1, and refer back to earlier positions and advice. Occasional unsupported extras ("isolated passed pawn on d6", material counts).
- Gemma template check: a tool-call completion renders as `<|tool_call>...<tool_call|><|tool_response>`, so the backend stops on `<|tool_response>`, runs `check_move`, appends the result and continues the same model turn. Every per-turn prompt is a clean prefix of its full row. Conversation rows: median ~1,560 tokens, max ~3,500, so `max_length` is 4096.

`gemma-e2b-test.py`, `gemma-e4b-test.py`: run base Gemma (or `--adapter <dir>` for a trained LoRA) on the eval Q&A with greedy decoding, save answers to `data/results/` for the scorer. `--system row|none|board` swaps the system prompt, `--num` limits rows.

`training/make_subset.py` (done): balanced 20K subset `positions_factual_qa_20k.jsonl`, split evenly level by level over question type, answer kind (first word, so yes/no is balanced), phase, rating band. Small groups give all they have (openings end up 27%).

`training/train.py` (done, tested): LoRA r=16 on the language model's attention and MLP layers (not vision/audio), peft + trl `SFTTrainer` with prompt/completion rows, so loss is on the answer only. 1 epoch, batch 16, lr 2e-4 cosine, max_length 1024 (longest row ~960 tokens). Eval loss every 200 steps on the eval Q&A, checkpoints every 200 (last 3 kept), resumes from the latest checkpoint automatically. Output `data/checkpoints/gemma_e2b_factual_lora/` (`final/` is the adapter).

`test.py`: the user's own Stockfish MultiPV test.

## Results so far (600 eval factual Q&A, clean = correct and no false claims)

| system | clean | false claims |
|---|---|---|
| E2B base | 56% | 8% |
| E4B base | 57% | 3% |
| E2B + factual LoRA (20K) | 80% | 8% |

- Engine lines are labelled `Line 1:` not `1.`, because models confused line numbers with move numbers.
- The system prompt ("use only the analysis provided") is not why base models fail; calculation types fail under every prompt.
- E4B base: same accuracy as E2B but far fewer false claims; its losses are reading/format (pins inside engine lines, "pawns" vs "points").
- LoRA: every lookup type (answer is in the sheet) went to 100%, but eval phrasings match training templates, so generalization to new phrasings is untested.
- LoRA on calculation types learned the format, not the chess: captures 17% with 50% false claims, legal moves 39% with 32% false claims ("Qxf7+ takes the Black king"). Confident wrong answers are worse than vague ones.
- Eval loss flattened by step ~800 (~13K examples): more templated Q&A of the same kind will not help.
- Takeaway: anything that needs calculation (attacks, defenders, legal moves, captures) must go into the fact sheet, or those question types are dropped.

## Training data design

Position mix for the full run: ~40% puzzles, ~40% game positions, ~20% annotated. Dedup by FEN. Also balance phase, sharp vs quiet, gap size, side to move, rating level. Eval positions never appear in training.

Example mix:
- Factual Q&A by code: ~20 to 30%.
- Human-grounded: annotated comments that survive engine checks, via templates or a light rewrite by a cheap model (comment + fact sheet).
- Teacher-generated: "why" questions, plans, threats, multi-turn chats that human data does not cover.

Questions are chosen by code, not the LLM. Code picks the type and the target move (for "why is X bad?", moves real players at that rating play) and analyses it with `searchmoves=[X]` so the refutation is in the facts. A cheap model may rephrase the question. Each question carries a level: beginner, intermediate, advanced.

Multi-turn: when a later turn asks about a move the sheet does not cover, the model calls the `check_move` tool and the app answers with the engine's check, the same as in training. In a game chat a new position is added as a new block, never replacing the old ones, and `view()` shrinks old blocks (see Conversations).

Row format (chat JSONL):

```json
{"messages": [
  {"role": "system", "content": "You are a chess coach. Use only the analysis provided."},
  {"role": "user", "content": "<fact sheet text>\n\nQuestion (intermediate): Why is h4 bad here?"},
  {"role": "assistant", "content": "<verified answer>"}
]}
```

Keep the raw teacher output and the verification result for every example.

## Teacher prompt rules

- Use only facts from the fact sheet. No unsupported claims.
- Name concrete moves and squares, not "improves the position".
- Say what the opponent's best reply is.
- Small gap: say the moves are close. Only line 1 mates: say so.
- Match the rating level. Short, like a coach talking.
- 30 to 50 hand-written gold examples as few-shot.

## Verification (every generated or human answer)

- Every move mentioned is legal at that point (regex SAN, check with python-chess).
- Every "piece on square" claim matches the board.
- Direction checks: "wins material" must match the material change in the engine line.
- Human comments: drop `!` on moves the engine says lose a lot, `?` on moves that are fine, claims the engine line contradicts, and context-dependent comments ("see the previous game").
- LLM judge flags claims not supported by the fact sheet.
- Hand spot-check ~100 per batch. Rejecting a fair share is normal.

## Evaluation

- Held-out: the 200 eval puzzles (no shared games with training). Before the full run add held-out game positions too, to catch a coach that invents tactics in quiet positions.
- Systems: base Gemma + fact sheet, fine-tuned Gemma, the teacher(s), QUEEN (on Rice). Same positions and questions.
- Metrics: automatic checks (legal moves, correct pieces, engine-consistent claims), LLM judge for faithfulness and relevance, the user's own ratings on a subset.
- Main research result: ablation of teacher-only vs human-only vs mixed data at the same budget.
- Deterministic decoding (`do_sample=False`) for eval runs.

## Phases

1. Fact sheets (done). Verify by reading 20 real sheets on real puzzles; time the 200 eval positions at depth 18 to estimate the 100K run.
2. Positions: puzzles and Lichess game positions done. Next: annotated PGN extractor.
3. First training data (done): `factual_qa.py` on the sheets.
4. First fine-tune (done): E2B LoRA on 20K factual Q&A, see Results.
5. Teacher bake-off on the eval set (Glimmer, Ling, one strong model); pick by cost per good answer.
6. Human-comment stream: extract, engine-check, template or rewrite.
7. Pilot: 5K to 10K mixed examples, LoRA, evaluate, fix problems.
8. Scale to 100K+, train E4B, full evaluation and ablation, publish.

Immediate next:
1. Sheets v2 done for all puzzles and game positions (~5.5 h each on the Mac), and `game_factual_qa.jsonl` (150K rows, 50K games) is built. Next: rerun `factual_qa.py` on the v2 puzzle sheets. Attackers/defenders and piece attacks are still not in the sheet.
2. Several phrasings per question type so the eval tests more than template matching.
3. Conversations pipeline built with the `check_move` tool and position switches; two 50-conversation Astra bake-offs ran (see Conversations). Next: the user grades them, tune the teacher prompt, then ~5K conversations, train, compare with the factual-only adapter. Agree the tool loop and `view()` with the backend first.
4. Player profiles (many game sheets of one player) for the "talk to coach" mode.
5. Then E4B (fewer base hallucinations) on mixed, high-quality data.

App modes (to agree with the backend): the game sidebar sends game sheet + moves + current position sheet + question, keeps one chat per game (new position blocks appended, `view()` applied), and runs the `check_move` tool loop (stop on `<|tool_response>`, at most 2 calls per question, Stockfish where the model runs); a separate "talk to coach" chat sends a player profile + question.

## Later upgrades (not v1)

- Positional concept detectors in the fact sheet: isolated, doubled, backward, passed pawns, majorities, pawn storms, king safety, open files, outposts, bad bishop, bishop pair, space, mobility. Code-generated conceptual Q&A from them; use them to verify concept claims in human comments.
- Counterfactual tests (change one feature, re-evaluate) to see which concept drives the eval.
- Probing a chess network for human concepts.
- Puzzle themes into the fact sheet directly (batch reads plain FENs; rows share order, so merge).
- Publish: LoRA adapter, model card with eval table and prompt format, dataset where licenses allow, code, HF Space demo.

## Hardware and environment

- Mac (M5 Pro): data work, Stockfish, small experiments, quantized models with MLX or llama.cpp. No CUDA: no vLLM, bitsandbytes or QUEEN.
- Rice (NVIDIA, batch jobs): teacher generation with vLLM, LoRA training, QUEEN. Set `HF_HOME` to scratch. Not for serving.
  - SSH hosts `tianlu`, `fuwen`, `tamara` (8x A40 each) and `ziyan` (8x A6000), shared with the lab, no Slurm. Check `nvidia-smi` and use one idle GPU (`CUDA_VISIBLE_DEVICES`). tianlu was idle last time.
  - Setup that worked: one folder `/scratch1/fm70/chess-coach` holding a copy of `models/` (train.py, requirements, data), a uv venv (Python 3.13; system Python is 3.6), `HF_HOME` and `UV_CACHE_DIR` inside it. Run in `tmux` with output teed to a log; watch with `ssh -t tianlu tmux attach -r -t <session>` (read-only, Ctrl-b d to leave).
  - When done: rsync checkpoints and log to `models/data/checkpoints/` on the Mac, then delete the folder. Only the user's own folders stay in `/scratch1/fm70`. `/scratch1` is ~98% full.
  - E2B LoRA, 20K rows: ~5.7 s/step on one A40, ~2 h. Use the Mac (MPS) for eval runs, not lab GPUs: 600 eval questions take ~5 min (adapter) to ~12 min (E4B base).
- Google Colab was tried and dropped: VMs were reclaimed mid-run.
- Downloads are explicit: check size first, `hf download <repo> --local-dir <dir>` (`--include` for single files), load with `local_files_only=True` or `HF_HUB_OFFLINE=1`. Mac gets 4-bit MLX or GGUF; full BF16 only for models to fine-tune.
- `hf` CLI is global via `uv tool`; each `.venv` has its own `huggingface_hub`.
- Stockfish path via `shutil.which("stockfish")`. For bulk analysis, many single-threaded engines beat one big one. Multi-threaded Stockfish is nondeterministic.
- Scripts live in `models/scripts/` (training in `models/training/`) and are run from their folder. Generated data, results and checkpoints go in `models/data/` (gitignored).

## python-chess gotchas

- Squares: a1=0, h1=7, a8=56, h8=63 (`rank * 8 + file`). FEN and `print(board)` show rank 8 first.
- `chess.Board(fen)` has no move history, so repetition checks are wrong on FEN-only boards.
- `board.fen()` writes the ep square only if an ep capture is legal; `board.fen(en_passant="fen")` always does. Pick one for dedup.
- `board.san(move)` before `board.push(move)`.
- Scores: `info["score"].white()` for a consistent view; `score(mate_score=10000)` turns mates into numbers.

## How to write code here

- Simplest implementation that solves the actual task. No generalizing for hypothetical future needs.
- Hardcode known paths and settings as clearly named constants. argparse only when values really change between runs.
- Avoid unnecessary classes, wrappers, config layers and abstractions. Do not create several files that do nearly the same job.
- When replacing an implementation, remove the old one and update references.
- Light type annotations, compact function signatures.
- Comments only with `#`, short, explaining non-obvious reasoning. No docstrings, no decorative section headers.
- Never use em dashes, in code, comments, docs or chat.
- Keep correctness, data safety and essential error handling.
- Preserve unrelated existing work.
- Test that code runs after changes, then explain what changed, why any complexity is needed, and what to do next.
