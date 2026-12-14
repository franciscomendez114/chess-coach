# CLAUDE.md
 
Context for Claude working in this repo. The README covers the public description; this file covers decisions, the data pipeline, and how to write code here.
 
## Project goal
 
Build the best chess coach model I can, treated as an ML engineering problem. Input: a position (FEN) plus Stockfish analysis. Output: short, correct, coach-style answers to questions like "why is line 1 best for White?" or "why is this pawn move bad?".
 
Core principle: the chess comes from tools, the language comes from a model. Stockfish and python-chess decide what is true. The LLM only selects and explains facts it was given. It never evaluates positions on its own.
 
The same fact sheet goes into the model at inference time, not just during training. A 2B model cannot calculate chess; its job is to explain verified engine output.
 
## Decisions so far
 
- Student model: Gemma 4 E2B (`google/gemma-4-E2B-it`), then E4B. LoRA fine-tuning with peft + trl. Thinking mode off.
- Teacher model: Muse Glimmer 30B (Apache 2.0) on Rice compute with vLLM, unless the baseline comparison shows a big gap to a frontier model.
- Frontier model: used only as a quality baseline on the eval set (small number of calls).
- Eval set before any training data. Small pilot (5K to 10K examples) before scaling.
- Publish later on Hugging Face: LoRA adapter, model card with eval table, dataset, code on GitHub.
- Do not train on chess-coach-v6 (CC-BY-NC) or ChessExplained (template text). Reference only.
- MATE (MIT) and Chess-Nut-Engine/chess-sft-data (Apache 2.0) may be mixed in later for board literacy; not the main source.
 
## Phases
 
1. Fact sheet script: FEN in, fact sheet out. Read 20 by hand before moving on.
2. Eval set: ~200 balanced positions, 2 to 3 questions each, automatic checks, 30 to 50 hand-written gold answers.
3. Baselines on the eval set: base Gemma E2B, Muse Glimmer, one frontier model. All get the same fact sheet.
4. Pilot: 5K to 10K teacher examples, filter, LoRA-tune E2B, score on eval set. Fix problems before scaling.
5. Scale to 50K to 100K+, try E4B, then pick a harder problem (fact salience, student modeling, multi-turn).
 
## Data sources
 
- Lichess eval database (CC0): `lichess_db_eval.jsonl.zst` from database.lichess.org, or the Hugging Face copy `Lichess/chess-position-evaluations` (Parquet). Use it to sample positions.
- Lichess puzzle database (CC0): `lichess_db_puzzle.csv.zst`. Themes column gives free ground-truth tags (fork, pin, etc.).
- Lichess game database (CC0): for moves humans actually play, used to pick "why is this move bad?" questions.
- Always inspect the real schema (print a few rows) before writing a parser. Do not assume column names.
 
Puzzle gotcha: the puzzle FEN is the position before the opponent's move. Apply the first move in `Moves` to get the position the player faces; the remaining moves are the solution.
 
Re-analyze sampled positions with local Stockfish at a fixed depth and `multipv=3`, so every example has exactly 3 lines computed the same way. The Lichess evals have mixed depths and line counts.
 
## Position sampling
 
Balance on purpose, otherwise the data drifts toward whatever is most common:
- game phase: opening, middlegame, endgame
- sharp (puzzles) vs quiet (normal game positions)
- eval gap between line 1 and line 2: large (concrete tactic) vs small (roughly equal moves)
- side to move, and rating level for the question
- deduplicate by FEN (use one `fen()` mode everywhere, see gotchas)
- keep eval set positions out of training data
 
## Fact sheet
 
Built by code only (Stockfish + python-chess), no LLM. Per position:
- FEN, side to move, phase, material balance
- top 3 lines in SAN (`board.variation_san`), first ~6 plies, with eval from White's view
- eval gap between lines (large gap means name a concrete tactic; small gap means do not overstate the difference)
- per line, facts from playing it out: material change, captures, checks, hanging pieces created or won, pins, forks, king exposure
- threats: what the opponent would do if the side to move passed (null move), when legal
- current hanging and pinned pieces
- puzzle themes when the position comes from the puzzle database
- for a "why is X bad?" question: analyse X with `searchmoves=[X]`, include its refutation line and the same per-line facts, compared with line 1
 
## Questions
 
Code picks the questions, not the LLM, so coverage stays controlled and every question is answerable from the fact sheet. Types:
- why is line 1 best?
- why is line 1 better than line 2?
- why is move X bad? (X = a plausible human move, from Lichess games at that rating, Maia later)
- what is my opponent threatening?
- what is the plan here?
- what happens if I play X?
- each with a rating level: beginner, intermediate, advanced
 
The teacher may rephrase a template question into natural user wording for variety.
 
## Teacher prompt rules
 
- Use only facts from the fact sheet. No claim the sheet does not support.
- Name concrete moves and squares, not vague phrases like "improves the position".
- Say what the opponent's best reply is.
- If lines are close in eval, say so.
- Match the rating level. Keep it short, a few sentences, like a coach talking.
- Include a few gold examples as few-shot.
 
## Verification (every answer, before it enters the dataset)
 
- Every move mentioned in the answer is legal at that point (regex SAN, check with python-chess).
- Every "piece on square" claim matches the board.
- Direction checks: "wins material" must match the material change in the engine line.
- LLM judge flags claims not supported by the fact sheet.
- Hand spot-check ~100 survivors per batch. Expect to reject a fair share; that is normal.
 
## Training row format
 
Chat format, input = fact sheet + question, target = verified teacher answer:
 
```json
{"messages": [
  {"role": "system", "content": "You are a chess coach. Use only the analysis provided."},
  {"role": "user", "content": "<fact sheet>\n\nQuestion (intermediate): Why is h4 bad here?"},
  {"role": "assistant", "content": "<verified answer>"}
]}
```
 
Store data as JSONL. Keep the raw teacher output and the filter result so rejection reasons can be inspected.
 
## python-chess gotchas
 
- Internal squares: a1=0, h1=7, a8=56, h8=63 (`square = rank * 8 + file`). FEN lists rank 8 first. `print(board)` shows rank 8 on top, like FEN.
- `chess.Board(fen)` has no move history, so repetition checks are wrong on FEN-only boards.
- `board.fen()` writes the en passant square only if an ep capture is legal; `board.fen(en_passant="fen")` always writes it. Pick one for dedup.
- `board.san(move)` must be called before `board.push(move)`.
- Scores: use `info["score"].white()` for a consistent view; `score(mate_score=10000)` turns mates into numbers.
- For board tensors with row 0 = rank 8, use `row = 7 - chess.square_rank(sq)`.
 
## Environment
 
- Mac (Apple Silicon): `brew install stockfish uv`; data deps: `chess numpy pandas pyarrow zstandard tqdm huggingface_hub`. Teacher experiments with Ollama or mlx-lm.
- Rice compute (Linux, NVIDIA): `torch transformers accelerate peft trl datasets vllm`, optional `bitsandbytes`, `unsloth`.
- Stockfish path via `shutil.which("stockfish")`. Use `engine.configure({"Threads": ..., "Hash": ...})`. For bulk analysis, several engine processes with fewer threads each beat one big engine.
- Use deterministic decoding (`do_sample=False`) for eval runs.
- Scripts live in `models/scripts/` and are run from that folder. Generated data goes in `models/data/` (gitignored).
 
## How to write code here
 
- Simplest implementation that solves the actual task. No generalizing for hypothetical future needs.
- Hardcode known paths and settings as clearly named constants. Use argparse only when values really change between runs.
- Avoid unnecessary classes, wrappers, config layers and abstractions. Do not create several files that do nearly the same job.
- When replacing an implementation, remove the old one and update references.
- Light type annotations, compact function signatures.
- Comments only with `#`, short, explaining non-obvious reasoning. No docstrings or triple-quoted comment blocks.
- Never use em dashes, in code, comments, docs or chat.
- Keep correctness, data safety and essential error handling.
- Preserve unrelated existing work.
- Test that code runs after changes, then explain what changed, why any complexity is needed, and what to do next.
 