# CLAUDE.md

Context for Claude working in `models/`. The README covers the public description; this file covers decisions, the data pipeline, and how to write code here. When something here conflicts with a general best practice, follow this file unless told otherwise.

## Goal

Fine-tune an open model (LoRA) into a chess coach. Decided Dec 21 with the backend owner: the app is a web app, and the model is our own, served from our own GPU server (or a hosted endpoint) through the backend, so it no longer has to fit a laptop or phone. Explanation quality and robust coaching come first; no API "GPT wrapper" at inference (teacher models only write training data). The base is chosen by the size test (see Results). Given a position it answers:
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

Data pipeline scripts are in `models/scripts/`, training in `models/training/`, evaluation in `models/evaluation/` (its scripts import the pipeline modules from `scripts/`).

`fact_sheet.py` (done, tested)
- Single: `python fact_sheet.py --fen "<fen>" --depth 18`. Import: `from fact_sheet import fact_sheet`.
- Batch: `python fact_sheet.py --input <fens.txt> --output <sheets.jsonl> --workers N`. One single-threaded Stockfish per worker; only the main process writes, in input order. A failed position becomes `{"fen", "error"}` and the run continues. Every search also stops after 30 s (`MAX_SECONDS`): one depth-18 search once ran for over an hour. Output is overwritten, no resume, so chunk big runs (~10K).
- Row: FEN, piece lists, side to move, phase, material, top 3 lines (SAN, evals, `mate_in`, win%, per-line facts), gap with label (small / moderate / large / only_mate), null-move threat, hanging pieces, pins, themes, plus `text` (the rendered sheet the model reads).

`sample_puzzles.py` (done, tested)
- Downloads Kaggle puzzles into `data/raw/chess-puzzles` (skips if present).
- Filters NbPlays >= 100, Popularity >= 50, one puzzle per game. Picks 200 eval positions first, then 100K training positions from other games, even across rating bands (<1000, 1000-1400, 1400-1800, 1800-2200, 2200+). Applies the opponent's first move.
- Writes `data/processed/puzzles/positions.{jsonl,txt}` and `eval_positions.{jsonl,txt}`. The `.txt` files are plain FENs in the same order as the `.jsonl` rows.

Sheet v3 (Dec 21, after the fact sheet audit in `docs/fact_sheet_audit.md`): every fact the coach needs is a lookup, in words, with owner, square and moment. All sheets were rebuilt (puzzles on ziyan, games on tianlu and ziyan). Older sheet versions, the v2 conversations and the bake-off answers were deleted on Dec 22.
- Header: "You are Black, and it is your move (move 20, middlegame)", material with the extra pieces named ("Black is up 11 points (extra pieces: Black has a queen and two pawns)"), "Evaluation with best play: -9.48, Black is winning".
- Every eval has words for who is better (`eval_words`, thresholds 0.5 / 1.5 / 3.0); moves in lines are all numbered ("20. gxf3 20... Qg5+").
- Lines run at least 6 plies and on while captures continue (up to 10). Line facts: each capture with owner, piece and square ("White's pawn takes Black's rook on f3", "(taking back)"), checks and discovered or double checks, forks, single attacks on bigger or undefended pieces, skewers, discovered attacks, a fork threatened next move, castling; then "Taken in the line", material at the end with the change, queens off, new passed pawns, and hanging and pinned pieces "at the end of the line".
- Captures and checks now: each with what it takes, the line, net material, eval words and a verdict against line 1 (win% points, inaccuracy/mistake/blunder, or "it allows a forced mate in 5, which line 1 does not"). Threat with the threat line's captures. Pins include relative pins (to a queen or rook).
- "Pieces now": for each piece what it attacks, what defends it and what attacks it, plus pawns attacking pieces. Knights and bishops on their starting squares; castling rights with what stops castling now.
- Concepts: passed pawns with squares to promotion, pawn majorities by wing, opposite-coloured bishops, king zone attackers with the squares they hit, space and mobility compared in words.
- `check_move` output uses the same line facts and a verdict sentence.
- Cost: about 1.6 s per position single-threaded; median sheet 1,460 Gemma tokens (v2: 710). Student contexts: median ~2,400, max ~7,200 tokens.

Sheet v2 (added after the first LoRA run, replaced by v3; its files were deleted):
- `concepts.py`: pawn structure (passed, isolated, backward, doubled), open and half-open files, rooks and queens on them, outposts, bishop pair, king safety (shield, enemy pieces aiming at the king zone, files next to the king without its own pawn, king still in the center; skipped in endgames), pawn space, mobility.
- In `fact_sheet.py`: every capture and check searched with `root_moves` at depth 12 ("Captures now: Nxe5 wins 3 points (...)"), "Tempting but bad" (the biggest-looking capture or check that is 15+ win% worse than line 1, with its refutation), and a "Quiet position" line (`is_quiet`) when the line 1 vs line 2 gap is small or moderate and there is no winning capture, hanging piece, threat, mate or check. The gap condition matters: without it 17% of puzzles were called quiet, because their winning move is a quiet move that sets up a tactic. Result: 0.05% of puzzles and 38% of game positions are quiet.
- Cost: 399 positions in 75 s at depth 18 with the default 16 workers (~0.19 s wall time each), so 100K positions is ~5 h on the Mac.

`sample_games.py` (done): streams the Lichess dump, keeps analysed games with Termination Normal or Time forfeit, speed blitz or slower (base + 40 * increment >= 180), both players 1000 to 2400, 20+ moves. Four bands by average rating (1000-1300, 1300-1600, 1600-1900, 1900-2400) filled equally. 200 eval games first. 2 positions per game from ply 10 on, each from the phase picked least so far (endgames come out ~28%). Writes `data/processed/games/{games,positions}.jsonl`, `positions.txt` and the `eval_` versions. Position rows carry `ply` and `move_played`.

`game_sheet.py` (done): PGN in, game facts out, from the PGN's own `[%eval]` and `[%clk]`. Players' ratings (never usernames), speed, opening, how it ended, eval at the end of each phase and every 10 moves (with words), per side inaccuracy/mistake/blunder counts by win% drop (Lichess thresholds 10/20/30). v3: the 3 costliest mistakes per side costliest first with the drop and "White's biggest", each with the depth-16 better move ("Instead, White could play ...") and the engine's punishing reply ("Why it was bad"), both with captures and net material, plus the reply actually played; inaccuracies listed; turning point as "from X on, Black stayed clearly better"; time trouble (under 30 s); and the moves, each numbered, with what every capture took and our mistake labels ("16... Bxe4 (takes pawn)", "11. Ne2 (blunder)"). `--workers` for batch runs. Chess.com games (Dec 25): no evals, so `add_evals()` runs Stockfish at depth 14 on every position first (4 to 14 s per game; on 6 Lichess games with their evals removed it found the same biggest mistake for each side 12 of 12 times, depth 12 only 10); also reads "600" and daily "1/259200" time controls, `ECOUrl` openings and Chess.com's Termination texts. Lichess sheets are unchanged.

`game_qa.py` (done): one position per game. Context = game sheet + "You played X" + clean moves + "In the game N. Move was played here (eval a -> b, a mistake)" + position sheet. "I" is always the side to move, so position questions from `factual_qa.py` stay consistent. 10 types: result, opening, biggest mistake, opponent's mistake, mistake counts, turning point, time trouble, eval at end of a phase, the move played here, and one position question. Writes `game_factual_qa.jsonl`; `conversations.py` reuses its question types and context blocks. Rows are ~1,500 tokens median, 2,161 max, so training needs `max_length` ~2560.

The game block is "GAME", "You played Black.", then the game sheet (moves included). The position block says "You played 20. gxf3 here in the game: eval -9.53, Black is winning -> -9.61, Black is winning; the engine's top move".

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

Conversations (teacher data):
- `conversations.py --num N --output <file> [--eval]`: 1 to 3 turn chats (40/40/20), half game mode (game context from `game_qa.py`), half position only (puzzle or game position sheet). Recipes are fixed turn sequences that read in order, e.g. top lines -> why line 1 -> plan. Code writes factual turns (top lines, best move, board questions, game facts); teacher turns (why best, compare lines, plan, tempting, concept, threat, why not my move, what went wrong, my mistake, turning point, focus, tip, off topic at 3%) are left as `None` and listed in `teacher_turns` (message index + type). `effort`: medium if any explanation turn, low for off topic only. 300 conversations take ~4 min (Stockfish for tool calls and extra sheets).
- Tool `check_move` (`TOOLS` and `check_move()` in `fact_sheet.py`): "what if I play X?" for a move not in the current sheet or an earlier check becomes a tool call (Gemma 4's native `tool_calls` + `role: tool`), the check result (eval against line 1, win% drop and label, engine line with `line_facts`), then the teacher's explanation. 20% of X are illegal (an opponent's move), answered by code. `what_if_known` asks about a move the sheet covers, answered without the tool. Test: `python fact_sheet.py --fen ... --move Rg1`.
- Position switches (30% of game chats): "switch" in a recipe moves to the next position of the same game where I am to move (the 2 sampled ones, plus the position before my biggest mistake, its sheet built on the fly). The new block goes in front of the next question; nothing is replaced. `view(messages)` is what the model sees: newest block CURRENT, the one before EARLIER in full, older ones one line ("EARLIER POSITION (Black to move): 6... Bc5 was played here; the engine's top move was Nc6 (+0.30)"). The app must apply the same `view()`.
- `teacher.py --input --output [--num]`: fills teacher turns with GPT-6.3 Astra via one-off `codex exec --ephemeral --ignore-user-config` in an empty temp folder (no sessions saved; checked). One call per conversation: the whole conversation with `[REPLY n]` placeholders, all replies back as JSON (`--output-schema`), each reply written as if later turns had not happened. Medium effort for explanation turns (eval set and the first 82 train conversations were answered at high; the user judged medium close enough at about half the usage). 4 conversations at a time, resumable, stops after 3 failures in a row and prints Codex's ERROR line. Usage: per-turn calls at high effort used ~79% of a 5-hour ChatGPT window for 148 conversations, so batch with `--num` (it resumes).
- v3 teacher prompt (Dec 21): use the sheet's words for who is better, what captures take, what pieces attack and defend; never state those unless written; do not mix lines or present an alternative as what happened; "at the end of the line" facts are not now. Each reply ends with one short lesson for other games when it fits. Reply length by type in the placeholder: about 60 to 120 words for single-move questions, 100 to 180 for plans, concepts and game reviews, one or two sentences off topic (the user liked the Opus bake-off answers: longer and more informative, with a lesson). The v3 data is answered by GPT-6.2 Sol at xhigh through the OpenRouter Batch API (`teacher.py --batch --model openai/gpt-6.2-sol`, about half price, ~$0.0085 per conversation; batches of 500, two in flight, ids kept in `<output>.batches.json` so a rerun collects instead of paying twice). v3 eval set: 200 conversations, all pass the checker, median 80 to 140 words by type.
- `check_answers.py --input --output [--show-failures]`: per teacher turn, against its `view()`: every piece move/capture and eval must be written there, piece-on-square claims must match the current board or be written there (skipped for game-wide and multi-position questions), concept claims (isolated/passed/backward/doubled pawn, outpost, open/half-open file, hanging/pinned piece on a square) must share a line of the context with that square or file, no correcting earlier coach turns ("I undersold"), no markdown. Writes passing conversations, `<output>_failed.jsonl`, and `<output>_rows.jsonl`: one training row per assistant turn (tool calls included) with `prompt` = `view()` before it, `completion`, `tools`. `train.py` reads these rows as they are. Pawn pushes and material claims ("you win a pawn") are not checked yet. The teacher prompt also says earlier coach replies are correct and concepts must be described as the analysis lists them.
- Two early 50-conversation bake-offs (deleted, replaced by the 200 eval conversations) passed every check; by hand the answers were grounded, explained the engine check against line 1, and referred back to earlier positions and advice. Occasional unsupported extras ("isolated passed pawn on d6", material counts).
- Teacher bake-off on the first 50 eval conversations (`teacher.py --model <openrouter id>`, key `OPEN_ROUTER_API_KEY` in the repo `.env`): all three teachers pass every check, so read answers by hand. Muse Spark Open ($0.010/conversation) had 2 factual slips in 8 answers read ("trade your queen for a knight", "checkmates and forks"); Muse Wonder ($0.034) had none but reads like a report of evals; Astra explains ideas best. Decision (Dec 20): Astra for the trial set, Muse Wonder is the option to scale the full run. New OpenRouter accounts are limited to 20 requests per minute.
- `TOOLS` lives in `fact_sheet.py` and is declared in every row, factual Q&A included, since the app always declares it. `game_qa.py` says when a move let a forced mate slip ("a forced mate missed").
- Training conversations (Dec 20): 683 answered by Astra (81 high, 537 medium, the rest low or code-only), the other 2,317 by GPT-6.2 Sol at xhigh through OpenRouter (~$27, ~$0.012/conversation, median 54 words; xhigh is the only effort where Sol thinks). Checker: 2,999 of 3,000 pass (5,883 rows); the one fail says "doubled c-pawns", true after the line but not in the sheet. `check_answers.py` also makes replies plain (straight quotes, em dash to comma, en dash and minus to hyphen) before checking.
- Trial set (Dec 20, v2, deleted): all checked train conversation rows plus 5K puzzle and 5K game factual rows, 15,883 rows; the v3 mix replaced it (`make_train_set.py`).
- Gemma template check: a tool-call completion renders as `<|tool_call>...<tool_call|><|tool_response>`, so the backend stops on `<|tool_response>`, runs `check_move`, appends the result and continues the same model turn. Every per-turn prompt is a clean prefix of its full row. Conversation rows: median ~1,560 tokens, max ~3,500, so `max_length` is 4096.

`check_answers.py` v3 checks, also used to score students: capture victims ("Nxf2 takes your rook" against what the context says that capture took, matched by move number when given), the side named better against the sign of the one eval in the sentence, "you are up a pawn" (now, not after a line) against the material, and "biggest mistake" against the game sheet's "biggest".

`evaluation/run_eval.py --model <repo or folder> [--adapter <dir>] --name <short> --tp N` (lab, vLLM): replies of a base or a fine-tuned adapter to every assistant turn of the v3 eval conversations (tool, code-written and explanation turns, each with its `view()` context and `check_move` declared) and to the 600 factual questions, into `data/results/<name>_chat.jsonl` and `<name>_factual.jsonl`. It was the size test's script (`size_test.py`, explanation turns only). Thinking off (`--template-kwargs`; Glimmer has no "off", so `{"reasoning_effort": "low"}` and `--think-tokens 1600`, reasoning stripped); Qwen4 needs vLLM nightly and `--trust-remote-code` (its chat encoder lives in its repo). Inkling-2-Mini is NVFP4 only, which A6000s cannot run.

`evaluation/judge.py --replies name=file ... --save <file> [--batch]`: Sol judges the explanation turns, any number of replies per turn plus the reference, shuffled as A, B, C, ...; `--batch` uses the Batch API (half price).

`evaluation/score_chat.py <files>`: pass rates of `run_eval.py` replies per turn kind and type (tool calls, code-written facts, explanations checked by `check_answers.py`), one column per file. It was `chat_test.py`, which also generated E4B replies on the Mac; the Mac generators (`chat_test.py`, `gemma_test.py`) were removed on Dec 22 since eval now runs on the lab with vLLM.

`training/make_train_set.py`: the v3 mix, all checked train conversation rows (11,871) plus 5K puzzle and 5K game factual rows, into `data/processed/v3_train.jsonl` (21,871 rows); eval: the 200 v3 eval conversations (374 rows) plus 300 + 300 factual rows into `v3_eval.jsonl` (974). Rows are ~2,550 Gemma tokens median, 7,670 max, ~62M tokens per epoch.

`training/train.py --model <base> --name <run>` with `accelerate launch --multi_gpu --num_processes N`: QLoRA (4-bit nf4 base, one copy per GPU, data parallel), LoRA r=64 (alpha 128) on the language model's attention and MLP layers (not vision/audio), peft + trl `SFTTrainer` with prompt/completion rows, so loss is on the answer only. 2 epochs, 16 rows per step, lr 1e-4 cosine, 3% warmup, max_length 8192. Eval and a checkpoint every 250 steps; the best by eval loss is kept and copied to `final/`, early stop after 3 evals without improvement; resumes from the latest checkpoint. transformers 5: `warmup_steps` takes a fraction (no `warmup_ratio`); TRL turns activation checkpointing on by default.

## Serving (`models/serving/`, Dec 25)

The coach is its own service. Deven's backend already forwards the coach contract (`backend/app/schemas/coach.py`) to `COACH_MODEL_URL`, so he needs no Python from us. Plan: test on one lab GPU first, cloud (Modal) later; the GPU starts only when the user says so.

- `server.py`: `POST /messages` (contract request in, contract events out as NDJSON), `POST /prepare` with `{"game": {"pgn"}}` (analyzes a game early), `GET /health` (model version, `model_ready`). Run: `cd models/serving && ../.venv/bin/uvicorn server:app --port 8100`; backend with `COACH_PROVIDER=model COACH_MODEL_URL=http://localhost:8100/messages`.
- `coach.py`: request to messages, `view()`, the `check_move` loop (at most 2), and moves in the reply to clickable `line` events. Uses `question`, `position`, `references` (only the position of the last one), `game.pgn`, `conversation`, `player.color`; ignores `analysis`, `moments`, `rating`, `weaknesses`.
- Game chat (game sheet + position blocks) for finished games, always at the player's own turn as in training: the last own turn up to the board shown, else the first (the app opens games at the start). Position chat (sheet only) for variations, unfinished games, a named move of the other side, and "what should <other side> play?".
- When the side to move is not the player, the sheet's "you" is the opponent, so the service opens the reply with "Looking at it from Black's side, who is to move here."
- `past_answers` remembers (in memory) which position and which engine checks each answer was about, found again by the answer's text. A short follow-up ("Why is that?") stays with that position, and its check goes back into the messages as in training. After a restart it falls back to the position shown.
- Moves added after a game's last position look like game moves in the app's PGN.
- `analysis.py`: 4 Stockfish processes with 2 threads each, and a cache shared by simultaneous requests. An open engine keeps the process alive, hence `close()`.
- vLLM gets `tool_choice: "none"`: the tool stays in the prompt and the call comes back as plain text, as in the eval.
- `start_lab.sh <gpu>`: vLLM on one ziyan GPU plus the SSH tunnel to `localhost:8001`; Ctrl-C stops both and frees the GPU. The model loads in about 2 minutes; the weights and adapter stay in `/scratch/fm70/chess-coach`.
- `test_serving.py` (no GPU, ~10 s): 335 eval questions give the same messages as training; tool calls render the same; service + real backend end to end with a stand-in for vLLM.

Tested on one A6000 (Dec 25, full-precision base + adapter, ~43 GB with vLLM's cache):
- The 374 eval turns through the service's HTTP call: 368 pass (98.4%, as in the offline eval), `check_move` 24 of 24. 34 questions with sheets built fresh from PGNs without evals: 33 pass, tool used exactly when it should be.
- In the real app, one or two users: first text 0.5 to 5 s, whole answer 4 to 16 s. First question on a new game: 6 to 21 s to the first text while Stockfish analyzes the game, 0.8 s after `/prepare`, so the app should call it when a game opens. 16 replies at once: ~150 tokens/s in total, 16 s median per reply.
- Not tested: 4-bit, cloud load time, slower cloud CPUs for Stockfish.
- Seen in answers: the known misreads, for example "Black has a passed pawn on e4" when the check says White took it.

## Results so far (600 eval factual Q&A, clean = correct and no false claims)

| system | clean | false claims |
|---|---|---|
| E2B base | 56% | 8% |
| E4B base | 57% | 3% |
| E2B + factual LoRA (20K) | 80% | 8% |

Trial adapter (Dec 21, `gemma_e4b_qat_trial_lora`, v2 sheets, QAT E4B base; the v1 rows above are not comparable):

| system | factual clean (600) | false claims | conversation turns pass (380) | check_move right (24) | explanations pass (255) |
|---|---|---|---|---|---|
| E4B QAT base | 75% | 2% | 9% | 1 | 8% |
| E4B QAT + trial LoRA | 93% | 1% | 99% | 24 | 99% |

- `chat_test.py` (now `evaluation/score_chat.py`) replayed each eval conversation turn with its `view()` context and scores it with `check_answers.py`'s checks, plus tool use and, for code-written turns, the same moves as the reference. Results in `data/results/chat_e4b_qat[_lora].jsonl`.
- The base fails on form, not invention: markdown in 298 of 356 replies, 15 cut off at 400 tokens, wrong move lists in 53 of 101 code turns, almost never calls `check_move` ("I do not have an engine evaluation for Nc6"). Ignoring markdown and cut-offs, both models have unsupported moves/pieces/concepts in only ~1% of replies.
- So the checker measures rules, not accuracy. Read by hand, the adapter still makes errors it passes: piece mix-ups ("take your rook with Nxf2 and then your queen with Nxh1", actually the rook), picking the wrong mistake from the sheet's list, an invented continuation move, an unsupported "half-open c-file". Next: an LLM judge on each reply against its context, plus the user's ratings.
- LLM judge (`evaluation/judge.py`, GPT-6.2 Sol xhigh, ~$0.03 per turn, $7.46 for 254 of 255 explanation turns; eval_conv_00018 always fails). Per turn it sees the context and three replies in a random order: teacher reference, base, adapter. Errors are "wrong" (contradicts the context or misstates a move) or "unsupported"; score 1 to 5. Results in `data/results/judge_e4b_qat.jsonl`.

| replies | score | no errors | any wrong | any unsupported | errors per reply |
|---|---|---|---|---|---|
| teacher reference | 4.88 | 97% | 3% | 0% | 0.03 |
| E4B QAT base | 3.06 | 39% | 52% | 29% | 1.41 |
| E4B QAT + trial LoRA | 3.66 | 50% | 48% | 7% | 0.74 |

- The adapter beats the base on 149 turns, loses 59, ties 46; it beats the teacher on 6. It nearly stopped inventing (unsupported 29% to 7%) but still misreads the sheet in about half its replies: evals read from the wrong side ("Black could keep a small edge" at +0.63), what a move captures ("axb5 took a pawn", it took a bishop; "Rg1 takes the knight", it only attacks it), alternatives read as continuations (10... Nxe3 as a White line), invented pawn-structure reasons. Best types: threat 4.7, what_if 4.4, tempting 4.4, plan 4.3, concept 4.1. Worst: my_mistake 2.9, compare_moves 2.8, followed_plan 2.8, what_went_wrong 3.0, off_topic 3.0 (the steer-back sentence makes the claims).
- The judge is not too strict: the reference scores 4.88 with errors in 3% of replies.
- Root causes of the adapter's 189 judged errors, a section-by-section sheet audit and prioritized fixes: `docs/fact_sheet_audit.md` (Dec 21). About 60% of errors trace to the sheet (capture victims missing from the move list and game lines, evals without words or side, no trade or material summaries, mistakes not ranked, no piece relations); errors are higher when the player is Black (54% vs 43%) and in game mode (56% vs 40%).
- Factual: lookup types near 100%, captures 62% to 97%, piece attacks 46% to 84%; attackers/defenders stays weak (35% to 44%), not in the sheet yet. Eval phrasings still match training templates.

Size test (Dec 21, `size_test.py`, now `evaluation/run_eval.py`, on ziyan, zero-shot on the v2 eval contexts, judged by Sol in one call per turn with all seven replies, `data/results/judge_size.jsonl`, $11.56 by Batch API):

| replies | judge score | no errors | any wrong | any unsupported | wrong errors per reply | factual clean (600) |
|---|---|---|---|---|---|---|
| teacher reference | 4.87 | 96% | 4% | 1% | | |
| E4B QAT + trial LoRA (fine-tuned) | 3.73 | 51% | 46% | 7% | 0.63 | 93% |
| Muse Glimmer 1.5 30B (reasoning "low") | 3.92 | 46% | 47% | 16% | 0.86 | 72% |
| Gemma 4 31B | 3.30 | 27% | 59% | 47% | 1.08 | 75% |
| Gemma 4 26B-A4B | 2.93 | 18% | 72% | 55% | 1.50 | 74% |
| Gemma 4 12B | 2.91 | 18% | 71% | 58% | 1.69 | 74% |
| Qwen4-35B-A3B (thinking off, greedy) | 2.64 | 20% | 75% | 50% | 2.05 | 55% |

- Zero-shot, only Glimmer beats the fine-tuned E4B (wins 100, loses 76, ties 79), and it thinks first (median reply 139 words after up to 1,600 thinking tokens; it has no "off"). Gemma 31B is the best model that answers without thinking, and loses to the fine-tuned E4B 68 to 123.
- Size does not fix reading: every base model, 12B to 35B, scores 72 to 75% on the factual questions, like base E4B (75%), and misreads the sheet (any wrong 47 to 75%). Fine-tuning removed most unsupported claims in E4B (29% to 7%), so the bigger bases should drop the same way; the misreads are what the v3 sheet targets.
- Qwen4 is weak here: greedy decoding against its recommended sampling, 71 of 255 replies cut at 400 tokens, and 55% on factual. Inkling-2-Mini ships only NVFP4 weights, which the A6000s cannot run.

Gemma 4 12B v3 fine-tune (Dec 22, `data/checkpoints/gemma12b_v3_lora/final`, QLoRA r=64 on `google/gemma-4-12B-it`, 21,871 rows, 2 epochs, 2,734 steps, 19.5 h on fuwen's 8 A40s). Eval loss every 250 steps: 0.266 / 0.225 / 0.188 / 0.179 / 0.170 / 0.165 / 0.164 / 0.161 / 0.1605 / 0.1602 / 0.1602; best checkpoint-2500. The second epoch took it from 0.170 to 0.160, flat over the last 1,000 steps, no rise. Eval with `run_eval.py` on the v3 eval set (8 min for both models on 2 GPUs each):

| system | conversation turns pass (374) | check_move right (24) | code-written facts (100) | explanations pass (250) | median words | factual clean (600) | false claims |
|---|---|---|---|---|---|---|---|
| Gemma 4 12B base | 4% | 0 | 10% | 2% | 245 | 78% | 5% |
| Gemma 4 12B + v3 LoRA | 98% | 24 | 100% | 98% | 110 | 97% | 0% |

- The base fails on form (markdown in 191 replies, 143 cut off at 400 tokens, never calls `check_move`). The adapter's 6 checker flags are material slips ("says Black up a rook") and one unneeded tool call.
- Factual: every type 95 to 100% except attackers/defenders (67%). Every miss is about a pawn's defenders: the sheet's "Pieces now" covers pieces, and pawns only when they attack a piece, so "what defends the pawn on g5" is not answerable from the sheet. Sheet gap to fix next (pawn relations, at least for attacked or undefended pawns), or drop pawn targets from that question type.
- Sol judge on the 250 v3 explanation turns (`data/results/judge_gemma12b_v3.jsonl`, $6.37 by Batch API), teacher reference 4.85 (97% no errors), base 12B 2.72 (13% no errors, 78% any wrong, 62% any unsupported, 3.28 errors per reply), fine-tuned 12B 4.09 (60% no errors, 36% any wrong, 8% any unsupported, 0.56 errors per reply). Tuned beats base on 195 turns, loses 30, ties 25; beats the reference on 5. Not strictly comparable to the v2 numbers above (other eval conversations and sheets), but the E4B trial LoRA was 3.66 to 3.73 with 46 to 48% any wrong, and zero-shot Glimmer 3.92. Best types: threat 5.0, what_if 4.7, same_mistake 4.7, tempting 4.5. Weakest: off_topic 2.9 (the reference also gets 3.0), turning_point_why 3.4, compare_moves 3.6, concept 3.7, what_changed 3.7. The 119 remaining "wrong" errors are mostly: an engine-line move told as what happened in the game, material in a line misread ("unchanged" when one side gains a piece), the phase called a pawn ending with pieces left, which piece pins which, and checks or captures at the wrong moment of a line.
- Error causes (`evaluation/classify_errors.py`, Sol sorts each judged error of the tuned 12B by cause, `data/results/errors_gemma12b_v3.jsonl`, $0.87): of 139 errors, misread a clearly written fact 64 (46%: wrong piece or square, what a capture took, side or eval, pin or attack, check), line mixup 33 (24%: an engine line told as the game, a move moved into another line, "at the end of the line" told as now), invented 30 (22%: story linking facts, most of the "unsupported" errors), sheet unclear 7 (5%), sheet gap 4 (3%), judge wrong 1. So about 92% are the model's, not the sheet's. Sheet fixes found: "keeps material level net" / "wins 2 points net" read as the final balance (say "no change in material: Black stays 1 point up" and give the balance at the end), a "skewer" label where the queen is in front of the king (that is a pin), a "new passed pawn" that was already passed, and pawn defenders missing from "Pieces now".
- `score_factual_qa.py` material check updated for v3 wording (": Black is up 2 points", "material is level").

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

To try before the full run (decided Dec 20 to keep the trial prompt unchanged):
- Reply length by question type instead of one 120-word cap: short for single-move questions (why not X, tempting, what if), up to ~150 to 180 words for game summaries, focus and plans. Keep first replies concise on purpose: the chat allows follow-ups, a small student makes more false claims the longer it writes, and on-device generation is slow.
- "When it fits, end with one lesson the player can use in other games." This was the best part of the Opus 5.5 bake-off answers ("look at your checks first when the position is this sharp"), without its length.
- Decide with the trial: the user rates a few dozen trial answers; if they feel thin, lengthen.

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
3. Conversations pipeline built with the `check_move` tool and position switches; all 200 eval and 3,000 train conversations are answered and checked. Trial adapter trained (Dec 20): `data/checkpoints/gemma_e4b_qat_trial_lora/final`, LoRA r=16 on `google/gemma-4-E4B-it-qat-q4_0-unquantized`, 15,883 rows, 1 epoch, 993 steps, eval loss 0.388 / 0.351 / 0.327 / 0.313 / 0.311 at steps 200 / 400 / 600 / 800 / end, final train loss ~0.21 to 0.30. Evaluated on the Mac against base E4B (see Results). Judged by Sol (see Results): fewer inventions, still misreads the sheet in about half its explanations. Next (Dec 21): sheet v3 and new teacher data (6,000 train and 200 eval conversations, Sol xhigh, lessons and lengths by type), then fine-tune the size-test finalists on it: Muse Glimmer 1.5 30B and Gemma 4 31B, with the E4B on the same data as the baseline. Dec 22: Gemma 4 31B measured at ~32 h per epoch on fuwen's 8 A40s (FSDP bf16 ~130 s per 16-row step, QLoRA ~113 s), too slow, so the user chose Gemma 4 12B QLoRA r64, 2 epochs, on all 8 fuwen GPUs (`gemma12b_v3_lora`, ~23 s per step, 2,734 steps, ~18 h plus evals); `after_training.sh` on fuwen then runs `run_eval.py` on the best adapter and on the base 12B. The Q4_0 GGUF step is dropped (web app, served model). The tool loop, `view()` and the v3 sheet format stay inside `models/serving/`, so the backend does not see them.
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
- Rice (NVIDIA, batch jobs): teacher generation with vLLM, LoRA training, QUEEN. Set `HF_HOME` to scratch. Not for serving the public app; testing it ourselves through an SSH tunnel is fine (Dec 25).
  - SSH hosts `tianlu`, `fuwen`, `tamara` (8x A40 each) and `ziyan` (8x A6000), shared with the lab, no Slurm. Check `nvidia-smi` and use only idle GPUs (`CUDA_VISIBLE_DEVICES`); more than one is fine when a run needs it (Dec 21). tianlu was idle last time.
  - Setup that worked: one folder `/scratch1/fm70/chess-coach` holding a copy of `models/` (train.py, requirements, data), a uv venv (Python 3.13; system Python is 3.6), `HF_HOME` and `UV_CACHE_DIR` inside it. Run in `tmux` with output teed to a log; watch with `ssh -t tianlu tmux attach -r -t <session>` (read-only, Ctrl-b d to leave).
  - ziyan setup: `/scratch/fm70/chess-coach` with `.venv` (vLLM 0.35), `bin/stockfish`, and for serving (Dec 25) `weights/gemma12b`, `adapter/` and `vllm_cache/`. The size test's nightly venv, uv cache and logs were deleted on Dec 25. Stockfish 19 for the lab is built from source on tianlu with `/opt/rh/gcc-toolset-13` (the release binary needs a newer glibc than the servers' 2.28), `make profile-build ARCH=x86-64-avx512`; the same binary runs on ziyan. ziyan's 128 cores do 100K v3 sheets in about 35 min with 110 workers; tianlu is about 3x slower per worker. The lab venvs need the `chess` 2.x package, not the old `python-chess` 1.11.
  - fuwen setup (Dec 22, 8 A40s, idle then): `/scratch/fm70/chess-coach` with `.venv-train` (torch 2.16, transformers 5.27, trl 1.20, peft 0.22, bitsandbytes 0.51), `.venv` (vLLM, for eval), `weights/`, `HF_HOME` and `UV_CACHE_DIR` inside it. No tmux on fuwen: start jobs with `setsid nohup ... &`. Its GPUs are linked by PCIe only (pairs on a switch, cross-socket otherwise), so sharding a bf16 31B (FSDP) gains nothing over QLoRA.
  - fuwen folder deleted on Dec 22 after the 12B run (adapter, trainer state and log are on the Mac); only the vLLM compile caches of my runs were removed from `~/.cache/vllm` (it also holds the user's own).
  - When done: rsync checkpoints and log to `models/data/checkpoints/` on the Mac, then delete the folder. Only the user's own folders stay in `/scratch1/fm70`. `/scratch1` is ~98% full.
  - E2B LoRA, 20K rows: ~5.7 s/step on one A40, ~2 h. E4B QAT LoRA, 15,883 rows, batch 2 x 8: ~23 s/step, 20.5 GB, ~7 h with 5 eval passes of ~7 min. The `kernels` package needs the Hub online (no `HF_HUB_OFFLINE`). Eval runs may use idle lab GPUs too (Dec 21), for example vLLM for models too big for the Mac. On the Mac, 600 eval questions take ~5 min (adapter) to ~12 min (E4B base).
- Google Colab was tried and dropped: VMs were reclaimed mid-run.
- Downloads are explicit: check size first, `hf download <repo> --local-dir <dir>` (`--include` for single files), load with `local_files_only=True` or `HF_HUB_OFFLINE=1`. Mac gets 4-bit MLX or GGUF; full BF16 only for models to fine-tune.
- `hf` CLI is global via `uv tool`; each `.venv` has its own `huggingface_hub`.
- Stockfish path via `shutil.which("stockfish")`. For bulk analysis, many single-threaded engines beat one big one. Multi-threaded Stockfish is nondeterministic.
- Scripts live in `models/scripts/` (training in `models/training/`, evaluation in `models/evaluation/`) and are run from their folder. Generated data, results and checkpoints go in `models/data/` (gitignored).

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
