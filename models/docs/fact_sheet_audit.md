# Fact sheet audit: what the trial adapter gets wrong, and how much a better sheet can fix

December 21, 2026. Based on the trial adapter `gemma_e4b_qat_trial_lora` (E4B QAT, LoRA r=16, 15,883 rows) and the Sol judge run on the 200 held-out eval conversations.

## 1. Summary

- The Sol judge found 189 errors in the adapter's 254 explanation replies (0.74 per reply; 48% of replies have at least one "wrong" claim). Every one of the 189 was read and given one root cause.
- About **60% of the errors trace back to the sheet**: a fact the reply needs is not written anywhere (what a capture took in the game, who gives what in a trade, what a piece attacks), or it is written in a form the model has to convert (bare evals from White's view, material as a point total, mistakes in move order with no ranking). The rest are reasoning errors (reading the state in the middle of a line, geometry the model works out itself) and unsupported "why" claims. The sheet can only partly help with those.
- Two clusters show the cause directly:
  - **When the player is Black**, a reply has a "wrong" claim 54% of the time, against 43% for White. Black is 40% of turns but 19 of the 28 side and eval errors. Every eval in the sheet is from White's view, and only the phase evals come with words.
  - **Game-review questions** have a "wrong" claim in 56% of replies, against 40% for position questions. In 20 of the 22 errors about what a capture took, the move was only in the game's move list or in a "better was" line. Neither says what a capture takes. Only the engine lines do.
- This repo has seen the same pattern before. In the first LoRA, "captures" scored 17% (with 50% false claims) while the model had to work them out. Once the sheet listed "Captures now", the same question type scored 97%. Turning a calculation into a lookup is what works.
- **Realistic ceiling.** If the sheet changes below are made and the teacher data is rebuilt, errors per reply should drop from 0.74 to roughly 0.25 to 0.40. Replies with a "wrong" claim would fall from 48% to roughly 20 to 30%. The teacher is at 3%. A perfect sheet does not close that gap, because about a third of today's errors are reasoning and inference that the sheet cannot carry: plans in quiet positions, why a move works when the engine line does not show it, the state halfway through a line, and stories that span a whole game.

## 2. Method

- Data:
  - `data/results/judge_e4b_qat.jsonl`: 254 explanation turns. Each is judged by GPT-6.2 Sol (xhigh), which sees the teacher reference, the base model's reply and the adapter's reply in random order.
  - `data/results/chat_e4b_qat_lora.jsonl`: the adapter's replies.
  - The contexts are rebuilt with `conversations.view()`, so they are exactly what the model saw.
- **Labelling:** I read all 189 adapter errors and gave each one primary root cause (section 3).
- **Cross-checks:**
  - For capture-victim errors: where in the context the capture appeared (move list, game sheet, engine line, line facts).
  - Error rate by the player's side.
  - Error rate by mode (game or position).
  - How often teacher answers make each kind of claim (3,995 training replies).
- **How strict the judge is:** the teacher's replies scored 4.88 of 5 with errors in 3% of replies, so the judge is not harsh. About 5 of the 189 errors (roughly 3%) are nitpicks ("Kd1 is still in the center", "the open file is not what makes Kc4 legal"). The numbers below keep them.

## 3. Error taxonomy (189 adapter errors)

| code | root cause | errors | share | game review / position | can the sheet fix it? |
|---|---|---|---|---|---|
| A1 | What a specific capture took (wrong victim) | 22 | 12% | 20 / 2 | Yes, almost all |
| A2 | Summarising an exchange or trade ("trade queens" when it is rook for queen) | 23 | 12% | 4 / 19 | Mostly |
| B | Side and eval: evals read from the wrong side, wrong size words, "you" given the wrong side's moves | 28 | 15% | 13 / 15 | Mostly |
| C | Material: "a pawn up" when it is a point; net change read as the balance; mid-exchange counts | 13 | 7% | 3 / 10 | Mostly |
| D | Line structure: an alternative read as a continuation, two lines merged, state halfway through a line, played vs suggested | 20 | 11% | 9 / 11 | Partly |
| E | Geometry: what attacks, defends, pins or blocks what; development; files; legality | 39 | 21% | 12 / 27 | Partly |
| F | Game-review structure: which mistake was biggest, what the turning point means, which of two moves was worse | 13 | 7% | 13 / 0 | Yes, mostly |
| G | Sheet numbers misread (space, mobility, bishop pair, "no threat") | 8 | 4% | 3 / 5 | Yes |
| H | Unsupported "why" or strategy (a reason, plan or evaluation the sheet does not give) | 23 | 12% | 13 / 10 | Little |

Examples (quote, then the judge's correction):
- A1: "let White take your queen with 36. Qxb6" (it took a pawn); "Black took your rook with 7... Nxf2" (the f2 pawn; Nxh1 took the rook); "14. Bxh6 let Black take your queen with gxh6" (the bishop).
- A2: "you trade bishops" (Black's bishop took the c3 knight, the queen recaptured); "you've won two rooks for a pawn" (two rooks and a pawn for the queen); "to trade queens" (the line trades White's rook for Black's queen).
- B: "Black could have kept a small edge with 7... Qxd6" (+0.63 is White's edge); "only a slight edge" at +3.46; "you can play 19. Qb5" (the player is Black, Qb5 is White's move).
- C: "White is still a pawn up" (White has a knight against two pawns, up 1 point); "come out three points ahead" (+3 change from -1 is +2).
- D: "White could have taken your rook with 10... Nxe3" (that was Black's alternative, not a White line); "after 29. Ne2 and then 29. Be4" (two lines merged); "Yes, you kept the pressure with 33. f4+" (suggested, not played).
- E: "Nd5 puts pressure on a7"; "your queen is putting pressure on the bishop on d7" (no shared line); "Nd4 forks the king and rook" (it sets up the fork on c2); "9... f6 prepares to castle" (bishop and queen still in the way).
- F: "Your biggest mistake was 31. Rb3" (32. Ra4 dropped more); "13... c5 was the turning point" (not played; the turning point was 17... Bxc5); "14. Nxb5 was the worse choice" (reversed).
- G: "you have more space" (the pawn-space count is 5 to 0 against); "more mobility" (8 against 10).
- H: "7... h6 prepares for White's central push"; "the key is to keep your king active with 39. a6"; "White is winning" where only a material change is given.

## 4. Supporting evidence

| cut | adapter replies with a "wrong" claim | mean judge score |
|---|---|---|
| player is White (151 turns) | 43% | |
| player is Black (103 turns) | 54% | |
| game mode (126 turns) | 56% | 3.41 |
| position mode (128 turns) | 40% | 3.90 |

Where the 22 capture-victim moves appear in the context:
- **Only in the game's move list or a game sheet "better was" line: 20.** Neither says what a capture takes.
- **In engine lines with line facts ("20. gxf3: captures a rook"): 2.** These are real misreads.

How often the teacher's training replies (3,995) make each kind of claim, and whether the sheet states it:

| claim | share of teacher replies | in the sheet? |
|---|---|---|
| who is better in words ("slightly better", "winning") | 58% | only for the phase evals in a game; everywhere else a bare number from White's view |
| "attacks" | 15% | only inside hanging pieces, forks and threats |
| control, space or center | 14% | as pawn-space numbers only |
| trades and exchanges | 13% | no; only a net material change at the end of a line |
| fork, skewer, pin | 12% | pins now and at the end of a line; forks after each line move; no skewers |
| development | 8% | no |
| pressure on a square | 6% | no |
| a pawn up or down | 4% | no; material is a point total |

The teacher, a large model, works these out correctly from the board and writes them down. The student learns to make the same kinds of claims without being able to compute them. This is the main mechanism behind B, E and part of A2. There are only two fixes: put the fact in the sheet, or teach the teacher not to state it unless it is written.

Past evidence from this repo: in the first LoRA (v1 sheets), captures scored 17% with 50% false claims and legal moves 39% with 32% false claims. With "Captures now" in the v2 sheet, captures scored 97%. Lookup types scored about 100% in both runs. The model reads well and calculates badly.

## 5. Section-by-section audit of the sheet

The conversation contexts are built from four parts: the game block (game sheet, "You played", the move list), the position block ("In the game X was played here"), the position fact sheet, and engine checks from the `check_move` tool. For each part, what is ambiguous and what is missing:

### 5.1 Header and material
```
Material: White 18, Black 29 (Black is up 11)
White: Kg1, Rb1, Rf1, Nc1; pawns a2 c2 f2 g2 h2
```
- **"Black is up 11" has no unit.** The model turns small differences into pawns: "a pawn up" when it is a knight against two pawns (C). Fix: write "Black is up 11 points: a queen and a rook against a knight" from a piece-by-piece difference, and say "material is level" when it is.
- **The side to move is given, but not as "you".** Every reply speaks to "you", so the model must map you to White or Black on every claim (B). Fix: one line "You are Black (to move)." The game block already says "You played White."

### 5.2 Engine lines and line facts
```
Line 1: gxf3 (-9.48): 20. gxf3 Qg5+ 21. Kh1 Qf5 22. Kg2 Qg6+
   - 20. gxf3: captures a rook
   - After these moves: White wins 5 points of material
```
- **Evals are bare numbers from White's view** (B). 58% of teacher replies turn them into words, and the student often gets the side or the size wrong. Fix: put words for the player next to each eval: "(-9.48, Black is winning)".
- **"captures a rook" does not say whose rook or on which square,** and the line does not say who recaptured. Fix: "20. gxf3: White takes Black's rook on f3".
- **"After these moves: White wins 5 points" is a change, not a balance** (C). Fix: also write the balance at the end: "material after the line: White is down 6 points (was down 11)".
- **Exchanges are not summarised** (A2). Fix: a trade line, "Trades in this line: White's rook for Black's queen; White's pawn for Black's pawn".
- **About half of all lines (49% of eval contexts) stop in the middle of an exchange,** so the material count is flagged as unreliable. Fix: extend lines until captures stop, as `play_out` already does for threats. The line facts, not the shown moves, should decide where to stop.
- **Only forks are detected,** and only the immediate fork by the piece that just moved. Missing: a move that sets up a fork ("Nd4 threatens Nxc2+ forking the king and rook"), skewers, discovered attacks, and attacks on the queen. Fix: run the existing `fork_targets` and the threat search one move deeper, and add a skewer check next to the pin check.
- **Nothing says what each line changes besides material:** whether a passed pawn advances, whether queens come off, how the king's safety changes, piece activity. That is why "why is line 1 better" answers invent reasons (H). Fix, partly: an "End of line" note with the concepts that differ from the start (queens traded, new passed pawn, pin created, king left without its shield).

### 5.3 Threat, captures, tempting, hanging, pins
- **"Captures now: Rxb5 wins 1 point (20. Rxb5 axb5 21. gxf3)" is ambiguous.** The point is the net result of a 3-ply sequence, but it reads as if Rxb5 itself wins a pawn. Fix: "Rxb5 takes a pawn; after axb5 21. gxf3 White is up 1 point net".
- **Hanging pieces and pins describe the current position only,** with "Then hanging" and "Then pinned" at the end of a line. The model then applies them to the wrong moment (D: "the pinned g7 pawn" after the king moved; "taking your pinned f4 pawn" after Kg4). Fix: tag each with its moment ("now", "after line 1"). Facts for the middle of a line stay out of reach (see section 7).
- **"Threat check: Black has no direct threat" was contradicted by "the threat to your king"** (G). The king-safety line already names the enemy pieces aiming at the king zone ("enemy pieces aiming at it or the squares around it: Rf3"), but not which squares they hit. The model then calls that a threat, or misses it ("White has no pieces aiming at the squares around your king", when Bh6 hits g7 and f8). Fix: name the squares, "Bh6 (g7, f8)", and add "pressure, not a threat" when the threat search is empty.

### 5.4 Piece relations (missing entirely)
- **E is the biggest category (21%),** and it sits almost entirely outside the sheet:
  - what each piece attacks and defends
  - which pieces are undeveloped
  - which pieces stand between which
  - which squares a piece can reach
- The factual Q&A shows the same gap: attackers and defenders 44%, what a piece attacks 84%. Those are the only weak factual types left.
- Fix: a compact relations block:
  - for each non-pawn piece, the enemy pieces it attacks and the friendly pieces defending it, e.g. "Nd5 attacks Bc7, Qe7; defended by Qd1, e4"
  - "undeveloped: White Bc1, Nb1; Black Bf8, Qd8 blocks castling"
  - castling availability with what blocks it
- Cost: about 100 to 200 tokens.
- It will not cover every geometric claim: "the knight can reach f5 in two moves", lines that open after a pawn push.

### 5.5 Concepts (space, mobility, structure, files, king safety)
- **"Space: White 0, Black 6" and "Mobility: White 19, Black 43" are bare numbers** (G: "you have more space" when it is 5 to 0 against). Fix: "Black has more space (6 to 0)".
- **Pawn structure is listed by square,** and the model mixes up "doubled on the e-file" and "isolated e5 e6". It reads well, but it uses "half-open c-file" when no such line exists. The checker already catches unsupported file claims in teacher data.
- **Bishop pair:** already in words ("Bishop pair: White (the other side does not have both bishops)"). The one error here ("you've kept White's bishop pair" said to Black) is a real misread, not a sheet gap.

### 5.6 Game sheet (the weakest part)
```
White: inaccuracies 1, mistakes 1, blunders 1
   - 11. Ne2 (blunder): eval +0.06 -> -4.24; better was 11. Qxd6 (+0.11): 11. Qxd6 Ne5 12. Qxd8 Nxf3+
   - 16. Be2 (mistake): eval -1.04 -> -5.35; better was 16. Bxc4 (-1.04): 16. Bxc4 Rf6 17. Qe2 Qc7
Turning point: after 16. Be2 by White (-5.35), the winner stayed clearly better to the end
```
- **"Biggest mistake" cannot be read from the sheet** (F). The three costliest mistakes are picked by win% drop but listed in move order, and the win% drop is not shown. The eval jump the model sees (cp) can rank them differently, as in "31. Rb3" vs "32. Ra4". Also, the `MISTAKES_SHOWN` comment says "the costliest first", but the code sorts by ply. Fix: show "(drop 38 win% points, White's biggest)" and list them costliest first.
- **The "better was" lines have no line facts at all.** No victims, no trades, no material, no words. That is where A1 and A2 errors in game reviews come from. They are also 4 plies at depth 14, so they often stop mid-exchange. Fix: run `line_facts` on them.
- **An alternative is not labelled as an alternative** (D: "10... Nxe3" read as a White line). Fix: "Instead of 10... Re8, Black could play 10... Nxe3 (-0.6, about equal): 10... Nxe3 11. Qe2 Nxf1 12. Rxf1; Black takes White's rook on f1".
- **Evals in mistakes have no words or side** (B). Fix: "+0.06 (about equal) -> -4.24 (Black is winning)".
- **The turning point is misread as the move that "made the advantage"** (F), and the model has confused a suggested move with the turning point. Fix: "Turning point: from 16. Be2 on, Black was clearly better (+1.5 or more) to the end of the game".
- **Inaccuracies are counted but never listed.** Questions about "my other mistakes" have nothing to point to. Fix: list them in one compact line.
- **The moves list has no annotations** (A1, 20 errors). Fix: mark every capture with its victim: "16... Bxe4 (takes the pawn)", "20. gxf3 (takes the rook)". It costs about 80 to 150 tokens per game and removes the largest single game-review error source. Optionally mark checks given and the move numbers of the listed mistakes.

### 5.7 Position block and switches
- **"In the game 20. gxf3 was played here (eval -9.53 -> -9.61)" has no words** and doesn't say whose move it was in "you" terms. Fix: "You played 20. gxf3 here; it kept Black winning (-9.53 -> -9.61), the engine's top move".
- **Older positions shrink to one line under `view()`,** which is by design. The model sometimes uses an earlier board as the current one: "27... h4" after the h-pawn was taken. No change is needed beyond keeping CURRENT clearly marked.

### 5.8 Engine checks (`check_move`)
```
Move check: 10... Nc6 (+7.40, against +3.46 for line 1, Ne4): 15.7 win% points worse, worse than line 1, an inaccuracy
```
- **Same issues as the engine lines:** no words for the evals, victims without owner or square, a mid-exchange material count. With the same fixes as 5.2 it reads: "10... Nc6 (+7.40, White is winning; line 1 Ne4 keeps it to +3.46, White clearly better)".
- **"an inaccuracy" next to "+7.40 vs +3.46" confuses the model.** Both are bad for Black and the win% gap is small. A plain sentence helps: "both moves leave White clearly better; Nc6 is worse by 15.7 win% points".

## 6. Proposed changes, in priority order

Token costs are for a typical row (median today 1,267 tokens, max 3,577; `max_length` 4096).

| # | change | targets | errors it should remove | extra tokens |
|---|---|---|---|---|
| 1 | Eval words from the player's side everywhere (lines, mistakes, position block, checks) and "You are Black" | B | about 20 of 28 | 30 to 60 |
| 2 | Capture victims with owner and square in the move list, "better was" lines and line facts | A1 | about 20 of 22 | 80 to 150 |
| 3 | Line facts on the game sheet lines; lines run until captures stop; trade summary and end-of-line material balance | A2, C, D | about 25 of 36 | 60 to 150 |
| 4 | Mistakes costliest first with win% drop and "biggest", labelled alternatives, clear turning-point wording, inaccuracies listed | F, D | about 12 of 20 | 30 to 60 |
| 5 | Material balance in pieces, and space, mobility and bishop pair in words | C, G | about 12 of 21 | 20 to 40 |
| 6 | Relations block: attacks and defenders per piece, undeveloped pieces, castling blockers, attacked squares near each king | E, G | about 15 of 39 | 100 to 200 |
| 7 | Deeper tactical facts: fork and threat set-ups one move deeper, skewers, end-of-line changes (queens off, new passed pawn, shield lost) | E, H, D | about 8 to 10 | 40 to 100 |

Together that is about 400 to 750 tokens more per row, so `max_length` must go to 5120 or a few sections must get shorter. Mobility numbers and the full pawn-structure listing are the cheapest to cut. It also means rebuilding the sheets. For the trial, only the positions it uses (about 13K plus the 200 eval conversations) take under an hour on the Mac. All 100K puzzle and game positions take about 5.5 h each.

Process changes that go with the sheet changes:
- **Teacher rule:** "Do not state what a piece attacks, defends or blocks, what develops, or who is better, unless it is written." Stating only what is written is cheaper than computing everything, and it stops the student from learning to make claims it cannot compute. With items 1 and 6 in place, this is a mild restriction.
- **New teacher answers.** Old answers stay valid on the new sheet (it only adds facts), but they do not use the new facts. A student trained on old answers will keep converting numbers into words itself. Re-answering all 3,000 conversations with Sol at xhigh costs about $35.
- **New automatic checks** in `check_answers.py`, used both to filter teacher data and to score the student:
  - "X takes your <piece> with <move>": replay the move and check the victim
  - side words against the sign of the eval being cited
  - "a pawn up" against the material
  - "biggest mistake" against the ranking

  Together these cover A1, B, C and F, about 40% of today's errors, for free and on every run, not only through the paid judge.

## 7. What a better sheet will still not fix

Some of what a coach does is not a lookup, and these will stay weak whatever the sheet says:

1. **"Why" in quiet positions and endgames.** The engine gives an eval and a line, not a reason. Take "Why Kf3?" in a K+N vs K+2P ending: the real answer (the king gets to d5 before White's king wins the g-pawn) comes from reading the line, not from any fact. The sheet can show what changes along the line (section 5.2), but the step from facts to a reason is the model's. The types that depend on this score in the middle and cannot go much higher without it: why_best 3.5, compare_lines 3.6, tip 3.5.
2. **Plans and strategy.** "What should I aim for" needs a choice among facts and a little foresight. Plans score 4.3 already, because the teacher grounds them in line 1. Beyond line 1 (pawn breaks, piece rerouting, minority attacks), the sheet has nothing, and putting plan detectors in code is a research project.
3. **State halfway through a line.** "After 23... Ke7 your queen on b4 is hanging": what is attacked after ply 3 of a 6-ply line. Writing every ply's facts would double the sheet. The model has to track the board, and small models do that poorly. Expect D errors to drop by only about half.
4. **Stories across a whole game.** "What went wrong", "did I follow the plan", "same mistake again": these connect several moments, earlier advice and the game's arc. The fixes in 5.6 remove the factual slips, but the narrative is reasoning across 2,000 tokens. Game-review types (my_mistake 2.9, followed_plan 2.8, compare_moves 2.8) will stay below position types.
5. **Open-ended geometry.** A relations block covers direct attacks and defences. Claims like "the bishop will control the long diagonal after d4", "the knight can reach f5" or "the rook supports the passed pawn from behind" are endless. The teacher rule is the practical answer: do not make them.
6. **Engine horizon.** Depth 18 and lines of about 6 plies. Line-end evals are reliable, but the material at the end of the line is not the final result. Sheets can only say so (they already do with "may not be final").
7. **Picking what matters.** A longer sheet gives more to choose from and more to misattribute. With every fix in, a typical row grows by about 40%. Some errors today are a true fact in the wrong place (pins applied after the king moved). More facts help when each is tagged with its moment and side, and may hurt otherwise.
8. **Faithfulness falls with length.** A small student makes more false claims the longer it writes. That argues for keeping replies short (see the "To try before the full run" note in `CLAUDE.md`), whatever the sheet says.

## 8. Realistic estimate

Applying the "errors it should remove" column of section 6 to today's 189 errors:

| category | errors | expected removed | left |
|---|---|---|---|
| A1 victims | 22 | 90% | 2 |
| A2 trades | 23 | 70% | 7 |
| B side and eval | 28 | 75% | 7 |
| C material | 13 | 80% | 3 |
| D line structure | 20 | 40% | 12 |
| E geometry | 39 | 40% | 23 |
| F game review | 13 | 80% | 3 |
| G numbers | 8 | 90% | 1 |
| H unsupported why | 23 | 15% | 20 |
| total | 189 | about 60% | about 78 |

- Errors per reply would go from 0.74 to about 0.31. Today's errors are spread roughly at random across replies (50% of replies are error-free at 0.74 per reply). At that spread, about 25% of replies would have an error (range 20 to 33%), against 50% now. The mean judge score would be about 4.1 to 4.3, against 3.66 now and 4.88 for the teacher.
- The rest is mostly H, E and D: reasoning, open-ended geometry and line-state tracking. Those depend on the model and the data more than on the sheet. More teacher conversations (3K to 10K, especially game reviews), the stricter teacher rule and shorter replies are the levers there. A bigger LoRA probably helps less (see the r=16 vs r=64 discussion): base and adapter make "wrong" claims at almost the same rate (52% and 48%), which points to reading and reasoning limits in E4B, not to adapter capacity.
- Uncertainty: the labels are one reader's (mine), about 3% of judge errors are nitpicks, and adding 400 to 750 tokens could create new misreads. These numbers are an estimate to test, not a promise.

## 9. How to check it

- Make changes 1 to 5 first. They are cheap, mostly formatting, and aimed at about 45% of errors. Then rebuild the sheets and the trial set, re-answer with the teacher, train r=16 as before, and run `chat_test.py` and `judge.py` (about $7.50).
- Compare per category with the same labels, by sampling 50 judged errors. If A1, B, C and F drop as expected, add change 6 (relations) and 7 (deeper tactics) in a second round.
- Add the automatic checks from section 6 to `check_answers.py`, so the student's victim, side, material and ranking errors are counted on every run without the judge.
