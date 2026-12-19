# Checks the teacher's turns in answered conversations (teacher.py output) against their context.
# A conversation with any failing turn is dropped, not fixed.
#
#   python check_answers.py --input ../data/processed/conversations/bakeoff_answered.jsonl \
#                           --output ../data/processed/conversations/bakeoff_checked.jsonl
#
# Writes passing conversations to --output, failing ones with their problems to <output>_failed.jsonl,
# and the training rows of the passing ones to <output>_rows.jsonl: one row per assistant turn (tool calls
# included), {"prompt": what the model saw before it (conversations.view), "completion": [that turn], "tools"}.
# Checks per teacher turn, against what the student sees before it (context, earlier turns, engine checks):
#   moves    every piece move, capture or castling it names is written there
#   evals    every eval like +1.25 is written there
#   pieces   every "White knight on f3" matches the current board or is written there (skipped for
#            questions about the whole game or several positions)
#   style    no markdown
# Plain pawn pushes ("g5") are not checked, since they look like squares.

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import chess

from conversations import TOOLS, view
from score_factual_qa import moves, pieces

EVAL_RE = re.compile(r"[+-]\d+\.\d\d")
MARKDOWN_RE = re.compile(r"\*\*|^#|^\s*[-*] ", re.MULTILINE)
FEN_RE = re.compile(r"^FEN: (.+)$", re.MULTILINE)
GAME_TURNS = {"what_went_wrong", "my_mistake", "turning_point_why", "focus", "tip", "off_topic",
              "same_mistake", "what_changed", "followed_plan", "compare_moves"}


def turn_problems(answer, known, board, name):
    problems = [f"names move {m}, not in the context" for m in sorted(moves(answer) - moves(known))]
    problems += [f"gives eval {e}, not in the context" for e in sorted(set(EVAL_RE.findall(answer)) - set(EVAL_RE.findall(known)))]
    if name not in GAME_TURNS:
        for color, piece, square in sorted(pieces(answer)):
            actual = board.piece_at(chess.parse_square(square))
            if f"{color} {piece} on {square}" in known.lower():
                continue  # for example "Then hanging: White bishop on b5" in an engine check
            if actual is None or (chess.COLOR_NAMES[actual.color], chess.piece_name(actual.piece_type)) != (color, piece):
                problems.append(f"says {color} {piece} on {square}, board has {actual.symbol() if actual else 'nothing'}")
    if MARKDOWN_RE.search(answer):
        problems.append("markdown")
    return problems


def check(row):
    # Returns {turn type: [problems]} for the teacher turns that fail
    failed = {}
    for turn in row["teacher_turns"]:
        seen = view(row["messages"][:turn["index"]])
        known = "\n".join(m["content"] for m in seen)
        # The current board is the last position the player sent
        board = chess.Board(FEN_RE.findall("\n".join(m["content"] for m in seen if m["role"] == "user"))[-1])
        problems = turn_problems(row["messages"][turn["index"]]["content"], known, board, turn["type"])
        if problems:
            failed[turn["type"]] = problems
    return failed


def training_rows(row):
    # One row per assistant turn, so each answer is learned with exactly the context it was written for
    return [{"id": row["id"], "prompt": view(row["messages"][:i]), "completion": [message], "tools": json.dumps(TOOLS)}
            for i, message in enumerate(row["messages"]) if message["role"] == "assistant"]


def main():
    parser = argparse.ArgumentParser(description="Check teacher answers and drop conversations that fail")
    parser.add_argument("--input", required=True, help="teacher.py output")
    parser.add_argument("--output", required=True, help="conversations that pass")
    parser.add_argument("--show-failures", action="store_true", help="print every failing turn")
    args = parser.parse_args()

    with open(args.input) as f:
        rows = [json.loads(line) for line in f]

    totals = defaultdict(lambda: {"n": 0, "failed": 0})
    reasons = Counter()
    passed, failed_rows = [], []
    for row in rows:
        failed = check(row)
        for turn in row["teacher_turns"]:
            totals[turn["type"]]["n"] += 1
            totals[turn["type"]]["failed"] += turn["type"] in failed
        for problems in failed.values():
            reasons.update(p.split(",")[0].split(" on ")[0] for p in problems)
        if failed:
            failed_rows.append({**row, "problems": failed})
            if args.show_failures:
                print(f"--- {row['id']} {row['turns']}: {failed}")
        else:
            passed.append(row)

    output = Path(args.output)
    rows_out = [r for row in passed for r in training_rows(row)]
    for path, items in ((output, passed), (output.with_name(output.stem + "_failed.jsonl"), failed_rows),
                        (output.with_name(output.stem + "_rows.jsonl"), rows_out)):
        with open(path, "w") as f:
            f.writelines(json.dumps(item) + "\n" for item in items)

    print(f"\n{'turn type':<20}{'n':>5}{'dropped':>10}")
    for name, t in sorted(totals.items()):
        print(f"{name:<20}{t['n']:>5}{t['failed'] / t['n']:>10.0%}")
    print(f"\nKept {len(passed)} of {len(rows)} conversations ({len(rows_out)} training rows). "
          f"Problems: {dict(reasons.most_common(8))}")


if __name__ == "__main__":
    main()
