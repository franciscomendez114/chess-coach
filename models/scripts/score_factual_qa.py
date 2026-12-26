# Scores model answers to the factual board questions from factual_qa.py.
#
# Input: JSONL where each row is a factual_qa.py row plus "response", the model's answer.
#   python score_factual_qa.py --input ../data/results/gemma31b_v3_factual.jsonl     # run_eval.py output
#   python score_factual_qa.py --input ... --show-wrong    # also print every wrong answer
#
# Two checks per answer:
#   correct   the headline matches the expected answer (yes or no, the pieces named, the moves listed)
#   claims    every "White knight on f3" in the answer matches the board, and every piece move or
#             capture it names is legal now or appears in the sheet's engine lines
# Matching text is a heuristic: it is exact on our own answer style and rougher on chatty answers.

import argparse
import json
import re
from collections import defaultdict

import chess

# "White knight on f3", "black pawns on e5", "White Bishop is on c5".
# Not after "no "/"not a ", since "there is no White rook on h2" claims the opposite.
PIECE_RE = re.compile(r"(?<!no )(?<!not a )\b(white|black)\s+(king|queen|rook|bishop|knight|pawn)s?\s+(?:is\s+)?(?:on|at)\s+([a-h][1-8])\b",
                      re.IGNORECASE)

# Moves that cannot be confused with a plain square: castling, piece moves, pawn captures
SAN_RE = re.compile(r"(?<![\w-])(O-O-O|O-O|[KQRBN][a-h]?[1-8]?x?[a-h][1-8]|[a-h]x[a-h][1-8](?:=[QRBN])?)(?![\w-])")

# Plain pawn pushes ("e4") look like squares, so only count them when they are not
# part of "on e4", "to e4", "the e4 square" and so on. Only used for legal-move answers.
PUSH_RE = re.compile(r"(?<![\w-])(?<!on )(?<!at )(?<!to )(?<!the )(?<!from )([a-h][1-8](?:=[QRBN])?)(?![\w-])(?! square)")

# Answers that dodge the question instead of answering it ("the analysis does not contain ...")
REFUSAL_RE = re.compile(r"does not (?:contain|provide|include|mention)|not (?:provided|mentioned|stated)|no information",
                        re.IGNORECASE)

# Words that make the first sentence of an answer a "no"
NEGATIVE_RE = re.compile(r"\b(no|not|none|nothing|cannot|can't|isn't|doesn't|don't|empty)\b")


def clean(text):
    # Drop markdown so "**White Bishop**" reads as "White Bishop"
    text = re.sub(r"[*`$]|\\text\{|\}", "", text)
    return re.sub(r"^#+\s*", "", text, flags=re.MULTILINE).strip()


def first_sentence(text):
    return re.split(r"(?<=[.!?])\s|\n", clean(text), maxsplit=1)[0].lower()


def says_yes(text):
    sentence = first_sentence(text)
    if sentence.startswith("yes"):
        return True
    return not NEGATIVE_RE.search(sentence)


def pieces(text):
    return {(c.lower(), p.lower(), sq) for c, p, sq in PIECE_RE.findall(clean(text))}


def moves(text, with_pushes=False):
    text = clean(text)
    found = set(SAN_RE.findall(text))
    if with_pushes:
        found |= set(PUSH_RE.findall(text))
    return found


def headline_ok(kind, question, expected, response):
    # The core of the answer, judged per question type. A dodge is never correct,
    # even when it happens to match an empty answer such as "no legal moves".
    if REFUSAL_RE.search(first_sentence(response)):
        return False

    if kind == "material":
        leader = re.search(r"(White|Black) is up (\d+)", expected)  # v2 "so Black is up 2", v3 ": Black is up 2 points"
        if not leader:
            return "equal" in response.lower() or "level" in response.lower()  # v3 says "material is level"
        color, diff = leader.groups()
        return bool(re.search(rf"\b{color}\b[^.]*\bup\s+(?:by\s+)?{diff}\b", clean(response), re.IGNORECASE))

    if kind in ("legal_moves", "captures"):
        # The list must be exactly right: nothing missing, nothing extra
        return moves(expected, with_pushes=True) == moves(response, with_pushes=True)

    # "What attacks and defends X?" has no yes or no; every other type does
    if not question.startswith("What attacks") and says_yes(expected) != says_yes(response):
        return False

    if kind == "piece_on_square" and says_yes(expected):
        color, piece, _ = next(iter(pieces(expected)))
        return f"{color} {piece}" in first_sentence(response)

    if kind in ("piece_attacks", "attackers_defenders", "hanging", "pins"):
        # Every piece in the expected answer must be named, except the one the question is about.
        # Parentheses hold extra detail ("attacked by the cheaper ..."), which is not required.
        required = pieces(re.sub(r"\([^)]*\)", "", expected)) - pieces(question)
        return required <= pieces(response)

    if kind == "mate_in_one":
        return moves(expected) <= moves(response)

    return True  # is_there, check, castling: the yes or no is the whole answer


def false_claims(board, sheet_text, response):
    problems = []
    for color, name, square in sorted(pieces(response)):
        piece = board.piece_at(chess.parse_square(square))
        actual = "empty" if piece is None else f"{chess.COLOR_NAMES[piece.color]} {chess.piece_name(piece.piece_type)}"
        if actual != f"{color} {name}":
            problems.append(f"says {color} {name} on {square}, board has {actual}")

    # Moves from the engine lines are fine even if they are not legal right now, and so is
    # piece-list notation copied from the sheet ("Kh8, Qg5" in "Black: Kh8, Qg5, ...")
    quoted = "\n".join(line for line in sheet_text.splitlines()
                       if line.startswith(("Line ", "Threat", "White: ", "Black: ", "Captures now", "Tempting")))
    allowed = moves(quoted)
    for san in sorted(moves(response) - allowed):
        try:
            board.parse_san(san)
        except ValueError:
            problems.append(f"names move {san}, which is not legal and not in the engine lines")
    return problems


def main():
    parser = argparse.ArgumentParser(description="Score model answers to factual board questions")
    parser.add_argument("--input", required=True, help="JSONL of factual_qa rows with a 'response' field")
    parser.add_argument("--show-wrong", action="store_true", help="print every answer that fails a check")
    args = parser.parse_args()

    totals = defaultdict(lambda: {"n": 0, "correct": 0, "false_claims": 0, "clean": 0})
    with open(args.input) as f:
        rows = [json.loads(line) for line in f]

    for row in rows:
        sheet_text, question = row["messages"][1]["content"].rsplit("\n\nQuestion: ", 1)
        expected, response = row["messages"][2]["content"], row["response"]
        board = chess.Board(row["fen"])

        correct = headline_ok(row["type"], question, expected, response)
        problems = false_claims(board, sheet_text, response)

        for key in (row["type"], "ALL"):
            totals[key]["n"] += 1
            totals[key]["correct"] += correct
            totals[key]["false_claims"] += bool(problems)
            totals[key]["clean"] += correct and not problems

        if args.show_wrong and (not correct or problems):
            print(f"--- {row['type']} | {row['fen']}")
            print(f"Q:        {question}")
            print(f"Expected: {expected}")
            print(f"Response: {clean(response)[:400]}")
            print(f"Correct:  {correct}" + "".join(f"\n  - {p}" for p in problems))

    # clean = correct headline and no false claims, the number that matters for a coach
    print(f"\n{'type':<22}{'n':>6}{'correct':>10}{'false claims':>15}{'clean':>8}")
    for kind in sorted(k for k in totals if k != "ALL") + ["ALL"]:
        t = totals[kind]
        print(f"{kind:<22}{t['n']:>6}{t['correct'] / t['n']:>10.0%}{t['false_claims'] / t['n']:>15.0%}{t['clean'] / t['n']:>8.0%}")


if __name__ == "__main__":
    main()
