# Checks the teacher's turns in answered conversations (teacher.py output) against their context.
# A conversation with any failing turn is dropped, not fixed.
#
#   python check_answers.py --input ../data/processed/conversations/train_conversations_answered.jsonl \
#                           --output ../data/processed/conversations/train_conversations_checked.jsonl
#
# Writes passing conversations to --output, failing ones with their problems to <output>_failed.jsonl,
# and the training rows of the passing ones to <output>_rows.jsonl: one row per assistant turn (tool calls
# included), {"prompt": what the model saw before it (conversations.view), "completion": [that turn], "tools"}.
# Checks per teacher turn, against what the student sees before it (context, earlier turns, engine checks):
#   moves    every piece move, capture or castling it names is written there
#   evals    every eval like +1.25 is written there
#   pieces   every "White knight on f3" matches the current board or is written there (skipped for
#            questions about the whole game or several positions)
#   concepts every "isolated pawn on d6", "outpost on e5", "open c-file", "hanging/pinned ... on f7" has a line
#            there with that concept and that square or file
#   self     no correcting earlier coach turns ("I undersold", "I was wrong"), which code wrote correctly
#   style    no markdown
#   victims  "Nxf2 takes your rook" / "took the rook with Nxf2": the context says what that capture took
#   sides    a sentence that gives one eval and says who is better names the side the eval favours
#   material "you are up a pawn" (now, not after a line) matches the current material
#   biggest  "your biggest mistake was 31. Rb3" names the move the game sheet marks as the biggest
# Replies are first made plain: straight quotes, no em or en dashes, ASCII minus.
# Plain pawn pushes ("g5") are not checked, since they look like squares.

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import chess

from conversations import view
from fact_sheet import TOOLS
from score_factual_qa import moves, pieces

EVAL_RE = re.compile(r"[+-]\d+\.\d\d")
MARKDOWN_RE = re.compile(r"\*\*|^#|^\s*[-*] ", re.MULTILINE)
FEN_RE = re.compile(r"^FEN: (.+)$", re.MULTILINE)
SELF_CORRECTION_RE = re.compile(r"\bI (?:undersold|oversold|was wrong|misspoke|got (?:that|it) wrong|should have said)\b|"
                                r"\bearlier I said\b|\bcorrection\b|\bto correct (?:myself|that)\b", re.IGNORECASE)

# Concept claims as (concept, square or file). The concept word and the target must share a line of the context.
PIECE = r"(?:pawn|knight|bishop|rook|queen)"
CONCEPT_RES = [
    re.compile(r"\b(passed|isolated|backward)\s+(?:[a-h]-)?pawns?\s+on\s+([a-h][1-8])\b", re.IGNORECASE),
    re.compile(r"\b(passed|isolated|backward|doubled)\s+([a-h])-pawns?\b", re.IGNORECASE),
    re.compile(r"\b(outpost)s?\s+on\s+([a-h][1-8])\b", re.IGNORECASE),
    re.compile(rf"\b(hanging|pinned)\s+(?:\w+\s+)?{PIECE}\s+on\s+([a-h][1-8])\b", re.IGNORECASE),
    re.compile(rf"\b(pinned)\s+([a-h][1-8])-{PIECE}\b", re.IGNORECASE),
    re.compile(rf"\b{PIECE}\s+on\s+([a-h][1-8])\s+(?:is|was)\s+(?:now\s+|still\s+)?(hanging|pinned)\b", re.IGNORECASE),
    re.compile(r"\b(open|half-open)\s+([a-h])-file\b", re.IGNORECASE),
]
# Captures in the context and what they took: "20. gxf3: White's pawn takes Black's rook on f3",
# "- Rxb5: White's rook takes Black's pawn on b5", "16... Bxe4 (takes pawn)"
CONTEXT_VICTIM_RES = [re.compile(r"((?:\d+\.+ )?\S+): \w+'s \w+ takes \w+'s (pawn|knight|bishop|rook|queen) on"),
                      re.compile(r"((?:\d+\.+ )?\S+) \(takes (pawn|knight|bishop|rook|queen)")]
SAN = r"(?:O-O-O|O-O|[KQRBN][a-h]?[1-8]?x?[a-h][1-8]|[a-h]x[a-h][1-8](?:=[QRBN])?)[+#]?"
OWNER = r"(?:(?:the|a|an|your|my|his|her|their|white's|black's|white|black|opponent's|extra|loose|undefended)\s+)*"
VICTIM = r"(pawn|knight|bishop|rook|queen)"
# Not "wins": "13... Bxd3 14. Bxd3 wins the queen" is about the whole line, not what 14. Bxd3 took
TAKES = r"(?:takes|took|captures|captured|grabs|grabbed|picks up|picked up|removes|eats|snaps off|snatches)"
# Between the move and "takes" only words that keep the move as the subject ("Nxf2, which takes"), so
# "Qxb8+ before Black takes your queen" is not read as Qxb8+ taking the queen
LINK = r"(?:,?\s+(?:which|that|also|simply|just|then|immediately|actually|now))*"
REPLY_VICTIM_RES = [re.compile(rf"((?:\d+\.+\s*)?{SAN}){LINK}\s+{TAKES}\s+{OWNER}{VICTIM}\b", re.IGNORECASE),
                    re.compile(rf"\b{TAKES}\s+{OWNER}{VICTIM}s?(?:\s+on\s+[a-h][1-8])?\s+with\s+(?:\d+\.+\s*)?({SAN})", re.IGNORECASE)]
SIDE_RE = re.compile(r"\b(white|black|you)\b(?:'re|(?:\s+(?:could|would|can|will|should|might))?\s+"
                     r"(?:have\s+)?(?:is|are|was|were|be|been|stays?|stayed|remains?|keeps?|kept|has|have|had|holds?|held))\s+"
                     r"(?:still\s+|now\s+|clearly\s+|slightly\s+|much\s+|a little\s+|only\s+)*"
                     r"(better|winning|ahead|on top|(?:a small |a slight |a clear |the |an )?(?:edge|advantage))\b", re.IGNORECASE)
MATERIAL_RE = re.compile(r"\b(white|black|you)\b(?:'re|\s+(?:is|are))\s+(?:still\s+|now\s+|already\s+)?(up|ahead|down|behind)\s+"
                         r"(?:by\s+)?(a|an|one|two|three|four|five|six|seven|eight|nine|\d+)\s+(pawns?|pieces?|knights?|bishops?|rooks?|queens?|exchange|points?)",
                         re.IGNORECASE)
NOT_NOW_RE = re.compile(r"\b(after|would|will|could|if|then|line|end|once|when|until|ends? up|come out)\b", re.IGNORECASE)
COUNT_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9}
CLAIM_POINTS = {"pawn": 1, "piece": 3, "knight": 3, "bishop": 3, "rook": 5, "queen": 9, "exchange": 2, "point": 1}
BIGGEST_RE = re.compile(r"\b(?:biggest|worst|costliest)\s+(?:mistake|blunder|error|move)\b", re.IGNORECASE)
CONTEXT_BIGGEST_RE = re.compile(r"(\d+\.+ \S+) \((?:mistake|blunder), (?:White|Black)'s biggest")

# Teachers mix curly and straight quotes and use dashes; the student should learn one plain style
PLAIN = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2212": "-"})
GAME_TURNS = {"what_went_wrong", "my_mistake", "turning_point_why", "focus", "tip", "off_topic",
              "same_mistake", "what_changed", "followed_plan", "compare_moves"}


def plain(text):
    return re.sub(r"\s*\u2014\s*", ", ", text).translate(PLAIN)


def concept_claims(answer):
    claims = set()
    for regex in CONCEPT_RES:
        for a, b in regex.findall(answer):
            # One pattern puts the square first
            concept, target = (b, a) if re.fullmatch(r"[a-h][1-8]", a) else (a, b)
            claims.add((concept.lower(), target.lower()))
    return claims


def concept_supported(concept, target, known):
    if concept in ("open", "half-open"):
        # "Files: open: c, f; half-open for White: d" and "rook on f1 (open f-file)"
        opened = {f for group in re.findall(r"(?<!half-)open: ([a-h](?:, [a-h])*)", known) for f in group.split(", ")}
        opened |= set(re.findall(r"(?<!half-)open ([a-h])-file", known))
        half = {f for group in re.findall(r"half-open for \w+: ([a-h](?:, [a-h])*)", known) for f in group.split(", ")}
        half |= set(re.findall(r"half-open ([a-h])-file", known))
        return target in (opened if concept == "open" else half)
    for line in known.lower().splitlines():
        if concept in line and (target in line if len(target) == 2 else re.search(rf"\b{target}([1-8]|-file)", line)):
            return True
    return False


def bare(move):
    # "20. gxf3+" -> "gxf3"
    return re.sub(r"^\d+\.+\s*|[+#]+$", "", move.strip())


def label(move):
    # "33...Qxb8+" -> "33... Qxb8"
    match = re.match(r"(\d+)(\.+)\s*(\S+)", move.strip())
    return f"{match.group(1)}{'...' if len(match.group(2)) > 1 else '.'} {bare(match.group(3))}" if match else bare(move)


def victim_problems(answer, known):
    victims, labelled = {}, {}
    for regex in CONTEXT_VICTIM_RES:
        for move, victim in regex.findall(known):
            victims.setdefault(bare(move), set()).add(victim)
            if re.match(r"\d", move):
                labelled.setdefault(label(move), set()).add(victim)
    problems = []
    for regex in REPLY_VICTIM_RES:
        for groups in regex.findall(answer):
            move, victim = (groups[0], groups[1]) if regex is REPLY_VICTIM_RES[0] else (groups[1], groups[0])
            # The same SAN can be two different moves ("33. Qxb8+" and "33... Qxb8"): with a move number, check only
            # against that numbered move; without one, only a SAN that takes the same kind of piece everywhere
            if re.match(r"\d", move):
                taken = labelled.get(label(move))
            else:
                taken = victims.get(bare(move))
                taken = taken if taken and len(taken) == 1 else None
            if taken and victim.lower() not in taken:
                problems.append(f"says {bare(move)} takes a {victim.lower()}, it takes a {' or a '.join(sorted(taken))}")
    return problems


def sentences(text):
    # Not after a move number ("31. Rb3", "31... Rb3"), which is not the end of a sentence
    return re.split(r"(?<=[^\d.][.!?])\s+", text)


def side_problems(answer, player):
    problems = []
    for sentence in sentences(answer):
        evals = EVAL_RE.findall(sentence)
        claims = SIDE_RE.findall(sentence)
        if len(evals) != 1 or len(claims) != 1 or abs(float(evals[0])) < 0.5:
            continue
        side = claims[0][0].lower()
        side = player.lower() if side == "you" else side
        favoured = "white" if float(evals[0]) > 0 else "black"
        if side != favoured:
            problems.append(f"says {side} is better at {evals[0]}")
    return problems


def material_problems(answer, board):
    problems = []
    for sentence in sentences(answer):
        if NOT_NOW_RE.search(sentence):
            continue  # about the position after a line, not now
        for who, direction, count, unit in MATERIAL_RE.findall(sentence):
            color = board.turn if who.lower() == "you" else who.lower() == "white"
            edge = sum((1 if c == color else -1) * {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}[p.piece_type]
                       for p in board.piece_map().values() for c in [p.color])
            claim = COUNT_WORDS.get(count.lower(), int(count) if count.isdigit() else 1) * CLAIM_POINTS[unit.lower().rstrip("s")]
            claim = claim if direction.lower() in ("up", "ahead") else -claim
            if claim != edge:
                problems.append(f"says {who.lower()} {direction.lower()} {count} {unit.lower()}, material edge is {edge:+d}")
    return problems


def biggest_problems(answer, known):
    biggest = {bare(m) for m in CONTEXT_BIGGEST_RE.findall(known)}
    problems = []
    if not biggest:
        return problems
    for sentence in sentences(answer):
        named = moves(sentence)
        if BIGGEST_RE.search(sentence) and len(named) == 1 and not named & biggest:
            problems.append(f"calls {next(iter(named))} the biggest mistake, the sheet says {' or '.join(sorted(biggest))}")
    return problems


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
    problems += [f"says {concept} {target}, not in the context" for concept, target in sorted(concept_claims(answer))
                 if not concept_supported(concept, target, known)]
    problems += victim_problems(answer, known)
    problems += side_problems(answer, chess.COLOR_NAMES[board.turn])
    if name not in GAME_TURNS:
        problems += material_problems(answer, board)  # game-wide answers talk about other moments of the game
    problems += biggest_problems(answer, known)
    if SELF_CORRECTION_RE.search(answer):
        problems.append("corrects an earlier coach turn")
    if MARKDOWN_RE.search(answer):
        problems.append("markdown")
    return problems


def context(seen):
    # What a turn may draw on: all text it was shown, and the current board (the last position the player sent)
    known = "\n".join(m["content"] for m in seen)
    board = chess.Board(FEN_RE.findall("\n".join(m["content"] for m in seen if m["role"] == "user"))[-1])
    return known, board


def check(row):
    # Returns {turn type: [problems]} for the teacher turns that fail
    failed = {}
    for turn in row["teacher_turns"]:
        known, board = context(view(row["messages"][:turn["index"]]))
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
        for message in row["messages"]:
            if message["role"] == "assistant" and message.get("content"):
                message["content"] = plain(message["content"])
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
