# Factual Q&A: simple board questions answered by code, so every answer is exactly right.
# Reads fact sheets written by fact_sheet.py and writes chat-format training rows.
# The user turn is the fact sheet plus a question, the assistant turn is the answer.
#
#   python factual_qa.py --input ../data/processed/puzzles/eval_sheets.jsonl --output ../data/processed/puzzles/eval_factual_qa.jsonl
#
# Each output row:
#   {"type": "piece_on_square", "fen": "...", "tools": the check_move declaration, "messages": [system, user, assistant]}
# The tool is declared even though these answers never call it, because the app always declares it.

import argparse
import json
import random

import chess

from fact_sheet import TOOLS, color_name, describe, material_text

SYSTEM_PROMPT = "You are a chess coach. Use only the analysis provided."
QUESTIONS_PER_POSITION = 3  # different question types per position
SEED = 0


def join_and(items):
    # ["a", "b", "c"] -> "a, b and c"
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


def whose(color, board, rng):
    # The person asking is the side to move, so a question can say "my" or name the color
    if rng.random() < 0.5:
        return f"{color_name(color)}'s"
    return "my" if color == board.turn else "my opponent's"


def piece_on_square(board, sheet, rng):
    # Mostly occupied squares, sometimes empty ones, so "it is empty" is a normal answer too
    pieces = board.piece_map()
    if rng.random() < 0.7:
        square = rng.choice(list(pieces))
    else:
        square = rng.choice([sq for sq in chess.SQUARES if sq not in pieces])
    name = chess.square_name(square)

    question = rng.choice([f"What is on {name}?", f"Which piece is on {name}?", f"Is anything on {name}?"])
    if square in pieces:
        return question, f"There is a {describe(board, square)}."
    return question, f"The {name} square is empty."


def is_there(board, sheet, rng):
    # Half the time the premise is true, half the time it is false, so the model learns to check the board
    pieces = board.piece_map()
    if rng.random() < 0.5:
        square = rng.choice(list(pieces))
        piece = pieces[square]
    else:
        square = rng.choice(chess.SQUARES)
        while True:
            piece = chess.Piece(rng.choice(chess.PIECE_TYPES), rng.choice(chess.COLORS))
            pawn_on_back_rank = piece.piece_type == chess.PAWN and chess.square_rank(square) in (0, 7)
            if piece != board.piece_at(square) and not pawn_on_back_rank:
                break

    claimed = f"{color_name(piece.color)} {chess.piece_name(piece.piece_type)}"
    name = chess.square_name(square)
    question = rng.choice([f"Is there a {claimed} on {name}?", f"Is the {claimed} on {name}?"])

    actual = board.piece_at(square)
    if actual == piece:
        return question, f"Yes, there is a {claimed} on {name}."
    if actual is None:
        return question, f"No, {name} is empty."
    return question, f"No, the piece on {name} is a {color_name(actual.color)} {chess.piece_name(actual.piece_type)}."


def piece_attacks(board, sheet, rng):
    square = rng.choice(list(board.piece_map()))
    enemy = not board.color_at(square)
    me = describe(board, square)
    targets = [f"the {describe(board, t)}" for t in board.attacks(square) if board.color_at(t) == enemy]

    question = rng.choice([f"Which {color_name(enemy)} pieces does the {me} attack?",
                           f"What is the {me} attacking?"])
    if not targets:
        return question, f"The {me} does not attack any {color_name(enemy)} pieces."
    return question, f"The {me} attacks {join_and(targets)}."


def attackers_defenders(board, sheet, rng):
    candidates = [sq for sq, p in board.piece_map().items() if p.piece_type != chess.KING]
    if not candidates:
        return None
    square = rng.choice(candidates)
    color = board.color_at(square)
    me = describe(board, square)
    attackers = [f"the {describe(board, sq)}" for sq in board.attackers(not color, square)]
    defenders = [f"the {describe(board, sq)}" for sq in board.attackers(color, square)]

    attacked = f"It is attacked by {join_and(attackers)}." if attackers else "Nothing attacks it."
    defended = f"It is defended by {join_and(defenders)}." if defenders else "Nothing defends it."

    kind = rng.choice(["defended", "attacked", "both"])
    if kind == "defended":
        return f"Is the {me} defended?", f"{'Yes' if defenders else 'No'}. {defended} {attacked}"
    if kind == "attacked":
        return f"Is the {me} attacked?", f"{'Yes' if attackers else 'No'}. {attacked} {defended}"
    return f"What attacks and defends the {me}?", f"{attacked} {defended}"


def hanging(board, sheet, rng):
    # Uses the sheet's own list, so the answer always matches what the model reads
    color = rng.choice(chess.COLORS)
    items = sheet["hanging"].get(color_name(color), [])
    listed = " ".join(f"The {item}." for item in items)
    none = f"none of {color_name(color)}'s pieces are hanging."

    # A yes/no question gets "Yes." or "No," in front; a "which" question does not
    if rng.random() < 0.5:
        question = f"Are any of {whose(color, board, rng)} pieces hanging?"
        return question, f"Yes. {listed}" if items else f"No, {none}"
    question = f"Which of {whose(color, board, rng)} pieces are hanging?"
    return question, listed if items else "N" + none[1:]


def check(board, sheet, rng):
    color = rng.choice(chess.COLORS)
    if color == board.turn and rng.random() < 0.5:
        question = "Am I in check?"
    elif color != board.turn and rng.random() < 0.5:
        question = "Is my opponent in check?"
    else:
        question = f"Is {color_name(color)} in check?"

    # Only the side to move can be in check in a legal position
    if color == board.turn and board.is_check():
        checkers = [f"the {describe(board, sq)}" for sq in board.checkers()]
        king = describe(board, board.king(color))
        return question, f"Yes, the {king} is in check from {join_and(checkers)}."
    return question, f"No, {color_name(color)} is not in check."


def captures(board, sheet, rng):
    # Uses the sheet's "Captures now" list, so the answer can also say what each capture does to material
    items = []
    for item in (m for m in sheet["forcing"] if m["capture"]):
        move = board.parse_san(item["move"])
        if board.is_en_passant(move):
            # The captured pawn is beside the capturing pawn, not on the destination square
            taken = chess.square(chess.square_file(move.to_square), chess.square_rank(move.from_square))
            target = f"the {describe(board, taken)} en passant"
        else:
            target = f"the {describe(board, move.to_square)}"
        items.append(f"{item['move']} takes {target} and {material_text(item['material'])}")

    side = color_name(board.turn)
    question = rng.choice(["What captures can I make?", f"What captures does {side} have?", "Can I capture anything?"])
    if not items:
        return question, f"{side} has no captures."
    return question, f"{side} has {len(items)} capture{'s' if len(items) > 1 else ''}: " + "; ".join(items) + "."


def mate_in_one(board, sheet, rng):
    # board.san() adds "#" to a move that gives checkmate
    mates = [san for san in (board.san(m) for m in board.legal_moves) if san.endswith("#")]
    side = color_name(board.turn)
    question = rng.choice(["Is there a mate in one?", "Can I checkmate in one move?", f"Does {side} have a mate in one?"])
    if not mates:
        return question, f"No, {side} has no mate in one."
    return question, f"Yes, {join_and(mates)} {'is' if len(mates) == 1 else 'are'} checkmate."


def material(board, sheet, rng):
    # Uses the sheet's own count (pawn 1, knight 3, bishop 3, rook 5, queen 9)
    white, black = sheet["material"]["white"], sheet["material"]["black"]
    question = rng.choice(["Who is ahead in material?", "What is the material count?", "Am I up or down material?"])

    # The sheet's own summary after "White 18, Black 29: ", which names the extra pieces
    summary = sheet["material"]["text"].split(": ", 1)[1]
    return question, f"White has {white} points of material and Black has {black}: {summary}."


def pins(board, sheet, rng):
    # Uses the sheet's own list (absolute pins to the king only)
    color = rng.choice(chess.COLORS)
    items = [p for p in sheet["pins"] if p.startswith(color_name(color))]
    question = f"Are any of {whose(color, board, rng)} pieces pinned?"
    if not items:
        return question, f"No, none of {color_name(color)}'s pieces are pinned."
    return question, "Yes. " + " ".join(f"The {item}." for item in items)


def castling(board, sheet, rng):
    color = rng.choice(chess.COLORS)
    side = color_name(color)
    question = "Can I still castle?" if color == board.turn and rng.random() < 0.5 else f"Can {side} still castle?"

    kingside = board.has_kingside_castling_rights(color)
    queenside = board.has_queenside_castling_rights(color)
    if kingside and queenside:
        answer = f"{side} still has the right to castle on both sides."
    elif kingside or queenside:
        answer = f"{side} can still castle {'kingside' if kingside else 'queenside'} only."
    else:
        return question, f"No, {side} has lost the right to castle."

    # Having the right is not the same as being able to castle this move
    if color == board.turn:
        now = [board.san(m) for m in board.legal_moves if board.is_castling(m)]
        answer += f" Right now {join_and(now)} is legal." if now else " Castling is not legal this move."
    return question, answer


QUESTION_TYPES = {
    "piece_on_square": piece_on_square,
    "is_there": is_there,
    "piece_attacks": piece_attacks,
    "attackers_defenders": attackers_defenders,
    "hanging": hanging,
    "check": check,
    "captures": captures,
    "mate_in_one": mate_in_one,
    "material": material,
    "pins": pins,
    "castling": castling,
}


def make_rows(sheet, rng):
    board = chess.Board(sheet["fen"])
    rows = []
    for name in rng.sample(list(QUESTION_TYPES), QUESTIONS_PER_POSITION):
        qa = QUESTION_TYPES[name](board, sheet, rng)
        if qa is None:
            continue
        question, answer = qa
        rows.append({"type": name, "fen": sheet["fen"], "tools": json.dumps(TOOLS), "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"{sheet['text']}\n\nQuestion: {question}"},
            {"role": "assistant", "content": answer},
        ]})
    return rows


def main():
    parser = argparse.ArgumentParser(description="Write factual board Q&A rows from fact sheets")
    parser.add_argument("--input", required=True, help="fact sheets JSONL from fact_sheet.py")
    parser.add_argument("--output", required=True, help="output JSONL of chat rows")
    args = parser.parse_args()

    rng = random.Random(SEED)
    written = skipped = 0
    with open(args.input) as f, open(args.output, "w") as out:
        for line in f:
            sheet = json.loads(line)
            # Positions the engine failed on, or where the game is already over, have nothing to ask about
            if "error" in sheet or sheet["game_over"]:
                skipped += 1
                continue
            for row in make_rows(sheet, rng):
                out.write(json.dumps(row) + "\n")
                written += 1
    print(f"{written} rows written, {skipped} positions skipped")


if __name__ == "__main__":
    main()
