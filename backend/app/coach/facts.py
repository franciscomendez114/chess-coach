"""Verifiable statements about moves and positions, computed from the board.

TEMPORARY: only mock.py uses this, to write answers until the actual coaching model is set
up. Remove it together with mock.py once the model replaces the mock.
"""

import chess

from app.schemas.coach import Score

VALUE = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 100,
}
CENTER = {chess.D4, chess.E4, chess.D5, chess.E5}
HOME_MINORS = {
    chess.WHITE: {chess.B1, chess.G1, chess.C1, chess.F1},
    chess.BLACK: {chess.B8, chess.G8, chess.C8, chess.F8},
}


def color_name(color: chess.Color) -> str:
    return "White" if color else "Black"


def joined(items: list[str]) -> str:
    if len(items) < 2:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def piece_at(board: chess.Board, square: chess.Square) -> str:
    piece = board.piece_at(square)
    assert piece
    return f"{chess.piece_name(piece.piece_type)} on {chess.square_name(square)}"


def the_pieces(board: chess.Board, squares: list[chess.Square]) -> str:
    return joined([f"the {piece_at(board, s)}" for s in squares])


def relative_rank(square: chess.Square, color: chess.Color) -> int:
    rank = chess.square_rank(square)
    return rank if color else 7 - rank


def material(board: chess.Board, color: chess.Color) -> int:
    """Material balance in points for color."""
    total = 0
    for piece in board.piece_map().values():
        if piece.piece_type != chess.KING:
            total += VALUE[piece.piece_type] * (1 if piece.color == color else -1)
    return total


def exchange_gain(board: chess.Board, square: chess.Square) -> int:
    """Points the side to move wins by starting captures on square."""
    target = board.piece_at(square)
    if not target or target.color == board.turn:
        return 0
    captures = [m for m in board.legal_moves if m.to_square == square]
    if not captures:
        return 0
    move = min(captures, key=lambda m: VALUE[board.piece_type_at(m.from_square)])
    board.push(move)
    gain = max(0, VALUE[target.piece_type] - exchange_gain(board, square))
    board.pop()
    return gain


def capturable(board: chess.Board, by: chess.Color) -> dict[chess.Square, int]:
    """Squares where `by` could win material if it were to move, with the gain."""
    probe = board.copy(stack=False)
    if probe.turn != by:
        probe.push(chess.Move.null())
    result = {}
    for square, piece in probe.piece_map().items():
        if piece.color != by and piece.piece_type != chess.KING:
            gain = exchange_gain(probe, square)
            if gain > 0:
                result[square] = gain
    return result


def serious(danger: dict[chess.Square, int]) -> list[chess.Square]:
    """Squares from `capturable` where more than a pawn is at stake, biggest loss first."""
    return sorted((s for s in danger if danger[s] >= 2), key=lambda s: -danger[s])


def pinned(board: chess.Board, color: chess.Color) -> set[chess.Square]:
    """Pieces, not pawns, that are pinned to their own king."""
    return {
        square
        for square, piece in board.piece_map().items()
        if piece.color == color
        and piece.piece_type not in (chess.KING, chess.PAWN)
        and board.is_pinned(color, square)
    }


def is_passed(board: chess.Board, square: chess.Square, color: chess.Color) -> bool:
    return not any(
        abs(chess.square_file(enemy) - chess.square_file(square)) <= 1
        and relative_rank(enemy, color) > relative_rank(square, color)
        for enemy in board.pieces(chess.PAWN, not color)
    )


def is_outpost(board: chess.Board, square: chess.Square, color: chess.Color) -> bool:
    """Advanced, supported by a pawn, and safe from enemy pawns for good."""
    if not 3 <= relative_rank(square, color) <= 5:
        return False
    if not any(board.piece_type_at(s) == chess.PAWN for s in board.attackers(color, square)):
        return False
    return not any(
        abs(chess.square_file(enemy) - chess.square_file(square)) == 1
        and relative_rank(enemy, color) > relative_rank(square, color)
        for enemy in board.pieces(chess.PAWN, not color)
    )


def move_facts(board: chess.Board, move: chess.Move) -> list[str]:
    """What a move does, most important first, as clauses that follow the move's name."""
    us, them = board.turn, not board.turn
    kind = board.piece_type_at(move.from_square)
    assert kind
    name = chess.piece_name(kind)
    after = board.copy(stack=False)
    after.push(move)

    if after.is_checkmate():
        return ["is checkmate"]
    if after.is_stalemate():
        return ["is stalemate, which throws the game to a draw"]

    facts: list[str] = []
    if board.is_castling(move):
        facts.append("brings the king to safety and the rook into play")
    if board.is_en_passant(move):
        facts.append("captures the pawn en passant")
    elif board.is_capture(move):
        facts.append(f"captures the {piece_at(board, move.to_square)}")
    if move.promotion:
        facts.append(f"promotes to a {chess.piece_name(move.promotion)}")
    if after.is_check():
        checkers = after.checkers()
        if len(checkers) > 1:
            facts.append("gives double check, so the king has to move")
        elif move.to_square not in checkers and not board.is_castling(move):
            facts.append(f"uncovers a check from the {piece_at(after, min(checkers))}")
        else:
            facts.append("gives check")

    # Enemy pieces now in danger that were safe before.
    targets_before = capturable(board, us)
    targets_after = capturable(after, us)
    attacked = after.attacks(move.to_square)
    by_gain = sorted(targets_after, key=lambda s: -targets_after[s])
    direct = [s for s in by_gain if s in attacked]
    new = [s for s in by_gain if s not in targets_before]
    if len(direct) >= 2 and any(s in new for s in direct):
        facts.append(f"forks {the_pieces(after, direct[:3])}")
    elif new:
        facts.append(f"threatens {the_pieces(after, new[:2])}")

    for square in sorted(pinned(after, them) - pinned(board, them)):
        facts.append(f"pins the {piece_at(after, square)} to the king")

    # Our own pieces that were in danger and no longer are.
    if board.is_check():
        if not facts:
            facts.append("answers the check")
    else:
        danger_before = capturable(board, them)
        danger_after = capturable(after, them)
        if (
            move.from_square in danger_before
            and move.to_square not in danger_after
            and kind != chess.PAWN
            and not board.is_capture(move)
        ):
            facts.append(f"gets the {name} away from an attack")
        rescued = [
            s
            for s in danger_before
            if s not in danger_after and s != move.from_square and after.color_at(s) == us
        ]
        if rescued:
            top = max(rescued, key=danger_before.__getitem__)
            facts.append(f"defends the {piece_at(after, top)}")

    if kind in (chess.KNIGHT, chess.BISHOP) and move.from_square in HOME_MINORS[us]:
        facts.append(f"develops the {name}")
    if kind == chess.PAWN and move.to_square in CENTER:
        facts.append("claims space in the center")
    if kind == chess.KNIGHT and is_outpost(after, move.to_square, us):
        facts.append("plants the knight on an outpost no pawn can challenge")
    if kind == chess.ROOK:
        file = chess.square_file(move.to_square)
        if not after.pawns & chess.BB_FILES[file] and file != chess.square_file(move.from_square):
            facts.append(f"takes the open {chess.FILE_NAMES[file]}-file")
    if kind == chess.PAWN and not move.promotion and is_passed(after, move.to_square, us):
        facts.append("pushes a passed pawn")

    if not facts and kind not in (chess.PAWN, chess.KING):
        was, now = len(board.attacks(move.from_square)), len(attacked)
        if now > was:
            facts.append(f"gives the {name} more scope, from {was} squares to {now}")
    return facts


def left_hanging(board: chess.Board, move: chess.Move) -> list[str]:
    """Our pieces the opponent could win material on after the move, biggest loss first."""
    after = board.copy(stack=False)
    after.push(move)
    return [piece_at(after, s) for s in serious(capturable(after, after.turn))]


def describe_move(board: chess.Board, move: chess.Move, name: str | None = None) -> str:
    name = name or board.san(move)
    facts = move_facts(board, move)
    if not facts:
        return f"{name} is a quiet move, so its point only shows in what follows."
    text = f"{name} {joined(facts[:2])}."
    if len(facts) > 2:
        text += f" It also {joined(facts[2:4])}."
    return text


def settled(board: chess.Board, moves: list[chess.Move]) -> list[chess.Move]:
    """Cut a line so it does not stop in the middle of an exchange."""
    quiet = 0
    probe = board.copy(stack=False)
    for index, move in enumerate(moves, 1):
        probe.push(move)
        if probe.is_checkmate() or not capturable(probe, probe.turn):
            quiet = index
    return moves[:quiet]


def material_change(board: chess.Board, moves: list[chess.Move], color: chess.Color) -> int:
    probe = board.copy(stack=False)
    start = material(probe, color)
    for move in moves:
        probe.push(move)
    return material(probe, color) - start


def points(amount: int) -> str:
    names = {1: "a pawn", 3: "a piece", 5: "a rook", 9: "a queen"}
    return names.get(amount, f"{amount} points of material")


def score_for(score: Score, color: chess.Color) -> float:
    """Pawns from color's point of view. Mates sort beyond any normal score."""
    white = score.value / 100
    if score.type == "mate":
        white = (1000 - abs(score.value)) * (1 if score.value > 0 else -1)
    return white if color else -white


def verdict(score: Score) -> str:
    """A judgment in words with the number behind it, from White's point of view."""
    white = score_for(score, chess.WHITE)
    side = color_name(white > 0)
    if score.type == "mate":
        return f"{side} has a forced mate in {abs(score.value)}"
    size = abs(white)
    if size < 0.3:
        words = "the game is level"
    elif size < 0.8:
        words = f"{side} is slightly better"
    elif size < 2:
        words = f"{side} is clearly better"
    else:
        words = f"{side} is winning"
    return f"{words} ({white:+.1f})"


def position_notes(board: chess.Board) -> list[str]:
    """The features a coach would point at first."""
    notes: list[str] = []
    balance = material(board, chess.WHITE)
    if balance:
        notes.append(f"{color_name(balance > 0)} is ahead by {points(abs(balance))}.")
    else:
        notes.append("Material is even.")

    for color in (board.turn, not board.turn):
        if color == board.turn and board.is_check():
            continue
        if at_risk := serious(capturable(board, not color)):
            notes.append(f"{color_name(color)} has to watch {the_pieces(board, at_risk[:2])}.")

    if board.fullmove_number > 8:
        for color in (chess.WHITE, chess.BLACK):
            king = board.king(color)
            if king is None or not board.pieces(chess.QUEEN, not color):
                continue
            if king == (chess.E1 if color else chess.E8):
                notes.append(f"{color_name(color)}'s king is still in the center.")
            elif relative_rank(king, color) >= 2:
                notes.append(f"{color_name(color)}'s king is out in the open.")

    if board.fullmove_number <= 15:
        minors = {
            color: sum(
                board.color_at(s) == color
                and board.piece_type_at(s) in (chess.KNIGHT, chess.BISHOP)
                for s in HOME_MINORS[color]
            )
            for color in (chess.WHITE, chess.BLACK)
        }
        gap = minors[chess.BLACK] - minors[chess.WHITE]
        if abs(gap) >= 2:
            notes.append(f"{color_name(gap > 0)} is ahead in development.")

    for color in (chess.WHITE, chess.BLACK):
        if pins := pinned(board, color):
            notes.append(f"The {piece_at(board, min(pins))} is pinned to its king.")
        passed = [
            s
            for s in board.pieces(chess.PAWN, color)
            if relative_rank(s, color) >= 4 and is_passed(board, s, color)
        ]
        if passed:
            lead = max(passed, key=lambda s: relative_rank(s, color))
            square = chess.square_name(lead)
            notes.append(f"{color_name(color)}'s passed pawn on {square} is a long-term asset.")
    return notes
