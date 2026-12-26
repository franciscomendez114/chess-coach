# Fact sheet: FEN in, plain-text list of chess facts out.
# Every fact comes from Stockfish or python-chess, never from a language model.
# The coach model reads this sheet and explains it; it never has to calculate chess itself.
# Positional concepts (pawn structure, files, king safety, ...) come from concepts.py.
#
# Sheet v3 (Dec 21): everything the coach needs is written as a lookup, in words, with its owner, square and
# moment: evals with who is better, what every capture takes and from whom, trades and the material at the
# end of each line, lines that run until the captures stop, what each piece attacks and what defends it,
# development and castling, threats behind each move (forks, skewers, discovered attacks). The reasons are in
# docs/fact_sheet_audit.md: a small model reads well and calculates badly.
#
# One position:
#   python fact_sheet.py --fen "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3"
#   python fact_sheet.py --fen "..." --depth 22 --lines 3
#
# The check_move tool on one move, after the sheet:
#   python fact_sheet.py --fen "..." --move Bb5
#
# Many positions in parallel (one FEN per line in, one JSON sheet per line out):
#   python fact_sheet.py --input positions.txt --output sheets.jsonl
#
# From Python:
#   from fact_sheet import fact_sheet
#   print(fact_sheet("<fen>", depth=18))

import argparse
import json
import math
import os
import re
import shutil
import sys
from functools import partial
from multiprocessing import Pool

import chess
import chess.engine

from concepts import concepts, render_concepts

STOCKFISH_PATH = shutil.which("stockfish")

# One position at a time: one engine gets most of the CPU.
# Batch mode: many engines with one thread each finish a large batch faster than one big engine.
SINGLE_THREADS = max(1, (os.cpu_count() or 2) - 2)
SINGLE_HASH_MB = 1024
WORKERS = max(1, (os.cpu_count() or 2) - 2)
WORKER_THREADS = 1
WORKER_HASH_MB = 128

DEFAULT_DEPTH = 18  # search depth for the main lines
DEFAULT_LINES = 3   # how many candidate moves to analyse (Stockfish MultiPV)
MIN_PLIES = 6       # half-moves shown per line at least...
MAX_PLIES = 10      # ...then more while the captures continue, so material is counted after the exchange
MAX_SECONDS = 30    # a depth search takes about a second; this only stops the rare search that never ends

# The threat check is a quick extra search, so it uses a lower depth
THREAT_DEPTH = 14
THREAT_MIN_PLIES = 4      # play at least this many half-moves of the threat line
THREAT_MAX_PLIES = 8      # then keep going while captures continue, up to this many
THREAT_MIN_MATERIAL = 1   # points the opponent must win for it to count as a threat

# Every capture and check is searched too, to say which ones win or lose material
FORCING_DEPTH = 12
MAX_FORCING_MOVES = 16
BAD_DROP = 15  # win% points worse than line 1 for a capture or check to count as a mistake

# Lichess move labels, by how much the mover's win% dropped
INACCURACY, MISTAKE, BLUNDER = 10, 20, 30

# Gap between line 1 and line 2, in win-percentage points for the side to move.
# Below GAP_SMALL the moves are roughly equal; GAP_LARGE and above means line 1 is much better.
GAP_SMALL = 5
GAP_LARGE = 15

# Eval words, in centipawns from either side's view
EQUAL_CP, SLIGHT_CP, CLEAR_CP = 50, 150, 300

# A forced mate is treated as this many centipawns when converting to a win percentage
MATE_CP = 10000

PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
PIECE_ORDER = (chess.KING, chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT)
NUMBER_WORDS = {1: "a", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}
STARTING_SQUARES = {chess.WHITE: {chess.B1: chess.KNIGHT, chess.G1: chess.KNIGHT, chess.C1: chess.BISHOP, chess.F1: chess.BISHOP},
                    chess.BLACK: {chess.B8: chess.KNIGHT, chess.G8: chess.KNIGHT, chess.C8: chess.BISHOP, chess.F8: chess.BISHOP}}
ROOK_DIRECTIONS = [(1, 0), (-1, 0), (0, 1), (0, -1)]
BISHOP_DIRECTIONS = [(1, 1), (1, -1), (-1, 1), (-1, -1)]


def color_name(color):
    return "White" if color == chess.WHITE else "Black"


def describe(board, square):
    # For example "Black knight on f6"
    piece = board.piece_at(square)
    return f"{color_name(piece.color)} {chess.piece_name(piece.piece_type)} on {chess.square_name(square)}"


def short(board, square):
    # For example "Nf6", or "pawn e5" (a bare square would read as a pawn move)
    piece = board.piece_at(square)
    name = chess.square_name(square)
    return f"pawn {name}" if piece.piece_type == chess.PAWN else piece.symbol().upper() + name


def join_and(items):
    # ["a", "b", "c"] -> "a, b and c"
    items = list(items)
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


def count_of(n, name):
    # (1, "pawn") -> "a pawn", (2, "pawn") -> "two pawns"
    return f"{NUMBER_WORDS.get(n, n)} {name}{'s' if n > 1 else ''}"


def material(board, color):
    return sum(value * len(board.pieces(piece_type, color)) for piece_type, value in PIECE_VALUES.items())


def material_edge(board, color):
    # How many points `color` is ahead (negative if behind)
    return material(board, color) - material(board, not color)


def points(n):
    return f"{n} point{'s' if n != 1 else ''}"


def material_text(n):
    if n > 0:
        return f"wins {points(n)}"
    if n < 0:
        return f"loses {points(-n)}"
    return "keeps material level"


def material_summary(board):
    # "White 18, Black 29: Black is up 11 points (extra pieces: Black has a queen and a rook, White has a knight)".
    # Points alone made the model say "a pawn up" for a knight against two pawns, so the pieces are named.
    white, black = material(board, chess.WHITE), material(board, chess.BLACK)
    if white == black:
        balance = "material is level"
    else:
        balance = f"{color_name(white > black)} is up {points(abs(white - black))}"
    extras = []
    for color in (chess.WHITE, chess.BLACK):
        more = [count_of(n, chess.piece_name(t)) for t in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT, chess.PAWN)
                if (n := len(board.pieces(t, color)) - len(board.pieces(t, not color))) > 0]
        if more:
            extras.append(f"{color_name(color)} has {join_and(more)}")
    pieces = f"extra pieces: {'; '.join(extras)}" if extras else "the same pieces"
    return f"White {white}, Black {black}: {balance} ({pieces})"


def piece_list(board, color):
    # Readable version of the board, since small models struggle to decode FENs.
    # For example "Ke1, Qd1, Bc4, Nf3; pawns a2 b2 c2 d2 e4 f2 g2 h2"
    pieces = [chess.piece_symbol(t).upper() + chess.square_name(sq)
              for t in PIECE_ORDER for sq in board.pieces(t, color)]
    pawns = " ".join(chess.square_name(sq) for sq in board.pieces(chess.PAWN, color))
    text = ", ".join(pieces)
    return f"{text}; pawns {pawns}" if pawns else text


def game_phase(board):
    # Based on the non-pawn material left on the board (62 at the start of the game)
    non_pawn = sum(PIECE_VALUES[p] * len(board.pieces(p, c))
                   for p in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN) for c in chess.COLORS)
    if board.fullmove_number <= 10 and non_pawn >= 54:
        return "opening"
    if non_pawn <= 26:
        return "endgame"
    return "middlegame"


def move_kind(drop):
    if drop >= BLUNDER:
        return "blunder"
    if drop >= MISTAKE:
        return "mistake"
    if drop >= INACCURACY:
        return "inaccuracy"
    return None


def a_or_an(word):
    return f"an {word}" if word[0] in "aeiou" else f"a {word}"


def win_percent(centipawns):
    # Lichess formula: turns a centipawn score into a 0 to 100 winning chance for that player
    return 50 + 50 * (2 / (1 + math.exp(-0.00368208 * centipawns)) - 1)


def format_score(score):
    # "+0.54" for a normal eval, "#3" for mate in 3, "#-3" for getting mated in 3 (White's view)
    if score.is_mate():
        moves = score.mate()
        return f"#{moves}" if moves > 0 else f"#-{-moves}"
    return f"{score.score() / 100:+.2f}"


def eval_words(score):
    # Who is better, in words, from a White's-view Score: "about equal", "Black is clearly better", "White mates in 3"
    if score.is_mate():
        moves = score.mate()
        if moves == 0:
            return "checkmate"
        return f"{'White' if moves > 0 else 'Black'} mates in {abs(moves)}"
    cp = score.score()
    leader = "White" if cp > 0 else "Black"
    if abs(cp) < EQUAL_CP:
        return "about equal"
    if abs(cp) < SLIGHT_CP:
        return f"{leader} is slightly better"
    if abs(cp) < CLEAR_CP:
        return f"{leader} is clearly better"
    return f"{leader} is winning"


def eval_text(score):
    # "-9.48, Black is winning". Bare numbers from White's view made the model name the wrong side.
    words = eval_words(score)
    return words if words == "checkmate" else f"{format_score(score)}, {words}"


def move_label(board, san):
    # Adds the move number: "14. Qc2" for White, "14... Bd6" for Black
    if board.turn == chess.WHITE:
        return f"{board.fullmove_number}. {san}"
    return f"{board.fullmove_number}... {san}"


def label_line(board, moves):
    # Every move with its number, "20. gxf3 20... Qg5+ 21. Kh1", so no move can be read as the other side's
    board = board.copy(stack=False)
    out = []
    for move in moves:
        out.append(move_label(board, board.san(move)))
        board.push(move)
    return " ".join(out)


def verdict(drop, mate_in=None, best_mate_in=None):
    # How a move compares with line 1, from the mover's win% drop. Win% hardly moves once a side is lost, so
    # allowing or missing a forced mate is said in words (mate_in is from the mover's view, as Score.mate()).
    if mate_in is not None and mate_in < 0 and not (best_mate_in is not None and best_mate_in < 0):
        return f"it allows a forced mate in {-mate_in}, which line 1 does not"
    if best_mate_in is not None and best_mate_in > 0 and not (mate_in is not None and mate_in > 0):
        return f"it lets the forced mate of line 1 slip ({drop} win% points worse)"
    if drop < GAP_SMALL:
        return f"about as good as line 1 ({drop} win% points worse)"
    if drop < INACCURACY:
        return f"a little worse than line 1 ({drop} win% points worse)"
    return f"{drop} win% points worse than line 1, {a_or_an(move_kind(drop))}"


def checked_board(fen):
    # Raises ValueError for a malformed FEN or an illegal position (Stockfish can crash on those)
    board = chess.Board(fen)
    if not board.is_valid():
        raise ValueError(f"illegal position: {board.status().name}")
    return board


def attacker_cost(board, square):
    # The king counts as the most expensive attacker, since it can never take a defended piece
    value = PIECE_VALUES[board.piece_type_at(square)]
    return value if value > 0 else 100


def hanging_pieces(board, color, include_pawns=True):
    # A piece is hanging if the opponent attacks it and either nothing defends it,
    # or it is attacked by a cheaper piece (so even a trade loses material).
    # Simplification: ignores pinned attackers and defenders hiding behind other pieces.
    results = []
    for square, piece in board.piece_map().items():
        if piece.color != color or piece.piece_type == chess.KING:
            continue
        if piece.piece_type == chess.PAWN and not include_pawns:
            continue

        attackers = board.attackers(not color, square)
        if not attackers:
            continue

        if not board.attackers(color, square):
            by = join_and(f"the {describe(board, sq)}" for sq in attackers)
            results.append(f"{describe(board, square)} (attacked by {by}, not defended)")
            continue

        cheapest = min(attackers, key=lambda sq: attacker_cost(board, sq))
        if attacker_cost(board, cheapest) < PIECE_VALUES[piece.piece_type]:
            results.append(f"{describe(board, square)} (attacked by the cheaper {describe(board, cheapest)})")
    return results


def ray(board, square, direction):
    # The first two occupied squares from `square` in one direction (fewer at the edge of the board)
    file, rank = chess.square_file(square), chess.square_rank(square)
    found = []
    while len(found) < 2:
        file, rank = file + direction[0], rank + direction[1]
        if not (0 <= file < 8 and 0 <= rank < 8):
            break
        if board.piece_at(chess.square(file, rank)):
            found.append(chess.square(file, rank))
    return found


def directions(piece_type):
    return {chess.BISHOP: BISHOP_DIRECTIONS, chess.ROOK: ROOK_DIRECTIONS,
            chess.QUEEN: ROOK_DIRECTIONS + BISHOP_DIRECTIONS}.get(piece_type, [])


def line_through(board, square):
    # Pins and skewers by the long-range piece on `square`: (front square, back square) pairs of enemy pieces
    # on one of its lines, the front one directly attacked
    piece = board.piece_at(square)
    pairs = []
    for direction in directions(piece.piece_type):
        hit = ray(board, square, direction)
        if len(hit) == 2 and all(board.color_at(sq) == (not piece.color) for sq in hit):
            pairs.append(tuple(hit))
    return pairs


def pinned_pieces(board, color):
    # Pieces of `color` pinned by an enemy bishop, rook or queen: to the king (cannot move off the line),
    # or to a queen or rook worth more than the pinning piece (can move, but the piece behind would be lost)
    results = []
    for square, piece in board.piece_map().items():
        if piece.color == color or piece.piece_type not in (chess.BISHOP, chess.ROOK, chess.QUEEN):
            continue
        for front, back in line_through(board, square):
            front_type, back_type = board.piece_type_at(front), board.piece_type_at(back)
            if front_type == chess.KING:
                continue  # that is a check or a skewer, not a pin
            if back_type == chess.KING:
                results.append(f"{describe(board, front)} is pinned to its king by the {describe(board, square)}")
            elif (back_type in (chess.QUEEN, chess.ROOK) and PIECE_VALUES[back_type] > PIECE_VALUES[front_type]
                  and PIECE_VALUES[back_type] > PIECE_VALUES[piece.piece_type]):
                results.append(f"{describe(board, front)} is pinned to the {chess.piece_name(back_type)} on "
                               f"{chess.square_name(back)} by the {describe(board, square)}")
    return results


def fork_targets(board, square):
    # Call this right after a piece moved to `square`.
    # It is a fork if the piece now attacks two or more worthwhile targets at once:
    # the king, anything worth more than the forking piece, or an undefended piece (pawns are ignored).
    piece = board.piece_at(square)
    enemy = not piece.color

    # If the forking piece can simply be captured for free, it is not a real fork
    if board.attackers(enemy, square) and not board.attackers(piece.color, square):
        return []

    targets = []
    for target in board.attacks(square):
        victim = board.piece_at(target)
        if not victim or victim.color != enemy or victim.piece_type == chess.PAWN:
            continue
        is_king = victim.piece_type == chess.KING
        is_bigger = PIECE_VALUES[victim.piece_type] > PIECE_VALUES[piece.piece_type]
        is_undefended = not board.attackers(enemy, target)
        if is_king or is_bigger or is_undefended:
            targets.append(target)
    return targets if len(targets) >= 2 else []


def worthwhile_targets(board, square, attacked):
    # Enemy pieces (not pawns or the king) among `attacked` worth more than the piece on `square` or undefended
    piece = board.piece_at(square)
    return [t for t in attacked if board.color_at(t) == (not piece.color)
            and board.piece_type_at(t) not in (chess.PAWN, chess.KING)
            and (PIECE_VALUES[board.piece_type_at(t)] > PIECE_VALUES[piece.piece_type] or not board.attackers(not piece.color, t))]


def capture_text(board, move, last_capture):
    # Call before the move is pushed: "White's pawn takes Black's rook on f3"
    mover = board.piece_at(move.from_square)
    taken = move.to_square
    if board.is_en_passant(move):
        taken = chess.square(chess.square_file(move.to_square), chess.square_rank(move.from_square))
    victim = board.piece_at(taken)
    text = (f"{color_name(mover.color)}'s {chess.piece_name(mover.piece_type)} takes {color_name(victim.color)}'s "
            f"{chess.piece_name(victim.piece_type)} on {chess.square_name(taken)}")
    if board.is_en_passant(move):
        text += " (en passant)"
    elif move.to_square == last_capture:
        text += " (taking back)"
    return text


def move_events(board, move, last_capture):
    # What one move does, in words. Call before the move is pushed; the move is pushed when it returns.
    mover = board.piece_at(move.from_square)
    own, enemy = mover.color, not mover.color
    name = f"{color_name(own)}'s {chess.piece_name(mover.piece_type)}"
    events = []
    if board.is_capture(move):
        events.append(capture_text(board, move, last_capture))
    if board.is_castling(move):
        events.append(f"{color_name(own)} castles {'kingside' if board.is_kingside_castling(move) else 'queenside'}")

    # Long-range pieces that did not move, and what they attack before the move (for discovered attacks)
    sliders = [sq for sq in board.pieces(chess.BISHOP, own) | board.pieces(chess.ROOK, own) | board.pieces(chess.QUEEN, own)
               if sq != move.from_square]
    attacked_before = {sq: board.attacks(sq) for sq in sliders}
    board.push(move)
    to = move.to_square
    piece = board.piece_at(to)  # the promoted piece after a promotion

    if move.promotion:
        events.append(f"promotes to a {chess.piece_name(move.promotion)} on {chess.square_name(to)}")
    if board.is_checkmate():
        events.append("checkmate")
    elif board.is_check():
        checkers = board.checkers()
        if len(checkers) > 1:
            events.append("double check")
        elif to not in checkers:
            events.append(f"discovered check by the {describe(board, next(iter(checkers)))}")
        else:
            events.append("check")
    if board.is_game_over():
        return events

    forked = fork_targets(board, to)
    if forked:
        events.append(f"the {chess.piece_name(piece.piece_type)} on {chess.square_name(to)} attacks "
                      + " and ".join(describe(board, t) for t in forked) + " at once (a fork)")
    elif not (board.attackers(enemy, to) and not board.attackers(own, to)):
        # A single new target worth taking, unless the moved piece just hangs there
        targets = worthwhile_targets(board, to, board.attacks(to))
        if targets:
            events.append(f"the {chess.piece_name(piece.piece_type)} on {chess.square_name(to)} attacks the "
                          + " and the ".join(describe(board, t) for t in targets))

    for front, back in line_through(board, to) if piece.piece_type != chess.PAWN else []:
        front_type, back_type = board.piece_type_at(front), board.piece_type_at(back)
        if front_type == chess.KING or PIECE_VALUES[front_type] > max(PIECE_VALUES[back_type], PIECE_VALUES[piece.piece_type]):
            events.append(f"skewer: the {describe(board, front)} is attacked with the {describe(board, back)} behind it")

    for sq in sliders:
        if board.piece_at(sq) is None or board.color_at(sq) != own:
            continue
        new = chess.SquareSet(board.attacks(sq) & ~attacked_before[sq])
        targets = [t for t in worthwhile_targets(board, sq, new) if board.piece_type_at(t) in (chess.QUEEN, chess.ROOK)
                   or not board.attackers(enemy, t)]
        if targets:
            events.append(f"discovered attack: the {describe(board, sq)} now attacks the "
                          + " and the ".join(describe(board, t) for t in targets))

    # A fork it threatens next move (as if the opponent passed), for "Nd4 sets up Nxc2+"
    if not board.is_check() and piece.piece_type != chess.PAWN:
        passed = board.copy(stack=False)
        passed.push(chess.Move.null())
        for follow in [m for m in passed.legal_moves if m.from_square == to]:
            san = passed.san(follow)
            passed.push(follow)
            targets = fork_targets(passed, follow.to_square)
            if targets and (passed.is_check() or len(targets) >= 2):
                events.append(f"threatens {san} next, attacking " + " and ".join(describe(passed, t) for t in targets))
                passed.pop()
                break
            passed.pop()
    return events


def line_plies(board, pv, min_plies, max_plies):
    # Show at least min_plies half-moves, then keep going while the next move is a capture (up to max_plies),
    # so the line does not stop in the middle of an exchange
    board = board.copy(stack=False)
    n = 0
    for move in pv[:max_plies]:
        if n >= min_plies and not board.is_capture(move):
            break
        board.push(move)
        n += 1
        if board.is_game_over():
            break
    return n


def taken_text(captured):
    # {"White": [rook], "Black": [queen, pawn]} -> "White took a rook; Black took a queen and a pawn"
    parts = []
    for name in ("White", "Black"):
        pieces = captured[name]
        if pieces:
            counts = {t: pieces.count(t) for t in sorted(set(pieces), key=lambda t: -PIECE_VALUES[t])}
            parts.append(f"{name} took {join_and(count_of(n, chess.piece_name(t)) for t, n in counts.items())}")
        else:
            parts.append(f"{name} took nothing")
    return "; ".join(parts)


def play_line(root, pv, min_plies=MIN_PLIES, max_plies=MAX_PLIES):
    # Plays a line and returns the moves shown, the end board, each move's events, and what each side took
    board = root.copy(stack=False)
    moves = pv[:line_plies(root, pv, min_plies, max_plies)]
    events, captured, last_capture = [], {"White": [], "Black": []}, None
    for move in moves:
        label = move_label(board, board.san(move))
        if board.is_capture(move):
            taken = chess.PAWN if board.is_en_passant(move) else board.piece_type_at(move.to_square)
            captured[color_name(board.turn)].append(taken)
        this_capture = move.to_square if board.is_capture(move) else None
        found = move_events(board, move, last_capture)  # pushes the move
        last_capture = this_capture
        if found:
            events.append(f"{label}: {'; '.join(found)}")
    # The exchange may go on past the shown moves if the last one was a capture and no quiet move follows
    unfinished = (bool(moves) and last_capture is not None and not board.is_game_over()
                  and (len(pv) == len(moves) or board.is_capture(pv[len(moves)])))
    return moves, board, events, captured, unfinished


def line_facts(root, pv, min_plies=MIN_PLIES, max_plies=MAX_PLIES):
    # The facts of an engine line: each move's events, then what the line changes
    moves, board, facts, captured, unfinished = play_line(root, pv, min_plies, max_plies)
    side = root.turn
    if captured["White"] or captured["Black"]:
        facts.append(f"Taken in the line: {taken_text(captured)}")
    change = material_edge(board, side) - material_edge(root, side)
    end = f"Material at the end of the line: {material_summary(board)}"
    if change:
        end += f"; {color_name(side)} {'gains' if change > 0 else 'loses'} {points(abs(change))} compared with now"
    if unfinished:
        end += " (the exchange is not over, so this count may not be final)"
    facts.append(end)
    if board.is_game_over():
        return facts

    changes = []
    if (root.pieces(chess.QUEEN, chess.WHITE) and root.pieces(chess.QUEEN, chess.BLACK)
            and not board.pieces(chess.QUEEN, chess.WHITE) and not board.pieces(chess.QUEEN, chess.BLACK)):
        changes.append("the queens are off the board")
    root_concepts, end_concepts = concepts(root), concepts(board)
    for name in ("White", "Black"):
        new = sorted(set(end_concepts[name]["pawns"]["passed"]) - set(root_concepts[name]["pawns"]["passed"]))
        if new:
            changes.append(f"{name} has a new passed pawn on {join_and(new)}" if len(new) == 1 else f"{name} has new passed pawns on {join_and(new)}")
    if changes:
        facts.append("At the end of the line: " + "; ".join(changes))
    # Hanging pieces (not pawns, which are too noisy here) and pins in the end position
    for color in (not side, side):
        facts += [f"Hanging at the end of the line: {h}" for h in hanging_pieces(board, color, include_pawns=False)]
    for color in chess.COLORS:
        facts += [f"Pinned at the end of the line: {p}" for p in pinned_pieces(board, color)]
    return facts


def line_brief(root, pv, min_plies, max_plies):
    # A compact version for the game sheet and the threat: the moves, what each capture took, and the net material
    moves, board, events, captured, unfinished = play_line(root, pv, min_plies, max_plies)
    side = root.turn
    captures = [e for e in events if " takes " in e or "checkmate" in e or "promotes" in e]
    change = material_edge(board, side) - material_edge(root, side)
    net = f"{color_name(side)} {material_text(change)} net" + (" (the exchange may not be over)" if unfinished else "")
    return label_line(root, moves), captures, net


def forcing_moves(engine, board, depth, best_win):
    # Each capture and check with its engine line and what it does to material.
    # Biggest captures first, in case there are more than MAX_FORCING_MOVES.
    side = board.turn

    def victim_value(move):
        return PIECE_VALUES[board.piece_type_at(move.to_square) or chess.PAWN] if board.is_capture(move) else -1
    moves = [m for m in board.legal_moves if board.is_capture(m) or board.gives_check(m)]
    moves = sorted(moves, key=victim_value, reverse=True)[:MAX_FORCING_MOVES]
    if not moves:
        return []

    results = []
    for info in engine.analyse(board, chess.engine.Limit(depth=depth, time=MAX_SECONDS), multipv=len(moves), root_moves=moves):
        pv = info.get("pv", [])
        if not pv:
            continue
        line, captures, net = line_brief(board, pv, 1, 8)  # the capture plus any recaptures
        moves_played = pv[:line_plies(board, pv, 1, 8)]
        after = board.copy(stack=False)
        for move in moves_played:
            after.push(move)
        score = info["score"].pov(side)
        results.append({
            "move": board.san(pv[0]),
            "capture": board.is_capture(pv[0]),
            "check": board.gives_check(pv[0]),
            "takes": capture_text(board, pv[0], None) if board.is_capture(pv[0]) else None,
            "victim_value": victim_value(pv[0]),
            "line": line,
            "material": material_edge(after, side) - material_edge(board, side),
            "eval_white": format_score(info["score"].white()),
            "eval_text": eval_text(info["score"].white()),
            "drop": max(0.0, round(best_win - win_percent(score.score(mate_score=MATE_CP)), 1)),
            "mate_in": score.mate(),
        })
    return results


def find_threat(engine, board, depth):
    # What would the opponent do if the side to move could skip its turn (a "null move")?
    # Comparing evals is misleading (skipping a turn also throws away our own chances),
    # so it only counts as a threat if the opponent's free move wins material or mates.
    if board.is_check():
        return None  # skipping a turn while in check is not legal

    passed = board.copy(stack=False)
    passed.push(chess.Move.null())
    passed = chess.Board(passed.fen())  # fresh board without the null move in its history
    if passed.is_game_over():
        return None

    info = engine.analyse(passed, chess.engine.Limit(depth=min(depth, THREAT_DEPTH), time=MAX_SECONDS))
    if not info.get("pv"):
        return None

    opponent = passed.turn
    pv = info["pv"]
    n = line_plies(passed, pv, THREAT_MIN_PLIES, THREAT_MAX_PLIES)
    after = passed.copy(stack=False)
    for move in pv[:n]:
        after.push(move)
    gained = material_edge(after, opponent) - material_edge(passed, opponent)
    score = info["score"].pov(opponent)

    if score.is_mate() and score.mate() > 0:
        result = f"mates in {score.mate()}"
    elif gained >= THREAT_MIN_MATERIAL:
        result = f"wins {points(gained)} of material"
    else:
        result = None

    line, captures, _ = line_brief(passed, pv, THREAT_MIN_PLIES, THREAT_MAX_PLIES)
    return {"move": passed.san(pv[0]), "line": line, "captures": captures, "uci": [m.uci() for m in pv[:n]], "result": result}


def relations(board):
    # What each piece attacks and what defends it, so "is my knight defended?" and "the bishop eyes f7" are lookups
    out = []
    for color in (board.turn, not board.turn):
        for piece_type in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT):
            for square in board.pieces(piece_type, color):
                targets = [short(board, t) + (" (check)" if board.piece_type_at(t) == chess.KING else "")
                           for t in board.attacks(square) if board.color_at(t) == (not color)]
                defenders = [short(board, sq) for sq in board.attackers(color, square)]
                attackers = [short(board, sq) for sq in board.attackers(not color, square)]
                text = (f"{color_name(color)} {short(board, square)}: attacks {', '.join(targets) or 'nothing'}; "
                        f"defended by {', '.join(defenders) or 'nothing'}")
                if attackers:
                    text += f"; attacked by {', '.join(attackers)}"
                out.append(text)
    pawn_hits = []
    for color in chess.COLORS:
        for square in board.pieces(chess.PAWN, color):
            hit = [short(board, t) for t in board.attacks(square)
                   if board.color_at(t) == (not color) and board.piece_type_at(t) != chess.PAWN]
            if hit:
                pawn_hits.append(f"{color_name(color)} pawn {chess.square_name(square)} attacks {', '.join(hit)}")
    if pawn_hits:
        out.append("Pawns attacking pieces: " + "; ".join(pawn_hits))
    return out


def castling_status(board, color):
    # Castling rights and, if a right is left, whether castling is legal now and what stops it
    board = board.copy(stack=False)
    if board.turn != color:
        board.turn = color
        board.ep_square = None
    name = color_name(color)
    sides = [(wing, rook) for wing, rook in (("kingside", board.has_kingside_castling_rights(color)),
                                             ("queenside", board.has_queenside_castling_rights(color))) if rook]
    if not sides:
        return f"{name} cannot castle any more"
    king = board.king(color)
    parts = []
    for wing, _ in sides:
        rook = chess.square(7 if wing == "kingside" else 0, chess.square_rank(king))
        target = chess.square(6 if wing == "kingside" else 2, chess.square_rank(king))
        blockers = [short(board, sq) for sq in chess.SquareSet(chess.between(king, rook)) if board.piece_at(sq)]
        passing = [sq for sq in chess.SquareSet(chess.between(king, target)) | chess.SquareSet.from_square(target)]
        attacked = [chess.square_name(sq) for sq in passing if board.is_attacked_by(not color, sq)]
        if blockers:
            parts.append(f"{wing}, but not yet: {join_and(blockers)} in the way")
        elif board.is_check():
            parts.append(f"{wing}, but not while in check")
        elif attacked:
            parts.append(f"{wing}, but not now: the king would cross or land on attacked {join_and(attacked)}")
        else:
            parts.append(f"{wing} (legal now)")
    return f"{name} can castle " + "; ".join(parts)


def undeveloped(board, color):
    # Knights and bishops still on their starting squares
    return [short(board, sq) for sq, piece_type in STARTING_SQUARES[color].items()
            if board.piece_type_at(sq) == piece_type and board.color_at(sq) == color]


def open_engine(threads=SINGLE_THREADS, hash_mb=SINGLE_HASH_MB):
    if not STOCKFISH_PATH:
        sys.exit("Stockfish not found. Install it with: brew install stockfish")
    engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)
    engine.configure({"Threads": threads, "Hash": hash_mb})
    return engine


def build_sheet(engine, fen, depth=DEFAULT_DEPTH, lines=DEFAULT_LINES, themes=None):
    # Collects every fact as structured data. render_sheet() turns it into text.
    board = checked_board(fen)
    side = board.turn

    sheet = {
        "fen": board.fen(),
        "side_to_move": color_name(side),
        "phase": game_phase(board),
        "move_number": board.fullmove_number,
        "material": {"white": material(board, chess.WHITE), "black": material(board, chess.BLACK),
                     "text": material_summary(board)},
        "pieces": {"White": piece_list(board, chess.WHITE), "Black": piece_list(board, chess.BLACK)},
        "in_check": board.is_check(),
        "checkers": [describe(board, sq) for sq in board.checkers()],
        "game_over": None,
        "depth": depth,
        "lines": [],
        "gap": None,
        "gap_label": None,
        "threat": None,
        "hanging": {color_name(c): hanging_pieces(board, c) for c in chess.COLORS},
        "pins": [p for c in chess.COLORS for p in pinned_pieces(board, c)],
        "forcing": [],
        "tempting": None,
        "quiet": False,
        "relations": relations(board),
        "undeveloped": {color_name(c): undeveloped(board, c) for c in chess.COLORS},
        "castling": [castling_status(board, c) for c in (side, not side)],
        "concepts": concepts(board),
        "themes": themes or [],  # optional tags, for example from the Lichess puzzle database
    }

    # Nothing to analyse in a finished game
    outcome = board.outcome()
    if outcome:
        sheet["game_over"] = outcome.termination.name.lower().replace("_", " ")
        return sheet

    # Main analysis: the top `lines` moves, each with its continuation
    for info in engine.analyse(board, chess.engine.Limit(depth=depth, time=MAX_SECONDS), multipv=lines):
        pv = info.get("pv", [])
        if not pv:
            continue
        score_for_side = info["score"].pov(side)
        shown = pv[:line_plies(board, pv, MIN_PLIES, MAX_PLIES)]
        sheet["lines"].append({
            "move": board.san(pv[0]),
            "san": label_line(board, shown),
            "uci": [m.uci() for m in pv],
            "eval_white": format_score(info["score"].white()),
            "eval_text": eval_text(info["score"].white()),
            "eval_side_to_move": format_score(score_for_side),
            "mate_in": score_for_side.mate(),  # positive: side to move mates; negative: gets mated; None: no mate
            "win_percent": round(win_percent(score_for_side.score(mate_score=MATE_CP)), 1),
            "facts": line_facts(board, pv),
        })

    # How much better is the best move than the second best?
    if len(sheet["lines"]) > 1:
        first, second = sheet["lines"][0], sheet["lines"][1]
        sheet["gap"] = round(first["win_percent"] - second["win_percent"], 1)
        first_mates = (first["mate_in"] or 0) > 0
        second_mates = (second["mate_in"] or 0) > 0
        # A forced mate and a big but non-mating advantage both sit near 100 win%,
        # so the win% gap alone would call them "close". Flag that case separately.
        if first_mates and not second_mates:
            sheet["gap_label"] = "only_mate"
        elif sheet["gap"] < GAP_SMALL:
            sheet["gap_label"] = "small"
        elif sheet["gap"] < GAP_LARGE:
            sheet["gap_label"] = "moderate"
        else:
            sheet["gap_label"] = "large"

    sheet["threat"] = find_threat(engine, board, depth)

    # Captures and checks. "Tempting but bad": the juiciest-looking one that the engine says is a clear mistake.
    if sheet["lines"]:
        sheet["forcing"] = forcing_moves(engine, board, min(depth, FORCING_DEPTH), sheet["lines"][0]["win_percent"])
        top_moves = {line["move"] for line in sheet["lines"]}
        bad = [m for m in sheet["forcing"] if m["drop"] >= BAD_DROP and m["move"] not in top_moves]
        if bad:
            sheet["tempting"] = max(bad, key=lambda m: (m["victim_value"], m["drop"]))

    sheet["quiet"] = is_quiet(sheet)
    return sheet


def is_quiet(sheet):
    # Nothing tactical for the coach to point at, so it should talk about plans instead of inventing tricks.
    # A large gap means one move is much better than the rest (often a quiet move that sets up a tactic),
    # so that is never quiet, even without captures or threats.
    winning_captures = [m for m in sheet["forcing"] if m["capture"] and m["material"] > 0 and m["drop"] < BAD_DROP]
    threat = sheet["threat"]
    return (sheet["gap_label"] in ("small", "moderate") and not sheet["in_check"] and not winning_captures
            and not any(sheet["hanging"].values()) and not (threat and threat["result"])
            and not any(line["mate_in"] for line in sheet["lines"]))


# The coach's one tool, declared in every training row and in the app. The backend answers a call
# with check_move() on the current position.
TOOLS = [{"type": "function", "function": {
    "name": "check_move",
    "description": "Ask the engine about one move in the current position. Use it when the player asks "
                   "about a move that the analysis and earlier engine checks do not cover.",
    "parameters": {"type": "object", "required": ["move"], "properties": {
        "move": {"type": "string", "description": "the move in SAN, for example Nf3 or exd5"}}},
}}]

# How Gemma writes a call: <|tool_call>call:check_move{move:<|"|>Nf3<|"|>}<tool_call|>
TOOL_CALL_RE = re.compile(r"<\|tool_call>call:(\w+)\{(.*?)\}<tool_call\|>", re.DOTALL)
MOVE_ARG_RE = re.compile(r'move:<\|"\|>(.*?)<\|"\|>')


def check_move(engine, sheet, move_text, depth=DEFAULT_DEPTH):
    # The check_move tool: what one move does, compared with the sheet's line 1.
    # The coach asks for it when the player names a move the sheet does not cover.
    board = chess.Board(sheet["fen"])
    try:
        move = board.parse_san(move_text)
    except chess.AmbiguousMoveError:
        options = [board.san(m) for m in board.legal_moves if board.san(m)[0] == move_text[0]
                   and chess.square_name(m.to_square) in move_text]
        return f"Move check: {move_text} is ambiguous here, it could be {' or '.join(options)}."
    except ValueError:
        return f"Move check: {move_text} is not a legal move in this position."

    info = engine.analyse(board, chess.engine.Limit(depth=depth, time=MAX_SECONDS), root_moves=[move])
    pv = info.get("pv") or [move]
    best = sheet["lines"][0]
    score = info["score"].pov(board.turn)
    drop = max(0.0, round(best["win_percent"] - win_percent(score.score(mate_score=MATE_CP)), 1))
    shown = pv[:line_plies(board, pv, MIN_PLIES, MAX_PLIES)]
    out = [f"Move check: {move_label(board, board.san(move))} ({eval_text(info['score'].white())})",
           f"Line 1, {best['move']}, gives {best['eval_text']}",
           f"So {board.san(move)}: {verdict(drop, score.mate(), best['mate_in'])}",
           f"Engine line: {label_line(board, shown)}"]
    out += [f"   - {fact}" for fact in line_facts(board, pv)]
    return "\n".join(out)


GAP_TEXT = {
    "small": "small: the top moves are close, do not overstate the difference",
    "moderate": "moderate: line 1 is clearly better but line 2 is playable",
    "large": "large: line 1 is much better, there should be a concrete reason",
}


def render_sheet(sheet):
    # Turns the structured sheet into the text the coach model will read
    me = sheet["side_to_move"]
    opponent = "Black" if me == "White" else "White"
    out = [
        f"FEN: {sheet['fen']}",
        f"You are {me}, and it is your move (move {sheet['move_number']}, {sheet['phase']}).",
        f"White pieces: {sheet['pieces']['White']}",
        f"Black pieces: {sheet['pieces']['Black']}",
        f"Material: {sheet['material']['text']}",
    ]

    if sheet["game_over"]:
        out.append(f"Game over: {sheet['game_over']}")
        return "\n".join(out)

    if sheet["in_check"]:
        out.append(f"You are in check from the {join_and(sheet['checkers'])}.")

    lines = sheet["lines"]
    if lines:
        out.append(f"Evaluation with best play: {lines[0]['eval_text']} (+ is good for White, - for Black; you are {me})")

    # Engine lines, each followed by what happens when it is played out.
    # "Line 1:" and not "1." so the model does not mistake the line number for a move number.
    out.append(f"Engine lines (Stockfish depth {sheet['depth']}), your best moves in order:")
    for i, line in enumerate(lines, 1):
        out.append(f"Line {i}: {line['move']} ({line['eval_text']}): {line['san']}")
        out += [f"   - {fact}" for fact in line["facts"]]

    if sheet["gap_label"] == "only_mate":
        mate_in = lines[0]["mate_in"]
        out.append(f"Gap between line 1 and line 2: only line 1 forces mate (mate in {mate_in}); line 2 does not")
    elif sheet["gap"] is not None:
        out.append(f"Gap between line 1 and line 2: {sheet['gap']} win% points ({GAP_TEXT[sheet['gap_label']]})")

    # What the opponent is threatening right now
    threat = sheet["threat"]
    if threat and threat["result"]:
        detail = f"; {'; '.join(threat['captures'])}" if threat["captures"] else ""
        out.append(f"Threat: {opponent} threatens {threat['move']}, which {threat['result']} if you ignore it "
                   f"({threat['line']}{detail})")
    elif threat:
        out.append(f"Threat: {opponent} has no direct threat to win material or mate")

    # Static facts about the current position
    for color in (me, opponent):
        if sheet["hanging"][color]:
            out.append(f"Hanging {color} pieces now: " + "; ".join(sheet["hanging"][color]))
    if sheet["pins"]:
        out.append("Pins now: " + "; ".join(sheet["pins"]))

    captures = [m for m in sheet["forcing"] if m["capture"]]
    checks = [m for m in sheet["forcing"] if not m["capture"]]
    if captures:
        out.append("Your captures now (each with the engine's line, how it ends for material, and how it compares with line 1):")
        out += [f"   - {m['move']}: {m['takes']}. {m['line']}: {me} {material_text(m['material'])} net; "
                f"{m['eval_text']}; {verdict(m['drop'], m['mate_in'], lines[0]['mate_in'])}" for m in captures]
    elif lines:
        out.append("Your captures now: none")
    if checks:
        out.append("Your checks now: " + "; ".join(
            f"{m['move']} ({m['line']}: {me} {material_text(m['material'])} net; {m['eval_text']}; "
            f"{verdict(m['drop'], m['mate_in'], lines[0]['mate_in'])})"
            for m in checks))

    tempting = sheet["tempting"]
    if tempting:
        what = tempting["takes"] or "gives check"
        out.append(f"Tempting but bad: {tempting['move']} ({what}), but after {tempting['line']} {me} "
                   f"{material_text(tempting['material'])} net (eval {tempting['eval_text']}; line 1 gives "
                   f"{lines[0]['eval_text']})")

    if sheet["quiet"]:
        out.append("Quiet position: no captures that win material, no hanging pieces, no threats and no forced mate")

    out.append("Pieces now (what each attacks, what defends it):")
    out += [f"   - {r}" for r in sheet["relations"]]

    if sheet["phase"] != "endgame":
        parts = [f"{c} {', '.join(p)}" for c, p in sheet["undeveloped"].items() if p]
        out.append("Knights and bishops still on their starting squares: " + ("; ".join(parts) if parts else "none"))
    out.append("Castling: " + "; ".join(sheet["castling"]))

    out += render_concepts(sheet["concepts"], sheet["phase"])

    if sheet["themes"]:
        out.append("Puzzle themes: " + ", ".join(sheet["themes"]))

    return "\n".join(out)


def fact_sheet(fen, depth=DEFAULT_DEPTH, lines=DEFAULT_LINES):
    # One-call version: opens Stockfish, builds the sheet, returns the text.
    # For many positions use run_batch() instead.
    with open_engine() as engine:
        return render_sheet(build_sheet(engine, fen, depth, lines))


# Batch mode: each worker process keeps its own single-threaded engine for its whole life.
# Stockfish exits by itself when its worker process ends, so there is no explicit quit.
worker_engine = None


def start_worker():
    global worker_engine
    worker_engine = open_engine(WORKER_THREADS, WORKER_HASH_MB)


def worker_sheet(fen, depth, lines):
    global worker_engine
    try:
        sheet = build_sheet(worker_engine, fen, depth, lines)
        sheet["text"] = render_sheet(sheet)
        return sheet
    except Exception as e:
        # Record the problem and keep the batch going; restart the engine if it died
        if isinstance(e, chess.engine.EngineTerminatedError):
            worker_engine = open_engine(WORKER_THREADS, WORKER_HASH_MB)
        return {"fen": fen, "error": f"{type(e).__name__}: {e}"}


def run_batch(input_path, output_path, workers=WORKERS, depth=DEFAULT_DEPTH, lines=DEFAULT_LINES):
    with open(input_path) as f:
        fens = [line.strip() for line in f if line.strip()]

    job = partial(worker_sheet, depth=depth, lines=lines)
    errors = 0
    with Pool(workers, initializer=start_worker) as pool, open(output_path, "w") as out:
        for done, sheet in enumerate(pool.imap(job, fens, chunksize=4), 1):
            out.write(json.dumps(sheet) + "\n")
            errors += "error" in sheet
            if done % 1000 == 0 or done == len(fens):
                print(f"{done}/{len(fens)} positions, {errors} errors", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Print the Stockfish fact sheet for a chess position")
    parser.add_argument("--fen", default=chess.STARTING_FEN, help="position in FEN (default: starting position)")
    parser.add_argument("--depth", type=int, default=DEFAULT_DEPTH, help=f"Stockfish search depth (default {DEFAULT_DEPTH})")
    parser.add_argument("--lines", type=int, default=DEFAULT_LINES, help=f"number of candidate moves (default {DEFAULT_LINES})")
    parser.add_argument("--input", help="batch mode: text file with one FEN per line")
    parser.add_argument("--output", default="sheets.jsonl", help="batch mode: output JSONL file (default sheets.jsonl)")
    parser.add_argument("--workers", type=int, default=WORKERS, help=f"batch mode: parallel engines (default {WORKERS})")
    parser.add_argument("--move", help="also run the check_move tool on this move (SAN)")
    args = parser.parse_args()

    if args.input:
        run_batch(args.input, args.output, args.workers, args.depth, args.lines)
        return

    # Check the FEN before starting the engine, so mistakes give a clear message
    try:
        checked_board(args.fen)
    except ValueError as e:
        parser.error(f"invalid FEN: {e}")
    if not args.move:
        print(fact_sheet(args.fen, args.depth, args.lines))
        return
    with open_engine() as engine:
        sheet = build_sheet(engine, args.fen, args.depth, args.lines)
        print(render_sheet(sheet) + "\n\n" + check_move(engine, sheet, args.move, args.depth))


if __name__ == "__main__":
    main()
