# Fact sheet: FEN in, plain-text list of chess facts out.
# Every fact comes from Stockfish or python-chess, never from a language model.
# The coach model reads this sheet and explains it; it never has to calculate chess itself.
# Positional concepts (pawn structure, files, king safety, ...) come from concepts.py.
#
# One position:
#   python fact_sheet.py --fen "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3"
#   python fact_sheet.py --fen "..." --depth 22 --lines 3 --plies 6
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
DEFAULT_PLIES = 6   # how many half-moves of each line to show and play out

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

# A forced mate is treated as this many centipawns when converting to a win percentage
MATE_CP = 10000

PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
PIECE_ORDER = (chess.KING, chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT)


def color_name(color):
    return "White" if color == chess.WHITE else "Black"


def describe(board, square):
    # For example "Black knight on f6"
    piece = board.piece_at(square)
    return f"{color_name(piece.color)} {chess.piece_name(piece.piece_type)} on {chess.square_name(square)}"


def material(board, color):
    return sum(value * len(board.pieces(piece_type, color)) for piece_type, value in PIECE_VALUES.items())


def material_edge(board, color):
    # How many points `color` is ahead (negative if behind)
    return material(board, color) - material(board, not color)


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


def win_percent(centipawns):
    # Lichess formula: turns a centipawn score into a 0 to 100 winning chance for that player
    return 50 + 50 * (2 / (1 + math.exp(-0.00368208 * centipawns)) - 1)


def format_score(score):
    # "+0.54" for a normal eval, "#3" for mate in 3, "#-3" for getting mated in 3
    if score.is_mate():
        moves = score.mate()
        return f"#{moves}" if moves > 0 else f"#-{-moves}"
    return f"{score.score() / 100:+.2f}"


def move_label(board, san):
    # Adds the move number: "14. Qc2" for White, "14... Bd6" for Black
    if board.turn == chess.WHITE:
        return f"{board.fullmove_number}. {san}"
    return f"{board.fullmove_number}... {san}"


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
            results.append(f"{describe(board, square)} (attacked and undefended)")
            continue

        cheapest = min(attackers, key=lambda sq: attacker_cost(board, sq))
        if attacker_cost(board, cheapest) < PIECE_VALUES[piece.piece_type]:
            results.append(f"{describe(board, square)} (attacked by the cheaper {describe(board, cheapest)})")
    return results


def pinned_pieces(board, color):
    # Pieces of `color` that cannot move off the line to their own king (absolute pins only)
    results = []
    king = board.king(color)
    if king is None:
        return results

    for square, piece in board.piece_map().items():
        if piece.color != color or piece.piece_type == chess.KING or not board.is_pinned(color, square):
            continue
        # board.pin() gives the whole line through the king; the pinner is the enemy piece on that
        # line with nothing but our pinned piece between it and the king
        for pinner in chess.SquareSet(board.pin(color, square)):
            is_enemy = board.color_at(pinner) == (not color)
            only_our_piece_between = board.occupied & chess.between(king, pinner) == chess.BB_SQUARES[square]
            if is_enemy and only_our_piece_between:
                results.append(f"{describe(board, square)} is pinned to its king by the {describe(board, pinner)}")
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


def line_facts(root, pv, plies):
    # Play the first `plies` half-moves of an engine line and note what happens along the way
    board = root.copy(stack=False)
    side = root.turn
    facts = []
    last_move_was_capture = False

    for move in pv[:plies]:
        label = move_label(board, board.san(move))  # SAN must be computed before the move is pushed
        captured = chess.PAWN if board.is_en_passant(move) else board.piece_type_at(move.to_square)
        board.push(move)

        events = []
        if captured:
            events.append(f"captures a {chess.piece_name(captured)}")
        if move.promotion:
            events.append(f"promotes to a {chess.piece_name(move.promotion)}")
        if board.is_checkmate():
            events.append("checkmate")
        elif board.is_check():
            events.append("check")

        forked = fork_targets(board, move.to_square)
        if forked:
            events.append("attacks " + " and ".join(describe(board, t) for t in forked) + " at once (fork)")

        if events:
            facts.append(f"{label}: {', '.join(events)}")
        last_move_was_capture = bool(captured)

    # Material balance at the end of the shown moves, from the side to move's point of view
    change = material_edge(board, side) - material_edge(root, side)
    if change == 0:
        summary = "After these moves: material is unchanged"
    else:
        verb = "wins" if change > 0 else "loses"
        summary = f"After these moves: {color_name(side)} {verb} {abs(change)} point{'s' if abs(change) != 1 else ''} of material"

    # If the line stops in the middle of an exchange, the count and the end position are unreliable
    if last_move_was_capture and not board.is_game_over():
        facts.append(summary + " (the line stops mid-exchange, so this count may not be final)")
        return facts
    facts.append(summary)

    # Hanging pieces (not pawns, which are too noisy here) and pins in the end position
    for color in (not side, side):
        facts += [f"Then hanging: {h}" for h in hanging_pieces(board, color, include_pawns=False)]
    for color in chess.COLORS:
        facts += [f"Then pinned: {p}" for p in pinned_pieces(board, color)]
    return facts


def play_out(board, pv, min_plies, max_plies):
    # Play at least min_plies half-moves, then keep going while captures continue,
    # so material is counted after the exchange and not in the middle of it
    after = board.copy(stack=False)
    line = []
    for move in pv[:max_plies]:
        if len(line) >= min_plies and not after.is_capture(move):
            break
        after.push(move)
        line.append(move)
    return after, line


def points(n):
    return f"{n} point{'s' if n != 1 else ''}"


def material_text(n):
    if n > 0:
        return f"wins {points(n)}"
    if n < 0:
        return f"loses {points(-n)}"
    return "keeps material level"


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
    for info in engine.analyse(board, chess.engine.Limit(depth=depth), multipv=len(moves), root_moves=moves):
        pv = info.get("pv", [])
        if not pv:
            continue
        after, line = play_out(board, pv, 1, 8)  # the capture plus any recaptures
        score = info["score"].pov(side)
        results.append({
            "move": board.san(pv[0]),
            "capture": board.is_capture(pv[0]),
            "check": board.gives_check(pv[0]),
            "victim_value": victim_value(pv[0]),
            "line": board.variation_san(line),
            "material": material_edge(after, side) - material_edge(board, side),
            "eval_white": format_score(info["score"].white()),
            "drop": round(best_win - win_percent(score.score(mate_score=MATE_CP)), 1),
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

    info = engine.analyse(passed, chess.engine.Limit(depth=min(depth, THREAT_DEPTH)))
    if not info.get("pv"):
        return None

    opponent = passed.turn
    after, line = play_out(passed, info["pv"], THREAT_MIN_PLIES, THREAT_MAX_PLIES)
    gained = material_edge(after, opponent) - material_edge(passed, opponent)
    score = info["score"].pov(opponent)

    if score.is_mate() and score.mate() > 0:
        result = f"mates in {score.mate()}"
    elif gained >= THREAT_MIN_MATERIAL:
        result = f"wins {gained} point{'s' if gained != 1 else ''} of material"
    else:
        result = None

    return {
        "move": passed.san(line[0]),
        "line": passed.variation_san(line),
        "uci": [m.uci() for m in line],
        "result": result,
    }


def open_engine(threads=SINGLE_THREADS, hash_mb=SINGLE_HASH_MB):
    if not STOCKFISH_PATH:
        sys.exit("Stockfish not found. Install it with: brew install stockfish")
    engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)
    engine.configure({"Threads": threads, "Hash": hash_mb})
    return engine


def build_sheet(engine, fen, depth=DEFAULT_DEPTH, lines=DEFAULT_LINES, plies=DEFAULT_PLIES, themes=None):
    # Collects every fact as structured data. render_sheet() turns it into text.
    board = checked_board(fen)
    side = board.turn

    sheet = {
        "fen": board.fen(),
        "side_to_move": color_name(side),
        "phase": game_phase(board),
        "material": {"white": material(board, chess.WHITE), "black": material(board, chess.BLACK)},
        "pieces": {"White": piece_list(board, chess.WHITE), "Black": piece_list(board, chess.BLACK)},
        "in_check": board.is_check(),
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
        "concepts": concepts(board),
        "themes": themes or [],  # optional tags, for example from the Lichess puzzle database
    }

    # Nothing to analyse in a finished game
    outcome = board.outcome()
    if outcome:
        sheet["game_over"] = outcome.termination.name.lower().replace("_", " ")
        return sheet

    # Main analysis: the top `lines` moves, each with its continuation
    for info in engine.analyse(board, chess.engine.Limit(depth=depth), multipv=lines):
        pv = info.get("pv", [])
        if not pv:
            continue
        score_for_side = info["score"].pov(side)
        sheet["lines"].append({
            "move": board.san(pv[0]),
            "san": board.variation_san(pv[:plies]),
            "uci": [m.uci() for m in pv],
            "eval_white": format_score(info["score"].white()),
            "eval_side_to_move": format_score(score_for_side),
            "mate_in": score_for_side.mate(),  # positive: side to move mates; negative: gets mated; None: no mate
            "win_percent": round(win_percent(score_for_side.score(mate_score=MATE_CP)), 1),
            "facts": line_facts(board, pv, plies),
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


def check_move(engine, sheet, move_text, depth=DEFAULT_DEPTH, plies=DEFAULT_PLIES):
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

    info = engine.analyse(board, chess.engine.Limit(depth=depth), root_moves=[move])
    pv = info.get("pv") or [move]
    best = sheet["lines"][0]
    score = info["score"].pov(board.turn)
    drop = max(0.0, round(best["win_percent"] - win_percent(score.score(mate_score=MATE_CP)), 1))

    if drop < GAP_SMALL:
        verdict = "about as good as line 1"
    elif drop < INACCURACY:
        verdict = "a little worse than line 1"
    else:
        kind = move_kind(drop)
        verdict = f"worse than line 1, {'an' if kind == 'inaccuracy' else 'a'} {kind}"
    out = [f"Move check: {move_label(board, board.san(move))} ({format_score(info['score'].white())}, against "
           f"{best['eval_white']} for line 1, {best['move']}): {drop} win% points worse, {verdict}",
           f"Engine line: {board.variation_san(pv[:plies])}"]
    out += [f"   - {fact}" for fact in line_facts(board, pv, plies)]
    return "\n".join(out)


GAP_TEXT = {
    "small": "small: the top moves are close, do not overstate the difference",
    "moderate": "moderate: line 1 is clearly better but line 2 is playable",
    "large": "large: line 1 is much better, there should be a concrete reason",
}


def render_sheet(sheet):
    # Turns the structured sheet into the text the coach model will read
    white, black = sheet["material"]["white"], sheet["material"]["black"]
    if white == black:
        balance = "material is equal"
    else:
        balance = f"{'White' if white > black else 'Black'} is up {abs(white - black)}"

    out = [
        f"FEN: {sheet['fen']}",
        f"White: {sheet['pieces']['White']}",
        f"Black: {sheet['pieces']['Black']}",
        f"Side to move: {sheet['side_to_move']}",
        f"Phase: {sheet['phase']}",
        f"Material: White {white}, Black {black} ({balance})",
    ]

    if sheet["game_over"]:
        out.append(f"Game over: {sheet['game_over']}")
        return "\n".join(out)

    if sheet["in_check"]:
        out.append(f"{sheet['side_to_move']} is in check.")

    # Engine lines, each followed by what happens when it is played out.
    # "Line 1:" and not "1." so the model does not mistake the line number for a move number.
    out.append(f"Engine lines (Stockfish depth {sheet['depth']}, evals from White's view):")
    for i, line in enumerate(sheet["lines"], 1):
        out.append(f"Line {i}: {line['move']} ({line['eval_white']}): {line['san']}")
        out += [f"   - {fact}" for fact in line["facts"]]

    if sheet["gap_label"] == "only_mate":
        mate_in = sheet["lines"][0]["mate_in"]
        out.append(f"Gap between line 1 and line 2: only line 1 forces mate (mate in {mate_in}); line 2 does not")
    elif sheet["gap"] is not None:
        out.append(f"Gap between line 1 and line 2: {sheet['gap']} win% points ({GAP_TEXT[sheet['gap_label']]})")

    # What the opponent is threatening right now
    threat = sheet["threat"]
    opponent = "Black" if sheet["side_to_move"] == "White" else "White"
    if threat and threat["result"]:
        out.append(f"Threat: if {sheet['side_to_move']} passed, {opponent} would play {threat['move']}, "
                   f"which {threat['result']} ({threat['line']})")
    elif threat:
        out.append(f"Threat check: {opponent} has no direct threat to win material or mate")

    # Static facts about the current position
    for color, pieces in sheet["hanging"].items():
        if pieces:
            out.append(f"Hanging {color} pieces now: " + "; ".join(pieces))
    if sheet["pins"]:
        out.append("Pins now: " + "; ".join(sheet["pins"]))
    captures = [m for m in sheet["forcing"] if m["capture"]]
    if captures:
        out.append("Captures now: " + "; ".join(f"{m['move']} {material_text(m['material'])} ({m['line']})" for m in captures))
    elif sheet["lines"]:
        out.append("Captures now: none")

    tempting = sheet["tempting"]
    if tempting:
        out.append(f"Tempting but bad: {tempting['move']} ({tempting['eval_white']}, against {sheet['lines'][0]['eval_white']} "
                   f"for line 1): {tempting['line']}; {sheet['side_to_move']} {material_text(tempting['material'])}")

    if sheet["quiet"]:
        out.append("Quiet position: no captures that win material, no hanging pieces, no threats and no forced mate")

    out += render_concepts(sheet["concepts"], sheet["phase"])

    if sheet["themes"]:
        out.append("Puzzle themes: " + ", ".join(sheet["themes"]))

    return "\n".join(out)


def fact_sheet(fen, depth=DEFAULT_DEPTH, lines=DEFAULT_LINES, plies=DEFAULT_PLIES):
    # One-call version: opens Stockfish, builds the sheet, returns the text.
    # For many positions use run_batch() instead.
    with open_engine() as engine:
        return render_sheet(build_sheet(engine, fen, depth, lines, plies))


# Batch mode: each worker process keeps its own single-threaded engine for its whole life.
# Stockfish exits by itself when its worker process ends, so there is no explicit quit.
worker_engine = None


def start_worker():
    global worker_engine
    worker_engine = open_engine(WORKER_THREADS, WORKER_HASH_MB)


def worker_sheet(fen, depth, lines, plies):
    global worker_engine
    try:
        sheet = build_sheet(worker_engine, fen, depth, lines, plies)
        sheet["text"] = render_sheet(sheet)
        return sheet
    except Exception as e:
        # Record the problem and keep the batch going; restart the engine if it died
        if isinstance(e, chess.engine.EngineTerminatedError):
            worker_engine = open_engine(WORKER_THREADS, WORKER_HASH_MB)
        return {"fen": fen, "error": f"{type(e).__name__}: {e}"}


def run_batch(input_path, output_path, workers=WORKERS, depth=DEFAULT_DEPTH, lines=DEFAULT_LINES, plies=DEFAULT_PLIES):
    with open(input_path) as f:
        fens = [line.strip() for line in f if line.strip()]

    job = partial(worker_sheet, depth=depth, lines=lines, plies=plies)
    errors = 0
    with Pool(workers, initializer=start_worker) as pool, open(output_path, "w") as out:
        for done, sheet in enumerate(pool.imap(job, fens, chunksize=4), 1):
            out.write(json.dumps(sheet) + "\n")
            errors += "error" in sheet
            if done % 100 == 0 or done == len(fens):
                print(f"{done}/{len(fens)} positions, {errors} errors", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Print the Stockfish fact sheet for a chess position")
    parser.add_argument("--fen", default=chess.STARTING_FEN, help="position in FEN (default: starting position)")
    parser.add_argument("--depth", type=int, default=DEFAULT_DEPTH, help=f"Stockfish search depth (default {DEFAULT_DEPTH})")
    parser.add_argument("--lines", type=int, default=DEFAULT_LINES, help=f"number of candidate moves (default {DEFAULT_LINES})")
    parser.add_argument("--plies", type=int, default=DEFAULT_PLIES, help=f"half-moves shown per line (default {DEFAULT_PLIES})")
    parser.add_argument("--input", help="batch mode: text file with one FEN per line")
    parser.add_argument("--output", default="sheets.jsonl", help="batch mode: output JSONL file (default sheets.jsonl)")
    parser.add_argument("--workers", type=int, default=WORKERS, help=f"batch mode: parallel engines (default {WORKERS})")
    parser.add_argument("--move", help="also run the check_move tool on this move (SAN)")
    args = parser.parse_args()

    if args.input:
        run_batch(args.input, args.output, args.workers, args.depth, args.lines, args.plies)
        return

    # Check the FEN before starting the engine, so mistakes give a clear message
    try:
        checked_board(args.fen)
    except ValueError as e:
        parser.error(f"invalid FEN: {e}")
    if not args.move:
        print(fact_sheet(args.fen, args.depth, args.lines, args.plies))
        return
    with open_engine() as engine:
        sheet = build_sheet(engine, args.fen, args.depth, args.lines, args.plies)
        print(render_sheet(sheet) + "\n\n" + check_move(engine, sheet, args.move, args.depth, args.plies))


if __name__ == "__main__":
    main()