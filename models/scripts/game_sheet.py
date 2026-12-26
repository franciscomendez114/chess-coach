# Game sheet: one game's PGN in, plain-text facts about the whole game out.
# The position sheet (fact_sheet.py) covers the board in front of the user; this covers the game around it,
# so the coach can answer "where did it go wrong?" without replaying the moves itself.
#
# Uses the [%eval] and [%clk] comments Lichess writes into analysed games, so Stockfish only runs on the
# positions where a mistake was made, to find the better move. A game without evals (every Chess.com game)
# first gets them from add_evals().
#
# One game:
#   python game_sheet.py --game-id <lichess id>      (looked up in data/processed/games/games.jsonl)
#
# Many games (games JSONL from sample_games.py in, one JSON game sheet per line out, same order):
#   python game_sheet.py --input ../data/processed/games/games.jsonl --output ../data/processed/games/game_sheets.jsonl

import argparse
import io
import json
import re
from multiprocessing import Pool

import chess
import chess.engine
import chess.pgn

from fact_sheet import (BLUNDER, INACCURACY, MATE_CP, MAX_SECONDS, MISTAKE, eval_text, eval_words,
                        format_score, game_phase, line_brief, move_kind, move_label, open_engine, win_percent)

GAMES_PATH = "../data/processed/games/games.jsonl"
WORKERS = 12
EVAL_DEPTH = 14          # every position of a game that comes without evals
BETTER_MOVE_DEPTH = 16   # the better move and the punishing reply for each listed mistake
LINE_MIN_PLIES, LINE_MAX_PLIES = 4, 8  # then more while captures continue, so the material is counted after them

START_SCORE = chess.engine.PovScore(chess.engine.Cp(20), chess.WHITE)  # White's small edge before move 1

MISTAKES_SHOWN = 3       # per side, the costliest first
TIME_TROUBLE_SECONDS = 30
CHECKPOINT_MOVES = 10    # the eval every 10 moves, so the course of the game is a lookup


def speed(time_control):
    # (Lichess speed name from base + 40 * increment, the time control as the sheet writes it).
    # Chess.com leaves out a zero increment ("600") and writes daily games as moves/seconds ("1/259200").
    if "/" in time_control:
        days = int(time_control.split("/")[1]) // 86400
        return "daily", f"{plural(days, 'day', 'days')} per move"
    if not re.fullmatch(r"\d+(\+\d+)?", time_control):
        return "unknown time control", ""
    base, increment = (int(x) for x in time_control.split("+")) if "+" in time_control else (int(time_control), 0)
    seconds = base + 40 * increment
    name = "bullet" if seconds < 180 else "blitz" if seconds < 480 else "rapid" if seconds < 1500 else "classical"
    return name, f"{base}+{increment}"


def opening_name(headers):
    # Chess.com has no Opening header, only a link such as .../openings/Four-Knights-Game-Glek-Variation-4...Bb4-5.Bg2
    name = headers.get("Opening")
    if not name:
        name = re.sub(r"(-|\.\.\.)\d+\..*", "", headers.get("ECOUrl", "").rsplit("/", 1)[-1]).replace("-", " ")
    return f"{headers.get('ECO', '')} {name}".strip() or "unknown"


def score_text(score):
    # Like format_score, but a mate already on the board reads "checkmate" instead of "#-0"
    return "checkmate" if score.white().mate() == 0 else format_score(score.white())


def score_words(score):
    # "+0.06, about equal" from a PovScore
    return eval_text(score.white())


def how_it_ended(game, board):
    result = game.headers["Result"]
    # Lichess writes "Time forfeit"; Chess.com "<name> won on time" or "Game drawn by timeout vs insufficient material"
    termination = game.headers.get("Termination", "")
    on_time = termination == "Time forfeit" or termination.endswith(" on time") or "drawn by timeout" in termination
    winner = {"1-0": "White", "0-1": "Black"}.get(result)

    if winner:
        if board.is_checkmate():
            how = "by checkmate"
        elif on_time:
            how = "on time"
        elif termination.endswith("abandoned"):
            how = "because the opponent left the game"
        else:
            how = "by resignation"
        return f"{winner} won {how}"

    if board.is_stalemate():
        return "Draw by stalemate"
    if board.is_insufficient_material():
        return "Draw, not enough material to checkmate"
    if on_time:
        return "Draw: a flag fell but the other side had too little material to win"
    if board.is_repetition(3):
        return "Draw by repetition"
    if board.is_fifty_moves():
        return "Draw by the fifty-move rule"
    return "Draw agreed"


def add_evals(engine, pgn):
    # The game with an [%eval] after every move, as Lichess writes them. A game that has evals comes back as it is.
    game = chess.pgn.read_game(io.StringIO(pgn))
    if any(node.eval() for node in game.mainline()):
        return pgn
    for node in game.mainline():
        board = node.board()
        if board.is_checkmate():
            continue  # read_moves() knows this one, and a finished mate has no eval
        if board.is_game_over():
            node.set_eval(chess.engine.PovScore(chess.engine.Cp(0), chess.WHITE))
            continue
        info = engine.analyse(board, chess.engine.Limit(depth=EVAL_DEPTH, time=MAX_SECONDS))
        node.set_eval(info["score"], EVAL_DEPTH)
    return str(game)


def read_moves(game):
    # One entry per half-move: the position before it, the move, and the evals before and after
    moves = []
    board = game.board()
    before = START_SCORE
    for node in game.mainline():
        mover = board.turn
        after = node.eval()
        if after is None:
            # Lichess leaves out the eval after the final checkmate; otherwise keep the last known eval
            after = chess.engine.PovScore(chess.engine.MateGiven, mover) if node.board().is_checkmate() else before
        drop = (win_percent(before.pov(mover).score(mate_score=MATE_CP))
                - win_percent(after.pov(mover).score(mate_score=MATE_CP)))
        captured = None
        if board.is_capture(node.move):
            captured = "pawn" if board.is_en_passant(node.move) else chess.piece_name(board.piece_type_at(node.move.to_square))
        moves.append({
            "ply": len(moves),
            "fen": board.fen(),
            "mover": mover,
            "label": move_label(board, board.san(node.move)),
            "captured": captured,
            "before": before,
            "after": after,
            "drop": drop,
            "clock": node.clock(),  # seconds left after the move, or None
        })
        board.push(node.move)
        moves[-1]["phase_after"] = game_phase(board)
        before = after
    return moves, board


def engine_line(engine, fen):
    # The engine's best move from a position, with the line, what its captures take and the net material
    board = chess.Board(fen)
    if board.is_game_over():
        return None
    info = engine.analyse(board, chess.engine.Limit(depth=BETTER_MOVE_DEPTH, time=MAX_SECONDS))
    pv = info.get("pv", [])
    if not pv:
        return None
    line, captures, net = line_brief(board, pv, LINE_MIN_PLIES, LINE_MAX_PLIES)
    return {"move": move_label(board, board.san(pv[0])), "line": line, "captures": captures, "net": net,
            "eval_white": format_score(info["score"].white()), "eval_text": eval_text(info["score"].white())}


def annotated_moves(moves):
    # The game's moves, each numbered, with what every capture took and our mistake labels:
    # "16... Bxe4 (takes pawn)", "11. Ne2 (blunder)". Without them the model guessed what captures took.
    out = []
    for m in moves:
        notes = [f"takes {m['captured']}"] if m["captured"] else []
        kind = move_kind(m["drop"])
        if kind:
            notes.append(kind)
        out.append(m["label"] + (f" ({'; '.join(notes)})" if notes else ""))
    return " ".join(out)


def turning_point(moves, winner):
    # The move after which the winner was clearly better (+1.5 or more) every move until the end
    if winner is None:
        return None
    clearly = [m["after"].pov(winner).score(mate_score=MATE_CP) >= 150 for m in moves]
    if not clearly[-1]:
        return None
    start = len(clearly) - 1
    while start > 0 and clearly[start - 1]:
        start -= 1
    return moves[start]


def phase_evals(moves):
    # The last move of each phase, with the eval after it
    last = {m["phase_after"]: m for m in moves}
    return [(phase, last[phase]) for phase in ("opening", "middlegame", "endgame") if phase in last]


def build_game_sheet(engine, pgn):
    # Needs a finished game with at least one move
    game = chess.pgn.read_game(io.StringIO(add_evals(engine, pgn)))
    headers = game.headers
    moves, final_board = read_moves(game)
    ending = how_it_ended(game, final_board)
    winner = {"1-0": chess.WHITE, "0-1": chess.BLACK}.get(headers["Result"])
    speed_name, time_control = speed(headers.get("TimeControl", ""))

    sheet = {
        "id": headers.get("Site", "").rsplit("/", 1)[-1],
        "white_elo": headers.get("WhiteElo", "unrated"),
        "black_elo": headers.get("BlackElo", "unrated"),
        "time_control": time_control,
        "speed": speed_name,
        "opening": opening_name(headers),
        "result": headers["Result"],
        "ending": ending,
        "full_moves": (len(moves) + 1) // 2,
        "phases": [{"phase": phase, "move": m["label"], "eval_white": score_text(m["after"]),
                    "words": eval_words(m["after"].white())} for phase, m in phase_evals(moves)],
        "checkpoints": [{"move": m["label"], "text": score_words(m["after"])}
                        for m in moves if m["mover"] == chess.BLACK and (m["ply"] + 1) % (2 * CHECKPOINT_MOVES) == 0],
        "counts": {},
        "mistakes": {},
        "inaccuracies": {},
        "turning_point": None,
        "time_trouble": {},
        "moves_text": annotated_moves(moves),
    }

    for color in chess.COLORS:
        name = "White" if color == chess.WHITE else "Black"
        own = [m for m in moves if m["mover"] == color]
        sheet["counts"][name] = {
            "inaccuracies": sum(INACCURACY <= m["drop"] < MISTAKE for m in own),
            "mistakes": sum(MISTAKE <= m["drop"] < BLUNDER for m in own),
            "blunders": sum(m["drop"] >= BLUNDER for m in own),
        }

        # The costliest mistakes and blunders, costliest first, each with the engine's better move and the
        # reply that punishes it, and what the opponent really played next
        worst = sorted((m for m in own if m["drop"] >= MISTAKE), key=lambda m: -m["drop"])[:MISTAKES_SHOWN]
        sheet["mistakes"][name] = []
        for m in worst:
            board = chess.Board(m["fen"])
            board.push_san(m["label"].split()[-1])
            reply = moves[m["ply"] + 1]["label"] if m["ply"] + 1 < len(moves) else None
            sheet["mistakes"][name].append({
                "ply": m["ply"],
                "move": m["label"],
                "kind": move_kind(m["drop"]),
                "drop": round(m["drop"], 1),
                "eval_before": score_text(m["before"]),
                "eval_after": score_text(m["after"]),
                "before_text": score_words(m["before"]),
                "after_text": score_words(m["after"]),
                "better": engine_line(engine, m["fen"]),
                "punish": engine_line(engine, board.fen()),
                "reply": reply,
            })
        sheet["inaccuracies"][name] = [{"move": m["label"], "drop": round(m["drop"], 1)}
                                       for m in own if INACCURACY <= m["drop"] < MISTAKE]

        # First move played with under TIME_TROUBLE_SECONDS left, and how many mistakes came after it.
        # In a Chess.com daily game the clock comments are the time spent on the move, not the time left.
        low = speed_name != "daily" and next((m for m in own if m["clock"] is not None and m["clock"] < TIME_TROUBLE_SECONDS), None)
        if low:
            later = sum(m["drop"] >= MISTAKE for m in own if m["ply"] >= low["ply"])
            sheet["time_trouble"][name] = {"move": low["label"], "mistakes_after": later}

    point = turning_point(moves, winner)
    if point:
        sheet["turning_point"] = {"move": point["label"], "by": "White" if point["mover"] == chess.WHITE else "Black",
                                  "eval_after": score_text(point["after"]), "after_text": score_words(point["after"]),
                                  "winner": "White" if winner == chess.WHITE else "Black"}
    return sheet


def plural(n, word, words):
    return f"{n} {word if n == 1 else words}"


def render_game_sheet(sheet):
    out = [
        f"Game: White ({sheet['white_elo']}) vs Black ({sheet['black_elo']}), {sheet['speed']} {sheet['time_control']}".rstrip(),
        f"Opening: {sheet['opening']}",
        f"Result: {sheet['result']}, {sheet['ending']} after {sheet['full_moves']} moves",
        "Evaluation over the game (+ is good for White, - for Black):",
    ]
    for p in sheet["phases"]:
        evaluation = p["words"] if p["words"] == "checkmate" else f"{p['eval_white']}, {p['words']}"
        out.append(f"   - End of the {p['phase']} ({p['move']}): {evaluation}")
    if sheet["checkpoints"]:
        out.append("   - Every 10 moves: " + "; ".join(f"after {c['move']}: {c['text']}" for c in sheet["checkpoints"]))

    out.append("Mistakes and blunders, costliest first (drop = how many win% points the move cost its player):")
    for name in ("White", "Black"):
        c = sheet["counts"][name]
        out.append(f"{name}: {plural(c['inaccuracies'], 'inaccuracy', 'inaccuracies')}, "
                   f"{plural(c['mistakes'], 'mistake', 'mistakes')}, {plural(c['blunders'], 'blunder', 'blunders')}")
        for i, m in enumerate(sheet["mistakes"][name]):
            biggest = f", {name}'s biggest" if i == 0 else ""
            out.append(f"   - {m['move']} ({m['kind']}{biggest}, drop {m['drop']}): eval {m['before_text']} -> {m['after_text']}")
            if m["better"]:
                b = m["better"]
                facts = "; ".join(b["captures"] + [b["net"]])
                out.append(f"      Instead, {name} could play {b['move']} ({b['eval_text']}): {b['line']}; {facts}")
            if m["punish"]:
                p = m["punish"]
                facts = "; ".join(p["captures"] + [p["net"]])
                out.append(f"      Why it was bad, the engine's best reply: {p['move']} ({p['eval_text']}): {p['line']}; {facts}")
                if m["reply"]:
                    played = "the engine's reply" if m["reply"].split()[-1] == p["move"].split()[-1] else "a different move"
                    out.append(f"      In the game the reply was {m['reply']} ({played})")
        if sheet["inaccuracies"][name]:
            out.append(f"   - {name}'s inaccuracies: " + ", ".join(f"{m['move']} (drop {m['drop']})" for m in sheet["inaccuracies"][name]))

    point = sheet["turning_point"]
    if point:
        out.append(f"Turning point: from {point['move']} ({point['by']}'s move, {point['after_text']}) on, "
                   f"{point['winner']} stayed clearly better (1.5 or more) to the end of the game")
    elif sheet["result"] != "1/2-1/2":
        out.append("Turning point: none, the winner was not clearly better at the end")

    for name, t in sheet["time_trouble"].items():
        out.append(f"Time trouble: {name} had under {TIME_TROUBLE_SECONDS} seconds from {t['move']} on, "
                   f"and made {plural(t['mistakes_after'], 'mistake or blunder', 'mistakes or blunders')} after that")
    out.append(f"Moves (with what each capture took, and the mistake labels above): {sheet['moves_text']}")
    return "\n".join(out)


def clean_pgn(pgn):
    # The moves only: no headers, evals, clocks or "??" marks, so the model cannot read Lichess's verdicts
    game = chess.pgn.read_game(io.StringIO(pgn))
    text = game.accept(chess.pgn.StringExporter(headers=False, variations=False, comments=False))
    return " ".join(text.split())  # one line instead of 80-column wrapping


# Batch mode: one engine per worker process, like fact_sheet.py
worker_engine = None


def start_worker():
    global worker_engine
    worker_engine = open_engine(1, 128)


def worker_game_sheet(row):
    try:
        sheet = build_game_sheet(worker_engine, row["pgn"])
        sheet["text"] = render_game_sheet(sheet)
        return sheet
    except Exception as e:
        return {"id": row["id"], "error": f"{type(e).__name__}: {e}"}


def run_batch(input_path, output_path, workers=WORKERS):
    with open(input_path) as f:
        rows = [json.loads(line) for line in f]
    errors = 0
    with Pool(workers, initializer=start_worker) as pool, open(output_path, "w") as out:
        for done, sheet in enumerate(pool.imap(worker_game_sheet, rows, chunksize=4), 1):
            out.write(json.dumps(sheet) + "\n")
            errors += "error" in sheet
            if done % 500 == 0 or done == len(rows):
                print(f"{done}/{len(rows)} games, {errors} errors", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Print the game sheet for an analysed Lichess game")
    parser.add_argument("--game-id", help="Lichess game id from games.jsonl")
    parser.add_argument("--input", help="batch mode: games JSONL from sample_games.py")
    parser.add_argument("--output", default="game_sheets.jsonl", help="batch mode: output JSONL")
    parser.add_argument("--workers", type=int, default=WORKERS, help=f"batch mode: parallel engines (default {WORKERS})")
    args = parser.parse_args()

    if args.input:
        run_batch(args.input, args.output, args.workers)
        return

    with open(GAMES_PATH) as f:
        rows = [json.loads(line) for line in f]
    row = next((r for r in rows if r["id"] == args.game_id), rows[0])
    print(clean_pgn(row["pgn"]), "\n")
    with open_engine() as engine:
        print(render_game_sheet(build_game_sheet(engine, row["pgn"])))


if __name__ == "__main__":
    main()
