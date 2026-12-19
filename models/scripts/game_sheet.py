# Game sheet: one game's PGN in, plain-text facts about the whole game out.
# The position sheet (fact_sheet.py) covers the board in front of the user; this covers the game around it,
# so the coach can answer "where did it go wrong?" without replaying the moves itself.
#
# Uses the [%eval] and [%clk] comments Lichess writes into analysed games. Stockfish only runs on the
# positions where a mistake was made, to find the better move.
#
# One game:
#   python game_sheet.py --game-id <lichess id>      (looked up in data/processed/games/games.jsonl)
#
# Many games (games JSONL from sample_games.py in, one JSON game sheet per line out, same order):
#   python game_sheet.py --input ../data/processed/games/games.jsonl --output ../data/processed/games/game_sheets.jsonl

import argparse
import io
import json
from multiprocessing import Pool

import chess
import chess.engine
import chess.pgn

from fact_sheet import (BLUNDER, INACCURACY, MATE_CP, MISTAKE, format_score, game_phase, move_kind, move_label,
                        open_engine, win_percent)

GAMES_PATH = "../data/processed/games/games.jsonl"
WORKERS = 12
BETTER_MOVE_DEPTH = 14

START_SCORE = chess.engine.PovScore(chess.engine.Cp(20), chess.WHITE)  # White's small edge before move 1

MISTAKES_SHOWN = 3       # per side, the costliest first
TIME_TROUBLE_SECONDS = 30


def speed(time_control):
    # Lichess speed names from base + 40 * increment
    base, increment = (int(x) for x in time_control.split("+"))
    seconds = base + 40 * increment
    if seconds < 180:
        return "bullet"
    if seconds < 480:
        return "blitz"
    if seconds < 1500:
        return "rapid"
    return "classical"


def score_text(score):
    # Like format_score, but a mate already on the board reads "checkmate" instead of "#-0"
    return "checkmate" if score.white().mate() == 0 else format_score(score.white())


def eval_words(score):
    # "about equal", "White is slightly better", ... from a White's-view PovScore
    white = score.white()
    if white.mate() == 0:
        return "checkmate"
    if white.is_mate():
        return f"{'White' if white.mate() > 0 else 'Black'} has a forced mate"
    cp = white.score()
    leader = "White" if cp > 0 else "Black"
    if abs(cp) < 50:
        return "about equal"
    if abs(cp) < 150:
        return f"{leader} is slightly better"
    if abs(cp) < 300:
        return f"{leader} is clearly better"
    return f"{leader} is winning"


def how_it_ended(game, board):
    result = game.headers["Result"]
    termination = game.headers.get("Termination", "")
    winner = {"1-0": "White", "0-1": "Black"}.get(result)

    if winner:
        if board.is_checkmate():
            how = "by checkmate"
        elif termination == "Time forfeit":
            how = "on time"
        else:
            how = "by resignation"
        return f"{winner} won {how}"

    if board.is_stalemate():
        return "Draw by stalemate"
    if board.is_insufficient_material():
        return "Draw, not enough material to checkmate"
    if termination == "Time forfeit":
        return "Draw: a flag fell but the other side had too little material to win"
    if board.is_repetition(3):
        return "Draw by repetition"
    return "Draw agreed"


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
        moves.append({
            "ply": len(moves),
            "fen": board.fen(),
            "mover": mover,
            "label": move_label(board, board.san(node.move)),
            "before": before,
            "after": after,
            "drop": drop,
            "clock": node.clock(),  # seconds left after the move, or None
        })
        board.push(node.move)
        moves[-1]["phase_after"] = game_phase(board)
        before = after
    return moves, board


def better_move(engine, fen):
    board = chess.Board(fen)
    info = engine.analyse(board, chess.engine.Limit(depth=BETTER_MOVE_DEPTH))
    pv = info.get("pv", [])
    if not pv:
        return None
    return {"move": move_label(board, board.san(pv[0])), "line": board.variation_san(pv[:4]),
            "eval_white": format_score(info["score"].white())}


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
    game = chess.pgn.read_game(io.StringIO(pgn))
    headers = game.headers
    moves, final_board = read_moves(game)
    ending = how_it_ended(game, final_board)
    winner = {"1-0": chess.WHITE, "0-1": chess.BLACK}.get(headers["Result"])

    sheet = {
        "id": headers["Site"].rsplit("/", 1)[-1],
        "white_elo": headers.get("WhiteElo"),
        "black_elo": headers.get("BlackElo"),
        "time_control": headers["TimeControl"],
        "speed": speed(headers["TimeControl"]),
        "opening": f"{headers.get('ECO', '')} {headers.get('Opening', '')}".strip(),
        "result": headers["Result"],
        "ending": ending,
        "full_moves": (len(moves) + 1) // 2,
        "phases": [{"phase": phase, "move": m["label"], "eval_white": score_text(m["after"]),
                    "words": eval_words(m["after"])} for phase, m in phase_evals(moves)],
        "counts": {},
        "mistakes": {},
        "turning_point": None,
        "time_trouble": {},
    }

    for color in chess.COLORS:
        name = "White" if color == chess.WHITE else "Black"
        own = [m for m in moves if m["mover"] == color]
        sheet["counts"][name] = {
            "inaccuracies": sum(INACCURACY <= m["drop"] < MISTAKE for m in own),
            "mistakes": sum(MISTAKE <= m["drop"] < BLUNDER for m in own),
            "blunders": sum(m["drop"] >= BLUNDER for m in own),
        }

        # The costliest mistakes and blunders, each with the engine's better move
        worst = sorted((m for m in own if m["drop"] >= MISTAKE), key=lambda m: -m["drop"])[:MISTAKES_SHOWN]
        sheet["mistakes"][name] = [{
            "ply": m["ply"],
            "move": m["label"],
            "kind": move_kind(m["drop"]),
            "drop": round(m["drop"], 1),
            "eval_before": score_text(m["before"]),
            "eval_after": score_text(m["after"]),
            "better": better_move(engine, m["fen"]),
        } for m in sorted(worst, key=lambda m: m["ply"])]

        # First move played with under TIME_TROUBLE_SECONDS left, and how many mistakes came after it
        low = next((m for m in own if m["clock"] is not None and m["clock"] < TIME_TROUBLE_SECONDS), None)
        if low:
            later = sum(m["drop"] >= MISTAKE for m in own if m["ply"] >= low["ply"])
            sheet["time_trouble"][name] = {"move": low["label"], "mistakes_after": later}

    point = turning_point(moves, winner)
    if point:
        sheet["turning_point"] = {"move": point["label"], "by": "White" if point["mover"] == chess.WHITE else "Black",
                                  "eval_after": score_text(point["after"])}
    return sheet


def render_game_sheet(sheet):
    out = [
        f"Game: White ({sheet['white_elo']}) vs Black ({sheet['black_elo']}), {sheet['speed']} {sheet['time_control']}",
        f"Opening: {sheet['opening']}",
        f"Result: {sheet['result']}, {sheet['ending']} after {sheet['full_moves']} moves",
        "Evaluation over the game (from White's view):",
    ]
    for p in sheet["phases"]:
        evaluation = p["words"] if p["words"] == "checkmate" else f"{p['eval_white']}, {p['words']}"
        out.append(f"   - End of the {p['phase']} ({p['move']}): {evaluation}")

    for name in ("White", "Black"):
        c = sheet["counts"][name]
        out.append(f"{name}: inaccuracies {c['inaccuracies']}, mistakes {c['mistakes']}, blunders {c['blunders']}")
        for m in sheet["mistakes"][name]:
            text = f"   - {m['move']} ({m['kind']}): eval {m['eval_before']} -> {m['eval_after']}"
            if m["better"]:
                text += f"; better was {m['better']['move']} ({m['better']['eval_white']}): {m['better']['line']}"
            out.append(text)

    point = sheet["turning_point"]
    if point:
        out.append(f"Turning point: after {point['move']} by {point['by']} ({point['eval_after']}), "
                   f"the winner stayed clearly better to the end")
    elif sheet["result"] != "1/2-1/2":
        out.append("Turning point: none, the winner was not clearly better at the end")

    for name, t in sheet["time_trouble"].items():
        out.append(f"Time trouble: {name} had under {TIME_TROUBLE_SECONDS} seconds from {t['move']} on, "
                   f"and made {t['mistakes_after']} mistakes or blunders after that")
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


def run_batch(input_path, output_path):
    with open(input_path) as f:
        rows = [json.loads(line) for line in f]
    errors = 0
    with Pool(WORKERS, initializer=start_worker) as pool, open(output_path, "w") as out:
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
    args = parser.parse_args()

    if args.input:
        run_batch(args.input, args.output)
        return

    with open(GAMES_PATH) as f:
        rows = [json.loads(line) for line in f]
    row = next((r for r in rows if r["id"] == args.game_id), rows[0])
    print(clean_pgn(row["pgn"]), "\n")
    with open_engine() as engine:
        print(render_game_sheet(build_game_sheet(engine, row["pgn"])))


if __name__ == "__main__":
    main()
