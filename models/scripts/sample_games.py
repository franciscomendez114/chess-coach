# Samples real games and positions from the Lichess game database, so the coach also sees quiet positions,
# not only puzzles where a tactic always exists.
#
# Streams one monthly dump (CC0 PGN, .zst) straight from database.lichess.org and stops once every rating band
# is full, so the 30 GB file is never stored. Only games that Lichess already analysed (they carry [%eval]) are
# kept, so game sheets need no extra Stockfish run for the eval of every move.
#   python sample_games.py
#   python sample_games.py --games 100     (quick test)
#
# Writes to data/processed/games/:
#   games.jsonl           training games: headers plus the full PGN with evals and clocks
#   positions.jsonl       1 or 2 positions per training game, from different phases when possible
#   positions.txt         the same FENs, one per line (input for fact_sheet.py --input)
#   eval_games.jsonl, eval_positions.jsonl, eval_positions.txt   held-out games and their positions

import argparse
import io
import json
import random
import re
import urllib.request
from pathlib import Path

import chess
import chess.pgn
import zstandard

from fact_sheet import game_phase

DUMP_URL = "https://database.lichess.org/standard/lichess_db_standard_rated_2026-11.pgn.zst"
OUTPUT_DIR = Path(__file__).parents[1] / "data" / "processed" / "games"

TRAIN_GAMES = 50_000
EVAL_GAMES = 200
SEED = 0

# Bands by the average rating of the two players, filled equally
RATING_BANDS = [1000, 1300, 1600, 1900, 2400]

MIN_SECONDS = 180  # Lichess speed estimate (base + 40 * increment): 180 and up is blitz, rapid or classical
MIN_PLIES = 40     # at least 20 full moves
SKIP_PLIES = 10    # the first 5 moves are mostly memorised opening theory
POSITIONS_PER_GAME = 2

TERMINATIONS = {"Normal", "Time forfeit"}  # drops abandoned games and rules infractions


def raw_games(url):
    # Yields (headers, movetext) for each game without parsing the moves, so millions of games stream fast
    response = urllib.request.urlopen(url)
    text = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(response), encoding="utf-8")
    headers, movetext = {}, []
    for line in text:
        if line.startswith("["):
            if movetext:
                yield headers, "".join(movetext)
                headers, movetext = {}, []
            match = re.match(r'\[(\w+) "(.*)"\]', line)
            if match:
                headers[match.group(1)] = match.group(2)
        elif line.strip():
            movetext.append(line)
    if movetext:
        yield headers, "".join(movetext)


def estimated_seconds(time_control):
    # "180+2" -> 180 + 40 * 2; correspondence games have "-"
    if "+" not in time_control:
        return 0
    base, increment = time_control.split("+")
    return int(base) + 40 * int(increment)


def rating_band(headers):
    try:
        white, black = int(headers["WhiteElo"]), int(headers["BlackElo"])
    except (KeyError, ValueError):
        return None
    if not (RATING_BANDS[0] <= white <= RATING_BANDS[-1] and RATING_BANDS[0] <= black <= RATING_BANDS[-1]):
        return None
    average = (white + black) / 2
    for low, high in zip(RATING_BANDS, RATING_BANDS[1:]):
        if low <= average < high:
            return f"{low}-{high}"
    return f"{RATING_BANDS[-2]}-{RATING_BANDS[-1]}"


def keep(headers, movetext):
    # Cheap text checks first; the moves are only parsed for games that pass
    return ("%eval" in movetext
            and headers.get("Termination") in TERMINATIONS
            and estimated_seconds(headers.get("TimeControl", "-")) >= MIN_SECONDS)


def to_game(headers, movetext):
    game = chess.pgn.read_game(io.StringIO(movetext))
    plies = list(game.mainline())
    if len(plies) < MIN_PLIES:
        return None
    return {
        "id": headers["Site"].rsplit("/", 1)[-1],
        "white": headers.get("White"),
        "black": headers.get("Black"),
        "white_elo": int(headers["WhiteElo"]),
        "black_elo": int(headers["BlackElo"]),
        "time_control": headers["TimeControl"],
        "eco": headers.get("ECO"),
        "opening": headers.get("Opening"),
        "result": headers.get("Result"),
        "termination": headers.get("Termination"),
        "plies": len(plies),
        "pgn": "".join(f'[{key} "{value}"]\n' for key, value in headers.items()) + "\n" + movetext.strip(),
    }, game


def sample_positions(game_row, game, rng, phase_counts):
    # The position before each move from SKIP_PLIES on, grouped by phase.
    # Almost every game has an opening and a middlegame but fewer reach an endgame,
    # so each game gives its positions from the phases picked least so far.
    by_phase = {}
    board = game.board()
    for ply, move in enumerate(game.mainline_moves()):
        if ply >= SKIP_PLIES:
            by_phase.setdefault(game_phase(board), []).append((ply, board.fen(), board.san(move)))
        board.push(move)

    phases = sorted(by_phase, key=lambda p: (phase_counts.get(p, 0), rng.random()))[:POSITIONS_PER_GAME]
    rows = []
    for phase in phases:
        phase_counts[phase] = phase_counts.get(phase, 0) + 1
        ply, fen, next_move = rng.choice(by_phase[phase])
        rows.append({
            "id": f"game_{game_row['id']}_{ply}",
            "source": "game",
            "game_id": game_row["id"],
            "ply": ply,
            "fen": fen,
            "phase": phase,
            "move_played": next_move,  # what the player actually chose here
            "white_elo": game_row["white_elo"],
            "black_elo": game_row["black_elo"],
            "time_control": game_row["time_control"],
        })
    return rows


def write_jsonl(rows, name):
    with open(OUTPUT_DIR / f"{name}.jsonl", "w") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=TRAIN_GAMES, help="training games to collect")
    args = parser.parse_args()

    rng = random.Random(SEED)
    bands = [f"{low}-{high}" for low, high in zip(RATING_BANDS, RATING_BANDS[1:])]
    per_band = -(-(args.games + EVAL_GAMES) // len(bands))  # rounded up
    collected = {band: [] for band in bands}

    seen = 0
    for headers, movetext in raw_games(DUMP_URL):
        seen += 1
        if seen % 500_000 == 0:
            print(f"{seen:,} games read, kept per band: " + ", ".join(f"{b} {len(g):,}" for b, g in collected.items()))
        band = rating_band(headers)
        if band is None or len(collected[band]) >= per_band or not keep(headers, movetext):
            continue
        parsed = to_game(headers, movetext)
        if parsed:
            collected[band].append(parsed)
        if all(len(games) >= per_band for games in collected.values()):
            break
    print(f"Read {seen:,} games")

    # Shuffle, then take the eval games evenly from every band before the training games
    for games in collected.values():
        rng.shuffle(games)
    eval_per_band = EVAL_GAMES // len(bands)
    splits = {
        "eval": [g for games in collected.values() for g in games[:eval_per_band]],
        "train": [g for games in collected.values() for g in games[eval_per_band:]],
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for split, games in splits.items():
        rng.shuffle(games)
        prefix = "eval_" if split == "eval" else ""
        phases = {}
        positions = [p for row, game in games for p in sample_positions(row, game, rng, phases)]
        write_jsonl([row for row, _ in games], f"{prefix}games")
        write_jsonl(positions, f"{prefix}positions")
        with open(OUTPUT_DIR / f"{prefix}positions.txt", "w") as f:
            f.writelines(p["fen"] + "\n" for p in positions)
        print(f"{split}: {len(games):,} games, {len(positions):,} positions, phases {phases}")

    # Sanity check: no game appears in both splits
    assert not {r["id"] for r, _ in splits["eval"]} & {r["id"] for r, _ in splits["train"]}


if __name__ == "__main__":
    main()
