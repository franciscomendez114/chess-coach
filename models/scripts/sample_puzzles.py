# Samples positions from the Lichess puzzle database for the fact sheet pipeline.
#
# The puzzles come from Kaggle (lichess/chess-puzzles, about 6M puzzles). The first run downloads them
# with kagglehub into data/raw/chess-puzzles; later runs reuse that copy.
#   pip install -U kagglehub   (output_dir needs a recent version)
#   python sample_puzzles.py
#
# Writes to data/:
#   positions.jsonl       training positions with puzzle metadata
#   positions.txt         the same FENs, one per line, same order (input for fact_sheet.py --input)
#   eval_positions.jsonl  held-out positions; their games never appear in the training set
#   eval_positions.txt

import glob
import json
import os
import sys

import chess
import kagglehub
import pandas as pd
from pathlib import Path

KAGGLE_DATASET = "lichess/chess-puzzles"
DOWNLOAD_DIR = Path(__file__).parents[1] / 'data' / 'raw' / 'chess-puzzles'  # where the raw puzzle file is saved
OUTPUT_DIR = Path(__file__).parents[1] / 'data' / 'processed' / 'puzzles'  # where the sampled positions are written

TRAIN_SIZE = 100_000
EVAL_SIZE = 200
SEED = 0

# Quality filters: skip puzzles that few people played or that players disliked
MIN_PLAYS = 100
MIN_POPULARITY = 50  # Lichess popularity runs from -100 to 100

# Sample evenly across these puzzle rating bands, so beginner and expert puzzles are both covered
RATING_BANDS = [0, 1000, 1400, 1800, 2200, 4000]

COLUMNS = ["PuzzleId", "FEN", "Moves", "Rating", "Popularity", "NbPlays", "Themes", "GameId"]


def find_puzzle_file():
    # Skip the download if a puzzle file is already there, so reruns don't fetch it again
    folder = DOWNLOAD_DIR
    if not glob.glob(os.path.join(folder, "**", "*.*"), recursive=True):
        folder = kagglehub.dataset_download(KAGGLE_DATASET, output_dir=DOWNLOAD_DIR)
    files = [f for pattern in ("*.csv", "*.csv.zst", "*.parquet")
             for f in glob.glob(os.path.join(folder, "**", pattern), recursive=True)]
    if not files:
        sys.exit(f"No CSV or Parquet file found in {folder}: {os.listdir(folder)}")
    return max(files, key=os.path.getsize)  # the puzzle table is by far the biggest file


def read_puzzles(path):
    if path.endswith(".parquet"):
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path, usecols=lambda c: c in COLUMNS)
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        sys.exit(f"{path} is missing columns {sorted(missing)}; it has {list(df.columns)}")
    return df[COLUMNS]


def player_position(fen, moves):
    # The puzzle FEN is before the opponent's move; play that move to get the position the player faces
    board = chess.Board(fen)
    board.push_uci(moves[0])
    return board.fen()


def themes(value):
    # The CSV stores themes as one space-separated string, the Kaggle parquet as an array
    if isinstance(value, str):
        return value.split()
    return [] if value is None else list(value)


def to_row(puzzle):
    moves = puzzle.Moves.split()
    return {
        "id": f"puzzle_{puzzle.PuzzleId}",
        "source": "puzzle",
        "game_id": puzzle.game_id,
        "fen": player_position(puzzle.FEN, moves),
        "rating": int(puzzle.Rating),
        "themes": themes(puzzle.Themes),
        "solution_uci": moves[1:],
        "game_url": f"https://lichess.org/{puzzle.GameId}",
    }


def write(rows, name):
    with open(os.path.join(OUTPUT_DIR, f"{name}.jsonl"), "w") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)
    with open(os.path.join(OUTPUT_DIR, f"{name}.txt"), "w") as f:
        f.writelines(row["fen"] + "\n" for row in rows)


def sample_per_band(df, total, rng_seed):
    # Take the same number from each rating band (fewer if a band runs out)
    per_band = total // (len(RATING_BANDS) - 1)
    parts = [group.sample(min(per_band, len(group)), random_state=rng_seed)
             for _, group in df.groupby("band", observed=True)]
    return pd.concat(parts).sample(frac=1, random_state=rng_seed)  # shuffle so bands are mixed


def main():
    path = find_puzzle_file()
    print(f"Reading {path} ...")
    df = read_puzzles(path)
    print(f"{len(df):,} puzzles")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = df[(df.NbPlays >= MIN_PLAYS) & (df.Popularity >= MIN_POPULARITY)]
    print(f"{len(df):,} after quality filters")

    # One puzzle per game: puzzles from the same game look alike, and the eval split must not share games
    # GameId looks like "787zsVup/black#48"; the first 8 characters are the Lichess game id
    df = df.assign(game_id=df.GameId.str.extract(r"^(\w{8})", expand=False))
    df = df.dropna(subset=["game_id"]).sample(frac=1, random_state=SEED).drop_duplicates("game_id")
    df["band"] = pd.cut(df.Rating, RATING_BANDS, right=False)
    print(f"{len(df):,} after keeping one puzzle per game")

    # Pick the eval set first, then sample training positions from everything else
    eval_df = sample_per_band(df, EVAL_SIZE, SEED)
    train_df = sample_per_band(df.drop(eval_df.index), TRAIN_SIZE, SEED + 1)

    for name, part in (("eval_positions", eval_df), ("positions", train_df)):
        rows = [to_row(p) for p in part.itertuples()]
        write(rows, name)
        print(f"{name}: {len(rows):,} positions")
        print(part.band.value_counts().sort_index().to_string())

    # Sanity check: no game appears in both splits
    assert not set(eval_df.game_id) & set(train_df.game_id)


if __name__ == "__main__":
    main()