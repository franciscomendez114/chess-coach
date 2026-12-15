# Pick a balanced training subset from the full factual Q&A file.
#
# The full file is very uneven: "Is Black in check?" is answered "No" 98% of the time,
# and only 2% of the positions are openings. Sampled at random, the model would learn
# "always say No" and barely see an opening. So we split the rows evenly, level by level:
#
#   1. question type   (check, pins, material, ...)
#   2. answer kind     (first word of the answer: Yes / No / None / The ...)
#   3. game phase      (opening / middlegame / endgame)
#   4. rating band     (puzzle difficulty)
#
# When a group is too small for its even share (there are only ~2K openings), it gives
# all it has and the rest is shared among the other groups.
#
# Usage (from models/training/):
#   python make_subset.py

import json
import random
from collections import defaultdict

QA_PATH = "../data/processed/puzzles/positions_factual_qa.jsonl"
POSITIONS_PATH = "../data/processed/puzzles/positions.jsonl"
OUTPUT_PATH = "../data/processed/puzzles/positions_factual_qa_20k.jsonl"

SUBSET_SIZE = 20_000
SEED = 0

# Same bands as sample_puzzles.py
RATING_BANDS = [0, 1000, 1400, 1800, 2200, 4000]

rng = random.Random(SEED)


def rating_band(rating):
    for low, high in zip(RATING_BANDS, RATING_BANDS[1:]):
        if low <= rating < high:
            return f"{low}-{high}"


def phase(row):
    # The fact sheet in the user message has a line like "Phase: endgame"
    for line in row["messages"][1]["content"].splitlines():
        if line.startswith("Phase: "):
            return line.removeprefix("Phase: ")


def answer_kind(row):
    return row["messages"][-1]["content"].split()[0].strip(",.")


def balanced_sample(rows, n, keys):
    # Split rows into groups by the first key, give each group an even share of n,
    # then repeat inside each group with the remaining keys.
    if not keys:
        return rng.sample(rows, n)

    groups = defaultdict(list)
    for row in rows:
        groups[row[keys[0]]].append(row)

    # Smallest groups first, so whatever they cannot fill is passed on to the bigger ones
    picked = []
    remaining = n
    ordered = sorted(groups.values(), key=len)
    for i, group in enumerate(ordered):
        share = min(len(group), remaining // (len(ordered) - i))
        picked += balanced_sample(group, share, keys[1:])
        remaining -= share
    return picked


def print_counts(rows, key):
    counts = defaultdict(int)
    for row in rows:
        counts[row[key]] += 1
    print(f"\n{key}:")
    for value, count in sorted(counts.items()):
        print(f"  {value:<22} {count:>6}  ({count / len(rows):.0%})")


def main():
    ratings = {}
    with open(POSITIONS_PATH) as f:
        for line in f:
            position = json.loads(line)
            ratings[position["fen"]] = position["rating"]

    # Tag every row with the values we balance on
    rows = []
    with open(QA_PATH) as f:
        for line in f:
            row = json.loads(line)
            row["kind"] = answer_kind(row)
            row["phase"] = phase(row)
            row["band"] = rating_band(ratings[row["fen"]])
            rows.append(row)
    print(f"Loaded {len(rows)} rows")

    subset = balanced_sample(rows, SUBSET_SIZE, ["type", "kind", "phase", "band"])
    rng.shuffle(subset)

    for key in ["type", "phase", "band"]:
        print_counts(subset, key)
    print(f"\nDistinct positions: {len({row['fen'] for row in subset})}")

    # Keep the same columns as the full file; the tags were only for sampling
    with open(OUTPUT_PATH, "w") as f:
        for row in subset:
            out = {"type": row["type"], "fen": row["fen"], "messages": row["messages"]}
            f.write(json.dumps(out) + "\n")
    print(f"Saved {len(subset)} rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
