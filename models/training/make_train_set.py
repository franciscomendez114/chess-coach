# Training mix: the checked conversation rows (check_answers.py) plus a slice of the factual Q&A,
# so the model keeps reading the sheet exactly while it learns to explain and to call check_move.
#
#   python make_train_set.py
#
# Rows keep their own format (train.py reads both): conversation rows are prompt/completion/tools,
# factual rows are messages/tools.

import random

DATA = "../data/processed"
SEED = 0

# (path, how many rows to take; None means all). v3 sheets and teacher answers (Dec 21).
TRAIN_PARTS = [
    (f"{DATA}/conversations/train_conversations_v3_checked_rows.jsonl", None),
    (f"{DATA}/puzzles/positions_factual_qa.jsonl", 5_000),
    (f"{DATA}/games/game_factual_qa.jsonl", 5_000),
]
EVAL_PARTS = [
    (f"{DATA}/conversations/eval_conversations_v3_checked_rows.jsonl", None),
    (f"{DATA}/puzzles/eval_factual_qa.jsonl", 300),
    (f"{DATA}/games/eval_game_factual_qa.jsonl", 300),
]
OUTPUTS = {"train": f"{DATA}/v3_train.jsonl", "eval": f"{DATA}/v3_eval.jsonl"}


def take(path, n, rng):
    with open(path) as f:
        lines = f.readlines()
    return lines if n is None else rng.sample(lines, min(n, len(lines)))


def main():
    rng = random.Random(SEED)
    for split, parts in (("train", TRAIN_PARTS), ("eval", EVAL_PARTS)):
        rows = []
        for path, n in parts:
            taken = take(path, n, rng)
            print(f"{split}: {len(taken):>6,} rows from {path}")
            rows += taken
        rng.shuffle(rows)
        with open(OUTPUTS[split], "w") as f:
            f.writelines(rows)
        print(f"{split}: {len(rows):,} rows written to {OUTPUTS[split]}\n")


if __name__ == "__main__":
    main()
