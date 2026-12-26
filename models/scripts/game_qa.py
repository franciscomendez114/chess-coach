# Game + position Q&A: joins a game (its game sheet and moves) with one position from it (its fact sheet),
# the input the coach sidebar will send, and writes questions about either one, answered by code.
#
# Needs, in data/processed/games/ (or the eval_ versions with --eval):
#   games.jsonl, positions.jsonl            from sample_games.py
#   game_sheets.jsonl                       from game_sheet.py --input games.jsonl
#   positions_sheets.jsonl                  from fact_sheet.py --input positions.txt (same order as positions.jsonl)
#
#   python game_qa.py
#   python game_qa.py --eval
#
# Writes game_factual_qa.jsonl: chat rows like factual_qa.py, 3 questions per game.
# conversations.py reuses the question types and the blocks below for its game chats.

import argparse
import io
import json
import random
from pathlib import Path

import chess
import chess.pgn

from fact_sheet import TOOLS, a_or_an, move_kind
from factual_qa import QUESTION_TYPES, SYSTEM_PROMPT, join_and
from game_sheet import read_moves, score_words

GAMES_DIR = Path(__file__).parents[1] / "data" / "processed" / "games"
QUESTIONS_PER_GAME = 3
SEED = 0


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def missed_mate(m):
    # The mover had a forced mate before the move and not after it (a mate given counts as kept)
    before, after = m["before"].pov(m["mover"]).mate(), m["after"].pov(m["mover"]).mate()
    return before is not None and before > 0 and (after is None or after < 0)


def count_text(c):
    def plural(n, word, words):
        return f"{n} {word if n == 1 else words}"
    return join_and([plural(c["inaccuracies"], "inaccuracy", "inaccuracies"),
                     plural(c["mistakes"], "mistake", "mistakes"), plural(c["blunders"], "blunder", "blunders")])


# Each question type gets the game sheet, the position facts and who "I" am, and returns (question, answer)

def result(g, p, me, rng):
    question = rng.choice(["Who won this game?", "How did the game end?", "Did I win?"])
    answer = f"{g['ending']} after {g['full_moves']} moves."
    winner = {"1-0": "White", "0-1": "Black"}.get(g["result"])
    if winner:
        answer += " You won." if winner == me else " You lost."
    return question, answer


def opening(g, p, me, rng):
    question = rng.choice(["What opening was this?", "Which opening did we play?", "What was the opening called?"])
    return question, f"This was the {p['game']['opening']} ({p['game']['eco']})."


def biggest_mistake(g, p, me, rng, mine=True):
    color = me if mine else ("Black" if me == "White" else "White")
    who = "You" if mine else "Your opponent"
    if mine:
        question = rng.choice(["What was my biggest mistake?", "Where did I go wrong?", "What was my worst move?"])
    else:
        question = rng.choice(["What was my opponent's biggest mistake?", "Where did my opponent go wrong?"])

    mistakes = g["mistakes"][color]
    if not mistakes:
        return question, (f"{who} made no mistakes or blunders by the engine's count "
                          f"({count_text(g['counts'][color])}).")
    worst = max(mistakes, key=lambda m: m["drop"])
    possessive = "Your" if mine else "Your opponent's"
    answer = (f"{possessive} biggest mistake was {worst['move']}, {a_or_an(worst['kind'])}: "
              f"the eval went from {worst['before_text']} to {worst['after_text']}.")
    if worst["better"]:
        answer += f" Better was {worst['better']['move']} ({worst['better']['eval_text']})."
    return question, answer


def opponent_mistake(g, p, me, rng):
    return biggest_mistake(g, p, me, rng, mine=False)


def mistake_counts(g, p, me, rng):
    question = rng.choice(["How many mistakes did I make?", "How many blunders did I make in this game?"])
    return question, f"You made {count_text(g['counts'][me])}."


def turning_point(g, p, me, rng):
    question = rng.choice(["When did the game turn?", "What was the turning point?"])
    point = g["turning_point"]
    if point:
        by = "you" if point["by"] == me else "your opponent"
        return question, (f"The turning point was {point['move']}, played by {by}. From then on ({point['after_text']}) "
                          f"{point['winner']} stayed clearly better to the end.")
    if g["result"] == "1/2-1/2":
        return question, "The game was a draw, so no move decided it."
    return question, "There was no clear turning point: the winner was not clearly better at the end."


def time_trouble(g, p, me, rng):
    question = rng.choice(["Did I get into time trouble?", "Was I short on time?"])
    t = g["time_trouble"].get(me)
    if not t:
        return question, "No, you never dropped below 30 seconds."
    return question, (f"Yes, you had under 30 seconds from {t['move']} on, and made "
                      f"{t['mistakes_after']} mistakes or blunders after that.")


def phase_eval(g, p, me, rng):
    phase = rng.choice(g["phases"])
    question = f"Who was better at the end of the {phase['phase']}?"
    if phase["words"] == "checkmate":
        return question, f"The {phase['phase']} ended with checkmate on {phase['move']}."
    return question, f"After {phase['move']} the eval was {phase['eval_white']}: {phase['words']}."


def move_here(g, p, me, rng):
    question = rng.choice(["Was the move I played here good?", "What did I play here, and was it good?"])
    m = p["played"]
    answer = f"You played {m['label']} here. The eval went from {score_words(m['before'])} to {score_words(m['after'])}"
    kind = move_kind(m["drop"])
    if not kind and missed_mate(m):
        return question, answer + ", so you stayed winning, but you let a forced mate slip."
    if not kind:
        return question, answer + ", so it was fine."
    answer += f", so it was {a_or_an(kind)}."
    best = p["sheet"]["lines"][0]["move"] if p["sheet"]["lines"] else None
    if best and best != m["label"].split()[-1]:
        answer += f" The engine's top move here was {best}."
    return question, answer


def position(g, p, me, rng):
    # A board question about the current position, reusing factual_qa.py's question types
    name = rng.choice(list(QUESTION_TYPES))
    return QUESTION_TYPES[name](chess.Board(p["sheet"]["fen"]), p["sheet"], rng)


GAME_QUESTION_TYPES = {
    "result": result,
    "opening": opening,
    "biggest_mistake": biggest_mistake,
    "opponent_mistake": opponent_mistake,
    "mistake_counts": mistake_counts,
    "turning_point": turning_point,
    "time_trouble": time_trouble,
    "phase_eval": phase_eval,
    "move_here": move_here,
    "position": position,
}


def game_block(g, game, me):
    return "\n".join(["GAME", f"You played {me}.", g["text"]])


def position_block(p):
    # Every fact a game answer uses must be in here, including how the move played here was judged
    m = p["played"]
    side = "White" if m["mover"] == chess.WHITE else "Black"
    kind = move_kind(m["drop"])
    lines = p["sheet"]["lines"]
    top = lines[0]["move"] if lines else None
    if kind:
        verdict = f"{a_or_an(kind)} (drop {round(m['drop'], 1)} win% points)"
    else:
        verdict = "the engine's top move" if top == m["label"].split()[-1] else "not a mistake"
    if missed_mate(m):
        verdict += ", but a forced mate was missed"
    return "\n".join([
        f"CURRENT POSITION ({side} to move)",
        f"You played {m['label']} here in the game: eval {score_words(m['before'])} -> {score_words(m['after'])}; {verdict}",
        p["sheet"]["text"],
    ])


def load_games(prefix):
    # Returns the games, their game sheets, and the positions with a good sheet grouped by game
    games = {row["id"]: row for row in read_jsonl(GAMES_DIR / f"{prefix}games.jsonl")}
    game_sheets = {row["id"]: row for row in read_jsonl(GAMES_DIR / f"{prefix}game_sheets.jsonl") if "error" not in row}
    positions = read_jsonl(GAMES_DIR / f"{prefix}positions.jsonl")
    sheets = read_jsonl(GAMES_DIR / f"{prefix}positions_sheets.jsonl")
    assert len(positions) == len(sheets), "positions and their sheets must line up"

    by_game = {}
    for position_row, sheet in zip(positions, sheets):
        if "error" not in sheet and not sheet["game_over"] and position_row["game_id"] in game_sheets:
            by_game.setdefault(position_row["game_id"], []).append((position_row, sheet))
    return games, game_sheets, by_game


def game_input(game, options, rng):
    # Picks one of the game's positions and returns (p, me, position_row) for the question types above
    position_row, sheet = rng.choice(options)
    moves, _ = read_moves(chess.pgn.read_game(io.StringIO(game["pgn"])))
    played = moves[position_row["ply"]]
    # "I" am the side to move, so "my move", "my pieces" and "can I capture" all mean the same player
    me = "White" if played["mover"] == chess.WHITE else "Black"
    return {"game": game, "sheet": sheet, "played": played}, me, position_row


def main():
    parser = argparse.ArgumentParser(description="Write game + position Q&A rows")
    parser.add_argument("--eval", action="store_true", help="use the eval_ files")
    args = parser.parse_args()
    prefix = "eval_" if args.eval else ""
    games, game_sheets, by_game = load_games(prefix)

    rng = random.Random(SEED)
    rows = []
    for game_id, options in by_game.items():
        p, me, _ = game_input(games[game_id], options, rng)
        g = game_sheets[game_id]
        context = game_block(g, p["game"], me) + "\n\n" + position_block(p)

        for name in rng.sample(list(GAME_QUESTION_TYPES), QUESTIONS_PER_GAME):
            qa = GAME_QUESTION_TYPES[name](g, p, me, rng)
            if qa is None:
                continue
            question, answer = qa
            rows.append({"type": name, "game_id": game_id, "fen": p["sheet"]["fen"], "tools": json.dumps(TOOLS), "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"{context}\n\nQuestion: {question}"},
                {"role": "assistant", "content": answer},
            ]})

    path = GAMES_DIR / f"{prefix}game_factual_qa.jsonl"
    with open(path, "w") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)
    print(f"{path.name}: {len(rows):,} rows")


if __name__ == "__main__":
    main()
