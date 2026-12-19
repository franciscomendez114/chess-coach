# Conversations of 1 to 3 turns about one position, or one game plus positions from it.
# Code writes the answers it can read off the sheet; explanation answers are left empty (None)
# for teacher.py to fill with GPT-6.3 Astra, then check_answers.py checks them.
#
#   python conversations.py --num 50 --output ../data/processed/conversations/bakeoff.jsonl
#   python conversations.py --num 5000 --output ../data/processed/conversations/conversations.jsonl
#   python conversations.py --num 200 --eval --output ../data/processed/conversations/eval_conversations.jsonl
#
# Each output row:
#   {"id", "mode": "position" | "game", "source", "fen", "turns": [turn types], "effort",
#    "teacher_turns": [{"index", "type"}], "messages": [system, user, assistant, ...]}
# The first user turn holds the context (sheet, or game sheet + moves + position). In a game chat a later
# user turn can start with a new position block ("switch"); view() decides how much of the old ones the
# model sees. "What if I play X?" for a move the sheet does not cover is answered with a check_move
# tool call, the tool's result, then the explanation.

import argparse
import io
import json
import random
import re
from pathlib import Path

import chess
import chess.pgn

from fact_sheet import build_sheet, check_move, open_engine, render_sheet
from factual_qa import QUESTION_TYPES, SYSTEM_PROMPT
from game_qa import GAME_QUESTION_TYPES, game_block, game_input, load_games, position_block
from game_sheet import read_moves

DATA_DIR = Path(__file__).parents[1] / "data" / "processed"
SEED = 0

GAME_SHARE = 0.5          # the rest are positions alone, half from puzzles and half from games
OFF_TOPIC_SHARE = 0.03    # conversations with one off-topic question
SWITCH_SHARE = 0.3        # game conversations that move on to other positions of the same game
ILLEGAL_SHARE = 0.2       # "what if I play X?" with an X that is not legal, so the coach learns to say so
TURN_WEIGHTS = {1: 0.4, 2: 0.4, 3: 0.2}
EARLIER_KEPT = 1          # earlier positions the model sees in full; older ones shrink to one line

# Teacher effort per turn type; a conversation runs at the highest effort among its teacher turns
EXPLAIN_EFFORT = "high"
OFF_TOPIC_EFFORT = "low"
EFFORT_ORDER = ["low", "medium", "high", "xhigh"]

# The coach's one tool. The backend answers a call with fact_sheet.check_move on the current position.
TOOLS = [{"type": "function", "function": {
    "name": "check_move",
    "description": "Ask the engine about one move in the current position. Use it when the player asks "
                   "about a move that the analysis and earlier engine checks do not cover.",
    "parameters": {"type": "object", "required": ["move"], "properties": {
        "move": {"type": "string", "description": "the move in SAN, for example Nf3 or exd5"}}},
}}]


def view(messages):
    # What the model sees, the same in training and in the app: only the newest position block is CURRENT,
    # the one before stays in full as EARLIER, and older ones shrink to one line. Questions, answers and
    # engine checks always stay, so "the mistake you mentioned earlier" can be found.
    blocks = [i for i, m in enumerate(messages) if m["role"] == "user" and "CURRENT POSITION (" in m["content"]]
    out = list(messages)
    for n, i in enumerate(blocks[:-1]):
        content = out[i]["content"]
        if n < len(blocks) - 1 - EARLIER_KEPT:
            content = shrink(content)
        out[i] = {**out[i], "content": content.replace("CURRENT POSITION (", "EARLIER POSITION (", 1)}
    return out


def shrink(content):
    # Replaces a position block, up to its question, with one line
    start = content.index("CURRENT POSITION (")
    end = content.index("\n\nQuestion: ", start)
    block = content[start:end]
    side = re.search(r"\((\w+) to move\)", block).group(1)
    played = re.search(r"In the game (.+?) was played here", block).group(1)
    move, score = re.search(r"Line 1: (\S+) \(([^)]+)\)", block).groups()
    stub = f"CURRENT POSITION ({side} to move): {played} was played here; the engine's top move was {move} ({score})"
    return content[:start] + stub + content[end:]


def player(ctx):
    return ctx["sheet"]["side_to_move"]


def best(ctx):
    lines = ctx["sheet"]["lines"]
    return lines[0] if lines else None


def mentioned(move, text):
    # Is this move (without + or #) written anywhere in the text as its own word?
    return re.search(rf"(?<![\w-]){re.escape(move.rstrip('+#'))}(?![\w-])", text) is not None


# Code-written turns: each returns (question, answer), or None when it does not fit this position

def top_lines(ctx, rng):
    lines = ctx["sheet"]["lines"]
    if len(lines) < 2:
        return None
    question = rng.choice(["What are the top three lines here?", "What are the engine's best lines?",
                           "show me the top engine lines", "What are my best options here?"])
    parts = [f"Line {i} is {line['move']} ({line['eval_white']}): {line['san']}." for i, line in enumerate(lines, 1)]
    return question, "The engine's top lines, with evals from White's view: " + " ".join(parts)


def best_move(ctx, rng):
    line = best(ctx)
    if not line:
        return None
    question = rng.choice(["What is the best move here?", "What should I play?", "whats the best move",
                           "What does the engine want here?"])
    return question, f"The engine's top move is {line['move']} ({line['eval_white']} from White's view): {line['san']}."


WHAT_IF_QUESTIONS = ["What if I play {move}?", "Is {move} any good here?", "what about {move}?",
                     "Would {move} work?", "Can I play {move} here?"]


def checked_text(ctx):
    # What the coach already knows about moves here: the current sheet and earlier engine checks
    return "\n".join([ctx["sheet"]["text"]] + [m["content"] for m in ctx["chat"] if m["role"] == "tool"])


def is_legal_or_ambiguous(board, san):
    try:
        board.parse_san(san)
        return True
    except chess.AmbiguousMoveError:
        return True
    except ValueError:
        return False


def what_if(ctx, rng):
    # A move the coach knows nothing about: it calls check_move instead of guessing.
    # Sometimes the move is one only the opponent could play (typed by mistake), which the tool says is illegal.
    line = best(ctx)
    if not line:
        return None
    board = chess.Board(ctx["sheet"]["fen"])
    legal = rng.random() >= ILLEGAL_SHARE
    if legal:
        known = checked_text(ctx)
        candidates = [san for san in (board.san(m) for m in board.legal_moves) if not mentioned(san, known)]
    else:
        flipped = board.copy(stack=False)
        flipped.turn = not board.turn
        candidates = [san.rstrip("+#") for san in (flipped.san(m) for m in flipped.legal_moves)]
        candidates = [san for san in candidates if not is_legal_or_ambiguous(board, san)]
    if not candidates:
        return None

    move = rng.choice(candidates)
    call = {"role": "assistant", "content": "", "tool_calls": [
        {"type": "function", "function": {"name": "check_move", "arguments": {"move": move}}}]}
    result = {"role": "tool", "name": "check_move", "content": check_move(ctx["engine"], ctx["sheet"], move)}
    reply = None  # the teacher explains the engine's answer
    if not legal:
        reply = (f"{move} is not a legal move in this position, maybe you meant another piece or square? "
                 f"The engine's top move here is {line['move']} ({line['eval_white']} from White's view).")
    return rng.choice(WHAT_IF_QUESTIONS).format(move=move), [call, result, {"role": "assistant", "content": reply}]


def board_question(ctx, rng):
    # One of the simple board questions from factual_qa.py
    name = rng.choice(list(QUESTION_TYPES))
    return QUESTION_TYPES[name](chess.Board(ctx["sheet"]["fen"]), ctx["sheet"], rng)


def captures(ctx, rng):
    return QUESTION_TYPES["captures"](chess.Board(ctx["sheet"]["fen"]), ctx["sheet"], rng)


def game_question(name):
    # Wraps a game_qa.py question type, which needs the game sheet, the position and who "I" am
    def ask(ctx, rng):
        return GAME_QUESTION_TYPES[name](ctx["g"], ctx["p"], ctx["me"], rng)
    return ask


# Teacher turns: each returns just the question (the answer is left for teacher.py), or None

def why_best(ctx, rng):
    line = best(ctx)
    if not line:
        return None
    return rng.choice([f"Why is {line['move']} the best move here?", f"What makes {line['move']} so good?",
                       f"why {line['move']}?", "Can you explain why the engine likes its top move?"])


def compare_lines(ctx, rng):
    lines = ctx["sheet"]["lines"]
    if len(lines) < 2:
        return None
    first, second = lines[0]["move"], lines[1]["move"]
    return rng.choice([f"Why is {first} better than {second}?", "Why is line 1 better than line 2?",
                       f"whats the difference between {first} and {second}", f"Why not {second}?"])


def plan(ctx, rng):
    return rng.choice(["What is the plan here?", "What should I be aiming for in this position?",
                       "how should i continue from here", f"What is the idea for {player(ctx)} here?"])


def tempting(ctx, rng):
    move = ctx["sheet"]["tempting"]
    if not move:
        return None
    return rng.choice([f"Why not {move['move']}?", f"Isn't {move['move']} good here?",
                       f"{move['move']} looks tempting, what's wrong with it?"])


def concept(ctx, rng):
    return rng.choice(["What is the most important feature of this position?", "How safe is my king here?",
                       "What should I notice about the pawn structure?", "Who has the better position and why?",
                       "which of my pieces is worst, and how do i improve it?"])


def threat(ctx, rng):
    found = ctx["sheet"]["threat"]
    if not (found and found["result"]):
        return None
    return rng.choice(["What is my opponent threatening, and how do I deal with it?", "what's the threat here?",
                       "Am I in danger here?"])


def why_not_my_move(ctx, rng):
    line = best(ctx)
    played = ctx["p"]["played"]["label"].split()[-1]
    if not line or line["move"] == played:
        return None
    return rng.choice([f"Why is {line['move']} better than {played}, which I played?",
                       f"I played {played} here. Why is {line['move']} better?",
                       "Why was the engine's move better than mine here?"])


def what_went_wrong(ctx, rng):
    return rng.choice(["What went wrong in this game?", "where did it go wrong for me",
                       "Can you sum up this game for me?", "Why did the game end the way it did?"])


def my_mistake(ctx, rng):
    mistakes = ctx["g"]["mistakes"][ctx["me"]]
    if not mistakes:
        return None
    move = max(mistakes, key=lambda m: m["drop"])["move"]
    return rng.choice([f"Why was {move} such a bad move?", f"What was wrong with {move}?",
                       f"explain why {move} was a mistake"])


def turning_point_why(ctx, rng):
    point = ctx["g"]["turning_point"]
    if not point:
        return None
    return rng.choice([f"Why did {point['move']} decide the game?", f"Why was {point['move']} the turning point?"])


def focus(ctx, rng):
    return rng.choice(["What should I focus on after this game?", "what should i work on?",
                       "Based on this game, what should I practice?", "What is the main lesson from this game?"])


def tip(ctx, rng):
    return rng.choice(["Any tips for positions like this one?", "Give me one tip from this game.",
                       "What's one thing I could do better next time?"])


def what_if_known(ctx, rng):
    # A move the sheet already covers, so the coach answers straight away without the tool
    sheet = ctx["sheet"]
    known = [line["move"] for line in sheet["lines"][1:]] + [m["move"] for m in sheet["forcing"]]
    if not known:
        return None
    return rng.choice(WHAT_IF_QUESTIONS).format(move=rng.choice(known))


# Questions after a switch, which need the earlier position or the earlier answers

def same_mistake(ctx, rng):
    return rng.choice(["Is this the same kind of mistake I made earlier?", "did i do the same thing wrong again here?",
                       "Is this like the mistake we looked at before?"])


def what_changed(ctx, rng):
    return rng.choice(["What changed since the earlier position?", "How is this position different from the one before?",
                       "Compared with the earlier position, who is doing better now, and why?"])


def followed_plan(ctx, rng):
    return rng.choice(["Did I follow the plan you suggested earlier?", "Is the plan you mentioned before still right here?"])


def compare_moves(ctx, rng):
    return rng.choice(["Was this move better or worse than my earlier one?", "Which of my two moves was worse, and why?"])


OFF_TOPIC_QUESTIONS = [
    "Do you like pizza or ice cream better?", "What's the weather like today?", "Can you help me with my math homework?",
    "Who do you think will win the World Cup?", "Tell me a joke.", "What is your favorite movie?",
    "Can you write me a poem?", "How do I cook pasta?", "Are you a human?", "What's the capital of Australia?",
    "I'm bored, what should I do tonight?", "Do you play any other games?", "What music do you like?",
    "Can you recommend a good book?", "lol this game made me so mad",
]


def off_topic(ctx, rng):
    return rng.choice(OFF_TOPIC_QUESTIONS)


CODE_TURNS = {
    "top_lines": top_lines, "best_move": best_move, "what_if": what_if,
    "board_question": board_question, "captures": captures,
    **{name: game_question(name) for name in ("result", "biggest_mistake", "move_here", "turning_point", "mistake_counts")},
}
TEACHER_TURNS = {
    "why_best": why_best, "compare_lines": compare_lines, "plan": plan, "tempting": tempting, "concept": concept,
    "threat": threat, "why_not_my_move": why_not_my_move, "what_went_wrong": what_went_wrong,
    "my_mistake": my_mistake, "turning_point_why": turning_point_why, "focus": focus, "tip": tip,
    "what_if_known": what_if_known, "same_mistake": same_mistake, "what_changed": what_changed,
    "followed_plan": followed_plan, "compare_moves": compare_moves, "off_topic": off_topic,
}

# Turn sequences that read naturally in order. A recipe is skipped when one of its turns does not fit.
POSITION_RECIPES = [
    ["why_best"], ["plan"], ["compare_lines"], ["tempting"], ["concept"], ["threat"], ["what_if"],
    ["top_lines", "why_best"], ["top_lines", "compare_lines"], ["best_move", "why_best"], ["board_question", "plan"],
    ["captures", "tempting"], ["why_best", "what_if"], ["plan", "concept"], ["threat", "why_best"],
    ["top_lines", "why_best", "plan"], ["best_move", "why_best", "what_if"], ["board_question", "concept", "plan"],
    ["captures", "tempting", "why_best"], ["what_if_known"], ["top_lines", "what_if_known"],
    ["what_if", "what_if_known"],
]
GAME_RECIPES = [
    ["what_went_wrong"], ["focus"], ["tip"], ["why_not_my_move"], ["my_mistake"],
    ["move_here", "why_not_my_move"], ["biggest_mistake", "my_mistake"], ["turning_point", "turning_point_why"],
    ["result", "what_went_wrong"], ["mistake_counts", "focus"], ["top_lines", "why_best"], ["what_went_wrong", "focus"],
    ["move_here", "why_not_my_move", "plan"], ["biggest_mistake", "my_mistake", "focus"],
    ["result", "what_went_wrong", "tip"], ["top_lines", "why_not_my_move", "focus"], ["what_if"],
    ["why_not_my_move", "what_if"],
]
# "switch" moves on to the next position of the same game (in game order); it is not a turn
SWITCH_RECIPES = [
    ["why_not_my_move", "switch", "same_mistake"], ["why_best", "switch", "what_changed"],
    ["plan", "switch", "followed_plan"], ["move_here", "switch", "move_here", "compare_moves"],
    ["why_not_my_move", "switch", "why_not_my_move", "switch", "same_mistake"],
    ["plan", "switch", "what_if", "switch", "what_changed"], ["why_best", "switch", "plan", "switch", "followed_plan"],
]
OFF_TOPIC_RECIPES = [["off_topic"], ["best_move", "off_topic"], ["off_topic", "why_best"]]


def switch_positions(ctx):
    # The game's positions where I am to move, in game order: the sampled ones, plus the position before
    # my biggest mistake (its sheet is built here, since sample_games.py did not pick it)
    game, me = ctx["game"], ctx["me"]
    moves, _ = read_moves(chess.pgn.read_game(io.StringIO(game["pgn"])))
    mover = chess.WHITE if me == "White" else chess.BLACK
    sheets = {row["ply"]: sheet for row, sheet in ctx["options"] if moves[row["ply"]]["mover"] == mover}
    mistakes = ctx["g"]["mistakes"][me]
    if mistakes:
        ply = max(mistakes, key=lambda m: m["drop"])["ply"]
        if ply not in sheets:
            sheets[ply] = build_sheet(ctx["engine"], moves[ply]["fen"])
            sheets[ply]["text"] = render_sheet(sheets[ply])
    return [{"game": game, "sheet": sheets[ply], "played": moves[ply]} for ply in sorted(sheets)]


def ask(name, ctx, rng):
    # Returns (question, replies), or None. A teacher reply has content None.
    if name in CODE_TURNS:
        qa = CODE_TURNS[name](ctx, rng)
        if qa is None:
            return None
        question, answer = qa
        return question, answer if isinstance(answer, list) else [{"role": "assistant", "content": answer}]
    question = TEACHER_TURNS[name](ctx, rng)
    return (question, [{"role": "assistant", "content": None}]) if question else None


def build(ctx, recipe, rng):
    # Returns (messages, teacher_turns, effort, starting FEN), or None if a turn does not fit this context
    ctx = dict(ctx)
    positions = []
    if "switch" in recipe:
        positions = ctx["positions"]
        if len(positions) < recipe.count("switch") + 1:
            return None
        ctx["p"] = positions[0]
        ctx["sheet"] = positions[0]["sheet"]

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    ctx["chat"] = messages
    teacher_turns, efforts = [], []
    step, new_block = 0, None
    for name in recipe:
        if name == "switch":
            step += 1
            ctx["p"], ctx["sheet"] = positions[step], positions[step]["sheet"]
            new_block = position_block(ctx["p"])
            continue
        asked = ask(name, ctx, rng)
        if asked is None:
            return None
        question, replies = asked

        if len(messages) == 1:
            first = ctx["sheet"]["text"] if "g" not in ctx else game_block(ctx["g"], ctx["game"], ctx["me"]) + "\n\n" + position_block(ctx["p"])
            content = f"{first}\n\nQuestion: {question}"
        elif new_block:
            content = f"{new_block}\n\nQuestion: {question}"
        else:
            content = question
        new_block = None
        messages.append({"role": "user", "content": content})

        for reply in replies:
            if reply["role"] == "assistant" and reply["content"] is None and "tool_calls" not in reply:
                teacher_turns.append({"index": len(messages), "type": name})
                efforts.append(OFF_TOPIC_EFFORT if name == "off_topic" else EXPLAIN_EFFORT)
            messages.append(reply)
    effort = max(efforts, key=EFFORT_ORDER.index) if efforts else None
    start = positions[0]["sheet"]["fen"] if positions else ctx["sheet"]["fen"]
    return messages, teacher_turns, effort, start


def pick_recipe(recipes, rng):
    turns = rng.choices(list(TURN_WEIGHTS), weights=list(TURN_WEIGHTS.values()))[0]
    return rng.choice([r for r in recipes if len(r) == turns])


def sample_lines(path, n, rng):
    # Reads only the chosen rows of a big JSONL, so 100K sheets are not all parsed
    with open(path) as f:
        lines = f.readlines()
    return [json.loads(lines[i]) for i in rng.sample(range(len(lines)), min(n, len(lines)))]


def main():
    parser = argparse.ArgumentParser(description="Write conversations with code answers and empty teacher turns")
    parser.add_argument("--num", type=int, required=True, help="number of conversations")
    parser.add_argument("--output", required=True)
    parser.add_argument("--eval", action="store_true", help="use the held-out eval puzzles and games")
    args = parser.parse_args()
    rng = random.Random(SEED)
    prefix = "eval_" if args.eval else ""

    # Contexts for each mode, a few spare since some recipes do not fit every context
    n_game = round(args.num * GAME_SHARE)
    n_position = args.num - n_game
    puzzle_path = DATA_DIR / "puzzles" / ("eval_sheets.jsonl" if args.eval else "positions_sheets.jsonl")
    sheets = [("puzzle", s) for s in sample_lines(puzzle_path, n_position, rng)]
    sheets += [("game", s) for s in sample_lines(DATA_DIR / "games" / f"{prefix}positions_sheets.jsonl", n_position, rng)]
    rng.shuffle(sheets)
    position_contexts = [{"source": source, "sheet": s}
                         for source, s in sheets if "error" not in s and not s["game_over"]]

    games, game_sheets, by_game = load_games(prefix)
    game_contexts = []
    for game_id in rng.sample(list(by_game), min(2 * n_game, len(by_game))):
        p, me, _ = game_input(games[game_id], by_game[game_id], rng)
        game_contexts.append({"source": "game", "game_id": game_id, "game": games[game_id], "options": by_game[game_id],
                              "g": game_sheets[game_id], "p": p, "me": me, "sheet": p["sheet"]})

    rows = []
    with open_engine() as engine:
        for mode, contexts, recipes, target in (("position", position_contexts, POSITION_RECIPES, n_position),
                                                ("game", game_contexts, GAME_RECIPES, n_game)):
            made = 0
            for ctx in contexts:
                if made == target:
                    break
                ctx["engine"] = engine
                built = None
                for _ in range(5):  # a few tries, in case the first recipe does not fit this context
                    if rng.random() < OFF_TOPIC_SHARE:
                        recipe = rng.choice(OFF_TOPIC_RECIPES)
                    elif mode == "game" and rng.random() < SWITCH_SHARE:
                        recipe = rng.choice(SWITCH_RECIPES)
                        if "positions" not in ctx:
                            ctx["positions"] = switch_positions(ctx)
                    else:
                        recipe = pick_recipe(recipes, rng)
                    built = build(ctx, recipe, rng)
                    if built:
                        break
                if not built:
                    continue
                messages, teacher_turns, effort, fen = built
                rows.append({"mode": mode, "source": ctx["source"], "game_id": ctx.get("game_id"),
                             "fen": fen, "turns": recipe, "effort": effort,
                             "teacher_turns": teacher_turns, "messages": messages})
                made += 1
            print(f"{mode}: {made} conversations")

    rng.shuffle(rows)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        for i, row in enumerate(rows):
            f.write(json.dumps({"id": f"{prefix}conv_{i:05d}", **row}) + "\n")

    teacher_turns = sum(len(r["teacher_turns"]) for r in rows)
    print(f"{len(rows)} conversations, {teacher_turns} turns for the teacher, written to {args.output}")


if __name__ == "__main__":
    main()
