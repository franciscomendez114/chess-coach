# Scores a model's replies to the eval conversations (run_eval.py output): every assistant turn of the 200
# eval conversations, each given exactly the context the teacher had (view() of the reference conversation up
# to that turn, with check_move declared).
#
#   python score_chat.py ../data/results/gemma31b_chat.jsonl ../data/results/gemma31b_v3_chat.jsonl
#
# Scores per turn, one column per file:
#   tool turns   (the reference calls check_move) the reply calls check_move with the same move
#   other turns  no tool call, not cut off, and check_answers.py's checks pass (moves, evals, pieces,
#                concepts, markdown) against the turn's context
#   code turns   (the reference was written by code: top lines, captures, board questions) also names
#                the same moves as the reference

import argparse
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))  # the data pipeline modules
from check_answers import context, turn_problems
from conversations import view
from score_factual_qa import moves

EVAL_CONVERSATIONS = Path(__file__).parents[1] / "data/processed/conversations/eval_conversations_v3_checked.jsonl"
# A reply ends at the end of the turn, or right after a tool call, where the app would run check_move
STOP_TOKENS = ["<turn|>", "<|tool_response>"]
TOOL_CALL_RE = re.compile(r"<\|tool_call>call:(\w+)\{(.*?)\}<tool_call\|>", re.DOTALL)
MOVE_ARG_RE = re.compile(r'move:<\|"\|>(.*?)<\|"\|>')


def eval_turns(num=None):
    # One item per assistant message: where it is, its question type, who wrote the reference, the reference
    with open(EVAL_CONVERSATIONS) as f:
        conversations = [json.loads(line) for line in f][:num]
    for conversation in conversations:
        teacher = {t["index"] for t in conversation["teacher_turns"]}
        # "switch" adds a position to the next question, it is not a question itself
        questions = [t for t in conversation["turns"] if t != "switch"]
        asked = -1
        for i, message in enumerate(conversation["messages"]):
            asked += message["role"] == "user"
            if message["role"] != "assistant":
                continue
            kind = "tool" if message.get("tool_calls") else "teacher" if i in teacher else "code"
            yield {"id": conversation["id"], "index": i, "type": questions[asked], "kind": kind,
                   "prompt": view(conversation["messages"][:i]), "reference": message}


def same_move(a, b):
    # "10... Nc6" and "Nc6+" are the same move as "Nc6"
    def bare(move):
        return re.sub(r"^\d+\.+\s*|[+#!?]+$", "", move.strip())
    return bare(a) == bare(b)


def problems(turn, reply):
    calls = [MOVE_ARG_RE.search(args) for _, args in TOOL_CALL_RE.findall(reply["raw"])]
    called = [m.group(1) if m else "?" for m in calls]
    if turn["kind"] == "tool":
        want = turn["reference"]["tool_calls"][0]["function"]["arguments"]["move"]
        if not called:
            return ["no tool call"]
        return [] if same_move(called[0], want) else [f"checks the wrong move ({called[0]})"]
    if called:
        return ["calls check_move when not needed"]
    if not any(reply["raw"].endswith(t) for t in STOP_TOKENS):
        return ["cut off"]
    if not reply["text"]:
        return ["empty reply"]
    known, board = context(turn["prompt"])
    found = turn_problems(reply["text"], known, board, turn["type"])
    if turn["kind"] == "code" and moves(reply["text"]) != moves(turn["reference"]["content"]):
        found.append("names other moves than the reference")
    return found


def score(paths):
    turns = {(t["id"], t["index"]): t for t in eval_turns()}
    results = {}
    for path in paths:
        with open(path) as f:
            replies = [json.loads(line) for line in f]
        rows = defaultdict(lambda: [0, 0])  # label -> [passed, total]
        reasons, words = Counter(), []
        for reply in replies:
            turn = turns[(reply["id"], reply["index"])]
            found = problems(turn, reply)
            labels = ["all turns", {"tool": "check_move calls", "teacher": "explanations", "code": "code-written facts"}[turn["kind"]]]
            if turn["kind"] == "teacher":
                labels.append(f"  {turn['type']}")
                words.append(len(reply["text"].split()))
            for label in labels:
                rows[label][0] += not found
                rows[label][1] += 1
            # Group problems by kind: drop the moves, squares and evals they name
            reasons.update(re.sub(r"\s*\(.*\)|\s\S*\d\S*", "", p).split(",")[0] for p in found)
        rows["explanation words (median)"] = statistics.median(words) if words else 0
        results[Path(path).stem] = (rows, reasons)

    names = list(results)
    order = ["all turns", "check_move calls", "code-written facts", "explanations"]
    order += sorted({label for rows, _ in results.values() for label in rows if label.startswith("  ")})
    order.append("explanation words (median)")
    print(f"{'pass rate':<28}" + "".join(f"{name:>22}" for name in names))
    for label in order:
        cells = []
        for name in names:
            value = results[name][0].get(label)
            if isinstance(value, list):
                cells.append(f"{value[0] / value[1]:.0%} of {value[1]}" if value[1] else "-")
            else:
                cells.append(f"{value:g}" if value is not None else "-")
        print(f"{label:<28}" + "".join(f"{c:>22}" for c in cells))
    for name in names:
        print(f"\n{name} problems: {dict(results[name][1].most_common(10))}")


def main():
    parser = argparse.ArgumentParser(description="Score saved replies to the eval conversations")
    parser.add_argument("files", nargs="+", help="run_eval.py chat replies, one column per file")
    score(parser.parse_args().files)


if __name__ == "__main__":
    main()
