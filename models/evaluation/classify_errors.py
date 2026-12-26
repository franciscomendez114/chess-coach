# Why does a fine-tuned coach still make errors? For every reply judge.py found errors in, GPT-6.2 Sol (xhigh,
# Batch API) reads what the coach was given, the reply and the judge's errors, and sorts each error by cause:
# a gap or an unclear phrase in the sheet (fix the sheet), or a model error despite a clear sheet (fix the model).
#
#   python classify_errors.py --judgments ../data/results/judge_gemma12b_v3.jsonl --name tuned12b \
#                             --replies ../data/results/gemma12b_v3_chat.jsonl --save ../data/results/errors_gemma12b_v3.jsonl
#
# Prints counts per cause and the sheet lines behind every "unclear" error, so the wording can be fixed.

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))  # the data pipeline modules
from score_chat import eval_turns
from teacher import conversation_lines, parse_completion, request_body, run_batches

MODEL = "openai/gpt-6.2-sol"
EFFORT = "xhigh"
MAX_TOKENS = 16000

CAUSES = {
    "sheet_gap": "the fact the reply needed is not in what the coach was given at all",
    "sheet_unclear": "the given text has the fact, but in wording a careful reader could take the way the reply did",
    "line_mixup": "the fact is written clearly, but the reply puts it in the wrong place: an engine line told as what "
                  "happened in the game, a move from one line put into another, or 'at the end of the line' told as now",
    "misread": "the reply contradicts a clearly written fact in some other way: wrong piece, side, square, pin "
               "direction, material or evaluation",
    "invented": "a claim or piece of reasoning that is not derived from the given text at all, such as story added "
                "to link facts or the coach's own chess calculation",
    "judge_wrong": "the reply's claim is in fact supported by the given text",
}

INSTRUCTIONS = """A chess coach model was given the analysis below (written by a chess engine and code) and a conversation, and wrote the reply below. A judge listed errors in the reply. For each error, decide its cause, so we know whether to fix the analysis text or the model:
""" + "\n".join(f"- {name}: {text}" for name, text in CAUSES.items()) + """

For each error give the cause, the exact line of the given text that matters most (empty if there is none), and one sentence on why. Return JSON with one entry per error, in order."""


def schema(n):
    return {"type": "object", "additionalProperties": False, "required": ["errors"], "properties": {
        "errors": {"type": "array", "minItems": n, "maxItems": n, "items": {
            "type": "object", "additionalProperties": False, "required": ["error", "cause", "sheet_line", "why"],
            "properties": {"error": {"type": "integer"}, "cause": {"type": "string", "enum": list(CAUSES)},
                           "sheet_line": {"type": "string"}, "why": {"type": "string"}}}}}}


def build_prompt(turn, reply, errors):
    lines = [INSTRUCTIONS, "WHAT THE COACH WAS GIVEN"] + conversation_lines(turn["prompt"])
    lines += ["THE COACH'S REPLY", reply, "THE JUDGE'S ERRORS"]
    lines += [f"{i}. ({e['kind']}) \"{e['quote']}\": {e['problem']}" for i, e in enumerate(errors, 1)]
    return "\n\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Sort a model's judged errors by cause")
    parser.add_argument("--judgments", required=True, help="judge.py output")
    parser.add_argument("--name", required=True, help="the model's name in the judgments")
    parser.add_argument("--replies", required=True, help="the model's run_eval.py chat replies")
    parser.add_argument("--save", required=True, help="one row per error")
    args = parser.parse_args()

    turns = {f"{t['id']}:{t['index']}": t for t in eval_turns()}
    with open(args.replies) as f:
        replies = {f"{r['id']}:{r['index']}": r["text"] for r in map(json.loads, f)}
    with open(args.judgments) as f:
        judged = {f"{r['id']}:{r['index']}": r["judgments"][args.name]["errors"] for r in map(json.loads, f)}
    judged = {key: errors for key, errors in judged.items() if errors}
    print(f"{sum(map(len, judged.values()))} errors in {len(judged)} replies to classify")

    requests = [(key, request_body(build_prompt(turns[key], replies[key], errors), EFFORT, schema(len(errors)), MAX_TOKENS))
                for key, errors in judged.items()]
    rows = []
    with open(args.save, "w") as save:
        def on_result(key, completion, error):
            try:
                if error:
                    raise ValueError(str(error)[:200])
                answer, _ = parse_completion(completion)
                for judge_error, verdict in zip(judged[key], answer["errors"]):
                    row = {"turn": key, "type": turns[key]["type"], **judge_error, **verdict}
                    save.write(json.dumps(row) + "\n")
                    rows.append(row)
            except (KeyError, TypeError, ValueError) as problem:
                print(f"failed {key}: {str(problem)[:200]}", flush=True)
        run_batches(requests, MODEL, args.save + ".batches.json", on_result)

    print(f"\n{len(rows)} errors classified")
    for kind in ("wrong", "unsupported"):
        counts = Counter(r["cause"] for r in rows if r["kind"] == kind)
        print(f"{kind:<12}" + "  ".join(f"{cause} {counts[cause]}" for cause in CAUSES))
    print("\nSheet lines behind 'sheet_unclear' errors:")
    for r in rows:
        if r["cause"] == "sheet_unclear":
            print(f"- {r['sheet_line'][:200]}\n    {r['why'][:200]}")


if __name__ == "__main__":
    main()
