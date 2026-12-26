# LLM judge for the coach's explanation turns: GPT-6.2 Sol (xhigh, through OpenRouter) reads what the coach
# was given and the player's question, then judges several replies to it: the teacher's reference and the
# replies of student models (run_eval.py output). They are labelled A, B, C, ... in a random
# order per turn, so the judge does not know which is which. One call per turn.
#
#   python judge.py --replies base=../data/results/gemma31b_chat.jsonl tuned=../data/results/gemma31b_v3_chat.jsonl \
#                   --save ../data/results/judge_gemma31b_v3.jsonl
#   python judge.py --replies ... --num 10      # first 10 turns, to see the cost per call
#   python judge.py --replies ... --save ../data/results/judge_size.jsonl --batch     # Batch API, half price
#
# Judgments go to --save (resumes if stopped), and a summary is printed.
# The teacher's reference passed check_answers.py, so its error rate shows how strict the judge is.

import argparse
import json
import random
import statistics
import string
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))  # the data pipeline modules
from score_chat import eval_turns
from teacher import ask_openrouter, conversation_lines, parse_completion, request_body, run_batches

MODEL = "openai/gpt-6.2-sol"
EFFORT = "xhigh"  # the only effort at which Sol thinks
WORKERS = 4
MAX_TOKENS = 16000  # reasoning plus one judgment per reply; 8000 was enough for three replies

INSTRUCTIONS = """You are checking a chess coach's replies. Below is everything the coach was given: analysis written by a chess engine and code (carried in the player's messages), ENGINE CHECK blocks (engine answers about one move), and the conversation so far. Then come {n} replies to the player's last message, written independently by different coaches. Judge each reply on its own against what the coach was given.

For each reply, list every error, quoting the exact words:
- wrong: contradicts the analysis, the board or the conversation, or misstates what a move does (wrong piece, square or side, a capture or threat that does not happen, the wrong side better, a wrong move order).
- unsupported: a concrete claim about this position or game (a move, line, evaluation, threat, piece position, pawn structure, open file, outpost or other concept) that is not written in what the coach was given and cannot be read directly from it.
Do not count style, length, formatting, markdown or a reply that stops mid-sentence as errors. General chess advice that makes no concrete claim about this position is not an error.

Then score how well each reply answers the player as a coach, from 1 to 5: 5 = correct, answers the question and explains why with the right moves; 4 = good with a small slip or gap; 3 = partly answers, vague, or one real error; 2 = mostly unhelpful or several errors; 1 = wrong or does not answer.

Return JSON with one judgment per reply, for {labels}."""


def schema(labels):
    return {"type": "object", "additionalProperties": False, "required": ["judgments"], "properties": {
        "judgments": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["reply", "errors", "score"], "properties": {
                "reply": {"type": "string", "enum": labels},
                "errors": {"type": "array", "items": {
                    "type": "object", "additionalProperties": False, "required": ["kind", "quote", "problem"],
                    "properties": {"kind": {"type": "string", "enum": ["wrong", "unsupported"]},
                                   "quote": {"type": "string"}, "problem": {"type": "string"}}}},
                "score": {"type": "integer", "enum": [1, 2, 3, 4, 5]}}}}}}


def build_prompt(turn, replies):
    labels = [label for label, _ in replies]
    lines = [INSTRUCTIONS.format(n=len(replies), labels=", ".join(labels[:-1]) + " and " + labels[-1]), "",
             "WHAT THE COACH WAS GIVEN"] + conversation_lines(turn["prompt"])
    lines += ["", "REPLIES TO THE PLAYER'S LAST MESSAGE"] + [f"REPLY {label}:\n{text}" for label, text in replies]
    return "\n\n".join(lines)


def shuffled(turn, sources):
    # sources: {"reference": text, name: text, ...}, shown in a random order fixed by the turn
    names = list(sources)
    random.Random(f"{turn['id']}-{turn['index']}").shuffle(names)
    labels = list(string.ascii_uppercase[:len(names)])
    order = dict(zip(labels, names))
    return order, labels, build_prompt(turn, [(label, sources[name]) for label, name in order.items()])


def judgment_row(turn, order, answer, usage):
    judgments = {order[j["reply"]]: {"errors": j["errors"], "score": j["score"]} for j in answer["judgments"]}
    if set(judgments) != set(order.values()):
        raise ValueError(f"judged {sorted(judgments)}, expected {sorted(order.values())}")
    return {"id": turn["id"], "index": turn["index"], "type": turn["type"], "order": order,
            "judgments": judgments, "cost": (usage or {}).get("cost", 0)}


def judge(turn, sources):
    order, labels, prompt = shuffled(turn, sources)
    for attempt in range(6):
        try:
            answer, usage = ask_openrouter(prompt, EFFORT, MODEL, schema(labels), MAX_TOKENS)
            break
        except RuntimeError as error:
            if "429" not in str(error) or attempt == 5:
                raise
            time.sleep(30)  # new OpenRouter accounts get 20 requests a minute
    return judgment_row(turn, order, answer, usage)


def judge_in_batches(todo, sources_of, save_path, done):
    # The same calls through the OpenRouter Batch API, at about half the price
    turns, orders, requests = {}, {}, []
    for t in todo:
        key = f"{t['id']}:{t['index']}"
        order, labels, prompt = shuffled(t, sources_of(t))
        turns[key], orders[key] = t, order
        requests.append((key, request_body(prompt, EFFORT, schema(labels), MAX_TOKENS)))
    with open(save_path, "a") as save:
        def on_result(key, completion, error):
            try:
                if error:
                    raise ValueError(str(error)[:200])
                answer, usage = parse_completion(completion)
                row = judgment_row(turns[key], orders[key], answer, usage)
            except (KeyError, TypeError, ValueError) as problem:
                print(f"failed {key}: {str(problem)[:200]}", flush=True)
                return
            save.write(json.dumps(row) + "\n")
            save.flush()
            done.append(row)
        run_batches(requests, MODEL, str(save_path) + ".batches.json", on_result)


def summary(rows, names):
    print(f"\n{len(rows)} turns judged, ${sum(r['cost'] for r in rows):.2f}")
    print(f"{'':<16}{'score':>8}{'no errors':>12}{'any wrong':>12}{'any unsupported':>18}{'errors/reply':>15}")
    for name in names:
        judged = [r["judgments"][name] for r in rows]
        kinds = [{e["kind"] for e in j["errors"]} for j in judged]
        print(f"{name:<16}{statistics.mean(j['score'] for j in judged):>8.2f}"
              f"{sum(not k for k in kinds) / len(rows):>12.0%}{sum('wrong' in k for k in kinds) / len(rows):>12.0%}"
              f"{sum('unsupported' in k for k in kinds) / len(rows):>18.0%}"
              f"{statistics.mean(len(j['errors']) for j in judged):>15.2f}")
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)
    print(f"\n{'mean score by type':<22}{'n':>4}" + "".join(f"{n[:10]:>11}" for n in names))
    for name, group in sorted(by_type.items()):
        scores = [statistics.mean(r["judgments"][s]["score"] for r in group) for s in names]
        print(f"{name:<22}{len(group):>4}" + "".join(f"{x:>11.1f}" for x in scores))


def main():
    parser = argparse.ArgumentParser(description="Judge explanation replies of student models and the teacher")
    parser.add_argument("--replies", nargs="+", required=True, metavar="NAME=FILE",
                        help="run_eval.py chat replies, one name=file per model")
    parser.add_argument("--num", type=int, help="only the first N explanation turns")
    parser.add_argument("--save", required=True, help="judgments JSONL, appended to (resumes)")
    parser.add_argument("--max-cost", type=float, default=9.0, help="dollars: stop before the OpenRouter credit runs out")
    parser.add_argument("--batch", action="store_true", help="OpenRouter Batch API: about half the price, slower")
    args = parser.parse_args()

    replies = {}
    for item in args.replies:
        name, path = item.split("=", 1)
        with open(path) as f:
            replies[name] = {(r["id"], r["index"]): r["text"] for r in map(json.loads, f)}
    names = ["reference"] + list(replies)

    turns = [t for t in eval_turns() if t["kind"] == "teacher"][:args.num]
    save_path = Path(args.save)
    done = []
    if save_path.exists():
        with open(save_path) as f:
            done = [json.loads(line) for line in f]
    finished = {(r["id"], r["index"]) for r in done}
    todo = [t for t in turns if (t["id"], t["index"]) not in finished]
    spent = sum(r["cost"] for r in done)
    print(f"{len(todo)} turns to judge ({len(finished)} done, ${spent:.2f} spent)")

    def sources_of(t):
        return {"reference": t["reference"]["content"], **{n: replies[n][(t["id"], t["index"])] for n in replies}}

    if args.batch:
        judge_in_batches(todo, sources_of, save_path, done)
        todo = []
    with open(save_path, "a") as save, ThreadPoolExecutor(WORKERS) as pool:
        futures = {pool.submit(judge, t, sources_of(t)): t for t in todo}
        for future in as_completed(futures):
            try:
                row = future.result()
            except (RuntimeError, ValueError) as error:
                print(f"failed {futures[future]['id']}: {str(error)[:200]}", flush=True)
                continue
            save.write(json.dumps(row) + "\n")
            save.flush()
            done.append(row)
            spent += row["cost"]
            if len(done) % 25 == 0:
                print(f"{len(done)} judged, ${spent:.2f}", flush=True)
            if spent > args.max_cost:
                print(f"Stopping: ${spent:.2f} spent, over the ${args.max_cost} limit")
                for f in futures:
                    f.cancel()
                break
    wanted = {(t["id"], t["index"]) for t in turns}
    summary([r for r in done if (r["id"], r["index"]) in wanted and all(n in r["judgments"] for n in names)], names)


if __name__ == "__main__":
    main()
