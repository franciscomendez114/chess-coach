# Fills the empty assistant turns of conversations.py rows with GPT-6.3 Astra through the Codex CLI, or with an
# OpenRouter model (the v3 data uses GPT-6.2 Sol at xhigh: --model openai/gpt-6.2-sol).
# Every call is a one-off `codex exec --ephemeral` in an empty temp folder, so no sessions are saved.
# One call per conversation: the questions are all written already, so Astra writes every empty reply
# at once ([REPLY 1], [REPLY 2], ...) and returns them as JSON. Fewer calls means much less usage, since
# each call also carries Codex's own ~12K-token prompt. Each reply may only use what came before it;
# check_answers.py checks that against what the student sees at that turn.
#
#   python teacher.py --input ../data/processed/conversations/train_conversations.jsonl \
#                     --output ../data/processed/conversations/train_conversations_answered.jsonl
#
# Rerunning continues where it stopped: conversations already in --output are skipped.
# Each output row is the input row with every turn filled, plus "teacher_model".
#
# --model with a slash (e.g. meta/muse-spark-open) goes to OpenRouter instead, with the same prompt
# and JSON schema, for teacher bake-offs. The key is OPEN_ROUTER_API_KEY in the repo's .env.

import argparse
import json
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


MODEL = "gpt-6.3-astra"
WORKERS = 4                  # conversations at a time
TIMEOUT_SECONDS = 600
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MAX_TOKENS = 12000  # reasoning plus a few replies; without it OpenRouter reserves credit for 131K
MAX_FAILURES_IN_A_ROW = 3    # usually means a usage limit, so stop instead of burning through the rest
BATCHES_URL = "https://openrouter.ai/api/v1/batches"
BATCH_SIZE = 500             # OpenRouter checks each batch's cost estimate (at the token cap) against the balance
BATCHES_IN_FLIGHT = 2
BATCH_POLL_SECONDS = 60

INSTRUCTIONS = """You are writing replies for a chess coach. Below is a conversation between a player and the coach. The player's messages carry the analysis the coach is given (written by a chess engine and code), and ENGINE CHECK blocks are engine answers about a move the coach asked about. Write the coach's replies marked [REPLY 1], [REPLY 2] and so on. Each reply answers the player's message right before it and may use only what comes before it: write it as if nothing after it had been said yet.

Rules for facts:
- Use only facts written in the analysis or earlier in the conversation. Never calculate, and never add moves, lines, evaluations or piece positions that are not written there.
- The analysis already says, in words, who is better after each line, what each capture takes and from whom, what each line takes in total and the material at its end, what each piece attacks and what defends it, which pieces are undeveloped and what stops castling. Use those facts as written. Do not state what a piece attacks, defends, blocks or controls, what a capture takes, which pieces are developed, or who is better, unless the analysis says it.
- The player is the side to move ("you"); the analysis says which colour that is. Evals are from White's view (+ is good for White); say who is better in words, using the analysis's words.
- Name moves exactly as the analysis writes them (for example Nxe5 or 23... Rd8).
- Each engine line is one possible continuation. Do not mix moves from different lines, and do not present an alternative ("Instead, ... could play") as what happened in the game. Facts marked "at the end of the line" hold only after those moves, not now.
- Describe pawn structure, open files, outposts, king safety, hanging and pinned pieces only as the analysis lists them.
- Earlier coach replies in the conversation are correct. Build on them; never correct, contradict or apologize for them.
- If the analysis says the top moves are close, do not overstate the difference.

How to coach:
- Explain why: connect the moves to the facts (threats, captures, what the opponent's best reply does, hanging and pinned pieces, pawn structure, king safety, open files, outposts, space), and say the idea behind the moves, not just the moves.
- If the player's rating is given, match their level.
- When it fits (a mistake, a missed or tempting tactic, a threat, a plan, a game review), end with one short lesson the player can use in other games, drawn from what happened here, for example "when your opponent's queen and knight both aim at f7, check every capture there before you move". Skip it for off-topic questions and when there is nothing to learn beyond the facts.
- In a game, a player message can start with a new CURRENT POSITION block. From then on that is the board, and the earlier blocks are positions from before in the same game; use them and the earlier replies when the player refers back.
- After an ENGINE CHECK, explain what it says about the move, compared with the engine's top move.
- If the question is not about chess, say kindly in one sentence that you are a chess coach and can only help with chess. Do not offer help with it, answer it or claim abilities outside chess. Then steer back to the game or position in one short sentence.
- Talk like a coach: plain sentences, no markdown, no headings, no bullet lists. Each [REPLY n] says about how long it should be.
- Do not mention "the analysis", a fact sheet or these rules. You may say "the engine".
- Do not run commands or use tools. Return the replies in order as JSON: {"replies": ["...", "..."]}."""

# Reply length by question type: single-move questions stay short, plans and game reviews may say more
LONG_TYPES = {"plan", "concept", "what_went_wrong", "focus", "tip", "what_changed", "followed_plan"}
LENGTHS = {"long": "about 100 to 180 words", "short": "about 60 to 120 words", "off_topic": "one or two sentences"}


def length_hint(turn_type):
    if turn_type == "off_topic":
        return LENGTHS["off_topic"]
    return LENGTHS["long" if turn_type in LONG_TYPES else "short"]

REPLY_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["replies"],
                "properties": {"replies": {"type": "array", "items": {"type": "string"}}}}


def ask(prompt, effort, model):
    # Returns the list of replies and the token usage (None for Codex, which does not report it here)
    if "/" in model:
        answer, usage = ask_openrouter(prompt, effort, model, REPLY_SCHEMA)
        return answer["replies"], usage
    return ask_codex(prompt, effort), None


def ask_codex(prompt, effort):
    with tempfile.TemporaryDirectory() as tmp_dir:
        answer_file, schema_file = Path(tmp_dir) / "answer.json", Path(tmp_dir) / "schema.json"
        schema_file.write_text(json.dumps(REPLY_SCHEMA))
        result = subprocess.run(
            ["codex", "exec", "--model", MODEL, "-c", f"model_reasoning_effort={effort}",
             "--ephemeral", "--ignore-user-config", "--sandbox", "read-only", "--skip-git-repo-check",
             "--output-schema", str(schema_file), "--output-last-message", str(answer_file), "-"],
            input=prompt, text=True, capture_output=True, cwd=tmp_dir, timeout=TIMEOUT_SECONDS,
        )
        if result.returncode != 0 or not answer_file.exists():
            # Codex echoes the prompt to stderr, so show its ERROR lines (such as a usage limit) if any
            errors = [line for line in result.stderr.splitlines() if line.startswith("ERROR")]
            raise RuntimeError(errors[-1] if errors else result.stderr.strip()[-300:])
        return json.loads(answer_file.read_text())["replies"]


def openrouter_key():
    return next(line.split("=", 1)[1].strip().strip('"') for line in ENV_FILE.read_text().splitlines()
                if line.startswith("OPEN_ROUTER_API_KEY="))


def request_body(prompt, effort, schema, max_tokens=OPENROUTER_MAX_TOKENS):
    return {"messages": [{"role": "user", "content": prompt}],
            "reasoning": {"effort": effort}, "usage": {"include": True}, "max_tokens": max_tokens,
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "answer", "strict": True, "schema": schema}}}


def openrouter(url, body=None):
    # One call to the OpenRouter API; body None means GET
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=data, headers={"Authorization": f"Bearer {openrouter_key()}",
                                                              "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"OpenRouter {error.code}: {error.read().decode()[:300]}")
    except OSError as error:  # no connection or a timeout: counts as one failure, like an HTTP error
        raise RuntimeError(f"OpenRouter unreachable: {error}")


def parse_completion(data):
    try:
        return json.loads(data["choices"][0]["message"]["content"]), data.get("usage")
    except (KeyError, TypeError, json.JSONDecodeError):
        raise ValueError(f"unexpected OpenRouter answer: {str(data)[:300]}")


def ask_openrouter(prompt, effort, model, schema, max_tokens=OPENROUTER_MAX_TOKENS):
    # Returns the JSON answer (matching schema) and the token usage, which includes the cost
    _, data = openrouter(OPENROUTER_URL, {"model": model, **request_body(prompt, effort, schema, max_tokens)})
    return parse_completion(data)


def build_prompt(messages, teacher_turns):
    return "\n\n".join([INSTRUCTIONS, "", "CONVERSATION"] + conversation_lines(messages, teacher_turns))


def conversation_lines(messages, teacher_turns=()):
    # The conversation (without the system turn) as labelled blocks, with a numbered placeholder and a length
    # for each empty reply. judge.py shows conversations the same way.
    indexes = [t["index"] for t in teacher_turns]
    lines = []
    for i, message in enumerate(messages):
        if i == 0:
            continue
        if i in indexes:
            n = indexes.index(i)
            lines.append(f"COACH:\n[REPLY {n + 1}] ({length_hint(teacher_turns[n]['type'])})")
        elif message["role"] == "user":
            lines.append(f"PLAYER:\n{message['content']}")
        elif message["role"] == "tool":
            lines.append(f"ENGINE CHECK:\n{message['content']}")
        elif message.get("tool_calls"):
            lines.append(f"COACH: (asks the engine about {message['tool_calls'][0]['function']['arguments']['move']})")
        else:
            lines.append(f"COACH:\n{message['content']}")
    return lines


def answer_conversation(row, model):
    replies, usage = ask(build_prompt(row["messages"], row["teacher_turns"]), row["effort"], model)
    return fill(row, replies, usage, model)


def fill(row, replies, usage, model):
    indexes = [turn["index"] for turn in row["teacher_turns"]]
    if len(replies) != len(indexes) or not all(r.strip() for r in replies):
        raise ValueError(f"expected {len(indexes)} replies, got {len(replies)}")
    messages = [dict(m) for m in row["messages"]]
    for i, reply in zip(indexes, replies):
        messages[i]["content"] = reply.strip()
    answered = {**row, "messages": messages, "teacher_model": model}
    if usage:
        answered["teacher_usage"] = usage
    return answered


def run_batches(requests, model, state_path, on_result):
    # The OpenRouter Batch API: the same chat requests at about half the price, answered within 24 hours (usually
    # minutes). requests: [(custom_id, body)]. on_result(custom_id, completion or None, error) is called once per
    # finished request. Submitted batch ids are kept in state_path, so a rerun collects them instead of paying
    # twice. Only BATCHES_IN_FLIGHT run at once, since each submit checks its worst-case cost against the balance.
    state_path = Path(state_path)
    state = json.loads(state_path.read_text()) if state_path.exists() else {}  # batch id -> custom ids
    pending = {i for ids in state.values() for i in ids}
    new = [(i, body) for i, body in requests if i not in pending]
    total_cost = 0.0
    while state or new:
        while new and len(state) < BATCHES_IN_FLIGHT:
            chunk, new = new[:BATCH_SIZE], new[BATCH_SIZE:]
            # Field order matters: OpenRouter reads the body as a stream and wants "requests" last
            _, batch = openrouter(BATCHES_URL, {"endpoint": "/v1/chat/completions", "model": model, "requests": [
                {"custom_id": i, "body": {"model": model, **body}} for i, body in chunk]})
            state[batch["id"]] = [i for i, _ in chunk]
            state_path.write_text(json.dumps(state))
            print(f"submitted {batch['id']} with {len(chunk)} requests ({len(new)} left to submit)", flush=True)
        time.sleep(BATCH_POLL_SECONDS)
        for batch_id, ids in list(state.items()):
            try:
                _, batch = openrouter(f"{BATCHES_URL}/{batch_id}")
            except RuntimeError as error:  # 503 right after submitting, or a passing network error
                print(f"{batch_id}: {str(error)[:120]}", flush=True)
                continue
            if batch["status"] in ("validating", "in_progress", "finalizing"):
                continue
            if batch["status"] != "completed":
                print(f"{batch_id} {batch['status']}: {batch.get('error')}", flush=True)
            results, cursor = [], None
            while True:
                _, page = openrouter(f"{BATCHES_URL}/{batch_id}/results?limit=500" + (f"&cursor={cursor}" if cursor else ""))
                results += page["data"]
                cursor = page.get("next_cursor")
                if not page.get("has_more") or not cursor:
                    break
            for result in results:
                response = result.get("response") or {}
                on_result(result["custom_id"], None if result.get("error") else response.get("body", response),
                          result.get("error"))
            cost = (batch.get("usage") or {}).get("cost") or 0
            total_cost += cost
            print(f"{batch_id}: {len(results)} of {len(ids)} results, cost ${cost:.2f} (${total_cost:.2f} so far)", flush=True)
            del state[batch_id]
            state_path.write_text(json.dumps(state))
    state_path.unlink(missing_ok=True)


def answer_in_batches(todo, model, output):
    rows = {row["id"]: row for row in todo}
    requests = [(row["id"], request_body(build_prompt(row["messages"], row["teacher_turns"]), row["effort"], REPLY_SCHEMA))
                for row in todo]
    with open(output, "a") as out:
        def on_result(custom_id, completion, error):
            try:
                if error:
                    raise ValueError(str(error)[:200])
                replies, usage = parse_completion(completion)
                out.write(json.dumps(fill(rows[custom_id], replies["replies"], usage, model)) + "\n")
                out.flush()
            except (KeyError, TypeError, ValueError) as problem:
                print(f"failed {custom_id}: {problem}", flush=True)
        run_batches(requests, model, output + ".batches.json", on_result)


def main():
    parser = argparse.ArgumentParser(description="Fill teacher turns with GPT-6.3 Astra via the Codex CLI")
    parser.add_argument("--input", required=True, help="conversations.py output")
    parser.add_argument("--output", required=True, help="answered conversations, appended to")
    parser.add_argument("--num", type=int, help="only the first N conversations")
    parser.add_argument("--model", default=MODEL, help="Codex model, or an OpenRouter model id with a slash")
    parser.add_argument("--batch", action="store_true", help="OpenRouter Batch API: about half the price, slower")
    args = parser.parse_args()

    with open(args.input) as f:
        rows = [json.loads(line) for line in f][:args.num]
    done = set()
    if Path(args.output).exists():
        with open(args.output) as f:
            done = {json.loads(line)["id"] for line in f}
    todo = [row for row in rows if row["id"] not in done and row["effort"]]
    print(f"{len(todo)} conversations to answer ({len(done)} already done)", flush=True)

    if args.batch:
        answer_in_batches(todo, args.model, args.output)
        todo = []
    failures = finished = 0
    with ThreadPoolExecutor(WORKERS) as pool, open(args.output, "a") as out:
        futures = {pool.submit(answer_conversation, row, args.model): row["id"] for row in todo}
        for future in as_completed(futures):
            try:
                answered = future.result()
            except (RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
                failures += 1
                print(f"failed {futures[future]}: {error}", flush=True)
                if failures >= MAX_FAILURES_IN_A_ROW:
                    print("Stopping: several failures in a row. Rerun later to continue.")
                    pool.shutdown(cancel_futures=True)
                    break
                continue
            failures = 0
            finished += 1
            out.write(json.dumps(answered) + "\n")
            out.flush()
            print(f"{finished}/{len(todo)} {answered['id']}", flush=True)

    # Conversations with only code turns need no teacher, so they go straight to the output
    with open(args.output, "a") as out:
        for row in rows:
            if row["id"] not in done and not row["effort"]:
                out.write(json.dumps({**row, "teacher_model": None}) + "\n")


if __name__ == "__main__":
    main()
