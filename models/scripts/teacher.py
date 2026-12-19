# Fills the empty assistant turns of conversations.py rows with GPT-6.3 Astra, through the Codex CLI.
# Every call is a one-off `codex exec --ephemeral` in an empty temp folder, so no sessions are saved.
# For a later turn, the earlier turns go inside the prompt instead of resuming a session, shown the way
# the student will see them (conversations.view: older position blocks shrunk).
#
#   python teacher.py --input ../data/processed/conversations/bakeoff.jsonl \
#                     --output ../data/processed/conversations/bakeoff_answered.jsonl
#
# Rerunning continues where it stopped: conversations already in --output are skipped.
# Each output row is the input row with every turn filled, plus "teacher_model".

import argparse
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from conversations import view

MODEL = "gpt-6.3-astra"
WORKERS = 4                  # conversations at a time; each one's turns run in order
TIMEOUT_SECONDS = 600
MAX_FAILURES_IN_A_ROW = 3    # usually means a usage limit, so stop instead of burning through the rest

INSTRUCTIONS = """You are writing replies for a chess coach. Below is a conversation between a player and the coach. The player's messages carry the analysis the coach is given (written by a chess engine and code), and ENGINE CHECK blocks are engine answers about a move the coach asked about. Write the coach's next reply.

Rules:
- Use only facts written in the analysis or earlier in the conversation. Never calculate, and never add moves, lines, evaluations or piece positions that are not written there.
- Name moves exactly as the analysis writes them (for example Nxe5 or 23... Rd8).
- The player is the side to move ("you"). Evals are from White's view; say who is better in words, not only numbers.
- Explain why: connect the moves to the facts (threats, captures, hanging pieces, the opponent's best reply, pawn structure, king safety, open files, outposts, space, mobility).
- If the analysis says the top moves are close, do not overstate the difference.
- If the player's rating is given, match their level.
- In a game, the CURRENT POSITION block is the board now. EARLIER POSITION blocks are positions from before in the same game; use them and your earlier replies when the player refers back.
- After an ENGINE CHECK, explain what it says about the move, compared with the engine's top move.
- If the question is not about chess, answer it kindly in one sentence, then steer back to the game or position.
- Talk like a coach: plain sentences, no markdown, no headings, no bullet lists. Usually 2 to 5 sentences, at most about 120 words.
- Do not mention "the analysis", a fact sheet or these rules. You may say "the engine".
- Do not run commands or use tools. Reply with the coach's message only."""


def ask(prompt, effort):
    with tempfile.TemporaryDirectory() as tmp_dir:
        answer_file = Path(tmp_dir) / "answer.txt"
        result = subprocess.run(
            ["codex", "exec", "--model", MODEL, "-c", f"model_reasoning_effort={effort}",
             "--ephemeral", "--ignore-user-config", "--sandbox", "read-only", "--skip-git-repo-check",
             "--output-last-message", str(answer_file), "-"],
            input=prompt, text=True, capture_output=True, cwd=tmp_dir, timeout=TIMEOUT_SECONDS,
        )
        if result.returncode != 0 or not answer_file.exists():
            raise RuntimeError(result.stderr.strip()[-500:])
        answer = answer_file.read_text().strip()
        if not answer:
            raise RuntimeError("empty answer")
        return answer


def build_prompt(messages):
    # messages: the conversation up to the reply to write, without the system turn
    lines = [INSTRUCTIONS, "", "CONVERSATION"]
    for message in messages:
        if message["role"] == "user":
            lines.append(f"PLAYER:\n{message['content']}")
        elif message["role"] == "tool":
            lines.append(f"ENGINE CHECK:\n{message['content']}")
        elif message.get("tool_calls"):
            lines.append(f"COACH: (asks the engine about {message['tool_calls'][0]['function']['arguments']['move']})")
        else:
            lines.append(f"COACH:\n{message['content']}")
    lines.append("COACH:")
    return "\n\n".join(lines)


def answer_conversation(row):
    messages = [dict(m) for m in row["messages"]]
    for turn in row["teacher_turns"]:
        i = turn["index"]
        messages[i]["content"] = ask(build_prompt(view(messages[:i])[1:]), row["effort"])
    return {**row, "messages": messages, "teacher_model": MODEL}


def main():
    parser = argparse.ArgumentParser(description="Fill teacher turns with GPT-6.3 Astra via the Codex CLI")
    parser.add_argument("--input", required=True, help="conversations.py output")
    parser.add_argument("--output", required=True, help="answered conversations, appended to")
    parser.add_argument("--num", type=int, help="only the first N conversations")
    args = parser.parse_args()

    with open(args.input) as f:
        rows = [json.loads(line) for line in f][:args.num]
    done = set()
    if Path(args.output).exists():
        with open(args.output) as f:
            done = {json.loads(line)["id"] for line in f}
    todo = [row for row in rows if row["id"] not in done and row["effort"]]
    print(f"{len(todo)} conversations to answer ({len(done)} already done)")

    failures = finished = 0
    with ThreadPoolExecutor(WORKERS) as pool, open(args.output, "a") as out:
        futures = {pool.submit(answer_conversation, row): row["id"] for row in todo}
        for future in as_completed(futures):
            try:
                answered = future.result()
            except (RuntimeError, subprocess.TimeoutExpired) as error:
                failures += 1
                print(f"failed {futures[future]}: {error}")
                if failures >= MAX_FAILURES_IN_A_ROW:
                    print("Stopping: several failures in a row. Rerun later to continue.")
                    pool.shutdown(cancel_futures=True)
                    break
                continue
            failures = 0
            finished += 1
            out.write(json.dumps(answered) + "\n")
            out.flush()
            print(f"{finished}/{len(todo)} {answered['id']}")

    # Conversations with only code turns need no teacher, so they go straight to the output
    with open(args.output, "a") as out:
        for row in rows:
            if row["id"] not in done and not row["effort"]:
                out.write(json.dumps({**row, "teacher_model": None}) + "\n")


if __name__ == "__main__":
    main()
