# Checks the service without a GPU: python test_serving.py
#
#   1. The messages it builds from app requests are the same text as in the eval conversations.
#   2. Gemma's chat template renders our tool calls (sent the way HTTP needs them) like the training rows.
#   3. A stand-in for vLLM, the service and the real backend answer a question end to end, with a check_move
#      call and clickable moves, on a game without evals.

import io
import json
import os
import re
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import chess
import chess.pgn
import httpx
from transformers import AutoTokenizer

MODELS = Path(__file__).resolve().parents[1]
DATA = MODELS / "data" / "processed"
ADAPTER = MODELS / "data" / "checkpoints" / "gemma12b_v3_lora" / "final"
VLLM_PORT, COACH_PORT, BACKEND_PORT = 8901, 8900, 8902

os.environ["VLLM_URL"] = f"http://127.0.0.1:{VLLM_PORT}"
import analysis
import coach
from conversations import view

# A Chess.com game: no evals, no increment in the time control, no Opening header
PGN = """[Site "Chess.com"]
[White "a"]
[Black "b"]
[Result "1-0"]
[ECO "C62"]
[ECOUrl "https://www.chess.com/openings/Ruy-Lopez-Opening-Steinitz-Defense-4.d4-Bd7"]
[WhiteElo "1210"]
[BlackElo "1185"]
[TimeControl "600"]
[Termination "a won by checkmate"]

1. e4 e5 2. Nf3 d6 3. Bc4 Bg4 4. Nc3 g6 5. Nxe5 Bxd1 6. Bxf7+ Ke7 7. Nd5# 1-0"""


def read(path):
    with open(DATA / path) as f:
        return [json.loads(line) for line in f]


def request(question, fen, moves=(), pgn="", color=None, conversation=(), references=()):
    return {"version": 1, "question": question, "position": {"fen": fen, "initial_fen": None, "moves": list(moves)},
            "game": {"pgn": pgn, "headers": {}}, "analysis": None, "references": list(references), "unresolved": [],
            "moments": [], "conversation": list(conversation), "player": {"color": color, "rating": None, "weaknesses": []}}


def plain(messages):
    # Without the ids and the JSON string that HTTP needs in tool calls (test_template covers those)
    out = []
    for m in messages:
        m = {k: v for k, v in m.items() if k != "tool_call_id"}
        if m.get("tool_calls"):
            arguments = m["tool_calls"][0]["function"]["arguments"]
            m["tool_calls"] = json.loads(arguments) if isinstance(arguments, str) else arguments
        out.append(m)
    return out


def test_messages():
    # The sheets are the stored ones, since a new search can differ in a line; everything around them is ours
    sheets = {row["fen"]: row for name in ("puzzles/eval_sheets.jsonl", "games/eval_positions_sheets.jsonl") for row in read(name)}
    games = {row["id"]: row for row in read("games/eval_games.jsonl")}
    game_sheets = {row["id"]: row for row in read("games/eval_game_sheets.jsonl")}
    by_moves = {coach.finished_game(g)[0]: id for id, g in games.items()}
    real = analysis.position_sheet, analysis.game_facts
    analysis.position_sheet = lambda fen: sheets[fen]
    analysis.game_facts = lambda pgn: (pgn, game_sheets[by_moves[pgn]])

    same = skipped = 0
    for row in read("conversations/eval_conversations_v3_checked.jsonl"):
        messages, conversation, fen = row["messages"], [], None
        for i, message in enumerate(messages):
            if message["role"] != "user":
                continue
            block, _, question = message["content"].rpartition("\n\nQuestion: ")
            found = re.findall(r"^FEN: (.+)$", block, re.MULTILINE)
            fen = found[-1] if found else fen
            if fen not in sheets:
                skipped += 1  # a sheet built on the fly for training
                break
            color = re.search(r"You played (White|Black)\.", messages[1]["content"])
            app = request(question, fen, pgn=games[row["game_id"]]["pgn"] if row["mode"] == "game" else "",
                          color=color.group(1).lower() if color else None, conversation=conversation)
            assert plain(view(coach.build(app)[0])) == plain(view(messages[:i + 1])), (row["id"], i)
            same += 1
            turn = messages[i + 1:next((n for n in range(i + 1, len(messages)) if messages[n]["role"] == "user"), len(messages))]
            answer = turn[-1]["content"]
            if len(turn) > 1:
                move = turn[0]["tool_calls"][0]["function"]["arguments"]["move"]
                coach.past_answers[coach.answer_key(fen, answer)] = {"position": None if color else {"fen": fen}, "fen": fen,
                                                                       "checks": [(move, turn[1]["content"])]}
            conversation = conversation + chat(question, answer, fen)
    analysis.position_sheet, analysis.game_facts = real
    print(f"1. {same} questions of the eval conversations: same messages as in training ({skipped} skipped)")


def test_template():
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER)
    call = {"name": "check_move", "arguments": {"move": "Nc6"}}
    start = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
    trained = start + [{"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": call}]},
                       {"role": "tool", "name": "check_move", "content": "result"}]
    served = start + [{"role": "assistant", "content": "", "tool_calls": [{"id": "check_0", "type": "function", "function": call}]},
                      {"role": "tool", "name": "check_move", "tool_call_id": "check_0", "content": "result"}]
    texts = [tokenizer.apply_chat_template(m, tools=coach.TOOLS, tokenize=False, add_generation_prompt=True, enable_thinking=False)
             for m in (trained, served)]
    assert texts[0] == texts[1] and "check_move" in texts[0]
    print("2. Tool calls render the same as in training")


class StandIn(BaseHTTPRequestHandler):
    # Answers like vLLM: first a check_move call, then a reply once the check is there
    asked = []
    reply = "4... Nf6 holds. In the game 4... g6 lost to 5. Nxe5. Then Bxd1 6. Bxf7+ and 7. Nd5#. Not 4... Kd7."

    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        StandIn.asked.append(body)
        if body["messages"][-1]["role"] == "tool":
            text = StandIn.reply
        else:
            text = '<|tool_call>call:check_move{move:<|"|>Nf6<|"|>}<tool_call|><|tool_response>'
        self.send_response(200)
        self.end_headers()
        for i in range(0, len(text), 3):  # pieces that cut moves in half
            chunk = {"choices": [{"delta": {"content": text[i:i + 3]}}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


def wait_for(url):
    for _ in range(100):
        try:
            return httpx.get(url)
        except httpx.TransportError:
            time.sleep(0.1)
    raise RuntimeError(f"{url} did not start")


def ask(app):
    response = httpx.post(f"http://127.0.0.1:{BACKEND_PORT}/api/coach/messages", json=app, timeout=120)
    assert response.status_code == 200, response.text
    return [json.loads(line) for line in response.text.splitlines()]


def chat(question, answer, fen):
    return [{"role": role, "text": text, "fen": fen, "lines": []} for role, text in (("player", question), ("coach", answer))]


def test_end_to_end():
    threading.Thread(target=ThreadingHTTPServer(("127.0.0.1", VLLM_PORT), StandIn).serve_forever, daemon=True).start()
    uvicorn = [sys.executable, "-m", "uvicorn", "--log-level", "warning", "--port"]
    servers = [subprocess.Popen([*uvicorn, str(COACH_PORT), "server:app"], cwd=MODELS / "serving"),
               subprocess.Popen([*uvicorn, str(BACKEND_PORT), "app.main:app"], cwd=MODELS.parent / "backend",
                                env={**os.environ, "COACH_PROVIDER": "model",
                                     "COACH_MODEL_URL": f"http://127.0.0.1:{COACH_PORT}/messages"})]
    try:
        assert wait_for(f"http://127.0.0.1:{COACH_PORT}/health").json()["model_ready"]
        wait_for(f"http://127.0.0.1:{BACKEND_PORT}/health")
        assert httpx.post(f"http://127.0.0.1:{COACH_PORT}/prepare", json={"game": {"pgn": PGN}}).json() == {"analyzing": True}

        board = chess.Board()
        played = []
        for move in chess.pgn.read_game(io.StringIO(PGN)).mainline_moves():
            if len(played) < 8:  # after 4... g6, Black's losing move
                board.push(move)
                played.append(move.uci())

        # Black looks at the board after 4... g6, so the question is about the turn where it was played
        events = ask(request("Was Nf6 better?", board.fen(), played, PGN, "black"))
        prompt = StandIn.asked[0]["messages"][1]["content"]
        assert "You played Black." in prompt and "You played 4... g6 here in the game" in prompt and ", Black's biggest, drop" in prompt
        assert "rapid 600+0" in prompt and "C62 Ruy Lopez Opening Steinitz Defense" in prompt
        check = StandIn.asked[1]["messages"][-1]["content"]
        assert check.startswith("Move check: 4... Nf6"), check
        assert events[-1] == {"type": "done"}, events

        # The moves are clickable, a move from no known line (4... Kd7) stays text
        lines = [(len(e["from_moves"]), e["moves"][0]) for e in events if e["type"] == "line"]
        assert lines == [(7, "g8f6"), (7, "g7g6"), (8, "f3e5"), (9, "g4d1"), (10, "c4f7"), (12, "c3d5")], lines
        marked = "".join(e["text"] if e["type"] == "text" else "#" for e in events[:-1])
        assert marked == "# holds. In the game # lost to #. Then # # and #. Not 4... Kd7.", marked
        text = StandIn.reply.replace("... ", "...")  # as the app sends it back

        # A variation gets its position sheet only
        shown = board.fen()
        board.pop()
        before = board.fen()
        board.push_san("Nf6")
        StandIn.asked.clear()
        events = ask(request("What now?", board.fen(), played[:7] + ["g8f6"], PGN, "black"))
        prompt = StandIn.asked[0]["messages"][1]["content"]
        assert prompt.startswith("FEN: ") and "You are White" in prompt
        assert events[0]["text"].startswith("Looking at it from White's side"), events[0]

        # A follow-up sees the engine check behind the last answer again
        StandIn.asked.clear()
        check_roles = ["system", "user", "assistant", "tool", "assistant", "user"]
        ask(request("Why is that?", shown, played, PGN, "black", chat("Was Nf6 better?", text, shown)))
        assert [m["role"] for m in StandIn.asked[0]["messages"]] == check_roles

        # White's move asked about while the board shows Black's: "Why is that?" stays with White's move,
        # a question about the board goes back to the game
        reference = {"text": "Nf6", "position": {"fen": before, "initial_fen": None, "moves": played[:7]}, "move": "g8f6",
                     "line": None, "alternatives": []}
        ask(request("What if I play Nf6?", before, played[:7], PGN, "white", references=[reference]))
        StandIn.asked.clear()
        first = chat("What if I play Nf6?", coach.side_note("Black") + text, before)
        ask(request("Why is that?", before, played[:7], PGN, "white", first))
        messages = StandIn.asked[0]["messages"]
        assert [m["role"] for m in messages] == check_roles and messages[1]["content"].startswith("FEN: ")
        StandIn.asked.clear()
        ask(request("What went wrong?", before, played[:7], PGN, "white", first))
        messages = StandIn.asked[0]["messages"]
        assert len(messages) == 2 and messages[1]["content"].startswith("GAME")
        print("3. End to end through the real backend: tool call, answer, clickable moves and variations work")
    finally:
        for server in servers:
            server.terminate()
        for server in servers:
            server.wait(timeout=20)  # the engines must not keep the service alive


if __name__ == "__main__":
    test_messages()
    test_template()
    test_end_to_end()
