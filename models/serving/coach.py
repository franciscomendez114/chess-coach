# Turns one request of the coach contract (backend/app/schemas/coach.py) into the messages the model was
# trained on, runs the model with its check_move tool, and turns the reply into the contract's events.
#
# The model knows two kinds of chat:
#   game      a finished game: game sheet + position blocks, always at the player's own turn
#   position  one position: its sheet only (variations, the opponent's moves, games that are not finished)

import io
import json
import os
import re
from collections import OrderedDict

import chess
import chess.pgn
import httpx

import analysis  # also puts scripts/ on the path
from conversations import view
from fact_sheet import MOVE_ARG_RE, TOOL_CALL_RE, TOOLS, label_line
from factual_qa import SYSTEM_PROMPT
from game_qa import game_block, position_block
from game_sheet import read_moves

VLLM_URL = os.getenv("VLLM_URL", "http://localhost:8001")
MODEL_NAME = "coach"      # the adapter's name in vLLM's --lora-modules
MAX_NEW_TOKENS = 400      # as in the eval
MAX_QUESTIONS = 3         # training conversations have up to 3 questions
MAX_CHECKS = 2            # check_move calls per question

ANSWERS_KEPT = 5000

# answer_key() -> what the answer was about: {"position": None in a game chat, "fen": the sheet's position,
# "checks": [(move, result)]}. The app sends back only the text of earlier answers, and without the position and
# the engine checks behind them the model makes up reasons in a follow-up.
past_answers = OrderedDict()

# "Why is that?", "How so?": about the last answer, not about the board
FOLLOW_UP_RE = re.compile(r"(?:(?:but|and|so|ok|okay)\W+)?(?:why|how|explain|really|are you sure|what do you mean)\b(?:\W+\w+){0,4}\W*", re.I)

RESULTS = {"1-0", "0-1", "1/2-1/2"}
PIECE_MOVE = r"(?:O-O-O|O-O|[KQRBN][a-h]?[1-8]?x?[a-h][1-8]|[a-h]x[a-h][1-8](?:=[QRBN])?)[+#]?"
PAWN_PUSH = r"[a-h][1-8](?:=[QRBN])?[+#]?"
# "10... Ne4" or "7. d3", or a bare "Ne4". A bare "e4" is a square more often than a move.
MOVE_RE = re.compile(rf"\b(\d+\.(?:\.\.)?)\s?({PIECE_MOVE}|{PAWN_PUSH})(?![\w-])|(?<![\w-])({PIECE_MOVE})(?![\w-])")


def finished_game(game):
    # The game's own moves without variations, as (PGN, position before each move and at the end, moves in UCI,
    # moves as text).
    # None for an analysis board or a game without a result, where a game sheet makes no sense.
    parsed = chess.pgn.read_game(io.StringIO(game["pgn"])) if game else None
    if not parsed or parsed.headers["Result"] not in RESULTS or not parsed.variations:
        return None
    nodes = list(parsed.mainline())
    pgn = parsed.accept(chess.pgn.StringExporter(variations=False))
    return pgn, [parsed.board().fen()] + [n.board().fen() for n in nodes], [n.move.uci() for n in nodes], \
        label_line(parsed.board(), [n.move for n in nodes])


def same_position(a, b):
    # Everything but the en passant field, which chess libraries write differently
    a, b = a.split(), b.split()
    return a[:3] + a[4:] == b[:3] + b[4:]


def own_turn(fens, fen, me):
    # The player's own turn nearest to a position of the game, as an index into its moves: the last one up to
    # it, else the first. Looking at the board after "my" move, that is the turn where it was played.
    at = next((i for i, f in enumerate(fens) if same_position(f, fen)), None)
    if at is None:
        return None
    turns = [i for i, f in enumerate(fens[:-1]) if f.split()[1] == me]
    return max((i for i in turns if i <= at), default=turns[0] if turns else None)


def side_note(color):
    return f"Looking at it from {color}'s side, who is to move here. "


SIDE_NOTE_RE = re.compile("^" + side_note("(?:White|Black)"))


def answer_key(fen, answer):
    # Letters only: the app writes the moves in an answer its own way ("10... Ne4" comes back as "10...Ne4+")
    return fen, re.sub(r"[^A-Za-z]", "", SIDE_NOTE_RE.sub("", answer))


def locate(request):
    # Returns (game or None, ply in the game or None, the position the question is about, "w" or "b" for the player)
    references = request["references"]
    # The app has already worked out where a move named in the question would be played
    position = references[-1]["position"] if references else request["position"]
    last = request["conversation"][-2:]
    if not references and len(last) == 2 and last[0]["fen"] == position["fen"] and FOLLOW_UP_RE.fullmatch(request["question"]):
        before = past_answers.get(answer_key(last[0]["fen"], last[1]["text"]))
        if before and before["position"]:
            position = before["position"]
            references = [position]  # like a move named there
    to_move = position["fen"].split()[1]
    me = (request["player"]["color"] or "")[:1] or to_move

    game = finished_game(request["game"])
    ply = own_turn(game[1], position["fen"], me) if game else None
    if ply is not None and not same_position(game[1][ply], position["fen"]):
        # We would step to another position than the one asked about: not when the question is about a move
        # of the other side ("why Re8?", "what should Black play?"), which our own turn says nothing about
        side = "white" if to_move == "w" else "black"
        if references or (to_move != me and re.search(rf"\b(should|can|could|would) {side}\b", request["question"], re.I)):
            ply = None
    return game, ply, position, me


def tool_messages(checks):
    # Each check as the model's call and the engine's answer
    messages = []
    for n, (move, result) in enumerate(checks):
        messages += [{"role": "assistant", "content": "", "tool_calls": [{"id": f"check_{n}", "type": "function", "function": {
                         "name": "check_move", "arguments": json.dumps({"move": move})}}]},
                     {"role": "tool", "name": "check_move", "tool_call_id": f"check_{n}", "content": result}]
    return messages


def check_line(result):
    # The engine's line in a check, or "" for an illegal move
    found = re.search(r"^Engine line: (.*)$", result, re.MULTILINE)
    return found.group(1) if found else ""


def earlier_turns(request):
    # (position, question, answer) of the answered questions, without our own opening words (side_note) and with
    # moves written as in training: the app sends "10...Ne4"
    turns = request["conversation"]
    return [(q["fen"], q["text"], re.sub(r"(\d\.+)(?=[A-Za-z])", r"\1 ", SIDE_NOTE_RE.sub("", a["text"])))
            for q, a in zip(turns, turns[1:])
            if q["role"] == "player" and a["role"] == "coach" and q["fen"] and a["text"].strip()]


def build(request):
    # Returns (messages, sheet of the current position, moves that lead to it, known lines for clickable moves,
    # the position in a position chat or None in a game chat)
    game, ply, position, me = locate(request)
    # Without a record of an answer (the service restarted), it was about the position shown
    earlier = []
    for fen, question, answer in earlier_turns(request):
        # Without a record (the service restarted), the answer was about the position shown
        about = past_answers.get(answer_key(fen, answer)) or \
            {"position": {"fen": fen} if ply is None else None, "fen": fen, "checks": []}
        earlier.append((about, fen, question, answer))
    lines = []  # (moves up to the start of the line, FEN there, the line as text)

    if ply is None:
        # A position chat never changes position, so only the last questions about this one belong to it
        same = []
        for about, _, question, answer in reversed(earlier):
            if not about["position"] or not same_position(about["fen"], position["fen"]):
                break
            same.insert(0, (None, question, answer, about["checks"]))
        earlier = same
    else:
        pgn, fens, played, _ = game
        pgn, game_sheet = analysis.game_facts(pgn)
        moves, _ = read_moves(chess.pgn.read_game(io.StringIO(pgn)))
        earlier = [(own_turn(fens, fen, me), question, answer, about)
                   for about, fen, question, answer in earlier if not about["position"]]
        earlier = [(at, question, answer, about["checks"] if same_position(about["fen"], fens[at]) else [])
                   for at, question, answer, about in earlier if at is not None]
        lines.append(([], fens[0], game[3]))

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    turns = earlier[1 - MAX_QUESTIONS:] + [(ply, request["question"], None, [])]
    shown = None
    sheet_lines = []
    for n, (at, question, answer, checks) in enumerate(turns):
        content = question
        if n == 0 or at != shown:
            fen, path = (position["fen"], position["moves"]) if at is None else (fens[at], played[:at])
            sheet = analysis.position_sheet(fen)
            block = sheet["text"] if at is None else position_block({"sheet": sheet, "played": moves[at]})
            if n == 0 and at is not None:
                block = game_block(game_sheet, None, "White" if me == "w" else "Black") + "\n\n" + block
            content = f"{block}\n\nQuestion: {question}"
            shown = at
            sheet_lines = [(path, fen, line["san"]) for line in sheet["lines"]] + \
                          [(path, fen, m["line"]) for m in sheet["forcing"]] + sheet_lines  # newest position first
        messages.append({"role": "user", "content": content})
        if answer:
            messages += tool_messages(checks) + [{"role": "assistant", "content": answer}]
            sheet_lines = [(path, fen, check_line(result)) for _, result in checks] + sheet_lines
    lines += sheet_lines

    if ply is not None:
        for mistake in game_sheet["mistakes"]["White"] + game_sheet["mistakes"]["Black"]:
            for key, start in (("better", mistake["ply"]), ("punish", mistake["ply"] + 1)):
                if mistake[key]:
                    lines.append((played[:start], fens[start], mistake[key]["line"]))
    elif game:
        lines.append(([], game[1][0], game[3]))
    return messages, sheet, path, lines, position if ply is None else None


def stream_model(messages):
    # vLLM's text as it is written. tool_choice "none" keeps the tool in the prompt and returns a call as plain
    # text, as in the eval; a call ends with <|tool_response>, where the app has to run it.
    body = {"model": MODEL_NAME, "messages": view(messages), "tools": TOOLS, "tool_choice": "none", "stream": True,
            "temperature": 0, "max_tokens": MAX_NEW_TOKENS, "skip_special_tokens": False,
            "stop": ["<|tool_response>"], "include_stop_str_in_output": True,
            "chat_template_kwargs": {"enable_thinking": False}}
    with httpx.stream("POST", f"{VLLM_URL}/v1/chat/completions", json=body, timeout=httpx.Timeout(10, read=120)) as response:
        if response.is_error:
            raise RuntimeError(f"vLLM answered {response.status_code}: {response.read().decode()[:500]}")
        for row in response.iter_lines():
            if row.startswith("data: ") and row != "data: [DONE]":
                data = json.loads(row[6:])
                if "error" in data:
                    raise RuntimeError(f"vLLM stopped: {data['error']}")
                if data["choices"]:
                    yield data["choices"][0]["delta"].get("content") or ""


def write_reply(messages, sheet, checks):
    # Yields the reply's text, running check_move whenever the model asks for it. Adds each (move, result) to checks.
    while True:
        raw = ""
        for piece in stream_model(messages + tool_messages(checks)):
            # Every special token starts with "<", which a coach's sentence never contains
            if "<" not in raw:
                yield piece.split("<")[0]
            raw += piece
        call = TOOL_CALL_RE.search(raw)
        if not call:
            return
        if len(checks) == MAX_CHECKS:
            yield "I can only check two moves for one question. Ask me about the others next."
            return
        found = MOVE_ARG_RE.search(call.group(2))
        move = re.sub(r"^\d+\.+\s*", "", found.group(1)) if found else ""
        checks.append((move, analysis.move_check(sheet, move)))


def add_line(known, path, fen, text):
    # Every move of a line, under "10... Ne4" and "Ne4": the moves that lead to it, and the move itself
    board = chess.Board(fen)
    path = list(path)
    for token in text.split():
        if re.fullmatch(r"\d+\.+", token):
            continue
        number = f"{board.fullmove_number}{'.' if board.turn else '...'}"
        move = board.push_san(token)
        for name in (f"{number} {token.rstrip('+#')}", token.rstrip("+#")):
            known.setdefault(name, []).append((list(path), move.uci()))
        path.append(move.uci())


def shared(a, b):
    # How many moves two paths have in common from the start
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def link_moves(pieces, known):
    # Text in, contract events out: a move from a known line becomes a "line" event, anything else stays text.
    # The same move can be in several lines; the one closest to the move linked before it is meant.
    last = []

    def events(text):
        nonlocal last
        end = 0
        for match in MOVE_RE.finditer(text):
            number, numbered, bare = match.groups()
            found = known.get(f"{number} {numbered.rstrip('+#')}" if number else bare.rstrip("+#"))
            if not found:
                continue
            path, move = max(found, key=lambda place: shared(place[0] + [place[1]], last))
            last = path + [move]
            if match.start() > end:
                yield {"type": "text", "text": text[end:match.start()]}
            yield {"type": "line", "from_moves": path, "moves": [move]}
            end = match.end()
        if end < len(text):
            yield {"type": "text", "text": text[end:]}

    buffer = ""
    for piece in pieces:
        buffer += piece
        # Up to the last space, but a move number waits for its move ("10. ", not the end of "Qxe5. ")
        ready = re.match(r"(.*\s)?", buffer, re.DOTALL).group()
        ready = re.sub(r"\b\d+\.+\s*$", "", ready)
        yield from events(ready)
        buffer = buffer[len(ready):]
    yield from events(buffer)


def answer(request):
    # The whole answer as contract events
    messages, sheet, here, lines, position = build(request)
    if sheet["game_over"]:
        yield {"type": "text", "text": f"The game is over in this position: {sheet['game_over']}. "
                                       "Step back a move or two and ask me about the position there."}
        return

    known = {}
    for path, fen, text in lines:
        add_line(known, path, fen, text)

    # The sheet speaks to the side to move, so "you" can be the player's opponent
    player = (request["player"]["color"] or "").capitalize()
    if player and player != sheet["side_to_move"]:
        yield {"type": "text", "text": side_note(sheet["side_to_move"])}

    checks = []
    text = ""

    def reply():
        nonlocal text
        linked = 0
        for piece in write_reply(messages, sheet, checks):
            for _, result in checks[linked:]:
                add_line(known, here, sheet["fen"], check_line(result))
            linked = len(checks)
            text += piece
            yield piece

    yield from link_moves(reply(), known)
    past_answers[answer_key(request["position"]["fen"], text)] = {"position": position, "fen": sheet["fen"], "checks": checks}
    if len(past_answers) > ANSWERS_KEPT:
        past_answers.popitem(last=False)
