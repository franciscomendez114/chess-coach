import json

import chess
import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

# Byrne - Fischer, New York 1956, after 17. Kf1. Black plays 17...Be6.
FISCHER = (
    "Nf3 Nf6 c4 g6 Nc3 Bg7 d4 O-O Bf4 d5 Qb3 dxc4 Qxc4 c6 e4 Nbd7 Rd1 Nb6 Qc5 Bg4 Bg5 Na4 "
    "Qa3 Nxc3 bxc3 Nxe4 Bxe7 Qb6 Bc4 Nxc3 Bc5 Rfe8+ Kf1"
).split()


def play(sans):
    board = chess.Board()
    return [board.push_san(s).uci() for s in sans], board


def position(sans):
    moves, board = play(sans)
    return {"fen": board.fen(), "moves": moves}


def line(sans, then, cp):
    _, board = play(sans)
    return {"moves": [board.push_san(s).uci() for s in then], "score": {"type": "cp", "value": cp}}


BE6 = line(FISCHER, ["Be6", "Bxb6", "Bxc4+", "Kg1", "Ne2+", "Kf1", "Nxd4+"], -250)
QC7 = line(FISCHER, ["Qc7", "Rd3"], 150)


def reference(ln):
    return {
        "text": "move",
        "position": position(FISCHER),
        "move": ln["moves"][0],
        "line": ln,
        "alternatives": [BE6, QC7],
    }


def body(question, **extra):
    return {
        "question": question,
        "position": position(FISCHER),
        "analysis": {"depth": 16, "lines": [BE6, QC7]},
        **extra,
    }


def ask(client, payload):
    response = client.post("/api/coach/messages", json=payload)
    assert response.status_code == 200, response.text
    events = [json.loads(row) for row in response.text.splitlines()]
    return events, "".join(e.get("text", "") for e in events)


@pytest.fixture
def client():
    with TestClient(create_app(Settings(coach_provider="mock", mock_word_delay=0))) as c:
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "coach": "mock"}


def test_why_explains_queen_sacrifice(client):
    events, text = ask(client, body("Why is Be6 good?", references=[reference(BE6)]))
    assert "queen on b6 can be taken" in text
    assert "Black is winning (-2.5)" in text
    assert any(e["type"] == "line" for e in events)
    assert events[-1] == {"type": "done"}


def test_compare(client):
    _, text = ask(client, body("Would Qc7 be better instead?", references=[reference(QC7)]))
    assert "Be6 is much better than Qc7" in text


def test_explore_a_reply(client):
    after = [*FISCHER, "Be6"]
    reply = line(after, ["Bxe6", "Qb5+", "Kg1", "Ne2+"], -900)
    ref = {
        "text": "Bxe6",
        "position": position(after),
        "move": reply["moves"][0],
        "line": reply,
        "alternatives": [line(after, ["Bxb6", "Bxc4+"], -250), reply],
    }
    _, text = ask(client, body("What if White replies Bxe6?", references=[ref]))
    assert "Black's best answer is Qb5+" in text
    assert "not White's toughest" in text


@pytest.mark.parametrize(
    "question",
    ["Who is better?", "Give me a hint", "What should I play?", "Where did I go wrong?", "hello"],
)
def test_general_questions_always_answer(client, question):
    bare = {"question": question, "position": {"fen": chess.STARTING_FEN}}
    for payload in (body(question), bare):
        events, text = ask(client, payload)
        assert len(text) > 20
        assert events[-1]["type"] == "done"


def test_challenge_restates_the_line(client):
    conversation = [
        {"role": "coach", "text": "", "lines": [{"from_moves": play(FISCHER)[0], "moves": BE6["moves"]}]}
    ]
    _, text = ask(client, body("Are you sure?", conversation=conversation))
    assert "fair challenge" in text and "depth 16" in text


def test_moments_respect_player_color(client):
    moment = {
        "position": position(FISCHER[:20]),
        "move": play(FISCHER[:21])[0][-1],
        "best": line(FISCHER[:20], ["Be2", "Nfd7"], 30),
        "severity": "mistake",
        "win_before": 52,
        "win_after": 35,
    }
    _, text = ask(client, body("Where did I go wrong?", moments=[moment]))
    assert "52% to 35%" in text
    _, text = ask(
        client, body("Where did I go wrong?", moments=[moment], player={"color": "black"})
    )
    assert "52%" not in text


def test_unresolved(client):
    _, text = ask(client, body("Why not Qh8?", unresolved=["Qh8"]))
    assert "can't find a legal way to play Qh8" in text


def test_rejects_illegal_input(client):
    def status(payload):
        return client.post("/api/coach/messages", json=payload).status_code

    assert status(body("  ")) == 422
    illegal = {"fen": chess.STARTING_FEN, "moves": ["e2e5"]}
    mismatch = {"fen": chess.STARTING_FEN, "moves": ["e2e4"]}
    garbage = {"fen": "not a fen"}
    for bad in (illegal, mismatch, garbage):
        assert status({"question": "hi", "position": bad}) == 422


def with_http(handler, settings):
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return TestClient(create_app(settings, http))


MODEL = Settings(coach_provider="model", coach_model_url="http://model/ask")


def test_model_provider_drops_illegal_lines():
    def handler(request):
        assert json.loads(request.content)["question"] == "hi"
        rows = [
            {"type": "text", "text": "Look:"},
            {"type": "line", "from_moves": [], "moves": ["e2e5"]},
            {"type": "line", "from_moves": [], "moves": ["e2e4"]},
            {"type": "done"},
        ]
        return httpx.Response(200, text="\n".join(map(json.dumps, rows)))

    with with_http(handler, MODEL) as c:
        events, _ = ask(c, body("hi"))
    assert [e["moves"] for e in events if e["type"] == "line"] == [["e2e4"]]
    assert events[-1]["type"] == "done"


def test_model_failure_is_an_error_event():
    with with_http(lambda r: httpx.Response(500), MODEL) as c:
        events, _ = ask(c, body("hi"))
    assert events[-1]["type"] == "error"


def test_chesscom_import():
    calls = []

    def handler(request):
        url = str(request.url)
        calls.append(url)
        if "nobody1" in url:
            return httpx.Response(404)
        if url.endswith("/archives"):
            root = "https://api.chess.com/pub/player/someone/games"
            return httpx.Response(200, json={"archives": [f"{root}/2024/01", f"{root}/2024/02"]})
        assert url.endswith("/2024/02")
        game = {
            "url": "https://www.chess.com/game/live/1",
            "pgn": "1. e4 *",
            "rules": "chess",
            "time_class": "blitz",
            "end_time": 1,
            "white": {"username": "Someone", "rating": 1500, "result": "win"},
            "black": {"username": "Other", "rating": 1490, "result": "resigned"},
        }
        return httpx.Response(200, json={"games": [game, {**game, "rules": "chess960"}]})

    with with_http(handler, Settings(coach_provider="mock")) as c:
        data = c.get("/api/games/chesscom/Someone").json()
        assert data["months"] == ["2024-02", "2024-01"]
        assert [g["result"] for g in data["games"]] == ["1-0"]
        c.get("/api/games/chesscom/Someone")
        assert len(calls) == 2  # Served from the cache.
        c.get("/api/games/chesscom/Someone?refresh=true")
        assert len(calls) == 4
        assert c.get("/api/games/chesscom/nobody1").status_code == 404
        assert c.get("/api/games/chesscom/bad.name").status_code == 422
