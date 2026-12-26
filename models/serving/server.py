# The coach service: takes the backend's coach request and streams the answer as the contract's events, one
# JSON object per line. vLLM with the model has to run at VLLM_URL (start_lab.sh opens a lab GPU there).
#
#   cd models/serving && ../.venv/bin/uvicorn server:app --port 8100
#
# The backend then runs with COACH_PROVIDER=model COACH_MODEL_URL=http://localhost:8100/messages

import json
import logging
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

import analysis
import coach

MODEL_VERSION = "gemma12b_v3"

log = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app):
    yield
    analysis.close()


app = FastAPI(title="Chess coach model", lifespan=lifespan)


def events(request):
    # The answer has already started when something fails, so the error is an event too
    try:
        for event in coach.answer(request):
            yield json.dumps(event) + "\n"
    except httpx.TransportError:
        log.exception("vLLM did not answer")
        yield json.dumps({"type": "error", "message": "The coach model is not running right now. Try again in a minute."}) + "\n"
    except Exception:
        log.exception("could not answer")
        yield json.dumps({"type": "error", "message": "The coach could not finish this answer. Try asking again."}) + "\n"


@app.post("/messages")
def messages(request: dict):
    return StreamingResponse(events(request), media_type="application/x-ndjson")


@app.post("/prepare")
def prepare(request: dict):
    # Called when a player opens a game, with {"game": {"pgn": ...}}, so the first question does not wait for its analysis
    game = coach.finished_game(request["game"])
    if game:
        analysis.prepare_game(game[0])
    return {"analyzing": bool(game)}


@app.get("/health")
def health():
    try:
        ready = httpx.get(f"{coach.VLLM_URL}/health", timeout=3).is_success
    except httpx.TransportError:
        ready = False
    return {"status": "ok", "model": MODEL_VERSION, "model_ready": ready}
