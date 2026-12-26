# Stockfish work for the coach service: a few engines, each owned by one thread, and a cache of what they
# found. A second request for the same game or position waits for the first instead of repeating it.

import sys
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import chess.engine

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))  # the same sheet code as in training
from fact_sheet import build_sheet, check_move, open_engine, render_sheet
from game_sheet import add_evals, build_game_sheet, render_game_sheet

ENGINES = 4
ENGINE_THREADS = 2
ENGINE_HASH_MB = 256
CACHE_SIZE = 2000

local = threading.local()
jobs = OrderedDict()
jobs_lock = threading.Lock()
engines = []


def start_engine():
    local.engine = open_engine(ENGINE_THREADS, ENGINE_HASH_MB)
    engines.append(local.engine)


def close():
    # An open engine keeps the process from exiting
    pool.shutdown(cancel_futures=True)
    for engine in engines:
        engine.close()


pool = ThreadPoolExecutor(ENGINES, initializer=start_engine)


def run(work, *args):
    try:
        return work(local.engine, *args)
    except chess.engine.EngineTerminatedError:
        start_engine()
        return work(local.engine, *args)


def job(work, *args):
    # The Future for this work, started now unless it already was. Failed work is tried again.
    key = (work.__name__, *args)
    with jobs_lock:
        future = jobs.get(key)
        if future is None or (future.done() and future.exception()):
            future = jobs[key] = pool.submit(run, work, *args)
        jobs.move_to_end(key)
        if len(jobs) > CACHE_SIZE:
            jobs.popitem(last=False)
    return future


def sheet_work(engine, fen):
    sheet = build_sheet(engine, fen)
    return {**sheet, "text": render_sheet(sheet)}


def game_work(engine, pgn):
    # (the game with an eval after every move, its game sheet)
    pgn = add_evals(engine, pgn)
    sheet = build_game_sheet(engine, pgn)
    return pgn, {**sheet, "text": render_game_sheet(sheet)}


def position_sheet(fen):
    return job(sheet_work, fen).result()


def game_facts(pgn):
    return job(game_work, pgn).result()


def prepare_game(pgn):
    job(game_work, pgn)


def move_check(sheet, move):
    return pool.submit(run, check_move, sheet, move).result()
