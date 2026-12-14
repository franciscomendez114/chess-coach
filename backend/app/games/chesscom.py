"""Public game import from Chess.com. No authentication is involved."""

import time
from typing import Any

import httpx

from app.schemas.games import GameMonth, GamePlayer, GameSummary

BASE = "https://api.chess.com/pub/player"
TTL_SECONDS = 300
MAX_ENTRIES = 200


class ChessComError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


class ChessComClient:
    def __init__(self, http: httpx.AsyncClient):
        self._http = http
        self._cache: dict[str, tuple[float, Any]] = {}

    async def _get(self, path: str, refresh: bool = False) -> Any:
        cached = None if refresh else self._cache.get(path)
        if cached and time.monotonic() - cached[0] < TTL_SECONDS:
            return cached[1]
        try:
            response = await self._http.get(
                f"{BASE}/{path}", headers={"User-Agent": "chess-coach"}, follow_redirects=True
            )
        except httpx.HTTPError as exc:
            raise ChessComError(502, "Chess.com could not be reached. Try again shortly.") from exc
        if response.status_code in (404, 410):
            raise ChessComError(404, "Chess.com has no player or games under that name.")
        if response.status_code == 429:
            raise ChessComError(429, "Chess.com is limiting requests. Wait a minute and try again.")
        if response.is_error:
            raise ChessComError(502, f"Chess.com returned an error ({response.status_code}).")
        data = response.json()
        if len(self._cache) >= MAX_ENTRIES:
            self._cache.pop(next(iter(self._cache)))
        self._cache[path] = (time.monotonic(), data)
        return data

    async def month(self, username: str, month: str | None, refresh: bool = False) -> GameMonth:
        name = username.lower()
        archives = (await self._get(f"{name}/games/archives", refresh)).get("archives", [])
        months = ["-".join(url.rstrip("/").split("/")[-2:]) for url in reversed(archives)]
        month = month or (months[0] if months else None)
        if month is None:
            return GameMonth(username=username, months=[], month=None, games=[])
        if month not in months:
            raise ChessComError(404, f"No games found for {month}.")
        path = f"{name}/games/{month.replace('-', '/')}"
        raw = (await self._get(path, refresh)).get("games", [])
        games = [
            _summary(game)
            for game in reversed(raw)
            if game.get("rules") == "chess" and game.get("pgn")
        ]
        return GameMonth(username=username, months=months, month=month, games=games)


def _summary(game: dict[str, Any]) -> GameSummary:
    white, black = game["white"], game["black"]
    if white.get("result") == "win":
        result = "1-0"
    elif black.get("result") == "win":
        result = "0-1"
    else:
        result = "1/2-1/2"
    return GameSummary(
        id=game.get("uuid") or game["url"],
        url=game["url"],
        pgn=game["pgn"],
        white=GamePlayer(username=white["username"], rating=white.get("rating")),
        black=GamePlayer(username=black["username"], rating=black.get("rating")),
        result=result,
        time_class=game.get("time_class", ""),
        end_time=game.get("end_time", 0),
    )
