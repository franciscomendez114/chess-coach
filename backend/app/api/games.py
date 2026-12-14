from typing import Annotated

from fastapi import APIRouter, HTTPException, Path, Query, Request

from app.games.chesscom import ChessComError
from app.schemas.games import GameMonth

router = APIRouter(prefix="/games")


@router.get("/chesscom/{username}")
async def chesscom_games(
    request: Request,
    username: Annotated[str, Path(pattern=r"^[A-Za-z0-9_-]{2,50}$")],
    month: Annotated[str | None, Query(pattern=r"^\d{4}-\d{2}$")] = None,
    refresh: bool = False,
) -> GameMonth:
    try:
        return await request.app.state.chesscom.month(username, month, refresh)
    except ChessComError as exc:
        raise HTTPException(exc.status, exc.message) from exc
