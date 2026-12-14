"""Checks provider output before it reaches the board."""

import logging
from collections.abc import AsyncIterator

import chess

from app.coach.base import CoachProvider
from app.schemas.coach import (
    CoachEvent,
    CoachRequest,
    DoneEvent,
    ErrorEvent,
    LineEvent,
    replay,
)

log = logging.getLogger(__name__)


async def guarded(provider: CoachProvider, request: CoachRequest) -> AsyncIterator[CoachEvent]:
    start = (
        chess.Board(request.position.initial_fen) if request.position.initial_fen else chess.Board()
    )
    try:
        async for event in provider.answer(request):
            if isinstance(event, DoneEvent):
                break
            if isinstance(event, LineEvent):
                try:
                    replay(replay(start, event.from_moves), event.moves)
                except ValueError as exc:
                    # Illegal moves never become clickable, whatever the model says.
                    log.warning("dropped line from %s: %s", provider.name, exc)
                    continue
            yield event
            if isinstance(event, ErrorEvent):
                return
    except Exception:
        log.exception("coach provider %s failed", provider.name)
        yield ErrorEvent(message="The coach could not finish this answer. Try asking again.")
        return
    yield DoneEvent()
