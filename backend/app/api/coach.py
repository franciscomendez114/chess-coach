from collections.abc import AsyncIterator

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from app.coach.guard import guarded
from app.schemas.coach import CoachRequest

router = APIRouter(prefix="/coach")


@router.post("/messages")
async def ask(request: Request, body: CoachRequest) -> StreamingResponse:
    """Answer a question as newline-delimited JSON events."""

    async def stream() -> AsyncIterator[str]:
        async for event in guarded(request.app.state.coach, body):
            yield event.model_dump_json() + "\n"

    return StreamingResponse(
        stream(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
