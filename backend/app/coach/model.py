"""Forwards questions to a separate inference server that speaks the coach contract."""

from collections.abc import AsyncIterator

import httpx

from app.schemas.coach import CoachEvent, CoachRequest, coach_event


class ModelCoach:
    name = "model"

    def __init__(self, http: httpx.AsyncClient, url: str):
        if not url:
            raise ValueError("COACH_MODEL_URL is required when COACH_PROVIDER=model")
        self._http = http
        self._url = url

    async def answer(self, request: CoachRequest) -> AsyncIterator[CoachEvent]:
        async with self._http.stream(
            "POST",
            self._url,
            json=request.model_dump(mode="json"),
            timeout=httpx.Timeout(10, read=120),
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if line.strip():
                    yield coach_event.validate_json(line)
