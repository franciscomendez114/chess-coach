from collections.abc import AsyncIterator
from typing import Protocol

from app.schemas.coach import CoachEvent, CoachRequest


class CoachProvider(Protocol):
    """Anything that can answer a coaching question.

    Yield text, line and suggestions events. The API layer verifies lines, handles
    exceptions, and sends the final done event.
    """

    name: str

    def answer(self, request: CoachRequest) -> AsyncIterator[CoachEvent]: ...
