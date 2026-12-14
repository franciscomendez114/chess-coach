from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI

from app.api import coach, games, health
from app.coach.base import CoachProvider
from app.coach.mock import MockCoach
from app.coach.model import ModelCoach
from app.config import Settings
from app.games.chesscom import ChessComClient


def build_coach(settings: Settings, http: httpx.AsyncClient) -> CoachProvider:
    if settings.coach_provider == "mock":
        return MockCoach(settings.mock_word_delay)
    if settings.coach_provider == "model":
        return ModelCoach(http, settings.coach_model_url)
    raise ValueError(f"unknown COACH_PROVIDER: {settings.coach_provider}")


def create_app(settings: Settings | None = None, http: httpx.AsyncClient | None = None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with http or httpx.AsyncClient(timeout=15) as client:
            app.state.coach = build_coach(settings, client)
            app.state.chesscom = ChessComClient(client)
            yield

    app = FastAPI(title="Chess Coach API", lifespan=lifespan)
    app.include_router(health.router)
    app.include_router(games.router, prefix="/api")
    app.include_router(coach.router, prefix="/api")
    return app


app = create_app()
