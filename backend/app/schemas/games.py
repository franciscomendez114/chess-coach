from pydantic import BaseModel


class GamePlayer(BaseModel):
    username: str
    rating: int | None = None


class GameSummary(BaseModel):
    id: str
    url: str
    pgn: str
    white: GamePlayer
    black: GamePlayer
    result: str
    time_class: str
    end_time: int


class GameMonth(BaseModel):
    username: str
    months: list[str]
    """Months with games, newest first, as YYYY-MM."""
    month: str | None
    games: list[GameSummary]
