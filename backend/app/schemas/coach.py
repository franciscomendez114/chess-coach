"""The coach contract: the boundary between the website and any coaching model.

Moves are UCI. Scores are from White's point of view. Every position carries the
full move path from its starting position, so the server can replay and verify it.
"""

from typing import Annotated, Literal

import chess
from pydantic import BaseModel, Field, TypeAdapter, field_validator, model_validator

Uci = Annotated[str, Field(pattern=r"^[a-h][1-8][a-h][1-8][qrbn]?$")]


def replay(board: chess.Board, moves: list[str]) -> chess.Board:
    """Return a copy of board with moves played. Raises ValueError if one is illegal."""
    board = board.copy()
    for uci in moves:
        move = chess.Move.from_uci(uci)
        if move not in board.legal_moves:
            raise ValueError(f"illegal move {uci} in position {board.fen()}")
        board.push(move)
    return board


class Score(BaseModel):
    type: Literal["cp", "mate"]
    value: int
    """Centipawns, or moves to mate. Positive favours White."""


class Line(BaseModel):
    moves: list[Uci] = Field(min_length=1, max_length=60)
    score: Score


class Position(BaseModel):
    fen: str = Field(max_length=120)
    initial_fen: str | None = Field(default=None, max_length=120)
    moves: list[Uci] = Field(default_factory=list, max_length=1000)

    @model_validator(mode="after")
    def check(self) -> "Position":
        start = chess.Board(self.initial_fen) if self.initial_fen else chess.Board()
        if not start.is_valid():
            raise ValueError("initial position is not valid")
        claimed = chess.Board(self.fen)
        actual = replay(start, self.moves)
        # Placement, side to move and castling rights. En passant notation varies by library.
        if actual.fen().split()[:3] != claimed.fen().split()[:3]:
            raise ValueError("fen does not match the position reached by moves")
        return self

    def board(self) -> chess.Board:
        start = chess.Board(self.initial_fen) if self.initial_fen else chess.Board()
        return replay(start, self.moves)


class Analysis(BaseModel):
    engine: str = Field(default="stockfish", max_length=60)
    depth: int = Field(ge=0, le=100)
    lines: list[Line] = Field(default_factory=list, max_length=10)


class Reference(BaseModel):
    """A move the player named, resolved to the exact position it would be played in."""

    text: str = Field(max_length=20)
    position: Position
    move: Uci
    line: Line | None = None
    """Best play after the move. Starts with the move itself."""
    alternatives: list[Line] = Field(default_factory=list, max_length=10)
    """The engine's top choices in the same position."""

    @model_validator(mode="after")
    def check(self) -> "Reference":
        board = self.position.board()
        replay(board, [self.move])
        if self.line:
            if self.line.moves[0] != self.move:
                raise ValueError("a reference line must start with the referenced move")
            replay(board, self.line.moves)
        for line in self.alternatives:
            replay(board, line.moves)
        return self


class Moment(BaseModel):
    """A point in the game where the evaluation swung."""

    position: Position
    move: Uci
    best: Line | None = None
    severity: Literal["inaccuracy", "mistake", "blunder"]
    win_before: float = Field(ge=0, le=100)
    win_after: float = Field(ge=0, le=100)
    """Winning chances in percent for the player who moved."""

    @model_validator(mode="after")
    def check(self) -> "Moment":
        board = self.position.board()
        replay(board, [self.move])
        if self.best:
            replay(board, self.best.moves)
        return self


class DiscussedLine(BaseModel):
    from_moves: list[Uci] = Field(default_factory=list, max_length=1000)
    moves: list[Uci] = Field(max_length=60)


class Turn(BaseModel):
    role: Literal["player", "coach"]
    text: str = Field(max_length=8000)
    fen: str | None = Field(default=None, max_length=120)
    lines: list[DiscussedLine] = Field(default_factory=list, max_length=20)


class Game(BaseModel):
    pgn: str = Field(default="", max_length=100_000)
    headers: dict[str, str] = Field(default_factory=dict)


class Player(BaseModel):
    color: Literal["white", "black"] | None = None
    rating: int | None = Field(default=None, ge=0, le=4000)
    weaknesses: list[str] = Field(default_factory=list, max_length=20)


class CoachRequest(BaseModel):
    version: Literal[1] = 1
    question: str = Field(min_length=1, max_length=2000)
    position: Position
    game: Game | None = None
    analysis: Analysis | None = None
    references: list[Reference] = Field(default_factory=list, max_length=6)
    unresolved: list[str] = Field(default_factory=list, max_length=6)
    """Moves the player named that are not legal in any position under discussion."""
    moments: list[Moment] = Field(default_factory=list, max_length=60)
    conversation: list[Turn] = Field(default_factory=list, max_length=60)
    player: Player = Field(default_factory=Player)

    @field_validator("question")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question is empty")
        return value.strip()

    @model_validator(mode="after")
    def check(self) -> "CoachRequest":
        board = self.position.board()
        for line in self.analysis.lines if self.analysis else []:
            replay(board, line.moves)
        return self


class TextEvent(BaseModel):
    type: Literal["text"] = "text"
    text: str


class LineEvent(BaseModel):
    """Moves the player can click. from_moves locates the starting position."""

    type: Literal["line"] = "line"
    from_moves: list[Uci]
    moves: list[Uci] = Field(min_length=1)


class SuggestionsEvent(BaseModel):
    type: Literal["suggestions"] = "suggestions"
    questions: list[str]


class ErrorEvent(BaseModel):
    type: Literal["error"] = "error"
    message: str


class DoneEvent(BaseModel):
    type: Literal["done"] = "done"


CoachEvent = Annotated[
    TextEvent | LineEvent | SuggestionsEvent | ErrorEvent | DoneEvent,
    Field(discriminator="type"),
]
coach_event = TypeAdapter(CoachEvent)
