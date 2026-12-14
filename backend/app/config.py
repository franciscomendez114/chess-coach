import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Settings:
    # "mock" needs nothing else. "model" forwards to COACH_MODEL_URL.
    coach_provider: str = field(default_factory=lambda: os.getenv("COACH_PROVIDER", "mock"))
    coach_model_url: str = field(default_factory=lambda: os.getenv("COACH_MODEL_URL", ""))
    mock_word_delay: float = field(
        default_factory=lambda: float(os.getenv("COACH_MOCK_WORD_DELAY", "0.018"))
    )
