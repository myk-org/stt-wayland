"""Configuration management for STT daemon."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Self

from dotenv import load_dotenv

if TYPE_CHECKING:
    from typing import Final

ERR_NO_API_KEY: Final[str] = "GEMINI_API_KEY environment variable is required. Set it in .env or export it."
MAX_RECORDING_DURATION_DEFAULT: Final[float] = 300.0  # 5 minutes
STT_MODE_BATCH: Final[str] = "batch"
STT_MODE_LIVE: Final[str] = "live"
VALID_STT_MODES: Final[frozenset[str]] = frozenset({STT_MODE_BATCH, STT_MODE_LIVE})
LIVE_MODEL_DEFAULT: Final[str] = "gemini-2.5-flash-native-audio-latest"
ERR_INVALID_MODE: Final[str] = "Invalid STT_MODE '{mode}'. Must be one of: batch, live."


@dataclass(frozen=True, slots=True)
class Config:
    """STT daemon configuration."""

    api_key: str
    model: str
    runtime_dir: Path
    max_recording_duration: float
    mode: str = STT_MODE_BATCH
    live_model: str = LIVE_MODEL_DEFAULT
    language: str | None = None
    live_clipboard: bool = False

    @classmethod
    def from_env(cls) -> Self:
        """Load configuration from environment variables.

        Raises:
            ValueError: If GEMINI_API_KEY is not set or STT_MODE is invalid.

        """
        load_dotenv()

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            msg = ERR_NO_API_KEY
            raise ValueError(msg)

        model = os.getenv("STT_MODEL", "gemini-2.5-flash")

        runtime_dir_str = os.getenv("XDG_RUNTIME_DIR")
        runtime_dir = Path("/tmp") if not runtime_dir_str else Path(runtime_dir_str)  # noqa: S108

        max_recording_str = os.getenv("STT_MAX_RECORDING")
        if max_recording_str:
            try:
                max_recording_duration = float(max_recording_str)
            except ValueError:
                max_recording_duration = MAX_RECORDING_DURATION_DEFAULT
            if max_recording_duration <= 0:
                max_recording_duration = MAX_RECORDING_DURATION_DEFAULT
        else:
            max_recording_duration = MAX_RECORDING_DURATION_DEFAULT

        mode = os.getenv("STT_MODE", STT_MODE_BATCH).strip().lower()
        if mode not in VALID_STT_MODES:
            msg = ERR_INVALID_MODE.format(mode=mode)
            raise ValueError(msg)

        live_model = (os.getenv("GEMINI_LIVE_MODEL") or "").strip() or LIVE_MODEL_DEFAULT
        language = (os.getenv("STT_LANGUAGE") or "").strip() or None
        live_clipboard = (os.getenv("STT_LIVE_CLIPBOARD") or "").strip().lower() in {"1", "true", "yes", "on"}

        return cls(
            api_key=api_key,
            model=model,
            runtime_dir=runtime_dir,
            max_recording_duration=max_recording_duration,
            mode=mode,
            live_model=live_model,
            language=language,
            live_clipboard=live_clipboard,
        )

    @property
    def is_live(self) -> bool:
        """Whether live streaming STT mode is configured."""
        return self.mode == STT_MODE_LIVE

    @property
    def pid_file(self) -> Path:
        """Path to PID file."""
        return self.runtime_dir / "stt-wayland.pid"
