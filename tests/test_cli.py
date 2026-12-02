"""Tests for CLI and daemon wiring."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

import stt_wayland.transcription as transcription_mod
from stt_wayland.__main__ import main
from stt_wayland.config import LIVE_MODEL_DEFAULT, STT_MODE_BATCH, STT_MODE_LIVE, Config
from stt_wayland.daemon import STTDaemon, run
from stt_wayland.transcription import GeminiLiveTranscriber, GeminiTranscriber, TranscriptDeltaTracker


class TestTranscriptionModuleExports:
    """Test transcription package exports."""

    def test_transcribers_importable_from_package(self) -> None:
        """Test that batch and live transcription classes can be imported from package."""
        assert GeminiTranscriber is not None
        assert GeminiLiveTranscriber is not None
        assert TranscriptDeltaTracker is not None

    def test_all_includes_batch_and_live_exports(self) -> None:
        """Test that __all__ includes GeminiTranscriber, GeminiLiveTranscriber, and TranscriptDeltaTracker."""
        assert "GeminiTranscriber" in transcription_mod.__all__
        assert "GeminiLiveTranscriber" in transcription_mod.__all__
        assert "TranscriptDeltaTracker" in transcription_mod.__all__


class TestMainArguments:
    """Test CLI argument parsing."""

    @patch("stt_wayland.__main__.run")
    def test_default_flags(self, mock_run: MagicMock) -> None:
        """Test default flags when none are provided."""
        with patch("sys.argv", ["stt-daemon"]):
            main()

        mock_run.assert_called_once()
        _, kwargs = mock_run.call_args
        assert kwargs["refine"] is False
        assert kwargs["format_output"] is False
        assert kwargs["instruction_keyword"] is None
        assert kwargs["ask_keyword"] is None
        assert kwargs["live"] is False

    @patch("stt_wayland.__main__.run")
    def test_live_flag_passes_live_true(self, mock_run: MagicMock) -> None:
        """Test that --live passes live=True to run()."""
        with patch("sys.argv", ["stt-daemon", "--live"]):
            main()

        mock_run.assert_called_once()
        _, kwargs = mock_run.call_args
        assert kwargs["live"] is True
        assert kwargs["refine"] is False
        assert kwargs["format_output"] is False
        assert kwargs["instruction_keyword"] is None
        assert kwargs["ask_keyword"] is None

    @pytest.mark.parametrize(
        "extra_args",
        [
            ["--refine"],
            ["--format"],
            ["--refine", "--format"],
            ["--instruction-keyword", "boom"],
            ["--ask-keyword", "hey"],
        ],
    )
    @patch("stt_wayland.__main__.run")
    def test_live_flag_incompatible_with_batch_options(self, mock_run: MagicMock, extra_args: list[str]) -> None:
        """Test that --live combined with batch-only options exits with parser error."""
        with patch("sys.argv", ["stt-daemon", "--live", *extra_args]), pytest.raises(SystemExit):
            main()
        mock_run.assert_not_called()

    @patch("stt_wayland.__main__.run")
    def test_main_no_lang_flag(self, mock_run: MagicMock) -> None:
        """Test that --lang flag is not passed to run()."""
        with patch("sys.argv", ["stt-daemon"]):
            main()

        mock_run.assert_called_once()
        _, kwargs = mock_run.call_args
        assert "lang" not in kwargs


class TestSTTDaemonTranscriber:
    """Test that STTDaemon wires batch and live transcribers correctly."""

    @staticmethod
    def _make_config(
        *,
        mode: str = STT_MODE_BATCH,
        live_model: str = LIVE_MODEL_DEFAULT,
        language: str | None = None,
    ) -> Config:
        return Config(
            api_key="test-key",
            model="gemini-2.5-flash",
            runtime_dir=Path("/tmp"),  # noqa: S108
            max_recording_duration=300.0,
            mode=mode,
            live_model=live_model,
            language=language,
        )

    @patch("stt_wayland.daemon.AudioRecorder")
    @patch("stt_wayland.daemon.GeminiLiveTranscriber")
    @patch("stt_wayland.daemon.GeminiTranscriber")
    def test_uses_gemini_transcriber(
        self,
        mock_gemini: MagicMock,
        mock_live: MagicMock,
        _mock_recorder: MagicMock,
    ) -> None:
        """Test that STTDaemon constructs GeminiTranscriber in batch mode."""
        config = self._make_config()

        STTDaemon(config)

        mock_gemini.assert_called_once()
        mock_live.assert_not_called()
        call_kwargs = mock_gemini.call_args.kwargs
        assert call_kwargs.get("api_key") == "test-key"
        assert call_kwargs.get("model") == "gemini-2.5-flash"

    @patch("stt_wayland.daemon.AudioRecorder")
    @patch("stt_wayland.daemon.GeminiTranscriber")
    def test_passes_all_options(self, mock_gemini: MagicMock, _mock_recorder: MagicMock) -> None:
        """Test that STTDaemon passes refine, format_output, instruction_keyword, ask_keyword."""
        config = self._make_config()

        STTDaemon(
            config,
            refine=True,
            format_output=True,
            instruction_keyword="boom",
            ask_keyword="hey",
        )

        mock_gemini.assert_called_once()
        call_kwargs = mock_gemini.call_args.kwargs
        assert call_kwargs.get("refine") is True
        assert call_kwargs.get("format_output") is True
        assert call_kwargs.get("instruction_keyword") == "boom"
        assert call_kwargs.get("ask_keyword") == "hey"

    @patch("stt_wayland.daemon.AudioRecorder")
    @patch("stt_wayland.daemon.GeminiTranscriber")
    def test_does_not_pass_lang(self, mock_gemini: MagicMock, _mock_recorder: MagicMock) -> None:
        """Test that STTDaemon does not pass lang to GeminiTranscriber."""
        config = self._make_config()

        STTDaemon(config)

        mock_gemini.assert_called_once()
        call_kwargs = mock_gemini.call_args.kwargs
        assert "lang" not in call_kwargs

    @pytest.mark.parametrize(
        ("config_mode", "live_flag"),
        [
            (STT_MODE_BATCH, True),
            (STT_MODE_LIVE, False),
            (STT_MODE_LIVE, True),
        ],
    )
    @patch("stt_wayland.daemon.AudioRecorder")
    @patch("stt_wayland.daemon.GeminiLiveTranscriber")
    @patch("stt_wayland.daemon.GeminiTranscriber")
    def test_uses_gemini_live_transcriber(
        self,
        mock_gemini: MagicMock,
        mock_live: MagicMock,
        _mock_recorder: MagicMock,
        config_mode: str,
        live_flag: bool,
    ) -> None:
        """Test STTDaemon creates GeminiLiveTranscriber when live=True or config.mode=='live'."""
        config = self._make_config(mode=config_mode, live_model="gemini-live-custom", language="en-US")

        daemon = STTDaemon(config, live=live_flag)

        mock_live.assert_called_once_with(
            api_key="test-key",
            model="gemini-live-custom",
            language="en-US",
        )
        mock_gemini.assert_not_called()
        assert daemon.transcriber is mock_live.return_value

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"refine": True},
            {"format_output": True},
            {"instruction_keyword": "boom"},
            {"ask_keyword": "hey"},
        ],
    )
    @pytest.mark.parametrize(
        ("config_mode", "live_flag"),
        [
            (STT_MODE_BATCH, True),
            (STT_MODE_LIVE, False),
        ],
    )
    @patch("stt_wayland.daemon.AudioRecorder")
    @patch("stt_wayland.daemon.GeminiLiveTranscriber")
    def test_live_mode_rejects_batch_options(
        self,
        _mock_live: MagicMock,
        _mock_recorder: MagicMock,
        config_mode: str,
        live_flag: bool,
        kwargs: dict[str, Any],
    ) -> None:
        """Test STTDaemon raises ValueError when live mode is combined with batch-only options."""
        config = self._make_config(mode=config_mode)

        with pytest.raises(ValueError, match="Live mode cannot be combined"):
            STTDaemon(config, live=live_flag, **kwargs)


class TestDaemonRunParameter:
    """Test that run() and STTDaemon accept a live parameter."""

    def test_run_has_live_parameter(self) -> None:
        """Test that run() accepts live with default False."""
        param = inspect.signature(run).parameters["live"]
        assert param.default is False

    def test_daemon_init_has_live_parameter(self) -> None:
        """Test that STTDaemon.__init__ accepts live with default False."""
        param = inspect.signature(STTDaemon.__init__).parameters["live"]
        assert param.default is False
