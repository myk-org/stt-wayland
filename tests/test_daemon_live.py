"""Tests for STTDaemon live streaming mode lifecycle."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, patch

import pytest

from stt_wayland.config import LIVE_MODEL_DEFAULT, STT_MODE_LIVE, Config
from stt_wayland.daemon import STTDaemon
from stt_wayland.state_machine import Event, State

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path


@dataclass
class _LiveDaemonHarness:
    daemon: STTDaemon
    recorder: MagicMock
    transcriber: MagicMock
    type_text: MagicMock
    paste_text: MagicMock
    copy_to_clipboard: MagicMock
    notify_started: MagicMock
    notify_stopped: MagicMock
    notify_complete: MagicMock
    notify_error: MagicMock

    def current_state(self) -> State:
        """Return the current daemon state without triggering mypy narrowing across transitions."""
        return self.daemon.state_machine.state


def _build_live_daemon(
    tmp_path: Path,
    *,
    live_clipboard: bool = False,
) -> tuple[_LiveDaemonHarness, list[Any]]:
    """Build a live-mode STTDaemon with all external side effects patched."""
    config = Config(
        api_key="test-key",
        model="gemini-2.5-flash",
        runtime_dir=tmp_path,
        max_recording_duration=300.0,
        mode=STT_MODE_LIVE,
        live_model=LIVE_MODEL_DEFAULT,
        language="en-US",
        live_clipboard=live_clipboard,
    )

    patches = [
        patch("stt_wayland.daemon.signal.signal"),
        patch("stt_wayland.daemon.AudioRecorder"),
        patch("stt_wayland.daemon.GeminiLiveTranscriber"),
        patch("stt_wayland.daemon.type_text"),
        patch("stt_wayland.daemon.paste_text"),
        patch("stt_wayland.daemon.copy_to_clipboard"),
        patch("stt_wayland.daemon.notify_recording_started"),
        patch("stt_wayland.daemon.notify_recording_stopped"),
        patch("stt_wayland.daemon.notify_transcription_complete"),
        patch("stt_wayland.daemon.notify_error"),
    ]
    mocks = [p.start() for p in patches]
    (
        _mock_signal,
        mock_recorder_cls,
        mock_transcriber_cls,
        mock_type_text,
        mock_paste_text,
        mock_copy_clipboard,
        mock_notify_started,
        mock_notify_stopped,
        mock_notify_complete,
        mock_notify_error,
    ) = mocks

    recorder = mock_recorder_cls.return_value
    recorder.is_streaming.return_value = False
    recorder.is_recording.return_value = False
    transcriber = mock_transcriber_cls.return_value
    transcriber.stop_streaming.return_value = "hello world"

    daemon = STTDaemon(config)
    harness = _LiveDaemonHarness(
        daemon=daemon,
        recorder=recorder,
        transcriber=transcriber,
        type_text=mock_type_text,
        paste_text=mock_paste_text,
        copy_to_clipboard=mock_copy_clipboard,
        notify_started=mock_notify_started,
        notify_stopped=mock_notify_stopped,
        notify_complete=mock_notify_complete,
        notify_error=mock_notify_error,
    )
    return harness, patches


@pytest.fixture
def make_harness(tmp_path: Path) -> Iterator[Callable[..., _LiveDaemonHarness]]:
    """Factory fixture that creates and auto-cleans live daemon test harnesses."""
    active_patches: list[Any] = []

    def _factory(*, live_clipboard: bool = False) -> _LiveDaemonHarness:
        harness, patches = _build_live_daemon(tmp_path, live_clipboard=live_clipboard)
        active_patches.extend(patches)
        return harness

    yield _factory

    for p in reversed(active_patches):
        p.stop()


class TestSTTDaemonLiveLifecycle:
    """Test full live recording, delta typing, finalization, error abort, and cleanup."""

    def test_start_delta_stop_transcribe_with_clipboard_enabled(self, make_harness: Any) -> None:
        """Test full live lifecycle copies transcript to clipboard when live_clipboard=True."""
        h: _LiveDaemonHarness = make_harness(live_clipboard=True)
        h.transcriber.stop_streaming.return_value = "Hello\nworld"

        # Start recording
        h.daemon._start_recording()
        h.recorder.start_streaming.assert_called_once_with()
        h.transcriber.start_streaming.assert_called_once_with(
            h.recorder,
            on_delta=h.daemon._handle_live_delta,
            on_error=h.daemon._handle_live_error,
        )
        assert h.current_state() == State.RECORDING
        h.notify_started.assert_called_once_with()

        # Receive deltas: single-line uses type_text, multi-line uses paste_text, empty ignored
        h.daemon._handle_live_delta("")
        h.daemon._handle_live_delta("Hello")
        h.daemon._handle_live_delta("\nworld")
        h.type_text.assert_called_once_with("Hello")
        h.paste_text.assert_called_once_with("\nworld")

        # Stop recording
        h.daemon._stop_recording()
        h.recorder.stop_streaming.assert_called_once_with()
        assert h.current_state() == State.TRANSCRIBING
        h.notify_stopped.assert_called_once_with()
        assert h.daemon.state_machine._event_queue.get_nowait() == Event.RECORDING_STOPPED

        # Finalize live transcription
        h.daemon._transcribe_audio()
        h.transcriber.stop_streaming.assert_called_once_with()
        h.copy_to_clipboard.assert_called_once_with("Hello\nworld")
        h.notify_complete.assert_called_once_with()
        assert h.current_state() == State.IDLE

    def test_transcribe_skips_clipboard_when_disabled(self, make_harness: Any) -> None:
        """Test _transcribe_audio skips copy_to_clipboard when live_clipboard=False."""
        h: _LiveDaemonHarness = make_harness(live_clipboard=False)
        h.transcriber.stop_streaming.return_value = "spoken text"
        h.daemon.state_machine.set_state(State.TRANSCRIBING)

        h.daemon._transcribe_audio()

        h.copy_to_clipboard.assert_not_called()
        h.notify_complete.assert_called_once_with()
        assert h.daemon.state_machine.state == State.IDLE

    def test_transcribe_handles_silence_cleanly(self, make_harness: Any) -> None:
        """Test _transcribe_audio returns to IDLE without clipboard or completion notification on silence."""
        h: _LiveDaemonHarness = make_harness(live_clipboard=True)
        h.transcriber.stop_streaming.return_value = ""
        h.daemon.state_machine.set_state(State.TRANSCRIBING)

        h.daemon._transcribe_audio()

        h.copy_to_clipboard.assert_not_called()
        h.notify_complete.assert_not_called()
        h.notify_error.assert_not_called()
        assert h.daemon.state_machine.state == State.IDLE

    def test_transcribe_error_notifies_and_returns_idle(self, make_harness: Any) -> None:
        """Test _transcribe_audio handles stop_streaming error cleanly."""
        h: _LiveDaemonHarness = make_harness(live_clipboard=False)
        h.transcriber.stop_streaming.side_effect = RuntimeError("stream broke")
        h.daemon.state_machine.set_state(State.TRANSCRIBING)

        h.daemon._transcribe_audio()

        h.notify_error.assert_called_once_with("Transcription failed")
        h.notify_complete.assert_not_called()
        assert h.daemon.state_machine.state == State.IDLE

    def test_start_recording_cleans_up_recorder_if_transcriber_fails(self, make_harness: Any) -> None:
        """Test _start_recording stops streaming recorder when live_transcriber.start_streaming raises."""
        h: _LiveDaemonHarness = make_harness()
        h.recorder.is_streaming.return_value = True
        h.transcriber.start_streaming.side_effect = RuntimeError("connect failed")

        h.daemon._start_recording()

        h.recorder.start_streaming.assert_called_once_with()
        h.recorder.stop_streaming.assert_called_once_with()
        h.notify_error.assert_called_once_with("Failed to start recording")
        assert h.daemon.state_machine._event_queue.get_nowait() == Event.ERROR

    def test_handle_live_error_and_abort_live_recording(self, make_harness: Any) -> None:
        """Test live error abort stops recorder, cancels transcriber, notifies, and returns IDLE."""
        h: _LiveDaemonHarness = make_harness()
        h.daemon.state_machine.set_state(State.RECORDING)
        h.recorder.is_streaming.return_value = True

        h.daemon._handle_live_error(ConnectionError("socket closed"))
        assert h.daemon._live_error_msg == "Live transcription failed: socket closed"

        err_msg = h.daemon._live_error_msg
        assert err_msg is not None
        h.daemon._abort_live_recording(err_msg)

        h.recorder.stop_streaming.assert_called_once_with()
        h.transcriber.cancel.assert_called_once_with()
        h.notify_error.assert_called_once_with("Live transcription failed: socket closed")
        assert h.daemon.state_machine.state == State.IDLE
        assert h.daemon._recording_start_time is None
        assert h.daemon._live_deltas == []

    def test_handle_live_delta_typing_failure_records_error(self, make_harness: Any) -> None:
        """Test typing exception inside _handle_live_delta records _live_error_msg."""
        h: _LiveDaemonHarness = make_harness()
        h.type_text.side_effect = RuntimeError("wtype failed")

        h.daemon._handle_live_delta("hello")

        assert h.daemon._live_error_msg == "Failed to type text"

    def test_cleanup_stops_streaming_recorder_and_closes_transcriber(self, make_harness: Any) -> None:
        """Test _cleanup stops active streaming recorder and closes live transcriber."""
        h: _LiveDaemonHarness = make_harness()
        h.recorder.is_recording.return_value = True
        h.recorder.is_streaming.return_value = True

        h.daemon._cleanup()

        h.recorder.stop_streaming.assert_called_once_with()
        h.recorder.stop_recording.assert_not_called()
        h.transcriber.close.assert_called_once_with()
