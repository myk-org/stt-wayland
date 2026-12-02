"""Tests for GeminiLiveTranscriber and TranscriptDeltaTracker."""

from __future__ import annotations

import asyncio
import threading
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import MagicMock, patch

import pytest
from google.genai import types

from stt_wayland.transcription.gemini_live import (
    LIVE_API_VERSION,
    LIVE_MODEL_DEFAULT,
    PCM_MIME_TYPE,
    GeminiLiveTranscriber,
    TranscriptDeltaTracker,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


def _make_transcription_response(
    text: str | None = None,
    *,
    finished: bool = False,
    turn_complete: bool = False,
    generation_complete: bool = False,
) -> SimpleNamespace:
    """Create a fake Gemini Live server response carrying input_transcription."""
    input_transcription = None if text is None and not finished else SimpleNamespace(text=text, finished=finished)
    return SimpleNamespace(
        server_content=SimpleNamespace(
            input_transcription=input_transcription,
            turn_complete=turn_complete,
            generation_complete=generation_complete,
        )
    )


class _FakeRecorder:
    """Minimal AudioRecorder stand-in for streaming tests."""

    def __init__(self, chunks: list[bytes | None], *, block_event: threading.Event | None = None) -> None:
        self._chunks = list(chunks)
        self._index = 0
        self._block_event = block_event

    def read_chunk(self, timeout: float = 0.2) -> bytes | None:
        if self._index < len(self._chunks):
            item = self._chunks[self._index]
            self._index += 1
            return item
        if self._block_event is not None:
            self._block_event.wait(timeout=timeout)
            return b""
        return None


class TestTranscriptDeltaTracker:
    """Test TranscriptDeltaTracker deduplication and spacing normalization."""

    def test_incremental_chunks(self) -> None:
        """Test incremental non-overlapping chunks accumulate cleanly."""
        tracker = TranscriptDeltaTracker()

        assert tracker.add("Hello") == "Hello"
        assert tracker.add(" world") == " world"
        assert tracker.full_text == "Hello world"

    def test_cumulative_prefix_updates(self) -> None:
        """Test cumulative transcripts emit only the newly added suffix."""
        tracker = TranscriptDeltaTracker()

        assert tracker.add("Hello") == "Hello"
        assert tracker.add("Hello world") == " world"
        assert tracker.add("Hello world!") == "!"
        assert tracker.full_text == "Hello world!"

    def test_exact_duplicate_suppressed(self) -> None:
        """Test exact duplicate fragments return empty string."""
        tracker = TranscriptDeltaTracker()

        assert tracker.add("Hello") == "Hello"
        assert tracker.add("Hello") == ""
        assert tracker.full_text == "Hello"

    def test_shorter_prefix_suppressed(self) -> None:
        """Test shorter prefix regression returns empty string."""
        tracker = TranscriptDeltaTracker()

        assert tracker.add("Hello world") == "Hello world"
        assert tracker.add("Hello") == ""
        assert tracker.full_text == "Hello world"

    def test_empty_and_none_inputs(self) -> None:
        """Test empty and None inputs emit nothing and can still close a turn."""
        tracker = TranscriptDeltaTracker()

        assert tracker.add(None) == ""
        assert tracker.add("") == ""
        assert tracker.add("First") == "First"
        assert tracker.add(None, finished=True) == ""
        assert tracker.add("Second") == " Second"
        assert tracker.full_text == "First Second"

    def test_leading_whitespace_stripped_only_on_first_chunk(self) -> None:
        """Test leading whitespace is stripped on the first non-empty chunk only."""
        tracker = TranscriptDeltaTracker()

        assert tracker.add("   ") == ""
        assert tracker.add("  Hello") == "Hello"
        assert tracker.add(" world") == " world"
        assert tracker.full_text == "Hello world"

    def test_subwords_stay_joined_without_spurious_spaces(self) -> None:
        """Test subword tokens join directly with no inserted spaces."""
        tracker = TranscriptDeltaTracker()

        assert tracker.add("trans") == "trans"
        assert tracker.add("crib") == "crib"
        assert tracker.add("ing") == "ing"
        assert tracker.full_text == "transcribing"

    def test_punctuation_attaches_cleanly_without_leading_space(self) -> None:
        """Test punctuation attaches without inserting a leading space even after turn boundary."""
        tracker = TranscriptDeltaTracker()

        assert tracker.add("Hello", finished=True) == "Hello"
        assert tracker.add(",") == ","
        assert tracker.add(" world", finished=True) == " world"
        assert tracker.add("!") == "!"
        assert tracker.full_text == "Hello, world!"

    def test_sentence_end_punctuation_inserts_space_before_next_word(self) -> None:
        """Test sentence-ending punctuation followed by an alphanumeric word inserts a space."""
        tracker = TranscriptDeltaTracker()

        assert tracker.add("Hello.") == "Hello."
        assert tracker.add("World") == " World"
        assert tracker.add("Next?") == "Next?"
        assert tracker.add("Yes") == " Yes"
        assert tracker.full_text == "Hello. WorldNext? Yes"

    def test_finished_and_mark_turn_complete_insert_space_on_next_turn(self) -> None:
        """Test both finished=True and mark_turn_complete() insert a space before the next turn."""
        tracker = TranscriptDeltaTracker()

        assert tracker.add("Turn one", finished=True) == "Turn one"
        assert tracker.add("Turn two") == " Turn two"
        tracker.mark_turn_complete()
        assert tracker.add("Turn three") == " Turn three"
        assert tracker.full_text == "Turn one Turn two Turn three"


class TestGeminiLiveTranscriberConfig:
    """Test GeminiLiveTranscriber initialization and config builder."""

    @patch("stt_wayland.transcription.gemini_live.genai.Client")
    def test_client_initialized_with_v1beta(self, mock_client_cls: MagicMock) -> None:
        """Test genai.Client is initialized with api_key and v1beta http_options."""
        GeminiLiveTranscriber(api_key="secret-key")

        mock_client_cls.assert_called_once_with(
            api_key="secret-key",
            http_options={"api_version": LIVE_API_VERSION},
        )

    @patch("stt_wayland.transcription.gemini_live.genai.Client")
    def test_build_live_config_transcribe_model_uses_text_modality(self, _mock_client_cls: MagicMock) -> None:
        """Test models containing 'transcribe' request TEXT response modality."""
        transcriber = GeminiLiveTranscriber(api_key="k", model="gemini-3.5-transcribe-live")

        cfg = transcriber._build_live_config()

        assert cfg.response_modalities == [types.Modality.TEXT]
        assert cfg.input_audio_transcription is not None
        assert cfg.system_instruction is None

    @patch("stt_wayland.transcription.gemini_live.genai.Client")
    def test_build_live_config_native_audio_model_uses_audio_modality(self, _mock_client_cls: MagicMock) -> None:
        """Test native-audio models request AUDIO response modality."""
        transcriber = GeminiLiveTranscriber(api_key="k", model="gemini-2.5-flash-native-audio-preview")

        cfg = transcriber._build_live_config()

        assert cfg.response_modalities == [types.Modality.AUDIO]

    @patch("stt_wayland.transcription.gemini_live.genai.Client")
    def test_build_live_config_language_system_instruction_fallback(self, _mock_client_cls: MagicMock) -> None:
        """Test language falls back to system_instruction when AudioTranscriptionConfig lacks language_codes."""
        transcriber = GeminiLiveTranscriber(api_key="k", language="  en-US  ")

        with patch.object(types.AudioTranscriptionConfig, "model_fields", {}):
            cfg = transcriber._build_live_config()

        assert cfg.system_instruction == "The user is speaking en-US."

    @patch("stt_wayland.transcription.gemini_live.genai.Client")
    def test_build_live_config_language_codes_when_supported(self, _mock_client_cls: MagicMock) -> None:
        """Test language is passed via AudioTranscriptionConfig(language_codes=...) when supported."""
        transcriber = GeminiLiveTranscriber(api_key="k", language="he-IL")
        fake_audio_cfg = types.AudioTranscriptionConfig()

        fake_cls = MagicMock(return_value=fake_audio_cfg)
        fake_cls.model_fields = {"language_codes": object()}

        with patch("stt_wayland.transcription.gemini_live.types.AudioTranscriptionConfig", fake_cls):
            cfg = transcriber._build_live_config()

        fake_cls.assert_called_once_with(language_codes=["he-IL"])
        assert cfg.input_audio_transcription is fake_audio_cfg
        assert cfg.system_instruction is None


class TestGeminiLiveTranscriberStreaming:
    """Test async Live API streaming lifecycle, timeouts, errors, and cancellation."""

    @staticmethod
    def _attach_live_connect(mock_client_cls: MagicMock, connect_fn: Any) -> None:
        client = MagicMock()
        client.aio.live.connect = connect_fn
        mock_client_cls.return_value = client

    @patch("stt_wayland.transcription.gemini_live.genai.Client")
    def test_full_streaming_session_sends_pcm_and_emits_deltas(self, mock_client_cls: MagicMock) -> None:
        """Test PCM chunks, audio_stream_end, ordered on_delta callbacks, and full_text return."""
        sent_calls: list[dict[str, Any]] = []
        first_turn_done = threading.Event()
        audio_end_seen = asyncio.Event()

        class _GatedRecorder:
            def __init__(self) -> None:
                self._chunks: list[bytes] = [b"\x00\x01", b"\x02\x03"]

            def read_chunk(self, timeout: float = 0.2) -> bytes | None:
                if self._chunks:
                    return self._chunks.pop(0)
                if not first_turn_done.wait(timeout=timeout):
                    return b""
                return None

        class _FakeSession:
            async def send_realtime_input(self, **kwargs: Any) -> None:
                sent_calls.append(kwargs)
                if kwargs.get("audio_stream_end"):
                    audio_end_seen.set()

            async def receive(self) -> AsyncIterator[SimpleNamespace]:
                yield _make_transcription_response("Hello")
                yield _make_transcription_response("Hello")  # duplicate suppressed
                yield _make_transcription_response("Hello world", finished=True)
                await audio_end_seen.wait()
                yield _make_transcription_response("Again.", finished=True)

        @asynccontextmanager
        async def _connect(*, model: str, config: types.LiveConnectConfig) -> AsyncIterator[_FakeSession]:
            assert model == LIVE_MODEL_DEFAULT
            assert config.response_modalities == [types.Modality.AUDIO]
            yield _FakeSession()

        self._attach_live_connect(mock_client_cls, _connect)

        recorder = _GatedRecorder()
        deltas: list[str] = []
        errors: list[Exception] = []

        def _on_delta(delta: str) -> None:
            deltas.append(delta)
            if delta == " world":
                first_turn_done.set()

        transcriber = GeminiLiveTranscriber(api_key="test-key", finalize_timeout=0.5)
        transcriber.start_streaming(cast(Any, recorder), on_delta=_on_delta, on_error=errors.append)
        assert first_turn_done.wait(timeout=2.0)
        full_text = transcriber.stop_streaming()

        assert errors == []
        assert deltas == ["Hello", " world", " Again."]
        assert full_text == "Hello world Again."
        assert transcriber.is_streaming() is False

        assert len(sent_calls) == 3
        blob0 = sent_calls[0]["audio"]
        blob1 = sent_calls[1]["audio"]
        assert isinstance(blob0, types.Blob)
        assert blob0.data == b"\x00\x01"
        assert blob0.mime_type == PCM_MIME_TYPE
        assert isinstance(blob1, types.Blob)
        assert blob1.data == b"\x02\x03"
        assert blob1.mime_type == PCM_MIME_TYPE
        assert sent_calls[2] == {"audio_stream_end": True}

    @patch("stt_wayland.transcription.gemini_live.genai.Client")
    def test_start_streaming_while_active_raises(self, mock_client_cls: MagicMock) -> None:
        """Test calling start_streaming while already streaming raises RuntimeError."""
        entered = threading.Event()
        release = threading.Event()

        class _BlockingSession:
            async def send_realtime_input(self, **_kwargs: Any) -> None:
                return None

            async def receive(self) -> AsyncIterator[SimpleNamespace]:
                entered.set()
                await asyncio.Event().wait()
                yield _make_transcription_response("")  # pragma: no cover

        @asynccontextmanager
        async def _connect(**_kwargs: Any) -> AsyncIterator[_BlockingSession]:
            yield _BlockingSession()

        self._attach_live_connect(mock_client_cls, _connect)
        recorder = _FakeRecorder([], block_event=release)
        transcriber = GeminiLiveTranscriber(api_key="test-key", finalize_timeout=0.05)

        transcriber.start_streaming(cast(Any, recorder), on_delta=lambda _d: None)
        assert entered.wait(timeout=2.0)
        try:
            with pytest.raises(RuntimeError, match="Live streaming already in progress"):
                transcriber.start_streaming(cast(Any, recorder), on_delta=lambda _d: None)
        finally:
            release.set()
            transcriber.cancel()

    @patch("stt_wayland.transcription.gemini_live.genai.Client")
    def test_finalize_timeout_on_silence_exits_cleanly(self, mock_client_cls: MagicMock) -> None:
        """Test silence with no server responses exits after finalize_timeout and returns ''."""
        sent_end = False

        class _SilentSession:
            async def send_realtime_input(self, **kwargs: Any) -> None:
                nonlocal sent_end
                if kwargs.get("audio_stream_end"):
                    sent_end = True

            async def receive(self) -> AsyncIterator[SimpleNamespace]:
                await asyncio.Event().wait()
                yield _make_transcription_response("")  # pragma: no cover

        @asynccontextmanager
        async def _connect(**_kwargs: Any) -> AsyncIterator[_SilentSession]:
            yield _SilentSession()

        self._attach_live_connect(mock_client_cls, _connect)
        recorder = _FakeRecorder([None])
        deltas: list[str] = []

        transcriber = GeminiLiveTranscriber(api_key="test-key", finalize_timeout=0.05)
        transcriber.start_streaming(cast(Any, recorder), on_delta=deltas.append)
        full_text = transcriber.stop_streaming()

        assert sent_end is True
        assert deltas == []
        assert full_text == ""
        assert transcriber.is_streaming() is False

    @patch("stt_wayland.transcription.gemini_live.genai.Client")
    def test_websocket_error_invokes_on_error_and_raises_on_stop(self, mock_client_cls: MagicMock) -> None:
        """Test API/WebSocket error calls on_error, raises RuntimeError in stop_streaming, and leaks no tasks."""
        error_called = threading.Event()
        errors: list[Exception] = []

        class _FailingSession:
            async def send_realtime_input(self, **_kwargs: Any) -> None:
                return None

            async def receive(self) -> AsyncIterator[SimpleNamespace]:
                raise ConnectionError("websocket disconnected")
                yield _make_transcription_response("")  # pragma: no cover

        @asynccontextmanager
        async def _connect(**_kwargs: Any) -> AsyncIterator[_FailingSession]:
            yield _FailingSession()

        self._attach_live_connect(mock_client_cls, _connect)
        release = threading.Event()
        recorder = _FakeRecorder([], block_event=release)

        def _on_error(exc: Exception) -> None:
            errors.append(exc)
            error_called.set()

        transcriber = GeminiLiveTranscriber(api_key="test-key", finalize_timeout=0.1)
        transcriber.start_streaming(cast(Any, recorder), on_delta=lambda _d: None, on_error=_on_error)
        assert error_called.wait(timeout=2.0)
        release.set()

        with pytest.raises(RuntimeError, match="websocket disconnected"):
            transcriber.stop_streaming()

        assert len(errors) == 1
        assert isinstance(errors[0], ConnectionError)
        assert transcriber.is_streaming() is False

    @pytest.mark.parametrize("method_name", ["cancel", "close"])
    @patch("stt_wayland.transcription.gemini_live.genai.Client")
    def test_cancel_and_close_abort_active_session_cleanly(
        self,
        mock_client_cls: MagicMock,
        method_name: str,
    ) -> None:
        """Test cancel() and close() abort an active streaming session immediately without invoking on_error."""
        session_started = threading.Event()
        session_exited = threading.Event()
        release = threading.Event()
        errors: list[Exception] = []

        class _HangingSession:
            async def send_realtime_input(self, **_kwargs: Any) -> None:
                return None

            async def receive(self) -> AsyncIterator[SimpleNamespace]:
                session_started.set()
                await asyncio.Event().wait()
                yield _make_transcription_response("")  # pragma: no cover

        @asynccontextmanager
        async def _connect(**_kwargs: Any) -> AsyncIterator[_HangingSession]:
            try:
                yield _HangingSession()
            finally:
                session_exited.set()

        self._attach_live_connect(mock_client_cls, _connect)
        recorder = _FakeRecorder([], block_event=release)
        transcriber = GeminiLiveTranscriber(api_key="test-key", finalize_timeout=5.0)

        transcriber.start_streaming(cast(Any, recorder), on_delta=lambda _d: None, on_error=errors.append)
        assert session_started.wait(timeout=2.0)

        getattr(transcriber, method_name)()
        release.set()

        assert session_exited.wait(timeout=2.0)
        assert transcriber.is_streaming() is False
        assert errors == []

    @patch("stt_wayland.transcription.gemini_live.genai.Client")
    def test_multi_turn_receive_recreates_iterator_after_turn_complete(self, mock_client_cls: MagicMock) -> None:
        """Test session.receive() ending on turn_complete re-subscribes for subsequent turns."""
        second_turn_done = threading.Event()
        receive_calls = 0

        class _GatedRecorder:
            def read_chunk(self, timeout: float = 0.2) -> bytes | None:
                if not second_turn_done.wait(timeout=timeout):
                    return b"\x00\x01"
                return None

        class _MultiTurnSession:
            async def send_realtime_input(self, **_kwargs: Any) -> None:
                return None

            async def receive(self) -> AsyncIterator[SimpleNamespace]:
                nonlocal receive_calls
                receive_calls += 1
                if receive_calls == 1:
                    yield _make_transcription_response("First turn", turn_complete=True)
                elif receive_calls == 2:
                    yield _make_transcription_response("Second turn", turn_complete=True)
                else:
                    return

        @asynccontextmanager
        async def _connect(**_kwargs: Any) -> AsyncIterator[_MultiTurnSession]:
            yield _MultiTurnSession()

        self._attach_live_connect(mock_client_cls, _connect)
        deltas: list[str] = []

        def _on_delta(delta: str) -> None:
            deltas.append(delta)
            if "Second turn" in delta:
                second_turn_done.set()

        transcriber = GeminiLiveTranscriber(api_key="test-key", finalize_timeout=0.5)
        transcriber.start_streaming(cast(Any, _GatedRecorder()), on_delta=_on_delta)
        assert second_turn_done.wait(timeout=2.0)
        full_text = transcriber.stop_streaming()

        assert receive_calls >= 2
        assert deltas == ["First turn", " Second turn"]
        assert full_text == "First turn Second turn"
