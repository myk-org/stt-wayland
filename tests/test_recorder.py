"""Tests for AudioRecorder streaming capture."""

from __future__ import annotations

import io
import logging
import subprocess
import threading
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest

from stt_wayland.audio.recorder import (
    ERR_ALREADY_RECORDING,
    ERR_NO_RECORDING,
    STREAM_QUEUE_MAXSIZE,
    AudioRecorder,
)

if TYPE_CHECKING:
    from collections.abc import Iterable


class _BlockingStdout:
    """Fake stdout pipe that yields chunks, optionally blocks until closed/released, then hits EOF."""

    def __init__(self, chunks: Iterable[bytes], *, block_event: threading.Event | None = None) -> None:
        self._chunks = list(chunks)
        self._index = 0
        self._block_event = block_event
        self.closed = False

    def read(self, _size: int = -1) -> bytes:
        if self.closed:
            return b""
        if self._index < len(self._chunks):
            chunk = self._chunks[self._index]
            self._index += 1
            return chunk
        if self._block_event is not None:
            self._block_event.wait(timeout=5.0)
        return b""

    def close(self) -> None:
        self.closed = True
        if self._block_event is not None:
            self._block_event.set()


def _make_mock_process(
    chunks: Iterable[bytes] = (),
    *,
    block_event: threading.Event | None = None,
    stderr_data: bytes = b"",
    returncode: int = 0,
) -> MagicMock:
    """Create a mocked subprocess.Popen with piped stdout and stderr."""
    proc = MagicMock(spec=subprocess.Popen)
    stdout = _BlockingStdout(chunks, block_event=block_event)
    stderr = io.BytesIO(stderr_data)
    proc.stdout = stdout
    proc.stderr = stderr
    proc.returncode = returncode

    def _terminate() -> None:
        if block_event is not None:
            block_event.set()

    proc.terminate.side_effect = _terminate
    proc.kill.side_effect = _terminate
    proc.wait.return_value = returncode
    return proc


def _make_recorder(tmp_path: Path, backend: str = "pw-record") -> AudioRecorder:
    """Create an AudioRecorder wired to the specified recorder binary."""
    with patch("shutil.which", side_effect=lambda cmd: f"/usr/bin/{cmd}" if cmd == backend else None):
        return AudioRecorder(output_path=tmp_path / "rec.wav")


class TestAudioRecorderStreamingCommands:
    """Test streaming subprocess command construction."""

    def test_pw_record_streaming_command_args(self, tmp_path: Path) -> None:
        """Test pw-record uses 16 kHz mono s16 raw stdout arguments."""
        recorder = _make_recorder(tmp_path, backend="pw-record")
        proc = _make_mock_process()

        with patch("subprocess.Popen", return_value=proc) as mock_popen:
            recorder.start_streaming()
            recorder.stop_streaming()

        mock_popen.assert_called_once_with(
            ["pw-record", "--raw", "--rate", "16000", "--channels", "1", "--format", "s16", "-"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def test_parecord_streaming_command_args(self, tmp_path: Path) -> None:
        """Test parecord uses 16 kHz mono s16le raw stdout arguments."""
        recorder = _make_recorder(tmp_path, backend="parecord")
        proc = _make_mock_process()

        with patch("subprocess.Popen", return_value=proc) as mock_popen:
            recorder.start_streaming()
            recorder.stop_streaming()

        mock_popen.assert_called_once_with(
            ["parecord", "--rate=16000", "--channels=1", "--format=s16le", "--raw"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )


class TestAudioRecorderStreamingLifecycle:
    """Test streaming read/write, validation, overflow, and shutdown."""

    def test_start_and_read_chunks_until_eof_sentinel(self, tmp_path: Path) -> None:
        """Test read_chunk yields PCM chunks in order followed by None sentinel on EOF."""
        recorder = _make_recorder(tmp_path)
        proc = _make_mock_process([b"\x01\x02", b"\x03\x04"])

        with patch("subprocess.Popen", return_value=proc):
            recorder.start_streaming(chunk_size=2)
            assert recorder.is_streaming() is True
            assert recorder.is_recording() is True

            assert recorder.read_chunk(timeout=1.0) == b"\x01\x02"
            assert recorder.read_chunk(timeout=1.0) == b"\x03\x04"
            assert recorder.read_chunk(timeout=1.0) is None

            recorder.stop_streaming()
            assert recorder.is_streaming() is False
            assert recorder.is_recording() is False

    def test_read_chunk_timeout_returns_empty_bytes_while_active(self, tmp_path: Path) -> None:
        """Test read_chunk returns b'' on timeout while streaming is active and None when stopped."""
        recorder = _make_recorder(tmp_path)
        assert recorder.read_chunk(timeout=0.01) is None

        release = threading.Event()
        proc = _make_mock_process([], block_event=release)

        with patch("subprocess.Popen", return_value=proc):
            recorder.start_streaming()
            assert recorder.read_chunk(timeout=0.02) == b""
            recorder.stop_streaming()
            # Drain sentinel placed on EOF
            assert recorder.read_chunk(timeout=0.5) is None
            # Subsequent read after stop with empty queue returns None
            assert recorder.read_chunk(timeout=0.01) is None

    def test_start_streaming_already_streaming_raises(self, tmp_path: Path) -> None:
        """Test start_streaming raises RuntimeError if already streaming."""
        recorder = _make_recorder(tmp_path)
        release = threading.Event()
        proc = _make_mock_process([], block_event=release)

        with patch("subprocess.Popen", return_value=proc):
            recorder.start_streaming()
            try:
                with pytest.raises(RuntimeError, match=ERR_ALREADY_RECORDING):
                    recorder.start_streaming()
            finally:
                recorder.stop_streaming()

    def test_start_streaming_already_recording_raises(self, tmp_path: Path) -> None:
        """Test start_streaming raises RuntimeError if batch recording is in progress."""
        recorder = _make_recorder(tmp_path)
        proc = MagicMock(spec=subprocess.Popen)
        proc.communicate.return_value = (b"", b"")
        proc.returncode = 0

        with patch("subprocess.Popen", return_value=proc):
            recorder.start_recording()
            with pytest.raises(RuntimeError, match=ERR_ALREADY_RECORDING):
                recorder.start_streaming()

    @pytest.mark.parametrize("bad_size", [0, -1, -3200])
    def test_start_streaming_invalid_chunk_size_raises(self, tmp_path: Path, bad_size: int) -> None:
        """Test chunk_size <= 0 raises ValueError."""
        recorder = _make_recorder(tmp_path)

        with pytest.raises(ValueError, match="chunk_size must be positive"):
            recorder.start_streaming(chunk_size=bad_size)

    def test_queue_overflow_drops_oldest_and_delivers_sentinel(self, tmp_path: Path) -> None:
        """Test queue overflow drops oldest chunks without deadlocking and still delivers None sentinel."""
        recorder = _make_recorder(tmp_path)
        total_chunks = STREAM_QUEUE_MAXSIZE + 5
        chunks = [f"chunk-{i:03d}".encode() for i in range(total_chunks)]
        proc = _make_mock_process(chunks)

        with patch("subprocess.Popen", return_value=proc):
            recorder.start_streaming(chunk_size=16)
            reader_thread = recorder._reader_thread
            assert reader_thread is not None
            # Reader must finish without blocking even though consumer hasn't read yet
            reader_thread.join(timeout=2.0)
            assert not reader_thread.is_alive()

            received: list[bytes] = []
            while True:
                item = recorder.read_chunk(timeout=0.5)
                if item is None:
                    break
                received.append(item)

            # Queue holds STREAM_QUEUE_MAXSIZE items total; None sentinel occupies the last slot
            expected = chunks[-(STREAM_QUEUE_MAXSIZE - 1) :]
            assert received == expected
            recorder.stop_streaming()

    def test_stop_streaming_terminates_joins_and_closes_pipes(self, tmp_path: Path) -> None:
        """Test stop_streaming terminates process, joins reader thread, and closes pipes."""
        recorder = _make_recorder(tmp_path)
        release = threading.Event()
        proc = _make_mock_process([], block_event=release)

        with patch("subprocess.Popen", return_value=proc):
            recorder.start_streaming()
            reader_thread = recorder._reader_thread
            assert reader_thread is not None

            recorder.stop_streaming()

            proc.terminate.assert_called_once()
            proc.wait.assert_called_once_with(timeout=5)
            proc.kill.assert_not_called()
            assert not reader_thread.is_alive()
            assert proc.stdout.closed is True
            assert proc.stderr.closed is True
            assert recorder.is_streaming() is False

    def test_stop_streaming_kills_on_timeout_expired(self, tmp_path: Path) -> None:
        """Test stop_streaming escalates to kill() when terminate() times out."""
        recorder = _make_recorder(tmp_path)
        release = threading.Event()
        proc = _make_mock_process([], block_event=release, returncode=-9)
        proc.wait.side_effect = [subprocess.TimeoutExpired(cmd="pw-record", timeout=5), -9]

        with patch("subprocess.Popen", return_value=proc):
            recorder.start_streaming()
            recorder.stop_streaming()

        proc.terminate.assert_called_once()
        proc.kill.assert_called_once()
        assert proc.wait.call_count == 2
        assert recorder.is_streaming() is False

    def test_stop_streaming_logs_stderr_on_unexpected_exit_code(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Test stop_streaming warns with stderr when process exits with unexpected returncode."""
        recorder = _make_recorder(tmp_path)
        proc = _make_mock_process(stderr_data=b"audio device busy", returncode=1)

        with caplog.at_level(logging.WARNING), patch("subprocess.Popen", return_value=proc):
            recorder.start_streaming()
            recorder.stop_streaming()

        assert "audio device busy" in caplog.text

    @pytest.mark.parametrize("expected_code", [0, -15, -9])
    def test_stop_streaming_does_not_warn_on_expected_exit_codes(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        expected_code: int,
    ) -> None:
        """Test stop_streaming does not log stderr warning for normal/signal exit codes."""
        recorder = _make_recorder(tmp_path)
        proc = _make_mock_process(stderr_data=b"shutdown notice", returncode=expected_code)

        with caplog.at_level(logging.WARNING), patch("subprocess.Popen", return_value=proc):
            recorder.start_streaming()
            recorder.stop_streaming()

        assert "shutdown notice" not in caplog.text

    def test_stop_streaming_when_not_streaming_raises(self, tmp_path: Path) -> None:
        """Test stop_streaming raises RuntimeError when idle or in batch recording mode."""
        recorder = _make_recorder(tmp_path)

        with pytest.raises(RuntimeError, match=ERR_NO_RECORDING):
            recorder.stop_streaming()

        proc = MagicMock(spec=subprocess.Popen)
        with patch("subprocess.Popen", return_value=proc):
            recorder.start_recording()
            with pytest.raises(RuntimeError, match=ERR_NO_RECORDING):
                recorder.stop_streaming()
