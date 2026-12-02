"""Audio recording using PipeWire/PulseAudio."""

from __future__ import annotations

import contextlib
import logging
import queue
import shutil
import subprocess
import threading
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Final

TEMP_RECORDING_PATH: Final[str] = "/tmp/claude/stt_recording.wav"  # noqa: S108

# Streaming PCM constants (16 kHz, mono, 16-bit signed little-endian)
STREAM_SAMPLE_RATE: Final[int] = 16000
STREAM_CHUNK_SIZE: Final[int] = 3200  # 100ms of 16 kHz mono s16le PCM
STREAM_QUEUE_MAXSIZE: Final[int] = 100

# Error messages
ERR_NO_RECORDER: Final[str] = "No audio recorder found. Install pipewire-utils or pulseaudio-utils."
ERR_ALREADY_RECORDING: Final[str] = "Recording already in progress"
ERR_NO_RECORDING: Final[str] = "No recording in progress"


class AudioRecorder:
    """Records audio using pw-record (PipeWire) or parecord (PulseAudio)."""

    def __init__(self, output_path: Path | None = None) -> None:
        """Initialize audio recorder.

        Args:
            output_path: Path to save audio recording. Defaults to /tmp/claude/stt_recording.wav

        """
        if output_path is None:
            output_path = Path(TEMP_RECORDING_PATH)
            output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path = output_path
        self._process: subprocess.Popen[bytes] | None = None
        self._chunk_queue: queue.Queue[bytes | None] | None = None
        self._reader_thread: threading.Thread | None = None
        self._streaming: bool = False
        self._logger = logging.getLogger(__name__)
        self._recorder_cmd = self._detect_recorder()

    def _detect_recorder(self) -> str:
        """Detect available audio recorder.

        Returns:
            Command name ('pw-record' or 'parecord').

        Raises:
            RuntimeError: If no recorder is available.

        """
        if shutil.which("pw-record"):
            self._logger.info("Using pw-record (PipeWire)")
            return "pw-record"
        if shutil.which("parecord"):
            self._logger.info("Using parecord (PulseAudio)")
            return "parecord"
        msg = ERR_NO_RECORDER
        raise RuntimeError(msg)

    def start_recording(self) -> None:
        """Start audio recording.

        Raises:
            RuntimeError: If already recording.

        """
        if self._process is not None:
            msg = ERR_ALREADY_RECORDING
            raise RuntimeError(msg)

        # Remove old recording if exists
        self.output_path.unlink(missing_ok=True)

        # Common args: 16kHz mono WAV
        # pw-record: --rate 16000 --channels 1 output.wav
        # parecord: --rate=16000 --channels=1 output.wav
        if self._recorder_cmd == "pw-record":
            cmd = [
                "pw-record",
                "--rate",
                "16000",
                "--channels",
                "1",
                str(self.output_path),
            ]
        else:  # parecord
            cmd = [
                "parecord",
                "--rate=16000",
                "--channels=1",
                str(self.output_path),
            ]

        self._logger.info("Starting recording: %s", " ".join(cmd))
        self._process = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)  # noqa: S603

    def stop_recording(self) -> Path:
        """Stop audio recording.

        Returns:
            Path to recorded audio file.

        Raises:
            RuntimeError: If not recording.

        """
        if self._process is None:
            msg = ERR_NO_RECORDING
            raise RuntimeError(msg)

        self._logger.info("Stopping recording")
        self._process.terminate()

        try:
            _, stderr = self._process.communicate(timeout=5)
            if self._process.returncode not in {0, -15}:  # -15 is SIGTERM
                self._logger.warning("Recorder stderr: %s", stderr.decode())
        except subprocess.TimeoutExpired:
            self._logger.warning("Recorder did not terminate, killing")
            self._process.kill()
            self._process.communicate()

        self._process = None

        if not self.output_path.exists():
            msg = f"Recording file not created: {self.output_path}"
            raise RuntimeError(msg)

        self._logger.info("Recording saved: %s", self.output_path)
        return self.output_path

    def is_recording(self) -> bool:
        """Check if currently recording.

        Returns:
            True if recording is in progress.

        """
        return self._process is not None

    def start_streaming(self, chunk_size: int = STREAM_CHUNK_SIZE) -> None:
        """Start streaming 16 kHz mono 16-bit PCM audio capture.

        Args:
            chunk_size: Number of bytes to read per chunk.

        Raises:
            RuntimeError: If already recording.
            ValueError: If chunk_size is not positive.

        """
        if self._process is not None:
            msg = ERR_ALREADY_RECORDING
            raise RuntimeError(msg)
        if chunk_size <= 0:
            msg = "chunk_size must be positive"
            raise ValueError(msg)

        if self._recorder_cmd == "pw-record":
            cmd = [
                "pw-record",
                "--raw",
                "--rate",
                str(STREAM_SAMPLE_RATE),
                "--channels",
                "1",
                "--format",
                "s16",
                "-",
            ]
        else:  # parecord
            cmd = [
                "parecord",
                f"--rate={STREAM_SAMPLE_RATE}",
                "--channels=1",
                "--format=s16le",
                "--raw",
            ]

        chunk_queue: queue.Queue[bytes | None] = queue.Queue(maxsize=STREAM_QUEUE_MAXSIZE)
        self._logger.info("Starting streaming recording: %s", " ".join(cmd))
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)  # noqa: S603

        self._process = process
        self._chunk_queue = chunk_queue
        self._streaming = True
        reader_thread = threading.Thread(
            target=self._read_audio_chunks,
            args=(process, chunk_queue, chunk_size),
            name="audio-chunk-reader",
            daemon=True,
        )
        self._reader_thread = reader_thread
        reader_thread.start()

    def _read_audio_chunks(
        self,
        process: subprocess.Popen[bytes],
        chunk_queue: queue.Queue[bytes | None],
        chunk_size: int,
    ) -> None:
        """Read PCM chunks from recorder stdout and enqueue them.

        Args:
            process: Running recorder subprocess with piped stdout.
            chunk_queue: Bounded queue receiving audio chunks and None sentinel.
            chunk_size: Number of bytes to read per chunk.

        """
        stdout = process.stdout
        try:
            if stdout is None:
                return
            while True:
                chunk = stdout.read(chunk_size)
                if not chunk:
                    break
                try:
                    chunk_queue.put_nowait(chunk)
                except queue.Full:
                    self._logger.warning("Audio chunk queue full, dropping oldest chunk")
                    with contextlib.suppress(queue.Empty):
                        chunk_queue.get_nowait()
                    chunk_queue.put_nowait(chunk)
        except OSError, ValueError:
            self._logger.debug("Audio stdout closed while reading")
        finally:
            try:
                chunk_queue.put_nowait(None)
            except queue.Full:
                with contextlib.suppress(queue.Empty):
                    chunk_queue.get_nowait()
                chunk_queue.put_nowait(None)

    def read_chunk(self, timeout: float = 0.2) -> bytes | None:
        """Read the next audio chunk from the streaming queue.

        Args:
            timeout: Maximum seconds to wait for a chunk.

        Returns:
            PCM audio bytes, b"" on timeout while active, or None on end-of-stream.

        """
        if self._chunk_queue is None:
            return None
        try:
            return self._chunk_queue.get(timeout=timeout)
        except queue.Empty:
            return b"" if self._process is not None else None

    def stop_streaming(self) -> None:
        """Stop streaming audio capture and clean up subprocess resources.

        Raises:
            RuntimeError: If not currently streaming.

        """
        if self._process is None or not self._streaming:
            msg = ERR_NO_RECORDING
            raise RuntimeError(msg)

        process = self._process
        reader_thread = self._reader_thread
        self._process = None
        self._streaming = False
        self._reader_thread = None

        self._logger.info("Stopping streaming recording")
        try:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._logger.warning("Streaming recorder did not terminate, killing")
                process.kill()
                process.wait(timeout=5)
        finally:
            if reader_thread is not None:
                reader_thread.join(timeout=2.0)
            if process.stderr is not None:
                with contextlib.suppress(Exception):
                    stderr = process.stderr.read()
                    if stderr and process.returncode not in {0, -15, -9}:
                        self._logger.warning("Recorder stderr: %s", stderr.decode(errors="replace"))
            if process.stdout is not None:
                with contextlib.suppress(Exception):
                    process.stdout.close()
            if process.stderr is not None:
                with contextlib.suppress(Exception):
                    process.stderr.close()

    def is_streaming(self) -> bool:
        """Check if currently streaming audio.

        Returns:
            True if streaming capture is in progress.

        """
        return self._process is not None and self._streaming
