"""Google Gemini Live API streaming transcription service."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import logging
import threading
from typing import TYPE_CHECKING, Any

from google import genai
from google.genai import types

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Final

    from stt_wayland.audio.recorder import AudioRecorder

PCM_MIME_TYPE: Final[str] = "audio/pcm;rate=16000"
LIVE_API_VERSION: Final[str] = "v1beta"
LIVE_MODEL_DEFAULT: Final[str] = "gemini-2.5-flash-native-audio-latest"
FINALIZE_TIMEOUT: Final[float] = 3.0
STOP_JOIN_TIMEOUT: Final[float] = 5.0
_ATTACH_PUNCT: Final[frozenset[str]] = frozenset(".,!?;:)]}'\"")
_SENTENCE_END_PUNCT: Final[frozenset[str]] = frozenset(".!?")


class TranscriptDeltaTracker:
    """Tracks incremental transcript deltas with deduplication and spacing normalization."""

    def __init__(self) -> None:
        self._turn_text: str = ""
        self._emitted_parts: list[str] = []
        self._pending_turn_boundary: bool = False

    def add(self, incoming: str | None, *, finished: bool = False) -> str:
        """Process an incoming transcript fragment and return only the new normalized delta."""
        if not incoming:
            if finished:
                self.mark_turn_complete()
            return ""

        if self._turn_text:
            if incoming == self._turn_text:
                raw_delta = ""
            elif incoming.startswith(self._turn_text):
                raw_delta = incoming[len(self._turn_text) :]
                self._turn_text = incoming
            elif self._turn_text.startswith(incoming):
                raw_delta = ""
            else:
                raw_delta = incoming
                self._turn_text += incoming
        else:
            raw_delta = incoming
            self._turn_text = incoming

        if not raw_delta:
            if finished:
                self.mark_turn_complete()
            return ""

        if not self._emitted_parts:
            raw_delta = raw_delta.lstrip()
            if not raw_delta:
                if finished:
                    self.mark_turn_complete()
                return ""
            self._pending_turn_boundary = False
        else:
            prev_char = self._emitted_parts[-1][-1]
            first_char = raw_delta[0]
            if (
                not prev_char.isspace()
                and not first_char.isspace()
                and first_char not in _ATTACH_PUNCT
                and (self._pending_turn_boundary or (prev_char in _SENTENCE_END_PUNCT and first_char.isalnum()))
            ):
                raw_delta = f" {raw_delta}"
            self._pending_turn_boundary = False

        self._emitted_parts.append(raw_delta)
        if finished:
            self.mark_turn_complete()
        return raw_delta

    def mark_turn_complete(self) -> None:
        """Mark the current turn complete so the next turn inserts a space boundary."""
        if self._turn_text:
            self._turn_text = ""
            self._pending_turn_boundary = True

    @property
    def full_text(self) -> str:
        """Return the complete accumulated transcript."""
        return "".join(self._emitted_parts)


class GeminiLiveTranscriber:
    """Streams PCM audio to the Gemini Live API and emits incremental transcripts."""

    def __init__(
        self,
        api_key: str,
        model: str = LIVE_MODEL_DEFAULT,
        *,
        language: str | None = None,
        finalize_timeout: float = FINALIZE_TIMEOUT,
    ) -> None:
        self._client = genai.Client(api_key=api_key, http_options={"api_version": LIVE_API_VERSION})
        self._model = model
        self._language = language.strip() if language and language.strip() else None
        self._finalize_timeout = finalize_timeout
        self._logger = logging.getLogger(__name__)

        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._cancel_event = threading.Event()
        self._tracker = TranscriptDeltaTracker()
        self._session_error: Exception | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._cancel_async_event: asyncio.Event | None = None

    def _build_live_config(self) -> types.LiveConnectConfig:
        """Build LiveConnectConfig compatible with google-genai 1.x and 3.x."""
        modalities = [types.Modality.TEXT] if "transcribe" in self._model.lower() else [types.Modality.AUDIO]
        if self._language and "language_codes" in types.AudioTranscriptionConfig.model_fields:
            audio_cfg = types.AudioTranscriptionConfig(language_codes=[self._language])  # type: ignore[call-arg]
            system_instruction: str | None = None
        else:
            audio_cfg = types.AudioTranscriptionConfig()
            system_instruction = f"The user is speaking {self._language}." if self._language else None
        return types.LiveConnectConfig(
            response_modalities=modalities,
            input_audio_transcription=audio_cfg,
            system_instruction=system_instruction,
        )

    def start_streaming(
        self,
        recorder: AudioRecorder,
        *,
        on_delta: Callable[[str], None],
        on_error: Callable[[Exception], None] | None = None,
    ) -> None:
        """Start streaming audio from recorder in a background thread."""
        if self.is_streaming():
            msg = "Live streaming already in progress"
            raise RuntimeError(msg)

        self._stop_event = threading.Event()
        self._cancel_event = threading.Event()
        self._tracker = TranscriptDeltaTracker()
        self._session_error = None
        self._loop = None
        self._cancel_async_event = None

        self._thread = threading.Thread(
            target=self._run_session_thread,
            args=(recorder, on_delta, on_error),
            daemon=True,
            name="gemini-live-stream",
        )
        self._thread.start()

    def _run_session_thread(
        self,
        recorder: AudioRecorder,
        on_delta: Callable[[str], None],
        on_error: Callable[[Exception], None] | None,
    ) -> None:
        """Run the async Live API streaming session in a dedicated event loop."""
        asyncio.run(self._stream_session(recorder, on_delta, on_error))

    async def _stream_session(
        self,
        recorder: AudioRecorder,
        on_delta: Callable[[str], None],
        on_error: Callable[[Exception], None] | None,
    ) -> None:
        """Manage the Gemini Live websocket session, audio upload, and transcript receipt."""
        loop = asyncio.get_running_loop()
        cancel_async_event = asyncio.Event()
        self._loop = loop
        self._cancel_async_event = cancel_async_event
        if self._cancel_event.is_set():
            cancel_async_event.set()
            self._loop = None
            self._cancel_async_event = None
            return

        try:
            live_config = self._build_live_config()
            self._logger.info(
                "Connecting Gemini Live session: model=%s, modalities=%s",
                self._model,
                live_config.response_modalities,
            )
            async with self._client.aio.live.connect(
                model=self._model,
                config=live_config,
            ) as session:
                if cancel_async_event.is_set():
                    return

                audio_done_event = asyncio.Event()

                async def _send_audio() -> None:
                    chunks_sent = 0
                    bytes_sent = 0
                    while not self._cancel_event.is_set():
                        chunk = await asyncio.to_thread(recorder.read_chunk, 0.1)
                        if self._cancel_event.is_set():
                            return
                        if chunk is None:
                            break
                        if not chunk:
                            if self._stop_event.is_set():
                                break
                            continue
                        await session.send_realtime_input(
                            audio=types.Blob(data=chunk, mime_type=PCM_MIME_TYPE),
                        )
                        chunks_sent += 1
                        bytes_sent += len(chunk)

                    if not self._cancel_event.is_set():
                        await session.send_realtime_input(audio_stream_end=True)
                        self._logger.info("Live audio stream ended: sent %d chunks (%d bytes)", chunks_sent, bytes_sent)
                        audio_done_event.set()

                async def _receive_transcripts() -> None:
                    aiter = session.receive().__aiter__()
                    got_turn_complete = False

                    async def _next_message() -> Any:
                        return await anext(aiter)

                    next_msg_task: asyncio.Task[Any] | None = None
                    audio_done_wait: asyncio.Task[bool] | None = asyncio.create_task(audio_done_event.wait())
                    cancel_wait: asyncio.Task[bool] = asyncio.create_task(cancel_async_event.wait())
                    finalize_deadline: float | None = None

                    try:
                        while not cancel_async_event.is_set():
                            if next_msg_task is None:
                                next_msg_task = asyncio.create_task(_next_message())

                            if not audio_done_event.is_set():
                                wait_tasks: set[asyncio.Task[Any]] = {next_msg_task, cancel_wait}
                                if audio_done_wait is not None:
                                    wait_tasks.add(audio_done_wait)
                                done, _ = await asyncio.wait(wait_tasks, return_when=asyncio.FIRST_COMPLETED)
                                if cancel_wait in done:
                                    break
                                if audio_done_wait is not None and audio_done_wait in done:
                                    audio_done_wait = None
                                    finalize_deadline = loop.time() + self._finalize_timeout
                                    if next_msg_task not in done:
                                        continue
                            else:
                                if finalize_deadline is None:
                                    finalize_deadline = loop.time() + self._finalize_timeout
                                remaining = finalize_deadline - loop.time()
                                if remaining <= 0:
                                    break
                                done, _ = await asyncio.wait(
                                    {next_msg_task, cancel_wait},
                                    timeout=remaining,
                                    return_when=asyncio.FIRST_COMPLETED,
                                )
                                if not done or cancel_wait in done:
                                    break

                            completed_msg = next_msg_task
                            next_msg_task = None
                            try:
                                response = completed_msg.result()
                            except StopAsyncIteration:
                                # google-genai ends session.receive() after each turn_complete
                                if (
                                    got_turn_complete
                                    and not audio_done_event.is_set()
                                    and not cancel_async_event.is_set()
                                ):
                                    got_turn_complete = False
                                    aiter = session.receive().__aiter__()
                                    continue
                                break

                            server_content = getattr(response, "server_content", None)
                            if server_content is None:
                                continue

                            finished = False
                            input_transcription = getattr(server_content, "input_transcription", None)
                            if input_transcription is not None:
                                text = getattr(input_transcription, "text", None)
                                finished = bool(getattr(input_transcription, "finished", False))
                                delta = self._tracker.add(text, finished=finished)
                                if delta:
                                    self._logger.info("Live transcript delta: %s...", delta[:50])
                                    await asyncio.to_thread(on_delta, delta)

                            turn_complete = bool(getattr(server_content, "turn_complete", False))
                            if turn_complete:
                                got_turn_complete = True
                            turn_done = turn_complete or bool(getattr(server_content, "generation_complete", False))
                            if turn_done:
                                self._tracker.mark_turn_complete()

                            if audio_done_event.is_set() and (finished or turn_done):
                                break
                    finally:
                        helpers = [t for t in (next_msg_task, audio_done_wait, cancel_wait) if t is not None]
                        for task in helpers:
                            if not task.done():
                                task.cancel()
                        if helpers:
                            await asyncio.gather(*helpers, return_exceptions=True)

                send_task: asyncio.Task[None] = asyncio.create_task(_send_audio())
                recv_task: asyncio.Task[None] = asyncio.create_task(_receive_transcripts())
                cancel_task: asyncio.Task[bool] = asyncio.create_task(cancel_async_event.wait())
                active_tasks: set[asyncio.Task[Any]] = {send_task, recv_task}
                first_error: BaseException | None = None

                try:
                    while active_tasks:
                        done, _ = await asyncio.wait(
                            active_tasks | {cancel_task},
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        if cancel_task in done:
                            break
                        for task in done:
                            active_tasks.discard(task)
                            if not task.cancelled():
                                exc = task.exception()
                                if exc is not None:
                                    first_error = exc
                                    break
                        if first_error is not None:
                            break
                finally:
                    for task in (send_task, recv_task, cancel_task):
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(send_task, recv_task, cancel_task, return_exceptions=True)

                if first_error is not None and not self._cancel_event.is_set():
                    raise first_error
        except Exception as exc:
            if not self._cancel_event.is_set():
                self._session_error = exc
                self._logger.exception("Gemini Live streaming session failed")
                if on_error is not None:
                    try:
                        on_error(exc)
                    except Exception:
                        self._logger.exception("Error in on_error callback")
        finally:
            self._loop = None
            self._cancel_async_event = None

    def stop_streaming(self) -> str:
        """Stop audio streaming, wait for final transcript, and return accumulated text."""
        self._stop_event.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=STOP_JOIN_TIMEOUT + self._finalize_timeout)
            if thread.is_alive():
                self.cancel()
        self._thread = None
        gc.collect()

        if self._session_error is not None:
            msg = f"Live transcription failed: {self._session_error}"
            raise RuntimeError(msg) from self._session_error

        return self._tracker.full_text

    def cancel(self) -> None:
        """Cancel an active streaming session immediately."""
        self._cancel_event.set()
        self._stop_event.set()
        loop = self._loop
        cancel_async_event = self._cancel_async_event
        if loop is not None and cancel_async_event is not None:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(cancel_async_event.set)
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=STOP_JOIN_TIMEOUT)
        self._thread = None

    def is_streaming(self) -> bool:
        """Return True if a live streaming session thread is currently running."""
        return self._thread is not None and self._thread.is_alive()

    def close(self) -> None:
        """Close the transcriber and cancel any active session."""
        self.cancel()
