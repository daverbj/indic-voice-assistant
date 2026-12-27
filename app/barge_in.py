"""Starts the user's turn. While the assistant is busy, a small model decides whether to stop for a sound."""
import asyncio
from collections.abc import Awaitable, Callable

import aiohttp
from loguru import logger

from pipecat.frames.frames import (
    BotStartedSpeakingFrame, BotStoppedSpeakingFrame, Frame, InputAudioRawFrame, TranscriptionFrame,
    VADUserStartedSpeakingFrame, VADUserStoppedSpeakingFrame,
)
from pipecat.turns.user_start.base_user_turn_start_strategy import BaseUserTurnStartStrategy


class Decider:
    """Asks decide_server.py whether something heard is meant to stop the assistant."""

    def __init__(self, *, session: aiohttp.ClientSession, url: str, history: Callable[[], list[dict]], reply: Callable[[], str]):
        self._session, self._url, self._history, self._reply = session, url, history, reply

    async def __call__(self, heard: str, *, speaking: bool, finished: bool) -> float:
        """Returns the probability that this is an interruption."""
        body = {"history": self._history(), "assistant": self._reply(), "speaking": speaking, "heard": heard, "finished": finished}
        try:
            async with self._session.post(f"{self._url}/decide", json=body, timeout=aiohttp.ClientTimeout(total=2)) as r:
                r.raise_for_status()
                return (await r.json())["interrupt"]
        except (aiohttp.ClientError, TimeoutError) as e:
            logger.error(f"Decision service failed, so the assistant stops: {e!r}")
            return 1.0


class BargeInStartStrategy(BaseUserTurnStartStrategy):
    """Starts the user's turn at once when the assistant is idle, and only for real interruptions when it is busy.

    While it talks, any sound first lowers its volume. The sound is then transcribed, every `PROBE_SECS`
    while it lasts and again when it ends, and `decide` judges the words in context.
    """

    PROBE_SECS = 0.4
    SURE = 0.8  # needed to stop for speech that is still going on
    LIKELY = 0.5  # needed once it has ended
    NO_TEXT_SECS = 0.8  # wait for a transcript after the sound ends

    def __init__(
        self, *, preview: Callable[[bytes], Awaitable[str]], decide: Callable[..., Awaitable[float]],
        notify: Callable[..., Awaitable[None]], **kwargs,
    ):
        super().__init__(**kwargs)
        self._preview, self._decide_model, self._notify = preview, decide, notify
        self._speaking = self._thinking = self._user_speaking = self._turn = self._checking = False
        self._alone = True  # the assistant was silent when the latest sound began
        self._audio = bytearray()
        self._task: asyncio.Task | None = None

    @property
    def requires_vad(self) -> bool:
        return True

    @property
    def assistant_silent(self) -> bool:
        """Whether the latest sound was free of the assistant's own voice."""
        return self._alone and not self._speaking

    async def cleanup(self):
        await self._cancel()
        await super().cleanup()

    async def handle_user_turn_started(self):
        self._turn, self._checking, self._thinking = True, False, False
        # The probe itself may be what started the turn; it ends on its own.
        if self._task and self._task is not asyncio.current_task():
            await self._cancel()

    async def handle_user_turn_stopped(self):
        self._turn = False

    def answering(self):
        """A reply is on its way, so background sound must not cancel it."""
        self._thinking = True

    async def process_frame(self, frame: Frame):
        if isinstance(frame, InputAudioRawFrame):
            self._audio += frame.audio
            if not self._checking:
                del self._audio[:-frame.sample_rate]  # keep 0.5 s from before the speech
        elif isinstance(frame, BotStartedSpeakingFrame):
            self._speaking, self._thinking = True, False
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._speaking = False
        elif isinstance(frame, VADUserStartedSpeakingFrame):
            self._user_speaking, self._alone = True, not self._speaking
            if self._turn:
                return
            if not (self._speaking or self._thinking or self._checking):
                await self.report_user_turn_started()
                return
            del self._audio[:-16000]  # drop an earlier sound from the same check
            if not self._checking:
                self._checking = True
                await self._notify(type="duck", on=True)
            await self._run(self._probe())
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            self._user_speaking = False
            if self._checking:
                await self._run(self._give_up())
        elif isinstance(frame, TranscriptionFrame) and not self._turn:
            await self._judge(frame.text)

    async def _judge(self, text: str):
        if not (self._speaking or self._thinking or self._checking):
            await self.report_user_turn_started()
            return
        # Before the first word of a reply there is nothing to acknowledge: the caller is adding something.
        p = 1.0 if self._thinking and not self._speaking else await self._decide_model(text, speaking=self._speaking, finished=True)
        logger.info(f"heard while talking: {text!r} -> interrupt {p:.2f}")
        if p >= self.LIKELY:
            await self.report_user_turn_started()
            return
        await self.trigger_reset_aggregation()
        await self._notify(type="heard", text=text)
        if not self._user_speaking:
            await self._cancel()
            await self._resume()

    async def _probe(self):
        """Judges the speech so far, so a long interruption need not end first."""
        while True:
            await asyncio.sleep(self.PROBE_SECS)
            text = await self._preview(bytes(self._audio))
            if not text or not self._speaking:
                continue
            p = await self._decide_model(text, speaking=True, finished=False)
            logger.info(f"still hearing: {text!r} -> interrupt {p:.2f}")
            if p >= self.SURE:
                await self.report_user_turn_started()
                return

    async def _give_up(self):
        """Resumes when the sound had no words in it."""
        await asyncio.sleep(self.NO_TEXT_SECS)
        await self._resume()

    async def _resume(self):
        self._checking = False
        await self._notify(type="duck", on=False)

    async def _run(self, coroutine):
        await self._cancel()
        self._task = self.task_manager.create_task(coroutine, f"{self}::check")

    async def _cancel(self):
        task, self._task = self._task, None
        if task and not task.done():
            await self.task_manager.cancel_task(task)
