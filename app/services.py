"""Pipecat adapters for the self-hosted speech models."""
import asyncio
from collections.abc import AsyncGenerator, Awaitable, Callable

import aiohttp
from loguru import logger
from openai import OpenAIError

from pipecat.frames.frames import ErrorFrame, Frame, TranscriptionFrame, TTSAudioRawFrame
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.settings import STTSettings, TTSSettings
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.services.tts_service import TTSService
from pipecat.utils.time import time_now_iso8601

from voice_lock import VoiceLock

# Unicode block -> Maya language. Devanagari is shared by Hindi and Marathi; see `speech_language`.
SCRIPTS = (
    (0x0900, 0x097F, "hi"), (0x0980, 0x09FF, "bn"), (0x0A00, 0x0A7F, "pa"), (0x0A80, 0x0AFF, "gu"),
    (0x0B00, 0x0B7F, "or"), (0x0B80, 0x0BFF, "ta"), (0x0C00, 0x0C7F, "te"), (0x0C80, 0x0CFF, "kn"),
    (0x0D00, 0x0D7F, "ml"),
)
SAME_SCRIPT = {"mr": "hi", "as": "bn"}


def speech_language(text: str, selected: str) -> str:
    """Pick the voice language from the script, so replies stay right when the user switches language."""
    counts: dict[str, int] = {}
    for ch in text:
        for low, high, code in SCRIPTS:
            if low <= ord(ch) <= high and ch not in "।॥":
                counts[code] = counts.get(code, 0) + 1
    if not counts:
        return "en"
    best = max(counts, key=counts.get)
    return selected if SAME_SCRIPT.get(selected) == best else best


class LocalSTTService(SegmentedSTTService):
    """Transcribes each speech segment with stt_server.py and drops what is not clearly the caller."""

    # Transcription scores below these are treated as noise. Noise alone in Bengali scores -0.5 on average.
    # The model for the other languages separates speech and noise poorly, so there it only catches the worst.
    MIN_CONFIDENCE = {"bn": -0.45, "hi": -0.55}
    MIN_CONFIDENCE_OTHER = -0.85
    # Noise does not sound like the caller, so a voice that clearly matches is trusted further.
    CALLER_SCORE, CALLER_ALLOWANCE = 0.35, 0.3

    def __init__(self, *, session: aiohttp.ClientSession, url: str, language: str,
                 on_ignored: Callable[..., Awaitable[None]], assistant_silent: Callable[[], bool], **kwargs):
        super().__init__(settings=STTSettings(model="local", language=None), ttfs_p99_latency=0.8, **kwargs)
        self._session, self._url, self._selected = session, url, language
        self._on_ignored, self._assistant_silent, self._lock = on_ignored, assistant_silent, VoiceLock()

    @property
    def wants_wav_segments(self) -> bool:
        return False

    @property
    def segment_sample_rate(self) -> int:
        return 16000

    def can_generate_metrics(self) -> bool:
        return True

    async def _transcribe(self, audio: bytes) -> dict:
        async with self._session.post(
            f"{self._url}/transcribe", params={"language": self._selected}, data=audio,
            timeout=aiohttp.ClientTimeout(total=15),
        ) as response:
            response.raise_for_status()
            return await response.json()

    def _unclear(self, result: dict) -> bool:
        said = result["text"].split()
        looping = len(said) >= 4 and len(set(said)) <= len(said) / 3  # "বাবু বাবু বাবু বাবু"
        limit = self.MIN_CONFIDENCE.get(result["language"], self.MIN_CONFIDENCE_OTHER)
        if self._lock.locked and result["voice"] and self._lock.score(result["voice"]) >= self.CALLER_SCORE:
            limit -= self.CALLER_ALLOWANCE
        return looping or result["confidence"] < limit

    async def preview(self, audio: bytes) -> str:
        """Transcribes unfinished speech. A failure is not worth reporting: the full segment follows."""
        try:
            result = await self._transcribe(audio)
        except (aiohttp.ClientError, TimeoutError):
            return ""
        if self._lock.locked and result["voice"]:
            logger.info(f"partial sound of {result['secs']}s, voice {self._lock.score(result['voice']):.2f}: {result['text']!r}")
        return result["text"] if self._lock.sure(result["voice"]) and not self._unclear(result) else ""

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        try:
            result = await self._transcribe(audio)
        except (aiohttp.ClientError, TimeoutError) as e:
            yield ErrorFrame(error=f"Speech-to-text failed: {e!r}")
            return
        text, secs, silent = result["text"], result["secs"], self._assistant_silent()
        if not text:
            return
        unclear = self._unclear(result)
        known = self._lock.locked
        score = self._lock.score(result["voice"]) if known and result["voice"] else None
        # Unclear sound may be noise, so it must not teach the lock a voice.
        mine = self._lock.matches(result["voice"], secs) if unclear else self._lock.hear(result["voice"], secs, silent)
        logger.info(f"sound of {secs}s, confidence {result['confidence']}, voice {score}: {text!r}"
                    f" -> {'unclear' if unclear else 'caller' if mine else 'someone else'}")
        if not mine:
            await self._on_ignored(reason="voice", text=text, ask=False)
        elif unclear:
            await self._on_ignored(reason="unclear", text=text, ask=silent and known and secs >= 0.8)
        else:
            yield TranscriptionFrame(text, self._user_id, time_now_iso8601())


class MayaTTSService(TTSService):
    """Streams speech from the Maya 2 Native server."""

    SAMPLE_RATE = 24000

    def __init__(self, *, session: aiohttp.ClientSession, url: str, voice: str, language: str, **kwargs):
        super().__init__(
            push_start_frame=True, push_stop_frames=True,
            settings=TTSSettings(model="maya2-native", voice=voice, language=None), **kwargs,
        )
        self._session, self._url, self._voice, self._selected = session, url, voice, language
        self.reply, self._reply_id = "", None  # everything said in the current reply

    def can_generate_metrics(self) -> bool:
        return True

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        self.reply = f"{self.reply} {text}" if context_id == self._reply_id else text
        self._reply_id = context_id
        body = {
            "model": "maya3", "input": text, "voice": self._voice, "response_format": "pcm",
            "language": speech_language(text, self._selected),
        }
        try:
            async with self._session.post(
                f"{self._url}/v1/audio/speech", json=body, timeout=aiohttp.ClientTimeout(total=60, sock_read=10)
            ) as response:
                if response.status != 200:
                    yield ErrorFrame(error=f"Text-to-speech failed ({response.status}): {(await response.text())[:200]}")
                    return
                await self.start_tts_usage_metrics(text)
                pending = b""
                async for chunk in response.content.iter_any():
                    await self.stop_ttfb_metrics()
                    pending += chunk
                    even = len(pending) & ~1  # never split a 16-bit sample
                    if even:
                        yield TTSAudioRawFrame(pending[:even], self.SAMPLE_RATE, 1, context_id=context_id)
                        pending = pending[even:]
        except (aiohttp.ClientError, TimeoutError) as e:
            yield ErrorFrame(error=f"Text-to-speech failed: {e!r}")


class LocalLLMService(OpenAILLMService):
    """Sarvam-30B on a local OpenAI-compatible server.

    Without any thinking the model answers instead of calling tools (8 of 72 test questions right),
    and free thinking delays speech by up to seconds. So each turn first completes "Next action:"
    for a few tokens, and then calls the tool it named. Forcing the choice from a fixed list was less
    accurate, because it bends the model's own wording.
    At the same time it completes "The user wants me to" in one short sentence. A reply builds on that
    thought: with a fixed one, the model kept offering stories instead of telling them.
    The `route`, `intent` and `thought` template options are defined in sarvam_voice.jinja.
    """

    supports_developer_role = False  # not in the model's chat template

    def __init__(self, *, reply_language: str, **kwargs):
        super().__init__(**kwargs)
        self.reply_thought = f"No tool is needed. I will do what the user asks now, in this reply, in {reply_language}."

    async def get_chat_completions(self, context):
        tool, wish = await self._plan(context)
        thought = f"I need to call {tool} now." if tool else f"{wish} {self.reply_thought}".strip()
        self._settings.extra = {"extra_body": {"chat_template_kwargs": {"thought": thought}}}
        return await super().get_chat_completions(context)

    async def _plan(self, context) -> tuple[str | None, str]:
        """Returns the tool to call, if any, and a sentence on what the user wants."""
        params = self.build_chat_completion_params(
            await self.get_llm_adapter().get_llm_invocation_params(
                context, system_instruction=self._settings.system_instruction, convert_developer_to_user=True))
        tools, messages = params.get("tools") or [], params["messages"]
        # A tool result is answered, not followed by another tool.
        if messages[-1]["role"] == "tool":
            return None, ""

        async def complete(option: str, max_tokens: int, **extra) -> str:
            try:
                result = await self._client.chat.completions.create(
                    model=params["model"], messages=messages, temperature=0, max_tokens=max_tokens, timeout=3,
                    extra_body={"chat_template_kwargs": {option: True}}, **extra)
            except OpenAIError as e:
                logger.warning(f"Planning step {option!r} failed, replying without it: {e!r}")
                return ""
            return result.choices[0].message.content or ""

        action, wish = await asyncio.gather(
            complete("route", 12, tools=tools, tool_choice="none") if tools else asyncio.sleep(0, ""),
            complete("intent", 40, stop=["\n", ". ", "</think>"]))
        tool = next((t["function"]["name"] for t in tools if t["function"]["name"] in action), None)
        wish = wish.strip().rstrip(".")
        logger.info(f"plan: tool {tool}, the user wants me to {wish!r}")
        return tool, f"The user wants me to {wish}." if wish else ""
