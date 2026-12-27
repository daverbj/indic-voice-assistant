"""Pipecat adapters for the self-hosted speech models."""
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

    # Real speech in street noise scores above this about 95% of the time. For Bengali, noise alone rarely
    # does. The model for the other languages separates the two poorly, so there it only catches the worst.
    MIN_CONFIDENCE = {"bn": -0.3, "hi": -0.55}
    MIN_CONFIDENCE_OTHER = -0.85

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
        return looping or result["confidence"] < self.MIN_CONFIDENCE.get(result["language"], self.MIN_CONFIDENCE_OTHER)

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
            await self._on_ignored(reason="voice", ask=False)
        elif unclear:
            await self._on_ignored(reason="unclear", ask=silent and known and secs >= 0.8)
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
    for a few tokens, and then calls the tool it named or replies at once. Forcing the choice from a
    fixed list was less accurate, because it bends the model's own wording.
    The `route` and `thought` template options are defined in sarvam_voice.jinja.
    """

    supports_developer_role = False  # not in the model's chat template

    def __init__(self, *, reply_language: str, **kwargs):
        super().__init__(**kwargs)
        self.reply_thought = (
            f"No tool is needed. I will answer the user directly in {reply_language}, in one or two short sentences.")

    async def get_chat_completions(self, context):
        tool = await self._choose_tool(context)
        thought = f"I need to call {tool} now." if tool else self.reply_thought
        self._settings.extra = {"extra_body": {"chat_template_kwargs": {"thought": thought}}}
        return await super().get_chat_completions(context)

    async def _choose_tool(self, context) -> str | None:
        params = self.build_chat_completion_params(
            await self.get_llm_adapter().get_llm_invocation_params(
                context, system_instruction=self._settings.system_instruction, convert_developer_to_user=True))
        tools, messages = params.get("tools") or [], params["messages"]
        # A tool result is answered, not followed by another tool.
        if not tools or messages[-1]["role"] == "tool":
            return None
        try:
            result = await self._client.chat.completions.create(
                model=params["model"], messages=messages, tools=tools, tool_choice="none",
                temperature=0, max_tokens=12, timeout=3,
                extra_body={"chat_template_kwargs": {"route": True}},
            )
        except OpenAIError as e:
            logger.warning(f"Tool routing failed, replying without tools: {e!r}")
            return None
        action = result.choices[0].message.content or ""
        return next((t["function"]["name"] for t in tools if t["function"]["name"] in action), None)
