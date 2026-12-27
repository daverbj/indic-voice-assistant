"""Voice assistant: browser <-WebSocket-> Pipecat <-> local speech-to-text, LLM and text-to-speech."""
import json
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import aiohttp
from fastapi import FastAPI, WebSocket
from fastapi.responses import FileResponse, JSONResponse
from loguru import logger

from pipecat.audio.turn.smart_turn.base_smart_turn import SmartTurnParams
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    Frame, InputAudioRawFrame, InputTransportMessageFrame, InterruptionFrame, LLMRunFrame,
    OutputAudioRawFrame, OutputTransportMessageFrame, OutputTransportMessageUrgentFrame, TTSSpeakFrame,
)
from pipecat.observers.user_bot_latency_observer import UserBotLatencyObserver
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair, LLMUserAggregatorParams,
)
from pipecat.serializers.base_serializer import FrameSerializer
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams, FastAPIWebsocketTransport
from pipecat.turns.user_stop.speech_timeout_user_turn_stop_strategy import SpeechTimeoutUserTurnStopStrategy
from pipecat.turns.user_stop.turn_analyzer_user_turn_stop_strategy import TurnAnalyzerUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner

from barge_in import BargeInStartStrategy, Decider
from services import LocalLLMService, LocalSTTService, MayaTTSService
from tools import TOOLS

STT_URL = os.environ.get("STT_URL", "http://127.0.0.1:18003")
LLM_URL = os.environ.get("LLM_URL", "http://127.0.0.1:18001/v1")
TTS_URL = os.environ.get("TTS_URL", "http://127.0.0.1:18002")
DECIDE_URL = os.environ.get("DECIDE_URL", "http://127.0.0.1:18004")
MAX_SESSIONS = int(os.environ.get("MAX_SESSIONS", "4"))

LANGUAGES = {"auto": "the language the user speaks", "bn": "Bengali", "hi": "Hindi", "en": "Indian English"}
VOICES = ("Jahnavi", "Ahana", "Vaidehi", "Siddhant", "Satvik", "Anirban")
SMART_TURN_LANGUAGES = {"auto", "bn", "hi", "en", "mr"}

ASK_AGAIN = {"bn": "ঠিক শুনতে পাইনি, আবার বলবেন?", "hi": "ठीक से सुनाई नहीं दिया, फिर से बोलेंगे?", "en": "Sorry, I didn't catch that. Could you say it again?"}
PROMPT = """You are {voice}, a warm and helpful voice assistant for people in India. You are an AI, and say so if asked.
Reply in {language}, in natural spoken sentences, with no markdown, lists, emoji or symbols.

Do what the user asks, in this very reply. Never offer to do it, ask permission, or announce it instead of doing it.
- Question or small talk: one or two short sentences.
- Story, poem, joke, explanation or steps: give the whole thing now, in about five to eight short sentences. If the user did not
  choose a topic, choose one yourself. Start with its first line.
- "Yes", "okay" or "go on" after you offered something: do it now.
If the user repeats a request, your last reply failed them. Do not say it again; do what they asked.

Write Bengali in Bengali script and Hindi in Devanagari, never in Roman letters. Common English words are fine.
The user's words come from speech recognition and may contain mistakes. Infer the likely meaning, and ask briefly only
if you cannot. Words for "tell" and "listen" are often confused: someone who says "listen to a story" ("গল্প শোনো", "कहानी सुनो") wants
you to tell one. You are the one who talks, so never say that you will listen to the user's story unless they start telling it.

This call started on {date}, Indian time. Use that for questions about yesterday or tomorrow.
You do not know the current time or any order's status. The only way to know them is to call a tool:
- time or date question -> call get_current_time
- order question with a number -> call check_order_status
Call the tool straight away, before saying anything. Never guess, and never say you will check without calling."""

app = FastAPI()
active = 0


class RawAudioSerializer(FrameSerializer):
    """Binary messages are s16le PCM (16 kHz in, 24 kHz out); text messages are JSON events."""

    async def serialize(self, frame: Frame) -> list[str | bytes]:
        if self.should_ignore_frame(frame):
            return []
        if isinstance(frame, InterruptionFrame):
            return [json.dumps({"type": "interrupt"})]
        if isinstance(frame, OutputAudioRawFrame):
            return [frame.audio]
        if isinstance(frame, (OutputTransportMessageFrame, OutputTransportMessageUrgentFrame)):
            return [json.dumps(frame.message, ensure_ascii=False)]
        return []

    async def deserialize(self, data: str | bytes) -> list[Frame]:
        if isinstance(data, bytes):
            return [InputAudioRawFrame(audio=data[: len(data) & ~1], sample_rate=16000, num_channels=1)]
        try:
            return [InputTransportMessageFrame(message=json.loads(data))]
        except ValueError:
            return []


def system_prompt(voice: str, language: str) -> str:
    date = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%A, %d %B %Y")
    return PROMPT.format(voice=voice, language=LANGUAGES[language], date=date)


def make_llm(voice: str, language: str) -> LocalLLMService:
    return LocalLLMService(
        api_key="local", base_url=LLM_URL, reply_language=LANGUAGES[language],
        settings=LocalLLMService.Settings(
            model="sarvam-30b", temperature=0.4, max_tokens=600,
            system_instruction=system_prompt(voice, language),
        ),
    )


async def run_session(websocket: WebSocket, language: str, voice: str, http: aiohttp.ClientSession):
    transport = FastAPIWebsocketTransport(
        websocket=websocket,
        params=FastAPIWebsocketParams(
            audio_in_enabled=True, audio_out_enabled=True, audio_in_sample_rate=16000,
            audio_out_sample_rate=24000, serializer=RawAudioSerializer(),
        ),
    )
    llm = make_llm(voice, language)
    tts = MayaTTSService(session=http, url=TTS_URL, voice=voice, language=language)

    # Smart Turn is not trained on every Indian language, so others end the turn on silence.
    # When Smart Turn thinks the user is mid-sentence, it waits at most `stop_secs` of silence.
    stop = [TurnAnalyzerUserTurnStopStrategy(
        turn_analyzer=LocalSmartTurnAnalyzerV3(params=SmartTurnParams(stop_secs=1.2)))
    ] if language in SMART_TURN_LANGUAGES else [SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=0.6)]

    async def send(**message):
        await worker.queue_frame(OutputTransportMessageUrgentFrame(message=message))

    asked_again = False

    async def on_ignored(reason: str, text: str, ask: bool):
        """Tells the page what was ignored, and once in a row asks the caller to repeat unclear speech."""
        nonlocal asked_again
        await send(type="ignored", reason=reason, text=text)
        if ask and not asked_again:
            asked_again = True
            await worker.queue_frame(TTSSpeakFrame(ASK_AGAIN.get(language, ASK_AGAIN["hi"])))

    def history() -> list[dict]:
        return [{"role": m["role"], "content": m["content"]} for m in context.messages[1:]  # after the greeting request
                if isinstance(m, dict) and m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str)][-4:]

    context = LLMContext(tools=TOOLS)
    decide = Decider(session=http, url=DECIDE_URL, history=history, reply=lambda: tts.reply)
    stt = LocalSTTService(session=http, url=STT_URL, language=language, on_ignored=on_ignored,
                          assistant_silent=lambda: barge_in.assistant_silent)
    barge_in = BargeInStartStrategy(preview=stt.preview, decide=decide, notify=send)
    pair = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            # The defaults (0.2 s, volume 0.6) miss words as short as "থামো".
            vad_analyzer=SileroVADAnalyzer(params=VADParams(start_secs=0.1, min_volume=0.4)), user_turn_strategies=UserTurnStrategies(start=[barge_in], stop=stop),
            user_turn_stop_timeout=2.5),  # recovery when speech could not be transcribed
    )
    user, assistant = pair.user(), pair.assistant()
    latency = UserBotLatencyObserver()
    worker = PipelineWorker(
        Pipeline([transport.input(), stt, user, llm, tts, transport.output(), assistant]),
        params=PipelineParams(audio_in_sample_rate=16000, audio_out_sample_rate=24000),
        observers=[latency], enable_rtvi=False,
    )

    @user.event_handler("on_user_turn_stopped")
    async def on_user(_, __, message):
        nonlocal asked_again
        if message.content:
            asked_again = False
            barge_in.answering()
            await send(type="user", text=message.content)

    @assistant.event_handler("on_assistant_turn_stopped")
    async def on_assistant(_, message):
        if message.content:
            await send(type="assistant", text=message.content, interrupted=message.interrupted)

    @latency.event_handler("on_latency_breakdown")
    async def on_latency(_, breakdown):
        parts = [{"label": c.label, "ms": round(c.duration_secs * 1000)} for c in breakdown.contributions]
        logger.info(f"latency {breakdown.total_secs:.3f}s {parts}")
        await send(type="latency", total_ms=round(breakdown.total_secs * 1000), parts=parts)

    @worker.event_handler("on_pipeline_error")
    async def on_error(_, frame):
        logger.error(frame.error)
        await send(type="error", text="A speech or language service had a problem. Please try again.")

    greeting = "Hindi" if language == "auto" else LANGUAGES[language]

    @transport.event_handler("on_client_connected")
    async def on_connected(_, __):
        context.add_message({"role": "user", "content": f"(The call has started. Greet me in one short sentence in {greeting}.)"})
        await worker.queue_frame(LLMRunFrame())

    @transport.event_handler("on_client_disconnected")
    async def on_disconnected(_, __):
        await worker.cancel()

    await WorkerRunner(handle_sigint=False).run(worker)


@app.get("/")
async def index():
    return FileResponse(Path(__file__).with_name("index.html"))


@app.get("/health")
async def health():
    status = {}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3)) as http:
        for name, url in (("stt", STT_URL), ("llm", LLM_URL.removesuffix("/v1")), ("tts", TTS_URL), ("decide", DECIDE_URL)):
            try:
                async with http.get(f"{url}/health") as r:
                    status[name] = r.status == 200
            except (aiohttp.ClientError, TimeoutError):
                status[name] = False
    return JSONResponse({**status, "sessions": active}, 200 if all(status.values()) else 503)


@app.websocket("/ws")
async def ws(websocket: WebSocket, language: str = "auto", voice: str = VOICES[0]):
    global active
    await websocket.accept()
    if language not in LANGUAGES or voice not in VOICES:
        return await websocket.close(1008, "unknown language or voice")
    if active >= MAX_SESSIONS:
        return await websocket.close(1013, "all lines are busy")
    active += 1
    try:
        async with aiohttp.ClientSession() as http:
            await run_session(websocket, language, voice, http)
    finally:
        active -= 1
