"""Speech-to-text service: POST raw 16 kHz mono s16le PCM to /transcribe?language=bn|hi|en|auto.

The voice pipeline only knows this HTTP interface, so another engine can replace Whisper by
implementing `Engine.transcribe`.
"""
import asyncio
import os
import re
import time
from pathlib import Path

import kaldi_native_fbank as knf
import numpy as np
import onnxruntime as ort
from faster_whisper.vad import VadOptions, get_speech_timestamps
from fastapi import FastAPI, HTTPException, Request
from faster_whisper import WhisperModel

SAMPLE_RATE = 16000
MAX_SECONDS = 60
# Real Bengali speech scores up to about 0.6 here; silence and noise score about 0.85.
MAX_NO_SPEECH = 0.8
AUTO_LANGUAGES = ("bn", "hi", "en")


class WhisperEngine:
    """Whisper large-v3 for detection, Hindi and English, and a Bengali fine-tune for Bengali."""

    def __init__(self, path: str, bengali_path: str):
        self.model = WhisperModel(path, device="cuda", compute_type="float16")
        self.bengali = WhisperModel(bengali_path, device="cuda", compute_type="float16")

    def transcribe(self, audio: np.ndarray, language: str) -> tuple[str, str, float]:
        if language == "auto":
            # Whisper often confuses related languages, so only choose between the ones we serve.
            _, _, probs = self.model.detect_language(audio)
            scores = dict(probs)
            language = max(AUTO_LANGUAGES, key=lambda code: scores.get(code, 0.0))
        bengali = language == "bn"
        model = self.bengali if bengali else self.model
        segments, _ = model.transcribe(
            audio,
            language=language,
            # The Bengali model drops first words when timestamps are on, and needs no beam search.
            without_timestamps=bengali,
            beam_size=1 if bengali else 5,
            max_new_tokens=400,  # stops runaway repetition
            temperature=0.0,
            condition_on_previous_text=False,
        )
        segments = [s for s in segments if s.no_speech_prob < MAX_NO_SPEECH]
        text = " ".join(s.text.strip() for s in segments)
        confidence = float(np.mean([s.avg_logprob for s in segments])) if segments else 0.0
        if bengali:
            text = re.sub(r"^\s*00\s+", "", text)  # the Bengali model sometimes starts with a stray "00"
        return text.strip(), language, confidence


class VoicePrint:
    """WeSpeaker ResNet34: a 256-number description of who is speaking. Runs on the CPU beside Whisper."""

    def __init__(self, path: str):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.model = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
        self.input = self.model.get_inputs()[0].name

    def describe(self, audio: np.ndarray) -> tuple[list[float] | None, float]:
        """Returns the voice and the seconds of speech it is based on. Noise around the speech is left out."""
        parts = get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=200, speech_pad_ms=60))
        if not parts:
            return None, 0.0
        audio = np.concatenate([audio[p["start"]:p["end"]] for p in parts])[:SAMPLE_RATE * 6]
        secs = len(audio) / SAMPLE_RATE
        if secs < 0.3:
            return None, secs
        options = knf.FbankOptions()
        options.frame_opts.dither, options.frame_opts.window_type, options.mel_opts.num_bins = 0, "hamming", 80
        bank = knf.OnlineFbank(options)
        bank.accept_waveform(SAMPLE_RATE, (audio * 32768).tolist())
        bank.input_finished()
        frames = np.stack([bank.get_frame(i) for i in range(bank.num_frames_ready)]).astype(np.float32)
        voice = self.model.run(None, {self.input: (frames - frames.mean(0))[None]})[0][0]
        return (voice / np.linalg.norm(voice)).round(4).tolist(), secs


app = FastAPI()
MODELS = Path(os.environ.get("VOICE_HOME", "/workspace/voice")) / "models"
engine = WhisperEngine(
    os.environ.get("STT_MODEL", str(MODELS / "whisper-large-v3")),
    os.environ.get("STT_MODEL_BN", str(MODELS / "bangla-asr-whisper-medium-ct2")),
)
voices = VoicePrint(str(MODELS / "speaker/resnet34/voxceleb_resnet34_LM.onnx"))
gpu_lock = asyncio.Lock()


@app.get("/health")
async def health():
    return {"ready": True, "engine": type(engine).__name__}


@app.post("/transcribe")
async def transcribe(request: Request, language: str = "auto"):
    body = await request.body()
    if len(body) % 2 or len(body) > MAX_SECONDS * SAMPLE_RATE * 2:
        raise HTTPException(400, f"expected s16le PCM of at most {MAX_SECONDS} s")
    audio = np.frombuffer(body, dtype=np.int16).astype(np.float32) / 32768.0
    started = time.perf_counter()
    voice = asyncio.create_task(asyncio.to_thread(voices.describe, audio))
    async with gpu_lock:
        text, detected, confidence = await asyncio.to_thread(engine.transcribe, audio, language)
    voice, secs = await voice
    return {"text": text, "language": detected, "confidence": round(confidence, 3), "voice": voice,
            "secs": round(secs, 2), "ms": round(1000 * (time.perf_counter() - started))}
