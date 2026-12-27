"""Interruption service: POST {history, assistant, speaking, heard, finished} to /decide.

Returns the probability that what was heard should stop the assistant.
"""
import asyncio
import os
import time

import laya
from fastapi import FastAPI
from pydantic import BaseModel

from decision import QUESTION, state_text

agent = laya.load(os.environ.get("DECIDE_MODEL", os.environ.get("VOICE_HOME", "/workspace/voice") + "/models/decide/tuned"), device="cuda")
app = FastAPI()
gpu_lock = asyncio.Lock()


class Heard(BaseModel):
    history: list[dict] = []
    assistant: str
    speaking: bool
    heard: str
    finished: bool


def ask(h: Heard) -> float:
    state = state_text(h.history, h.assistant, h.speaking, h.heard, h.finished)
    odds = agent.predict_batch([state], QUESTION, batch_size=1, max_len=1024, head_max_len=256)[0]["answers"]["turn"]["probabilities"]
    return odds["INTERRUPTION"] / (odds["INTERRUPTION"] + odds["CONTINUATION"])


ask(Heard(assistant="warm up", speaking=True, heard="okay", finished=True))


@app.get("/health")
async def health():
    return {"ready": True}


@app.post("/decide")
async def decide(h: Heard):
    started = time.perf_counter()
    async with gpu_lock:
        p = await asyncio.to_thread(ask, h)
    return {"interrupt": round(p, 3), "ms": round(1000 * (time.perf_counter() - started))}
