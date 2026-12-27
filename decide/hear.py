"""Speaks each line in a synthetic voice, adds noise, and records what speech recognition makes of it."""
import os
import asyncio, json, random, sys
import aiohttp, numpy as np
sys.path.insert(0, os.environ.get("VOICE_HOME", "/workspace/voice") + "/tests")
from noisy_data import mix

VOICES = ("Jahnavi", "Ahana", "Vaidehi", "Siddhant", "Satvik", "Anirban")

async def hear(jobs, out, limit=5):
    """jobs: (lang, text, voice, snr or None, "street" or "babble")"""
    gate = asyncio.Semaphore(limit); done = 0
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60)) as http:
        with open(out, "a") as f:
            async def one(lang, text, voice, snr, kind):
                nonlocal done
                async with gate:
                    try:
                        for wait in (.5, 1, 2, 4, 8):
                            async with http.post("http://127.0.0.1:18002/v1/audio/speech", json=dict(model="maya3", input=text, language=lang, voice=voice, response_format="pcm")) as r:
                                raw = await r.read()
                            if r.status == 200: break
                            await asyncio.sleep(wait)  # the speech server queues only a few requests
                        a = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
                        a = np.interp(np.arange(int(len(a) * 2 / 3)) * 1.5, np.arange(len(a)), a).astype(np.float32)
                        a = np.concatenate([np.zeros(4800, np.float32), a, np.zeros(3200, np.float32)])
                        if snr is not None: a = mix(a, snr, kind, None)
                        async with http.post(f"http://127.0.0.1:18003/transcribe?language={lang}", data=(np.clip(a, -1, 1) * 32767).astype(np.int16).tobytes()) as r:
                            heard = (await r.json())["text"]
                    except Exception as e:
                        print("skip", type(e).__name__, flush=True); return
                f.write(json.dumps(dict(lang=lang, text=text, heard=heard, voice=voice, snr=snr), ensure_ascii=False) + "\n"); done += 1
            await asyncio.gather(*(one(*j) for j in jobs))
    print("heard", done)

if __name__ == "__main__":
    from exam import SCENES
    if sys.argv[1] == "final": from exam_final import SCENES
    from phrases import PHRASES
    rng = random.Random(11); noise = lambda: rng.choice([(None, "street"), (10, "street"), (5, "street"), (0, "street"), (8, "babble")])
    if sys.argv[1] in ("exam", "final"):
        jobs = [(l, t, VOICES[i % 6], snr, "street") for l, _, _, stop, go in SCENES for i, t in enumerate(stop + go) for snr in (None, 5)]
    elif sys.argv[1] == "phrases":
        jobs = [(l, t, v, *noise()) for l, d in PHRASES.items() for t in d["stop"] + d["go"] for v in rng.sample(VOICES, 3)]
    else:
        lines = [(s["lang"], t) for s in map(json.loads, open("scenes.jsonl")) for k in ("question", "different", "correction", "situation") for t in s[k][:2]]
        jobs = [(l, t, rng.choice(VOICES), *noise()) for l, t in rng.sample(lines, min(1500, len(lines)))]
    asyncio.run(hear(jobs, sys.argv[2]))
