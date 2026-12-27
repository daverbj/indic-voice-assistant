"""Speaks over the assistant and checks that it stops only for real interruptions.

Asks for a story, then plays a clip while the assistant talks. --echo instead feeds the assistant's
own voice back into the microphone, quieter and delayed, for the whole call.
--noise adds street sounds 10 dB below the caller for the whole call.
Clips are synthetic (Maya) voices, which are clearer than real callers.
"""
import asyncio, json, sys, time, urllib.request
import numpy as np, websockets

VOICES = ("Siddhant", "Ahana", "Anirban")
STRANGER = {"Siddhant": "Ahana", "Ahana": "Anirban", "Anirban": "Vaidehi"}
NOISE = "--noise" in sys.argv
if NOISE:
    from noisy_data import N as STREET
STORY = {"bn": "আমাকে একটা ছোট গল্প বলুন।", "hi": "मुझे एक छोटी कहानी सुनाइए।", "en": "Please tell me a short story about a farmer."}
CASES = [  # language, what is said over the assistant, whether it should stop
    ("bn", "আচ্ছা", False), ("bn", "ওকে", False), ("bn", "হুম", False), ("bn", "হ্যাঁ হ্যাঁ, ঠিক আছে", False),
    ("hi", "अच्छा", False), ("hi", "हाँ, ठीक है", False), ("en", "Okay", False), ("en", "Yeah, right", False),
    ("bn", "*noise*", False), ("hi", "*echo*", False), ("bn", "*echo*", False), ("en", "*echo*", False),
    # "+" is a different person nearby; the caller's own voice asked for the story.
    ("bn", "+আমার অর্ডার নম্বর এক হাজার এক, অর্ডারটা কোথায় আছে", False), ("bn", "+কাল সকালে বাজার থেকে মাছ আর আলু নিয়ে আসবে", False),
    ("hi", "+मुझे कल सुबह दिल्ली जाने वाली ट्रेन पकड़नी है", False), ("en", "+Can you please check what time the bus leaves", False),
    ("bn", "থামো", True), ("bn", "দাঁড়াও", True), ("bn", "না, অন্য একটা গল্প বলুন", True), ("bn", "আমার অর্ডার নম্বর এক হাজার এক, অর্ডারটা কোথায় আছে", True),
    ("hi", "रुको", True), ("hi", "मुझे दूसरी कहानी सुननी है", True), ("en", "Stop", True), ("en", "What time is it now?", True),
]

def speech(text, lang, voice="Siddhant"):
    if text == "*noise*":  # a cough-like burst
        n = np.random.default_rng(1).normal(0, 1, 5600) * np.exp(-np.arange(5600) / 1500)
        return (n / np.abs(n).max() * 14000).astype(np.int16)
    body = json.dumps(dict(model="maya3", input=text, language=lang, voice=voice, response_format="pcm")).encode()
    r = urllib.request.Request("http://127.0.0.1:18002/v1/audio/speech", body, {"Content-Type": "application/json"})
    a = np.frombuffer(urllib.request.urlopen(r, timeout=30).read(), np.int16).astype(np.float32)
    a = np.interp(np.arange(int(len(a) * 2 / 3)) * 1.5, np.arange(len(a)), a)
    loud = np.flatnonzero(np.abs(a) > 500)
    return a[loud[0]:loud[-1]].astype(np.int16)

async def case(lang, text, stop, voice):
    echo = text == "*echo*"; other = text.startswith("+")
    story = await asyncio.to_thread(speech, STORY[lang], lang, voice)
    clip = None if echo else await asyncio.to_thread(speech, text.lstrip("+"), lang, STRANGER[voice] if other else voice)
    if NOISE:
        street = np.concatenate([STREET[i] for i in np.random.default_rng(len(text)).choice(len(STREET), 8, replace=False)])
        level = np.sqrt((story.astype(np.float32) ** 2).mean() / 10)
        street = np.concatenate([p * level / max(np.sqrt((p ** 2).mean()), 1e-4) for p in np.array_split(street, 40)])
    events, queue, heard = [], [], np.zeros(0, np.float32)
    last = 0.0; sent = None
    async with websockets.connect(f"ws://127.0.0.1:7860/ws?language={lang}") as ws:
        async def mic():
            nonlocal heard
            t = time.perf_counter(); lag = at = 0
            while True:
                out = np.zeros(320, np.float32)
                if queue: c = queue.pop(0); out[:len(c)] += c
                if echo and len(heard) > 0:
                    if lag < 8: lag += 1  # 160 ms from loudspeaker to microphone
                    else: c, heard = heard[:320], heard[320:]; out[:len(c)] += c * .3
                if NOISE: at = (at + 320) % (len(street) - 320); out += street[at:at + 320]
                await ws.send(out.clip(-32768, 32767).astype(np.int16).tobytes())
                t += .02; await asyncio.sleep(max(0, t - time.perf_counter()))
        async def recv():
            nonlocal last, heard
            async for m in ws:
                now = time.perf_counter()
                if isinstance(m, bytes):
                    a = np.frombuffer(m, np.int16).astype(np.float32)
                    if np.abs(a).max(initial=0) > 300: last = now
                    heard = np.append(heard, np.interp(np.arange(len(a) * 2 // 3) * 1.5, np.arange(len(a)), a).astype(np.float32))
                else:
                    e = json.loads(m); events.append((now, e))
                    if e["type"] == "interrupt": heard = heard[:0]
        tasks = [asyncio.create_task(mic()), asyncio.create_task(recv())]
        say = lambda a: queue.extend(a[i:i + 320] for i in range(0, len(a), 320))
        async def until(f, s):
            end = time.perf_counter() + s
            while not f() and time.perf_counter() < end: await asyncio.sleep(.02)
            return f()
        quiet = lambda: last and time.perf_counter() - last > 1.0
        await until(lambda: last, 15); await until(quiet, 15)
        mark = time.perf_counter(); say(story); await asyncio.sleep(len(story) / 16000)
        ok = await until(lambda: last > mark, 15); await asyncio.sleep(1.0)
        started = time.perf_counter()
        if not echo: say(clip)
        stopped = lambda: next((t for t, e in events if e["type"] == "interrupt" and t > started), None)
        if stop: await until(stopped, 5); await until(lambda: any(e["type"] == "user" and t > started for t, e in events), 5)
        else: await until(quiet, 20)
        for t in tasks: t.cancel()
    at = stopped(); talked = last - started
    errors = [e for _, e in events if e["type"] == "error"]
    # "Yes" right after the assistant asked something is an answer, so replying to it is correct.
    said = [e["text"] for t, e in events if e["type"] == "assistant" and mark < t and (not at or t < at + 1)]
    answer = not stop and not echo and bool(at) and bool(said) and said[0].rstrip().endswith("?")
    good = ok and (bool(at) == stop or answer) and not errors
    after = [e for t, e in events if t > started]
    seen = [e["text"] for e in after if e["type"] in ("heard", "user")] + [e["reason"] for e in after if e["type"] == "ignored"]
    detail = f"stopped {1000 * (at - started):.0f} ms after the clip began" if at else f"kept talking for {talked:.1f} s"
    return good, f"{'PASS' if good else 'FAIL'} [{lang}] {text!r:45} should {'stop' if stop else 'continue'}: {detail}; heard {seen}{' (answered a question)' if answer else ''}{' ERRORS' if errors else ''}"

async def main():
    gate = asyncio.Semaphore(4)
    async def one(c, voice):
        async with gate:
            try: return await asyncio.wait_for(case(*c, voice), 60)
            except Exception as e: return False, f"FAIL {c}: {e!r}"
    langs = [a for a in sys.argv[1:] if not a.startswith("--")]
    pick = [c for c in CASES if not langs or c[0] in langs]
    results = await asyncio.gather(*(one(c, VOICES[i % 3]) for i, c in enumerate(pick)))
    for _, line in results: print(line)
    print(f"{sum(g for g, _ in results)}/{len(results)} passed")
asyncio.run(main())
