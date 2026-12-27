"""End-to-end test: speaks to the assistant over its WebSocket and measures reply time.

usage: conversation.py <language> <question.wav> [--interrupt]
"""
import asyncio, json, sys, time, wave
import numpy as np, websockets

lang, path, barge = sys.argv[1], sys.argv[2], "--interrupt" in sys.argv
w = wave.open(path); a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32); sr = w.getframerate()
speech = np.interp(np.arange(int(len(a) * 16000 / sr)) * sr / 16000, np.arange(len(a)), a).astype(np.int16)
loud = np.flatnonzero(np.abs(speech) > 500); speech = speech[loud[0]:loud[-1]]  # so timing starts at the last word

async def main():
    st = {"audio": 0, "last": 0.0, "first": None, "spoke_end": None, "interrupt": None}; events = []; queue = []
    async with websockets.connect(f"ws://127.0.0.1:7860/ws?language={lang}") as ws:
        async def mic():
            t = time.perf_counter(); chunk = 320
            while True:
                if queue:
                    data, done = queue.pop(0); await ws.send(data)
                    if done: st["spoke_end"] = time.perf_counter(); st["first"] = None
                else: await ws.send(bytes(chunk * 2))
                t += chunk / 16000; await asyncio.sleep(max(0, t - time.perf_counter()))
        async def recv():
            async for m in ws:
                now = time.perf_counter()
                if isinstance(m, bytes):
                    if np.abs(np.frombuffer(m, np.int16)).max(initial=0) > 300:
                        st["audio"] += len(m); st["last"] = now
                        if st["spoke_end"] and not st["first"]: st["first"] = now
                else:
                    d = json.loads(m); events.append(d)
                    if d["type"] == "interrupt": st["interrupt"] = now
        tasks = [asyncio.create_task(mic()), asyncio.create_task(recv())]
        def speak():
            n = [speech[i:i + 320].tobytes() for i in range(0, len(speech), 320)]
            queue.extend((c, i == len(n) - 1) for i, c in enumerate(n))
        async def until(f, s):
            end = time.perf_counter() + s
            while not f() and time.perf_counter() < end: await asyncio.sleep(.02)
            return f()
        quiet = lambda: st["last"] and time.perf_counter() - st["last"] > 1.2
        assert await until(lambda: st["audio"] > 0, 15), f"no greeting: {events}"
        await until(quiet, 12); speak()
        ok = await until(lambda: st["first"], 25)
        print(f"[{lang}] heard-to-reply: {1e3*(st['first']-st['spoke_end']):.0f} ms" if ok else "NO REPLY")
        if barge:
            await asyncio.sleep(.3); st["interrupt"] = None; t = time.perf_counter(); speak()
            ok = await until(lambda: st["interrupt"], 6)
            print(f"interruption: {1e3*(st['interrupt']-t):.0f} ms after the user started talking" if ok else "NOT INTERRUPTED")
            await until(lambda: st["spoke_end"] and st["spoke_end"] > t and st["first"], 20)
        await until(quiet, 15); await asyncio.sleep(.5)
        for t in tasks: t.cancel()
    for e in events: print(json.dumps(e, ensure_ascii=False))
asyncio.run(asyncio.wait_for(main(), 75))
