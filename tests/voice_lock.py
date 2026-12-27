"""Simulated calls with 40 Bengali speakers the thresholds never saw: does the lock keep the caller and drop others?"""
import os
import sys
sys.path[:0] = [os.environ.get("VOICE_HOME", "/workspace/voice") + "/app"]
from noisy_data import *
from voice_lock import VoiceLock
m = S(R + "/models/speaker/resnet34/voxceleb_resnet34_LM.onnx") if "S" in globals() else None
calls = spk[40:80]
def run(kind, snr, first="caller"):
    own, other, short, back, lost = [], [], [], [], 0
    for s in calls:
        lock = VoiceLock(); others = [o for o in rng.choice([x for x in calls if x != s], 4, replace=False)]
        def say(who, i, secs=None):
            a = A[who, by[who][i][0]]; a = a[:int(secs * 16000)] if secs else a
            a = mix(a, snr, kind, who) if snr is not None else a
            return lock.hear(m(a.astype(np.float32)).tolist(), len(a) / 16000, True), len(a) / 16000
        if first == "stranger":
            say(others[0], 0); say(others[0], 1); got = [say(s, i)[0] for i in range(7)]
            back.append(next((i for i, g in enumerate(got) if g and all(got[i:])), 7)); continue
        for i in range(3): say(s, i)
        for i in range(3, 7):
            r, d = say(s, i); (own if d >= .8 else short).append(r)
            r, d = say(others[i % 4], i)
            if d >= .8: other.append(r)
    if first == "stranger": print(f"{kind} {snr} dB, stranger speaks first: caller fully accepted after {np.mean(back):.1f} sentences on average, never within 7: {sum(b == 7 for b in back)}/{len(back)}"); return
    print(f"{kind or 'clean'} {snr} dB: caller kept {100*np.mean(own):.0f}% (n={len(own)}), short words kept {100*np.mean(short or [1]):.0f}%, other people dropped {100-100*np.mean(other):.0f}% (n={len(other)})")
run("street", None); run("street", 10); run("street", 5); run("babble", 10); run("babble", 5); run("street", 10, "stranger")


def short_words(snr):
    """Half-second words inside 1.5 s of street noise, through the live speech service, after three sentences."""
    import json, urllib.request
    from concurrent.futures import ThreadPoolExecutor
    def ask(a):
        a = np.concatenate([np.zeros(8000), a, np.zeros(8000)]).astype(np.float32)
        a = mix(a, snr, "street", None)
        data = (np.clip(a, -1, 1) * 32767).astype(np.int16).tobytes()
        r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18003/transcribe?language=bn", data)))
        return r["voice"], r["secs"]
    def middle(who, i):
        a = A[who, by[who][i][0]]; m = len(a) // 2
        return a[m - 4000:m + 4000]
    def call(job):
        s, o = job; lock = VoiceLock()
        for i in range(3): lock.hear(*ask(A[s, by[s][i][0]]), True)
        short = [ask(middle(s, i)) for i in (3, 4)]
        return [lock.matches(*x) for x in short], lock.hear(*ask(A[o, by[o][3][0]]), False), [x[1] for x in short]
    with ThreadPoolExecutor(3) as pool:
        got = list(pool.map(call, [(s, calls[(i + 7) % len(calls)]) for i, s in enumerate(calls)]))
    print(f"live service, street {snr} dB: caller's half-second words kept {100*np.mean([g[0] for g in got]):.0f}%, "
          f"measured as {np.median([g[2] for g in got]):.2f} s, other people's sentences dropped {100-100*np.mean([g[1] for g in got]):.0f}%")
short_words(10); short_words(5)
