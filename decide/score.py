"""Scores a decision maker on the hand-written exam. usage: score.py rules | <model folder>"""
import collections, json, re, sys, time
sys.path.insert(0, "../app")
from decision import QUESTION, state_text
SCENES = __import__("exam_final" if "--final" in sys.argv else "exam").SCENES
from phrases import PHRASES

NEARBY = set("""মা ভাত দাও খিদে পেয়েছে|এই রিকশা যাবে?|বাবু পড়তে বস|দাদা চা দুটো দিন|গাড়িটা একটু সরান|টিভিটা একটু আস্তে করো|হ্যালো হ্যাঁ আমি পরে ফোন করছি|পরের স্টেশন দমদম|কাকু কত করে কিলো?|मम्मी खाना दो|भैया स्टेशन चलोगे?|दरवाज़ा बंद कर दो बेटा|अरे वो गाड़ी हटाओ|हैलो हाँ मैं बस पहुँच रहा हूँ|Can you pass me the salt|Platform number four|Hey mom I'm on a call|এই ছেলে বল লাগবে গায়ে|মিষ্টি কত করে দাদা|তোর বোন ফিরেছে?|মা দরজায় কে দেখো|ভাই লাইনে দাঁড়ান|হ্যাঁ রে আমি বাসে|बेटा जूते उतार के आओ|अगला स्टेशन राजीव चौक|हाँ बोल यार मैं बाहर हूँ|दूध वाले भैया आ गए|टीवी की आवाज़ कम करो|चाचा नमस्ते कैसे हैं|Who left the gate open|Two samosas please|Yeah I'll be home by six""".split("|"))
norm = lambda t: re.sub(r"[\W_]+", " ", t.lower()).strip()
seen = {norm(t) for d in PHRASES.values() for v in d.values() for t in v}
heard = {(r["lang"], r["text"], r["snr"]): r["heard"] for r in map(json.loads, open("heard_final.jsonl" if "--final" in sys.argv else "heard_exam.jsonl"))}
who = sys.argv[1]
if who == "rules":
    from barge_in import classify
    p = lambda st, reply, t: float(classify(t, reply=reply, speaking=True) == "interruption")
else:
    import laya
    agent = laya.load(who, device="cuda"); old = "hinglish" in who and "tuned" not in who
    q = QUESTION if not old else {"turn": {"type": "choice", "instructions": "Classify the user's current text in context: BACKCHANNEL is listener feedback; USER_DONE is a substantive contribution that can end here; USER_UNFINISHED is a substantive contribution needing more words; UNCLEAR means its intent is not yet clear.",
        "criteria": {"BACKCHANNEL": "listener feedback", "USER_DONE": "a substantive contribution that can end here", "USER_UNFINISHED": "a substantive contribution needing more words", "UNCLEAR": "its intent is not yet clear"}}}
    def p(st, reply, t):
        a = agent.predict_batch([st], q, batch_size=1, max_len=1024, head_max_len=256)[0]["answers"]["turn"]["probabilities"]
        return a["INTERRUPTION"] / sum(a[k] for k in q["turn"]["criteria"]) if not old else 1 - a["BACKCHANNEL"] - a["UNCLEAR"]
    p(state_text([], "x", True, "y", True), "x", "y")
tally = collections.defaultdict(list); wrong = []; ms = []
for form in ("text", None, 5):
    for lang, ask, reply, stop, go in SCENES:
        for t in stop + go:
            said = t if form == "text" else heard.get((lang, t, form), "")
            t0 = time.perf_counter(); v = p(state_text([{"role": "user", "content": ask}], reply, True, said, True), reply, said) if said else 0.0
            ms.append(1000 * (time.perf_counter() - t0)); ok = (v >= .5) == (t in stop)
            kind = "stop" if t in stop else "nearby" if t in NEARBY else "ack"
            name = {"text": "written", None: "spoken", 5: "spoken+noise"}[form]
            for key in ("all", name, kind, lang, "new wording" if norm(t) not in seen else "known wording"): tally[key].append(ok)
            if not ok and form == 5: wrong.append(f"{t} [{said}] {v:.2f}")
ms.sort()
print(who.split("/")[-1], " ".join(f"{k} {100 * sum(v) / len(v):.0f}%({len(v)})" for k, v in tally.items()), f"| {ms[len(ms) // 2]:.0f} ms, p95 {ms[int(len(ms) * .95)]:.0f}")
if "-v" in sys.argv: print("  wrong in noise:", "; ".join(wrong))
