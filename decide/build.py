"""Turns scenes, phrases and speech-recognition variants into training rows. Exam lines are left out."""
import collections, csv, json, os, random, re, sys
sys.path.insert(0, "../app")
from decision import QUESTION, state_text
import exam, exam_final
from phrases import PHRASES

rng = random.Random(5)
norm = lambda t: re.sub(r"[\W_]+", " ", t.lower()).strip()
exam_long = {norm(t) for _, _, _, s, g in exam.SCENES + exam_final.SCENES for t in s + g if len(norm(t).split()) >= 3}  # "okay" cannot be avoided
scenes = [json.loads(l) for l in open("scenes.jsonl")]
variants = collections.defaultdict(list)
for f in filter(os.path.exists, ("heard_phrases.jsonl", "heard_lines.jsonl")):
    for r in map(json.loads, open(f)):
        if r["heard"].strip(): variants[r["lang"], r["text"]].append(r["heard"])
spoken = lambda l, t: rng.choice(variants[l, t]) if variants[l, t] and rng.random() < .6 else t
strangers = [t for i, (_, _, t) in enumerate(csv.reader(open("../data/slr53/utt_spk_text.tsv"), delimiter="\t", quoting=csv.QUOTE_NONE)) if i % 40 == 0]
bank = {}
for l, d in PHRASES.items():
    for k, v in d.items():
        v = [t for t in v if norm(t) not in exam_long]; rng.shuffle(v); n = len(v) // 8
        bank[l, k] = {"val": v[:n], "train": v[n:]}
QUESTION_ENDS = {"bn": ["আপনি কি আরও শুনতে চান?", "এটা কি আপনার কাজে লাগবে?", "আমি কি শুরু করব?", "আর কিছু জানতে চান?"],
                 "hi": ["क्या आप और सुनना चाहेंगे?", "क्या मैं शुरू करूँ?", "क्या यह ठीक रहेगा?", "और कुछ जानना है?"],
                 "en": ["Would you like to hear more?", "Shall I start?", "Does that help?", "Is this the right order?"]}
ANSWERS = {"bn": ["হ্যাঁ", "হ্যাঁ বলুন", "ঠিক আছে", "না", "হুম", "আচ্ছা", "জি", "ওকে", "অবশ্যই", "হ্যাঁ হ্যাঁ"],
           "hi": ["हाँ", "हाँ जी", "ठीक है", "नहीं", "जी", "ओके", "हम्म", "हाँ बताइए", "बिल्कुल"],
           "en": ["Yes", "Yeah", "Okay", "No", "Sure", "Yes please", "Mm-hmm", "Right"]}

def cut(t):  # speech that has not finished yet
    w = t.split()
    return " ".join(w[:rng.randint(1, len(w))]) if len(w) > 1 else t

def again(t):  # people repeat commands as often as they repeat "okay"
    return f"{t} {t}" if len(t.split()) <= 2 and rng.random() < .15 else t

out = {"train": [], "val": []}
for i, s in enumerate(scenes):
    part = "val" if i % 10 == 0 else "train"; l = s["lang"]; said = s["assistant"].strip()
    ask = {"role": "user", "content": s["user"]}
    def add(text, label, speaking=True, reply=said):
        if norm(text) in exam_long or not text.strip(): return
        finished = rng.random() < .55
        if not finished: text = cut(text)
        history = [] if rng.random() < .15 else [ask]
        if rng.random() < .3:
            o = rng.choice([x for x in scenes if x["lang"] == l]); history = [{"role": "user", "content": o["user"]}, {"role": "assistant", "content": o["assistant"]}] + history
        out[part].append({"state": state_text(history, reply, speaking, text, finished), "questions": QUESTION, "expected": {"turn": label}})
    for k in ("question", "different", "correction", "situation"):
        for t in rng.sample(s[k], min(2, len(s[k]))): add(spoken(l, t), "INTERRUPTION")
    for t in rng.sample(bank[l, "stop"][part], min(11, len(bank[l, "stop"][part]))): add(again(spoken(l, t)), "INTERRUPTION")
    for t in rng.sample(bank[l, "go"][part], min(13, len(bank[l, "go"][part]))): add(again(spoken(l, t)), "CONTINUATION")
    if l == "bn":
        for t in rng.sample(strangers, 2): add(t, "CONTINUATION")
    w = said.split()
    if len(w) > 6:  # the assistant's own voice coming back through the microphone
        for _ in range(2): j = rng.randrange(len(w) - 3); add(" ".join(w[j:j + rng.randint(3, 9)]), "CONTINUATION")
    if i % 2 == 0:  # "yes" while it talks is listening; right after a question it is an answer
        q = said + " " + rng.choice(QUESTION_ENDS[l]); a = rng.choice(ANSWERS[l])
        add(a, "INTERRUPTION", speaking=False, reply=q)
        if a not in ("না", "नहीं", "No"): add(a, "CONTINUATION", reply=said)
for k, rows in out.items():
    rng.shuffle(rows); open(f"{k}.jsonl", "w").writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(k, len(rows), collections.Counter(r["expected"]["turn"] for r in rows))
