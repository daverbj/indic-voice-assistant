"""Writes training examples with the local LLM: scenes, then lines spoken over the assistant with known intent."""
import asyncio, json, random, re, sys
import aiohttp

LANG = {"bn": "colloquial Bengali in Bengali script", "hi": "colloquial Hindi in Devanagari", "en": "Indian English"}
TOPICS = """a folk story|a delivery order|a refund|mild fever|a cooking recipe|the weather|a train journey|bank account basics|school homework|
farming advice|a recent cricket match|a festival|exercise|mobile recharge|a job interview|places to visit|saving electricity|a movie|childcare|
a government scheme|learning English|a joke|today's plan|a home repair|music|history of a city|a doctor's appointment|shopping for clothes|
a pet|traffic and directions|wedding planning|a science question|a poem|a complaint about a product|insurance|diet|gardening|booking a hotel""".replace("\n", "").split("|")
KINDS = {
 "question": "a question about what the assistant is saying", "different": "asks for something different on this topic",
 "correction": "says the assistant misunderstood what they wanted", "situation": "gives a new fact about their own situation that changes the answer"}
SCRIPT = {"bn": r"[\u0980-\u09ff]", "hi": r"[\u0900-\u097f]", "en": r"[A-Za-z]"}
LINES = {k: {"type": "array", "items": {"type": "string", "maxLength": 90}, "minItems": 4, "maxItems": 4} for k in KINDS}
SCHEMA = {"type": "object", "required": ["user", "assistant", *KINDS], "properties": {
    "user": {"type": "string", "maxLength": 120}, "assistant": {"type": "string", "maxLength": 420}, **LINES}}

def prompt(lang, topic, seed):
    kinds = "\n".join(f"- {k}: {v}" for k, v in KINDS.items())
    return f"""A caller in India talks to a voice assistant in {LANG[lang]}. Never use another script. Topic: {topic}. Variation {seed}.
"user" is what the caller asked. "assistant" is the reply it reads aloud: two to four plain spoken sentences.
Then, for each kind, write 4 different short things (2 to 10 words) the caller says to cut in while it is talking:
{kinds}
Answer with JSON only."""

def clean(d, lang):
    ok = lambda t: len(re.findall(SCRIPT[lang], t)) >= 0.6 * len(re.sub(r"[\W\d_]", "", t)) and len(t) > 2
    if not ok(d["assistant"]): return None
    return {**d, **{k: list(dict.fromkeys(filter(ok, d[k]))) for k in KINDS}}

async def main(out, counts, limit=24):
    gate = asyncio.Semaphore(limit); rng = random.Random(7); done = 0
    jobs = [(l, rng.choice(TOPICS), i) for l, n in counts.items() for i in range(n)]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as http:
        with open(out, "a") as f:
            async def one(l, topic, i):
                nonlocal done
                body = {"model": "sarvam-30b", "temperature": 0.9, "top_p": 0.95, "max_tokens": 900, "messages": [{"role": "user", "content": prompt(l, topic, i)}],
                        "chat_template_kwargs": {"thought": "I will answer with the JSON."}, "response_format": {"type": "json_schema", "json_schema": {"name": "scene", "schema": SCHEMA}}}
                async with gate:
                    try:
                        async with http.post("http://127.0.0.1:18001/v1/chat/completions", json=body) as r:
                            d = json.loads((await r.json())["choices"][0]["message"]["content"])
                    except Exception as e:
                        print("skip", type(e).__name__, flush=True); return
                d = clean(d, l)
                if not d: return
                f.write(json.dumps({"lang": l, "topic": topic, **d}, ensure_ascii=False) + "\n"); f.flush(); done += 1
            await asyncio.gather(*(one(*j) for j in jobs))
    print("scenes", done)
if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], dict(zip(("bn", "hi", "en"), map(int, sys.argv[2:5])))))
