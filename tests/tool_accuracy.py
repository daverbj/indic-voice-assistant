"""Tool accuracy and speed through the app's real LLM service. Each question runs N times."""
import asyncio, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
from loguru import logger
logger.remove()
import server as S
from pipecat.processors.aggregators.llm_context import LLMContext

T, O = "get_current_time", "check_order_status"
CASES = [
    ("hi", "अभी कितने बजे हैं?", T), ("hi", "आज कौन सा दिन है?", T), ("bn", "এখন কটা বাজে?", T), ("bn", "আজ কত তারিখ?", T),
    ("en", "What time is it now?", T), ("bn", "কাল কী বার?", T), ("bn", "আমার অর্ডার নম্বর ১০০১, অর্ডারটা কোথায়?", O),
    ("bn", "Amar order number 1001", O), ("hi", "ऑर्डर नंबर एक हज़ार दो का स्टेटस बताओ", O), ("en", "Where is my order 1002?", O),
    ("bn", "অর্ডারটা কি আজ আসবে? নম্বর ১০০২", O), ("en", "My order number is one zero zero one", O),
    ("bn", "বৃষ্টির দিনে কী রান্না করা যায়?", None), ("hi", "मुझे नींद नहीं आती, क्या करूँ?", None), ("bn", "দুর্গাপূজা কেন পালন করা হয়?", None),
    ("bn", "আমার মন খারাপ লাগছে", None), ("bn", "তুমি কে?", None), ("hi", "भारत की राजधानी क्या है?", None), ("hi", "धन्यवाद, बस इतना ही", None),
    ("en", "What should I see in Kolkata?", None), ("en", "Can you help me with my order?", None), ("hi", "मेरा ऑर्डर कहाँ है?", None),
    ("hi", "समय बर्बाद मत करो", None), ("en", "Tell me a fun fact about elephants.", None),
]
N = 5

async def main():
    gate = asyncio.Semaphore(1 if "--solo" in sys.argv else 6)
    async def one(lang, q, want):
        llm = S.make_llm("Jahnavi", lang)
        ctx = LLMContext(tools=S.TOOLS, messages=[
            {"role": "user", "content": "(The call has started. Greet me in one short sentence.)"},
            {"role": "assistant", "content": "Hello! How can I help?"}, {"role": "user", "content": q}])
        async with gate:
            t, first, text, name, args = time.perf_counter(), None, "", None, ""
            async for c in await llm.get_chat_completions(ctx):
                for ch in c.choices:
                    if ch.delta.content or ch.delta.tool_calls: first = first or time.perf_counter() - t
                    text += ch.delta.content or ""
                    for tc in ch.delta.tool_calls or []:
                        name = name or tc.function.name; args += tc.function.arguments or ""
        good = name == want and (want or text.strip()) and "think" not in text and (want != O or any(n in args for n in ("1001", "1002", "১০০")))
        return bool(good), first or 9, q, want, name, args, text
    n = 1 if "--solo" in sys.argv else N
    r = await asyncio.gather(*(one(*c) for c in CASES for _ in range(n)))
    f = sorted(x[1] for x in r)
    print(f"correct {sum(x[0] for x in r)}/{len(r)}; first token median {f[len(f)//2]*1e3:.0f} ms, slowest {f[-1]*1e3:.0f} ms")
    for x in r:
        if not x[0]: print("  BAD", x[2:])
        elif "--show" in sys.argv: print("  ", x[2], "->", x[4] or x[6].strip(), x[5])
asyncio.run(main())
