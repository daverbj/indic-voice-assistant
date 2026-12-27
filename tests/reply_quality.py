"""Print chat replies for several fixed thoughts, to compare by reading."""
import asyncio, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
from loguru import logger
logger.remove()
import server as S
from pipecat.processors.aggregators.llm_context import LLMContext
Q = [("bn", "দুর্গাপূজা কেন পালন করা হয়?"), ("bn", "আমার মন খারাপ লাগছে"), ("bn", "তুমি কে?"), ("bn", "কলকাতায় কী কী দেখার আছে?"), ("bn", "আমার ফোনটা চার্জ হচ্ছে না"),
     ("hi", "मेरा ऑर्डर कहाँ है?"), ("hi", "बच्चे को बुखार है, क्या करूँ?"), ("hi", "मुझे एक चुटकुला सुनाओ"), ("en", "Can you help me with my order?")]
GREET = {"bn": "নমস্কার! আমি কীভাবে সাহায্য করতে পারি?", "hi": "नमस्ते! मैं आपकी कैसे मदद करूँ?", "en": "Hello! How can I help?"}
THOUGHTS = {"empty": "", "answer": "No tool is needed. I will answer the user directly in {l}, in one or two short sentences.",
            "helpful": "No tool is needed. I will give the user a helpful, specific answer in {l} only, in one or two short spoken sentences."}
async def one(k, l, q):
    llm = S.make_llm("Jahnavi", l); llm.reply_thought = THOUGHTS[k].format(l=S.LANGUAGES[l])
    ctx = LLMContext(tools=S.TOOLS, messages=[{"role": "user", "content": "(The call has started. Greet me in one short sentence.)"}, {"role": "assistant", "content": GREET[l]}, {"role": "user", "content": q}])
    out = ""
    async for c in await llm.get_chat_completions(ctx):
        for ch in c.choices: out += (ch.delta.content or "") + ("[TOOL]" if ch.delta.tool_calls else "")
    return out.strip()
async def main():
    for l, q in Q:
        print("\n" + q)
        for k, o in zip(THOUGHTS, await asyncio.gather(*(one(k, l, q) for k in THOUGHTS))): print(f"  {k:8s} {o}")
asyncio.run(main())
