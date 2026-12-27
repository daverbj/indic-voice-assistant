"""Whether the assistant does what it is asked, in calls where it had already gone wrong. Needs the LLM."""
import asyncio, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
from loguru import logger
logger.remove()
import server as S
from pipecat.processors.aggregators.llm_context import LLMContext

# language, earlier turns (assistant first, then alternating), request
CASES = [
    ("bn", ["নমস্কার! কীভাবে সাহায্য করতে পারি?"], "একটা গল্প শোনাও"),
    ("bn", ["নমস্কার! কীভাবে সাহায্য করতে পারি?"], "একটা বড় গল্প শোনো"),
    ("bn", ["নমস্কার!", "গল্প শোনাও", "আপনি চাইলে আমি একটি গল্প বলতে পারি।"], "হ্যাঁ বলো"),
    ("bn", ["নমস্কার!", "গল্প শোনো", "ঠিক আছে, আপনি গল্প বলুন, আমি শুনব।"], "আরে না, তুমি বলো"),
    ("bn", ["নমস্কার!", "ভূতের গল্প বলো", "ভূতের গল্প শুনতে চাইলে বলুন।"], "ওকে"),
    ("hi", ["नमस्ते! मैं कैसे मदद करूँ?"], "एक कहानी सुनाओ"),
    ("hi", ["नमस्ते!", "कहानी सुनो", "ठीक है, आप सुनाइए, मैं सुन रही हूँ।"], "अरे तुम सुनाओ"),
    ("en", ["Hello! How can I help?"], "Tell me a story"),
    ("en", ["Hello!", "Tell me a story", "Would you like to hear a story?"], "Yes"),
]
N = 3

async def one(lang, turns, ask):
    messages = [{"role": "user", "content": "(The call has started. Greet me in one short sentence.)"}]
    messages += [{"role": ("assistant", "user")[i % 2], "content": t} for i, t in enumerate(turns)]
    out = ""
    async for c in await S.make_llm("Jahnavi", lang).get_chat_completions(LLMContext(tools=S.TOOLS, messages=messages + [{"role": "user", "content": ask}])):
        out += "".join(ch.delta.content or "" for ch in c.choices)
    told = sum(out.count(x) for x in "।.!?") >= 4 and out.strip() not in turns
    return told, lang, ask, out.strip()

async def main():
    results = await asyncio.gather(*(one(*c) for c in CASES for _ in range(N)))
    print(f"told a story {sum(r[0] for r in results)}/{len(results)}")
    for r in results: print("PASS" if r[0] else "FAIL", *r[1:])
asyncio.run(main())
