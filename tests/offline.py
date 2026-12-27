"""Checks that need no GPU or models: a stand-in LLM server renders the real prompt template."""
import asyncio, json, sys
from pathlib import Path
APP = Path(__file__).resolve().parent.parent / "app"
sys.path.insert(0, str(APP))
import jinja2
from aiohttp import web
from loguru import logger
logger.remove()
import server as S
from pipecat.processors.aggregators.llm_context import LLMContext
from services import LocalSTTService

env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"])
env.filters["tojson"] = lambda v, ensure_ascii=True: json.dumps(v, ensure_ascii=ensure_ascii)
template = env.from_string((APP / "sarvam_voice.jinja").read_text())
prompts, broken = [], False

async def chat(request):
    body = await request.json()
    options = body.get("chat_template_kwargs", {})
    text = template.render(messages=body["messages"], tools=body.get("tools"), add_generation_prompt=True, **options)
    if broken and not body.get("stream"): return web.Response(status=500)
    if options.get("route"): answer = " check_order_status" if "1001" in body["messages"][-1]["content"] else " none"
    elif options.get("intent"): answer = " tell a story"
    else: prompts.append(text); answer = "ok"
    base = {"id": "x", "created": 0, "model": "sarvam-30b"}
    if not body.get("stream"):
        return web.json_response({**base, "object": "chat.completion", "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": answer}}]})
    chunk = {**base, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": answer}}]}
    return web.Response(text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n", content_type="text/event-stream")

async def ending(*messages):
    """The end of the prompt from which the reply is generated."""
    async for _ in await S.make_llm("Jahnavi", "bn").get_chat_completions(LLMContext(tools=S.TOOLS, messages=list(messages))): pass
    return prompts[-1].rsplit("<|assistant|>\n", 1)[1]

async def main():
    global broken
    app = web.Application(); app.router.add_post("/v1/chat/completions", chat)
    runner = web.AppRunner(app); await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0); await site.start()
    S.LLM_URL = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}/v1"
    user = lambda t: {"role": "user", "content": t}
    end = await ending(user("গল্প শোনাও"))
    assert end.startswith("<think>The user wants me to tell a story. No tool is needed.") and end.endswith("</think>\n"), end
    assert await ending(user("order 1001")) == "<think>I need to call check_order_status now.</think>\n"
    call = {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "check_order_status", "arguments": {"order_id": "1001"}}}]}
    end = await ending(user("order 1001"), call, {"role": "tool", "tool_call_id": "1", "content": "{}"})
    assert end.startswith("<think>No tool is needed."), end
    broken = True
    end = await ending(user("গল্প শোনাও"))
    assert end.startswith("<think>No tool is needed."), end
    await runner.cleanup()

    async def ignored(**_): pass
    stt = LocalSTTService(session=None, url="", language="bn", on_ignored=ignored, assistant_silent=lambda: True)
    me, other = [1.0, 0.0], [0.0, 1.0]
    sound = lambda c, voice, text="গল্প শোনাও": {"text": text, "confidence": c, "language": "bn", "voice": voice, "secs": 2.0}
    assert not stt._unclear(sound(-0.4, me)) and stt._unclear(sound(-0.6, me))
    stt._lock.hear(me, 2.0, True)
    assert not stt._unclear(sound(-0.6, me)) and stt._unclear(sound(-0.6, other)) and stt._unclear(sound(-0.9, me))
    assert stt._unclear(sound(-0.1, me, "বাবু বাবু বাবু বাবু"))
    print("all offline checks passed")
asyncio.run(main())
