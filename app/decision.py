"""The question put to the decision model, shared by training and the live service."""
import json

OPTIONS = {"INTERRUPTION": "the caller wants the assistant to stop, answer, repeat or change something",
           "CONTINUATION": "the caller is only listening or reacting, or somebody else is talking nearby"}
QUESTION = {"turn": {"type": "choice", "criteria": OPTIONS, "instructions":
    "A voice assistant is talking and something is heard. Should it stop for this, or carry on talking?"}}


def state_text(history: list[dict], assistant: str, speaking: bool, heard: str, finished: bool) -> str:
    """Args: history is the last few turns, assistant what is being said, finished whether the sound has ended."""
    return json.dumps({
        "history": [{"role": m["role"], "content": m["content"][-300:]} for m in history[-4:]],
        "assistant_spoken_text": assistant[-600:], "assistant_state": "speaking" if speaking else "idle",
        "user_speech_state": "silent" if finished else "speaking", "user_partial_text": heard,
    }, ensure_ascii=False, separators=(",", ":"))
