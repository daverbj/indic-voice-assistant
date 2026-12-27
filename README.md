# On-premises Indian-language voice assistant

Browser → Pipecat → speech-to-text → LLM → text-to-speech → browser. Bengali, Hindi and English.
Everything runs on one GPU server; models are loaded with Hugging Face access turned off.

It can be interrupted like a person: it ignores "আচ্ছা", "ठीक है" and "okay", stops for real interruptions, learns the caller's
voice during the call and ignores most other people nearby. A small fine-tuned model makes the decision in about 30 ms.

## Install

`bin/setup.sh`, then `bin/start.sh`. It was built on Ubuntu 24.04 with a
96 GB NVIDIA GPU, of which it uses about 75 GB. The setup script collects the steps used on that server and has not been run
from start to finish on a new one. Set `VOICE_HOME` to use another folder.

## Services

| Service | Port (localhost only) | Model | Log |
|---|---|---|---|
| stt | 18003 | Bengali: OmiKhan/bangla-asr-whisper-medium-ct2. Hindi, English, detection: Whisper large-v3 | logs/stt.log |
| llm | 18001 | Sarvam-30B FP8 on vLLM 0.15 | logs/llm.log |
| tts | 18002 | Maya 2 Native | logs/tts.log |
| decide | 18004 | Laya (Hinglish turn detector), fine-tuned here: [daverbj/laya-interruption-bn-hi-en](https://huggingface.co/daverbj/laya-interruption-bn-hi-en) | logs/decide.log |
| app | 7860 | Pipecat | logs/app.log |

From the install folder: `bin/start.sh` (about 2 minutes) and `bin/stop.sh`.

There is no login. The app listens on localhost only, so reach it through an SSH tunnel to port 7860.
Add authentication and HTTPS before exposing it to a network.

## Tests (run on the server, from `tests/`, with `../venvs/app/bin/python`)
- `make_questions.py`: create the spoken test questions `q_*.wav`
- `conversation.py bn q_bn_order.wav [--interrupt]`: a full spoken call, with timings
- `stt_bench.py <model folder>`: word error on 100 real Bengali recordings (FLEURS)
- `barge_in.py [bn] [hi] [en]`: talks over the assistant; "okay", noise and echo must not stop it, real interruptions must. `--noise` adds street sounds
- `voice_lock.py`: simulated calls with 40 Bengali speakers in noise; needs `data/slr53` and `data/esc50`
- `tool_accuracy.py [--solo] [--show]`: whether the right tool is called
- `reply_quality.py`: print sample replies to read
- `follows_requests.py`: whether it tells a story when asked, instead of offering one
- `offline.py`: checks the planning step, prompt template and sound filter without a GPU or models; runs anywhere

## Server-specific fixes
- `venvs/llm015`: vLLM 0.15.0 with Sarvam's own `sarvam.py` and registry entry added.
- `libcurand`, `libcublas`, `libcusparse` and `libcusolver` dev packages installed for CUDA 13.2.
- `VLLM_DISABLED_KERNELS` in `bin/llm.sh` avoids a CUBLAS version clash.
- `app/sarvam_voice.jinja` adds the `route` and `thought` options used by `LocalLLMService`.

## Changing things
- Tools: `app/tools.py` (orders are demo data). Also name each tool in `PROMPT` in `app/server.py`.
- Speech-to-text engine: add a class with `transcribe()` in `app/stt_server.py`.

## Talking over the assistant

The assistant's voice drops to a quarter as soon as it hears something, then `app/barge_in.py` decides whether to stop.
There are no word lists. Each sound goes through three checks:

1. **Clear enough?** `app/services.py` drops text with low transcription confidence. If the assistant was silent, it asks the
   caller to repeat, once in a row. The limits (`MIN_CONFIDENCE`) work well for Bengali and poorly for Hindi and English.
2. **The caller's voice?** `app/voice_lock.py` learns the voice during the call and ignores clearly different ones. Sounds under a second are
   too short to judge, so they pass. The voice
   is kept in memory only and is gone when the call ends. A second voice that keeps talking to a silent assistant is accepted.
3. **Interruption or continuation?** The `decide` service reads the recent conversation, the current reply and the words heard,
   and returns the probability of an interruption. If the service fails, the assistant stops.

### How well it works

- Decision model, on an exam scored only after training: 85% right, against 60% for the word lists it replaced. It catches 84% of
  interruptions and 93% of acknowledgements.
- Voice check, 40 unseen Bengali speakers: keeps the caller 92-99% of the time and drops 62-75% of other people's sentences.
- Live test calls, two rounds, one with street noise: 15 of 16 interruptions, 14 of 16 acknowledgements and 6 of 8 people nearby
  were handled correctly.
- Known weakness: it needs echo cancellation, which browsers provide. With its own voice fed back uncancelled, it interrupted
  itself in 5 of 6 test calls. Use headphones if that happens.

**Not yet tested with the real models:** in a real call the assistant kept offering a story instead of telling it, and dropped
many sounds as unclear. The planning step in `LocalLLMService`, the prompt and the sound limits were changed afterwards, and
the figures above are from before that. Only `tests/offline.py` has been run since. On a GPU server, run `follows_requests.py`,
`tool_accuracy.py` and `barge_in.py` first.

### Retraining the decision model (in `decide/`)

1. Add example lines to `phrases.py`, under `stop` or `go`. Never copy lines from `exam.py` or `exam_final.py`.
2. `../venvs/app/bin/python hear.py phrases heard_phrases.jsonl`, then `build.py`.
3. `../venvs/decide/bin/python train.py ../models/decide/hinglish ../models/decide/tuned-new`
4. `../venvs/decide/bin/python score.py ../models/decide/tuned-new -v`; add `--final` for the second exam.
5. If it is better, replace `models/decide/tuned` and restart `voice-decide`.

## Licence

Apache-2.0. `app/sarvam_voice.jinja` is adapted from the chat template of Sarvam-30B (Apache-2.0, Sarvam AI). Models and datasets
are downloaded separately and keep their own licences; ESC-50, used for noise in tests, is for non-commercial use.
