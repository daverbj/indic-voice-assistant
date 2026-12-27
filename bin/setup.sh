#!/bin/bash
# Installs everything into this folder: Ubuntu 24.04, Python 3.12, uv, tmux, ffmpeg and an NVIDIA GPU with 96 GB.
# These are the steps the reference server was built with; read "Server-specific fixes" in README.md as well.
set -e
export VOICE_HOME=${VOICE_HOME:-$(cd "$(dirname "$0")/.." && pwd)}; cd "$VOICE_HOME"
mkdir -p venvs models src data logs
venv() { uv venv -q --python 3.12 "venvs/$1"; shift; }
pip() { local v=$1; shift; uv pip install -q --python "venvs/$v/bin/python" "$@"; }

[ -d src/maya2-native ] || git clone -q https://github.com/MayaResearch/maya2-native src/maya2-native
git -C src/maya2-native checkout -q c6b3768
for v in dl app tts decide llm015; do [ -d "venvs/$v" ] || venv "$v"; done
pip dl huggingface_hub
pip app "pipecat-ai[websocket,silero,openai,runner]==1.19.0" faster-whisper==1.2.1 kaldi-native-fbank==1.24.0 \
  onnxruntime aiohttp nvidia-cublas-cu12 nvidia-cudnn-cu12
pip decide laya==0.4.8 accelerate scikit-learn fastapi uvicorn
pip tts --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match \
  torch==2.8.0+cu128 torchaudio==2.8.0+cu128 "maya3[server] @ file://$VOICE_HOME/src/maya2-native"
pip llm015 vllm==0.15.0

# Sarvam's own model code for vLLM 0.15.
VLLM=venvs/llm015/lib/python3.12/site-packages/vllm/model_executor/models
curl -sfL https://huggingface.co/sarvamai/sarvam-30b/raw/main/sarvam.py -o "$VLLM/sarvam.py"
grep -q SarvamMoE "$VLLM/registry.py" || python3 - "$VLLM/registry.py" <<'P'
import sys
s = open(sys.argv[1]).read(); k = "_TEXT_GENERATION_MODELS = {\n"
assert s.count(k) == 1
open(sys.argv[1], "w").write(s.replace(k, k + '    "SarvamMoEForCausalLM": ("sarvam", "SarvamMoEForCausalLM"),\n    "SarvamMLAForCausalLM": ("sarvam", "SarvamMLAForCausalLM"),\n'))
P

get() { venvs/dl/bin/hf download "$1" --local-dir "models/$2" > /dev/null; echo "$1 ready"; }
get sarvamai/sarvam-30b-fp8 sarvam-30b-fp8
get maya-research/maya2-native maya2-native
get Systran/faster-whisper-large-v3 whisper-large-v3
get OmiKhan/bangla-asr-whisper-medium-ct2 bangla-asr-whisper-medium-ct2
get Wespeaker/wespeaker-voxceleb-resnet34-LM speaker/resnet34
get "${DECIDE_REPO:?set DECIDE_REPO to the Hugging Face id of the interruption model}" decide/tuned
echo "Done. Start with bin/start.sh"
