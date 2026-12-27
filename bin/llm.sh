#!/bin/bash
export VOICE_HOME=${VOICE_HOME:-$(cd "$(dirname "$0")/.." && pwd)}
cd $VOICE_HOME
export HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_MOE_FP8=0 PATH=$VOICE_HOME/venvs/llm015/bin:$PATH
export VLLM_DISABLED_KERNELS=FlashInferFP8ScaledMMLinearKernel  # use vLLM's own FP8 kernels; flashinfer's clash with torch's CUBLAS
exec vllm serve $VOICE_HOME/models/sarvam-30b-fp8 --served-model-name sarvam-30b \
 --host 127.0.0.1 --port 18001 --trust-remote-code --quantization modelopt --gpu-memory-utilization 0.60 \
 --max-model-len 16384 --max-num-seqs 16 --enable-prefix-caching \
 --enable-auto-tool-choice --tool-call-parser glm45 --chat-template $VOICE_HOME/app/sarvam_voice.jinja
