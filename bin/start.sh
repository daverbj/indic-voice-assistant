#!/bin/bash
export VOICE_HOME=${VOICE_HOME:-$(cd "$(dirname "$0")/.." && pwd)}
# Starts all five services in tmux and waits until they are healthy (about 3 minutes).
cd $VOICE_HOME; mkdir -p logs
up() { tmux has-session -t "voice-$1" 2>/dev/null || tmux new-session -d -s "voice-$1" "bin/$1.sh > logs/$1.log 2>&1"; }
wait_for() {
  for _ in $(seq 150); do
    curl -sf -m 3 "localhost:$2/health" >/dev/null && { echo "$1 ready"; return; }
    tmux has-session -t "voice-$1" 2>/dev/null || break
    sleep 2
  done
  echo "$1 failed, see logs/$1.log"; exit 1
}
# The LLM measures free GPU memory as it starts, so the speech models must be loaded first.
up tts; up stt; wait_for stt 18003; wait_for tts 18002
up llm; wait_for llm 18001
up decide; wait_for decide 18004
up app; wait_for app 7860
