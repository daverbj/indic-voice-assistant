#!/bin/bash
export VOICE_HOME=${VOICE_HOME:-$(cd "$(dirname "$0")/.." && pwd)}
cd $VOICE_HOME/src/maya2-native
export HF_HUB_OFFLINE=1
exec $VOICE_HOME/venvs/tts/bin/python -m maya3.server --ckpt $VOICE_HOME/models/maya2-native --host 127.0.0.1 --port 18002 --max-seats 8
