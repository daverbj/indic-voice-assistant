#!/bin/bash
export VOICE_HOME=${VOICE_HOME:-$(cd "$(dirname "$0")/.." && pwd)}
cd $VOICE_HOME/app
exec $VOICE_HOME/venvs/app/bin/uvicorn server:app --host 127.0.0.1 --port 7860
