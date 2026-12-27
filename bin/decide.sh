#!/bin/bash
export VOICE_HOME=${VOICE_HOME:-$(cd "$(dirname "$0")/.." && pwd)}
cd $VOICE_HOME/app
export HF_HUB_OFFLINE=1
exec $VOICE_HOME/venvs/decide/bin/python -W ignore -m uvicorn decide_server:app --host 127.0.0.1 --port 18004
