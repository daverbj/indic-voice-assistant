#!/bin/bash
export VOICE_HOME=${VOICE_HOME:-$(cd "$(dirname "$0")/.." && pwd)}
cd $VOICE_HOME/app
V=$VOICE_HOME/venvs/app
export LD_LIBRARY_PATH=$(echo $V/lib/python3.12/site-packages/nvidia/*/lib | tr ' ' ':')
exec $V/bin/uvicorn stt_server:app --host 127.0.0.1 --port 18003
