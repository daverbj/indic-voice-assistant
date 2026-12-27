#!/bin/bash
for s in app decide llm tts stt; do tmux kill-session -t "voice-$s" 2>/dev/null; done; echo stopped
