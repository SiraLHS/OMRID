#!/bin/bash
# OMRID 0.4 - Offline Real-Time AI Translator (Raspberry Pi Standalone)
cd "$(dirname "$0")"

# Activate the local virtual environment (.venv) if it exists(로컬 가상환경(.venv)이 존재하면 자동 활성화)
if [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
fi

python3 main.py "$@"
