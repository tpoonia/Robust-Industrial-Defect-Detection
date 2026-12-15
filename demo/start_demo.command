#!/bin/bash
# Double-click to launch the class demo. The browser opens automatically.
cd "$(dirname "$0")/.."
source .venv/bin/activate || { echo "Could not find .venv — see README.md"; read; exit 1; }
python demo/server.py
