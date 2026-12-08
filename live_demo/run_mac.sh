#!/bin/bash
# First run: creates .venv here and installs numpy, opencv-python, onnxruntime (needs internet once).
# Later runs start immediately. Extra arguments are passed on, e.g.  bash run_mac.sh --no-person
set -e
cd "$(dirname "$0")"
if ! command -v python3 >/dev/null 2>&1; then
  echo "python3 not found. Install Python 3.12 from https://www.python.org/downloads/macos/ and run this again."; exit 1
fi
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements.txt
fi
exec .venv/bin/python safe_passage_live.py "$@"
