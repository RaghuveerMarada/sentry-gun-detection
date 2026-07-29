#!/usr/bin/env bash
# One-command launcher for Sentry. Usage:
#   ./run.sh                       # live webcam (default)
#   ./run.sh --source clip.mp4     # a video file
#   ./run.sh --no-window           # headless
# Any extra flags are passed straight through to the app.
set -e
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  echo "First run: creating environment (one-time, a few minutes)..."
  python3 -m venv .venv
  ./.venv/bin/pip install -q --upgrade pip
  ./.venv/bin/pip install -q -r requirements.txt
fi
exec ./.venv/bin/python -m src.main --device mps "$@"
