#!/bin/bash
set -e

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

if [ ! -d ".venv" ]; then
  echo "→ Creating virtual environment…"
  python3 -m venv .venv
  echo "→ Installing dependencies…"
  .venv/bin/pip install -q -r requirements.txt
fi

echo "→ Starting RecipePusher via Doppler…"
echo "   Open http://localhost:7331 in your browser"
echo ""

/Users/danielhorn/.local/bin/doppler run \
  --project test \
  --config prd \
  -- .venv/bin/python app.py
