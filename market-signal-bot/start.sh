#!/usr/bin/env bash
set -e

echo "==================================================="
echo "Starting MarketSignalBot 24/7 Cloud Service"
echo "==================================================="

# 1. Refresh Angel One Session if credentials provided
if [ -n "$ANGEL_API_KEY" ] && [ -n "$ANGEL_TOTP_KEY" ]; then
    echo "Refreshing Angel One session..."
    python scripts/angel_auto_login.py || true
fi

# 2. Start Telegram listener in background
echo "Starting Telegram listener..."
python -m bot.main &

# 3. Start Market scanner worker in background
echo "Starting Market scanner worker..."
python -m worker.main &

# 4. Start FastAPI server on port 7860 (Hugging Face default)
echo "Starting Web API on port 7860..."
exec uvicorn api.main:app --host 0.0.0.0 --port 7860
