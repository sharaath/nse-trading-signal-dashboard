import os
import sys
from pathlib import Path

# Ensure market-signal-bot is always on sys.path
bot_root = str(Path(__file__).resolve().parent.parent)
if bot_root not in sys.path:
    sys.path.insert(0, bot_root)

os.environ["SYSTEM_MODE"] = "PAPER"
os.environ["FORCE_SCAN"] = "true"
os.environ["DISABLE_TELEGRAM_POLLING"] = "true"
