import sqlite3
import os

db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "marketsignalbot.db")
print(f"Connecting to: {os.path.abspath(db_path)}")
conn = sqlite3.connect(db_path)
c = conn.cursor()

print("=== ALL RECENT OPTION MOMENTUM HISTORY ===")
c.execute("SELECT id, symbol, strike, option_type, contract, old_premium, new_premium, pct_change, oi_change, volume, spot_price, timestamp FROM option_momentum_history ORDER BY id DESC LIMIT 20")
rows = c.fetchall()
for r in rows:
    print(r)

print("\n=== ALL RECENT PAPER TRADES ===")
c.execute("SELECT id, symbol, direction, option_contract, entry_price, current_price, stop_loss, target_1, target_2, target_3, reason, entry_time FROM paper_trades ORDER BY id DESC LIMIT 10")
rows = c.fetchall()
for r in rows:
    print(r)

print("\n=== SEARCH FOR 25800 ===")
c.execute("SELECT id, symbol, strike, option_type, contract, old_premium, new_premium, pct_change, oi_change, volume, spot_price, timestamp FROM option_momentum_history WHERE contract LIKE '%25800%'")
rows = c.fetchall()
for r in rows:
    print(r)

print("\n=== SEARCH PAPER TRADES FOR 25800 ===")
c.execute("SELECT id, symbol, direction, option_contract, entry_price, current_price, stop_loss, target_1, target_2, target_3, reason, entry_time FROM paper_trades WHERE option_contract LIKE '%25800%'")
rows = c.fetchall()
for r in rows:
    print(r)

print("\n=== TOTAL COUNTS ===")
c.execute("SELECT count(*) FROM option_momentum_history")
print("Option momentum count:", c.fetchone()[0])
c.execute("SELECT count(*) FROM signal_history")
print("Signal history count:", c.fetchone()[0])
c.execute("SELECT count(*) FROM paper_trades")
print("Paper trades count:", c.fetchone()[0])
c.execute("SELECT count(*) FROM scan_logs")
print("Scan logs count:", c.fetchone()[0])
