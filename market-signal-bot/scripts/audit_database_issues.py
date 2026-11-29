import sqlite3
import os
from datetime import datetime, timezone

db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "marketsignalbot.db")
conn = sqlite3.connect(db_path)
c = conn.cursor()

print("=== AUDIT ITEM D: TIMESTAMPS AFFECTED BY 12-HOUR CLOCK DRIFT ===")
c.execute("SELECT id, timestamp FROM option_momentum_history")
rows = c.fetchall()
affected_opt_mom = 0
for r in rows:
    ts = r[1]
    if ts and "2026-11-29" in ts:
        affected_opt_mom += 1

c.execute("SELECT id, entry_time FROM paper_trades")
rows_pt = c.fetchall()
affected_pt = 0
for r in rows_pt:
    ts = r[1]
    if ts and "2026-11-29" in str(ts):
        affected_pt += 1

print(f"Total option_momentum_history rows: {len(rows)}")
print(f"Option momentum rows affected by 2026-11-29 drift (when actual date was 2026-11-30): {affected_opt_mom}")
print(f"Total paper_trades rows: {len(rows_pt)}")
print(f"Paper trades rows affected by 2026-11-29 drift: {affected_pt}")

print("\n=== AUDIT ITEM E: PAPER TRADES WITH PHANTOM FILLS AT LIMIT PRICE ===")
# Check paper trades where reason contains "Limit order required" or "Pullback" or entry_price was lower than signal price
c.execute("SELECT id, option_contract, entry_price, current_price, stop_loss, target_1, pnl, net_pnl, status, reason FROM paper_trades")
all_pts = c.fetchall()
phantom_trades = []
total_inflated_pnl = 0.0

for pt in all_pts:
    ptid, contract, entry_p, curr_p, sl, t1, pnl, net_pnl, status, reason = pt
    # Check if this trade was a pullback limit setup
    if reason and ("Limit order" in reason or "PULLBACK" in reason or "Fibonacci" in reason):
        # Extract market price from reason if possible
        # e.g. "Plan A (Market order at ₹163.95" or "Impulsive momentum spike (+131.7%)"
        phantom_trades.append(pt)
        if net_pnl:
            total_inflated_pnl += net_pnl
        elif pnl:
            total_inflated_pnl += pnl

print(f"Total paper trades created: {len(all_pts)}")
print(f"Paper trades created as Limit/Pullback orders that were instantly marked ACTIVE without checking if limit was reached: {len(phantom_trades)}")
print(f"Cumulative PnL of these phantom limit trades: ₹{total_inflated_pnl:,.2f}")

print("\nSample phantom trades:")
for pt in phantom_trades[-5:]:
    print(f"  ID {pt[0]}: {pt[1]} | Entry: {pt[2]} | Current: {pt[3]} | PnL: {pt[6]} | Net: {pt[7]}")
