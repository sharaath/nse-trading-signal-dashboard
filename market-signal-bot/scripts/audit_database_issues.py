import sqlite3
import os
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from db.models import init_db

init_db()

db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "marketsignalbot.db")
conn = sqlite3.connect(db_path)
c = conn.cursor()

apply_flags = "--apply-flags" in sys.argv

print("=== AUDIT ITEM D: TIMESTAMPS AFFECTED BY 12-HOUR CLOCK DRIFT ===")
c.execute("SELECT id, timestamp FROM option_momentum_history")
rows = c.fetchall()
drift_mom_ids = []
for r in rows:
    ts = r[1]
    if ts and "2026-11-29" in ts:
        drift_mom_ids.append(r[0])

c.execute("SELECT id, entry_time FROM paper_trades")
rows_pt = c.fetchall()
drift_pt_ids = []
for r in rows_pt:
    ts = r[1]
    if ts and "2026-11-29" in str(ts):
        drift_pt_ids.append(r[0])

print(f"Total option_momentum_history rows: {len(rows)}")
print(f"Option momentum rows affected by 2026-11-29 drift (when actual date was 2026-11-30): {len(drift_mom_ids)}")
print(f"Total paper_trades rows: {len(rows_pt)}")
print(f"Paper trades rows affected by 2026-11-29 drift: {len(drift_pt_ids)}")

print("\n=== AUDIT ITEM E: PAPER TRADES WITH PHANTOM FILLS AT LIMIT PRICE ===")
c.execute("SELECT id, option_contract, entry_price, current_price, stop_loss, target_1, pnl, net_pnl, status, reason FROM paper_trades")
all_pts = c.fetchall()
phantom_trades = []
total_inflated_pnl = 0.0

for pt in all_pts:
    ptid, contract, entry_p, curr_p, sl, t1, pnl, net_pnl, status, reason = pt
    if reason and ("Limit order" in reason or "PULLBACK" in reason or "Fibonacci" in reason):
        phantom_trades.append(pt)
        if net_pnl:
            total_inflated_pnl += net_pnl
        elif pnl:
            total_inflated_pnl += pnl

print(f"Total paper trades created: {len(all_pts)}")
print(f"Paper trades created as Limit/Pullback orders that were instantly marked ACTIVE without checking if limit was reached: {len(phantom_trades)}")
print(f"Cumulative PnL of these phantom limit trades: ₹{total_inflated_pnl:,.2f}")

if apply_flags:
    for mid in drift_mom_ids:
        c.execute("UPDATE option_momentum_history SET audit_flag = 'CLOCK_DRIFT_12H' WHERE id = ?", (mid,))
    phantom_ids = {pt[0] for pt in phantom_trades}
    drift_pt_set = set(drift_pt_ids)
    for pid in phantom_ids | drift_pt_set:
        flags = []
        if pid in drift_pt_set:
            flags.append("CLOCK_DRIFT_12H")
        if pid in phantom_ids:
            flags.append("PHANTOM_LIMIT_FILL")
        c.execute("UPDATE paper_trades SET audit_flag = ? WHERE id = ?", ("|".join(flags), pid))
    conn.commit()
    print(f"\nFlagged audit_flag column ONLY (values untouched): {len(drift_mom_ids)} option_momentum_history rows, {len(phantom_ids | drift_pt_set)} paper_trades rows.")

print("\nSample phantom trades:")
for pt in phantom_trades[-5:]:
    print(f"  ID {pt[0]}: {pt[1]} | Entry: {pt[2]} | Current: {pt[3]} | PnL: {pt[6]} | Net: {pt[7]}")
