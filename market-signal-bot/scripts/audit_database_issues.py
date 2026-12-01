import sqlite3
import os
import sys
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from db.models import init_db

init_db()

db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "marketsignalbot.db")
conn = sqlite3.connect(db_path)
c = conn.cursor()

apply_flags = "--apply-flags" in sys.argv


def _merge_flag(existing: str, new_flag: str) -> str:
    parts = [p.strip() for p in str(existing or "").split("|") if p.strip()]
    if new_flag not in parts:
        parts.append(new_flag)
    return "|".join(parts)


def _is_off_hours_ist(ts_str: str) -> bool:
    if not ts_str:
        return False
    try:
        s = str(ts_str).strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        dt_ist = dt.astimezone(IST)
        if dt_ist.weekday() >= 5:
            return True
        mins = dt_ist.hour * 60 + dt_ist.minute
        return mins < (9 * 60 + 15) or mins > (15 * 60 + 30)
    except Exception:
        return False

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
    # 1. Existing 12H clock drift & phantom limit fills
    for mid in drift_mom_ids:
        c.execute("SELECT audit_flag FROM option_momentum_history WHERE id = ?", (mid,))
        cur = c.fetchone()
        merged = _merge_flag(cur[0] if cur else None, "CLOCK_DRIFT_12H")
        c.execute("UPDATE option_momentum_history SET audit_flag = ? WHERE id = ?", (merged, mid))

    phantom_ids = {pt[0] for pt in phantom_trades}
    drift_pt_set = set(drift_pt_ids)
    for pid in phantom_ids | drift_pt_set:
        c.execute("SELECT audit_flag FROM paper_trades WHERE id = ?", (pid,))
        cur = c.fetchone()
        val = cur[0] if cur else None
        if pid in drift_pt_set:
            val = _merge_flag(val, "CLOCK_DRIFT_12H")
        if pid in phantom_ids:
            val = _merge_flag(val, "PHANTOM_LIMIT_FILL")
        c.execute("UPDATE paper_trades SET audit_flag = ? WHERE id = ?", (val, pid))

    # 2. Tag SIMULATED_DATA rows (paper_trades & option_momentum_history)
    c.execute("SELECT id, audit_flag FROM paper_trades WHERE data_source = 'simulated'")
    sim_pt_rows = c.fetchall()
    for pid, existing_flag in sim_pt_rows:
        c.execute("UPDATE paper_trades SET audit_flag = ? WHERE id = ?", (_merge_flag(existing_flag, "SIMULATED_DATA"), pid))

    c.execute("SELECT id, audit_flag FROM option_momentum_history WHERE data_source = 'simulated'")
    sim_omh_rows = c.fetchall()
    for mid, existing_flag in sim_omh_rows:
        c.execute("UPDATE option_momentum_history SET audit_flag = ? WHERE id = ?", (_merge_flag(existing_flag, "SIMULATED_DATA"), mid))

    # 3. Tag OFF_HOURS_TEST rows (data_source='live' outside 09:15-15:30 IST Mon-Fri)
    c.execute("SELECT id, entry_time, audit_flag FROM paper_trades WHERE data_source = 'live'")
    off_pt_count = 0
    for pid, entry_t, existing_flag in c.fetchall():
        if _is_off_hours_ist(entry_t):
            c.execute("UPDATE paper_trades SET audit_flag = ? WHERE id = ?", (_merge_flag(existing_flag, "OFF_HOURS_TEST"), pid))
            off_pt_count += 1

    c.execute("SELECT id, timestamp, audit_flag FROM option_momentum_history WHERE data_source = 'live'")
    off_omh_count = 0
    for mid, ts_val, existing_flag in c.fetchall():
        if _is_off_hours_ist(ts_val):
            c.execute("UPDATE option_momentum_history SET audit_flag = ? WHERE id = ?", (_merge_flag(existing_flag, "OFF_HOURS_TEST"), mid))
            off_omh_count += 1

    # 4. Tag BAD_TICK_EXIT rows (closed trades exited on near-zero prices <= 0.05)
    c.execute("SELECT id, audit_flag FROM paper_trades WHERE status = 'CLOSED' AND current_price IS NOT NULL AND current_price <= 0.05")
    bad_tick_rows = c.fetchall()
    for pid, existing_flag in bad_tick_rows:
        c.execute("UPDATE paper_trades SET audit_flag = ? WHERE id = ?", (_merge_flag(existing_flag, "BAD_TICK_EXIT"), pid))

    conn.commit()
    print(
        f"\nFlagged audit_flag column ONLY (values untouched): "
        f"{len(sim_pt_rows)} SIMULATED_DATA trades, {off_pt_count} OFF_HOURS_TEST live trades, "
        f"{len(bad_tick_rows)} BAD_TICK_EXIT trades."
    )

print("\nSample phantom trades:")
for pt in phantom_trades[-5:]:
    print(f"  ID {pt[0]}: {pt[1]} | Entry: {pt[2]} | Current: {pt[3]} | PnL: {pt[6]} | Net: {pt[7]}")
