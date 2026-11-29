import sqlite3
import os
from datetime import datetime, timezone, timedelta

db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "marketsignalbot.db")
conn = sqlite3.connect(db_path)
c = conn.cursor()

c.execute("SELECT id, symbol, strike, option_type, contract, old_premium, new_premium, pct_change, oi_change, volume, spot_price, timestamp FROM option_momentum_history ORDER BY id ASC")
rows = c.fetchall()

print(f"Total historical rows in option_momentum_history: {len(rows)}")

# Filter last 30 days if timestamp exists
now = datetime.now(timezone.utc)
cutoff = now - timedelta(days=30)
valid_rows = []
for r in rows:
    # r[11] is timestamp
    try:
        ts_str = r[11]
        if "T" in ts_str:
            ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
        else:
            ts = datetime.fromisoformat(ts_str).replace(tzinfo=timezone.utc)
        if ts >= cutoff:
            valid_rows.append(r)
    except Exception:
        valid_rows.append(r)

print(f"Rows within last 30 days: {len(valid_rows)}")

# Let's count matching rows under each rule:
# Rule 1: detect_momentum rule
# pct_change >= 8.0 and oi_change > 0 and volume >= 1000
rule_1_count = 0
# Rule 1 variant (min_pct_change = 5.0):
rule_1_5pct_count = 0

# Rule 2: scan_active_setups momentum part:
# pct_change >= 4.0 and (oi_change > 0 or volume >= 2000 or oi >= 20000)
rule_2_count = 0

# Rule 2b: scan_active_setups demand base (OI_BUILDUP) part:
# -3.0 <= pct_change <= 3.0 and (volume >= 5000 or oi >= 50000)
rule_2_oibuild_count = 0

# Rule 3: option_trades.py rule (historical 6.0%):
# pct_change >= 6.0 and (oi_change > 0 or volume >= 1000)
rule_3_count = 0

# Proposed Unified is_option_spike candidate rules:
# Candidate A: pct_change >= 4.0 and volume >= 1000 and (oi_change > 0 or volume >= 5000)
cand_a_count = 0

# Candidate B: pct_change >= 5.0 and volume >= 1000 and oi_change >= 0
cand_b_count = 0

# Candidate C: pct_change >= 6.0 and volume >= 1000
cand_c_count = 0

for r in valid_rows:
    pct_chg = float(r[7] or 0.0)
    oi_chg = int(r[8] or 0)
    vol = int(r[9] or 0)
    # in option_momentum_history, oi is not stored as a separate column, but oi_change and volume are.
    
    # Rule 1 (detect_momentum @ 8.0%)
    if pct_chg >= 8.0 and oi_chg > 0 and vol >= 1000:
        rule_1_count += 1

    # Rule 1 (detect_momentum @ 5.0%)
    if pct_chg >= 5.0 and oi_chg > 0 and vol >= 1000:
        rule_1_5pct_count += 1

    # Rule 2 (scan_active_setups momentum)
    if pct_chg >= 4.0 and (oi_chg > 0 or vol >= 2000):
        rule_2_count += 1

    # Rule 2b (OI Buildup / Demand base)
    if -3.0 <= pct_chg <= 3.0 and vol >= 5000:
        rule_2_oibuild_count += 1

    # Rule 3 (option_trades original 6.0%)
    if pct_chg >= 6.0 and (oi_chg > 0 or vol >= 1000):
        rule_3_count += 1

    # Candidate A
    if pct_chg >= 4.0 and vol >= 1000 and (oi_chg > 0 or vol >= 5000):
        cand_a_count += 1

    # Candidate B
    if pct_chg >= 5.0 and vol >= 1000 and oi_chg >= 0:
        cand_b_count += 1

    # Candidate C
    if pct_chg >= 6.0 and vol >= 1000:
        cand_c_count += 1

print("\n=== RULE EVALUATION ON STORED DATA ===")
print(f"Rule 1 (detect_momentum default: pct >= 8%, oi_chg > 0, vol >= 1000): {rule_1_count} alerts")
print(f"Rule 1 variant (detect_momentum @ 5%: pct >= 5%, oi_chg > 0, vol >= 1000): {rule_1_5pct_count} alerts")
print(f"Rule 2 (scan_active_setups: pct >= 4%, oi_chg > 0 or vol >= 2000): {rule_2_count} alerts")
print(f"Rule 2b SEPARATE (OI_BUILDUP: -3% <= pct <= +3%, vol >= 5000): {rule_2_oibuild_count} setups")
print(f"Rule 3 (option_trades: pct >= 6%, oi_chg > 0 or vol >= 1000): {rule_3_count} alerts")
print(f"\n--- Proposed Candidates for Unified is_option_spike ---")
print(f"Candidate A (pct >= 4%, vol >= 1000, and (oi_chg > 0 or vol >= 5000)): {cand_a_count} alerts")
print(f"Candidate B (pct >= 5%, vol >= 1000, oi_chg >= 0): {cand_b_count} alerts")
print(f"Candidate C (pct >= 6%, vol >= 1000): {cand_c_count} alerts")
