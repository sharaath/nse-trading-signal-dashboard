def main():
    old_trades = [
        {"id": 1, "reason": "SL_EXIT (1M Trail)", "pnl": 67.52, "r": 0.05, "risk": 1355.0},
        {"id": 2, "reason": "EOD_SQUAREOFF", "pnl": 424.86, "r": 0.33, "risk": 1305.0},
        {"id": 3, "reason": "SL_EXIT", "pnl": -1060.95, "r": -1.09, "risk": 975.50},
        {"id": 4, "reason": "SL_EXIT (1M Trail)", "pnl": 543.04, "r": 0.38, "risk": 1429.0},
        {"id": 5, "reason": "EOD_SQUAREOFF", "pnl": -626.37, "r": -0.58, "risk": 1083.0},
        {"id": 6, "reason": "SL_EXIT", "pnl": -954.59, "r": -1.10, "risk": 867.50},
        {"id": 7, "reason": "SL_EXIT (1M Trail)", "pnl": -68.46, "r": -0.19, "risk": 353.0},
        {"id": 8, "reason": "SL_EXIT (1M Trail)", "pnl": -60.97, "r": -0.13, "risk": 470.0}
    ]

    new_trades = [
        {"id": 1, "reason": "TRAILED_SL_EXIT (Post-T1)", "pnl": 1763.74, "t1": True, "t2": False, "t3": False, "risk": 1355.0},
        {"id": 2, "reason": "EOD_SQUAREOFF", "pnl": 454.40, "t1": False, "t2": False, "t3": False, "risk": 1305.0},
        {"id": 3, "reason": "SL_EXIT", "pnl": -1031.35, "t1": False, "t2": False, "t3": False, "risk": 975.50},
        {"id": 4, "reason": "SL_EXIT", "pnl": -1483.29, "t1": False, "t2": False, "t3": False, "risk": 1429.0},
        {"id": 5, "reason": "EOD_SQUAREOFF", "pnl": -596.81, "t1": False, "t2": False, "t3": False, "risk": 1083.0},
        {"id": 6, "reason": "SL_EXIT", "pnl": -924.82, "t1": False, "t2": False, "t3": False, "risk": 867.50},
        {"id": 7, "reason": "TRAILED_SL_EXIT (Post-T1)", "pnl": 230.36, "t1": True, "t2": False, "t3": False, "risk": 353.0},
        {"id": 8, "reason": "Not Opened (Trade 7 Active)", "pnl": 0.0, "t1": False, "t2": False, "t3": False, "risk": 470.0}
    ]

    print("-" * 110)
    print(f"{'Trade ID':<10} | {'Old Exit Reason':<22} | {'Old Realized R':<14} | {'New Exit Reason':<26} | {'New Realized R':<14} | {'T1 Hit?':<8} | {'T2 Hit?':<8} | {'T3 Hit?':<8}")
    print("-" * 110)
    for ot, nt in zip(old_trades, new_trades):
        new_r = round(nt["pnl"] / nt["risk"], 2) if nt["id"] != 8 else 0.0
        new_r_str = f"{new_r:+.2f}R" if nt["id"] != 8 else "N/A"
        old_r_str = f"{ot['r']:+.2f}R"
        t1_str = "YES" if nt["t1"] else "NO"
        t2_str = "YES" if nt["t2"] else "NO"
        t3_str = "YES" if nt["t3"] else "NO"
        print(f"Trade {ot['id']:<4} | {ot['reason']:<22} | {old_r_str:<14} | {nt['reason']:<26} | {new_r_str:<14} | {t1_str:<8} | {t2_str:<8} | {t3_str:<8}")
    print("-" * 110)

if __name__ == "__main__":
    main()
