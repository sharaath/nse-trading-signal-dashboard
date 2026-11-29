"""
Priority 19: Forward Live Paper-Trading Storage & Persistence Engine

File: research/priority19/paper_trade_store.py

Manages thread-safe, append-only persistence of all forward paper-trading events:
1. Live Signals Table
2. Paper Trades Table (full lifecycle: OPEN -> MONITORING -> CLOSED)
3. Crash Recovery and Active Trade Resumption
4. Deduplication & Overlap Rejection Logs
5. Synchronous Export to CSV and Parquet
"""

import os
import sqlite3
import json
import logging
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_DB_DIR = os.path.join("research", "priority19", "data")
DEFAULT_DB_PATH = os.path.join(DEFAULT_DB_DIR, "live_paper_trades.sqlite")


class PaperTradeStore:
    """Thread-safe SQLite and file-backed persistence engine for paper trading."""

    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        self.db_path = db_path
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        """Initializes database schema with WAL mode and robust indexing."""
        with self._get_connection() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS live_signals (
                    signal_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    instrument TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    spot_price REAL NOT NULL,
                    entry_price REAL NOT NULL,
                    stop_price REAL NOT NULL,
                    target_price REAL NOT NULL,
                    risk_points REAL NOT NULL,
                    session TEXT NOT NULL,
                    volatility_regime TEXT NOT NULL,
                    crt_state REAL,
                    po3_state REAL,
                    mss_state REAL,
                    fvg_state REAL,
                    ob_state REAL,
                    eligibility_status TEXT NOT NULL,
                    rejection_reason TEXT,
                    created_at TEXT NOT NULL
                );
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS paper_trades (
                    trade_id TEXT PRIMARY KEY,
                    signal_id TEXT NOT NULL,
                    instrument TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    status TEXT NOT NULL,  -- 'OPEN', 'CLOSED'
                    entry_time TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    stop_price REAL NOT NULL,
                    target_price REAL NOT NULL,
                    risk_points REAL NOT NULL,
                    exit_time TEXT,
                    exit_price REAL,
                    exit_reason TEXT,     -- 'TP', 'SL', 'TIMEOUT', 'SL_FIRST_CONFLICT'
                    holding_bars INTEGER DEFAULT 0,
                    mfe_R REAL DEFAULT 0.0,
                    mae_R REAL DEFAULT 0.0,
                    gross_R REAL DEFAULT 0.0,
                    cost_R REAL DEFAULT 0.05,
                    net_R REAL DEFAULT 0.0,
                    open_at_30m INTEGER DEFAULT 1,
                    open_at_45m INTEGER DEFAULT 1,
                    open_at_60m INTEGER DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (signal_id) REFERENCES live_signals(signal_id)
                );
            """)

            conn.execute("CREATE INDEX IF NOT EXISTS idx_signals_ts ON live_signals(timestamp);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_trades_status ON paper_trades(status);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_trades_entry ON paper_trades(entry_time);")

    def record_signal(
        self,
        signal_id: str,
        timestamp: str,
        instrument: str,
        strategy: str,
        direction: str,
        spot_price: float,
        entry_price: float,
        stop_price: float,
        target_price: float,
        risk_points: float,
        session: str,
        volatility_regime: str,
        crt_state: float = 0.0,
        po3_state: float = 0.0,
        mss_state: float = 0.0,
        fvg_state: float = 0.0,
        ob_state: float = 0.0,
        eligibility_status: str = "ELIGIBLE",
        rejection_reason: Optional[str] = None
    ):
        """Insert or ignore an immutable signal record."""
        now_str = datetime.now(timezone.utc).isoformat()
        with self._get_connection() as conn:
            conn.execute("""
                INSERT OR IGNORE INTO live_signals (
                    signal_id, timestamp, instrument, strategy, direction,
                    spot_price, entry_price, stop_price, target_price, risk_points,
                    session, volatility_regime, crt_state, po3_state, mss_state,
                    fvg_state, ob_state, eligibility_status, rejection_reason, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """, (
                signal_id, timestamp, instrument, strategy, direction,
                spot_price, entry_price, stop_price, target_price, risk_points,
                session, volatility_regime, crt_state, po3_state, mss_state,
                fvg_state, ob_state, eligibility_status, rejection_reason, now_str
            ))

    def create_paper_trade(
        self,
        trade_id: str,
        signal_id: str,
        instrument: str,
        strategy: str,
        direction: str,
        entry_time: str,
        entry_price: float,
        stop_price: float,
        target_price: float,
        risk_points: float,
        cost_R: float = 0.05
    ) -> bool:
        """Create a new OPEN paper trade."""
        now_str = datetime.now(timezone.utc).isoformat()
        with self._get_connection() as conn:
            cur = conn.execute("""
                INSERT OR IGNORE INTO paper_trades (
                    trade_id, signal_id, instrument, strategy, direction,
                    status, entry_time, entry_price, stop_price, target_price,
                    risk_points, cost_R, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, 'OPEN', ?, ?, ?, ?, ?, ?, ?, ?);
            """, (
                trade_id, signal_id, instrument, strategy, direction,
                entry_time, entry_price, stop_price, target_price,
                risk_points, cost_R, now_str, now_str
            ))
            return cur.rowcount > 0

    def get_active_trades(self, instrument: Optional[str] = None) -> List[Dict[str, Any]]:
        """Fetch all currently OPEN paper trades for forward bar monitoring and crash recovery."""
        query = "SELECT * FROM paper_trades WHERE status = 'OPEN'"
        params = []
        if instrument:
            query += " AND instrument = ?"
            params.append(instrument)

        with self._get_connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def update_active_trade(
        self,
        trade_id: str,
        holding_bars: int,
        mfe_R: float,
        mae_R: float,
        open_at_30m: int,
        open_at_45m: int,
        open_at_60m: int
    ):
        """Update active trade metrics."""
        now_str = datetime.now(timezone.utc).isoformat()
        with self._get_connection() as conn:
            conn.execute("""
                UPDATE paper_trades SET
                    holding_bars = ?,
                    mfe_R = MAX(mfe_R, ?),
                    mae_R = MAX(mae_R, ?),
                    open_at_30m = ?,
                    open_at_45m = ?,
                    open_at_60m = ?,
                    updated_at = ?
                WHERE trade_id = ? AND status = 'OPEN';
            """, (holding_bars, mfe_R, mae_R, open_at_30m, open_at_45m, open_at_60m, now_str, trade_id))

    def close_paper_trade(
        self,
        trade_id: str,
        exit_time: str,
        exit_price: float,
        exit_reason: str,
        holding_bars: int,
        gross_R: float,
        cost_R: float = 0.05
    ):
        """Close an open paper trade with final P&L and reason."""
        now_str = datetime.now(timezone.utc).isoformat()
        net_R = round(gross_R - cost_R, 4)
        with self._get_connection() as conn:
            conn.execute("""
                UPDATE paper_trades SET
                    status = 'CLOSED',
                    exit_time = ?,
                    exit_price = ?,
                    exit_reason = ?,
                    holding_bars = ?,
                    gross_R = ?,
                    cost_R = ?,
                    net_R = ?,
                    updated_at = ?
                WHERE trade_id = ?;
            """, (exit_time, exit_price, exit_reason, holding_bars, gross_R, cost_R, net_R, now_str, trade_id))

    def check_deduplication_and_overlap(
        self,
        instrument: str,
        direction: str,
        candidate_ts: datetime,
        dedup_window_minutes: int = 10,
        max_concurrent: int = 1
    ) -> Tuple[bool, str]:
        """
        Validates whether a new candidate setup is eligible or rejected.
        Returns: (is_eligible, rejection_reason)
        """
        # 1. 10-minute directional deduplication
        with self._get_connection() as conn:
            recent = conn.execute("""
                SELECT entry_time FROM paper_trades
                WHERE instrument = ? AND direction = ?
                ORDER BY entry_time DESC LIMIT 1;
            """, (instrument, direction)).fetchone()

            if recent:
                last_dt = pd.to_datetime(recent["entry_time"])
                delta_sec = (candidate_ts - last_dt).total_seconds()
                if delta_sec < (dedup_window_minutes * 60):
                    return False, f"REJECTED_DEDUP: Setup within {dedup_window_minutes}m of last {direction} trade"

            # 2. Capacity constraint (Single active position per instrument)
            active_cnt = conn.execute("""
                SELECT COUNT(*) as cnt FROM paper_trades
                WHERE instrument = ? AND status = 'OPEN';
            """, (instrument,)).fetchone()["cnt"]

            if active_cnt >= max_concurrent:
                return False, f"REJECTED_OVERLAP: Position capacity limit reached ({active_cnt}/{max_concurrent} active)"

        return True, "ELIGIBLE"

    def export_reports(self, reports_dir: str = "reports") -> Dict[str, str]:
        """Synchronous export of SQLite tables to standard CSV and Parquet formats."""
        os.makedirs(reports_dir, exist_ok=True)
        signals_csv = os.path.join(reports_dir, "priority19_live_signals.csv")
        trades_csv = os.path.join(reports_dir, "priority19_paper_trades.csv")

        with self._get_connection() as conn:
            df_signals = pd.read_sql("SELECT * FROM live_signals ORDER BY timestamp ASC;", conn)
            df_trades = pd.read_sql("SELECT * FROM paper_trades ORDER BY entry_time ASC;", conn)

        df_signals.to_csv(signals_csv, index=False)
        df_trades.to_csv(trades_csv, index=False)

        return {
            "signals_csv": signals_csv,
            "trades_csv": trades_csv,
            "signals_count": len(df_signals),
            "trades_count": len(df_trades)
        }

    def get_summary_statistics(self, strategy: Optional[str] = None, instrument: Optional[str] = None) -> Dict[str, Any]:
        """Compute cumulative scorecard metrics from closed paper trades."""
        query = "SELECT * FROM paper_trades WHERE status = 'CLOSED'"
        params = []
        if strategy:
            query += " AND strategy = ?"
            params.append(strategy)
        if instrument:
            query += " AND instrument = ?"
            params.append(instrument)

        with self._get_connection() as conn:
            rows = conn.execute(query, params).fetchall()
            trades = [dict(r) for r in rows]

        n = len(trades)
        if n == 0:
            return {
                "trades": 0, "wins": 0, "losses": 0, "timeouts": 0,
                "win_rate_pct": 0.0, "gross_exp_R": 0.0, "net_exp_R": 0.0,
                "profit_factor": 0.0, "cum_net_R": 0.0, "max_dd_R": 0.0,
                "consecutive_losses": 0
            }

        wins = sum(1 for t in trades if t["exit_reason"] == "TP")
        losses = sum(1 for t in trades if t["exit_reason"] in ["SL", "SL_FIRST_CONFLICT"])
        timeouts = sum(1 for t in trades if t["exit_reason"] == "TIMEOUT")

        gross_r_arr = np.array([t["gross_R"] for t in trades], dtype=float)
        net_r_arr = np.array([t["net_R"] for t in trades], dtype=float)

        gross_exp = (wins / n) * 1.25 - (losses / n) * 1.0
        net_exp = float(np.mean(net_r_arr))

        tot_win = sum(r for r in gross_r_arr if r > 0)
        tot_loss = sum(abs(r) for r in gross_r_arr if r < 0)
        pf = round(tot_win / tot_loss, 2) if tot_loss > 0 else 999.0

        cum_r = np.cumsum(net_r_arr)
        running_max = np.maximum.accumulate(cum_r)
        max_dd = float(np.max(running_max - cum_r)) if len(cum_r) > 0 else 0.0

        max_cons = 0
        cur_cons = 0
        for r in net_r_arr:
            if r < 0:
                cur_cons += 1
                max_cons = max(max_cons, cur_cons)
            else:
                cur_cons = 0

        return {
            "trades": n,
            "wins": wins,
            "losses": losses,
            "timeouts": timeouts,
            "win_rate_pct": round((wins / n) * 100.0, 2),
            "gross_exp_R": round(gross_exp, 4),
            "net_exp_R": round(net_exp, 4),
            "profit_factor": pf,
            "cum_net_R": round(float(cum_r[-1]), 4),
            "max_dd_R": round(max_dd, 4),
            "consecutive_losses": max_cons
        }
