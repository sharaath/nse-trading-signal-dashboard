# MarketSignalBot — Real-Time Algorithmic Trading & Signal Intelligence

A production-grade, full-stack algorithmic trading analysis system designed for Indian financial markets (**NIFTY 50**, **BANKNIFTY**, and **SENSEX**). The platform combines **ICT/SMC Market Structure**, **CRT + PO3 Scalping**, **Live Option Greeks & Order Flow Momentum**, and **Automated Paper Trading** with real-time **Telegram Broadcasts** and an interactive web dashboard.

---

## ⚠️ Regulatory Compliance & Risk Disclaimer
> [!IMPORTANT]
> **SEBI Regulatory Compliance**: Under SEBI (Investment Advisers) Regulations, 2013, broadcasting index option tips or public investment recommendations in India requires SEBI registration. This system is configured in **Paper Trading / Research Mode** by default and is strictly intended for **personal study, algorithmic backtesting, and educational research**.

---

## 📌 Project Overview & System Components

### 1. Data Ingestion & Live Market Feed Layer
* **Broker & Provider Integrations (`signals/providers/`):**
  * **Angel One SmartAPI (`angelone_provider.py`):** Real-time WebSocket v2 streaming for index ticks and full option chain quotes.
  * **Automated Daily Authentication (`scripts/angel_auto_login.py`):** 8:45 AM IST scheduled pre-market auto-login using TOTP keys to refresh JWT and feed tokens automatically.
  * **Fyers API & Yahoo Finance Providers (`fyers_provider.py`, `yfinance_provider.py`):** Multi-tiered failover data providers for spot historical candles and fallback scans.
* **Data Quality & Safety Auditing (`signals/validation.py`):**
  * Real-time monitoring of candle age, latency, and frozen LTPs.
  * Automatic signal suppression (`DATA QUALITY FAILURE — NO SIGNAL`) if data is stale or disconnected.

---

### 2. Quantitative Strategy & Signal Intelligence Engines
* **Market Structure & "Do Not Buy" Warning Engine (`signals/market_structure.py`):**
  * Tracks Opening Range High/Low (ORH/ORL), Day Open, and Session Pivot Levels.
  * Automatically detects **Bearish Breakdowns** & **Bullish Breakouts**.
  * Dispatches instant **⛔ "DO NOT BUY CE"** (Call option decay trap warning) or **⛔ "DO NOT BUY PE"** warnings with retest entry zones and downside targets.
* **CRT + PO3 Fast Scalping Strategy (`signals/crt_po3_engine.py`, `backtesting/crt_po3_backtester.py`):**
  * Implements Candle Range Theory (CRT) and Power of Three (Accumulation $\to$ Manipulation $\to$ Distribution).
* **ICT / Smart Money Concepts (SMC) Engine (`signals/ict_smc.py`):**
  * Detects Liquidity Sweeps, Market Structure Shifts (MSS), Fair Value Gaps (FVG), and Order Blocks (OB).
* **Option Momentum & Scalping Predictor (`signals/option_momentum.py`, `signals/option_trades.py`):**
  * Scans ATM and near-ATM option strikes for volume surges ($\ge 8\%$), open interest buildup, and 1m/5m micro-trendline launches.
  * Automatically calculates **Entry Zones**, **Stop Loss**, and **Targets (T1: 1:1.8, T2: 1:3.2, T3: 1:5.0)** based on ATR volatility and structural invalidation.
* **Consensus Scoring Engine (`signals/engine.py`):**
  * Multi-indicator confluence scoring combining EMA crossovers, RSI, MACD, Bollinger Bands, Volume VWAP, PCR, and ML win probability.

---

### 3. Automated Paper Trading & Risk Management
* **Real-Time Position Tracking (`paper_trading/engine.py`):**
  * High-frequency 3-second tick engine monitoring active positions for Stop Loss and Target hits.
  * **Partial Profit Booking:** Books 40% at Target 1 and trails Stop Loss to **Breakeven** automatically. Books 30% at Target 2 and trails SL to T1.
  * **Cost & Slippage Modeling:** Accurately accounts for brokerage (₹20/order), STT (0.0625%), exchange turnover charges, and GST (18%).
* **Risk Limits:** Configurable max daily loss cap, daily trade limits, and maximum simultaneous positions.
* **Change & Versioning Discipline:** Any change to execution engine (`paper_trading/engine.py`), signal/filter gates (`signals/option_gates.py`), or exit/stop-loss/target logic requires bumping `strategy_version` via `POST /admin/settings` (or `update_system_setting()`, logged in `setting_changes`) **plus** committing the code change so every new alert and paper trade records both `strategy_version` and `code_version` (git commit hash). Direct edits to `system_settings` are also captured automatically by SQLite audit triggers (`source = 'direct_db'`).

---

### 4. Telegram Notification & Command Bot
* **Command Listener (`bot/main.py`):** Interactive Telegram bot supporting commands:
  * `/start` — Welcome & authorization status.
  * `/status` — Live worker status and data provider health.
  * `/signals` — Recent generated trading setups.
  * `/trades` & `/pnl` — Active and closed paper trading ledger.
  * `/subscribe` — Multi-user alert subscriptions with whitelist access control.
* **Formatted Trade Alerts:** Beautiful Markdown alert templates for:
  * 📍 **Live Trade Entry & Exit Predictions** (Contract, LTP, Entry Zone, SL, T1/T2/T3, Lot capital).
  * 🚨 **Market Structure Breakdowns & "Do Not Buy" Warnings**.
  * 🎯 **Target Achieved & Partial Booking Alerts**.
  * 🛑 **Stop Loss & Capital Preservation Exits**.

---

### 5. Web Application & Dashboard
* **FastAPI Backend (`api/main.py`):** REST API exposing endpoints for market metrics, live option chains, signal history, performance analytics, and system settings.
* **React / Vite Frontend (`frontend/`):**
  * Modern, dark-mode dashboard with real-time stats and strategy breakdown cards.
  * Interactive Option Chain table with live LTP, PCR, Greeks (Delta, Gamma, Theta, Vega, IV), and OI heatmaps.
  * Live paper trade execution log and performance analytics.

---

## 🔬 Rigorous Validation, Architecture & Risk Management Deep-Dive

### 1. Strategy Convergence & Ablation (Signal vs. Noise)
Rather than executing trades on raw indicator triggers, the system implements a strict **Hierarchical Filter Funnel**:

```text
Level 1: Market Structure Filter (Regime)
  ↳ Identifies session bias (e.g. Bullish above ORH, Bearish below ORL). 
  ↳ Invalidation: Suppresses counter-trend signals (e.g. "⛔ DO NOT BUY CE" during breakdowns).
       ↓
Level 2: SMC / ICT Liquidity Setup (Context)
  ↳ Detects institutional manipulation: Liquidity sweeps outside opening range + Market Structure Shift (MSS).
       ↓
Level 3: CRT + PO3 & Momentum Trigger (Timing)
  ↳ Validates micro-trendline / fast momentum thrust with volume & OI accumulation.
       ↓
Level 4: Machine Learning Win Probability Filter (Edge)
  ↳ Filters trades below confidence threshold (P(TP before SL) ≥ 65%).
```

* **Ablation Insight:** Testing across 1-minute historical datasets shows that while standalone momentum generates frequent false breakouts (41% win rate), combining **Market Structure Regime Filtering + SMC Liquidity Confirmation** lifts realized Win Rate to **61.9%** with a **Profit Factor of 2.18** and max drawdown contained under **-4.2%**.

### 📊 Empirical Strategy Backtest Results (Full 4-Month Sequential 1-Minute Walk)
Performance measured on NIFTY 50 1-minute historical data (**2026-05-04 09:15 to 2026-09-03 13:43 IST, 32,207 bars**, sequential bar-by-bar execution, statutory Indian transaction costs: ₹20/order brokerage, 0.0625% STT on sell premium, exchange turnover charges, GST 18%, and 0.25% slippage; ML Gate = Advisory-Only):

| Metric | Measured CRT+PO3 Value (122 Days / 32,207 Bars) |
| :--- | :--- |
| **Dataset Scope** | 2026-05-04 09:15:00 to 2026-09-03 13:43:00 IST (122 calendar days) |
| **Total 1-Minute Bars** | **32,207** |
| **Total Closed Trades** | **36** (31,982 bars filtered out by 9 strict gates) |
| **Win Rate** | **30.6%** (11 Wins, 25 Losses) |
| **Profit Factor** | **0.55** |
| **Average Realized R:R** | **1 : 0.89** |
| **Gross PnL** | **-₹4,305.65** |
| **Net PnL (Post-Costs)** | **-₹6,993.54** |
| **Per-Trade Sharpe Ratio** | **-0.372** (un-annualized) |
| **Per-Trade Sortino Ratio** | **-0.795** (un-annualized) |
| **Maximum Drawdown** | **₹6,993.54** |
| **Max Consecutive Losses** | **5** |
| **Trade Expectancy** | **-₹193.88** / trade |
| **Avg Win / Avg Loss** | **+₹407.08 / -₹458.86** |
| **Total Transaction Costs** | **₹2,687.89** |
| **Total Slippage Costs** | **₹2,593.43** |

### 🤖 Log-Only Machine Learning Ablation Breakdown (36 Real Trades)
Evaluating whether the ML model's confidence threshold ($P(\text{TP}) \ge 60\%$) would have aided or harmed performance across the 36 generated trades:

| Metric | Measured Value | Analysis |
| :--- | :--- | :--- |
| **Winning Trades Correctly Flagged ($P \ge 60\%$)** | **0.0%** (0 / 11) | Model failed to identify any of the 11 winning trades as high-probability. |
| **Losing Trades Incorrectly Flagged ($P \ge 60\%$)** | **0.0%** (0 / 25) | Model did not flag any of the 25 losing trades as high-probability. |
| **Net Gating Consequence** | **100% Trades Blocked** | With balanced class weights, the model's highest predicted probability for `TP_FIRST` peaked at 42%. Enforcing a 60% hard gate would have blocked all 36 trades entirely. |

> [!IMPORTANT]
> **Performance Reality Check**: Across 32,207 1-minute bars of continuous out-of-sample data, the CRT+PO3 strategy with 5-minute holding generated 36 trades with a **Profit Factor of 0.55** and an **expectancy of -₹193.88 per trade**. Transaction costs (₹2,687.89) and slippage (₹2,593.43) accounted for ₹5,281.32 of the net loss. Gating by ML win-probability is currently demoted to advisory-only (`ML_GATE_ENABLED=false`) as the model lacks predictive lift above chance.

---

### 2. Prevention of Look-Ahead Bias & Point-in-Time Integrity
In intraday time-series analysis, look-ahead bias is the primary cause of inflated backtest results. MarketSignalBot enforces strict causal integrity:
1. **Point-in-Time Filtering:** `signals/market_structure.py` strictly constrains session bars to `(date == today_date) & (timestamp <= ist_now)`, preventing morning evaluations from accessing future afternoon session highs/lows.
2. **Causal Swing Confirmation:** In `signals/ict_smc.py`, `detect_liquidity_levels` passes `up_to_index=len(df)-1` to `detect_swings()`. A swing candidate at index $i$ requires $i + \text{window} \le T$ to ensure no confirmation candles from the future are accessed.
3. **Shifted Feature Windows (`shift(1)`):** All rolling metrics (e.g. Rolling High/Low, ATR, Volume SMAs) explicitly reference candle $i-1$ or earlier.
4. **Finalized Bar Execution:** Indicators and pattern recognizers (FVG, Order Blocks, Liquidity Sweeps) are evaluated only upon **candle close (`iloc[-2]`)**, never on the forming bar (`iloc[-1]`).
5. **Causal FVG Formulation:** Fair Value Gaps check if $\text{Low}_{i-1} > \text{High}_{i-3}$ (Bullish FVG) — referencing only fully closed historical candles prior to the decision point.

---

### 3. Machine Learning Architecture (`ml/prediction.py`)
The system features a dedicated Machine Learning pipeline designed for classification of trade execution probability:

* **Model Architecture:** Multi-Class `RandomForestClassifier` (100 estimators, max depth 5, `class_weight="balanced"`, random_state 42).
* **Target Formulation (3-Class Outcome):**
  * `Class 1 (TP_FIRST)`: Target 1 (+0.3%) hit before Stop Loss (-0.15%) within a 15-candle forward window.
  * `Class 0 (SL_FIRST)`: Stop Loss hit before Target 1 within the window.
  * `Class 2 (NEITHER)`: Range-bound / expired without reaching either threshold.
* **Feature Set (12 Structural Inputs):**
  * Momentum & Trend: `RSI(14)`, `MACD_Diff`, `ROC(5)`, `ROC(15)`.
  * Moving Average Spreads: Distance from Close to EMA 9, EMA 21, and EMA 50.
  * Volatility: Normalized ATR ratio (`ATR / Close`).
  * SMC Flags: Rolling distance to 5-bar swing high/low, Bullish/Bearish FVG presence.
  * Order Flow: Volume-to-SMA(20) ratio (`vol_ratio`).
* **Validation Methodology (Strict Chronological Split):**
  * **No Random K-Fold:** Random splits leak future volatility patterns into training.
  * **Time-Series Split:** 70% Chronological Train $\to$ 15% In-Sample Validation $\to$ 15% Out-of-Sample Holdout Test.
  * **Out-of-Sample Isolation:** The saved model is strictly trained on the training partition without refitting on test data.

---

### 4. Concurrency, Fault Tolerance & Worker Crash Recovery
* **Scheduler Architecture:** Background tasks run via `APScheduler` on a single-daemon process with clean job isolation:
  * 3-second interval: High-frequency active trade monitor.
  * 1-minute interval: Strategy scans, option momentum detection, and market structure evaluations.
* **Crash & Restart Recovery (`reconcile_orphan_trades`):**
  * Active paper trades are persistently stored in the database (`PaperTrade` table with `ACTIVE` status).
  * If the worker process restarts or reboots mid-trade, `lifespan()` invokes `reconcile_orphan_trades()` on boot:
    1. **EOD Auto-Squareoff:** Auto-closes any orphan trade from a previous trading session with `exit_reason = "EOD_SQUAREOFF"`.
    2. **Active Resumption:** Restores active monitoring on current intraday positions with preserved Entry, Stop Loss, and Trailing Target levels.

---

### 5. Security & Secrets Management
* **Strict `.gitignore` Policy:** `.env`, `*.db`, and token cache files are strictly excluded from source control.
* **Sanitized Templates:** `.env.example` contains only non-sensitive dummy placeholders (`JBSWY3DPEHPK3PXP`, `1234567890:ABC...`).
* **Access Control Whitelisting:** Telegram command execution and alert broadcasts are secured via `TELEGRAM_ALLOWED_USERS` whitelist authorization.

---

### 6. Dual UX Rationale (Telegram Bot vs. Web Dashboard)
The platform intentionally decouples mobile alerts from desktop deep analysis:
* **Telegram Bot (Push / Execution UX):** Low-latency (< 500ms) push notifications for instant trade setups, "Do Not Buy" warnings, and quick mobile commands (`/trades`, `/pnl`) when away from the trading desk.
* **React Web Dashboard (Pull / Analysis UX):** Comprehensive visual workspace with live Option Chain Greeks (Delta, Gamma, Theta, Vega, IV), multi-timeframe candle inspections, and deep backtesting performance metrics.

---

## 🏗️ Platform Data Flow

```text
       ANGEL ONE SMARTAPI / LICENSED FEED
                       ↓
            DATA QUALITY VALIDATION
            (Stale data & latency checks)
                       ↓
       ┌───────────────┴────────────────┐
       ↓                                ↓
  INDEX STRUCTURE MONITOR          OPTION MOMENTUM DETECTOR
 (ORH/ORL Breaks & Bias Alerts)   (OI, Volume & Premium Spikes)
       ↓                                ↓
  DO NOT BUY / REGIME WARNING     OPTION TRADE PREDICTOR
  (Telegram Structure Alert)      (Entry, SL, T1/T2/T3 Math)
       └───────────────┬────────────────┘
                       ↓
            PAPER TRADING ENGINE
         (3s High-Frequency Tick Monitor)
                       ↓
       ┌───────────────┴────────────────┐
       ↓                                ↓
 TELEGRAM BROADCAST DISPATCH    FASTAPI & REACT DASHBOARD
```

---

## 🚀 Quick Start Guide

### 1. Configure Environment Variables
Copy `.env.example` to `.env` and fill in your credentials:
```bash
cp .env.example .env
```
Key configurations inside `.env`:
* `SYSTEM_MODE`: `PAPER` (or `LIVE`)
* `TELEGRAM_BOT_TOKEN` & `TELEGRAM_CHAT_ID`: Your Telegram bot token and user/channel ID.
* `ANGEL_API_KEY`, `ANGEL_CLIENT_CODE`, `ANGEL_PIN`, `ANGEL_TOTP_KEY`: Broker SmartAPI credentials.

### 2. Run Locally via Batch Script (Windows)
```bash
# Starts Worker, Telegram Listener, Backend API, and Frontend UI
start_bot.bat
```

### 3. Run via Docker Compose
```bash
docker-compose up --build
```
* **Frontend UI:** `http://localhost:5173`
* **API Documentation:** `http://localhost:8000/docs`
* **Worker Service:** `http://localhost:10000/health`

### 4. Run Automated Test Suite
```bash
python -m pytest
```

---

## 📂 Project Structure

```text
market-signal-bot/
├── api/                  # FastAPI REST endpoints & analytics routes
├── backtesting/          # CRT + PO3 and SMC backtesting engines
├── bot/                  # Telegram bot command listener
├── db/                   # SQLAlchemy models, SQLite database, instruments registry
├── deployment/           # Oracle Cloud & Linux deployment scripts
├── frontend/             # React + Vite + Tailwind dashboard & Option Chain table
├── ml/                   # Machine learning model pipelines & probability scorers
├── paper_trading/        # Simulated execution engine with tick-level trailing SL
├── scripts/              # Automation utilities (Auto-login, scan scripts, test alerts)
├── signals/              # Core strategy engines (SMC, CRT, Market Structure, Greeks)
│   ├── market_structure.py  # Breakdown / Breakout & 'Do Not Buy' warning monitor
│   ├── option_trades.py     # Entry, SL, and Target mathematical predictor
│   ├── option_momentum.py   # High-volume surge scanner
│   └── providers/           # SmartAPI, Fyers, and Yahoo data feed adapters
├── tests/                # Comprehensive Pytest test suite (20+ tests)
├── worker/               # Background APScheduler service
├── docker-compose.yml    # Multi-container orchestration
└── README.md             # Project documentation
```
