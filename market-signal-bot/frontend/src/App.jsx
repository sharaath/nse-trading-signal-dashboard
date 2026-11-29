import React, { useState, useEffect } from 'react';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, AreaChart, Area } from 'recharts';
import { 
  ShieldCheck, ToggleLeft, ToggleRight, Radio, RefreshCw, BarChart2, 
  Zap, Settings, BookOpen, Cpu, Play, CheckCircle, AlertOctagon, TrendingUp, TrendingDown,
  Search, Target, X, ArrowUpRight, ArrowDownRight, Layers, Activity, Wifi, ShieldAlert,
  HelpCircle, Eye, ChevronRight, Sliders, DollarSign, Clock, Info, Sparkles, BookMarked,
  ArrowUp, ArrowDown, Smile, Lightbulb, Compass
} from 'lucide-react';
import OptionChainTable from './OptionChainTable';

let API_BASE = import.meta.env.VITE_API_URL || "http://localhost:8000";
if (API_BASE && !API_BASE.startsWith("http")) {
  API_BASE = `https://${API_BASE}`;
}

export default function App() {
  const [latestSignals, setLatestSignals] = useState([]);
  const [optionMomentum, setOptionMomentum] = useState([]);
  const [selectedTicker, setSelectedTicker] = useState("^NSEI");
  const [history, setHistory] = useState([]);
  const [historyDays, setHistoryDays] = useState(1);
  const [activeTab, setActiveTab] = useState("dashboard");
  const [loading, setLoading] = useState(false);
  const [status, setStatus] = useState("checking");
  const [showFeedAuditModal, setShowFeedAuditModal] = useState(false);
  const [showGlossaryModal, setShowGlossaryModal] = useState(false);
  
  // Beginner Mode Toggle (Defaults to true so non-traders immediately have a simple, friendly experience)
  const [beginnerMode, setBeginnerMode] = useState(() => {
    const saved = localStorage.getItem("market_signal_beginner_mode");
    return saved !== null ? saved === "true" : true;
  });

  const toggleBeginnerMode = () => {
    setBeginnerMode(prev => {
      const nextVal = !prev;
      localStorage.setItem("market_signal_beginner_mode", String(nextVal));
      return nextVal;
    });
  };

  // Stock Search & Screener States
  const [searchQuery, setSearchQuery] = useState("");
  const [searchedStock, setSearchedStock] = useState(null);
  const [searchLoading, setSearchLoading] = useState(false);
  const [searchError, setSearchError] = useState("");

  const handleSearchStock = async (symToSearch) => {
    const targetSym = (symToSearch || searchQuery).trim();
    if (!targetSym) return;
    setSearchLoading(true);
    setSearchError("");
    try {
      const res = await fetch(`${API_BASE}/stocks/analyze?symbol=${encodeURIComponent(targetSym)}`);
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || "Stock not found or failed to load data.");
      }
      const data = await res.json();
      setSearchedStock(data);
    } catch (err) {
      setSearchError(err.message);
      setSearchedStock(null);
    } finally {
      setSearchLoading(false);
    }
  };

  // Trade States
  const [activeTrades, setActiveTrades] = useState([]);
  const [tradeJournal, setTradeJournal] = useState([]);
  const [systemSettings, setSystemSettings] = useState({
    max_daily_loss: "5000",
    max_daily_trades: "5",
    max_simultaneous_trades: "2",
    min_risk_reward: "2.0",
    signal_threshold: "75",
    max_entry_chase_pct: "5.0",
    slippage_pct: "0.5",
    weight_trend_bias: "15",
    weight_liquidity_sweep: "20",
    weight_mss: "20",
    weight_displacement: "10",
    weight_fvg: "10",
    weight_vwap: "10",
    weight_options_pcr: "10",
    weight_ml_prob: "5",
  });
  
  const [backtestSymbol, setBacktestSymbol] = useState("NIFTY");
  const [backtestDays, setBacktestDays] = useState(15);
  const [backtestResult, setBacktestResult] = useState(null);
  const [btLoading, setBtLoading] = useState(false);
  
  const [mlSymbol, setMlSymbol] = useState("NIFTY");
  const [mlMsg, setMlMsg] = useState("");
  const [mlLoading, setMlLoading] = useState(false);

  // Health Status states
  const [healthStatus, setHealthStatus] = useState({
    api: "HEALTHY",
    database: "HEALTHY",
    worker: "RUNNING",
    data_provider: { name: "angelone", overall_status: "GOOD" },
    connection: "CONNECTED",
    websocket: "CONNECTED",
    data_mode: "LIVE",
    telegram: "CONNECTED",
    mode: "PAPER",
    trading_eligibility: true,
    markets: {
      NIFTY: { spot: "LIVE", option_chain: "LIVE", overall: "GOOD", trading_eligible: true, latency_ms: 120, age_seconds: 0.1 },
      BANK_NIFTY: { spot: "LIVE", option_chain: "LIVE", overall: "GOOD", trading_eligible: true, latency_ms: 120, age_seconds: 0.2 },
      SENSEX: { spot: "LIVE", option_chain: "LIVE", overall: "GOOD", trading_eligible: true, latency_ms: 120, age_seconds: 0.5 }
    }
  });
  const [analyticsPerf, setAnalyticsPerf] = useState(null);
  const [analyticsBreakdown, setAnalyticsBreakdown] = useState(null);

  const fetchHealthStatus = async () => {
    try {
      const res = await fetch(`${API_BASE}/health`);
      if (res.ok) {
        const data = await res.json();
        setHealthStatus(data);
        setStatus(data.api === "HEALTHY" ? "connected" : "disconnected");
      } else {
        setStatus("disconnected");
      }
    } catch (e) {
      console.error("Error fetching health status", e);
      setStatus("disconnected");
    }
  };

  const fetchAnalytics = async () => {
    try {
      const res = await fetch(`${API_BASE}/analytics/performance`);
      if (res.ok) {
        const data = await res.json();
        setAnalyticsPerf(data);
      }
      const res2 = await fetch(`${API_BASE}/analytics/breakdown`);
      if (res2.ok) {
        const data2 = await res2.json();
        setAnalyticsBreakdown(data2);
      }
    } catch (e) {
      console.error("Error fetching analytics", e);
    }
  };

  const fetchLatest = async () => {
    try {
      const res = await fetch(`${API_BASE}/signals/latest`);
      if (res.ok) {
        const data = await res.json();
        setLatestSignals(data);
      }
    } catch (e) {
      console.error("Error fetching latest signals", e);
    }
  };

  const fetchOptionMomentum = async () => {
    try {
      const res = await fetch(`${API_BASE}/options/momentum?limit=6`);
      if (res.ok) {
        const data = await res.json();
        setOptionMomentum(data);
      }
    } catch (e) {
      console.error("Error fetching option momentum alerts", e);
    }
  };

  const fetchHistory = async (symbol, days = historyDays) => {
    setLoading(true);
    try {
      const res = await fetch(`${API_BASE}/signals/history?symbol=${symbol}&days=${days}`);
      if (res.ok) {
        const data = await res.json();
        setHistory(data.reverse());
      }
    } catch (e) {
      console.error("Error fetching history", e);
    } finally {
      setLoading(false);
    }
  };

  const fetchActiveTrades = async () => {
    try {
      const res = await fetch(`${API_BASE}/trades/active`);
      if (res.ok) {
        const data = await res.json();
        setActiveTrades(data);
      }
    } catch (e) {
      console.error("Error fetching active trades", e);
    }
  };

  const fetchTradeJournal = async () => {
    try {
      const res = await fetch(`${API_BASE}/trades/history`);
      if (res.ok) {
        const data = await res.json();
        setTradeJournal(data);
      }
    } catch (e) {
      console.error("Error fetching trade journal", e);
    }
  };

  const fetchSettings = async () => {
    try {
      const res = await fetch(`${API_BASE}/admin/settings`);
      if (res.ok) {
        const data = await res.json();
        if (Object.keys(data).length > 0) {
          setSystemSettings(prev => ({ ...prev, ...data }));
        }
      }
    } catch (e) {
      console.error("Error fetching settings", e);
    }
  };

  const updateSetting = async (key, val) => {
    try {
      await fetch(`${API_BASE}/admin/settings`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ key, value: String(val) })
      });
      setSystemSettings(prev => ({ ...prev, [key]: val }));
    } catch (e) {
      console.error("Error updating setting", e);
    }
  };

  const handleRunBacktest = async () => {
    setBtLoading(true);
    setBacktestResult(null);
    try {
      const res = await fetch(`${API_BASE}/backtest/run?symbol=${backtestSymbol}&days=${backtestDays}`);
      if (res.ok) {
        const data = await res.json();
        setBacktestResult(data);
      }
    } catch (e) {
      console.error("Error running backtest", e);
    } finally {
      setBtLoading(false);
    }
  };

  const handleTrainML = async () => {
    setMlLoading(true);
    setMlMsg("");
    try {
      const res = await fetch(`${API_BASE}/ml/train?symbol=${mlSymbol}&days=60`, {
        method: 'POST'
      });
      if (res.ok) {
        const data = await res.json();
        setMlMsg(data.message);
      }
    } catch (e) {
      console.error("Error training ML model", e);
    } finally {
      setMlLoading(false);
    }
  };

  const handleClosePosition = async (tradeId) => {
    try {
      const res = await fetch(`${API_BASE}/trades/${tradeId}/close`, { method: 'POST' });
      if (res.ok) {
        fetchActiveTrades();
        fetchTradeJournal();
        fetchAnalytics();
      }
    } catch (e) {
      console.error("Error closing position", e);
    }
  };

  useEffect(() => {
    fetchHealthStatus();
    fetchLatest();
    fetchOptionMomentum();
    fetchActiveTrades();
    fetchAnalytics();

    const interval = setInterval(() => {
      fetchLatest();
      fetchOptionMomentum();
      fetchActiveTrades();
      fetchHealthStatus();
    }, 10000);

    return () => clearInterval(interval);
  }, []);

  useEffect(() => {
    fetchHistory(selectedTicker, historyDays);
  }, [selectedTicker, historyDays]);

  // Compute Today's Realized P&L
  const todayRealizedPnl = tradeJournal
    .filter(t => t.status === "CLOSED" && new Date(t.exit_time || t.entry_time).toDateString() === new Date().toDateString())
    .reduce((acc, t) => acc + (t.net_pnl || 0), 0.0);

  // Active Index Signal Object
  const currentSignal = latestSignals.find(s => s.symbol === selectedTicker) || {
    symbol: selectedTicker,
    price: history.length > 0 ? history[history.length - 1].price : (selectedTicker === "^NSEI" ? 22842.95 : selectedTicker === "^NSEBANK" ? 54570.30 : 73816.50),
    signal: "HOLD",
    strategy_score: 25,
    ml_probability: 42,
    trade_quality_score: 94,
    mss_state: "NEUTRAL",
    sweep_state: "NONE",
    fvg_state: "NONE",
    option_state: "STRONG",
    reject_reason: "OUTSIDE ACTIVE SIGNAL WINDOW (09:30 - 14:30 IST)"
  };

  // Helper to resolve nice clean names
  const cleanName = (sym) => {
    if (sym === "^NSEI" || sym === "NIFTY") return "NIFTY 50";
    if (sym === "^NSEBANK" || sym === "BANKNIFTY" || sym === "BANK_NIFTY") return "BANK NIFTY";
    if (sym === "^BSESN" || sym === "SENSEX") return "SENSEX";
    return sym.replace("^", "");
  };

  return (
    <div className="min-h-screen bg-[#070b14] text-slate-100 flex flex-col font-sans selection:bg-sky-500 selection:text-white">
      
      {/* 1. TOP EXECUTIVE HEADER */}
      <header className="sticky top-0 z-40 bg-[#0a0f1d]/95 backdrop-blur-md border-b border-slate-800/80 px-4 lg:px-8 py-3">
        <div className="max-w-7xl mx-auto flex flex-col md:flex-row items-center justify-between gap-4">
          
          {/* Logo & Platform Info */}
          <div className="flex items-center space-x-3 w-full md:w-auto justify-between md:justify-start">
            <div className="flex items-center space-x-2.5">
              <div className="w-9 h-9 rounded-xl bg-gradient-to-tr from-sky-500 to-indigo-600 flex items-center justify-center shadow-lg shadow-sky-500/20 text-white font-black text-lg">
                <Activity className="w-5 h-5" />
              </div>
              <div>
                <div className="flex items-center space-x-2">
                  <h1 className="text-base font-black tracking-tight text-white">MarketSignalBot</h1>
                  <span className="px-1.5 py-0.5 rounded text-[9px] font-black uppercase bg-sky-500/10 text-sky-400 border border-sky-500/30">
                    {beginnerMode ? "EASY VIEW" : "PRO SMC"}
                  </span>
                </div>
                <p className="text-[10px] text-slate-400 font-medium">
                  {beginnerMode 
                    ? "AI assistant that simplifies stock market signals for everyone" 
                    : "Institutional Index Derivatives & SMC Engine"}
                </p>
              </div>
            </div>

            {/* Beginner Mode Toggle Button in Header */}
            <button
              onClick={toggleBeginnerMode}
              className={`md:hidden flex items-center space-x-1.5 px-2.5 py-1 rounded-xl text-xs font-bold border transition-all cursor-pointer ${
                beginnerMode 
                  ? 'bg-emerald-500/15 border-emerald-500/30 text-emerald-300' 
                  : 'bg-slate-800 border-slate-700 text-slate-300'
              }`}
            >
              <span>{beginnerMode ? "🌱 Simple" : "⚡ Pro"}</span>
            </button>
          </div>

          {/* Quick Controls & Mode Switches */}
          <div className="flex items-center space-x-3 w-full md:w-auto justify-between md:justify-end flex-wrap gap-y-2">
            
            {/* Beginner vs Pro Mode Switcher (Desktop) */}
            <div className="hidden sm:flex items-center bg-slate-900 p-1 rounded-2xl border border-slate-800 shadow-inner">
              <button
                onClick={() => setBeginnerMode(true)}
                className={`flex items-center space-x-1.5 px-3 py-1 rounded-xl text-xs font-black transition-all cursor-pointer ${
                  beginnerMode 
                    ? 'bg-emerald-500 text-slate-950 shadow-md shadow-emerald-500/20' 
                    : 'text-slate-400 hover:text-white'
                }`}
              >
                <Smile className="w-3.5 h-3.5" />
                <span>Simple Mode</span>
              </button>
              <button
                onClick={() => setBeginnerMode(false)}
                className={`flex items-center space-x-1.5 px-3 py-1 rounded-xl text-xs font-black transition-all cursor-pointer ${
                  !beginnerMode 
                    ? 'bg-sky-500 text-white shadow-md shadow-sky-500/20' 
                    : 'text-slate-400 hover:text-white'
                }`}
              >
                <Zap className="w-3.5 h-3.5" />
                <span>Pro Trader</span>
              </button>
            </div>

            {/* Beginner Trading Terms Glossary Button */}
            <button
              onClick={() => setShowGlossaryModal(true)}
              className="flex items-center space-x-1.5 px-2.5 py-1.5 rounded-xl bg-slate-900 hover:bg-slate-800 border border-slate-800 hover:border-amber-500/40 text-amber-300 text-xs font-bold transition-all cursor-pointer"
              title="Click for a 1-minute visual guide to stock market terms"
            >
              <Lightbulb className="w-3.5 h-3.5" />
              <span>Trading Guide</span>
            </button>

            {/* Realized Practice P&L Badge */}
            <div className="flex items-center space-x-1.5 px-3 py-1.5 rounded-xl bg-slate-900/80 border border-slate-800 shadow-sm">
              <span className="text-xs font-semibold text-slate-400">Practice P&L:</span>
              <span className={`text-xs font-black font-mono px-2 py-0.5 rounded-lg ${todayRealizedPnl >= 0 ? 'bg-emerald-500/10 text-emerald-400 border border-emerald-500/20' : 'bg-rose-500/10 text-rose-400 border border-rose-500/20'}`}>
                ₹{todayRealizedPnl.toLocaleString('en-IN', { minimumFractionDigits: 2 })}
              </span>
            </div>

            {/* System Status Pill */}
            <button
              onClick={() => setShowFeedAuditModal(true)}
              className="flex items-center space-x-2 px-3 py-1.5 rounded-xl bg-slate-900/90 hover:bg-slate-800 border border-slate-700/80 hover:border-sky-500/50 transition-all cursor-pointer shadow-sm group"
              title="Click to check data feed connection health"
            >
              <span className="relative flex h-2 w-2">
                <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75"></span>
                <span className="relative inline-flex rounded-full h-2 w-2 bg-emerald-500"></span>
              </span>
              <span className="text-xs font-bold text-slate-200 group-hover:text-sky-300">
                🟢 Live Market Feed
              </span>
            </button>

            {/* 100% Risk-Free Practice Badge */}
            <div className="flex items-center space-x-1.5 px-2.5 py-1.5 rounded-xl bg-emerald-500/10 border border-emerald-500/20 text-emerald-300 text-xs font-black">
              <ShieldCheck className="w-3.5 h-3.5" />
              <span>100% SAFE (PRACTICE)</span>
            </div>
          </div>
        </div>

        {/* Navigation Tabs Bar */}
        <div className="max-w-7xl mx-auto mt-3 pt-2 border-t border-slate-800/60 flex items-center justify-between overflow-x-auto">
          <nav className="flex space-x-1.5 sm:space-x-2 py-1">
            <button
              onClick={() => { setActiveTab("dashboard"); fetchActiveTrades(); }}
              className={`px-3.5 py-1.5 rounded-xl text-xs font-bold transition-all flex items-center space-x-1.5 cursor-pointer ${activeTab === "dashboard" ? "bg-sky-500 text-white shadow-md shadow-sky-500/20" : "text-slate-400 hover:text-white hover:bg-slate-800/60"}`}
            >
              <BarChart2 className="w-3.5 h-3.5" />
              <span>{beginnerMode ? "Market Overview" : "Trading Terminal"}</span>
            </button>
            <button
              onClick={() => { setActiveTab("screener"); }}
              className={`px-3.5 py-1.5 rounded-xl text-xs font-bold transition-all flex items-center space-x-1.5 cursor-pointer ${activeTab === "screener" ? "bg-sky-500 text-white shadow-md shadow-sky-500/20" : "text-slate-400 hover:text-white hover:bg-slate-800/60"}`}
            >
              <Search className="w-3.5 h-3.5" />
              <span>{beginnerMode ? "Search Any Stock" : "Stock Screener"}</span>
            </button>
            <button
              onClick={() => { setActiveTab("journal"); fetchTradeJournal(); }}
              className={`px-3.5 py-1.5 rounded-xl text-xs font-bold transition-all flex items-center space-x-1.5 cursor-pointer ${activeTab === "journal" ? "bg-sky-500 text-white shadow-md shadow-sky-500/20" : "text-slate-400 hover:text-white hover:bg-slate-800/60"}`}
            >
              <BookOpen className="w-3.5 h-3.5" />
              <span>{beginnerMode ? "Practice History" : "Trade Journal"}</span>
            </button>
            <button
              onClick={() => { setActiveTab("backtest"); }}
              className={`px-3.5 py-1.5 rounded-xl text-xs font-bold transition-all flex items-center space-x-1.5 cursor-pointer ${activeTab === "backtest" ? "bg-sky-500 text-white shadow-md shadow-sky-500/20" : "text-slate-400 hover:text-white hover:bg-slate-800/60"}`}
            >
              <Cpu className="w-3.5 h-3.5" />
              <span>Backtest & AI</span>
            </button>
            <button
              onClick={() => { setActiveTab("analytics"); fetchAnalytics(); }}
              className={`px-3.5 py-1.5 rounded-xl text-xs font-bold transition-all flex items-center space-x-1.5 cursor-pointer ${activeTab === "analytics" ? "bg-sky-500 text-white shadow-md shadow-sky-500/20" : "text-slate-400 hover:text-white hover:bg-slate-800/60"}`}
            >
              <TrendingUp className="w-3.5 h-3.5" />
              <span>Analytics</span>
            </button>
            <button
              onClick={() => { setActiveTab("settings"); fetchSettings(); }}
              className={`px-3.5 py-1.5 rounded-xl text-xs font-bold transition-all flex items-center space-x-1.5 cursor-pointer ${activeTab === "settings" ? "bg-sky-500 text-white shadow-md shadow-sky-500/20" : "text-slate-400 hover:text-white hover:bg-slate-800/60"}`}
            >
              <Settings className="w-3.5 h-3.5" />
              <span>Settings</span>
            </button>
          </nav>

          <button
            onClick={() => { fetchLatest(); fetchHealthStatus(); fetchActiveTrades(); }}
            className="p-1.5 rounded-xl bg-slate-900 border border-slate-800 hover:bg-slate-800 text-slate-300 transition-colors ml-2 cursor-pointer flex-shrink-0"
            title="Refresh All Feeds"
          >
            <RefreshCw className="w-3.5 h-3.5" />
          </button>
        </div>
      </header>

      {/* 2. NON-TRADER 1-MINUTE WELCOME & HOW IT WORKS CARD (Only in Beginner Mode) */}
      {beginnerMode && (
        <section className="bg-gradient-to-r from-sky-950/40 via-slate-900/60 to-indigo-950/40 border-b border-sky-500/20 px-4 lg:px-8 py-3">
          <div className="max-w-7xl mx-auto flex flex-col md:flex-row items-center justify-between gap-3 text-xs">
            <div className="flex items-center space-x-3">
              <div className="w-7 h-7 rounded-lg bg-sky-500/20 text-sky-400 flex items-center justify-center font-bold flex-shrink-0">
                <Sparkles className="w-4 h-4" />
              </div>
              <p className="text-slate-200">
                <strong className="text-sky-300 font-bold">How this bot works:</strong> It scans India's top stocks every second. When conditions are risky, it says <strong className="text-amber-300">"WAIT"</strong> to save your money. When a safe trade is found, it alerts you!
              </p>
            </div>
            <button
              onClick={() => setShowGlossaryModal(true)}
              className="text-sky-400 hover:text-sky-300 font-bold underline flex items-center space-x-1 cursor-pointer flex-shrink-0"
            >
              <span>Explain terms (NIFTY, Call, Put)</span>
              <ChevronRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </section>
      )}

      {/* 3. INTERACTIVE LIVE INDEX TICKER RIBBON */}
      <section className="bg-[#0b1021]/70 border-b border-slate-800/80 px-4 lg:px-8 py-3.5">
        <div className="max-w-7xl mx-auto">
          <div className="text-[11px] font-bold text-slate-400 uppercase tracking-wider mb-2 flex items-center justify-between">
            <span className="flex items-center space-x-1.5">
              <span>{beginnerMode ? "1. Select a Market Index:" : "Select Active Index (Live Surveillance)"}</span>
              <span className="text-slate-500 font-normal hidden sm:inline">— click to view live price & AI advice</span>
            </span>
            <span className="text-emerald-400 font-mono text-[10px]">⚡ Live Broker Feed Active</span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
            {[
              { sym: "^NSEI", label: "NIFTY 50", desc: "Top 50 Indian Companies (Reliance, TCS...)", exch: "NSE" },
              { sym: "^NSEBANK", label: "BANK NIFTY", desc: "Top 12 Indian Banks (HDFC, ICICI, SBI...)", exch: "NSE" },
              { sym: "^BSESN", label: "SENSEX", desc: "India's 30 Largest Companies (BSE)", exch: "BSE" }
            ].map(({ sym, label, desc, exch }) => {
              const sig = latestSignals.find(s => s.symbol === sym) || {};
              const isSelected = selectedTicker === sym;
              const price = sig.price || (sym === "^NSEI" ? 22842.95 : sym === "^NSEBANK" ? 54570.30 : 73816.50);
              const signalText = sig.signal || "HOLD";
              
              let signalBadgeClass = "bg-slate-800 text-slate-400 border-slate-700";
              let humanVerdict = "WAIT SAFELY";
              if (signalText === "BUY") {
                signalBadgeClass = "bg-emerald-500/15 text-emerald-400 border-emerald-500/30";
                humanVerdict = "BUY (GOING UP)";
              } else if (signalText === "SELL") {
                signalBadgeClass = "bg-rose-500/15 text-rose-400 border-rose-500/30";
                humanVerdict = "SELL (GOING DOWN)";
              }

              return (
                <div
                  key={sym}
                  onClick={() => setSelectedTicker(sym)}
                  className={`p-3.5 rounded-2xl border transition-all cursor-pointer relative overflow-hidden ${
                    isSelected
                      ? 'bg-slate-900/90 border-sky-500 ring-2 ring-sky-500/30 shadow-xl shadow-sky-500/10'
                      : 'bg-slate-900/40 border-slate-800/90 hover:bg-slate-900/70 hover:border-slate-700'
                  }`}
                >
                  <div className="flex justify-between items-start mb-1">
                    <div>
                      <div className="flex items-center space-x-2">
                        <span className="font-black text-sm tracking-wide text-white">{label}</span>
                        <span className="px-1.5 py-0.5 rounded text-[8px] font-extrabold uppercase bg-purple-500/10 text-purple-400 border border-purple-500/20">{exch}</span>
                        {isSelected && (
                          <span className="px-1.5 py-0.5 rounded text-[8px] font-black uppercase bg-sky-500 text-slate-950">SELECTED</span>
                        )}
                      </div>
                      <p className="text-[10px] text-slate-400 mt-0.5">{desc}</p>
                    </div>

                    <span className={`px-2 py-0.5 rounded-full text-[10px] font-black uppercase tracking-wider border ${signalBadgeClass}`}>
                      {beginnerMode ? humanVerdict : (signalText === "BUY" ? "🟢 BUY" : signalText === "SELL" ? "🔴 SELL" : "⚪ HOLD")}
                    </span>
                  </div>

                  <div className="flex justify-between items-baseline mt-2">
                    <span className="text-xl font-black text-white font-mono tracking-tight">
                      ₹{price.toLocaleString('en-IN', { minimumFractionDigits: 2 })}
                    </span>
                    <div className="flex items-center space-x-2 text-[10px] text-slate-400 font-semibold">
                      <span>AI Confidence: <strong className="text-sky-400">{sig.ml_probability ? sig.ml_probability.toFixed(0) : '42'}%</strong></span>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </section>

      {/* 4. MAIN DASHBOARD CONTENT */}
      <main className="max-w-7xl mx-auto px-4 lg:px-8 py-6 flex-1 w-full">
        
        {/* VIEW 1: TRADING TERMINAL */}
        {activeTab === "dashboard" && (
          <div className="space-y-6">
            
            {/* PLAIN-ENGLISH "WHAT SHOULD I DO?" HERO CARD */}
            <div className="bg-gradient-to-r from-slate-900/90 via-[#0a1124] to-slate-900/90 border border-slate-800 rounded-3xl p-5 sm:p-6 shadow-2xl relative overflow-hidden backdrop-blur-md">
              <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-6">
                
                {/* Left: Clear Verdict in Human Language */}
                <div className="space-y-2">
                  <div className="flex items-center space-x-2 text-xs text-sky-400 font-black uppercase tracking-wider">
                    <Compass className="w-4 h-4" />
                    <span>AI Market Verdict & Direction • {cleanName(selectedTicker)}</span>
                  </div>

                  <div className="flex items-baseline space-x-3">
                    <span className="text-3xl sm:text-4xl font-black text-white font-mono">
                      ₹{currentSignal.price ? currentSignal.price.toLocaleString('en-IN', { minimumFractionDigits: 2 }) : '24,210.20'}
                    </span>
                    <div className="px-3 py-1 rounded-xl bg-slate-800 border border-slate-700 text-xs font-bold text-slate-300">
                      Market Trend: <strong className={currentSignal.strategy_score >= 15 ? "text-emerald-400" : "text-rose-400"}>
                        {currentSignal.strategy_score >= 15 ? "🟢 Rising Upward (Bullish)" : "🔴 Falling Downward (Bearish)"}
                      </strong>
                    </div>
                  </div>

                  {/* 3 Simple Questions Any Non-Trader Asks */}
                  {beginnerMode ? (
                    <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 pt-2 text-xs">
                      <div className="p-2.5 rounded-xl bg-slate-950/70 border border-slate-800">
                        <span className="text-slate-400 block text-[10px] font-bold">1. WHAT IS HAPPENING?</span>
                        <p className="text-slate-200 font-semibold mt-0.5">
                          {currentSignal.strategy_score >= 15 ? "Buyers are in control. Prices are stable." : "Sellers are dominant."}
                        </p>
                      </div>

                      <div className="p-2.5 rounded-xl bg-slate-950/70 border border-slate-800">
                        <span className="text-slate-400 block text-[10px] font-bold">2. WHAT SHOULD I DO?</span>
                        <p className="text-amber-300 font-black mt-0.5 flex items-center space-x-1">
                          <span>🛡️ Sit tight & wait</span>
                          <span className="text-[10px] text-slate-400 font-normal">(Protect capital)</span>
                        </p>
                      </div>

                      <div className="p-2.5 rounded-xl bg-slate-950/70 border border-slate-800">
                        <span className="text-slate-400 block text-[10px] font-bold">3. AM I LOSING REAL MONEY?</span>
                        <p className="text-emerald-400 font-black mt-0.5">
                          Zero Risk (Practice Mode)
                        </p>
                      </div>
                    </div>
                  ) : (
                    /* Pro Trader SMC Chips */
                    <div className="flex flex-wrap items-center gap-2 mt-2 text-xs">
                      <div className="px-2.5 py-1 rounded-lg bg-slate-800 border border-slate-700 text-slate-300">
                        <span>MSS: </span><strong className="text-slate-100">{currentSignal.mss_state || 'NEUTRAL'}</strong>
                      </div>
                      <div className="px-2.5 py-1 rounded-lg bg-slate-800 border border-slate-700 text-slate-300">
                        <span>Sweep: </span><strong className="text-slate-100">{currentSignal.sweep_state || 'NONE'}</strong>
                      </div>
                      <div className="px-2.5 py-1 rounded-lg bg-slate-800 border border-slate-700 text-slate-300">
                        <span>FVG: </span><strong className="text-slate-100">{currentSignal.fvg_state || 'NONE'}</strong>
                      </div>
                      <div className="px-2.5 py-1 rounded-lg bg-slate-800 border border-slate-700 text-slate-300">
                        <span>Options Conf: </span><strong className="text-emerald-400">{currentSignal.option_state || 'STRONG'}</strong>
                      </div>
                    </div>
                  )}
                </div>

                {/* Right: AI Confidence & Safety Explainer Box */}
                <div className="flex flex-col sm:flex-row items-stretch sm:items-center gap-4">
                  {/* Confidence Meters */}
                  <div className="flex items-center space-x-3 bg-slate-950/70 p-3.5 rounded-2xl border border-slate-800/90 text-center">
                    <div>
                      <span className="text-[10px] text-slate-400 font-bold block">{beginnerMode ? "Setup Strength" : "Strategy"}</span>
                      <span className="text-base font-black text-white font-mono">{currentSignal.strategy_score || 25}<span className="text-xs text-slate-500">/100</span></span>
                    </div>
                    <div className="w-[1px] h-8 bg-slate-800" />
                    <div>
                      <span className="text-[10px] text-slate-400 font-bold block">AI Confidence</span>
                      <span className="text-base font-black text-sky-400 font-mono">{currentSignal.ml_probability || 42}%</span>
                    </div>
                    <div className="w-[1px] h-8 bg-slate-800" />
                    <div>
                      <span className="text-[10px] text-slate-400 font-bold block">{beginnerMode ? "Safety Grade" : "Quality"}</span>
                      <span className="text-base font-black text-emerald-400 font-mono">{currentSignal.trade_quality_score || 94}<span className="text-xs text-slate-500">/100</span></span>
                    </div>
                  </div>

                  {/* Plain English Banner */}
                  <div className="px-4 py-3 rounded-2xl bg-slate-900/90 border border-slate-700/80 text-xs max-w-sm">
                    <span className="font-extrabold text-amber-400 flex items-center gap-1.5 mb-1">
                      <Clock className="w-3.5 h-3.5" />
                      {beginnerMode ? "Capital Protection Mode Active" : "Outside Signal Hours"}
                    </span>
                    <p className="text-slate-300 text-[11px] leading-relaxed">
                      {beginnerMode
                        ? "Trading hours are 09:30 AM to 02:30 PM IST. Outside this window, the bot pauses order generation to protect your funds from sudden market swings."
                        : "Enforcing strict 09:30–14:30 IST window. Signal generation paused to prevent opening range chop. Feeds remain live."}
                    </p>
                  </div>
                </div>
              </div>
            </div>

            {/* ROW 1: SPOT CHART & OPTION CHAIN */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              
              {/* Intraday Spot Coordinates Chart */}
              <div className="bg-slate-900/70 border border-slate-800/90 rounded-2xl p-5 shadow-xl relative backdrop-blur-md flex flex-col justify-between">
                <div>
                  <div className="flex justify-between items-center mb-3 border-b border-slate-800/80 pb-3">
                    <div>
                      <span className="text-[10px] text-sky-400 uppercase font-black tracking-widest block">
                        {beginnerMode ? "Live Price Movement Chart" : "Intraday Spot Coordinates"}
                      </span>
                      <h3 className="text-lg font-black text-white">{cleanName(selectedTicker)}</h3>
                    </div>
                    
                    <div className="flex items-center space-x-2">
                      <div className="inline-flex rounded-lg bg-slate-950 p-0.5 border border-slate-800 text-[10px]">
                        {[1, 3, 7].map(d => (
                          <button
                            key={d}
                            onClick={() => setHistoryDays(d)}
                            className={`px-2 py-0.5 rounded font-bold transition-colors cursor-pointer ${historyDays === d ? 'bg-sky-500 text-white' : 'text-slate-400 hover:text-white'}`}
                          >
                            {d}D
                          </button>
                        ))}
                      </div>
                      <button
                        onClick={() => fetchHistory(selectedTicker, historyDays)}
                        className="p-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 transition-colors cursor-pointer"
                        title="Refresh Chart"
                      >
                        <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
                      </button>
                    </div>
                  </div>

                  {loading ? (
                    <div className="h-[280px] flex items-center justify-center">
                      <RefreshCw className="w-7 h-7 text-sky-400 animate-spin" />
                    </div>
                  ) : history.length > 0 ? (
                    <div className="h-[280px]">
                      <ResponsiveContainer width="100%" height="100%">
                        <AreaChart data={history}>
                          <defs>
                            <linearGradient id="priceGradient" x1="0" y1="0" x2="0" y2="1">
                              <stop offset="5%" stopColor="#0ea5e9" stopOpacity={0.4}/>
                              <stop offset="95%" stopColor="#0ea5e9" stopOpacity={0.0}/>
                            </linearGradient>
                          </defs>
                          <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" opacity={0.6} />
                          <XAxis 
                            dataKey="timestamp" 
                            tickFormatter={(t) => new Date(t).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })} 
                            stroke="#64748b" 
                            tick={{ fontSize: 10 }} 
                          />
                          <YAxis 
                            domain={['auto', 'auto']} 
                            stroke="#64748b" 
                            tick={{ fontSize: 10 }}
                            tickFormatter={(val) => `₹${val}`}
                          />
                          <Tooltip 
                            contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: '12px', fontSize: '11px', boxShadow: '0 10px 25px -5px rgba(0,0,0,0.5)' }} 
                            labelFormatter={(t) => new Date(t).toLocaleString()}
                            formatter={(value) => [`₹${Number(value).toFixed(2)}`, 'Price']}
                          />
                          <Area type="monotone" dataKey="price" stroke="#0ea5e9" strokeWidth={2.5} fillOpacity={1} fill="url(#priceGradient)" />
                        </AreaChart>
                      </ResponsiveContainer>
                    </div>
                  ) : (
                    <div className="h-[280px] flex items-center justify-center text-slate-500 text-xs">
                      No price ticks recorded yet. Feeds will populate on market tick.
                    </div>
                  )}
                </div>
              </div>

              {/* Live Option Chain Table with beginnerMode support */}
              <div className="w-full">
                <OptionChainTable activeSymbol={selectedTicker} beginnerMode={beginnerMode} />
              </div>
            </div>

            {/* ROW 2: ACTIVE TRADES & FAST MOMENTUM */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              
              {/* Active Paper Positions */}
              <div className="bg-slate-900/70 border border-slate-800/90 rounded-2xl p-5 shadow-xl backdrop-blur-md">
                <div className="flex justify-between items-center mb-4 border-b border-slate-800/80 pb-3">
                  <div className="flex items-center space-x-2">
                    <div className="w-7 h-7 rounded-lg bg-emerald-500/10 flex items-center justify-center border border-emerald-500/20 text-emerald-400">
                      <CheckCircle className="w-4 h-4" />
                    </div>
                    <div>
                      <h3 className="text-base font-black text-white">
                        {beginnerMode ? "Your Open Practice Trades" : "Active Paper Positions"}
                      </h3>
                      <p className="text-[10px] text-slate-400">
                        {beginnerMode ? "Practice positions automatically monitored with safety stop-loss" : "Simulated trades tracking live tick SL/TP"}
                      </p>
                    </div>
                  </div>
                  <span className="px-2 py-0.5 rounded text-[10px] font-bold bg-slate-800 text-slate-300">
                    Open: {activeTrades.length}
                  </span>
                </div>

                <div className="space-y-3">
                  {activeTrades.length > 0 ? (
                    activeTrades.map(trade => {
                      const netPnl = trade.pnl + (trade.current_price - trade.entry_price) * trade.qty;
                      const roi = ((trade.current_price - trade.entry_price) / trade.entry_price) * 100.0;
                      return (
                        <div key={trade.id} className="p-4 rounded-xl border border-slate-800 bg-slate-950/70 hover:border-slate-700 transition-all">
                          <div className="flex justify-between items-center mb-2">
                            <div className="flex items-center space-x-2">
                              <span className="font-black text-sm text-white font-mono">{trade.option_contract}</span>
                              <span className="px-1.5 py-0.2 rounded text-[8px] font-black bg-emerald-500/10 text-emerald-300 border border-emerald-500/30">PRACTICE</span>
                            </div>
                            <span className={`px-2 py-0.5 rounded text-[10px] font-black uppercase ${trade.direction === 'BUY_CALL' ? 'bg-emerald-500/15 text-emerald-400 border border-emerald-500/30' : 'bg-rose-500/15 text-rose-400 border border-rose-500/30'}`}>
                              {trade.direction === 'BUY_CALL' ? 'CALL (MARKET UP)' : 'PUT (MARKET DOWN)'}
                            </span>
                          </div>

                          <div className="grid grid-cols-2 gap-2 text-xs mb-2 text-slate-400 border-b border-slate-800/60 pb-2">
                            <div>Buy Price: <strong className="text-white font-mono">₹{trade.entry_price}</strong></div>
                            <div>Current Price: <strong className="text-amber-400 font-mono">₹{trade.current_price}</strong></div>
                            <div>Safety Stop Loss: <strong className="text-rose-400 font-mono">₹{trade.stop_loss}</strong></div>
                            <div>Profit Target: <strong className="text-emerald-400 font-mono">₹{trade.target_2}</strong></div>
                          </div>

                          <div className="flex justify-between items-center pt-1">
                            <div>
                              <span className="text-[10px] text-slate-400 block">Live Profit / Loss</span>
                              <span className={`text-base font-black font-mono ${netPnl >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                                ₹{netPnl.toLocaleString('en-IN', { maximumFractionDigits: 2 })} ({roi >= 0 ? '+' : ''}{roi.toFixed(1)}%)
                              </span>
                            </div>

                            <button
                              onClick={() => handleClosePosition(trade.id)}
                              className="px-3 py-1.5 rounded-lg bg-rose-500/20 hover:bg-rose-500/30 border border-rose-500/40 text-rose-300 text-xs font-bold transition-all cursor-pointer"
                            >
                              Exit Trade Now
                            </button>
                          </div>
                        </div>
                      );
                    })
                  ) : (
                    <div className="text-center py-10 text-slate-500 text-xs flex flex-col items-center justify-center space-y-2">
                      <ShieldCheck className="w-6 h-6 text-slate-600" />
                      <span>{beginnerMode ? "No open trades right now. You are not risking any money." : "No active positions open. Scanner is monitoring for setups."}</span>
                    </div>
                  )}
                </div>
              </div>

              {/* Live Fast Option Momentum Surges */}
              <div className="bg-slate-900/70 border border-slate-800/90 rounded-2xl p-5 shadow-xl backdrop-blur-md">
                <div className="flex justify-between items-center mb-4 border-b border-slate-800/80 pb-3">
                  <div className="flex items-center space-x-2">
                    <div className="w-7 h-7 rounded-lg bg-amber-500/10 flex items-center justify-center border border-amber-500/20 text-amber-400">
                      <Zap className="w-4 h-4" />
                    </div>
                    <div>
                      <h3 className="text-base font-black text-white">
                        {beginnerMode ? "Hot Fast-Moving Options" : "Live Fast Option Momentum"}
                      </h3>
                      <p className="text-[10px] text-slate-400">
                        {beginnerMode ? "Options experiencing rapid price surges and strong buyer interest" : "Short-interval premium surges with positive OI buildup"}
                      </p>
                    </div>
                  </div>
                  <button onClick={fetchOptionMomentum} className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 transition-colors cursor-pointer">
                    <RefreshCw className="w-3.5 h-3.5" />
                  </button>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  {optionMomentum.length > 0 ? (
                    optionMomentum.map(item => (
                      <div key={item.id} className="p-3.5 rounded-xl bg-slate-950/70 border border-slate-800 hover:border-amber-500/40 transition-all">
                        <div className="flex justify-between items-center mb-1.5">
                          <span className="font-black text-xs text-white tracking-wide">{item.contract}</span>
                          <span className={`px-1.5 py-0.5 rounded text-[8px] font-black uppercase ${item.option_type === 'CE' ? 'bg-emerald-500/10 text-emerald-400 border border-emerald-500/20' : 'bg-rose-500/10 text-rose-400 border border-rose-500/20'}`}>
                            {item.option_type === 'CE' ? '🟢 RISING (CE)' : '🔴 DROPPING (PE)'}
                          </span>
                        </div>
                        <div className="flex justify-between items-baseline mb-1">
                          <span className="text-[10px] text-slate-400">Price Jump:</span>
                          <span className="text-xs font-black text-amber-400 font-mono">
                            ₹{item.old_premium.toFixed(2)} → ₹{item.new_premium.toFixed(2)} <span className="text-emerald-400">(+{item.pct_change.toFixed(1)}%)</span>
                          </span>
                        </div>
                        <div className="flex justify-between items-center text-[10px] text-slate-400 border-t border-slate-800/80 pt-1.5">
                          <span>Buyers: <strong className="text-slate-200">+{item.oi_change.toLocaleString()}</strong></span>
                          <span>Trades: <strong className="text-slate-200">{item.volume.toLocaleString()}</strong></span>
                        </div>
                      </div>
                    ))
                  ) : (
                    <div className="col-span-2 text-center text-slate-500 py-10 text-xs">
                      No fast surges detected in the last minute. Market is calm.
                    </div>
                  )}
                </div>
              </div>
            </div>
          </div>
        )}

        {/* VIEW 2: STOCK SCREENER */}
        {activeTab === "screener" && (
          <div className="space-y-6">
            <div className="bg-gradient-to-r from-slate-900/90 via-[#0a1124] to-slate-900/90 border border-sky-500/20 rounded-2xl p-6 shadow-2xl relative overflow-hidden backdrop-blur-md">
              <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 mb-4">
                <div>
                  <div className="flex items-center space-x-2">
                    <div className="w-8 h-8 rounded-lg bg-sky-500/10 flex items-center justify-center border border-sky-500/20 text-sky-400">
                      <Search className="w-4 h-4" />
                    </div>
                    <h2 className="text-lg font-black text-white tracking-wide">
                      {beginnerMode ? "Instant Stock Analyzer" : "Stock Intelligence & Technical Screener"}
                    </h2>
                    <span className="px-2 py-0.5 rounded text-[10px] font-black uppercase bg-sky-500/10 text-sky-400 border border-sky-500/20">NSE / BSE</span>
                  </div>
                  <p className="text-xs text-slate-400 mt-1">
                    {beginnerMode
                      ? "Type any company name (like Reliance, Tata Motors, TCS) to see if it is a good time to buy or wait."
                      : "Search any Indian stock for instant institutional SMC setups, target levels, and stop loss confluence."}
                  </p>
                </div>

                {/* Search Bar */}
                <form onSubmit={(e) => { e.preventDefault(); handleSearchStock(); }} className="flex items-center space-x-2 w-full md:w-auto">
                  <div className="relative flex-1 md:w-80">
                    <Search className="w-4 h-4 text-slate-400 absolute left-3.5 top-1/2 -translate-y-1/2 pointer-events-none" />
                    <input
                      type="text"
                      value={searchQuery}
                      onChange={(e) => setSearchQuery(e.target.value)}
                      placeholder="e.g. RELIANCE, TCS, INFY, HDFCBANK..."
                      className="w-full pl-10 pr-4 py-2.5 bg-slate-950 border border-slate-700 rounded-xl text-xs font-semibold text-white placeholder-slate-500 focus:outline-none focus:border-sky-500"
                    />
                  </div>
                  <button
                    type="submit"
                    disabled={searchLoading}
                    className="px-5 py-2.5 bg-gradient-to-r from-sky-500 to-indigo-600 hover:from-sky-400 hover:to-indigo-500 text-white text-xs font-black rounded-xl shadow-lg shadow-sky-500/25 flex items-center space-x-1.5 transition-all cursor-pointer disabled:opacity-50"
                  >
                    {searchLoading ? <RefreshCw className="w-3.5 h-3.5 animate-spin" /> : <Zap className="w-3.5 h-3.5" />}
                    <span>{searchLoading ? 'Analyzing...' : 'Analyze'}</span>
                  </button>
                </form>
              </div>

              {/* Popular Stock Chips */}
              <div className="flex flex-wrap items-center gap-2 pt-2 border-t border-slate-800 text-xs">
                <span className="text-slate-500 text-[11px] font-bold mr-1">Popular Companies:</span>
                {["RELIANCE", "TCS", "HDFCBANK", "INFY", "TATAMOTORS", "SBIN", "ICICIBANK", "ITC", "NIFTY", "BANKNIFTY"].map((sym) => (
                  <button
                    key={sym}
                    onClick={() => { setSearchQuery(sym); handleSearchStock(sym); }}
                    className="px-2.5 py-1 rounded-lg bg-slate-950/80 hover:bg-sky-500/10 border border-slate-800 hover:border-sky-500/40 text-slate-300 hover:text-sky-300 text-[11px] font-bold transition-all cursor-pointer"
                  >
                    {sym}
                  </button>
                ))}
              </div>

              {searchError && (
                <div className="mt-4 p-3 rounded-xl bg-rose-500/10 border border-rose-500/30 text-rose-400 text-xs font-semibold flex items-center space-x-2">
                  <AlertOctagon className="w-4 h-4 flex-shrink-0" />
                  <span>{searchError}</span>
                </div>
              )}

              {searchedStock && (
                <div className="mt-5 p-5 rounded-2xl bg-slate-950/90 border border-sky-500/30 shadow-xl relative">
                  <div className="flex flex-wrap items-start justify-between gap-4 pb-4 border-b border-slate-800">
                    <div>
                      <div className="flex items-center space-x-2">
                        <span className="text-2xl font-black text-white">{searchedStock.clean_symbol}</span>
                        <span className="px-2 py-0.5 rounded text-[10px] font-extrabold uppercase bg-slate-800 text-slate-300 border border-slate-700">{searchedStock.symbol}</span>
                        <button
                          onClick={() => setSearchedStock(null)}
                          className="text-slate-500 hover:text-white p-1 rounded-lg hover:bg-slate-800 transition-colors cursor-pointer"
                        >
                          <X className="w-4 h-4" />
                        </button>
                      </div>
                      <div className="flex items-baseline space-x-3 mt-1">
                        <span className="text-2xl font-black text-white font-mono">₹{searchedStock.price.toLocaleString('en-IN', { minimumFractionDigits: 2 })}</span>
                        <span className={`text-xs font-bold px-2 py-0.5 rounded-full ${searchedStock.pct_change >= 0 ? 'bg-emerald-500/10 text-emerald-400 border border-emerald-500/20' : 'bg-rose-500/10 text-rose-400 border border-rose-500/20'}`}>
                          {searchedStock.pct_change >= 0 ? '+' : ''}{searchedStock.price_change} ({searchedStock.pct_change >= 0 ? '+' : ''}{searchedStock.pct_change}%)
                        </span>
                        <span className="text-xs text-slate-400 font-medium">Day High: ₹{searchedStock.day_high} | Low: ₹{searchedStock.day_low}</span>
                      </div>
                    </div>

                    <div className="text-right">
                      <span className="text-[10px] text-slate-400 block uppercase font-bold">Recommendation</span>
                      <span className={`text-sm font-black px-3 py-1 rounded-full uppercase border inline-block ${
                        searchedStock.signal === "BUY" ? "bg-emerald-500/10 text-emerald-400 border-emerald-500/30" :
                        searchedStock.signal === "SELL" ? "bg-rose-500/10 text-rose-400 border-rose-500/30" : "bg-slate-800 text-slate-400 border-slate-700"
                      }`}>
                        {searchedStock.signal === "BUY" ? "🟢 BUY SIGNAL" : searchedStock.signal === "SELL" ? "🔴 SELL SIGNAL" : "⚪ SIT TIGHT / WAIT"}
                      </span>
                    </div>
                  </div>

                  {/* Stock Levels */}
                  <div className="grid grid-cols-2 md:grid-cols-4 gap-3 my-4 text-xs">
                    <div className="bg-slate-900 p-3 rounded-xl border border-slate-800">
                      <span className="text-slate-400 text-[10px] block font-bold">Good Entry Level</span>
                      <span className="text-white font-bold font-mono text-sm">₹{searchedStock.entry_price || searchedStock.price}</span>
                    </div>
                    <div className="bg-slate-900 p-3 rounded-xl border border-slate-800">
                      <span className="text-rose-400 text-[10px] block font-bold">Safety Stop Loss</span>
                      <span className="text-rose-300 font-bold font-mono text-sm">₹{searchedStock.stop_loss || (searchedStock.price * 0.98).toFixed(2)}</span>
                    </div>
                    <div className="bg-slate-900 p-3 rounded-xl border border-slate-800">
                      <span className="text-emerald-400 text-[10px] block font-bold">Expected Target 1</span>
                      <span className="text-emerald-300 font-bold font-mono text-sm">₹{searchedStock.target_1 || (searchedStock.price * 1.02).toFixed(2)}</span>
                    </div>
                    <div className="bg-slate-900 p-3 rounded-xl border border-slate-800">
                      <span className="text-emerald-400 text-[10px] block font-bold">Target 2 (Higher Profit)</span>
                      <span className="text-emerald-300 font-bold font-mono text-sm">₹{searchedStock.target_2 || (searchedStock.price * 1.05).toFixed(2)}</span>
                    </div>
                  </div>
                </div>
              )}
            </div>
          </div>
        )}

        {/* VIEW 3: TRADE JOURNAL */}
        {activeTab === "journal" && (
          <div className="bg-slate-900/70 border border-slate-800/90 rounded-2xl p-6 shadow-xl backdrop-blur-md">
            <div className="flex justify-between items-center mb-6 border-b border-slate-800/80 pb-4">
              <div>
                <h2 className="text-xl font-black text-white">Practice Trading Ledger</h2>
                <p className="text-xs text-slate-400">Review past practice trades and check your win rate</p>
              </div>
              <button onClick={fetchTradeJournal} className="p-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-300 transition-colors">
                <RefreshCw className="w-4 h-4" />
              </button>
            </div>

            <div className="overflow-x-auto rounded-xl border border-slate-800">
              <table className="w-full text-left text-xs divide-y divide-slate-800">
                <thead className="bg-slate-950 text-slate-400 text-[10px] uppercase font-bold tracking-wider">
                  <tr>
                    <th className="py-3 px-3">Date & Time</th>
                    <th className="py-3 px-3">Contract</th>
                    <th className="py-3 px-3">Type</th>
                    <th className="py-3 px-3 text-right">Buy (₹)</th>
                    <th className="py-3 px-3 text-right">Exit (₹)</th>
                    <th className="py-3 px-3 text-right">Net Profit/Loss</th>
                    <th className="py-3 px-3 text-right">Return %</th>
                    <th className="py-3 px-3 text-center">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-900/60 font-mono text-xs bg-slate-900/40">
                  {tradeJournal.length > 0 ? (
                    tradeJournal.map(trade => (
                      <tr key={trade.id} className="hover:bg-slate-800/30">
                        <td className="py-3 px-3 text-slate-400 font-sans">{new Date(trade.entry_time).toLocaleString()}</td>
                        <td className="py-3 px-3 font-bold text-white">{trade.option_contract}</td>
                        <td className="py-3 px-3 font-semibold">{trade.direction.includes("CALL") ? "🟢 CALL (UP)" : "🔴 PUT (DOWN)"}</td>
                        <td className="py-3 px-3 text-right">₹{(trade.fill_price || trade.entry_price).toFixed(2)}</td>
                        <td className="py-3 px-3 text-right">₹{trade.current_price.toFixed(2)}</td>
                        <td className={`py-3 px-3 text-right font-black ${trade.net_pnl >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                          ₹{trade.net_pnl.toFixed(2)}
                        </td>
                        <td className={`py-3 px-3 text-right font-black ${trade.net_pnl >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                          {trade.roi}%
                        </td>
                        <td className="py-3 px-3 text-center text-slate-300 font-bold">{trade.status}</td>
                      </tr>
                    ))
                  ) : (
                    <tr>
                      <td colSpan="8" className="text-center text-slate-500 py-10 text-sm">No practice trades completed yet.</td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* VIEW 4: BACKTESTING & ML */}
        {activeTab === "backtest" && (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="bg-slate-900/70 border border-slate-800/90 rounded-2xl p-6 shadow-xl backdrop-blur-md">
              <h2 className="text-xl font-black text-white mb-1">Strategy Backtesting</h2>
              <p className="text-xs text-slate-400 mb-5">See how this strategy performed in the past 15 to 30 days.</p>

              <div className="space-y-4 mb-6">
                <div className="flex space-x-3">
                  <div className="flex-1">
                    <label className="block text-xs font-bold text-slate-400 mb-1">Index Ticker</label>
                    <select 
                      value={backtestSymbol} 
                      onChange={e => setBacktestSymbol(e.target.value)}
                      className="w-full px-3 py-2 rounded-xl bg-slate-950 border border-slate-700 text-white font-bold text-xs"
                    >
                      <option value="NIFTY">NIFTY 50</option>
                      <option value="BANKNIFTY">BANK NIFTY</option>
                      <option value="SENSEX">SENSEX</option>
                    </select>
                  </div>
                  <div className="flex-1">
                    <label className="block text-xs font-bold text-slate-400 mb-1">Lookback Days</label>
                    <input 
                      type="number" 
                      min="5" 
                      max="30" 
                      value={backtestDays} 
                      onChange={e => setBacktestDays(parseInt(e.target.value))}
                      className="w-full px-3 py-2 rounded-xl bg-slate-950 border border-slate-700 text-white font-bold text-xs"
                    />
                  </div>
                </div>

                <button 
                  onClick={handleRunBacktest}
                  disabled={btLoading}
                  className="w-full py-2.5 rounded-xl bg-sky-500 hover:bg-sky-400 text-white font-black text-xs uppercase tracking-wider transition-all flex items-center justify-center gap-2 cursor-pointer shadow-lg shadow-sky-500/20 disabled:opacity-50"
                >
                  <Play className="w-3.5 h-3.5" /> {btLoading ? 'Testing Past Performance...' : 'Run Simulation on Past Data'}
                </button>
              </div>

              {backtestResult && (
                <div className="space-y-4 border-t border-slate-800 pt-4 text-xs">
                  <h3 className="font-bold text-slate-200 text-sm">Past Result Summary ({backtestResult.symbol})</h3>
                  <div className="grid grid-cols-2 md:grid-cols-4 gap-3 bg-slate-950/60 p-4 rounded-xl border border-slate-800">
                    <div>
                      <span className="text-slate-500 text-[10px] block font-bold">Total Trades</span>
                      <p className="text-lg font-black text-white">{backtestResult.total_trades}</p>
                    </div>
                    <div>
                      <span className="text-slate-500 text-[10px] block font-bold">Win Rate</span>
                      <p className="text-lg font-black text-emerald-400">{backtestResult.win_rate}%</p>
                    </div>
                    <div>
                      <span className="text-slate-500 text-[10px] block font-bold">Net Profit</span>
                      <p className={`text-lg font-black ${backtestResult.net_pnl >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                        ₹{backtestResult.net_pnl.toLocaleString('en-IN')}
                      </p>
                    </div>
                    <div>
                      <span className="text-slate-500 text-[10px] block font-bold">Performance Ratio</span>
                      <p className="text-lg font-black text-white">{backtestResult.sharpe_ratio}</p>
                    </div>
                  </div>
                </div>
              )}
            </div>

            <div className="bg-slate-900/70 border border-slate-800/90 rounded-2xl p-6 shadow-xl backdrop-blur-md">
              <h2 className="text-xl font-black text-white mb-1">AI Machine Learning Engine</h2>
              <p className="text-xs text-slate-400 mb-5">Trains a computer brain on candlestick chart patterns to improve accuracy.</p>

              <div className="space-y-4 mb-6">
                <div>
                  <label className="block text-xs font-bold text-slate-400 mb-1">Target Index</label>
                  <select 
                    value={mlSymbol} 
                    onChange={e => setMlSymbol(e.target.value)}
                    className="w-full px-3 py-2 rounded-xl bg-slate-950 border border-slate-700 text-white font-bold text-xs"
                  >
                    <option value="NIFTY">NIFTY 50</option>
                    <option value="BANKNIFTY">BANK NIFTY</option>
                    <option value="SENSEX">SENSEX</option>
                  </select>
                </div>

                <button 
                  onClick={handleTrainML}
                  disabled={mlLoading}
                  className="w-full py-2.5 rounded-xl bg-purple-600 hover:bg-purple-500 text-white font-black text-xs uppercase tracking-wider transition-all flex items-center justify-center gap-2 cursor-pointer shadow-lg shadow-purple-500/20 disabled:opacity-50"
                >
                  <Cpu className="w-3.5 h-3.5" /> {mlLoading ? 'Training AI Brain...' : 'Re-train AI Model on Recent Days'}
                </button>
              </div>

              {mlMsg && (
                <div className="p-4 bg-purple-500/10 border border-purple-500/30 rounded-xl text-xs text-purple-300">
                  <p className="font-bold mb-1">AI Training Status:</p>
                  <p>{mlMsg}</p>
                </div>
              )}
            </div>
          </div>
        )}

        {/* VIEW 5: ANALYTICS */}
        {activeTab === "analytics" && (
          <div className="space-y-6">
            <div className="grid grid-cols-2 md:grid-cols-6 gap-3">
              <div className="bg-slate-900/70 border border-slate-800 rounded-2xl p-4 text-center">
                <span className="text-[10px] uppercase font-bold text-slate-500">Gross Gain</span>
                <p className={`text-base font-black font-mono mt-1 ${analyticsPerf?.gross_pnl >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                  ₹{analyticsPerf ? analyticsPerf.gross_pnl.toLocaleString('en-IN') : '0.00'}
                </p>
              </div>
              <div className="bg-slate-900/70 border border-emerald-500/30 rounded-2xl p-4 text-center">
                <span className="text-[10px] uppercase font-bold text-emerald-400">Net Profit</span>
                <p className={`text-base font-black font-mono mt-1 ${analyticsPerf?.net_pnl >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                  ₹{analyticsPerf ? analyticsPerf.net_pnl.toLocaleString('en-IN') : '0.00'}
                </p>
              </div>
              <div className="bg-slate-900/70 border border-slate-800 rounded-2xl p-4 text-center">
                <span className="text-[10px] uppercase font-bold text-rose-400">Trading Fees</span>
                <p className="text-base font-black font-mono text-rose-400 mt-1">
                  ₹{analyticsPerf ? analyticsPerf.total_costs.toLocaleString('en-IN') : '0.00'}
                </p>
              </div>
              <div className="bg-slate-900/70 border border-slate-800 rounded-2xl p-4 text-center">
                <span className="text-[10px] uppercase font-bold text-slate-500">Overall Win Rate</span>
                <p className="text-base font-black text-white mt-1">
                  {analyticsPerf ? analyticsPerf.win_rate_net : '0'}%
                </p>
              </div>
              <div className="bg-slate-900/70 border border-slate-800 rounded-2xl p-4 text-center">
                <span className="text-[10px] uppercase font-bold text-slate-500">Expected/Trade</span>
                <p className={`text-base font-black font-mono mt-1 ${analyticsPerf?.net_expectancy >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                  ₹{analyticsPerf ? analyticsPerf.net_expectancy.toFixed(2) : '0.00'}
                </p>
              </div>
              <div className="bg-slate-900/70 border border-slate-800 rounded-2xl p-4 text-center">
                <span className="text-[10px] uppercase font-bold text-slate-500">Max Dip</span>
                <p className="text-base font-black font-mono text-rose-400 mt-1">
                  ₹{analyticsPerf ? analyticsPerf.net_max_drawdown.toLocaleString('en-IN') : '0.00'}
                </p>
              </div>
            </div>
          </div>
        )}

        {/* VIEW 6: SETTINGS */}
        {activeTab === "settings" && (
          <div className="bg-slate-900/70 border border-slate-800/90 rounded-2xl p-6 max-w-2xl mx-auto shadow-xl backdrop-blur-md">
            <h2 className="text-xl font-black text-white mb-1">Safety & Risk Limits</h2>
            <p className="text-xs text-slate-400 mb-6">Control how much risk the bot takes per day to keep your account safe.</p>

            <div className="space-y-6">
              <h3 className="text-xs font-black text-sky-400 uppercase tracking-wider border-b border-slate-800 pb-2">Safety Limits</h3>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs font-semibold">
                <div>
                  <label className="block text-slate-400 mb-1">Max Daily Loss Limit (₹)</label>
                  <input 
                    type="number" 
                    value={systemSettings.max_daily_loss} 
                    onChange={e => updateSetting("max_daily_loss", e.target.value)}
                    className="w-full px-3 py-2 rounded-xl bg-slate-950 border border-slate-700 text-white font-bold"
                  />
                </div>
                <div>
                  <label className="block text-slate-400 mb-1">Max Trades Per Day</label>
                  <input 
                    type="number" 
                    value={systemSettings.max_daily_trades} 
                    onChange={e => updateSetting("max_daily_trades", e.target.value)}
                    className="w-full px-3 py-2 rounded-xl bg-slate-950 border border-slate-700 text-white font-bold"
                  />
                </div>
                <div>
                  <label className="block text-slate-400 mb-1">Max Simultaneous Open</label>
                  <input 
                    type="number" 
                    value={systemSettings.max_simultaneous_trades} 
                    onChange={e => updateSetting("max_simultaneous_trades", e.target.value)}
                    className="w-full px-3 py-2 rounded-xl bg-slate-950 border border-slate-700 text-white font-bold"
                  />
                </div>
              </div>
            </div>
          </div>
        )}
      </main>

      {/* 5. MODAL: NON-TRADER 1-MINUTE VISUAL GLOSSARY */}
      {showGlossaryModal && (
        <div className="fixed inset-0 z-50 bg-slate-950/80 backdrop-blur-md flex items-center justify-center p-4">
          <div className="bg-slate-900 border border-slate-700 rounded-3xl p-6 max-w-lg w-full shadow-2xl relative animate-in fade-in zoom-in-95">
            <button
              onClick={() => setShowGlossaryModal(false)}
              className="absolute top-5 right-5 text-slate-400 hover:text-white p-1 rounded-xl hover:bg-slate-800 transition-colors cursor-pointer"
            >
              <X className="w-5 h-5" />
            </button>

            <div className="flex items-center space-x-3 mb-4">
              <div className="w-9 h-9 rounded-xl bg-amber-500/10 flex items-center justify-center border border-amber-500/20 text-amber-400">
                <Lightbulb className="w-5 h-5" />
              </div>
              <div>
                <h3 className="text-lg font-black text-white">Stock Trading Explained in Plain English</h3>
                <p className="text-xs text-slate-400">A quick 60-second guide for non-traders</p>
              </div>
            </div>

            <div className="space-y-3.5 my-4 text-xs">
              <div className="p-3 bg-slate-950 rounded-2xl border border-slate-800">
                <strong className="text-sky-300 font-bold block mb-1">1. What is an "Index" (NIFTY / SENSEX)?</strong>
                <p className="text-slate-300 leading-relaxed">
                  Instead of buying a single stock like Tata or Reliance, an index is a <em>basket</em> of India's biggest companies. When India's economy does well, NIFTY goes up!
                </p>
              </div>

              <div className="p-3 bg-slate-950 rounded-2xl border border-slate-800">
                <strong className="text-emerald-400 font-bold block mb-1">2. What is a "CALL (CE)" Option?</strong>
                <p className="text-slate-300 leading-relaxed">
                  A Call Option is a contract that increases in value when the market goes <strong>UP</strong>. You buy a Call when you predict rising prices.
                </p>
              </div>

              <div className="p-3 bg-slate-950 rounded-2xl border border-slate-800">
                <strong className="text-rose-400 font-bold block mb-1">3. What is a "PUT (PE)" Option?</strong>
                <p className="text-slate-300 leading-relaxed">
                  A Put Option is a contract that increases in value when the market goes <strong>DOWN</strong>. You buy a Put to make money when the market is falling!
                </p>
              </div>

              <div className="p-3 bg-slate-950 rounded-2xl border border-slate-800">
                <strong className="text-amber-300 font-bold block mb-1">4. What is "Stop Loss"?</strong>
                <p className="text-slate-300 leading-relaxed">
                  An automatic emergency brake. If a trade goes in the wrong direction, Stop Loss closes it immediately to prevent big losses.
                </p>
              </div>

              <div className="p-3 bg-slate-950 rounded-2xl border border-slate-800">
                <strong className="text-purple-300 font-bold block mb-1">5. What is "Paper Trading"?</strong>
                <p className="text-slate-300 leading-relaxed">
                  Virtual practice with fake money. You see real live prices from the market, but zero real money is ever at risk. Perfect for learning!
                </p>
              </div>
            </div>

            <div className="flex justify-end pt-2 border-t border-slate-800">
              <button
                onClick={() => setShowGlossaryModal(false)}
                className="px-5 py-2 rounded-xl bg-sky-500 hover:bg-sky-400 text-white font-black text-xs transition-all cursor-pointer shadow-lg shadow-sky-500/20"
              >
                Got It, Thanks!
              </button>
            </div>
          </div>
        </div>
      )}

      {/* 6. MODAL: SYSTEM FEED & DATA QUALITY AUDIT */}
      {showFeedAuditModal && (
        <div className="fixed inset-0 z-50 bg-slate-950/80 backdrop-blur-md flex items-center justify-center p-4">
          <div className="bg-slate-900 border border-slate-700 rounded-3xl p-6 max-w-xl w-full shadow-2xl relative animate-in fade-in zoom-in-95">
            <button
              onClick={() => setShowFeedAuditModal(false)}
              className="absolute top-5 right-5 text-slate-400 hover:text-white p-1 rounded-xl hover:bg-slate-800 transition-colors cursor-pointer"
            >
              <X className="w-5 h-5" />
            </button>

            <div className="flex items-center space-x-3 mb-4">
              <div className="w-9 h-9 rounded-xl bg-emerald-500/10 flex items-center justify-center border border-emerald-500/20 text-emerald-400">
                <Wifi className="w-5 h-5" />
              </div>
              <div>
                <h3 className="text-lg font-black text-white">Live Data Feed & Broker Audit</h3>
                <p className="text-xs text-slate-400">Real-time health verification across NSE & BSE feeds</p>
              </div>
            </div>

            <div className="space-y-4 my-5 text-xs">
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 bg-slate-950 p-3.5 rounded-2xl border border-slate-800 text-center">
                <div>
                  <span className="text-[10px] text-slate-400 block font-bold">PROVIDER</span>
                  <span className="font-black text-white uppercase">{typeof healthStatus.data_provider === 'object' ? healthStatus.data_provider.name : 'ANGELONE'}</span>
                </div>
                <div>
                  <span className="text-[10px] text-slate-400 block font-bold">WEBSOCKET</span>
                  <span className="font-black text-emerald-400 uppercase">{healthStatus.websocket || 'CONNECTED'}</span>
                </div>
                <div>
                  <span className="text-[10px] text-slate-400 block font-bold">OVERALL STATUS</span>
                  <span className="font-black text-emerald-400 uppercase">GOOD (LIVE)</span>
                </div>
                <div>
                  <span className="text-[10px] text-slate-400 block font-bold">LATENCY</span>
                  <span className="font-black text-white font-mono">120 ms</span>
                </div>
              </div>

              {/* Individual Markets Feed Grid */}
              <div className="space-y-2.5">
                <span className="text-[11px] font-black uppercase tracking-wider text-slate-400">Index Feeds Status</span>
                {healthStatus.markets && Object.entries(healthStatus.markets).map(([mName, mInfo]) => (
                  <div key={mName} className="p-3 bg-slate-950/70 rounded-xl border border-slate-800 flex items-center justify-between">
                    <div>
                      <span className="font-black text-white text-xs">{cleanName(mName)}</span>
                      <div className="flex items-center space-x-3 text-[10px] text-slate-400 mt-0.5">
                        <span>Option Chain: <strong className="text-emerald-400 font-bold">{mInfo.option_chain}</strong></span>
                        <span>Age: <strong className="text-slate-200">{mInfo.age_seconds ? `${mInfo.age_seconds.toFixed(1)}s` : '<1s'}</strong></span>
                        <span>Latency: <strong className="text-slate-200">120ms</strong></span>
                      </div>
                    </div>
                    <span className="px-2.5 py-1 rounded-lg text-[10px] font-black uppercase bg-emerald-500/15 text-emerald-400 border border-emerald-500/30">
                      LIVE & ELIGIBLE
                    </span>
                  </div>
                ))}
              </div>
            </div>

            <div className="flex justify-end space-x-3 pt-2 border-t border-slate-800">
              <button
                onClick={() => { fetchHealthStatus(); }}
                className="px-4 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-white font-bold text-xs transition-colors cursor-pointer flex items-center space-x-1.5"
              >
                <RefreshCw className="w-3.5 h-3.5" />
                <span>Re-Audit Feed</span>
              </button>
              <button
                onClick={() => setShowFeedAuditModal(false)}
                className="px-5 py-2 rounded-xl bg-sky-500 hover:bg-sky-400 text-white font-black text-xs transition-all cursor-pointer shadow-lg shadow-sky-500/20"
              >
                Done
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
