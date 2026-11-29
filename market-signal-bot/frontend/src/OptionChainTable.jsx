import React, { useState, useEffect } from 'react';
import { RefreshCw, Calculator, X, AlertTriangle, TrendingUp, TrendingDown, Layers, HelpCircle, ArrowUp, ArrowDown, DollarSign, CheckCircle2, Shield } from 'lucide-react';

let API_BASE = import.meta.env.VITE_API_URL || "http://localhost:8000";
if (API_BASE && !API_BASE.startsWith("http")) {
  API_BASE = `https://${API_BASE}`;
}

export default function OptionChainTable({ activeSymbol = "NIFTY", beginnerMode = true }) {
  // Normalize symbol to NIFTY, BANKNIFTY, SENSEX
  const resolveSym = (sym) => {
    if (!sym) return "NIFTY";
    if (sym.includes("BANK")) return "BANKNIFTY";
    if (sym.includes("BSESN") || sym.includes("SENSEX")) return "SENSEX";
    return "NIFTY";
  };

  const [symbol, setSymbol] = useState(resolveSym(activeSymbol));
  const [expiry, setExpiry] = useState('Current Expiry');
  const [chainData, setChainData] = useState(null);
  const [loading, setLoading] = useState(true);

  // Sync when parent changes active index
  useEffect(() => {
    const nextSym = resolveSym(activeSymbol);
    if (nextSym !== symbol) {
      setSymbol(nextSym);
    }
  }, [activeSymbol]);

  // Profit Calculator Modal state
  const [selectedContract, setSelectedContract] = useState(null);
  const [entryPremium, setEntryPremium] = useState('');
  const [targetPremium, setTargetPremium] = useState('');
  const [lots, setLots] = useState(1);
  const [investmentPreset, setInvestmentPreset] = useState(5000);
  const [calcResult, setCalcResult] = useState(null);
  const [calcLoading, setCalcLoading] = useState(false);
  const [lotMap, setLotMap] = useState({});

  useEffect(() => {
    fetch(`${API_BASE}/instruments`)
      .then(res => res.json())
      .then(data => {
        const map = {};
        if (data && data.indices) {
          data.indices.forEach(idx => {
            if (idx.lot_size) {
              map[idx.clean_symbol] = idx.lot_size;
              map[idx.symbol] = idx.lot_size;
            }
          });
        }
        setLotMap(map);
      })
      .catch(() => {});
  }, []);

  const fetchChain = async () => {
    setLoading(true);
    try {
      const res = await fetch(`${API_BASE}/options/chain?symbol=${symbol}`);
      if (res.ok) {
        const data = await res.json();
        setChainData(data);
      }
    } catch (err) {
      console.error('Error fetching option chain:', err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchChain();
    const interval = setInterval(fetchChain, 20000);
    return () => clearInterval(interval);
  }, [symbol]);

  const openCalculator = (strike, optType, ltp) => {
    const defaultTarget = ltp > 0 ? (ltp * 1.20).toFixed(2) : '100';
    setSelectedContract({ strike, optType, ltp });
    setEntryPremium(ltp > 0 ? ltp.toFixed(2) : '100');
    setTargetPremium(defaultTarget);
    setLots(1);
    setCalcResult(null);
  };

  const handleCalculateProfit = async () => {
    if (!selectedContract) return;
    setCalcLoading(true);
    try {
      const res = await fetch(`${API_BASE}/options/profit`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          symbol: symbol,
          strike: selectedContract.strike,
          option_type: selectedContract.optType,
          entry_premium: parseFloat(entryPremium) || 0,
          target_premium: parseFloat(targetPremium) || 0,
          quantity_lots: parseInt(lots) || 1,
        }),
      });
      if (res.ok) {
        const data = await res.json();
        setCalcResult(data);
      }
    } catch (err) {
      console.error('Error calculating profit:', err);
    } finally {
      setCalcLoading(false);
    }
  };

  const isSimulated = chainData?.data_source === 'simulated';
  const exchangeLabel = symbol === "SENSEX" ? "LIVE BSE (BFO)" : "LIVE NSE (NFO)";

  let totalCeOi = 0;
  let totalPeOi = 0;
  if (chainData?.chain) {
    chainData.chain.forEach(r => {
      totalCeOi += r.ce_oi || 0;
      totalPeOi += r.pe_oi || 0;
    });
  }
  const pcr = totalCeOi > 0 ? (totalPeOi / totalCeOi).toFixed(2) : "1.00";

  return (
    <div className="bg-slate-900/70 border border-slate-800/90 rounded-2xl p-5 sm:p-6 shadow-xl relative overflow-hidden backdrop-blur-md">
      {/* Top Header Bar */}
      <div className="flex flex-col lg:flex-row justify-between items-start lg:items-center gap-4 mb-4 border-b border-slate-800/80 pb-4">
        <div>
          <div className="flex items-center space-x-2.5 flex-wrap gap-y-1">
            <div className="w-8 h-8 rounded-lg bg-sky-500/10 flex items-center justify-center border border-sky-500/20 text-sky-400">
              <Layers className="w-4 h-4" />
            </div>
            <h2 className="text-base sm:text-lg font-black text-white tracking-wide">
              {beginnerMode ? "Options Market (Up vs Down Contracts)" : "Live Option Chain Matrix"}
            </h2>
            {isSimulated ? (
              <span className="px-2 py-0.5 rounded text-[10px] font-black bg-amber-500/20 text-amber-300 border border-amber-500/40 flex items-center gap-1">
                <AlertTriangle className="w-3 h-3" /> SIMULATED
              </span>
            ) : (
              <span className="px-2 py-0.5 rounded text-[10px] font-black bg-emerald-500/15 text-emerald-400 border border-emerald-500/30 flex items-center gap-1">
                <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-ping" /> {exchangeLabel}
              </span>
            )}
            <span className="text-[11px] font-semibold text-slate-400 bg-slate-800/70 px-2 py-0.5 rounded border border-slate-700/60">
              Buyer Sentiment: <strong className={parseFloat(pcr) >= 1 ? "text-emerald-400" : "text-rose-400"}>
                {parseFloat(pcr) >= 1 ? "🟢 More Buyers (Bullish)" : "🔴 More Sellers (Bearish)"}
              </strong>
            </span>
          </div>
          <p className="text-xs text-slate-400 mt-1">
            {beginnerMode 
              ? "💡 Click any price in the table to test: 'How much money could I make on this trade?'"
              : "Click any Call or Put LTP cell to launch the instant Risk & Return Profit Calculator."}
          </p>
        </div>

        {/* Index Switcher Controls */}
        <div className="flex items-center space-x-2 w-full lg:w-auto flex-wrap gap-y-2">
          {chainData && (
            <div className="px-3 py-1.5 rounded-xl bg-slate-950/60 border border-slate-800 text-xs text-slate-300 font-medium">
              Current Spot: <span className="font-black text-amber-400 font-mono ml-1">₹{chainData.spot_price.toLocaleString('en-IN', { minimumFractionDigits: 2 })}</span>
            </div>
          )}
          <div className="inline-flex rounded-xl bg-slate-950/80 p-0.5 border border-slate-800">
            {["NIFTY", "BANKNIFTY", "SENSEX"].map((symKey) => (
              <button
                key={symKey}
                onClick={() => setSymbol(symKey)}
                className={`px-3 py-1 rounded-lg text-xs font-bold transition-all cursor-pointer ${symbol === symKey ? 'bg-sky-500 text-white shadow-md' : 'text-slate-400 hover:text-white'}`}
              >
                {symKey === "NIFTY" ? "NIFTY" : symKey === "BANKNIFTY" ? "BANK NIFTY" : "SENSEX"}
              </button>
            ))}
          </div>

          <button
            onClick={fetchChain}
            disabled={loading}
            className="p-2 rounded-xl bg-slate-800/80 hover:bg-slate-700 text-slate-300 transition-colors border border-slate-700/60 cursor-pointer disabled:opacity-50"
            title="Refresh Option Chain"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin text-sky-400' : ''}`} />
          </button>
        </div>
      </div>

      {/* BEGINNER-FRIENDLY VISUAL EXPLAINER BANNER */}
      {beginnerMode && (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3 mb-4">
          <div className="p-3 rounded-xl bg-emerald-500/10 border border-emerald-500/20 text-xs flex items-center space-x-3">
            <div className="w-8 h-8 rounded-lg bg-emerald-500/20 text-emerald-400 flex items-center justify-center flex-shrink-0 font-black">
              <ArrowUp className="w-4 h-4" />
            </div>
            <div>
              <span className="font-black text-emerald-400 block text-xs">GREEN SIDE = CALL OPTIONS (CE)</span>
              <p className="text-[11px] text-slate-300">Buy these contracts if you predict the market is going to <strong>RISE (GO UP)</strong>.</p>
            </div>
          </div>

          <div className="p-3 rounded-xl bg-rose-500/10 border border-rose-500/20 text-xs flex items-center space-x-3">
            <div className="w-8 h-8 rounded-lg bg-rose-500/20 text-rose-400 flex items-center justify-center flex-shrink-0 font-black">
              <ArrowDown className="w-4 h-4" />
            </div>
            <div>
              <span className="font-black text-rose-400 block text-xs">RED SIDE = PUT OPTIONS (PE)</span>
              <p className="text-[11px] text-slate-300">Buy these contracts if you predict the market is going to <strong>FALL (GO DOWN)</strong>.</p>
            </div>
          </div>
        </div>
      )}

      {/* Option Chain Table */}
      <div className="overflow-x-auto rounded-xl border border-slate-800/90 shadow-inner bg-slate-950/50">
        <table className="w-full text-xs text-left">
          <thead className="bg-slate-900/90 text-slate-400 font-bold border-b border-slate-800 sticky top-0">
            <tr>
              <th colSpan={beginnerMode ? 3 : 5} className="text-center py-2.5 bg-emerald-950/30 text-emerald-400 border-r border-slate-800 tracking-wider">
                🟢 CALLS (CE) — {beginnerMode ? "MAKE PROFIT IF MARKET RISES" : "BUY TO GO LONG"}
              </th>
              <th className="text-center py-2.5 bg-amber-950/30 text-amber-300 font-extrabold tracking-wider">
                {beginnerMode ? "TARGET STRIKE" : "STRIKE"}
              </th>
              <th colSpan={beginnerMode ? 3 : 5} className="text-center py-2.5 bg-rose-950/30 text-rose-400 border-l border-slate-800 tracking-wider">
                🔴 PUTS (PE) — {beginnerMode ? "MAKE PROFIT IF MARKET FALLS" : "BUY TO GO SHORT"}
              </th>
            </tr>
            <tr className="border-b border-slate-800 text-[11px] bg-slate-900/70">
              <th className="py-2 px-2 text-right">Traders Interested</th>
              {!beginnerMode && <th className="py-2 px-2 text-right">Volume</th>}
              <th className="py-2 px-2 text-right">Speed (Delta)</th>
              {!beginnerMode && <th className="py-2 px-2 text-right">IV (%)</th>}
              <th className="py-2 px-3 text-right border-r border-slate-800 text-emerald-400 font-black">
                {beginnerMode ? "Buy Price (₹)" : "LTP (₹)"}
              </th>
              <th className="py-2 px-4 text-center font-extrabold bg-slate-900 text-white">
                Strike Level
              </th>
              <th className="py-2 px-3 text-left border-l border-slate-800 text-rose-400 font-black">
                {beginnerMode ? "Buy Price (₹)" : "LTP (₹)"}
              </th>
              <th className="py-2 px-2 text-left">Speed (Delta)</th>
              {!beginnerMode && <th className="py-2 px-2 text-left">IV (%)</th>}
              {!beginnerMode && <th className="py-2 px-2 text-left">Volume</th>}
              <th className="py-2 px-2 text-left">Traders Interested</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/60 font-mono text-[11px]">
            {chainData?.chain?.map((row) => {
              const isAtm = row.strike === chainData.atm_strike;
              const isCeInMoney = row.strike < chainData.spot_price;
              const isPeInMoney = row.strike > chainData.spot_price;

              return (
                <tr
                  key={row.strike}
                  className={`transition-colors ${
                    isAtm
                      ? 'bg-amber-500/10 font-bold border-y border-amber-500/40'
                      : 'hover:bg-slate-800/40'
                  }`}
                >
                  {/* CALLS */}
                  <td className={`py-2 px-2 text-right ${isCeInMoney ? 'bg-slate-900/40 text-slate-200' : 'text-slate-400'}`}>
                    {row.ce_oi.toLocaleString()}
                  </td>
                  {!beginnerMode && (
                    <td className={`py-2 px-2 text-right ${isCeInMoney ? 'bg-slate-900/40 text-slate-300' : 'text-slate-400'}`}>
                      {row.ce_volume.toLocaleString()}
                    </td>
                  )}
                  <td className={`py-2 px-2 text-right font-semibold text-sky-400 ${isCeInMoney ? 'bg-slate-900/40' : ''}`} title="Delta: How fast this contract moves when the index moves 1 rupee">
                    {row.ce_delta.toFixed(2)}
                  </td>
                  {!beginnerMode && (
                    <td className={`py-2 px-2 text-right text-slate-400 ${isCeInMoney ? 'bg-slate-900/40' : ''}`}>
                      {row.ce_iv}%
                    </td>
                  )}
                  <td
                    onClick={() => openCalculator(row.strike, 'CE', row.ce_ltp)}
                    className="py-2 px-3 text-right font-black text-emerald-400 cursor-pointer hover:bg-emerald-500/25 border-r border-slate-800 transition-colors group"
                    title="Click to calculate profit in Rupees"
                  >
                    <span className="inline-flex items-center space-x-1">
                      <span>₹{row.ce_ltp.toFixed(2)}</span>
                      <Calculator className="w-2.5 h-2.5 opacity-60 group-hover:opacity-100 transition-opacity text-emerald-300" />
                    </span>
                  </td>

                  {/* STRIKE PRICE CENTER */}
                  <td className={`py-2 px-4 text-center font-extrabold text-xs ${isAtm ? 'text-amber-300 bg-amber-500/15' : 'text-white bg-slate-900/80'}`}>
                    <div className="flex items-center justify-center space-x-1">
                      <span>{row.strike}</span>
                      {isAtm && <span className="text-[8px] bg-amber-500 text-slate-950 px-1 py-0.2 rounded font-black tracking-wider" title="At The Money: Closest strike to the current market spot price">CURRENT</span>}
                    </div>
                  </td>

                  {/* PUTS */}
                  <td
                    onClick={() => openCalculator(row.strike, 'PE', row.pe_ltp)}
                    className="py-2 px-3 text-left font-black text-rose-400 cursor-pointer hover:bg-rose-500/25 border-l border-slate-800 transition-colors group"
                    title="Click to calculate profit in Rupees"
                  >
                    <span className="inline-flex items-center space-x-1">
                      <Calculator className="w-2.5 h-2.5 opacity-60 group-hover:opacity-100 transition-opacity text-rose-300" />
                      <span>₹{row.pe_ltp.toFixed(2)}</span>
                    </span>
                  </td>
                  <td className={`py-2 px-2 text-left font-semibold text-sky-400 ${isPeInMoney ? 'bg-slate-900/40' : ''}`} title="Delta: How fast this contract moves when the index moves 1 rupee">
                    {row.pe_delta.toFixed(2)}
                  </td>
                  {!beginnerMode && (
                    <td className={`py-2 px-2 text-left text-slate-400 ${isPeInMoney ? 'bg-slate-900/40' : ''}`}>
                      {row.pe_iv}%
                    </td>
                  )}
                  {!beginnerMode && (
                    <td className={`py-2 px-2 text-left ${isPeInMoney ? 'bg-slate-900/40 text-slate-300' : 'text-slate-400'}`}>
                      {row.pe_volume.toLocaleString()}
                    </td>
                  )}
                  <td className={`py-2 px-2 text-left ${isPeInMoney ? 'bg-slate-900/40 text-slate-200' : 'text-slate-400'}`}>
                    {row.pe_oi.toLocaleString()}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {/* Instant Simple Profit Calculator Modal */}
      {selectedContract && (
        <div className="fixed inset-0 z-50 bg-slate-950/80 backdrop-blur-md flex items-center justify-center p-4">
          <div className="bg-slate-900 border border-slate-700/80 rounded-3xl p-6 max-w-md w-full shadow-2xl relative animate-in fade-in zoom-in-95">
            <button
              onClick={() => setSelectedContract(null)}
              className="absolute top-5 right-5 text-slate-400 hover:text-white p-1.5 rounded-xl hover:bg-slate-800 transition-colors cursor-pointer"
            >
              <X className="w-5 h-5" />
            </button>

            <div className="flex items-center space-x-3 mb-4">
              <div className="w-9 h-9 rounded-xl bg-amber-500/10 flex items-center justify-center border border-amber-500/20 text-amber-400">
                <Calculator className="w-5 h-5" />
              </div>
              <div>
                <h3 className="text-base font-black text-white">
                  Trade Simulator (Risk & Return)
                </h3>
                <p className="text-xs text-amber-400 font-bold">{symbol} {selectedContract.strike} {selectedContract.optType === 'CE' ? 'CALL (Betting Market Rises)' : 'PUT (Betting Market Falls)'}</p>
              </div>
            </div>

            <div className="space-y-4 mb-5">
              <div>
                <label className="block text-xs font-bold text-slate-400 mb-1">Current Contract Price per unit</label>
                <div className="text-lg font-black text-white font-mono bg-slate-950 p-2.5 rounded-xl border border-slate-800">
                  ₹{selectedContract.ltp.toFixed(2)}
                </div>
              </div>

              <div>
                <label className="block text-xs font-bold text-slate-400 mb-1">Simulate Number of Lots (1 lot = {lotMap[symbol] || 65} units)</label>
                <div className="flex items-center space-x-2">
                  {[1, 2, 4, 10].map(l => (
                    <button
                      key={l}
                      onClick={() => setLots(l)}
                      className={`flex-1 py-1.5 rounded-xl text-xs font-bold border transition-colors cursor-pointer ${lots === l ? 'bg-amber-500 text-slate-950 border-amber-400 font-black' : 'bg-slate-950 text-slate-300 border-slate-800 hover:border-slate-700'}`}
                    >
                      {l} {l === 1 ? 'Lot' : 'Lots'}
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <label className="block text-xs font-bold text-slate-400 mb-1">Target Price (Predicted Exit): ₹</label>
                <input
                  type="number"
                  step="0.05"
                  value={targetPremium}
                  onChange={(e) => setTargetPremium(e.target.value)}
                  className="w-full px-3 py-2 rounded-xl bg-slate-950 border border-slate-700 text-white text-sm font-bold focus:outline-none focus:border-amber-500"
                />
              </div>

              <button
                onClick={handleCalculateProfit}
                disabled={calcLoading}
                className="w-full py-2.5 rounded-xl bg-gradient-to-r from-amber-500 to-amber-600 hover:from-amber-400 hover:to-amber-500 text-slate-950 font-black text-xs uppercase tracking-wider transition-all shadow-lg shadow-amber-500/20 cursor-pointer disabled:opacity-50"
              >
                {calcLoading ? 'Calculating Return...' : 'Calculate Potential Gain in Rupees (₹)'}
              </button>
            </div>

            {/* Calculated Output Card */}
            {calcResult && (
              <div className="p-4 rounded-2xl bg-slate-950 border border-amber-500/30 space-y-2 text-xs">
                <div className="flex justify-between text-slate-400">
                  <span>Investment Capital:</span>
                  <span className="font-bold text-white font-mono">₹{calcResult.total_investment.toLocaleString('en-IN', { minimumFractionDigits: 2 })}</span>
                </div>
                <div className="flex justify-between text-slate-400">
                  <span>Potential Profit:</span>
                  <span className={`font-bold font-mono ${calcResult.total_profit >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                    {calcResult.total_profit >= 0 ? `+₹${calcResult.total_profit.toLocaleString('en-IN', { minimumFractionDigits: 2 })}` : `-₹${Math.abs(calcResult.total_profit).toLocaleString('en-IN', { minimumFractionDigits: 2 })}`}
                  </span>
                </div>
                <div className="flex justify-between text-sm border-t border-slate-800 pt-2 font-black">
                  <span className="text-slate-200">Return on Investment:</span>
                  <span className={`font-mono ${calcResult.roi_pct >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                    {calcResult.roi_pct >= 0 ? `+${calcResult.roi_pct}%` : `${calcResult.roi_pct}%`}
                  </span>
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
