import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

ticker = "BTC-USD"
data = yf.download(ticker, start="2020-01-01", end="2025-12-31", auto_adjust=False)

# yfinance sometimes returns multi-level column names; flatten them
if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)

print(data.tail())
print("Rows downloaded:", len(data))

import numpy as np

def ema(series, span):
    return series.ewm(span=span, adjust=False).mean()

def macd(series, fast=12, slow=26, signal=9):
    macd_line = ema(series, fast) - ema(series, slow)
    signal_line = ema(macd_line, signal)
    return macd_line, signal_line

def rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

close = data["Close"]
win_short, win_long = 15, 200
data[f"EMA{win_short}"] = ema(close, win_short)
data[f"EMA{win_long}"] = ema(close, win_long)
data["MACD"], data["MACD_signal"] = macd(close)
data["RSI"] = rsi(close)

print(data[["Close", "EMA15", "EMA200", "MACD", "RSI"]].tail())


def triple_screen(df, rsi_lo, rsi_hi, warmup):
    df = df.copy()
    hist = df["MACD"] - df["MACD_signal"]

    # Screen 1: long-term trend is up (price above a rising 200-day EMA)
    trend_up = (df["Close"] > df["EMA200"]) & (df["EMA200"] > df["EMA200"].shift(1))

    # Screen 2: RSI crosses up through the lower bound while MACD histogram is rising
    rsi_cross = (df["RSI"].shift(1) <= rsi_lo) & (df["RSI"] > rsi_lo)
    momentum_up = rsi_cross & (hist > hist.shift(1))

    # Screen 3: enter on the close of the signal day
    entry_sig = trend_up & momentum_up

    # Exit: close below the 15-day EMA, trend breaks, or RSI overbought
    exit_sig = (df["Close"] < df["EMA15"]) | (~trend_up) | (df["RSI"] > rsi_hi)

    position = np.zeros(len(df))
    in_pos = False
    for i in range(len(df)):
        if i < warmup:
            continue
        if not in_pos and entry_sig.iloc[i]:
            in_pos = True
        elif in_pos and exit_sig.iloc[i]:
            in_pos = False
        position[i] = 1.0 if in_pos else 0.0

    df["Position"] = position
    df["Entry"] = (df["Position"].diff() == 1)
    df["Exit"] = (df["Position"].diff() == -1)

    # No look-ahead: a position set at today's close earns tomorrow's return
    df["MarketRet"] = df["Close"].pct_change().fillna(0)
    df["StratRet"] = df["Position"].shift(1).fillna(0) * df["MarketRet"]
    df["StratEquity"] = (1 + df["StratRet"]).cumprod()
    df["BuyHoldEquity"] = (1 + df["MarketRet"]).cumprod()
    df["StratDD"] = df["StratEquity"] / df["StratEquity"].cummax() - 1
    return df


results = triple_screen(data, rsi_lo=50, rsi_hi=53, warmup=200)

# Bitcoin trades every day, so use 365 days per year
n_years = len(results) / 365
final_eq = results["StratEquity"].iloc[-1]
bh_eq = results["BuyHoldEquity"].iloc[-1]
sharpe = np.sqrt(365) * results["StratRet"].mean() / results["StratRet"].std()

print("Total return (strategy):   ", f"{final_eq - 1:.2%}")
print("Total return (buy & hold): ", f"{bh_eq - 1:.2%}")
print("CAGR (strategy):           ", f"{final_eq ** (1 / n_years) - 1:.2%}")
print("Sharpe ratio (annualized): ", f"{sharpe:.2f}")
print("Max drawdown (strategy):   ", f"{results['StratDD'].min():.2%}")
print("Number of trades:          ", int(results["Entry"].sum()))
print("Days in market:            ", f"{results['Position'].mean():.1%}")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9), sharex=True,
                               gridspec_kw={"height_ratios": [2, 1]})

ax1.plot(results.index, results["Close"], label="Close", color="black", linewidth=1)
ax1.plot(results.index, results["EMA15"], label="EMA15", alpha=0.8)
ax1.plot(results.index, results["EMA200"], label="EMA200", alpha=0.8)
ax1.scatter(results.index[results["Entry"]], results["Close"][results["Entry"]],
            marker="^", color="green", s=60, label="Entry", zorder=5)
ax1.scatter(results.index[results["Exit"]], results["Close"][results["Exit"]],
            marker="v", color="red", s=60, label="Exit", zorder=5)
ax1.set_title("BTC-USD Triple Screen Backtest")
ax1.set_ylabel("Price (USD)")
ax1.legend(loc="upper left")
ax1.grid(alpha=0.3)

ax2.plot(results.index, (results["StratEquity"] - 1) * 100,
         label="Strategy PnL (%)", color="blue")
ax2.plot(results.index, (results["BuyHoldEquity"] - 1) * 100,
         label="Buy & Hold PnL (%)", color="gray", linestyle="--")
ax2.axhline(0, color="black", linewidth=0.8)
ax2.set_ylabel("Cumulative PnL (%)")
ax2.set_xlabel("Date")
ax2.legend(loc="upper left")
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.show()

print("RSI band   Strategy return   Trades   Days in market")
for lo, hi in [(50, 53), (45, 60), (40, 70), (30, 70)]:
    r = triple_screen(data, rsi_lo=lo, rsi_hi=hi, warmup=200)
    ret = r["StratEquity"].iloc[-1] - 1
    trades = int(r["Entry"].sum())
    days = r["Position"].mean()
    print(f"{lo}-{hi:<7}  {ret:>15.2%}   {trades:>6}   {days:>14.1%}")