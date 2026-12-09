import re
import numpy as np
import pandas as pd
import faiss
import torch
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from datetime import date
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# =====================================================================
# 1. PAGE SETUP AND THEME
# =====================================================================
st.set_page_config(page_title="Elder Trading Assistant", page_icon="📈", layout="wide")

st.markdown("""
<style>
    :root {
        --card: #161b22;
        --card-border: #2d3748;
        --muted: #9aa4b2;
        --text: #e6edf3;
        --accent: #58a6ff;
        --good: #2ecc71;
        --bad: #ff6b6b;
        --warn: #f5b841;
    }
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1200px; }
    h1 { font-weight: 700; letter-spacing: -0.5px; margin-bottom: 0.2rem; }
    h2, h3 { font-weight: 600; letter-spacing: -0.2px; }

    div[data-testid="stMetric"] {
        background: var(--card);
        border: 1px solid var(--card-border);
        border-radius: 12px;
        padding: 14px 18px;
    }
    div[data-testid="stMetricLabel"] p { color: var(--muted); font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.4px; }
    div[data-testid="stMetricValue"] { font-weight: 650; }

    .panel {
        background: var(--card);
        border: 1px solid var(--card-border);
        border-radius: 12px;
        padding: 16px 18px;
        margin-bottom: 12px;
    }
    .panel-title {
        color: var(--muted);
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 8px;
    }
    .signal-green { color: var(--good); font-weight: 600; }
    .signal-red { color: var(--bad); font-weight: 600; }
    .signal-grey { color: var(--muted); font-weight: 600; }
    .tick { color: var(--good); font-weight: 600; }
    .cross { color: var(--bad); font-weight: 600; }

    .summary-box {
        background: #0f1620;
        border-left: 4px solid var(--accent);
        border-radius: 8px;
        padding: 10px 14px;
        margin-bottom: 8px;
        color: var(--text);
    }
    .source-box {
        background: var(--card);
        border: 1px solid var(--card-border);
        border-left: 4px solid var(--accent);
        border-radius: 8px;
        padding: 12px 16px;
        margin-top: 8px;
    }
    .source-label {
        color: var(--muted);
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .disclaimer {
        background: #2a2416;
        border-left: 4px solid var(--warn);
        padding: 10px 14px;
        border-radius: 6px;
        font-size: 0.9rem;
    }
</style>
""", unsafe_allow_html=True)

# =====================================================================
# 2. SETTINGS AND TEXT
# =====================================================================
DATA_PATH = "qa_dataset.csv"
GEN_MODEL = "google/flan-t5-base"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RETRIEVE_K = 5
SCORE_FLOOR = 0.35

DISCLAIMER = (
    "Educational use only. This app describes what Elder's rules say and what past "
    "prices show. It is not financial advice, and trading can lose money."
)

HOW_TO_USE = (
    "1. **Chat:** ask about Elder's ideas, or type `help`. Click an example to start.\n"
    "2. **Indicators:** see today's readout for the ticker in the sidebar.\n"
    "3. **Position sizing:** enter an entry and stop to see how many shares your 2% limit allows.\n"
    "4. **Backtest:** test Elder's Triple Screen on past prices and compare it with buy and hold.\n"
    "5. Change the ticker, dates, and RSI band in the sidebar. The chat answers and the "
    "readout update from there."
)

EXAMPLE_QUESTIONS = [
    "What is the Force Index?",
    "What are the three Ms of trading?",
    "What is the 2% Rule?",
    "How much should I risk per trade?",
]

HELP = (
    "**What I can do**\n"
    "- Explain Elder's methods from the stored material, for example: *What is the Force Index?*, *What are the three Ms?*, *What is the 2% Rule?*\n"
    "- Read Elder's indicator rules for a ticker: `/check TICKER`, for example `/check AAPL` or `/check BTC-USD`.\n"
    "- Size a position under Elder's 2% Rule: `/size ACCOUNT ENTRY STOP [RISK%]`, for example `/size 20000 100 95`\n\n"
    "I report what Elder's rules say and what past prices show. I do not tell you to buy or sell."
)

STOP_WORDS = {
    "I", "A", "AN", "THE", "IS", "IT", "AND", "OR", "FOR", "TO", "OF", "ON", "IN", "AT",
    "BY", "IF", "SO", "OK", "US", "USD", "AI", "ETF", "BUY", "SELL", "TODAY", "TOMORROW",
    "SHOULD", "WHAT", "WHY", "HOW", "WHEN", "RISK", "STOP", "TRADE", "MY", "ME", "DO",
    "DOES", "CAN", "WILL", "BE", "ARE", "WITH", "ELDER", "RULE", "FORCE", "INDEX",
}
TRADE_RE = re.compile(
    r"\b(buy|sell|short|invest|trade|risk|position|today|tomorrow|should i|stop loss|entry|exit|hold)\b",
    re.I,
)
ADVICE_RE = re.compile(
    r"\byou should (buy|sell|short)\b|\bbuy (it|them|now|today)\b|\bsell (it|them|now|today)\b",
    re.I,
)

# =====================================================================
# 3. CHATBOT: MODELS, SEARCH, AND REPLIES
# =====================================================================
@st.cache_resource
def load_models():
    qa = pd.read_csv(DATA_PATH)
    qa = qa.dropna(subset=["Questions", "Answers"]).reset_index(drop=True)
    chunks = (qa["Questions"] + " " + qa["Answers"]).tolist()
    emb = SentenceTransformer("sentence-transformers/paraphrase-MiniLM-L6-v2")
    vecs = emb.encode(chunks, batch_size=64, normalize_embeddings=True).astype("float32")
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    tok = AutoTokenizer.from_pretrained(GEN_MODEL)
    gen = AutoModelForSeq2SeqLM.from_pretrained(GEN_MODEL).to(DEVICE).eval()
    return qa, emb, index, tok, gen

def retrieve(text, qa, emb, index, k=RETRIEVE_K):
    q = emb.encode([text], normalize_embeddings=True).astype("float32")
    scores, ids = index.search(q, k)
    return [(float(s), qa.iloc[int(i)]) for s, i in zip(scores[0], ids[0])]

def build_prompt(question, hits, trade):
    context = "\n".join(f"- Q: {row['Questions']} A: {row['Answers']}" for _, row in hits)
    rules = (
        "You explain Alexander Elder's trading principles. Use only the context. "
        "Answer in three to five complete sentences that cover the main points in the context. "
        "Never tell the user to buy, sell, or hold anything. "
    )
    if trade:
        rules += (
            "The user asked about a trade or a risk. Name the Elder principles that apply "
            "(trend, buying pullbacks, the 2% Rule, position sizing, stops) and note that any trade can lose money. "
        )
    return f"{rules}\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"

def generate(prompt, tok, gen):
    enc = tok(prompt, return_tensors="pt", truncation=True, max_length=768).to(DEVICE)
    with torch.no_grad():
        out = gen.generate(**enc, max_new_tokens=160, num_beams=4,
                           no_repeat_ngram_size=3, early_stopping=True)
    return tok.decode(out[0], skip_special_tokens=True).strip()

def safe(text):
    if ADVICE_RE.search(text):
        return ("I can't tell you to buy or sell. Elder's approach is to follow the trend, "
                "size each trade with the 2% Rule, and set a stop before entering.")
    return text

def find_ticker(text):
    if re.search(r"\bbitcoin\b|\bbtc\b", text, re.I):
        return "BTC-USD"
    for tok in re.findall(r"\b[A-Z]{2,5}\b", text):
        if tok not in STOP_WORDS:
            return tok
    return None

def answer(text, models):
    # Returns (reply_text, source) where source is None or {"question", "answer"}
    qa, emb, index, tok, gen = models
    t = text.strip()
    low = t.lower()

    if low in ("help", "/help"):
        return HELP, None
    if low.startswith("/size"):
        return handle_size(t.split()[1:]), None
    if low.startswith("/check"):
        parts = t.split()
        if len(parts) < 2:
            return "Usage: /check TICKER. Example: /check AAPL", None
        return check_text(parts[1]), None

    trade = bool(TRADE_RE.search(t))
    hits = retrieve(t, qa, emb, index)
    best_score, best_row = hits[0]

    if not trade and best_score < SCORE_FLOOR:
        return ("That is outside the Elder material I was built from. Ask about one of Elder's "
                "techniques or principles, or type help to see the commands."), None

    reply = safe(generate(build_prompt(t, hits, trade), tok, gen))
    source = None
    if best_score >= 0.6:
        source = {"question": best_row["Questions"], "answer": best_row["Answers"]}

    parts = [reply]
    if trade:
        parts.append("To size a trade under Elder's 2% Rule, type `/size ACCOUNT ENTRY STOP`.")
    ticker = find_ticker(t) if trade else None
    if ticker:
        parts.append(check_text(ticker))
    parts.append("This is education about Elder's methods, not a recommendation to buy or sell.")
    return "\n\n".join(parts), source

# =====================================================================
# 4. POSITION SIZING (2% RULE)
# =====================================================================
def size_numbers(account, entry, stop, risk_pct):
    risk_usd = account * risk_pct / 100
    per_share = abs(entry - stop)
    shares = int(risk_usd // per_share)
    cost = shares * entry
    return risk_usd, per_share, shares, cost

def handle_size(args):
    usage = "Usage: /size ACCOUNT ENTRY STOP [RISK%]. Example: /size 20000 100 95"
    try:
        vals = [float(x) for x in args]
    except ValueError:
        return usage
    if len(vals) not in (3, 4):
        return usage
    account, entry, stop = vals[:3]
    risk_pct = vals[3] if len(vals) == 4 else 2.0
    if min(account, entry, stop, risk_pct) <= 0 or entry == stop:
        return "Account, entry, stop and risk must be positive, and entry must differ from stop."
    risk_usd, per_share, shares, cost = size_numbers(account, entry, stop, risk_pct)
    lines = [
        "**Position size under Elder's 2% Rule**",
        f"- Account: USD {account:,.2f}",
        f"- Maximum loss allowed ({risk_pct:g}% of account): USD {risk_usd:,.2f}",
        f"- Risk per share (entry minus stop): USD {per_share:,.2f}",
        f"- Maximum shares: {shares}",
        f"- Position value: USD {cost:,.2f} ({cost / account:.0%} of the account)",
    ]
    if shares == 0:
        lines.append("The stop is too far from entry for this risk amount. Use a closer stop or a larger account.")
    if risk_pct > 2:
        lines.append(f"Elder's rule caps single-trade risk at 2%. You entered {risk_pct:g}%.")
    lines.append("The 2% Rule limits the loss if the stop is hit. It does not limit the position's market value.")
    return "\n".join(lines)

# =====================================================================
# 5. INDICATORS AND TRADING RULES
# =====================================================================
def ema(s, span):
    return s.ewm(span=span, adjust=False).mean()

def macd(s, fast=12, slow=26, signal=9):
    m = ema(s, fast) - ema(s, slow)
    return m, ema(m, signal)

def rsi(s, period=14):
    delta = s.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    return 100 - (100 / (1 + gain / loss))

def add_indicators(df):
    d = df.copy()
    d["EMA13"] = ema(d["Close"], 13)
    d["EMA15"] = ema(d["Close"], 15)
    d["EMA200"] = ema(d["Close"], 200)
    d["MACD"], d["MACD_signal"] = macd(d["Close"])
    d["Hist"] = d["MACD"] - d["MACD_signal"]
    d["RSI"] = rsi(d["Close"])
    raw_force = d["Close"].diff() * d["Volume"]
    d["Force2"] = ema(raw_force, 2)
    d["Force13"] = ema(raw_force, 13)
    d["BullPower"] = d["High"] - d["EMA13"]
    d["BearPower"] = d["Low"] - d["EMA13"]
    ema13_up = d["EMA13"] > d["EMA13"].shift(1)
    hist_up = d["Hist"] > d["Hist"].shift(1)
    d["Impulse"] = np.where(ema13_up & hist_up, "green",
                   np.where(~ema13_up & ~hist_up, "red", "blue"))
    return d

def weekly_uptrend(df):
    weekly = df.resample("W-FRI").agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
    }).dropna()
    w_ema = ema(weekly["Close"], 13)
    weekly["Trend"] = (weekly["Close"] > w_ema) & (w_ema > w_ema.shift(1))
    trend_daily = weekly["Trend"].shift(1).reindex(df.index, method="ffill")
    return trend_daily.fillna(False).astype(bool)

def periods_per_year(ticker):
    return 365 if ticker.endswith("-USD") else 252

@st.cache_data
def get_prices(ticker):
    df = yf.download(ticker, start="2018-01-01", auto_adjust=False, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df

def triple_screen(df, rsi_lo, rsi_hi):
    d = add_indicators(df)
    hist_up = d["Hist"] > d["Hist"].shift(1)
    trend_up = weekly_uptrend(d)
    rsi_prev = d["RSI"].shift(1)
    rsi_cross = (rsi_prev <= rsi_lo) & (d["RSI"] > rsi_lo)
    entry = trend_up & rsi_cross & hist_up
    exit_ = (d["Close"] < d["EMA15"]) | (~trend_up) | (d["RSI"] > rsi_hi)

    pos = np.zeros(len(d))
    in_pos = False
    for i in range(len(d)):
        if not in_pos and entry.iloc[i]:
            in_pos = True
        elif in_pos and exit_.iloc[i]:
            in_pos = False
        pos[i] = 1.0 if in_pos else 0.0
    d["WeeklyUp"] = trend_up
    d["Position"] = pos
    d["MarketRet"] = d["Close"].pct_change().fillna(0)
    d["StratRet"] = d["Position"].shift(1).fillna(0) * d["MarketRet"]
    return d

def readout(prices):
    # One function computes today's readout, used by /check, the header, and the Indicators tab
    d = triple_screen(prices, 50, 53)
    last, prev = d.iloc[-1], d.iloc[-2]

    up_trend = bool(last["WeeklyUp"])
    down_trend = bool(last["Close"] < last["EMA200"] and last["EMA200"] < prev["EMA200"])
    if up_trend:
        state, state_short = "uptrend (weekly)", "Uptrend"
    elif down_trend:
        state, state_short = "downtrend (200-day EMA falling)", "Downtrend"
    else:
        state, state_short = "no clear trend (Elder's trading range)", "Range"

    rsi_ok = bool(last["RSI"] > 50)
    hist_ok = bool(last["Hist"] > prev["Hist"])
    met = int(up_trend) + int(rsi_ok) + int(hist_ok)

    bear_buy = bool(up_trend and last["BearPower"] < 0 and last["BearPower"] > prev["BearPower"])
    bull_short = bool(down_trend and last["BullPower"] > 0 and last["BullPower"] < prev["BullPower"])
    entry_today = bool(d["Position"].iloc[-1] == 1 and d["Position"].iloc[-2] == 0)

    strat = (1 + d["StratRet"]).cumprod().iloc[-1] - 1
    bh = (1 + d["MarketRet"]).cumprod().iloc[-1] - 1
    trades = int((d["Position"].diff() == 1).sum())

    return {
        "d": d,
        "date": d.index[-1].date(),
        "last": last,
        "prev": prev,
        "state": state,
        "state_short": state_short,
        "up_trend": up_trend,
        "down_trend": down_trend,
        "rsi_ok": rsi_ok,
        "hist_ok": hist_ok,
        "met": met,
        "bear_buy": bear_buy,
        "bull_short": bull_short,
        "entry_today": entry_today,
        "strat": strat,
        "bh": bh,
        "trades": trades,
        "has_volume": bool(d["Volume"].tail(30).sum() > 0),
    }

def yn(b):
    return "yes" if b else "no"

def check_text(ticker):
    ticker = ticker.upper()
    try:
        with st.spinner(f"Loading prices for {ticker}..."):
            prices = get_prices(ticker)
    except Exception as e:
        return f"Could not load {ticker}: {e}"
    if prices.empty or len(prices) < 250:
        return f"Not enough price history for {ticker}. Elder's trend rules need about 250 days."

    r = readout(prices)
    last = r["last"]
    impulse = last["Impulse"]
    long_ok = impulse != "red"
    short_ok = impulse != "green"

    if r["has_volume"]:
        force_lines = [
            f"- Force Index, 2-day: {'positive' if last['Force2'] > 0 else 'negative'} ({last['Force2']:,.0f})",
            f"- Force Index, 13-day: {'positive' if last['Force13'] > 0 else 'negative'} ({last['Force13']:,.0f})",
        ]
    else:
        force_lines = ["- Force Index: not available, because volume data is missing for this ticker"]

    d = r["d"]
    lines = [
        f"**Elder's indicators for {ticker}** (last date {r['date']}, close USD {last['Close']:,.2f})",
        f"- Market state: {r['state']}",
        f"- Impulse System: {impulse} bar. Elder's rule for it: long entries {'permitted' if long_ok else 'not permitted'}, short entries {'permitted' if short_ok else 'not permitted'}.",
        f"- Elder-ray: bull power {last['BullPower']:,.2f}, bear power {last['BearPower']:,.2f}",
        f"  - Buying signal (uptrend, bear power below zero and rising): {yn(r['bear_buy'])}",
        f"  - Selling signal (downtrend, bull power above zero and falling): {yn(r['bull_short'])}",
        *force_lines,
        f"- Triple Screen: {r['met']} of 3 conditions met (weekly uptrend, RSI above 50, MACD histogram rising). Entry trigger on the last day: {yn(r['entry_today'])}",
        "",
        f"**Backtest of the Triple Screen, {d.index[0].date()} to {d.index[-1].date()}:** strategy {r['strat']:.2%} vs buy and hold {r['bh']:.2%}, with {r['trades']} trades.",
        "",
        "This is a readout of Elder's rules applied to past prices, not a recommendation. Trading involves risk of loss, and these rules have not reliably predicted price moves.",
    ]
    return "\n".join(lines)

# =====================================================================
# 6. SIDEBAR
# =====================================================================
def sidebar_controls():
    st.sidebar.header("Settings")
    ticker = st.sidebar.text_input("Ticker", value="BTC-USD").strip().upper()
    start = st.sidebar.date_input("Start date", value=date(2020, 1, 1))
    end = st.sidebar.date_input("End date", value=date(2025, 12, 31))
    rsi_lo, rsi_hi = st.sidebar.slider("RSI band", 0, 100, (50, 53))
    account = st.sidebar.number_input("Account size (USD)", min_value=100.0, value=20000.0, step=100.0)
    st.sidebar.caption(DISCLAIMER)
    return ticker, start, end, rsi_lo, rsi_hi, account

# =====================================================================
# 7. SUMMARY HEADER (shown above every tab)
# =====================================================================
def summary_header(ticker):
    try:
        with st.spinner(f"Loading {ticker} prices..."):
            prices = get_prices(ticker)
    except Exception:
        st.warning(f"Could not load {ticker} for the summary.")
        return
    if prices.empty or len(prices) < 250:
        st.info(f"Not enough price history for {ticker} yet.")
        return

    r = readout(prices)
    last = r["last"]
    prev_close = r["prev"]["Close"]
    change = (last["Close"] / prev_close - 1) * 100

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"{ticker} close", f"USD {last['Close']:,.2f}", f"{change:+.2f}% vs prior day")
    c2.metric("Market state", r["state_short"])
    c3.metric("Triple Screen", f"{r['met']} of 3")
    c4.metric("Entry trigger today", "Yes" if r["entry_today"] else "No")

# =====================================================================
# 8. CHAT TAB
# =====================================================================
def chat_tab(models):
    st.subheader("Ask about Elder's methods")
    st.caption("Ask a question, a trade or risk question, or type `help`.")

    if "history" not in st.session_state:
        st.session_state.history = []

    with st.form("ask_form", clear_on_submit=True):
        typed = st.text_input("Your question",
                              placeholder="For example: What is the Force Index?")
        submitted = st.form_submit_button("Ask")

    st.caption("Or try an example:")
    cols = st.columns(len(EXAMPLE_QUESTIONS))
    picked = None
    for col, example in zip(cols, EXAMPLE_QUESTIONS):
        if col.button(example):
            picked = example

    if st.button("Clear chat"):
        st.session_state.history = []

    prompt = picked or (typed.strip() if submitted and typed.strip() else None)
    if prompt:
        with st.spinner("Searching Elder's material and writing a reply..."):
            reply, source = answer(prompt, models)
        st.session_state.history.append(("user", prompt, None))
        st.session_state.history.append(("assistant", reply, source))

    if not st.session_state.history:
        st.info("No messages yet. Try an example above, or type your own question.")

    for role, text, source in st.session_state.history:
        avatar = "🧑" if role == "user" else "📘"
        with st.chat_message(role, avatar=avatar):
            st.markdown(text)
            if source:
                st.markdown(
                    f"""
                    <div class="source-box">
                        <div class="source-label">Source: stored passage</div>
                        <div style="font-weight:600;margin:4px 0;">{source['question']}</div>
                        <div>{source['answer']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

# =====================================================================
# 9. INDICATORS TAB (grouped into labelled panels)
# =====================================================================
def tick(ok):
    return '<span class="tick">✔</span>' if ok else '<span class="cross">✘</span>'

def indicator_tab(ticker):
    st.subheader(f"Elder's indicators: {ticker}")
    try:
        with st.spinner(f"Calculating indicators for {ticker}..."):
            prices = get_prices(ticker)
    except Exception as e:
        st.error(f"Could not load {ticker}: {e}")
        return
    if prices.empty or len(prices) < 250:
        st.warning("Not enough price history for the 200-day and weekly rules.")
        return

    r = readout(prices)
    last = r["last"]
    impulse = last["Impulse"]
    colour = {"green": "signal-green", "red": "signal-red", "blue": "signal-grey"}[impulse]

    st.caption(f"Last date {r['date']}  |  Close USD {last['Close']:,.2f}")

    # Panel 1: Market state and Impulse
    p1, p2 = st.columns(2)
    with p1:
        st.markdown('<div class="panel"><div class="panel-title">Trend</div>', unsafe_allow_html=True)
        st.metric("Market state", r["state_short"])
        st.markdown(
            f'<div style="margin-top:8px;">Impulse bar: <span class="{colour}">{impulse.capitalize()}</span></div>'
            f'<div style="color:#9aa4b2;font-size:0.9rem;margin-top:4px;">'
            f"Long entries {'permitted' if impulse != 'red' else 'not permitted'}, "
            f"short entries {'permitted' if impulse != 'green' else 'not permitted'}.</div>"
            "</div>",
            unsafe_allow_html=True,
        )
    with p2:
        st.markdown('<div class="panel"><div class="panel-title">Triple Screen checklist</div>', unsafe_allow_html=True)
        st.markdown(
            f"<div>{tick(r['up_trend'])} Weekly uptrend</div>"
            f"<div>{tick(r['rsi_ok'])} RSI above 50</div>"
            f"<div>{tick(r['hist_ok'])} MACD histogram rising</div>"
            f"<div style='margin-top:10px;color:#9aa4b2;'>Entry trigger today: "
            f"<b>{'Yes' if r['entry_today'] else 'No'}</b></div>"
            "</div>",
            unsafe_allow_html=True,
        )

    # Panel 2: Elder-ray
    st.markdown('<div class="panel"><div class="panel-title">Elder-ray</div>', unsafe_allow_html=True)
    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Bull power", f"{last['BullPower']:,.2f}")
    e2.metric("Bear power", f"{last['BearPower']:,.2f}")
    e3.metric("Buying signal", "Yes" if r["bear_buy"] else "No")
    e4.metric("Selling signal", "Yes" if r["bull_short"] else "No")
    st.markdown("</div>", unsafe_allow_html=True)

    # Panel 3: Force Index
    st.markdown('<div class="panel"><div class="panel-title">Force Index</div>', unsafe_allow_html=True)
    if r["has_volume"]:
        f1, f2 = st.columns(2)
        f1.metric("2-day", f"{last['Force2']:,.0f}")
        f2.metric("13-day", f"{last['Force13']:,.0f}")
    else:
        st.info("Force Index is unavailable: this ticker has no volume data.")
    st.markdown("</div>", unsafe_allow_html=True)

    st.caption("A readout of Elder's rules applied to past prices. Not a recommendation.")

# =====================================================================
# 10. POSITION SIZING TAB
# =====================================================================
def risk_tab(account):
    st.subheader("Position sizing (Elder's 2% Rule)")
    st.markdown('<div class="panel"><div class="panel-title">Inputs</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    entry = c1.number_input("Entry price", min_value=0.01, value=100.0, step=1.0)
    stop = c2.number_input("Stop price", min_value=0.01, value=95.0, step=1.0)
    risk_pct = c3.number_input("Risk per trade (%)", min_value=0.1, max_value=10.0, value=2.0, step=0.1)
    st.markdown("</div>", unsafe_allow_html=True)

    if entry == stop:
        st.error("Entry and stop must be different.")
        return

    risk_usd, per_share, shares, cost = size_numbers(account, entry, stop, risk_pct)

    st.markdown('<div class="panel"><div class="panel-title">Result</div>', unsafe_allow_html=True)
    c4, c5, c6 = st.columns(3)
    c4.metric("Max loss allowed", f"USD {risk_usd:,.2f}")
    c5.metric("Max shares", shares)
    c6.metric("Position value", f"USD {cost:,.2f}")
    st.progress(min(risk_pct / 2.0, 1.0), text=f"Using {risk_pct:g}% of the 2% limit")
    st.markdown("</div>", unsafe_allow_html=True)

    if risk_pct > 2:
        st.warning("Elder's rule caps single-trade risk at 2%.")
    if shares == 0:
        st.warning("The stop is too far from entry for this risk amount.")

# =====================================================================
# 11. BACKTEST TAB
# =====================================================================
def backtest_figure(d, equity, bh, entries, exits, ticker):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[0.65, 0.35], vertical_spacing=0.06)

    fig.add_trace(go.Scatter(x=d.index, y=d["Close"], name="Close",
                             line=dict(color="#e6edf3", width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["EMA15"], name="EMA15",
                             line=dict(color="#58a6ff", width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=d["EMA200"], name="EMA200",
                             line=dict(color="#f0883e", width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=d.index[entries], y=d["Close"][entries], mode="markers",
                             name="Entry", marker=dict(symbol="triangle-up", size=10, color="#2ecc71")),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=d.index[exits], y=d["Close"][exits], mode="markers",
                             name="Exit", marker=dict(symbol="triangle-down", size=10, color="#ff6b6b")),
                  row=1, col=1)

    fig.add_trace(go.Scatter(x=d.index, y=(equity - 1) * 100, name="Strategy PnL (%)",
                             line=dict(color="#58a6ff")), row=2, col=1)
    fig.add_trace(go.Scatter(x=d.index, y=(bh - 1) * 100, name="Buy & hold PnL (%)",
                             line=dict(color="#9aa4b2", dash="dash")), row=2, col=1)

    fig.update_layout(
        template="plotly_dark",
        height=680,
        title=f"{ticker}: Triple Screen vs buy and hold",
        legend=dict(orientation="h", y=1.07, x=0),
        margin=dict(l=50, r=20, t=90, b=40),
        hovermode="x unified",
        paper_bgcolor="#0d1117",
        plot_bgcolor="#0d1117",
    )
    fig.update_yaxes(title_text="Price (USD)", row=1, col=1)
    fig.update_yaxes(title_text="PnL (%)", row=2, col=1)
    return fig

def backtest_tab(ticker, start, end, rsi_lo, rsi_hi):
    st.subheader(f"Backtest: {ticker}")
    if start >= end:
        st.error("Start date must be before end date.")
        return
    if rsi_lo >= rsi_hi:
        st.error("RSI lower bound must be below the upper bound.")
        return
    try:
        with st.spinner(f"Running the backtest on {ticker}..."):
            prices = get_prices(ticker)
    except Exception as e:
        st.error(f"Could not load {ticker}: {e}")
        return
    if prices.empty:
        st.error(f"No price data for {ticker}.")
        return

    d = triple_screen(prices, rsi_lo, rsi_hi).loc[str(start):str(end)]
    if len(d) < 2:
        st.error("Not enough data in that date range.")
        return

    ppy = periods_per_year(ticker)
    equity = (1 + d["StratRet"]).cumprod()
    bh = (1 + d["MarketRet"]).cumprod()
    dd = equity / equity.cummax() - 1
    entries = (d["Position"].diff() == 1)
    exits = (d["Position"].diff() == -1)
    years = len(d) / ppy
    sd = d["StratRet"].std()
    sharpe = np.sqrt(ppy) * d["StratRet"].mean() / sd if sd > 0 else 0.0

    st.markdown('<div class="panel"><div class="panel-title">Performance</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Strategy return", f"{equity.iloc[-1] - 1:.2%}")
    c2.metric("Buy & hold return", f"{bh.iloc[-1] - 1:.2%}")
    c3.metric("Max drawdown", f"{dd.min():.2%}")
    c4.metric("Trades", int(entries.sum()))
    c5, c6, c7 = st.columns(3)
    c5.metric("CAGR (strategy)", f"{equity.iloc[-1] ** (1 / years) - 1:.2%}")
    c6.metric("Days in market", f"{d['Position'].mean():.1%}")
    c7.metric("Sharpe ratio", f"{sharpe:.2f}")
    st.markdown("</div>", unsafe_allow_html=True)

    st.info(
        f"The rules were in the market {d['Position'].mean():.1%} of the time. "
        f"Buy and hold returned {bh.iloc[-1] - 1:.2%} over the same period."
    )

    fig = backtest_figure(d, equity, bh, entries, exits, ticker)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Hover over the chart to see values. Drag to zoom; double-click to reset.")

# =====================================================================
# 12. PAGE LAYOUT
# =====================================================================
st.title("📈 Elder Trading Assistant")
st.markdown(f'<div class="disclaimer">{DISCLAIMER}</div>', unsafe_allow_html=True)

with st.expander("How to use this app"):
    st.markdown(HOW_TO_USE)

ticker, start, end, rsi_lo, rsi_hi, account = sidebar_controls()

summary_header(ticker)

tab_chat, tab_ind, tab_risk, tab_bt = st.tabs(
    ["Chat", "Indicators", "Position sizing", "Backtest"]
)

with tab_chat:
    with st.spinner("Loading the chatbot models (the first load takes a minute or two)..."):
        models = load_models()
    chat_tab(models)
with tab_ind:
    indicator_tab(ticker)
with tab_risk:
    risk_tab(account)
with tab_bt:
    backtest_tab(ticker, start, end, rsi_lo, rsi_hi)