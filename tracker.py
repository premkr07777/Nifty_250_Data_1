"""Nifty 250 stock research tracker. Runs 5x/day via GitHub Actions.
Collects: price history (3y), fundamentals, management, news (deals, products,
management, regulatory). Scores technicals + fundamentals + news, asks Claude
for an analysis, and writes BUY / HOLD / SELL reports.
NOT financial advice."""
import os, sys, json, re, datetime as dt
from pathlib import Path
from urllib.parse import quote
import numpy as np, pandas as pd, yfinance as yf, feedparser, requests, yaml

ROOT = Path(__file__).parent
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
NOW = dt.datetime.now(IST)
STATE_FILE = ROOT / "data" / "state.json"
UNIVERSE_FILE = ROOT / "data" / "nifty250.csv"
UNIVERSE_URL = "https://niftyindices.com/IndexConstituent/ind_niftylargemidcap250list.csv"


# ---------- universe check ----------
def load_universe_df():
    if not UNIVERSE_FILE.exists():
        try:
            r = requests.get(UNIVERSE_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
            r.raise_for_status()
            UNIVERSE_FILE.write_text(r.text)
        except Exception as e:
            print(f"[warn] could not download Nifty 250 list: {e}. "
                  f"Download it manually into {UNIVERSE_FILE}")
            return None
    try:
        df = pd.read_csv(UNIVERSE_FILE)
        df["Symbol"] = df["Symbol"].str.upper()
        return df
    except Exception as e:
        print(f"[warn] bad universe file: {e}")
        return None


def load_universe():
    df = load_universe_df()
    return None if df is None else set(df["Symbol"])


# ---------- market data ----------
def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).rolling(n).mean()
    dn = (-d.clip(upper=0)).rolling(n).mean()
    return float(100 - 100 / (1 + up.iloc[-1] / dn.iloc[-1])) if dn.iloc[-1] else 100.0


def price_stats(tk):
    h = tk.history(period="3y", auto_adjust=True)
    if h.empty:
        raise ValueError("no price data")
    c = h["Close"]
    def ret(days):
        return float(c.iloc[-1] / c.iloc[-days] - 1) * 100 if len(c) > days else None
    yearly = {}
    for y in range(3):
        a, b = len(c) - 252 * (y + 1), len(c) - 252 * y
        if a >= 0:
            yearly[f"year_-{y+1}_to_-{y}"] = round(float(c.iloc[b - 1] / c.iloc[a] - 1) * 100, 1)
    dd = float((c / c.cummax() - 1).min()) * 100
    return {
        "last": round(float(c.iloc[-1]), 2),
        "ret_1m": ret(21), "ret_3m": ret(63), "ret_6m": ret(126), "ret_1y": ret(252), "ret_3y": ret(len(c) - 1),
        "yearly_returns_pct": yearly,
        "sma50": float(c.rolling(50).mean().iloc[-1]),
        "sma200": float(c.rolling(200).mean().iloc[-1]),
        "rsi14": rsi(c),
        "volatility_ann_pct": float(c.pct_change().std() * np.sqrt(252) * 100),
        "max_drawdown_3y_pct": dd,
        "high_52w": float(c.tail(252).max()), "low_52w": float(c.tail(252).min()),
    }


def fundamentals(tk):
    i = tk.info or {}
    keys = ["longName", "sector", "industry", "marketCap", "trailingPE", "forwardPE", "priceToBook",
            "returnOnEquity", "debtToEquity", "revenueGrowth", "earningsGrowth", "profitMargins",
            "dividendYield", "targetMeanPrice", "recommendationKey", "fullTimeEmployees"]
    f = {k: i.get(k) for k in keys}
    f["overview"] = (i.get("longBusinessSummary") or "")[:1500]
    f["management"] = [f"{o.get('name')} - {o.get('title')}" for o in (i.get("companyOfficers") or [])[:6]]
    return f


# ---------- news (Google News RSS, de-duplicated across runs) ----------
def gnews(query, window):
    url = ("https://news.google.com/rss/search?q=" + quote(f"{query} when:{window}")
           + "&hl=en-IN&gl=IN&ceid=IN:en")
    out = []
    for e in feedparser.parse(url).entries:
        out.append({"title": e.get("title", ""), "link": e.get("link", ""),
                    "published": e.get("published", ""), "source": (e.get("source") or {}).get("title", "")})
    return out


def collect_news(name, symbol, state):
    seen = set(state.setdefault("seen", {}).setdefault(symbol, []))
    q = {
        "general": (f'"{name}"', "2d"),
        "deals": (f'"{name}" (acquisition OR deal OR order OR contract OR merger OR stake OR JV)', "7d"),
        "products": (f'"{name}" (launch OR product OR plant OR capacity OR expansion OR partnership)', "14d"),
        "management_regulatory": (f'"{name}" (CEO OR chairman OR resigns OR appoints OR SEBI OR penalty OR probe OR rating)', "14d"),
        "results": (f'"{name}" (results OR earnings OR guidance OR dividend OR brokerage target)', "14d"),
    }
    fresh, allrecent = [], []
    for cat, (query, win) in q.items():
        try:
            items = gnews(query, win)
        except Exception as e:
            print(f"[warn] news fail {symbol}/{cat}: {e}")
            continue
        for it in items[:15]:
            it["category"] = cat
            allrecent.append(it)
            if it["link"] not in seen:
                fresh.append(it)
                seen.add(it["link"])
    state["seen"][symbol] = list(seen)[-1500:]
    # de-dup titles
    def dedupe(lst):
        t, o = set(), []
        for x in lst:
            k = re.sub(r"\W+", "", x["title"].lower())[:60]
            if k not in t:
                t.add(k); o.append(x)
        return o
    return dedupe(fresh), dedupe(allrecent)


# ---------- scoring ----------
def tech_score(p):
    s = 0
    s += 1 if p["last"] > p["sma200"] else -1
    s += 1 if p["sma50"] > p["sma200"] else -1
    s += 1 if (p["ret_3m"] or 0) > 0 else -1
    if p["rsi14"] > 75: s -= 1
    elif p["rsi14"] < 30: s += 1
    return s  # -4..+4


def fund_score(f, last):
    s = 0
    roe, de, eg, tgt = f.get("returnOnEquity"), f.get("debtToEquity"), f.get("earningsGrowth"), f.get("targetMeanPrice")
    if roe is not None: s += 1 if roe > 0.15 else (-1 if roe < 0.08 else 0)
    if de is not None: s += 1 if de < 100 else (-1 if de > 250 else 0)
    if eg is not None: s += 1 if eg > 0.05 else (-1 if eg < 0 else 0)
    if tgt: 
        up = tgt / last - 1
        s += 1 if up > 0.10 else (-1 if up < -0.05 else 0)
    return s  # -4..+4


# ---------- LLM analysis ----------
def llm_analyse(symbol, f, p, fresh, recent):
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        return None
    model = os.getenv("CLAUDE_MODEL") or "claude-sonnet-5-5"
    payload = {"symbol": symbol, "fundamentals": f, "price_stats": p,
               "NEW_headlines_since_last_run": [(n["category"], n["title"], n["source"], n["published"]) for n in fresh[:25]],
               "other_recent_headlines": [(n["category"], n["title"]) for n in recent[:30]]}
    prompt = ("You are an equity research analyst for Indian markets. Using ONLY the data below, assess what could "
              "move this stock over the next 1 month and the next 6 months. Weigh new deals, new/old products, "
              "management changes, regulatory items, results, and 3-year price behaviour. Be sceptical of hype; "
              "say when data is thin. Return ONLY JSON with keys: news_sentiment (integer -2..2), "
              "key_events (list of short strings), catalysts (list), risks (list), outlook_1m (string), "
              "outlook_6m (string), confidence (low|medium|high), summary (2-3 sentences).\n\n"
              + json.dumps(payload, default=str)[:24000])
    try:
        r = requests.post("https://api.anthropic.com/v1/messages",
                          headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
                          json={"model": model, "max_tokens": 1500, "messages": [{"role": "user", "content": prompt}]},
                          timeout=120)
        r.raise_for_status()
        txt = "".join(b.get("text", "") for b in r.json()["content"])
        return json.loads(re.search(r"\{.*\}", txt, re.S).group(0))
    except Exception as e:
        print(f"[warn] LLM failed for {symbol}: {e}")
        return None


POS = ["wins", "order", "profit rises", "upgrade", "record", "expansion", "buy rating", "beats", "surge", "approval"]
NEG = ["probe", "penalty", "downgrade", "resigns", "fraud", "loss", "falls", "miss", "ban", "default", "raid", "sebi notice"]
def keyword_sentiment(items):
    s = 0
    for n in items:
        t = n["title"].lower()
        s += sum(w in t for w in POS) - sum(w in t for w in NEG)
    return max(-2, min(2, s // 2))


def decide(total, in_port, buy_price, last):
    base = "BUY" if total >= 3 else ("SELL" if total <= -2 else "HOLD")
    if not in_port:
        return base, base
    pnl = (last / buy_price - 1) * 100 if buy_price else None
    action = {"BUY": "ADD / BUY MORE", "HOLD": "HOLD", "SELL": "SELL / EXIT"}[base]
    if pnl is not None and pnl > 40 and base != "BUY":
        action += " (consider partial profit booking)"
    return base, action


# ---------- report ----------
def pct(x): return "n/a" if x is None else f"{x:+.1f}%"

def run_stock(cfg, state, universe):
    sym = cfg["symbol"].upper()
    if universe and sym not in universe:
        print(f"[skip] {sym} is not in Nifty LargeMidcap 250 list"); return None
    tk = yf.Ticker(sym + ".NS")
    p, f = price_stats(tk), fundamentals(tk)
    name = f.get("longName") or sym
    fresh, recent = collect_news(name, sym, state)
    ai = llm_analyse(sym, f, p, fresh, recent)
    news_s = ai["news_sentiment"] if ai else keyword_sentiment(recent)
    ts, fs = tech_score(p), fund_score(f, p["last"])
    total = ts + fs + 1.5 * news_s
    signal, action = decide(total, cfg.get("in_portfolio"), cfg.get("buy_price"), p["last"])

    pnl_line = ""
    if cfg.get("in_portfolio") and cfg.get("buy_price"):
        pnl_line = f"\n**Your position:** avg buy Rs{cfg['buy_price']} -> P&L {pct((p['last']/cfg['buy_price']-1)*100)}\n"

    why = f"**Why it is on the watchlist:** {cfg['reason']}" if cfg.get("reason") else ""
    md = [f"# {name} ({sym}) - {NOW:%d %b %Y, %H:%M IST}", why, "",
          f"## Signal: **{signal}**" + (f"  |  Portfolio action: **{action}**" if cfg.get("in_portfolio") else ""),
          f"Score {total:+.1f} (technical {ts:+d}, fundamental {fs:+d}, news {news_s:+d} x1.5)  "
          f"Confidence: {ai['confidence'] if ai else 'low (no AI analysis)'}", pnl_line,
          f"**Price:** Rs{p['last']}  | 1M {pct(p['ret_1m'])} | 3M {pct(p['ret_3m'])} | 1Y {pct(p['ret_1y'])} | 3Y {pct(p['ret_3y'])}",
          f"**Yearly returns:** {p['yearly_returns_pct']}  | Max drawdown 3Y {p['max_drawdown_3y_pct']:.0f}% | RSI {p['rsi14']:.0f}",
          f"**Trend:** price {'above' if p['last']>p['sma200'] else 'below'} 200-DMA; 52W range Rs{p['low_52w']:.0f}-{p['high_52w']:.0f}", ""]
    if ai:
        md += ["## Analysis", ai.get("summary", ""), "", f"**1-month outlook:** {ai.get('outlook_1m')}",
               f"**6-month outlook:** {ai.get('outlook_6m')}", "",
               "**Key events:**"] + [f"- {x}" for x in ai.get("key_events", [])] + \
              ["", "**Catalysts:**"] + [f"- {x}" for x in ai.get("catalysts", [])] + \
              ["", "**Risks:**"] + [f"- {x}" for x in ai.get("risks", [])] + [""]
    md += ["## Company", f.get("overview", ""), "", f"**Management:** {'; '.join(f['management']) or 'n/a'}",
           f"**Valuation:** PE {f.get('trailingPE')} | P/B {f.get('priceToBook')} | ROE {f.get('returnOnEquity')} | "
           f"D/E {f.get('debtToEquity')} | Analyst target {f.get('targetMeanPrice')}", "",
           f"## New headlines this run ({len(fresh)})"] + \
          [f"- [{n['category']}] [{n['title']}]({n['link']}) - {n['source']}" for n in fresh] + \
          ["", "_Automated research, not financial advice._"]

    d = ROOT / "reports" / sym
    d.mkdir(parents=True, exist_ok=True)
    (d / "latest.md").write_text("\n".join(md))
    hist = d / "history.csv"
    row = pd.DataFrame([{"time_ist": NOW.isoformat(timespec="minutes"), "price": p["last"], "signal": signal,
                         "action": action, "score": round(total, 1), "tech": ts, "fund": fs, "news": news_s,
                         "new_headlines": len(fresh)}])
    row.to_csv(hist, mode="a", header=not hist.exists(), index=False)
    return {"symbol": sym, "price": p["last"], "signal": signal, "action": action, "score": round(total, 1), "new": len(fresh)}


def build_watchlist(cfg, state):
    sel = cfg.get("selection", {})
    portfolio = [{"symbol": str(p["symbol"]).upper(), "buy_price": p.get("buy_price"), "in_portfolio": True,
                  "reason": "You own this stock"} for p in (cfg.get("portfolio") or [])][:5]
    if sel.get("mode", "auto") == "manual":
        extra = [{"symbol": str(x).upper(), "in_portfolio": False} for x in (cfg.get("manual_stocks") or [])]
        return (portfolio + extra)[:5]

    slots = 5 - len(portfolio)
    if slots <= 0:
        return portfolio
    wl_file = ROOT / "data" / "watchlist.json"
    need = True
    if wl_file.exists() and os.getenv("FORCE_RESCREEN") != "true":
        w = json.loads(wl_file.read_text())
        age = (NOW.date() - dt.date.fromisoformat(w["selected_on"])).days
        same_pins = w.get("pinned") == sorted(p["symbol"] for p in portfolio)
        need = age >= sel.get("rescreen_every_days", 7) or not same_pins
        picks = w["picks"]
    if need:
        import screener
        picks = screener.screen(cfg, slots, {p["symbol"] for p in portfolio})
        wl_file.write_text(json.dumps({"selected_on": NOW.date().isoformat(),
                                       "pinned": sorted(p["symbol"] for p in portfolio), "picks": picks}, indent=1))
        print("[screen] new watchlist:", [p["symbol"] for p in picks])
    return portfolio + [{"symbol": p["symbol"], "in_portfolio": False, "reason": p.get("reason")}
                        for p in picks[:slots]]


def main():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    end = dt.date.fromisoformat(cfg["tracking_end"])
    if NOW.date() > end:
        print("Tracking period over. Update tracking_end in config.yaml to continue."); return
    (ROOT / "data").mkdir(exist_ok=True)
    state = json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {}
    universe = load_universe()
    stocks = build_watchlist(cfg, state)
    rows = []
    for s in stocks:
        try:
            r = run_stock(s, state, universe)
            if r: rows.append(r)
        except Exception as e:
            print(f"[error] {s['symbol']}: {e}")
    STATE_FILE.write_text(json.dumps(state))
    if rows:
        df = pd.DataFrame(rows).sort_values("score", ascending=False)
        summary = f"# Summary - {NOW:%d %b %Y, %H:%M IST}\n\nRanked best -> weakest:\n\n" + df.to_markdown(index=False)
        (ROOT / "reports" / "SUMMARY.md").write_text(summary)
        print(summary)


if __name__ == "__main__":
    main()
