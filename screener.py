"""Stage 1: research the whole Nifty LargeMidcap 250 and pick the top stocks to watch.
Funnel: 250 stocks -> liquidity + trend/momentum screen -> top 25 get fundamentals
-> top 12 get news -> Claude (or rule fallback) picks the final list with sector limits."""
import os, json, re
import numpy as np, pandas as pd, yfinance as yf, requests
import tracker as T


def quant_table(uni, min_turnover_cr):
    syms = [s + ".NS" for s in uni["Symbol"]]
    raw = yf.download(syms, period="1y", group_by="ticker", auto_adjust=True, threads=True, progress=False)
    rows = []
    for _, u in uni.iterrows():
        s = u["Symbol"]
        try:
            d = raw[s + ".NS"].dropna(subset=["Close"])
            if len(d) < 200:
                continue
            c = d["Close"]
            if float((c * d["Volume"]).tail(30).mean()) < min_turnover_cr * 1e7:
                continue
            last = float(c.iloc[-1])
            rows.append({"symbol": s, "name": u.get("Company Name", s), "sector": u.get("Industry", "NA"),
                         "last": last, "r1m": (last / c.iloc[-21] - 1) * 100, "r3m": (last / c.iloc[-63] - 1) * 100,
                         "r6m": (last / c.iloc[-126] - 1) * 100,
                         "above200": last > c.rolling(200).mean().iloc[-1],
                         "trend": c.rolling(50).mean().iloc[-1] > c.rolling(200).mean().iloc[-1],
                         "rsi": T.rsi(c), "vol": c.pct_change().std() * np.sqrt(252) * 100,
                         "from_high": (last / c.max() - 1) * 100})
        except Exception:
            continue
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("no price data downloaded")
    df["quant"] = (df["r3m"].rank(pct=True) + df["r6m"].rank(pct=True)
                   + df["above200"].astype(int) + df["trend"].astype(int)
                   - (df["rsi"] > 78).astype(int) - (df["vol"] > 60).astype(int)
                   - (df["from_high"] < -35).astype(int))
    return df.sort_values("quant", ascending=False)


def pick_rule_based(df, n, max_per_sector):
    picks, per = [], {}
    for _, r in df.sort_values("total", ascending=False).iterrows():
        if per.get(r["sector"], 0) >= max_per_sector:
            continue
        picks.append({"symbol": r["symbol"], "reason": f"Score {r['total']:.1f}: 3M {r['r3m']:+.0f}%, "
                      f"6M {r['r6m']:+.0f}%, fundamentals {r['fund']:+d}, news {r['news']:+d}"})
        per[r["sector"]] = per.get(r["sector"], 0) + 1
        if len(picks) == n:
            break
    return picks


def pick_with_llm(cands, n, max_per_sector):
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        return None
    model = os.getenv("CLAUDE_MODEL") or "claude-sonnet-5-5"
    prompt = (f"You are an Indian equity research analyst. From these shortlisted Nifty 250 stocks choose the {n} "
              f"with the best risk-adjusted outlook for the next 1 month and 6 months. Max {max_per_sector} per sector. "
              "Use the momentum, fundamentals and headlines provided; avoid stocks with governance, regulatory or "
              "earnings red flags in the headlines. Return ONLY JSON: "
              '{"picks":[{"symbol":"...","reason":"1-2 sentences"}]}\n\n' + json.dumps(cands, default=str)[:24000])
    try:
        r = requests.post("https://api.anthropic.com/v1/messages",
                          headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
                          json={"model": model, "max_tokens": 1200, "messages": [{"role": "user", "content": prompt}]},
                          timeout=120)
        r.raise_for_status()
        txt = "".join(b.get("text", "") for b in r.json()["content"])
        picks = json.loads(re.search(r"\{.*\}", txt, re.S).group(0))["picks"]
        valid = {c["symbol"] for c in cands}
        return [p for p in picks if p["symbol"] in valid][:n]
    except Exception as e:
        print(f"[warn] LLM pick failed: {e}")
        return None


def screen(cfg, slots, exclude):
    sel = cfg.get("selection", {})
    uni = T.load_universe_df()
    if uni is None:
        raise SystemExit("Nifty 250 list missing: put NSE's ind_niftylargemidcap250list.csv at data/nifty250.csv")
    uni = uni[~uni["Symbol"].isin(exclude)]
    q = quant_table(uni, sel.get("min_daily_turnover_cr", 10)).head(25).copy()
    print(f"[screen] {len(q)} stocks passed the momentum screen; fetching fundamentals")

    fl, fsc = [], []
    for _, r in q.iterrows():
        try:
            f = T.fundamentals(yf.Ticker(r["symbol"] + ".NS"))
        except Exception:
            f = {}
        fl.append(f)
        fsc.append(T.fund_score(f, r["last"]) if f else 0)
    q["fund"], q["fdata"] = fsc, fl
    q["total"] = q["quant"] + q["fund"]
    q = q.sort_values("total", ascending=False).head(12).copy()

    heads, ns = [], []
    for _, r in q.iterrows():
        try:
            items = T.gnews(f'"{r["name"]}"', "7d")[:15]
        except Exception:
            items = []
        heads.append([i["title"] for i in items[:8]])
        ns.append(T.keyword_sentiment(items))
    q["news"], q["heads"] = ns, heads
    q["total"] = q["total"] + 1.5 * q["news"]

    cands = [{"symbol": r["symbol"], "name": r["name"], "sector": r["sector"], "price": round(r["last"], 1),
              "ret_3m": round(r["r3m"], 1), "ret_6m": round(r["r6m"], 1), "rsi": round(r["rsi"]),
              "fund_score": int(r["fund"]), "pe": r["fdata"].get("trailingPE"), "roe": r["fdata"].get("returnOnEquity"),
              "analyst_target": r["fdata"].get("targetMeanPrice"), "headlines": r["heads"],
              "total_score": round(float(r["total"]), 1)} for _, r in q.iterrows()]
    picks = pick_with_llm(cands, slots, sel.get("max_per_sector", 2)) or pick_rule_based(q, slots, sel.get("max_per_sector", 2))

    lines = [f"# Nifty 250 screening - {T.NOW:%d %b %Y %H:%M IST}", "",
             "## Selected for tracking"] + [f"- **{p['symbol']}**: {p['reason']}" for p in picks] + \
            ["", "## Top 12 shortlist", "", "| Symbol | Sector | 3M % | 6M % | Fund | News | Score |", "|---|---|---|---|---|---|---|"] + \
            [f"| {r['symbol']} | {r['sector']} | {r['r3m']:+.0f} | {r['r6m']:+.0f} | {int(r['fund']):+d} | {int(r['news']):+d} | {r['total']:.1f} |"
             for _, r in q.iterrows()]
    (T.ROOT / "reports").mkdir(exist_ok=True)
    (T.ROOT / "reports" / "SCREENING.md").write_text("\n".join(lines))
    return picks
