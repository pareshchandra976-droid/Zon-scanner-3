#!/usr/bin/env python3
"""
Zone Scanner 3.0 - Supply & Demand scanner for NSE stocks (top-down: Monthly > Weekly > Daily > 1H)

Upgrade of Zone Scanner 3.0. Everything useful in 2.0 is kept (zone lifecycle FRESH/TESTED/BROKEN, flip
zones, gap zones, per-touch replay, premium/discount curve, pattern stats, Streamlit app, CLI).

FIXED in 3.0 (problems found in 2.0)
  * Repainting      : the still-forming candle (weekly / monthly / daily during market hours) is now dropped,
                      so zones and "broken" states can no longer change after the fact.
  * No confirmation : 2.0 listed any zone near price. 3.0 needs a confirmation candle (rejection / engulfing /
                      strong close / BOS-CHOCH) on the last CLOSED bar before a row becomes SETUP.
  * Hidden conflict : a long into a strong opposing higher-timeframe zone is now flagged WAIT, not listed.
  * Weak zones      : base candles must also have a small RANGE (wick spikes are not a base) and the leg-in
                      must be real; flip zones need a displacement break, not a drift through the level.
  * Backtest bias   : touch results are now net of costs, "proven zone" needs 2+ closed touches, pattern stats
                      show win rate with a Wilson lower bound and older-vs-recent split.
  * Data honesty    : volume kept, retries on Yahoo failures, last-bar time shown, missing higher-timeframe
                      data reported, Yahoo clearly labelled DELAYED. The blocking auto-refresh sleep is gone.
NEW in 3.0
  * Market structure (confirmed swings -> BOS / CHOCH / liquidity sweep, close-based, non-repainting)
  * Signal = SETUP / WATCH / WAIT, setup Type = continuation / reversal / neutral (reversal stays WATCH unless
    countertrend mode is on)
  * Transparent 100-point score with the breakdown in the ScoreWhy column
  * Relative volume, relative strength vs Nifty, trigger price, position size from capital and risk %
  * Data sources: Yahoo (delayed), your own CSV files, or Dhan (via the scanner/ adapter of the FastAPI project)

Setup:
    pip install yfinance pandas numpy streamlit plotly
Run the app:   streamlit run zone_scanner_v3.py
Run from CLI:  python zone_scanner_v3.py --tf D,W --dir long --capital 200000 --risk 1
               python zone_scanner_v3.py --source csv --data-dir data --symbols RELIANCE TCS

Educational tool, not investment advice. A high score is not a guarantee. No orders are ever placed.
"""
import argparse
import re
import sys
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #
NIFTY50 = [
    "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY", "BHARTIARTL", "SBIN", "ITC",
    "HINDUNILVR", "LT", "KOTAKBANK", "AXISBANK", "BAJFINANCE", "MARUTI", "SUNPHARMA",
    "M&M", "NTPC", "POWERGRID", "ULTRACEMCO", "TITAN", "ASIANPAINT", "ONGC", "COALINDIA",
    "WIPRO", "HCLTECH", "TECHM", "NESTLEIND", "JSWSTEEL", "TATASTEEL", "ADANIPORTS",
    "ADANIENT", "BAJAJFINSV", "HINDALCO", "GRASIM", "CIPLA", "DRREDDY", "EICHERMOT",
    "BPCL", "HEROMOTOCO", "INDUSINDBK", "APOLLOHOSP", "BRITANNIA", "SBILIFE", "HDFCLIFE",
    "TRENT", "BEL", "SHRIRAMFIN", "JIOFIN", "ETERNAL", "DIVISLAB", "TATACONSUM", "BAJAJ-AUTO",
]
NEXT50 = [  # approximate list - symbols Yahoo can't find are reported as "No data"
    "ADANIGREEN", "ADANIPOWER", "AMBUJACEM", "BANKBARODA", "BERGEPAINT", "BOSCHLTD", "CANBK",
    "CHOLAFIN", "COLPAL", "DABUR", "DLF", "DMART", "GAIL", "GODREJCP", "HAVELLS", "ICICIGI",
    "ICICIPRULI", "INDIGO", "IOC", "IRCTC", "JINDALSTEL", "LODHA", "MARICO", "MOTHERSON",
    "NAUKRI", "PFC", "PIDILITIND", "PNB", "RECLTD", "SIEMENS", "SRF", "TORNTPHARM", "TVSMOTOR",
    "VBL", "VEDL", "ZYDUSLIFE", "ABB", "HAL", "POLYCAB", "CGPOWER", "TATAPOWER", "HDFCAMC",
]
INDEX_SYMBOL = "^NSEI"

TF_CONFIG = {  # yfinance interval / history length
    "M": dict(interval="1mo", period="15y"),
    "W": dict(interval="1wk", period="8y"),
    "D": dict(interval="1d", period="3y"),
    "H": dict(interval="1h", period="180d"),
}
TF_ORDER = "MWDH"
# Higher timeframes used for confluence/trend, nearest first (top-down)
HTF_OF = {"M": [], "W": ["M"], "D": ["W", "M"], "H": ["D", "W"]}

P = dict(
    leg_mult=1.5,        # leg-out candle body >= 1.5 x ATR  (explosive move)
    leg_body_ratio=0.6,  # leg-out body >= 60% of its own range (strong close)
    base_body_atr=0.5,   # base candle body <= 0.5 x ATR     (indecision)
    max_base=3,          # base = 1 to 3 candles
    max_zone_atr=2.0,    # skip zones taller than 2 x ATR (poor risk-reward)
    max_tests=1,         # skip setups whose zone was retested more than this
    approach_atr=1.5,    # "approaching" = price within 1.5 x ATR of the zone edge
    react_bars=3,        # look-back (candles) for a reaction
    react_atr=0.5,       # bounce of >= 0.5 x ATR away from zone = "reacting"
    sl_buffer_atr=0.1,   # SL placed this far beyond the distal line
    fallback_rr=3.0,     # live-trade target when no opposite zone is found
    # ---- 2.0 ----
    use_gaps=True,       # add gap zones
    gap_atr=0.5,         # gap must be >= 0.5 x ATR
    use_flips=True,      # broken zones become opposite (flip) zones
    test_rr=2.0,         # backtest target for each touch (x risk)
    hold_bars=15,        # backtest window after a touch; no result by then = HELD
    curve_lookback=120,  # candles used for the premium/discount location
    # ---- 3.0 ----
    legin_atr=0.5,       # leg-in candle body >= 0.5 x ATR (a base with no real leg-in is not a pattern)
    base_range_atr=1.2,  # base candle RANGE <= 1.2 x ATR (a spike with a small body is not a base)
    flip_min_break_atr=0.8,  # a flip zone needs a break candle of >= 0.8 x ATR body
    swing_n=3,           # bars on each side to confirm a swing (pivot is known only swing_n bars later)
    conf_min=4,          # confirmation points (0-10) needed on the last closed bar for a SETUP
    min_score=60,        # SETUP also needs this score, otherwise WATCH
    conflict_strength=65,  # opposing HTF zone this strong (0-100) blocks the trade
    htf_conflict_atr=1.5,  # ...when price is within this many HTF ATRs of it (or inside it)
    countertrend=False,  # allow reversal-type setups to become SETUP (needs stronger confirmation)
    proven_min_closed=2, # "proven zone" bonus needs at least this many closed touches
    cost_pct=0.36,       # approx. round-trip cost % (STT, brokerage, charges, slippage) in touch replays
    capital=100000.0,    # for position sizing
    risk_pct=1.0,        # % of capital risked per trade
)
TICK = 0.05


@dataclass
class Zone:
    tf: str
    kind: str          # DEMAND / SUPPLY
    pattern: str       # DBR, RBR (demand) | RBD, DBD (supply) | GAP | FLIP
    proximal: float    # edge nearest to price
    distal: float      # far edge (stop-loss side)
    formed: pd.Timestamp
    base_len: int
    legout_atr: float
    tests: int = 0             # retests BEFORE the current approach
    state: str = "FRESH"       # FRESH / TESTED / BROKEN
    outcome: str = "FRESH"     # FRESH / TESTING / PROFITABLE / HELD / SWEPT / BROKEN
    broken_on: pd.Timestamp = None
    touches: list = field(default_factory=list)
    wins: int = 0
    losses: int = 0
    held: int = 0
    closed: int = 0
    sum_r: float = 0.0
    strength: float = 0.0      # 0-100 zone quality (leg-out, base, freshness)

    @property
    def win_rate(self):
        return round(self.wins / self.closed * 100, 1) if self.closed else np.nan

    @property
    def avg_r(self):
        return round(self.sum_r / self.closed, 2) if self.closed else np.nan


# --------------------------------------------------------------------------- #
# Indicators / helpers
# --------------------------------------------------------------------------- #
def atr(df, n=14):
    pc = df["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def trend(df, fast=20, slow=50):
    if df is None or len(df) < slow + 5:
        return "NA"
    c = df["Close"]
    ef, es = c.ewm(span=fast, adjust=False).mean().iloc[-1], c.ewm(span=slow, adjust=False).mean().iloc[-1]
    last = c.iloc[-1]
    if last > ef > es:
        return "UP"
    if last < ef < es:
        return "DOWN"
    return "SIDEWAYS"


def tick(x):
    return round(round(x / TICK) * TICK, 2)


def overlap(a, b, pad=0.0):
    """Zones overlap, or sit within `pad` (price units) of each other."""
    a_lo, a_hi = sorted((a.proximal, a.distal))
    b_lo, b_hi = sorted((b.proximal, b.distal))
    return a_lo <= b_hi + pad and b_lo <= a_hi + pad


def _atr_at(a, q):
    v = a[q]
    return v if not np.isnan(v) else float(np.nanmean(a))


# --------------------------------------------------------------------------- #
# 3.0 helpers: no-repaint, market structure, confirmation, conflict, strength
# --------------------------------------------------------------------------- #
def drop_open_bar(df, tf, now=None):
    """Remove the still-forming last candle so zones / breaks never repaint (Yahoo labels weeks by Monday)."""
    if df is None or len(df) < 2:
        return df
    now = now or pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)
    ts = df.index[-1]
    ts = ts.tz_convert("Asia/Kolkata").tz_localize(None) if getattr(ts, "tzinfo", None) else ts
    end = {"D": ts.normalize() + pd.Timedelta(hours=15, minutes=30),
           "W": ts.normalize() + pd.Timedelta(days=4, hours=15, minutes=30),
           "M": ts.normalize() + pd.offsets.MonthEnd(0) + pd.Timedelta(days=1),
           "H": ts + pd.Timedelta(hours=1)}[tf]
    return df.iloc[:-1] if now < end else df


def structure(d, n=3, keep=12):
    """Confirmed swings -> BOS / CHOCH (a CLOSE beyond the swing) / SWEEP (wick only). Pivot i is known at bar i+n."""
    h, l, c = (d[k].to_numpy(float) for k in ("High", "Low", "Close"))
    sh = sl = None
    trend_, ev = 0, []
    for t in range(2 * n, len(d)):
        i = t - n
        if h[i] > h[i - n:i].max() and h[i] >= h[i + 1:t + 1].max():
            sh = (h[i], i)
        if l[i] < l[i - n:i].min() and l[i] <= l[i + 1:t + 1].min():
            sl = (l[i], i)
        if sh and c[t] > sh[0]:
            ev.append(dict(type="CHOCH" if trend_ < 0 else "BOS", dir=1, idx=t, level=float(sh[0])))
            trend_, sh = 1, None
        elif sl and c[t] < sl[0]:
            ev.append(dict(type="CHOCH" if trend_ > 0 else "BOS", dir=-1, idx=t, level=float(sl[0])))
            trend_, sl = -1, None
        else:
            if sh and h[t] > sh[0]:
                ev.append(dict(type="SWEEP", dir=-1, idx=t, level=float(sh[0])))
            if sl and l[t] < sl[0]:
                ev.append(dict(type="SWEEP", dir=1, idx=t, level=float(sl[0])))
    return dict(trend=trend_, events=ev[-keep:])


RS_N = {"M": 12, "W": 26, "D": 60, "H": 120}


def rel_strength(d, idx_d, tf):
    """Stock return minus Nifty return over the look-back, in % points (None if unavailable)."""
    n = RS_N[tf]
    if idx_d is None or len(d) <= n or len(idx_d) <= n:
        return None
    a = d["Close"].iloc[-1] / d["Close"].iloc[-n - 1] - 1
    b = idx_d["Close"].iloc[-1] / idx_d["Close"].iloc[-n - 1] - 1
    return round(float(a - b) * 100, 1)


def wilson(w, n, z=1.96):
    """Lower bound (%) of the win-rate confidence interval - small samples get a low number."""
    if not n:
        return np.nan
    ph = w / n
    return round((ph + z * z / (2 * n) - z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))) / (1 + z * z / n) * 100, 1)


def zone_strength(z, p=P):
    return round(min(z.legout_atr / 4, 1) * 60 + (p["max_base"] - z.base_len + 1) / p["max_base"] * 15
                 + (25 if z.tests == 0 else 12 if z.tests == 1 else 0), 1)


def confirm(d, z, st, p=P):
    """Confirmation on the LAST CLOSED bar (needs the zone touched within the last 3 bars). Score 0-10."""
    o, h, l, c = (d[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    long_ = z.kind == "DEMAND"
    rg = max(h[-1] - l[-1], 1e-9)
    touched = (l[-3:].min() <= z.proximal) if long_ else (h[-3:].max() >= z.proximal)
    if long_:
        rej = (min(o[-1], c[-1]) - l[-1]) / rg >= .5 or (c[-1] > o[-2] and o[-1] <= c[-2] and c[-2] < o[-2])
        strong = c[-1] > o[-1] and (c[-1] - l[-1]) / rg >= .6
    else:
        rej = (h[-1] - max(o[-1], c[-1])) / rg >= .5 or (c[-1] < o[-2] and o[-1] >= c[-2] and c[-2] > o[-2])
        strong = c[-1] < o[-1] and (h[-1] - c[-1]) / rg >= .6
    ev = [x for x in (st or {}).get("events", []) if x["dir"] == (1 if long_ else -1)
          and x["type"] in ("BOS", "CHOCH") and x["idx"] >= len(d) - 6]
    conf = (4 * bool(rej) + 3 * bool(strong) + 3 * bool(ev)) if touched else 0
    rv = None
    if "Volume" in d.columns and len(d) > 21:
        v = d["Volume"].to_numpy(float)
        rv = round(float(v[-1] / v[-21:-1].mean()), 2) if v[-21:-1].mean() > 0 else None
    flags = ",".join(f for f, ok in (("reject", rej), ("strong-close", strong),
                                    (ev[-1]["type"] if ev else "", bool(ev))) if ok)
    return dict(conf=conf, rv=rv, flags=flags or "-", choch=any(x["type"] == "CHOCH" for x in ev),
                trigger=float(h[-1] if long_ else l[-1]) if conf >= p["conf_min"] else None)


def htf_conflict(z, cmp_, tf, zones, atrs, p=P):
    """Text of a strong opposing higher-timeframe zone that price is inside / close to, else None."""
    long_ = z.kind == "DEMAND"
    for t in HTF_OF[tf]:
        a = atrs.get(t)
        for h in zones.get(t, []):
            if not a or h.kind == z.kind or h.state == "BROKEN" or h.tests > p["max_tests"] \
                    or h.strength < p["conflict_strength"]:
                continue
            gap = (h.proximal - cmp_) / a if long_ else (cmp_ - h.proximal) / a
            if gap <= p["htf_conflict_atr"]:
                return f"{t} {h.pattern} {h.kind.lower()} {tick(h.proximal)}-{tick(h.distal)}"
    return None


# --------------------------------------------------------------------------- #
# Zone life-cycle: replay candles after a zone forms
# --------------------------------------------------------------------------- #
def replay(kind, prox, dist, start, ctx):
    """Walk candles after the zone formed. Returns (touch_indices, broken_index|None).
    BROKEN = a candle CLOSES beyond the distal line. A touch = price enters the zone."""
    o, h, l, c, a, n, idx = ctx
    long_ = kind == "DEMAND"
    touches, broken, inside = [], None, False
    for q in range(start, n):
        if (long_ and c[q] < dist) or (not long_ and c[q] > dist):
            broken = q
            break
        touching = l[q] <= prox if long_ else h[q] >= prox
        if touching and not inside:
            touches.append(q)
        inside = touching
    return touches, broken


def sim_touch(kind, prox, dist, q, ctx, p):
    """"What happened after price hit the zone?"  Limit entry at proximal, SL beyond distal.
    WIN  = reached test_rr x risk first | LOSS = stopped out first
    HELD = zone survived hold_bars but target not reached | OPEN = window not finished yet
    SL is checked before target inside a candle (conservative)."""
    o, h, l, c, a, n, idx = ctx
    long_ = kind == "DEMAND"
    buf = p["sl_buffer_atr"] * _atr_at(a, q)
    sl = dist - buf if long_ else dist + buf
    risk = abs(prox - sl)
    if risk <= 0:
        return "HELD", 0.0
    rr = p["test_rr"]
    cost_r = p.get("cost_pct", 0.0) / 100 * prox / risk      # round-trip costs expressed in R
    tgt = prox + rr * risk if long_ else prox - rr * risk
    last = min(n - 1, q + p["hold_bars"])
    for k in range(q, last + 1):
        if (long_ and l[k] <= sl) or (not long_ and h[k] >= sl):
            return "LOSS", round(-1.0 - cost_r, 2)
        if k > q and ((long_ and h[k] >= tgt) or (not long_ and l[k] <= tgt)):
            return "WIN", round(rr - cost_r, 2)
    r = ((c[last] - prox) if long_ else (prox - c[last])) / risk - cost_r
    return ("HELD" if q + p["hold_bars"] <= n - 1 else "OPEN"), round(float(r), 2)


def build_zone(tf, kind, pattern, prox, dist, formed_i, start, base_len, legout, ctx, p):
    o, h, l, c, a, n, idx = ctx
    touch_i, broken_i = replay(kind, prox, dist, start, ctx)
    touches = []
    for q in touch_i:
        res, r = sim_touch(kind, prox, dist, q, ctx, p)
        touches.append(dict(date=idx[q], result=res, r=r))
    done = [t for t in touches if t["result"] != "OPEN"]
    z = Zone(tf, kind, pattern, float(prox), float(dist), idx[formed_i], base_len, float(legout))
    z.touches = touches
    z.tests = sum(1 for q in touch_i if q < n - p["react_bars"])
    z.wins = sum(t["result"] == "WIN" for t in done)
    z.losses = sum(t["result"] == "LOSS" for t in done)
    z.held = sum(t["result"] == "HELD" for t in done)
    z.closed = len(done)
    z.sum_r = float(sum(t["r"] for t in done))
    if broken_i is not None:
        z.state, z.outcome, z.broken_on = "BROKEN", "BROKEN", idx[broken_i]
    else:
        z.state = "FRESH" if z.tests == 0 else "TESTED"
        if not touches:
            z.outcome = "FRESH"
        elif z.wins > 0:
            z.outcome = "PROFITABLE"
        elif touches[-1]["result"] == "OPEN":
            z.outcome = "TESTING"
        elif touches[-1]["result"] == "LOSS":
            z.outcome = "SWEPT"       # wicked through the SL area but never closed beyond distal
        else:
            z.outcome = "HELD"
    z.strength = zone_strength(z, p)
    return z, broken_i


# --------------------------------------------------------------------------- #
# Zone detection  (base + leg-out, gaps, flips)
# --------------------------------------------------------------------------- #
def find_zones(df, tf, p=P):
    d = df[["Open", "High", "Low", "Close"]].dropna()
    if len(d) < 40:
        return []
    idx = d.index
    o, h, l, c = (d[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    a = atr(d).to_numpy()
    n = len(d)
    body, rng = np.abs(c - o), h - l
    ctx = (o, h, l, c, a, n, idx)
    cands = []  # kind, pattern, prox, dist, formed_i, base_len, legout_atr

    for lo in range(20, n):                      # lo = leg-out candle
        ref = a[lo - 1]
        if np.isnan(ref) or ref <= 0 or rng[lo] <= 0:
            continue
        if body[lo] < p["leg_mult"] * ref or body[lo] / rng[lo] < p["leg_body_ratio"]:
            continue
        base, j = [], lo - 1                     # walk back to collect base candles
        while j >= 2 and len(base) < p["max_base"]:
            if np.isnan(a[j]) or body[j] > p["base_body_atr"] * a[j] or rng[j] > p["base_range_atr"] * a[j]:
                break
            base.append(j)
            j -= 1
        if not base:
            continue
        b_last, b_first = base[0], base[-1]
        li = b_first - 1
        if body[li] < p["legin_atr"] * ref:
            continue                         # leg-in candle
        bs = slice(b_first, b_last + 1)
        base_hi, base_lo = h[bs].max(), l[bs].min()
        body_top = np.maximum(o[bs], c[bs]).max()
        body_bot = np.minimum(o[bs], c[bs]).min()
        legin_down = c[li] < o[li]
        if c[lo] > o[lo]:                        # bullish leg-out -> demand
            if c[lo] <= base_hi:
                continue
            cands.append(("DEMAND", "DBR" if legin_down else "RBR", body_top, base_lo, lo, len(base), body[lo] / ref))
        else:                                    # bearish leg-out -> supply
            if c[lo] >= base_lo:
                continue
            cands.append(("SUPPLY", "DBD" if legin_down else "RBD", body_bot, base_hi, lo, len(base), body[lo] / ref))

    if p["use_gaps"]:
        for i in range(21, n):
            ref = a[i - 1]
            if np.isnan(ref) or ref <= 0:
                continue
            if l[i] - h[i - 1] >= p["gap_atr"] * ref and c[i] > o[i]:
                cands.append(("DEMAND", "GAP", l[i], h[i - 1], i, 1, (c[i] - h[i - 1]) / ref))
            elif l[i - 1] - h[i] >= p["gap_atr"] * ref and c[i] < o[i]:
                cands.append(("SUPPLY", "GAP", h[i], l[i - 1], i, 1, (l[i - 1] - c[i]) / ref))

    zones, seen = [], set()
    for kind, pat, prox, dist, fi, bl, lg in cands:
        key = (kind, round(float(prox), 2), round(float(dist), 2))
        if key in seen:
            continue
        seen.add(key)
        height, ref = abs(prox - dist), a[fi - 1]
        if height <= 0 or height > p["max_zone_atr"] * ref:
            continue
        z, broken_i = build_zone(tf, kind, pat, prox, dist, fi, fi + 1, bl, lg, ctx, p)
        zones.append(z)
        if p["use_flips"] and broken_i is not None and broken_i < n:
            # role reversal: broken demand -> supply (and vice-versa) between the old edges
            fk = "SUPPLY" if kind == "DEMAND" else "DEMAND"
            brk_atr = body[broken_i] / _atr_at(a, broken_i)
            if brk_atr < p["flip_min_break_atr"]:
                continue
            fz, _ = build_zone(tf, fk, "FLIP", dist, prox, broken_i, broken_i + 1, bl, brk_atr, ctx, p)
            if fz.state != "BROKEN":
                zones.append(fz)
    return zones


def zone_status(z, d, a_last, p=P):
    """Live position of price vs an unbroken zone: INSIDE / REACTING / APPROACHING / FAR."""
    last = d["Close"].iloc[-1]
    w = d.iloc[-p["react_bars"]:]
    if z.kind == "DEMAND":
        if last <= z.proximal:
            return "INSIDE", 0.0
        gap = (last - z.proximal) / a_last
        if (w["Low"] <= z.proximal).any() and (last - w["Low"].min()) / a_last >= p["react_atr"] \
                and gap <= p["approach_atr"]:
            return "REACTING", gap
    else:
        if last >= z.proximal:
            return "INSIDE", 0.0
        gap = (z.proximal - last) / a_last
        if (w["High"] >= z.proximal).any() and (w["High"].max() - last) / a_last >= p["react_atr"] \
                and gap <= p["approach_atr"]:
            return "REACTING", gap
    return ("APPROACHING", gap) if gap <= p["approach_atr"] else ("FAR", gap)


def trade_plan(z, cmp_, a_last, opp_zones, p=P):
    buf = p["sl_buffer_atr"] * a_last
    if z.kind == "DEMAND":
        entry = min(cmp_, z.proximal)            # limit at zone; market price if already inside
        sl = z.distal - buf
        risk = entry - sl
        above = sorted(o.proximal for o in opp_zones if o.proximal > entry)
        target = above[0] if above else entry + p["fallback_rr"] * risk
        tgt_src = "zone" if above else f"{p['fallback_rr']:.0f}R"
    else:
        entry = max(cmp_, z.proximal)
        sl = z.distal + buf
        risk = sl - entry
        below = sorted((o.proximal for o in opp_zones if o.proximal < entry), reverse=True)
        target = below[0] if below else entry - p["fallback_rr"] * risk
        tgt_src = "zone" if below else f"{p['fallback_rr']:.0f}R"
    if risk <= 0:
        return None
    rr = abs(target - entry) / risk
    return dict(entry=tick(entry), sl=tick(sl), target=tick(target), tgt_src=tgt_src, rr=round(rr, 2))


def curve_label(d, z, p=P):
    w = d.iloc[-p["curve_lookback"]:]
    lo, hi = w["Low"].min(), w["High"].max()
    pos = 0.5 if hi <= lo else float(np.clip(((z.proximal + z.distal) / 2 - lo) / (hi - lo), 0, 1))
    return "DISCOUNT" if pos <= 0.4 else "PREMIUM" if pos >= 0.6 else "MID"


# --------------------------------------------------------------------------- #
# Top-down logic + scoring
# --------------------------------------------------------------------------- #
def market_bias(idx_frames):
    tw, td = trend(idx_frames.get("W")), trend(idx_frames.get("D"))
    if tw == "UP" and td != "DOWN":
        return "BULLISH", tw, td
    if tw == "DOWN" and td != "UP":
        return "BEARISH", tw, td
    return "NEUTRAL", tw, td


def score_row(z, conf_tfs, struct_ok, market_ok, rr, curve_ok, cf, rs_ok, p=P):
    """Transparent 0-100 score. Returns (score, 'component pts/max; ...')."""
    proven = z.closed >= p["proven_min_closed"] and z.wins > 0 and z.losses == 0
    rv = cf["rv"]
    parts = [
        ("explosive", min(z.legout_atr / (2 * p["leg_mult"]), 1) * 15, 15),
        ("base", (p["max_base"] - z.base_len + 1) / p["max_base"] * 5, 5),
        ("fresh", 10 if z.tests == 0 else 7 if proven else 3, 10),
        ("htf_zone", min(sum({"M": 8, "W": 5, "D": 2}.get(t, 0) for t in conf_tfs), 15), 15),
        ("structure", 10 if struct_ok else 0, 10),
        ("market", 5 if market_ok else 0, 5),
        ("rr", min(rr / 3, 1) * 10, 10),
        ("curve", 5 if curve_ok else 0, 5),
        ("confirm", cf["conf"] / 10 * 15, 15),
        ("volume", 0 if rv is None else 5 if rv >= 1.5 else 3.5 if rv >= 1.2 else 2 if rv >= 1 else 0, 5),
        ("rel_str", 5 if rs_ok else 0, 5),
    ]
    return round(sum(x[1] for x in parts), 1), "; ".join(f"{n} {round(v, 1)}/{m}" for n, v, m in parts)


def grade(s):
    return "A" if s >= 75 else "B" if s >= 60 else "C"


def scan_symbol(sym, frames, bias, scan_tfs, mode, p, min_rr, idx_frames=None):
    """Returns (setup_rows, history_rows, touch_rows). Frames must contain CLOSED candles only."""
    idx_frames = idx_frames or {}
    zones = {tf: find_zones(df, tf, p) for tf, df in frames.items() if df is not None and len(df) >= 40}
    trends = {tf: trend(df) for tf, df in frames.items() if df is not None}
    structs = {tf: structure(df, p["swing_n"]) for tf, df in frames.items()
               if df is not None and len(df) >= 2 * p["swing_n"] + 2}
    atrs = {tf: float(atr(df).iloc[-1]) for tf, df in frames.items() if df is not None and len(df) > 15}
    name = sym.replace(".NS", "")
    setups, hist, touch_rows = [], [], []
    for tf in scan_tfs:
        d = frames.get(tf)
        a_last = atrs.get(tf)
        if d is None or tf not in zones or not a_last or np.isnan(a_last) or a_last <= 0:
            continue
        cmp_ = float(d["Close"].iloc[-1])
        asof = str(d.index[-1])[:16]
        rs = rel_strength(d, idx_frames.get(tf), tf)
        for z in zones[tf]:
            live = "BROKEN" if z.state == "BROKEN" else zone_status(z, d, a_last, p)[0]
            long_ = z.kind == "DEMAND"
            last_touch = z.touches[-1]["result"] if z.touches else "-"
            hist.append({
                "Symbol": name, "TF": tf, "Dir": "LONG" if long_ else "SHORT", "Pattern": z.pattern,
                "Zone(prox-dist)": f"{tick(z.proximal)}-{tick(z.distal)}", "Formed": str(z.formed)[:10],
                "Lifecycle": z.state, "Outcome": z.outcome, "Live": live, "Strength": z.strength,
                "Touches": len(z.touches), "Wins": z.wins, "Losses": z.losses, "Held": z.held,
                "WinRate%": z.win_rate, "AvgR": z.avg_r, "Closed": z.closed, "SumR": round(z.sum_r, 2),
                "LastTouch": last_touch, "BrokenOn": str(z.broken_on)[:10] if z.broken_on is not None else "-",
                "CMP": round(cmp_, 2), "Dist%": round(abs(cmp_ - z.proximal) / cmp_ * 100, 2),
            })
            for t in z.touches:
                touch_rows.append(dict(Symbol=name, TF=tf, Pattern=z.pattern, Dir="LONG" if long_ else "SHORT",
                                       Date=t["date"], Result=t["result"], R=t["r"]))
            if z.state == "BROKEN" or live == "FAR" or z.tests > p["max_tests"]:
                continue
            htfs = [t for t in HTF_OF[tf] if t in zones]
            conf = [t for t in htfs if any(h.kind == z.kind and h.state != "BROKEN" and overlap(z, h, a_last)
                                           for h in zones[t])]
            parent = htfs[0] if htfs else tf
            dirn = 1 if long_ else -1
            ptrend = structs.get(parent, {}).get("trend", 0)       # BOS/CHOCH trend of the parent timeframe
            kind = "continuation" if ptrend == dirn else "reversal" if ptrend == -dirn else "neutral"
            struct_ok = ptrend == dirn
            market_ok = bias == "NEUTRAL" or (bias == "BULLISH") == long_
            if mode == "topdown" and not (market_ok and (struct_ok or conf)):
                continue
            opp = [o for t in zones for o in zones[t] if o.kind != z.kind and o.state != "BROKEN"]
            plan = trade_plan(z, cmp_, a_last, opp, p)
            if not plan or plan["rr"] < min_rr:
                continue
            curve = curve_label(d, z, p)
            curve_ok = curve == ("DISCOUNT" if long_ else "PREMIUM")
            cf = confirm(d, z, structs.get(tf), p)
            rs_ok = rs is not None and (rs > 0 if long_ else rs < 0)
            sc, why = score_row(z, conf, struct_ok, market_ok, plan["rr"], curve_ok, cf, rs_ok, p)
            conflict = htf_conflict(z, cmp_, tf, zones, atrs, p)
            notes = []
            if conflict:
                sig = "WAIT"
                notes.append(f"strong opposing HTF zone: {conflict}")
            elif kind == "reversal" and not (p["countertrend"] and cf["conf"] >= 7 and cf["choch"] and plan["rr"] >= 3):
                sig = "WATCH"
                notes.append("against the higher-timeframe trend: needs countertrend mode + CHOCH + 3R")
            elif live in ("INSIDE", "REACTING") and cf["conf"] >= p["conf_min"] and sc >= p["min_score"]:
                sig = "SETUP"
            else:
                sig = "WATCH"
                notes.append("awaiting confirmation candle" if cf["conf"] < p["conf_min"] else f"score below {p['min_score']}")
            risk_ps = abs(plan["entry"] - plan["sl"])
            qty = int((p["capital"] * p["risk_pct"] / 100) // risk_ps) if risk_ps > 0 else 0
            setups.append({
                "Symbol": name, "TF": tf, "Dir": "LONG" if long_ else "SHORT", "Signal": sig, "Status": live,
                "Type": kind, "Pattern": z.pattern, "Zone(prox-dist)": f"{tick(z.proximal)}-{tick(z.distal)}",
                "CMP": round(cmp_, 2), "Dist%": round(abs(cmp_ - z.proximal) / cmp_ * 100, 2),
                "Entry": plan["entry"], "Trigger": tick(cf["trigger"]) if cf["trigger"] else None,
                "SL": plan["sl"], "Target": plan["target"], "T.src": plan["tgt_src"], "RR": plan["rr"],
                "Qty": qty, "MaxLoss": round(qty * risk_ps, 2),
                "Conf": cf["conf"], "ConfFlags": cf["flags"], "RelVol": cf["rv"], "RS%": rs,
                "HTF-conf": ",".join(conf) or "-", "Fresh": "Y" if z.tests == 0 else f"N({z.tests})",
                "Strength": z.strength, "Outcome": z.outcome, "Touches": len(z.touches),
                "WinRate%": z.win_rate, "AvgR": z.avg_r, "Curve": curve,
                "HTF-trend": f"{parent}:{trends.get(parent, 'NA')}/struct {ptrend:+d}",
                "Formed": str(z.formed)[:10], "AsOf": asof, "Score": sc, "Grade": grade(sc),
                "Why": "; ".join(notes) or "confirmed on last closed bar, all filters passed", "ScoreWhy": why,
            })
    return setups, hist, touch_rows


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def _extract(raw, sym):
    if raw is None or raw.empty:
        return None
    try:
        if isinstance(raw.columns, pd.MultiIndex):
            if sym in raw.columns.get_level_values(0):
                df = raw[sym]
            elif sym in raw.columns.get_level_values(1):
                df = raw.xs(sym, axis=1, level=1)
            else:
                return None
        else:
            df = raw
        cols = [c for c in ("Open", "High", "Low", "Close", "Volume") if c in df.columns]
        df = df[cols].dropna(subset=["Open", "High", "Low", "Close"])
        return df if len(df) else None
    except Exception:
        return None


def download(symbols, interval, period, chunk=40):
    import yfinance as yf  # imported lazily so the logic can be tested offline
    out = {}
    for i in range(0, len(symbols), chunk):
        part = symbols[i:i + chunk]
        raw = None
        for attempt in range(3):                 # Yahoo often fails or returns partial data - retry
            try:
                raw = yf.download(part, interval=interval, period=period, group_by="ticker",
                                  auto_adjust=False, threads=True, progress=False)
                if raw is not None and not raw.empty:
                    break
            except Exception:
                pass
            time.sleep(1.5 * (attempt + 1))
        for s in part:
            out[s] = _extract(raw, s)
    return out


def norm(sym):
    s = sym.strip().upper()
    return s if (s.startswith("^") or "." in s) else s + ".NS"


def parse_symbols(text):
    return [s for s in re.split(r"[,\s]+", text.upper()) if s and not s.startswith("#")]


DATA_NOTE = {
    "yahoo": "Data: Yahoo Finance - DELAYED (~15 min), free, can have gaps. Not live.",
    "csv": "Data: your CSV files - exactly as fresh as the files.",
    "dhan": "Data: Dhan REST candles - completed historical/intraday candles, not a tick feed.",
}


def _resample(d, tf):
    if tf == "D":
        return d
    rule, kw = ("W-MON", dict(label="left", closed="left")) if tf == "W" else ("MS", {})
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    return d.resample(rule, **kw).agg({k: v for k, v in agg.items() if k in d.columns}).dropna(subset=["Close"])


def csv_loader(folder):
    """data/<SYMBOL>_D.csv (+ <SYMBOL>_60.csv for 1H); columns date,open,high,low,close,volume. Nifty = NSEI_D.csv."""
    import os

    def load(syms, tf):
        out = {}
        for s in syms:
            f = os.path.join(folder, f"{s.replace('.NS', '').replace('^', '')}_{'60' if tf == 'H' else 'D'}.csv")
            try:
                d = pd.read_csv(f, parse_dates=[0], index_col=0)
                d.columns = [c.strip().title() for c in d.columns]
                out[s] = _resample(d.sort_index(), "D" if tf == "H" else tf)
            except Exception:
                out[s] = None
        return out
    return load


def dhan_loader():
    """Uses the Dhan adapter of the FastAPI project (scanner/data.py). Token only via DHAN_ACCESS_TOKEN env var."""
    from scanner.data import DhanProvider
    pv = DhanProvider()

    def load(syms, tf):
        out = {}
        for s in syms:
            try:
                d = pv.history("NIFTY 50" if s == INDEX_SYMBOL else s.replace(".NS", ""), "60" if tf == "H" else "D")
                d.columns = [c.title() for c in d.columns]
                out[s] = _resample(d, "D" if tf == "H" else tf)
            except Exception:
                out[s] = None
        return out
    return load


def make_loader(source, data_dir="data"):
    return {"yahoo": None, "csv": csv_loader(data_dir) if source == "csv" else None,
            "dhan": dhan_loader() if source == "dhan" else None}[source]


# --------------------------------------------------------------------------- #
# One call = scan many stocks (used by both the app and the CLI)
# --------------------------------------------------------------------------- #
def run_scan(symbols, scan_tfs, mode="topdown", p=P, min_rr=2.0, loader=None, progress=None, source="yahoo"):
    """symbols: tickers (with .NS). loader(list_of_symbols, tf) -> {symbol: DataFrame}."""
    loader = loader or (lambda syms, tf: download(syms, **TF_CONFIG[tf]))
    need = {"D", "W"}
    for t in scan_tfs:
        need |= {t, *HTF_OF[t]}
    need = sorted(need, key=TF_ORDER.index)
    full = list(symbols) + [INDEX_SYMBOL]
    data = {}
    for k, tf in enumerate(need):
        if progress:
            progress(k / (len(need) + 1) * 0.5, f"Downloading {tf} candles for {len(symbols)} stocks ...")
        raw = loader(full, tf) or {}
        data[tf] = {s: drop_open_bar(df, tf) for s, df in raw.items()}   # never decide on a forming candle
    idx = {tf: data[tf].get(INDEX_SYMBOL) for tf in need}
    bias, tw, td = market_bias({tf: idx.get(tf) for tf in ("D", "W")})

    setups, hist, touches, missing, htf_missing = [], [], [], [], []
    for i, s in enumerate(symbols):
        name = s.replace(".NS", "")
        if progress:
            progress(0.5 + (i + 1) / len(symbols) * 0.5, f"Scanning {name} ({i + 1}/{len(symbols)})")
        frames = {tf: data[tf].get(s) for tf in need}
        if frames.get("D") is None:
            missing.append(name)
            continue
        lost = [tf for tf in need if frames.get(tf) is None]
        if lost:
            htf_missing.append(f"{name}:{''.join(lost)}")
        su, hi, to = scan_symbol(s, frames, bias, scan_tfs, mode, p, min_rr, idx)
        setups += su
        hist += hi
        touches += to
    setups = pd.DataFrame(setups)
    if not setups.empty:
        order = {"SETUP": 0, "WATCH": 1, "WAIT": 2}
        setups = (setups.assign(_o=setups["Signal"].map(order))
                  .sort_values(["_o", "Score", "RR"], ascending=[True, False, False])
                  .drop(columns="_o").reset_index(drop=True))
    return dict(setups=setups, history=pd.DataFrame(hist), touches=pd.DataFrame(touches), bias=bias,
                weekly=tw, daily=td, missing=missing, htf_missing=htf_missing, need=need, symbols=full,
                scan_tfs=list(scan_tfs), source=source, time=pd.Timestamp.now().strftime("%d-%b-%Y %H:%M:%S"))


def pattern_stats(hist, touches=None):
    """Which TF/pattern breaks most and pays best. Touch results are net of costs; Wilson% is the
    pessimistic win-rate; older-vs-recent shows whether the edge is stable (recent = latest 30% of touches)."""
    if hist is None or hist.empty:
        return pd.DataFrame()
    g = hist.groupby(["TF", "Pattern"])
    out = g.agg(Zones=("Symbol", "size"), Broken=("Lifecycle", lambda s: (s == "BROKEN").sum()),
                Profitable=("Outcome", lambda s: (s == "PROFITABLE").sum())).reset_index()
    out["Break%"] = (out["Broken"] / out["Zones"] * 100).round(1)
    out["Profitable%"] = (out["Profitable"] / out["Zones"] * 100).round(1)
    cols = ["Closed", "Wins", "WinRate%", "Wilson%", "AvgR", "AvgR_older", "AvgR_recent", "N_recent"]
    if touches is None or touches.empty:
        return out.assign(Closed=0, Wins=0)
    t = touches[touches["Result"] != "OPEN"].copy()
    if t.empty:
        return out.assign(Closed=0, Wins=0)
    t["Date"] = pd.to_datetime(t["Date"], utc=True)
    t["Win"] = t["Result"] == "WIN"
    cut = t["Date"].quantile(0.7)
    k = ["TF", "Pattern"]
    a = t.groupby(k).agg(Closed=("Win", "size"), Wins=("Win", "sum"), AvgR=("R", "mean")).reset_index()
    a["WinRate%"] = (a["Wins"] / a["Closed"] * 100).round(1)
    a["Wilson%"] = [wilson(w, n) for w, n in zip(a["Wins"], a["Closed"])]
    a["AvgR"] = a["AvgR"].round(2)
    old = t[t["Date"] <= cut].groupby(k)["R"].mean().round(2).rename("AvgR_older").reset_index()
    rec = t[t["Date"] > cut].groupby(k).agg(AvgR_recent=("R", "mean"), N_recent=("R", "size")).round(2).reset_index()
    out = out.merge(a, on=k, how="left").merge(old, on=k, how="left").merge(rec, on=k, how="left")
    out[["Closed", "Wins"]] = out[["Closed", "Wins"]].fillna(0).astype(int)
    return out[[c for c in out.columns if c not in cols] + [c for c in cols if c in out.columns]]


# --------------------------------------------------------------------------- #
# Streamlit app
# --------------------------------------------------------------------------- #
def run_ui():
    import streamlit as st

    st.set_page_config(page_title="Zone Scanner 3.0", page_icon="📊", layout="wide")
    st.title("📊 Zone Scanner 3.0 - Supply & Demand (top-down)")

    @st.cache_data(ttl=300, show_spinner=False)
    def cached_load(symbols, tf, source, folder):
        ld = make_loader(source, folder)
        return ld(list(symbols), tf) if ld else download(list(symbols), **TF_CONFIG[tf])

    def loader(syms, tf):
        return cached_load(tuple(syms), tf, src, data_dir)

    # ---------------- sidebar ---------------- #
    with st.sidebar:
        st.header("Stocks")
        uni = st.selectbox("Universe", ["Nifty 50", "Nifty Next 50", "Nifty 50 + Next 50", "Custom only"])
        base = {"Nifty 50": NIFTY50, "Nifty Next 50": NEXT50,
                "Nifty 50 + Next 50": NIFTY50 + NEXT50, "Custom only": []}[uni]
        picked = st.multiselect("Stocks to scan (remove any you don't want)", base, default=base, key=f"pick_{uni}")
        extra = st.text_area("Add more symbols (comma / space / new line, no .NS)", placeholder="PAYTM, IDEA, M&M")
        up = st.file_uploader("...or upload a .txt list (one symbol per line)", type=["txt"])
        extra_syms = parse_symbols(extra) + (parse_symbols(up.getvalue().decode("utf-8", "ignore")) if up else [])
        symbols = [norm(s) for s in dict.fromkeys(picked + extra_syms)]
        st.caption(f"{len(symbols)} stocks selected")

        st.header("Scan settings")
        tfs = st.multiselect("Timeframes to scan", list("MWDH"), default=["D", "W"],
                             format_func=lambda t: {"M": "Monthly", "W": "Weekly", "D": "Daily", "H": "1 Hour"}[t])
        mode = st.radio("Mode", ["topdown", "standard"], horizontal=True,
                        help="topdown = market bias + higher-TF trend/confluence filter; standard = all valid zones")
        min_rr = st.slider("Min RR", 1.0, 5.0, 2.0, 0.5)
        max_tests = st.slider("Max retests allowed", 0, 5, 1)
        use_gaps = st.checkbox("Include gap zones", True)
        use_flips = st.checkbox("Include flip zones (broken -> opposite)", True)
        test_rr = st.slider("Backtest target (x risk) for zone win-rate", 1.0, 5.0, 2.0, 0.5)
        st.header("Risk & data")
        capital = st.number_input("Capital (Rs)", 10000, 100000000, 100000, 10000)
        risk_pct = st.number_input("Risk per trade (%)", 0.1, 5.0, 1.0, 0.1)
        cost_pct = st.number_input("Round-trip cost (%)", 0.0, 2.0, 0.36, 0.02,
                                   help="STT + brokerage + charges + slippage, applied to every replayed touch")
        min_score = st.slider("Min score for SETUP", 40, 90, 60, 5)
        countertrend = st.checkbox("Advanced: allow countertrend (reversal) setups")
        src = st.selectbox("Data source", ["yahoo", "csv", "dhan"], help="yahoo = delayed; csv/dhan need setup")
        data_dir = st.text_input("CSV folder", "data", disabled=src != "csv")

        st.header("Refresh")
        go_scan = st.button("🔄 Refresh & Scan", type="primary", use_container_width=True,
                            help="Clears cached prices, downloads fresh candles for every selected stock and rescans")
        auto = st.checkbox("Auto-refresh")
        mins = st.number_input("every (minutes)", 1, 240, 15, disabled=not auto)

    if st.session_state.pop("_auto_due", False):
        go_scan = True

    # ---------------- scan ---------------- #
    if go_scan or "res" not in st.session_state:
        if not symbols or not tfs:
            st.warning("Select at least one stock and one timeframe.")
            st.stop()
        if go_scan:
            st.cache_data.clear()
        p = dict(P, max_tests=max_tests, use_gaps=use_gaps, use_flips=use_flips, test_rr=test_rr, capital=float(capital),
                 risk_pct=risk_pct, cost_pct=cost_pct, min_score=min_score, countertrend=countertrend)
        bar = st.progress(0.0, text="Starting ...")
        try:
            st.session_state["res"] = run_scan(symbols, tfs, mode, p, min_rr, loader=loader,
                                               progress=lambda f, t: bar.progress(min(f, 1.0), text=t))
            st.session_state["p"] = p
        except Exception as e:  # network / yfinance problems
            bar.empty()
            st.error(f"Scan failed: {e}")
            st.stop()
        bar.empty()

    res = st.session_state["res"]
    setups, hist = res["setups"], res["history"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Market bias (Nifty 50)", res["bias"], f"W:{res['weekly']} | D:{res['daily']}", delta_color="off")
    c2.metric("Setups", 0 if setups.empty else len(setups))
    c3.metric("Zones analysed", len(hist))
    c4.metric("Last scan", res["time"][-8:], res["time"][:11], delta_color="off")
    st.caption(DATA_NOTE[res["source"]] + " Rows show the last CLOSED candle (AsOf column); forming candles are ignored.")
    if res["htf_missing"]:
        st.warning("Higher-timeframe data missing (confluence/structure reduced) for: " + ", ".join(res["htf_missing"][:15]))
    if res["missing"]:
        st.caption("No data for: " + ", ".join(res["missing"]) + " (renamed / delisted / Yahoo gap)")

    t_set, t_hist, t_stat, t_chart = st.tabs(["🎯 Setups", "📜 Zone history (break / profit)",
                                              "📈 Pattern stats", "🕯 Chart"])

    with t_set:
        if setups.empty:
            st.info("No setups matched. Try mode = standard, lower Min RR, or add the Weekly timeframe.")
        else:
            f1, f2, f3, f4 = st.columns(4)
            dir_f = f1.selectbox("Direction", ["Both", "LONG", "SHORT"])
            st_f = f2.multiselect("Status", ["INSIDE", "REACTING", "APPROACHING"],
                                  default=["INSIDE", "REACTING", "APPROACHING"])
            gr_f = f3.multiselect("Grade", ["A", "B", "C"], default=["A", "B", "C"])
            fresh_only = f4.checkbox("Fresh zones only")
            sig_f = st.multiselect("Signal", ["SETUP", "WATCH", "WAIT"], default=["SETUP", "WATCH"],
                                   help="SETUP = confirmed + all filters | WATCH = zone valid, waiting | WAIT = HTF conflict")
            v = setups[setups["Status"].isin(st_f) & setups["Grade"].isin(gr_f) & setups["Signal"].isin(sig_f)]
            if dir_f != "Both":
                v = v[v["Dir"] == dir_f]
            if fresh_only:
                v = v[v["Fresh"] == "Y"]
            st.dataframe(v, use_container_width=True, hide_index=True)
            st.download_button("⬇ Download setups CSV", v.to_csv(index=False), "zone_setups.csv", "text/csv")
            st.caption("Entry = zone proximal (limit) or CMP if already inside | SL = beyond distal + buffer | "
                       "Outcome/WinRate/AvgR = how this zone behaved on earlier touches")

    with t_hist:
        if hist.empty:
            st.info("Nothing to show yet.")
        else:
            h1, h2, h3, h4 = st.columns(4)
            oc = h1.multiselect("Outcome", sorted(hist["Outcome"].unique()), default=sorted(hist["Outcome"].unique()))
            kd = h2.selectbox("Side", ["Both", "LONG", "SHORT"], key="hk")
            tfh = h3.multiselect("TF", sorted(hist["TF"].unique()), default=sorted(hist["TF"].unique()))
            q = h4.text_input("Symbol contains").upper()
            v = hist[hist["Outcome"].isin(oc) & hist["TF"].isin(tfh)]
            if kd != "Both":
                v = v[v["Dir"] == kd]
            if q:
                v = v[v["Symbol"].str.contains(q, regex=False)]
            st.dataframe(v.drop(columns=["Closed", "SumR"]), use_container_width=True, hide_index=True)
            st.download_button("⬇ Download zone history CSV", v.to_csv(index=False), "zone_history.csv", "text/csv")
            st.caption("BROKEN = a candle closed beyond the distal line | PROFITABLE = at least one touch reached "
                       "the backtest target before the SL | HELD = zone survived but no target | SWEPT = wicked "
                       "through the SL area but never closed beyond | TESTING = price is in the zone now")

    with t_stat:
        ps = pattern_stats(hist, res["touches"])
        if ps.empty:
            st.info("Nothing to show yet.")
        else:
            st.dataframe(ps, use_container_width=True, hide_index=True)
            tot_c = int(ps["Closed"].sum())
            if tot_c:
                st.caption(f"All zones: {tot_c} closed touches | win-rate "
                           f"{ps['Wins'].sum() / tot_c * 100:.1f}% (target {st.session_state['p']['test_rr']}R)")

    with t_chart:
        cc1, cc2, cc3, cc4 = st.columns(4)
        names = [s.replace(".NS", "") for s in res["symbols"] if s != INDEX_SYMBOL and s.replace(".NS", "") not in res["missing"]]
        sym = cc1.selectbox("Stock", names)
        ctf = cc2.selectbox("Timeframe", res["need"], index=res["need"].index("D") if "D" in res["need"] else 0)
        bars = cc3.slider("Candles", 60, 500, 200, 20)
        show_broken = cc4.checkbox("Show broken zones")
        if sym:
            plot_chart(st, sym, ctf, bars, show_broken, res, loader)

    if auto:   # non-blocking: the browser reloads the page (data cache lasts 5 min)
        import streamlit.components.v1 as components
        components.html(f"<script>setTimeout(()=>window.parent.location.reload(), {int(mins) * 60000});</script>", height=0)


def plot_chart(st, sym, tf, bars, show_broken, res, loader):
    import plotly.graph_objects as go
    df = loader(res["symbols"], tf).get(sym + ".NS") if sym + ".NS" in res["symbols"] else loader(res["symbols"], tf).get(sym)
    if df is None or len(df) < 40:
        st.warning("Not enough data.")
        return
    df = drop_open_bar(df, tf)
    zones = find_zones(df, tf, st.session_state["p"])
    d = df.iloc[-bars:]
    fmt = "%d-%b-%y %H:%M" if tf == "H" else "%d-%b-%y"
    labels = list(d.index.strftime(fmt))
    pos = {t: lab for t, lab in zip(d.index, labels)}
    fig = go.Figure(go.Candlestick(x=labels, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"],
                                   name=sym, increasing_line_color="#26a69a", decreasing_line_color="#ef5350"))
    for z in zones:
        end_t = z.broken_on if z.broken_on is not None else d.index[-1]
        if end_t < d.index[0] or (z.state == "BROKEN" and not show_broken):
            continue
        x0 = pos.get(z.formed, labels[0]) if z.formed >= d.index[0] else labels[0]
        x1 = pos.get(end_t, labels[-1])
        base_col = "0,170,90" if z.kind == "DEMAND" else "220,50,50"
        if z.state == "BROKEN":
            fill, line = "rgba(130,130,130,0.12)", dict(color="gray", width=1, dash="dash")
        else:
            fill = f"rgba({base_col},{0.28 if z.state == 'FRESH' else 0.15})"
            line = dict(color=f"rgb({base_col})", width=1, dash="dot" if z.pattern == "FLIP" else "solid")
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=min(z.proximal, z.distal), y1=max(z.proximal, z.distal),
                      fillcolor=fill, line=line, layer="below")
        fig.add_annotation(x=x0, y=max(z.proximal, z.distal), xanchor="left", yanchor="bottom", showarrow=False,
                           font=dict(size=9, color="gray"),
                           text=f"{z.pattern} {z.outcome}" + (f" {z.win_rate:.0f}%" if z.closed else ""))
    if not res["setups"].empty:      # draw the plan of the best setup on this stock / timeframe
        m = res["setups"][(res["setups"]["Symbol"] == sym) & (res["setups"]["TF"] == tf)].head(1)
        for _, r in m.iterrows():
            for lab, col, key in (("entry", "#6c8cff", "Entry"), ("SL", "#e0a030", "SL"), ("target", "#26a69a", "Target")):
                fig.add_hline(y=float(r[key]), line=dict(color=col, width=1, dash="dash"), annotation_text=lab,
                              annotation_position="right")
    fig.update_layout(height=620, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=30, b=10),
                      title=f"{sym} - {tf}  (solid = fresh, light = tested, grey dashed = broken, dotted = flip)")
    fig.update_xaxes(type="category", nticks=10)
    st.plotly_chart(fig, use_container_width=True)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def cli(argv=None):
    ap = argparse.ArgumentParser(description="NSE demand/supply zone scanner 3.0 (top-down)")
    ap.add_argument("--symbols", nargs="*", help="symbols without .NS")
    ap.add_argument("--symbols-file", help="text file, one symbol per line")
    ap.add_argument("--tf", default="D,W", help="timeframes to scan: any of M,W,D,H (default D,W)")
    ap.add_argument("--mode", choices=["topdown", "standard"], default="topdown")
    ap.add_argument("--status", default="APPROACHING,REACTING,INSIDE")
    ap.add_argument("--dir", choices=["both", "long", "short"], default="both")
    ap.add_argument("--min-rr", type=float, default=2.0)
    ap.add_argument("--max-tests", type=int, default=P["max_tests"])
    ap.add_argument("--test-rr", type=float, default=P["test_rr"], help="backtest target (x risk)")
    ap.add_argument("--no-gaps", action="store_true")
    ap.add_argument("--no-flips", action="store_true")
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--out", default="zone_scan.csv")
    ap.add_argument("--history-out", default="zone_history.csv")
    ap.add_argument("--signal", default="SETUP,WATCH", help="SETUP,WATCH,WAIT (default SETUP,WATCH)")
    ap.add_argument("--source", choices=["yahoo", "csv", "dhan"], default="yahoo")
    ap.add_argument("--data-dir", default="data", help="folder for --source csv")
    ap.add_argument("--capital", type=float, default=P["capital"])
    ap.add_argument("--risk", type=float, default=P["risk_pct"], help="risk per trade, percent of capital")
    ap.add_argument("--cost", type=float, default=P["cost_pct"], help="round-trip cost percent used in replays")
    ap.add_argument("--min-score", type=float, default=P["min_score"])
    ap.add_argument("--countertrend", action="store_true", help="allow reversal setups (stricter confirmation)")
    args = ap.parse_args(argv)

    p = dict(P, max_tests=args.max_tests, test_rr=args.test_rr, use_gaps=not args.no_gaps, use_flips=not args.no_flips,
             capital=args.capital, risk_pct=args.risk, cost_pct=args.cost, min_score=args.min_score,
             countertrend=args.countertrend)
    if args.symbols_file:
        with open(args.symbols_file) as f:
            syms = [x.strip() for x in f if x.strip() and not x.startswith("#")]
    else:
        syms = args.symbols or NIFTY50
    syms = [norm(s) for s in syms]
    scan_tfs = [t.strip().upper() for t in args.tf.split(",") if t.strip()]
    bad = [t for t in scan_tfs if t not in TF_CONFIG]
    if bad:
        sys.exit(f"Unknown timeframe(s): {bad}. Use M, W, D, H")

    res = run_scan(syms, scan_tfs, args.mode, p, args.min_rr, loader=make_loader(args.source, args.data_dir),
                   progress=lambda f, t: print(f"\r{t:<70}", end="", flush=True), source=args.source)
    print()
    print(f"\nMARKET BIAS (Nifty 50): {res['bias']}   [weekly: {res['weekly']} | daily: {res['daily']}]")
    print(DATA_NOTE[res["source"]])
    if res["htf_missing"]:
        print("Higher-timeframe data missing for: " + ", ".join(res["htf_missing"][:15]))
    if res["missing"]:
        print(f"No data for: {', '.join(res['missing'])}")
    hist = res["history"]
    if not hist.empty:
        hist.to_csv(args.history_out, index=False)
        print(f"Zone history ({len(hist)} zones incl. broken/profitable) saved to {args.history_out}")
        print("\nPATTERN STATS\n" + pattern_stats(hist, res["touches"]).to_string(index=False))

    s = res["setups"]
    if s.empty:
        print("\nNo setups matched. Try --mode standard, lower --min-rr, or add --tf W.")
        return
    s = s[s["Status"].isin([x.strip().upper() for x in args.status.split(",")])]
    s = s[s["Signal"].isin([x.strip().upper() for x in args.signal.split(",")])]
    if args.dir != "both":
        s = s[s["Dir"] == args.dir.upper()]
    s.to_csv(args.out, index=False)
    pd.set_option("display.width", 280)
    pd.set_option("display.max_columns", 40)
    print(f"\n{len(s)} setups (top {min(args.top, len(s))} by score) - saved to {args.out}\n")
    print(s.head(args.top).to_string(index=False))


def _in_streamlit():
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        try:
            return get_script_run_ctx(suppress_warning=True) is not None
        except TypeError:
            return get_script_run_ctx() is not None
    except Exception:
        return False


if __name__ == "__main__":
    if _in_streamlit():
        run_ui()
    else:
        cli()
