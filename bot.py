"""CRT Spotter: detects CRT setups on 4H / 1D / 1W and alerts via Telegram."""
import json, os, sys, time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

# name: (Yahoo ticker, price decimals, session)
SYMBOLS = {
    "EUR/USD": ("EURUSD=X", 5, "ny"), "GBP/USD": ("GBPUSD=X", 5, "ny"),
    "USD/JPY": ("JPY=X", 3, "ny"),    "GBP/JPY": ("GBPJPY=X", 3, "ny"),
    "AUD/USD": ("AUDUSD=X", 5, "ny"), "NZD/USD": ("NZDUSD=X", 5, "ny"),
    "USD/CHF": ("CHF=X", 5, "ny"),
    "USD/CAD": ("CAD=X", 5, "ny"),    "EUR/JPY": ("EURJPY=X", 3, "ny"),
    "EUR/GBP": ("EURGBP=X", 5, "ny"), "AUD/JPY": ("AUDJPY=X", 3, "ny"),
    "GBP/AUD": ("GBPAUD=X", 5, "ny"), "NZD/CHF": ("NZDCHF=X", 5, "ny"),
    "XAU/USD": ("GC=F", 2, "ny"),      # COMEX gold futures, not spot
    "BTC/USD": ("BTC-USD", 2, "utc"), "ETH/USD": ("ETH-USD", 2, "utc"),
    "NASDAQ": ("NQ=F", 2, "ny"),      "JP225": ("NIY=F", 0, "ny"),
    "DOW JONES": ("YM=F", 0, "ny"),   "USOIL": ("CL=F", 2, "ny"),
}
TIMEFRAMES = {"4H": ("4h", timedelta(hours=4)), "1D": ("1D", timedelta(days=1)),
              "1W": ("W-SUN", timedelta(days=7))}
# fewer 1H bars than this means the feed has a hole: skip the candle
MIN_BARS = {"4H": 3, "1D": 18, "1W": 80}
GRACE = timedelta(seconds=5)          # Deriv (live data)
YAHOO_GRACE = timedelta(minutes=2)    # fallback feed
FUTURES_GRACE = timedelta(minutes=15) # free futures data is delayed
MAX_AGE = timedelta(hours=12)        # don't send old setups
MAX_REACH = 0.60      # candle 2 must not reach this far across candle 1
LOOKBACK = 50         # candles searched for key levels
RECENT = 10           # "previous" high/low is this recent; "old" is further back
HISTORY = Path("history.json")
LOCAL_TZ = ZoneInfo(os.getenv("LOCAL_TZ", "Africa/Lagos"))
NY = ZoneInfo("America/New_York")


def to_session(index, session):
    """Naive 'session time'. For 'ny', 17:00 New York becomes 00:00."""
    if session == "utc":
        return index.tz_convert("UTC").tz_localize(None)
    return index.tz_convert(NY).tz_localize(None) + pd.Timedelta(hours=7)


def session_to_utc(ts, session):
    if session == "utc":
        return ts.replace(tzinfo=timezone.utc)
    return (ts - timedelta(hours=7)).replace(tzinfo=NY).astimezone(timezone.utc)


def build_candles(hourly, timeframe, session, now, grace=GRACE):
    """Turn 1H bars into CLOSED candles (grace=None: include the forming one)."""
    rule, length = TIMEFRAMES[timeframe]
    df = hourly.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    df.index = to_session(df.index, session)
    df = df.sort_index()
    if timeframe == "1W":
        key = df.index.normalize() - pd.to_timedelta(df.index.day_of_week, unit="D")
    else:
        key = df.index.floor(rule)
    g = df.groupby(key)
    out = pd.DataFrame({"Open": g["Open"].first(), "High": g["High"].max(), "Low": g["Low"].min(),
                        "Close": g["Close"].last(), "Bars": g.size()})
    rows = []
    for start, r in out.iterrows():
        start = start.to_pydatetime()
        end = start + length
        if timeframe == "1W" and session == "ny":
            end = start + timedelta(days=5)   # market shuts Friday 17:00 NY
        close_utc = session_to_utc(end, session)
        if grace is None or now >= close_utc + grace:
            rows.append({"start": start, "close_utc": close_utc, "high": float(r.High),
                         "low": float(r.Low), "open": float(r.Open), "close": float(r.Close), "bars": int(r.Bars)})
    return rows


def detect(ref, second):
    """One side swept only, close back inside, and under MAX_REACH of candle 1."""
    if not ref["low"] < second["close"] < ref["high"]:
        return []
    # candle 1 and candle 2 must be opposite colours (a doji has no colour)
    if (ref["close"] - ref["open"]) * (second["close"] - second["open"]) >= 0:
        return []
    swept_low = second["low"] < ref["low"]
    swept_high = second["high"] > ref["high"]
    if swept_low == swept_high:          # neither side, or both sides
        return []
    reach = MAX_REACH * (ref["high"] - ref["low"])
    if swept_low and second["high"] < ref["low"] + reach:
        return [("BULLISH", second["low"])]
    if swept_high and second["low"] > ref["high"] - reach:
        return [("BEARISH", second["high"])]
    return []


def key_levels(candles, direction):
    """Which levels did candle 2 (candles[-1]) react from?"""
    if direction == "BEARISH":           # mirror prices, reuse the bullish rules
        candles = [{"open": -c["open"], "high": -c["low"], "low": -c["high"],
                    "close": -c["close"]} for c in candles]
    two = candles[-1]
    past = candles[:-1][-LOOKBACK:]      # ends with candle 1
    n, found = len(past), []
    side = "Low" if direction == "BULLISH" else "High"

    def tapped(bottom, top):
        return two["low"] <= top and two["close"] >= bottom

    def closed_below(start, price):
        return any(c["close"] < price for c in past[start:])

    def closed_above(start, price):
        return next((j for j in range(start, n) if past[j]["close"] > price), None)

    zones = set()
    for i in range(n):
        c = past[i]
        if i >= 2:
            first = past[i - 2]
            if c["low"] > first["high"] and not closed_below(i + 1, first["high"]):
                if tapped(first["high"], c["low"]):
                    zones.add("FVG")
            if c["high"] < first["low"]:             # bearish gap, later broken
                j = closed_above(i + 1, first["low"])
                if j is not None and not closed_below(j + 1, c["high"]):
                    if tapped(c["high"], first["low"]):
                        zones.add("IFVG")
        if i + 1 >= n:
            continue
        nxt = past[i + 1:i + 4]
        if c["close"] < c["open"] and any(x["close"] > c["high"] for x in nxt):
            if not closed_below(i + 1, c["low"]) and tapped(c["low"], c["high"]):
                zones.add("OB")
        if c["close"] > c["open"] and any(x["close"] < c["low"] for x in nxt):
            j = closed_above(i + 1, c["high"])       # failed bearish OB = breaker
            if j is not None and not closed_below(j + 1, c["low"]):
                if tapped(c["low"], c["high"]):
                    zones.add("BB")
        if i >= 1 and c["low"] < past[i - 1]["low"] and c["low"] < past[i + 1]["low"]:
            body = min(c["open"], c["close"])
            if body - c["low"] >= 0.5 * (c["high"] - c["low"]):
                if not closed_below(i + 1, c["low"]) and tapped(c["low"], body):
                    zones.add("Rejection Block")
            older = i < n - 1 - RECENT               # untouched older swing
            if older and all(x["low"] > c["low"] for x in past[i + 1:]):
                if two["low"] <= c["low"]:
                    zones.add("Old " + side)
    # candle 2 also sweeps another recent candle (not candle 1) and closes back
    for i in range(max(0, n - 1 - RECENT), n - 1):
        low = past[i]["low"]
        if two["low"] < low < two["close"] and all(x["low"] >= low for x in past[i + 1:]):
            zones.add("Previous " + side)
    for name in ("FVG", "IFVG", "OB", "BB", "Rejection Block",
                 "Old " + side, "Previous " + side):
        if name in zones:
            found.append(name)
    return found


# ---- market trend: structure on 1W, 1D, 4H, 1H plus liquidity and momentum ----
WEIGHTS = {"1W": 20, "1D": 25, "4H": 25, "1H": 10}   # + liquidity 10, momentum 10


def closed_candles(hourly, tf, session, now):
    if tf != "1H":
        return [c for c in build_candles(hourly, tf, session, now, grace=None)
                if c["close_utc"] <= now]
    df = hourly.dropna(subset=["Open", "High", "Low", "Close"]).sort_index()
    df = df[df.index + pd.Timedelta(hours=1) <= now].tail(300)
    return [{"open": float(o), "high": float(h), "low": float(l), "close": float(c)}
            for o, h, l, c in zip(df.Open, df.High, df.Low, df.Close)]


def structure(candles):
    """BULLISH (HH+HL), BEARISH (LH+LL), NEUTRAL, RANGING or UNCERTAIN."""
    cs, highs, lows = candles[-120:], [], []
    for i in range(2, len(cs) - 2):             # swing: 2 candles on each side
        near = cs[i - 2:i] + cs[i + 1:i + 3]
        if cs[i]["high"] > max(x["high"] for x in near):
            highs.append((i, cs[i]["high"]))
        if cs[i]["low"] < min(x["low"] for x in near):
            lows.append((i, cs[i]["low"]))
    if len(highs) < 2 or len(lows) < 2:
        return "UNCERTAIN"
    up = highs[-1][1] > highs[-2][1] and lows[-1][1] > lows[-2][1]
    down = highs[-1][1] < highs[-2][1] and lows[-1][1] < lows[-2][1]
    # breaks count only on a candle CLOSE, never a wick
    broke_up = any(c["close"] > highs[-1][1] for c in cs[highs[-1][0] + 1:])
    broke_down = any(c["close"] < lows[-1][1] for c in cs[lows[-1][0] + 1:])
    if up:
        return "NEUTRAL" if broke_down else "BULLISH"    # CHoCH: not yet a reversal
    if down:
        return "NEUTRAL" if broke_up else "BEARISH"
    return "NEUTRAL" if broke_up or broke_down else "RANGING"


def liquidity(h4, daily, weekly):
    """A recent sweep of the previous day/week high or low that was rejected."""
    for c in reversed(h4[-6:]):
        for levels in (weekly, daily):
            done = [x for x in levels if x["close_utc"] < c["close_utc"]]
            if not done:
                continue
            prev = done[-1]
            if c["low"] < prev["low"] < c["close"]:
                return "BULLISH"
            if c["high"] > prev["high"] > c["close"]:
                return "BEARISH"
    return None


def momentum(candles):
    """Recent displacement (body > 1.5 ATR), else EMA 20/50 and RSI 14 agreeing."""
    if len(candles) < 51:
        return None
    df = pd.DataFrame(candles)
    prev = df.close.shift()
    ranges = pd.concat([df.high - df.low, (df.high - prev).abs(), (df.low - prev).abs()], axis=1)
    atr = ranges.max(axis=1).rolling(14).mean().shift()
    body = df.close - df.open
    big = body[(body.abs() > 1.5 * atr)].loc[len(df) - 5:]
    if len(big):
        return "BULLISH" if big.iloc[-1] > 0 else "BEARISH"
    fast = df.close.ewm(span=20).mean().iloc[-1]
    slow = df.close.ewm(span=50).mean().iloc[-1]
    move = df.close.diff().tail(14)
    gain, loss = move.clip(lower=0).sum(), -move.clip(upper=0).sum()
    rsi = 100 * gain / (gain + loss) if gain + loss else 50
    if fast > slow and rsi > 55:
        return "BULLISH"
    if fast < slow and rsi < 45:
        return "BEARISH"
    return None


def classify(frames, sweep=None, push=None):
    score = {"BULLISH": 0, "BEARISH": 0}
    for tf, way in frames.items():
        if way in score:
            score[way] += WEIGHTS[tf]
    structural = {w: sum(WEIGHTS[t] for t in ("1W", "1D", "4H") if frames[t] == w)
                  for w in score}
    for way in (sweep, push):
        if way:
            score[way] += 10
    best = max(score, key=score.get)
    other = "BEARISH" if best == "BULLISH" else "BULLISH"
    higher_against = frames["1W"] == other and frames["1D"] == other
    if (score[best] >= 50 and score[best] - score[other] >= 15
            and structural[best] >= 45 and not higher_against):
        strength = "Strong" if score[best] >= 80 else "Moderate" if score[best] >= 65 else "Weak"
        return f"{best.title()} ({strength})"
    if sum(frames[t] == "UNCERTAIN" for t in ("1W", "1D", "4H")) >= 2:
        return "Uncertain"
    if frames["1D"] == "RANGING" and frames["4H"] == "RANGING":
        return "Ranging"
    return "Neutral"


def market_trend(hourly, session, now):
    data = {tf: closed_candles(hourly, tf, session, now) for tf in WEIGHTS}
    frames = {tf: structure(c) for tf, c in data.items()}
    print("Trend detail:", frames)
    return classify(frames, liquidity(data["4H"], data["1D"], data["1W"]),
                    momentum(data["4H"]))


def message(symbol, tf, direction, levels, market_trend):
    bull = direction == "BULLISH"
    return "\n".join([
        f"<b>{'🟢' if bull else '🔴'} {symbol} {direction} CRT</b>", "",
        f"Symbol: {symbol}", f"Timeframe: {tf}",
        f"Direction: {direction.title()}.   Trend: {market_trend}",
        f"Liquidity Swept: {'Downside' if bull else 'Upside'}",
        f"Key Level: {'YES (' + ', '.join(levels) + ')' if levels else 'NO'}",
        "Status: CONFIRMED"])


def send(text):
    token, chat = os.environ["TELEGRAM_BOT_TOKEN"], os.environ["TELEGRAM_CHAT_ID"]
    for attempt in range(3):
        try:
            r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                              data={"chat_id": chat, "text": text, "parse_mode": "HTML"}, timeout=20)
            if r.ok:
                return True
            print("Telegram error:", r.status_code, r.text)
        except requests.RequestException as e:
            print("Telegram network error:", type(e).__name__)  # never print the URL/token
        time.sleep(2 * (attempt + 1))
    return False


# Yahoo ticker -> Deriv symbol. Anything missing or failing uses Yahoo.
DERIV = {"CAD=X": "frxUSDCAD", "EURJPY=X": "frxEURJPY", "EURGBP=X": "frxEURGBP",
         "AUDJPY=X": "frxAUDJPY", "GBPAUD=X": "frxGBPAUD", "NZDCHF=X": "frxNZDCHF",
         "EURUSD=X": "frxEURUSD", "GBPUSD=X": "frxGBPUSD", "JPY=X": "frxUSDJPY",
         "GBPJPY=X": "frxGBPJPY", "AUDUSD=X": "frxAUDUSD", "NZDUSD=X": "frxNZDUSD",
         "CHF=X": "frxUSDCHF", "GC=F": "frxXAUUSD", "BTC-USD": "cryBTCUSD",
         "ETH-USD": "cryETHUSD", "NIY=F": "OTC_N225"}
DERIV_URL = "wss://api.derivws.com/trading/v1/options/ws/public"


def fetch_deriv(symbol):
    from websocket import create_connection
    ws = create_connection(DERIV_URL, timeout=20)
    try:
        ws.send(json.dumps({"ticks_history": symbol, "end": "latest", "count": 5000,
                            "style": "candles", "granularity": 3600,
                            "adjust_start_time": 1}))
        reply = json.loads(ws.recv())
    finally:
        ws.close()
    if "error" in reply or not reply.get("candles"):
        raise RuntimeError(reply.get("error", {}).get("message", "no candles"))
    df = pd.DataFrame(reply["candles"])
    df.index = pd.to_datetime(df["epoch"].astype("int64"), unit="s", utc=True)
    return df.rename(columns={"open": "Open", "high": "High", "low": "Low",
                              "close": "Close"})[["Open", "High", "Low", "Close"]].astype(float)


def fetch(ticker):
    if ticker in DERIV:
        try:
            df = fetch_deriv(DERIV[ticker])
            df.attrs["grace"] = GRACE
            return df
        except Exception as e:
            print(DERIV[ticker], "Deriv failed, using Yahoo:", e)
    df = fetch_yahoo(ticker)
    df.attrs["grace"] = FUTURES_GRACE if ticker.endswith("=F") else YAHOO_GRACE
    return df


def fetch_yahoo(ticker):
    import yfinance as yf
    for attempt in range(3):
        try:
            df = yf.Ticker(ticker).history(period="1y", interval="1h", auto_adjust=False)
            if not df.empty:
                return df
        except Exception as e:
            print(ticker, "fetch error:", e)
        time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"no data for {ticker}")


def record_sweep(symbol, tf, hourly, session, now, history):
    """Stage 1: price crossed the last candle's high/low. Recorded, never sent."""
    every = build_candles(hourly, tf, session, now, grace=None)
    if len(every) < 2 or now >= every[-1]["close_utc"]:
        return
    ref, live = every[-2], every[-1]
    if ref["bars"] < MIN_BARS[tf]:
        return
    for side, hit, price in (("LOW", live["low"] < ref["low"], live["low"]),
                             ("HIGH", live["high"] > ref["high"], live["high"])):
        key = f"SWEEP|{symbol}|{tf}|{side}|{ref['start'].isoformat()}"
        if hit and key not in history:
            history[key] = {"seen_utc": now.isoformat(), "price": price}
            HISTORY.write_text(json.dumps(history, indent=1))
            print("Liquidity sweep detected (not confirmed):", symbol, tf, side, price)


def scan(now, history, fetcher=fetch, sender=send):
    failed = []
    for symbol, (ticker, digits, session) in SYMBOLS.items():
        try:
            hourly = fetcher(ticker)
            for tf in TIMEFRAMES:
                grace = hourly.attrs.get("grace", GRACE)
                record_sweep(symbol, tf, hourly, session, now, history)
                candles = build_candles(hourly, tf, session, now, grace)
                if len(candles) < 2:
                    continue
                ref, second = candles[-2], candles[-1]
                if now - second["close_utc"] > MAX_AGE:
                    continue
                if min(ref["bars"], second["bars"]) < MIN_BARS[tf]:
                    print(symbol, tf, "skipped: incomplete data")
                    continue
                confirmed = detect(ref, second)
                for way in ("BULLISH", "BEARISH"):
                    early = f"EARLY|{symbol}|{tf}|{way}|{ref['start'].isoformat()}"
                    if (early in history and not history[early].get("resolved")
                            and way not in [d for d, _ in confirmed]):
                        if sender(f"<b>❌ {symbol} {way} CRT FAILED</b>\n\nTimeframe: {tf}\n"
                                  "Status: NOT CONFIRMED at candle close"):
                            history[early]["resolved"] = True
                            HISTORY.write_text(json.dumps(history, indent=1))
                for direction, sweep in confirmed:
                    key = f"{symbol}|{tf}|{direction}|{ref['start'].isoformat()}"
                    if key in history:
                        continue
                    if sender(message(symbol, tf, direction,
                                      key_levels(candles, direction),
                                      market_trend(hourly, session, now))):
                        history[key] = {"sent_utc": now.isoformat(), "sweep": sweep,
                                        "close": second["close"], "ref_high": ref["high"],
                                        "ref_low": ref["low"]}
                        HISTORY.write_text(json.dumps(history, indent=1))
        except Exception as e:
            print(symbol, "failed:", e)
            failed.append(symbol)
    return failed


# live feed for the 5-minute warning (indices only)
EARLY = {"NASDAQ": "OTC_NDX", "JP225": "OTC_N225", "DOW JONES": "OTC_DJI"}


def early_warnings(now, history, fetcher=None, sender=send):
    fetcher = fetcher or fetch_deriv
    for symbol, code in EARLY.items():
        session = SYMBOLS[symbol][2]
        try:
            hourly = fetcher(code)
            if now - hourly.index[-1] > timedelta(minutes=70):
                print(symbol, "no live data: no early warning")
                continue
            for tf in TIMEFRAMES:
                candles = build_candles(hourly, tf, session, now, grace=None)
                if len(candles) < 2:
                    continue
                ref, live = candles[-2], candles[-1]
                left = live["close_utc"] - now
                if not timedelta(0) < left <= timedelta(minutes=6):
                    continue
                if min(ref["bars"], live["bars"] + 1) < MIN_BARS[tf]:
                    print(symbol, tf, "no early warning: incomplete data")
                    continue
                for direction, _ in detect(ref, live):
                    key = f"EARLY|{symbol}|{tf}|{direction}|{ref['start'].isoformat()}"
                    if key in history:
                        continue
                    text = message(symbol, tf, direction, key_levels(candles, direction),
                                   market_trend(hourly, session, now))
                    text = text.replace(" CRT</b>", " CRT, NOT CONFIRMED</b>").replace(
                        "Status: CONFIRMED",
                        f"Status: NOT CONFIRMED, closes in about {round(left.seconds / 60)} min")
                    if sender(text):
                        history[key] = {"sent_utc": now.isoformat()}
                        HISTORY.write_text(json.dumps(history, indent=1))
        except Exception as e:
            print(symbol, "early warning failed:", e)


def sleep_until(target):
    seconds = (target - datetime.now(timezone.utc)).total_seconds()
    if seconds > 0:
        time.sleep(seconds)


def main():
    if os.getenv("SEND_TEST") == "true":
        sys.exit(0 if send("✅ CRT Spotter is connected.") else 1)
    history = json.loads(HISTORY.read_text()) if HISTORY.exists() else {}
    # Started at :55. A daily/weekly close coming up: check now. Else wait to :58.
    now = datetime.now(timezone.utc)
    close = (now + timedelta(minutes=10)).replace(minute=0, second=0, microsecond=0)
    if close > now:
        new_york = close.astimezone(NY)
        sleep_until(close - timedelta(minutes=5))
        early_warnings(datetime.now(timezone.utc), history)
        big_close = close.hour == 0 or new_york.hour == 17
        if not big_close:
            sleep_until(close - timedelta(minutes=2))
    failed = scan(datetime.now(timezone.utc), history)
    if close > now:
        four_hour = close.hour % 4 == 0 or close.astimezone(NY).hour % 4 == 1
        if four_hour:   # a 4H/daily/weekly candle closes: confirm after it does
            for wait in (GRACE, YAHOO_GRACE, FUTURES_GRACE):
                sleep_until(close + wait + timedelta(seconds=3))
                failed = scan(datetime.now(timezone.utc), history)
    if not HISTORY.exists():
        HISTORY.write_text("{}")
    print(f"Scan done. Failed symbols: {failed or 'none'}")
    if len(failed) == len(SYMBOLS):
        send("⚠️ CRT Spotter: could not get data for any symbol.")
        sys.exit(1)


if __name__ == "__main__":
    main()
