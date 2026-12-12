"""Multi-factor adaptive strategies per asset class (enhanced v169)."""
import pandas as pd
import numpy as np
from typing import List, Dict, Any

def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.where(delta > 0, 0).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
    rs = gain / (loss + 1e-8)
    return 100 - (100 / (1 + rs))

def _macd_hist(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.Series:
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    signal_line = macd.ewm(span=signal, adjust=False).mean()
    return macd - signal_line

def _bb_percent_b(series: pd.Series, period: int = 20, std_dev: float = 2.0) -> pd.Series:
    ma = series.rolling(period).mean()
    std = series.rolling(period).std()
    upper = ma + std_dev * std
    lower = ma - std_dev * std
    return (series - lower) / (upper - lower + 1e-8)

def _keltner_position(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20, mult: float = 2.0) -> float:
    ema = close.ewm(span=period, adjust=False).mean()
    atr = _atr(high, low, close, period)
    upper = ema + mult * atr
    lower = ema - mult * atr
    pos = (close.iloc[-1] - lower.iloc[-1]) / (upper.iloc[-1] - lower.iloc[-1] + 1e-8)
    return float(pos)

def _stochastic(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    lowest_low = low.rolling(period).min()
    highest_high = high.rolling(period).max()
    return 100 * (close - lowest_low) / (highest_high - lowest_low + 1e-8)

def _williams_r(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    highest_high = high.rolling(period).max()
    lowest_low = low.rolling(period).min()
    return -100 * (highest_high - close) / (highest_high - lowest_low + 1e-8)

def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs()
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def _adx_proxy(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    up = high.diff()
    down = -low.diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0)
    minus_dm = np.where((down > up) & (down > 0), down, 0)
    atr = _atr(high, low, close, period)
    plus_di = 100 * pd.Series(plus_dm).rolling(period).mean() / (atr + 1e-8)
    minus_di = 100 * pd.Series(minus_dm).rolling(period).mean() / (atr + 1e-8)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-8)
    return dx.rolling(period).mean()

def _ichimoku_proxy(high: pd.Series, low: pd.Series, close: pd.Series) -> Dict[str, float]:
    tenkan = (high.rolling(9).max() + low.rolling(9).min()) / 2
    kijun = (high.rolling(26).max() + low.rolling(26).min()) / 2
    senkou_a = ((tenkan + kijun) / 2).shift(26)
    senkou_b = ((high.rolling(52).max() + low.rolling(52).min()) / 2).shift(26)
    return {
        "tenkan": float(tenkan.iloc[-1]),
        "kijun": float(kijun.iloc[-1]),
        "senkou_a": float(senkou_a.iloc[-1]) if not pd.isna(senkou_a.iloc[-1]) else float(close.iloc[-1]),
        "senkou_b": float(senkou_b.iloc[-1]) if not pd.isna(senkou_b.iloc[-1]) else float(close.iloc[-1]),
        "cloud_bullish": float(senkou_a.iloc[-1] > senkou_b.iloc[-1]) if not pd.isna(senkou_a.iloc[-1]) else 0.0
    }

def _aroon(high: pd.Series, low: pd.Series, period: int = 25) -> Dict[str, float]:
    aroon_up = 100 * (period - (high.rolling(period).apply(lambda x: period - 1 - np.argmax(x), raw=True))) / period
    aroon_down = 100 * (period - (low.rolling(period).apply(lambda x: period - 1 - np.argmin(x), raw=True))) / period
    oscillator = aroon_up - aroon_down
    return {
        "aroon_up": float(aroon_up.iloc[-1]),
        "aroon_down": float(aroon_down.iloc[-1]),
        "oscillator": float(oscillator.iloc[-1])
    }

def _cmf(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, period: int = 20) -> float:
    mfm = ((close - low) - (high - close)) / (high - low + 1e-8)
    mfv = mfm * volume
    return float(mfv.rolling(period).sum().iloc[-1] / (volume.rolling(period).sum().iloc[-1] + 1e-8))

def _supertrend_proxy(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 10, multiplier: float = 3.0) -> Dict[str, float]:
    atr = _atr(high, low, close, period)
    hl2 = (high + low) / 2
    basic_upper = hl2 + multiplier * atr
    basic_lower = hl2 - multiplier * atr
    return {
        "upper": float(basic_upper.iloc[-1]),
        "lower": float(basic_lower.iloc[-1]),
        "bullish": float(close.iloc[-1] > basic_lower.iloc[-1])
    }

def _donchian_breakout(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20) -> Dict[str, float]:
    upper = high.rolling(period).max().iloc[-1]
    lower = low.rolling(period).min().iloc[-1]
    mid = (upper + lower) / 2
    breakout_up = float(close.iloc[-1] > upper * 0.995)
    breakout_down = float(close.iloc[-1] < lower * 1.005)
    return {
        "upper": float(upper),
        "lower": float(lower),
        "mid": float(mid),
        "breakout_up": breakout_up,
        "breakout_down": breakout_down
    }

def _parabolic_sar_proxy(high: pd.Series, low: pd.Series, close: pd.Series, af_start: float = 0.02, af_step: float = 0.02, af_max: float = 0.2) -> Dict[str, float]:
    """Simplified Parabolic SAR proxy using recent extremes."""
    period = 10
    highest = high.rolling(period).max().iloc[-1]
    lowest = low.rolling(period).min().iloc[-1]
    sar = lowest if close.iloc[-1] > (highest + lowest) / 2 else highest
    bullish = float(close.iloc[-1] > sar)
    return {
        "sar": float(sar),
        "bullish": bullish,
        "distance_norm": float((close.iloc[-1] - sar) / (close.iloc[-1] + 1e-8))
    }

def _vwap(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, period: int = 20) -> float:
    typical = (high + low + close) / 3
    vwap_val = (typical * volume).rolling(period).sum() / (volume.rolling(period).sum() + 1e-8)
    return float(vwap_val.iloc[-1])

def _funding_proxy(close: pd.Series, volume: pd.Series, asset_class: str) -> float:
    """Simple funding rate proxy for perps based on price momentum and volume."""
    if asset_class != "perp":
        return 0.0
    mom = close.pct_change(8).iloc[-1] or 0.0
    vol_ratio = volume.iloc[-1] / (volume.rolling(20).mean().iloc[-1] + 1e-8)
    return float(np.tanh(mom * 10) * 0.0005 * vol_ratio)  # typical funding scale

def generate_signals(df: pd.DataFrame, asset_class: str = "major") -> List[Dict[str, Any]]:
    if len(df) < 60:
        return []
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]
    vol = close.pct_change().rolling(20).std().iloc[-1] or 0.02
    atr_val = _atr(high, low, close).iloc[-1] or (close.iloc[-1] * 0.01)
    adaptive_thresh = max(1.5, min(3.0, 2.0 + (vol - 0.02) * 20))

    rsi = _rsi(close).iloc[-1]
    macd_h = _macd_hist(close).iloc[-1]
    bb_b = _bb_percent_b(close).iloc[-1]
    keltner_pos = _keltner_position(high, low, close)
    stoch = _stochastic(high, low, close).iloc[-1]
    will_r = _williams_r(high, low, close).iloc[-1]
    adx = _adx_proxy(high, low, close).iloc[-1] or 20.0
    ichi = _ichimoku_proxy(high, low, close)
    aroon = _aroon(high, low)
    cmf_val = _cmf(high, low, close, volume)
    st_proxy = _supertrend_proxy(high, low, close)
    donch = _donchian_breakout(high, low, close)
    sar = _parabolic_sar_proxy(high, low, close)
    vwap_val = _vwap(high, low, close, volume)
    funding = _funding_proxy(close, volume, asset_class)
    ema9 = close.ewm(span=9).mean().iloc[-1]
    ema21 = close.ewm(span=21).mean().iloc[-1]
    ema50 = close.ewm(span=50).mean().iloc[-1]
    ema200 = close.ewm(span=200).mean().iloc[-1] if len(close) > 200 else ema50
    trend = 1 if (ema9 > ema21 > ema50 > ema200) else (-1 if (ema9 < ema21 < ema50 < ema200) else 0)

    # Enhanced regime classification
    if (adx > 30 or abs(aroon["oscillator"]) > 60) and vol > 0.04:
        regime = "volatile_trending"
    elif adx > 30 or abs(aroon["oscillator"]) > 60:
        regime = "trending"
    elif vol > 0.06 or asset_class in ("high_vol", "meme", "small_alt"):
        regime = "high_vol"
    else:
        regime = "ranging"

    obv_proxy = (np.sign(close.diff()) * volume).cumsum()
    vol_slope = (obv_proxy.iloc[-1] - obv_proxy.iloc[-10]) / (obv_proxy.iloc[-10] + 1e-8) if len(obv_proxy) > 10 else 0
    vol_delta = volume.iloc[-1] / (volume.rolling(20).mean().iloc[-1] + 1e-8)
    liquidity_proxy = (volume.iloc[-1] * close.iloc[-1]) / (volume.rolling(20).mean().iloc[-1] * close.rolling(20).mean().iloc[-1] + 1e-8)
    vwap_dev = (close.iloc[-1] - vwap_val) / (atr_val + 1e-8)

    # Enhanced asset-class specific weighting + regime adaptation
    if asset_class in ("high_vol", "small_alt", "meme"):
        rsi_w, bb_w, macd_w, stoch_w, atr_w = 0.17, 0.11, 0.07, 0.33, 0.32
        thresh_mult = 1.55
    elif asset_class == "stable":
        rsi_w, bb_w, macd_w, stoch_w, atr_w = 0.09, 0.46, 0.09, 0.04, 0.32
        thresh_mult = 0.42
    elif asset_class == "perp":
        rsi_w, bb_w, macd_w, stoch_w, atr_w = 0.15, 0.11, 0.36, 0.07, 0.31
        thresh_mult = 1.18
    elif asset_class == "defi":
        rsi_w, bb_w, macd_w, stoch_w, atr_w = 0.15, 0.31, 0.15, 0.13, 0.26
        thresh_mult = 1.22
    elif asset_class == "yield":
        rsi_w, bb_w, macd_w, stoch_w, atr_w = 0.13, 0.33, 0.13, 0.11, 0.30
        thresh_mult = 0.92
    else:
        rsi_w, bb_w, macd_w, stoch_w, atr_w = 0.19, 0.15, 0.23, 0.13, 0.30
        thresh_mult = 1.0

    if regime in ("trending", "volatile_trending") or abs(trend) == 1 or adx > 25 or abs(aroon["oscillator"]) > 50:
        thresh_mult *= 0.68
    elif regime == "high_vol":
        thresh_mult *= 1.25

    atr_norm = atr_val / (close.iloc[-1] + 1e-8)
    score = (
        (50 - rsi) / 50 * rsi_w +
        (0.5 - bb_b) * 2 * bb_w +
        (0.5 - keltner_pos) * 1.8 * bb_w * 0.55 +
        np.tanh(macd_h / (close.iloc[-1] * 0.001 + 1e-8)) * macd_w +
        (50 - stoch) / 50 * stoch_w +
        np.tanh(vol_slope) * 0.10 +
        np.tanh((vol_delta - 1) * 2) * 0.055 +
        (adx - 25) / 50 * atr_w * 0.42 +
        (1 if ichi["cloud_bullish"] else -1) * 0.055 +
        np.tanh((close.iloc[-1] - ichi["kijun"]) / (atr_val + 1e-8)) * 0.035 +
        np.tanh(aroon["oscillator"] / 100) * 0.065 +
        np.tanh(cmf_val * 5) * 0.045 +
        (1 if st_proxy["bullish"] else -1) * 0.035 +
        (1 if donch["breakout_up"] else (-1 if donch["breakout_down"] else 0)) * 0.055 +
        np.tanh((liquidity_proxy - 1) * 2) * 0.03 +
        (1 if sar["bullish"] else -1) * 0.04 +
        np.tanh(vwap_dev) * 0.035 +
        np.tanh(funding * 1000) * 0.025  # funding influence for perps
    ) * (1 if trend >= 0 else -1)

    # Enhanced anomaly veto
    residual = abs(close.iloc[-1] - close.rolling(20).mean().iloc[-1]) / (atr_val + 1e-8)
    if vol > 0.15 or abs(vol_delta - 1) > 5.5 or liquidity_proxy < 0.07 or residual > 4.5 or (regime == "high_vol" and vol > 0.09):
        score *= 0.35  # stronger dampen in extreme anomaly

    signals = []
    last_close = float(close.iloc[-1])
    if score > adaptive_thresh * thresh_mult * 0.19:
        signals.append({
            "side": "buy",
            "asset_class": asset_class,
            "regime": regime,
            "price": last_close,
            "score": float(score),
            "rsi": float(rsi),
            "bb_percent_b": float(bb_b),
            "keltner_position": float(keltner_pos),
            "macd_hist": float(macd_h),
            "stochastic": float(stoch),
            "williams_r": float(will_r),
            "atr": float(atr_val),
            "adx_proxy": float(adx),
            "ichimoku": ichi,
            "aroon": aroon,
            "cmf": float(cmf_val),
            "supertrend_proxy": st_proxy,
            "donchian": donch,
            "sar_proxy": sar,
            "vwap": float(vwap_val),
            "funding_proxy": float(funding),
            "reason": "multi_factor_bullish_v169"
        })
    elif score < -adaptive_thresh * thresh_mult * 0.19:
        signals.append({
            "side": "sell",
            "asset_class": asset_class,
            "regime": regime,
            "price": last_close,
            "score": float(score),
            "rsi": float(rsi),
            "bb_percent_b": float(bb_b),
            "keltner_position": float(keltner_pos),
            "macd_hist": float(macd_h),
            "stochastic": float(stoch),
            "williams_r": float(will_r),
            "atr": float(atr_val),
            "adx_proxy": float(adx),
            "ichimoku": ichi,
            "aroon": aroon,
            "cmf": float(cmf_val),
            "supertrend_proxy": st_proxy,
            "donchian": donch,
            "sar_proxy": sar,
            "vwap": float(vwap_val),
            "funding_proxy": float(funding),
            "reason": "multi_factor_bearish_v169"
        })
    else:
        signals.append({
            "side": "hold",
            "asset_class": asset_class,
            "regime": regime,
            "price": last_close,
            "score": float(score),
            "reason": "neutral"
        })
    return signals
