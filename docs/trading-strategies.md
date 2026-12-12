# Trading Strategies per Asset Class (Enhanced v169)

Multi-factor adaptive signals combining:
- RSI, MACD histogram, Bollinger %B, Keltner Channel position, Stochastic, Williams %R
- ATR, ADX proxy, Ichimoku cloud proxy
- Aroon oscillator, Chaikin Money Flow (CMF), Supertrend proxy, Donchian breakout proxy
- Parabolic SAR proxy, VWAP
- Multi-horizon EMAs (9/21/50/200)
- OBV-style volume slope, volume delta, liquidity proxy, funding rate proxy (for perps)
- Adaptive volatility thresholds, regime detection and classification (trending / ranging / high-vol / volatile-trending)

Asset-class specific weighting and threshold multipliers:
- Major/Spot: balanced weights with enhanced multi-horizon, Keltner, SAR and VWAP
- High-vol / Small-alt / Meme: higher stoch/RSI/Aroon/Donchian/SAR, wider thresholds, stronger anomaly damping
- Stable: high BB/Keltner weight, tight thresholds
- Perp: higher MACD weight, funding/liquidity awareness
- DeFi/Yield: balanced with slight BB/CMF/Keltner emphasis

Signals are paper-only with mandatory risk/security gates (anomaly, rate limit, circuit breaker, input validation, position size stubs).

All strategies research-oriented; backtest carefully with realistic costs. No live execution.
