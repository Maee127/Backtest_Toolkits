"""Core functions for the honest backtest notebook."""

from __future__ import annotations

import numpy as np
import pandas as pd


def validate_signal(df: pd.DataFrame, signal: pd.Series) -> pd.Series:
    """Validate and normalize a binary position signal."""
    if not isinstance(signal, pd.Series):
        raise TypeError("Signal must be a pandas Series.")
    if not signal.index.equals(df.index):
        raise ValueError("Signal index must exactly match the price index.")
    if signal.isna().any():
        raise ValueError("Signal cannot contain missing values.")
    if not signal.isin([0, 1]).all():
        raise ValueError("Signal values must be either 0 or 1.")
    return signal.astype("int8")


def ma_cross_signal(df: pd.DataFrame, fast: int, slow: int) -> pd.Series:
    """Return a no-look-ahead 1/0 signal from moving averages."""
    if fast <= 0 or slow <= 0:
        raise ValueError("Moving-average lengths must be positive.")
    if fast >= slow:
        raise ValueError("FAST must be smaller than SLOW.")

    fast_average = df["close"].rolling(fast).mean()
    slow_average = df["close"].rolling(slow).mean()
    signal = (fast_average > slow_average).astype("int8")
    signal[slow_average.isna()] = 0
    return signal


def backtest(
    df: pd.DataFrame,
    signal: pd.Series,
    cost_bps: float = 5,
) -> pd.DataFrame:
    """Apply a shifted signal and round-trip transaction costs."""
    if not isinstance(cost_bps, (int, float, np.integer, np.floating)):
        raise TypeError("cost_bps must be numeric.")
    if not np.isfinite(cost_bps) or cost_bps < 0:
        raise ValueError("cost_bps must be finite and non-negative.")

    signal = validate_signal(df, signal)
    out = pd.DataFrame(index=df.index)
    out["ret"] = df["close"].pct_change().fillna(0.0)
    out["position"] = signal.shift(1).fillna(0).astype("int8")
    turnover = out["position"].diff().abs()
    turnover.iloc[0] = abs(out["position"].iloc[0])
    out["cost"] = turnover * float(cost_bps) / 10000
    out["strat_ret"] = out["position"] * out["ret"] - out["cost"]
    return out


def periods_per_year(index: pd.Index) -> int:
    """Infer an annualization period count for supported common frequencies."""
    inferred = pd.infer_freq(index)
    if inferred:
        prefix = inferred.rstrip("0123456789")
        if prefix.startswith(("B", "C")):
            return 252
        if prefix.startswith("D"):
            return 365
        if prefix.startswith("h"):
            return 24 * 365
    return 252


def max_drawdown(equity: pd.Series) -> float:
    return float((equity / equity.cummax() - 1).min())


def trade_returns(bt: pd.DataFrame) -> pd.Series:
    """Calculate completed and open trades, including entry/exit costs."""
    position = bt["position"].astype("int8")
    previous = position.shift(1, fill_value=0)
    open_start = None
    results = []

    for i in range(len(position)):
        entered = position.iloc[i] == 1 and previous.iloc[i] == 0
        exited = position.iloc[i] == 0 and previous.iloc[i] == 1

        if entered:
            open_start = i
        if exited and open_start is not None:
            results.append((1 + bt["strat_ret"].iloc[open_start:i + 1]).prod() - 1)
            open_start = None

    if open_start is not None:
        results.append((1 + bt["strat_ret"].iloc[open_start:]).prod() - 1)

    return pd.Series(results, dtype=float)


def summary(bt: pd.DataFrame, label: str = "Strategy") -> pd.DataFrame:
    """Summarize strategy and buy-and-hold performance."""
    if bt.empty:
        raise ValueError("Backtest result is empty.")

    periods = periods_per_year(bt.index)
    eq = (1 + bt["strat_ret"]).cumprod()
    bh = (1 + bt["ret"]).cumprod()
    tr = trade_returns(bt)

    def row(name, equity, rets, extra):
        sd = rets.std()
        number_of_periods = max(len(rets), 1)
        cagr = (equity.iloc[-1] ** (periods / number_of_periods) - 1) * 100
        sharpe = rets.mean() / sd * np.sqrt(periods) if sd > 0 else np.nan
        return {
            "": name,
            "CAGR %": cagr,
            "Max drawdown %": max_drawdown(equity) * 100,
            "Sharpe": sharpe,
            **extra,
        }

    strategy = row(label, eq, bt["strat_ret"], {
        "Trades": len(tr),
        "Win rate %": (tr > 0).mean() * 100 if len(tr) else np.nan,
        "Avg trade %": tr.mean() * 100 if len(tr) else np.nan,
        "Time in market %": (bt["position"] == 1).mean() * 100,
    })
    benchmark = row("Buy & Hold", bh, bt["ret"], {
        "Trades": 1,
        "Win rate %": np.nan,
        "Avg trade %": np.nan,
        "Time in market %": 100.0,
    })
    return pd.DataFrame([strategy, benchmark]).set_index("")


def disjoint_halves(bt: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a backtest into two non-overlapping chronological halves."""
    mid = len(bt) // 2
    return bt.iloc[:mid].copy(), bt.iloc[mid:].copy()
