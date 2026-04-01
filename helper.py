# region imports
from AlgorithmImports import *
# endregion
# helper.py
from datetime import datetime
from itertools import combinations

import numpy as np
import pandas as pd

from QuantConnect import *
from QuantConnect.Research import QuantBook


# -----------------------------
# History shaping utilities
# -----------------------------
def _get_col(hist: pd.DataFrame, name: str):
    if hist is None or hist.empty:
        return None
    lower = {str(c).lower(): c for c in hist.columns}
    return lower.get(name.lower(), None)

def _unstack_field(hist: pd.DataFrame, field: str):
    col = _get_col(hist, field)
    if col is None:
        return None
    s = hist[col]
    if not isinstance(s.index, pd.MultiIndex):
        return None
    try:
        return s.unstack(level=1).sort_index()
    except Exception:
        try:
            return s.unstack(level=0).sort_index()
        except Exception:
            return None

def _dedup_columns_take_first(df: pd.DataFrame):
    if df is None or df.empty:
        return df
    if df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated(keep="first")]
    return df

def normalize_close_wide(close_wide: pd.DataFrame, tickers_set: set):
    """
    Ensure close_wide is shaped [time x ticker_strings] and has unique ticker columns.
    QC sometimes returns [ticker x time]. We auto-detect and transpose.
    """
    if close_wide is None or close_wide.empty:
        return pd.DataFrame()

    cols = list(close_wide.columns)
    idx  = close_wide.index

    # Detect transpose: columns are datetime-like and index are tickers
    cols_are_time = False
    try:
        cols_are_time = np.issubdtype(pd.Series(cols).dtype, np.datetime64)
    except Exception:
        try:
            pd.to_datetime(cols[:5])
            cols_are_time = True
        except Exception:
            cols_are_time = False

    idx_are_tickers = False
    try:
        sample = list(map(str, list(idx[:50])))
        hit = sum(1 for s in sample if s in tickers_set)
        idx_are_tickers = hit >= 10
    except Exception:
        idx_are_tickers = False

    if cols_are_time and idx_are_tickers:
        close_wide = close_wide.T

    close_wide = close_wide.sort_index()
    close_wide.columns = [str(c) for c in close_wide.columns]
    close_wide = _dedup_columns_take_first(close_wide)

    return close_wide

def get_series(px: pd.DataFrame, col: str):
    """
    Robustly extract a Series even if px[col] returns a DataFrame due to duplicate col labels.
    """
    obj = px[col]
    if isinstance(obj, pd.DataFrame):
        return obj.iloc[:, 0]
    return obj


# -----------------------------
# SPY constituents / buckets
# -----------------------------
def get_spy_constituents(qb: QuantBook, start: datetime, end: datetime):
    """
    Unique SPY constituents across [start, end].
    """
    u = qb.AddUniverse(qb.Universe.ETF("SPY", Market.USA))
    uh = qb.UniverseHistory(u, start, end).droplevel(0)
    syms = sorted({c.Symbol for day in uh.values for c in day}, key=lambda s: s.Value)
    return syms

def get_energy_bucket_from_spy(spy_symbols):
    """
    Curated energy list intersected with SPY symbols.
    """
    energy_core = {
        "APA","COP","CVX","DVN","EOG","EQT","FANG","HAL","HES","KMI","MPC","MRO","NOV",
        "OXY","PSX","SLB","VLO","WMB","XOM"
    }
    sym_map = {s.Value: s for s in spy_symbols}
    return sorted([t for t in energy_core if t in sym_map])


# -----------------------------
# History fetch
# -----------------------------
def history_close_hourly(qb: QuantBook, tickers, start, end, resolution=Resolution.Hour):
    syms = [qb.AddEquity(t, resolution).Symbol for t in tickers]
    hist = qb.History(syms, start, end, resolution)
    close_wide = _unstack_field(hist, "close")
    return close_wide if close_wide is not None else pd.DataFrame()


# -----------------------------
# Pair scoring + selection
# -----------------------------
def robust_ols_alpha_beta(y: np.ndarray, x: np.ndarray):
    """
    OLS with intercept: y = alpha + beta x
    Returns (alpha, beta) or None if shapes mismatch.
    """
    y = np.asarray(y).reshape(-1)
    x = np.asarray(x).reshape(-1)
    if y.shape[0] != x.shape[0]:
        return None
    X = np.vstack([np.ones_like(x), x]).T
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(coef[0]), float(coef[1])

def pair_score_from_hourly(
    close_hourly: pd.DataFrame,
    y: str,
    x: str,
    beta_lookback: int,
    z_lookback: int,
    min_abs_beta: float,
    max_abs_beta: float,
    min_abs_ret_corr: float,
):
    """
    Minimal guards:
      - abs(corr(hourly log returns)) >= min_abs_ret_corr
      - min_abs_beta <= abs(beta) <= max_abs_beta
    Score:
      abs(ret_corr) / (1 + spread_std)
    """
    if y not in close_hourly.columns or x not in close_hourly.columns:
        return None

    px = close_hourly[[y, x]].dropna()
    n = len(px)
    if n < max(beta_lookback, z_lookback) + 5:
        return None

    y_ser = get_series(px, y)
    x_ser = get_series(px, x)

    # Guard 1: hourly log return correlation
    ry = np.diff(np.log(y_ser.values))
    rx = np.diff(np.log(x_ser.values))
    if len(ry) < 50:
        return None
    ret_corr = float(np.corrcoef(ry, rx)[0, 1])
    if not np.isfinite(ret_corr) or abs(ret_corr) < min_abs_ret_corr:
        return None

    ly = np.log(y_ser.values)
    lx = np.log(x_ser.values)

    fit = robust_ols_alpha_beta(ly[-beta_lookback:], lx[-beta_lookback:])
    if fit is None:
        return None
    alpha, beta = fit

    # Guard 2: beta magnitude
    if not np.isfinite(beta) or abs(beta) < min_abs_beta or abs(beta) > max_abs_beta:
        return None

    spread = ly - (alpha + beta * lx)
    tail = spread[-z_lookback:]
    s_std = float(np.std(tail))
    if not np.isfinite(s_std) or s_std <= 1e-12:
        return None

    score = abs(ret_corr) / (1.0 + s_std)

    return {
        "y": y, "x": x,
        "alpha": float(alpha), "beta": float(beta),
        "ret_corr": float(ret_corr),
        "spread_std": float(s_std),
        "score": float(score),
        "n_obs": int(n),
    }

def score_pairs(
    close_hourly: pd.DataFrame,
    tickers,
    max_pairs: int,
    bucket: str,
    beta_lookback: int,
    z_lookback: int,
    min_abs_beta: float,
    max_abs_beta: float,
    min_abs_ret_corr: float,
    seed: int = 7
):
    rows = []
    comb = list(combinations(tickers, 2))
    if len(comb) == 0:
        return pd.DataFrame()

    if len(comb) > max_pairs:
        np.random.seed(seed)
        idx = np.random.choice(len(comb), size=max_pairs, replace=False)
        comb = [comb[i] for i in idx]

    for a, b in comb:
        r = pair_score_from_hourly(
            close_hourly, a, b,
            beta_lookback=beta_lookback,
            z_lookback=z_lookback,
            min_abs_beta=min_abs_beta,
            max_abs_beta=max_abs_beta,
            min_abs_ret_corr=min_abs_ret_corr,
        )
        if r is not None:
            r["bucket"] = bucket
            rows.append(r)

    return pd.DataFrame(rows)

def select_non_overlapping_pairs(scored_df: pd.DataFrame, k: int):
    if scored_df is None or scored_df.empty:
        return pd.DataFrame()

    used = set()
    picked = []
    for _, r in scored_df.sort_values("score", ascending=False).iterrows():
        y, x = r["y"], r["x"]
        if y in used or x in used:
            continue
        picked.append(r)
        used.add(y); used.add(x)
        if len(picked) >= k:
            break

    return pd.DataFrame(picked)
