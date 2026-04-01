# region imports
from AlgorithmImports import *
# endregion
from dataclasses import dataclass
from typing import List

# ============================================================
# Pair configuration file
#
# This file contains the static list of candidate trading pairs
# used by the pairs trading strategy.
#
# These pairs are NOT generated inside the algorithm. Instead,
# they are produced offline in the research environment and
# pasted here once selection is finalized.
#
# The idea is to cleanly separate:
#   - research / selection logic (QuantBook notebooks)
#   - execution / risk logic (QCAlgorithm)
#
# That way, backtests and live trading are reproducible and
# easy to reason about.
# ============================================================


# ------------------------------------------------------------
# Research configuration used to generate these pairs
#
# (kept here purely for documentation / reproducibility)
#
# START = datetime(2019, 1, 1)
# END   = datetime(2023, 1, 1)
#
# RESOLUTION = Resolution.Hour
# HIST_YEARS = 2
#
# K_TARGET = 50
# MAX_ENERGY_PAIRS_TO_SCORE = 5000
# MAX_SPY_PAIRS_TO_SCORE    = 8000
#
# BETA_LOOKBACK = 240
# Z_LOOKBACK    = 240
#
# MIN_ABS_BETA = 0.10
# MAX_ABS_BETA = 5.00
# MIN_ABS_RET_CORR = 0.30
# ------------------------------------------------------------


@dataclass(frozen=True)
class Pair:
    """
    Immutable definition of a trading pair.

    Each pair represents a linear relationship of the form:

        spread(t) = y(t) - (alpha + beta * x(t))

    The strategy assumes the spread is mean-reverting and trades
    deviations using a rolling z-score.

    Notes:
    - alpha and beta are estimated offline and treated as fixed
      inside the execution algorithm.
    - bucket is a light categorization (e.g. "energy" vs "spy")
      that can be used for analysis or filtering, but does not
      directly affect execution.
    """
    y: str
    x: str
    alpha: float
    beta: float
    bucket: str   # "spy" or "energy"


# ============================================================
# Static list of candidate pairs
#
# This list represents the FINAL output of the research pipeline.
# The execution algorithm will:
#   - track spreads for all pairs
#   - rank them dynamically by signal strength
#   - only trade a small subset (e.g. top K) at any moment
#
# IMPORTANT:
#   - The algorithm expects this list to be reasonably stable.
#   - Frequent changes here should only happen when re-running
#     the research notebook with a new selection window.
# ============================================================
PAIRS: List[Pair] = [

    # =========================
    # Energy bucket
    #
    # These pairs are constructed from the intersection of
    # SPY constituents and the energy sector, focusing on
    # high liquidity and strong historical co-movement.
    # =========================
    Pair("CVX",  "XOM",  0.45149249016809545,  1.0033220802391003,  "energy"),
    Pair("DVN",  "MRO",  1.4411648899607157,   0.7857371423110153,  "energy"),
    Pair("HAL",  "SLB", -0.44857613131128354,  1.0317955234072802,  "energy"),
    Pair("COP",  "EOG", -0.32217039870083036,  1.0479000823929177,  "energy"),
    Pair("MPC",  "VLO",  1.2468560234991601,   0.7238900080752345,  "energy"),
    Pair("KMI",  "WMB", -1.0046764141769782,   1.1107595283945748,  "energy"),
    Pair("APA",  "HES", -0.8550859494792344,   0.9310207450013563,  "energy"),
    Pair("FANG", "OXY",  0.30816399313930976,  1.0923481578127676,  "energy"),
    Pair("NOV",  "PSX", -3.794566958415173,    1.4929374414641585,  "energy"),

    # =========================
    # SPY bucket
    #
    # These pairs are drawn from the broader SPY universe.
    # Selection emphasizes:
    #   - high return correlation
    #   - stable hedge ratios
    #   - sufficient liquidity at hourly frequency
    #
    # The list is intentionally larger than the number of
    # concurrently traded pairs; the strategy dynamically
    # selects only the strongest signals.
    # =========================
    Pair("DHI",  "PHM",  0.1109657465423627,   1.1433375773769012,  "spy"),
    Pair("AMAT", "LRCX", 1.717088902777825,   0.7706496817909418,  "spy"),
    Pair("FITB", "ZION",-0.39442103600475437, 1.003799872003338,   "spy"),
    Pair("DUK",  "XEL", -1.2319418836788973,  1.380896284545396,   "spy"),
    Pair("AEE",  "DTE", -0.5475784305368615,  1.0596816688832889,  "spy"),
    Pair("NXPI", "ON",   2.9490052426005575,  0.4970627834250497,  "spy"),
    Pair("NTRS", "RF",   2.899073528290164,   0.5096983995637848,  "spy"),
    Pair("AME",  "IEX",  1.2957024242579005,  0.6699633351213807,  "spy"),
    Pair("HBAN", "WFC",  0.5561559284055777,  0.5360459207018134,  "spy"),
    Pair("BKNG", "EXPE", 6.928182692660269,   0.14367871751266603, "spy"),
    Pair("AAL",  "NCLH", 1.314453327285777,   0.47528295834957884, "spy"),
    Pair("BRO",  "MMC", -0.3803933838914714,  0.8678682612791349,  "spy"),
    Pair("KLAC", "TXN",  3.8729303735042304,  0.4042501796414254,  "spy"),
    Pair("DLR",  "EQIX", 1.9994599912906532,  0.39714181288182526, "spy"),
    Pair("A",    "WAT",  1.2169074694058155,  0.6489637892045591,  "spy"),
    Pair("AEP",  "PEG",  1.0824257659644954,  0.8421790751140579,  "spy"),
    Pair("MGM",  "RCL",  1.7272500375852806,  0.46171610325544893, "spy"),
    Pair("CMA",  "GS",  -0.8744908414185096,  0.8465060570283022,  "spy"),
    Pair("BAC",  "BHF", -2.860673012734842,   1.5941281643396652,  "spy"),
    Pair("AMP",  "SCHW", 6.30419438770033,   -0.13281160009981263,"spy"),
    Pair("MCHP", "NVDA", 2.745550273548977,   0.5346082191393421,  "spy"),
    Pair("ETN",  "HON", -2.5045371942249806,  1.4371922660005942,  "spy"),
    Pair("PNC",  "TMK",  7.45467826405751,   -0.5302369593781122,  "spy"),
    Pair("C",    "DFS",  0.09298707629897501, 0.7930223701711904,  "spy"),
    Pair("ETR",  "PNW",  0.8551579509619457,  0.7312539494911767,  "spy"),
    Pair("AON",  "WLTW", 2.139206810397794,   0.6485676856474949,  "spy"),
    Pair("AIG",  "JEF",  5.193458801462197,  -0.330155263061076,   "spy"),
    Pair("BLK",  "MS",   4.698094684545328,   0.41066778805398024, "spy"),
    Pair("KIM",  "VTR",  1.9104954642735934,  0.2761519157389918,  "spy"),
    Pair("CB",   "PRU",  6.655228235236141,  -0.2963170732357346,  "spy"),
    Pair("AXP",  "KEY",  4.03706819020494,    0.34967974857837036, "spy"),
    Pair("BBT",  "CFG",  0.7045038140642486,  0.7142949029273647,  "spy"),
    Pair("FISV", "MA",   0.5795546170341944,  0.6920501896518828,  "spy"),
    Pair("ANSS", "CDAY", 3.2334843327305824,  0.5427811468656835,  "spy"),
    Pair("PH",   "XYL",  1.501178135881897,   0.888450463898963,   "spy"),
    Pair("NI",   "PPL",  0.18877182715380358, 0.9251345807200343,  "spy"),
    Pair("HST",  "UAL",  0.05387887725814778, 0.7109360075462301,  "spy"),
    Pair("FAST", "ITW", -6.108125703165013,   1.7324587686618729,  "spy"),
    Pair("UDR",  "WELL", 1.357255915476972,   0.5310040363900929,  "spy"),
    Pair("ATO",  "ES",   2.4308090186472686,  0.5229077104848091,  "spy"),
    Pair("AAPL", "GOOG",-0.09366948672974956, 1.1080008269075838,  "spy"),
]


# ============================================================
# Convenience accessors
#
# These helpers are intentionally simple and side-effect free.
# They make it explicit how the execution code is expected to
# consume the pair list.
# ============================================================
def get_pairs() -> List[Pair]:
    """
    Return a shallow copy of the full pair list.
    """
    return list(PAIRS)


def get_pairs_by_bucket(bucket: str) -> List[Pair]:
    """
    Return all pairs belonging to a specific bucket
    (e.g. 'energy' or 'spy').
    """
    return [p for p in PAIRS if p.bucket == bucket]
