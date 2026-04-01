from AlgorithmImports import *
import math
from collections import deque
from datetime import timedelta
from state import PairState
from pair import PAIRS

MODE = "OOS2" # ["IS", "OOS1", "OOS2","Blind_OOS"]

class SimpleMultiPairsTopK(QCAlgorithm):
    def Initialize(self):
        # New update for benchmark:
        self.set_benchmark("SPY")
        # ------------------------------------------------------------
        # What this strategy is doing (high-level)
        #
        # We have a fixed library of candidate pairs (e.g., 50 pairs)
        # produced offline in the research notebook. Each pair is defined
        # by a linear relationship:
        #
        #   spread(t) = y(t) - (alpha + beta * x(t))
        #
        # The spread is expected to mean-revert. We trade deviations using
        # a rolling z-score of the spread. Because we have many candidate
        # pairs but don't want to hold all of them at once, we rank pairs
        # by the *current absolute z-score* and only trade the "best" TOP_K
        # pairs at any moment.
        #
        # The algorithm also uses a "warmup start date" before the actual
        # trading start date. During this warmup period we do NOT place orders,
        # but we continuously update each pair's rolling spread buffer so that
        # when trading begins (TRADE_START) every pair already has a full
        # Z_WINDOW and can trade immediately.
        # ------------------------------------------------------------

        # ------------------------------------------------------------
        # Backtest mode selection
        #
        # IS   : in-sample period
        # OOS1 : first out-of-sample chunk
        # OOS2 : second out-of-sample chunk
        # Blind_OOS : Provided by the course instructor
        #
        # TRADE_START is the date we begin placing orders.
        # END_DATE    is the end of the backtest.
        # ------------------------------------------------------------
        self.back_test_mode = MODE
        if self.back_test_mode == "IS":
            self.TRADE_START = datetime(2019, 1, 1)
            self.END_DATE    = datetime(2023, 1, 1)
        elif self.back_test_mode == "OOS1":
            self.TRADE_START = datetime(2023, 1, 30)
            self.END_DATE    = datetime(2023, 12, 1)
        elif self.back_test_mode == "OOS2":
            self.TRADE_START = datetime(2023, 12, 1)
            self.END_DATE    = datetime(2024, 12, 1)
        elif self.back_test_mode == "Blind_OOS":
            self.TRADE_START = datetime(2025, 7, 1)
            self.END_DATE    = datetime(2025, 12, 10)

        # ------------------------------------------------------------
        # Core signal parameters
        #
        # Z_WINDOW : rolling window length (in bars) used to compute mean/std
        # ENTRY_Z  : open a trade when |z| exceeds this threshold
        # EXIT_Z   : close a trade when the spread reverts (|z| falls below this)
        # STOP_Z   : risk stop if spread keeps diverging (|z| becomes too large)
        # ------------------------------------------------------------
        self.Z_WINDOW = 240
        self.ENTRY_Z = 2.0
        self.EXIT_Z  = 0.4
        self.STOP_Z  = 4.0

        # ------------------------------------------------------------
        # Portfolio controls
        #
        # TOP_K            : only allocate capital to the top-K ranked pairs
        # TOTAL_GROSS_CAP  : total gross exposure budget across the active top-K
        # MAX_SCALE        : scale position size up with stronger signals, capped
        # HYSTERESIS       : lets existing positions remain open slightly past
        #                    the strict top-K boundary to reduce churn
        # COOLDOWN_BARS    : after a stop-out, the pair is "rested" for N bars
        # ------------------------------------------------------------
        self.TOP_K = 8
        self.TOTAL_GROSS_CAP = 0.5
        self.MAX_SCALE = 2.0
        self.HYSTERESIS = 4
        self.COOLDOWN_BARS = 24

        # ------------------------------------------------------------
        # Warmup handling (without using SetWarmUp)
        #
        # We extend the algorithm start date earlier than TRADE_START so that
        # each PairState can accumulate enough spreads to compute z-scores.
        #
        # During the warmup period:
        #   - OnData runs normally
        #   - we update rolling spreads
        #   - we do NOT trade (hard gate in OnData)
        #
        # This makes the first bar at TRADE_START immediately tradable.
        # ------------------------------------------------------------
        self.WARMUP_BARS = self.Z_WINDOW + 50  # extra cushion beyond Z_WINDOW
        warmup_delta = timedelta(hours=self.WARMUP_BARS)  # hourly bars
        self.WARMUP_START = self.TRADE_START - warmup_delta

        self.SetStartDate(self.WARMUP_START.year, self.WARMUP_START.month, self.WARMUP_START.day)
        self.SetEndDate(self.END_DATE.year, self.END_DATE.month, self.END_DATE.day)
        self.SetCash(10_000_000)

        self.resolution = Resolution.Hour

        # ------------------------------------------------------------
        # Universe construction:
        #
        # We add equities for all pairs up-front. Even though we only trade a
        # handful at a time, we need real-time prices for ranking and for the
        # spread buffers. Each pair is tracked by a PairState object that holds:
        #   - rolling deque of spreads
        #   - whether the pair is currently in position
        #   - a cooldown counter
        # ------------------------------------------------------------
        self.states = []
        self.sym_y = {}
        self.sym_x = {}

        for p in PAIRS:
            y = self.AddEquity(p.y, self.resolution).Symbol
            x = self.AddEquity(p.x, self.resolution).Symbol
            self.sym_y[p] = y
            self.sym_x[p] = x
            self.states.append(PairState(p, self.Z_WINDOW, self.COOLDOWN_BARS))

    def OnData(self, data: Slice):
        # ------------------------------------------------------------
        # Step 0: update rolling spreads for every pair, every bar.
        # This is always done, including during warmup, so buffers are ready.
        # ------------------------------------------------------------
        self._update_all_spreads()

        # ------------------------------------------------------------
        # Warmup gate: before TRADE_START, we don't place orders.
        # We still compute/track spreads, but the strategy is "armed" only
        # once we hit the real trading period.
        # ------------------------------------------------------------
        if self.Time < self.TRADE_START:
            return

        # ------------------------------------------------------------
        # Step 1: score all pairs by signal strength (abs z-score)
        #
        # For each pair:
        #   - reduce cooldown if active
        #   - skip if spread buffer not ready
        #   - compute z-score using last Z_WINDOW spreads
        #
        # We rank by |z| because large deviations are where the strategy expects
        # mean reversion alpha.
        # ------------------------------------------------------------
        scored = []  # (strength, state, z)
        for st in self.states:
            p = st.pair
            y = self.sym_y[p]
            x = self.sym_x[p]

            if st.cooldown > 0:
                st.cooldown -= 1

            if not st.ready():
                continue

            if not (self.Securities[y].HasData and self.Securities[x].HasData):
                continue

            z = st.zscore()
            if z is None:
                continue

            scored.append((abs(z), st, z))

        if not scored:
            return

        scored.sort(key=lambda t: t[0], reverse=True)

        # ------------------------------------------------------------
        # Step 2: define topK and a slightly wider "topKplus"
        #
        # topK     : the pairs we actively allocate capital to
        # topKplus : pairs allowed to remain open (reduces churn)
        #
        # Example:
        #   TOP_K=8, HYSTERESIS=4
        #   -> allocate to top 8
        #   -> allow existing positions to remain open if still in top 12
        # ------------------------------------------------------------
        topK = set(st for _, st, _ in scored[: self.TOP_K])
        topKplus = set(st for _, st, _ in scored[: self.TOP_K + self.HYSTERESIS])

        # ------------------------------------------------------------
        # Step 3: manage exits for existing positions
        #
        # Rules for positions that are already open:
        #   1) STOP_Z: hard stop if divergence keeps growing
        #   2) EXIT_Z: take profits when spread mean-reverts
        #   3) Membership: if the pair is no longer competitive (not in topKplus),
        #      close it to keep the portfolio concentrated.
        # ------------------------------------------------------------
        for strength, st, z in scored:
            if not st.in_position:
                continue

            p = st.pair
            y = self.sym_y[p]
            x = self.sym_x[p]

            if abs(z) > self.STOP_Z:
                self.Liquidate(y)
                self.Liquidate(x)
                st.in_position = False
                st.direction = 0
                st.cooldown = st.cooldown_bars
                continue

            if abs(z) < self.EXIT_Z:
                self.Liquidate(y)
                self.Liquidate(x)
                st.in_position = False
                st.direction = 0
                continue

            if st not in topKplus:
                self.Liquidate(y)
                self.Liquidate(x)
                st.in_position = False
                st.direction = 0
                continue

        # ------------------------------------------------------------
        # Step 4: open new positions (only from topK)
        #
        # After exits, we try to fill up to TOP_K total open positions.
        # Entry logic:
        #   z >  ENTRY_Z -> short spread (short y, long x)
        #   z < -ENTRY_Z -> long spread  (long y, short x)
        #
        # Cooldown blocks re-entry for recently stopped-out pairs.
        # ------------------------------------------------------------
        current_positions = sum(1 for st in self.states if st.in_position)

        for strength, st, z in scored:
            if st not in topK:
                continue
            if current_positions >= self.TOP_K:
                break
            if st.in_position:
                continue
            if st.cooldown > 0:
                continue

            if z > self.ENTRY_Z:
                st.in_position = True
                st.direction = -1
                current_positions += 1
            elif z < -self.ENTRY_Z:
                st.in_position = True
                st.direction = +1
                current_positions += 1

        # ------------------------------------------------------------
        # Step 5: allocate capital only to "active topK positions"
        #
        # We build a list of positions that are:
        #   - currently in position
        #   - also in topK right now
        #
        # Capital allocation:
        #   - start with equal gross budget per active pair:
        #       per_pair_gross = TOTAL_GROSS_CAP / num_active
        #   - scale up with signal strength |z| / ENTRY_Z, capped by MAX_SCALE
        #
        # This makes strong signals get more capital, while total exposure stays
        # bounded by TOTAL_GROSS_CAP (roughly, subject to how SetHoldings executes).
        # ------------------------------------------------------------
        active_top = []
        for strength, st, z in scored:
            if st.in_position and st in topK:
                active_top.append((strength, st, z))

        # If nothing qualifies, flatten everything that might still be open
        if not active_top:
            for st in self.states:
                if st.in_position:
                    p = st.pair
                    self.Liquidate(self.sym_y[p])
                    self.Liquidate(self.sym_x[p])
                    st.in_position = False
                    st.direction = 0
            return

        per_pair_gross = self.TOTAL_GROSS_CAP / max(1, len(active_top))

        for strength, st, z in active_top:
            scale = min(self.MAX_SCALE, abs(z) / self.ENTRY_Z)
            pair_gross = per_pair_gross * scale
            self._set_pair_holdings(st.pair, z, pair_gross)

        # ------------------------------------------------------------
        # Optional strictness:
        # If a position is still open but not in the current topK,
        # we close it. This keeps exposure concentrated and makes results
        # easier to interpret as a "topK book".
        # ------------------------------------------------------------
        for st in self.states:
            if st.in_position and st not in topK:
                p = st.pair
                self.Liquidate(self.sym_y[p])
                self.Liquidate(self.sym_x[p])
                st.in_position = False
                st.direction = 0

    # -----------------------
    # Helpers
    # -----------------------
    def _update_all_spreads(self):
        # ------------------------------------------------------------
        # Computes and stores the spread for each pair:
        #   spread = price_y - (alpha + beta * price_x)
        #
        # This is a "price spread" (not log spread). The rolling deque inside
        # PairState is used for z-score computation.
        # ------------------------------------------------------------
        for st in self.states:
            p = st.pair
            y = self.sym_y[p]
            x = self.sym_x[p]

            if not (self.Securities[y].HasData and self.Securities[x].HasData):
                continue

            py = float(self.Securities[y].Price)
            px = float(self.Securities[x].Price)

            spread = py - (p.alpha + p.beta * px)
            st.update_spread(spread)

    def _set_pair_holdings(self, pair, z, pair_gross):
        # ------------------------------------------------------------
        # Convert a desired gross exposure for this pair (pair_gross) into
        # holdings for the two legs.
        #
        # We split gross exposure according to |beta| so the notional hedge
        # roughly matches the fitted relationship:
        #   denom  = 1 + |beta|
        #   y leg  = pair_gross * (1/denom)
        #   x leg  = pair_gross * (|beta|/denom)
        #
        # Trade direction comes from sign of z:
        #   z < 0 : spread is "too low"  -> long spread  (long y, short x)
        #   z > 0 : spread is "too high" -> short spread (short y, long x)
        #
        # Note: SetHoldings targets portfolio fractions, so when many legs
        # rebalance at once, transient margin usage can occur. TOTAL_GROSS_CAP
        # is meant to keep this reasonable.
        # ------------------------------------------------------------
        y = self.sym_y[pair]
        x = self.sym_x[pair]
        beta = abs(float(pair.beta))

        denom = 1.0 + beta
        wy_mag = pair_gross * (1.0 / denom)
        wx_mag = pair_gross * (beta / denom)

        if z < 0:
            wy = +wy_mag
            wx = -wx_mag
        else:
            wy = -wy_mag
            wx = +wx_mag

        self.SetHoldings(y, wy)
        self.SetHoldings(x, wx)

