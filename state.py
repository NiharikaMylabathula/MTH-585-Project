# region imports
from AlgorithmImports import *
from collections import deque
# endregion

class PairState:
    def __init__(self, pair, z_window, cooldown_bars):
        self.pair = pair
        self.z_window = z_window
        self.cooldown_bars = cooldown_bars

        self.spreads = deque(maxlen=z_window)
        self.in_position = False
        self.direction = 0
        self.cooldown = 0

    def update_spread(self, spread_value: float):
        self.spreads.append(float(spread_value))

    def ready(self):
        return len(self.spreads) >= self.z_window

    def zscore(self):
        if not self.ready():
            return None
        vals = list(self.spreads)
        mu = sum(vals) / len(vals)
        var = sum((v - mu) ** 2 for v in vals) / len(vals)
        sd = math.sqrt(var)
        if sd < 1e-8:
            return 0.0
        return (vals[-1] - mu) / sd
