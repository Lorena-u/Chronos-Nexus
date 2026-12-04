from collections import defaultdict


class Stats:
    """Counters shared by every component (nodes, states, candidates, reductions...)."""

    def __init__(self):
        self.c = defaultdict(float)
        self.log = []          # human readable decision log (meta layer + replanning)

    def add(self, k, v=1):
        self.c[k] += v
