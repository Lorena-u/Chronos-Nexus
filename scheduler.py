"""Mission scheduling: greedy decoder + Genetic Algorithm + Local Search + incremental repair.

Encoding: a permutation (priority order) of missions.  The *decoder* turns a
permutation into a feasible schedule by assigning each mission, in order, to the
best of its K nearest feasible spacecraft (capability, fuel, deadline-aware value,
route risk).  Feasibility is guaranteed by construction, so GA/LS never need
repair for physical constraints; only events trigger repair.
"""
import math
import random
import time

from .galaxy import PID

FUEL_PRICE = 0.2
VAL_SCALE = 100.0
LATE_TAU = 24.0

class Assign:
    __slots__ = ("mid", "sid", "depart", "load", "arrive", "keys", "psucc", "fuel", "dist", "net",
                 "loaded", "done", "ok", "cargo", "capl")


class ShipGrid:
    """Spatial hash of spacecraft current locations (nearest-K candidate pruning)."""

    def __init__(self, g, locs, alive, cell):
        self.g, self.cell = g, cell
        self.cells = {}
        self.pos = {}
        side = max(max(g.x), max(g.y)) + 1
        self.maxr = int(side // cell) + 2
        for sid, l in enumerate(locs):
            if alive[sid]:
                self._put(sid, l)

     def _put(self, sid, loc):
        c = (int(self.g.x[loc] // self.cell), int(self.g.y[loc] // self.cell))
        self.cells.setdefault(c, []).append(sid)
        self.pos[sid] = c

    def move(self, sid, loc):
        self.cells[self.pos[sid]].remove(sid)
        self._put(sid, loc)

    def nearest(self, x, y, k, ok, locs):
        g, cell = self.g, self.cell
        cx, cy = int(x // cell), int(y // cell)
        found = []
        r = 0
        while r <= self.maxr:
            if r == 0:
                cs = [(cx, cy)]
            else:
                cs = [(cx + dx, cy + dy) for dx in range(-r, r + 1) for dy in range(-r, r + 1)
                      if max(abs(dx), abs(dy)) == r]
            for c in cs:
                for sid in self.cells.get(c, ()):
                    if ok(sid):
                        l = locs[sid]
                        found.append(((g.x[l] - x) ** 2 + (g.y[l] - y) ** 2, sid))
            if len(found) >= k:
                found.sort()
                if (r * cell) ** 2 >= found[k - 1][0]:
                    break
            r += 1
        found.sort()
        return [s for _, s in found[:k]]
