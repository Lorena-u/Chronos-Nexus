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
class Scheduler:
    def __init__(self, g, router, cfg, st, ships, missions):
        self.g, self.rt, self.cfg, self.st = g, router, cfg, st
        self.ships, self.missions = ships, missions
        self.queues = [[] for _ in ships]
        self.assign = {}                 # mid -> Assign
        self.key_users = {}              # route key -> set(mid)
        self.dest_idx = {}               # (res, dest) -> set(mid)   (pending+scheduled)
        self.src_idx = {}                # (res, origin) -> set(mid)
        self.rng = random.Random(cfg.seed + 99)
        self._cell = None
        for m in missions:
            self._index(m)

    # ------------------------------------------------------------ bookkeeping
    def _index(self, m):
        self.dest_idx.setdefault((m.res, m.d), set()).add(m.id)
        self.src_idx.setdefault((m.res, m.o), set()).add(m.id)

    def add_mission(self, m):
        self.missions.append(m)
        self._index(m)

    def unindex(self, m):
        self.dest_idx.get((m.res, m.d), set()).discard(m.id)
        self.src_idx.get((m.res, m.o), set()).discard(m.id)

    def inbound(self, r, p, now):
        out = []
        for mid in self.dest_idx.get((r, p), ()):
            m = self.missions[mid]
            if m.status == 1:
                a = self.assign[mid]
                out.append((max(0.0, a.arrive - now), min(m.amt, a.capl)))
            elif m.status == 0:
                out.append((max(0.0, m.deadline - now), m.amt))
        out.sort()
        return out

    def outbound(self, r, p):
        tot = 0.0
        for mid in self.src_idx.get((r, p), ()):
            m = self.missions[mid]
            if m.status in (0, 1):
                tot += m.amt
        return tot

    def _cellsize(self):
        if self._cell is None:
            side = max(max(self.g.x), max(self.g.y)) + 1
            self._cell = side / max(1.0, math.sqrt(len(self.ships) / 2.0))
        return self._cell

    def refront(self, sid):
        s, q = self.ships[sid], self.queues[sid]
        if q:
            s.loc = self.missions[q[-1].mid].d
            s.t = max(q[-1].arrive, s.min_t)
        else:
            s.loc, s.t = s.loc0, max(s.t0, s.min_t)

