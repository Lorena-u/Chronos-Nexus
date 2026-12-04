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

    # ------------------------------------------------------------ evaluation
    def mroute(self, m):
        if m.prio >= 9 and self.cfg.pareto and m.pi == PID["emergency"]:
            return self.rt.emergency_route(m.o, m.d)
        return self.rt.search(m.o, m.d, m.pi) 

    def decode(self, order, now, record=False, k=None):
        ships, g, rt, st = self.ships, self.g, self.rt, self.st
        K = k or self.cfg.ship_k
        S = len(ships)
        loc = [s.loc for s in ships]
        tt = [max(s.t, now) for s in ships]
        grid = ShipGrid(g, loc, [s.alive for s in ships], self._cellsize())
        total, recs, dropped = 0.0, [], []
        st.add("decodes")
        for mid in order:
            m = self.missions[mid]
            route = self.mroute(m)
            if route is None:
                dropped.append(mid); continue
            need = m.need
            cands = grid.nearest(g.x[m.o], g.y[m.o], K, lambda sid: ships[sid].caps & need == need, loc)
            st.add("naive_cand_evals", S)
            best = None
            for sid in cands:
                st.add("cand_evals")
                sp = ships[sid]
                if route.fuel > sp.fuel_cap:
                    continue
                if loc[sid] == m.o:
                    dh_t = dh_f = dh_d = 0.0; dh_p = 1.0; dkey = None
                else:
                    dr = rt.search(loc[sid], m.o, m.pi)
                    if dr is None or dr.fuel > sp.fuel_cap:
                        continue
                    dh_t, dh_f, dh_d, dh_p = dr.time, dr.fuel, dr.dist, dr.psucc
                    dkey = (loc[sid], m.o, m.pi)
                depart = tt[sid]
                load = max(depart + dh_t / sp.speed, m.release)
                arrive = load + route.time / sp.speed
                ps = sp.rel * route.psucc      # cargo is only exposed on the loaded leg
                late = max(0.0, arrive - m.deadline)
                capl = min(sp.cap, route.cap)         # ship hold AND bottleneck route capacity limit the load
                val = m.prio * m.imp * VAL_SCALE * ps * math.exp(-late / LATE_TAU) * min(1.0, capl / m.amt)
                net = val - sp.opc * (arrive - depart) - FUEL_PRICE * (dh_f + route.fuel)
                if best is None or net > best[0]:
                    best = (net, sid, depart, load, arrive, ps, dh_f + route.fuel, dh_d + route.dist, dkey, capl)
            if best is None or best[0] <= 0:
                dropped.append(mid); continue
            net, sid, depart, load, arrive, ps, fu, di, dkey, capl = best
            total += net
            loc[sid] = m.d; tt[sid] = arrive
            grid.move(sid, m.d)
            if record:
                a = Assign()
                a.mid, a.sid, a.depart, a.load, a.arrive = mid, sid, depart, load, arrive
                a.keys = [(m.o, m.d, 3 if (m.prio >= 9 and self.cfg.pareto and m.pi == PID["emergency"]) else m.pi)]
                if dkey:
                    a.keys.append(dkey)
                a.psucc, a.fuel, a.dist, a.net = ps, fu, di, net
                a.loaded = a.done = False
                a.ok = None; a.cargo = 0.0; a.capl = capl
                recs.append(a)
        return total, recs, dropped

    # ------------------------------------------------------------ optimisation of the order
    def greedy_order(self, mids):
        M = self.missions
        return sorted(mids, key=lambda i: (-(M[i].prio * M[i].imp), M[i].deadline))

    def _ga(self, base, now, pop, gens, deadline):
        rng = self.rng
        M = self.missions
        n = len(base)
        edf = sorted(base, key=lambda i: M[i].deadline)
        mix = sorted(base, key=lambda i: M[i].deadline / max(0.1, M[i].prio * M[i].imp))
        P = [list(base), edf, mix]
        while len(P) < pop:
            o = list(base)
            for _ in range(max(1, n // 5)):
                i, j = rng.randrange(n), rng.randrange(n)
                o[i], o[j] = o[j], o[i]
            P.append(o)
        fit = [self.decode(o, now)[0] for o in P]
        self.st.add("candidate_solutions", len(P))
        hist = [max(fit)]
        for _ in range(gens):
            if time.perf_counter() > deadline:
                break
            nxt = []
            elite = sorted(range(len(P)), key=lambda i: -fit[i])[:2]
            nxt += [P[i] for i in elite]
            while len(nxt) < pop:
                def tour():
                    c = rng.sample(range(len(P)), 3)
                    return P[max(c, key=lambda i: fit[i])]
                p1, p2 = tour(), tour()
                a, b = sorted(rng.sample(range(n), 2)) if n > 1 else (0, 0)     # order crossover (OX)
                child = [None] * n
                child[a:b + 1] = p1[a:b + 1]
                used = set(child[a:b + 1])
                rest = [x for x in p2 if x not in used]
                it = iter(rest)
                for i in range(n):
                    if child[i] is None: 
                         child[i] = next(it)
                if rng.random() < 0.4 and n > 1:                                   # insert mutation
                    i, j = rng.randrange(n), rng.randrange(n)
                    child.insert(j, child.pop(i))
                nxt.append(child)
            P = nxt
            fit = [self.decode(o, now)[0] for o in P]
            self.st.add("candidate_solutions", len(P))
            hist.append(max(fit))
        bi = max(range(len(P)), key=lambda i: fit[i])
        self.last_hist = hist
        return P[bi], fit[bi]
    def _ls(self, order, val, now, deadline, iters):
        """First-improvement local search with insert moves (biased toward dropped missions)."""
        rng = self.rng
        n = len(order)
        cur = list(order)
        _, _, dropped = self.decode(cur, now)
        hist = [val]
        for _ in range(iters):
            if n < 2 or time.perf_counter() > deadline:
                break
            if dropped and rng.random() < 0.6:
                i = cur.index(rng.choice(dropped))
                j = rng.randrange(0, max(1, i))
            else:
                i, j = rng.randrange(n), rng.randrange(n)
            cand = list(cur)
            cand.insert(j, cand.pop(i))
            v, _, d2 = self.decode(cand, now)
            self.st.add("candidate_solutions")
            if v > val + 1e-9:
                cur, val, dropped = cand, v, d2
            hist.append(val)
        self.last_ls_hist = hist
        return cur, val

    def plan_all(self, mids, now, mode, budget_s):
        """Plan the given missions with the algorithm chosen by the meta layer."""
        t0 = time.perf_counter()
        order = self.greedy_order(mids)
        td = time.perf_counter()
        v0, recs, drop = self.decode(order, now, record=True)
        tdec = max(1e-4, time.perf_counter() - td)
        self.greedy_value = v0
        self.last_hist = self.last_ls_hist = []
        used = "greedy"
        if mode != "greedy" and len(order) > 1:
            remaining = budget_s - (time.perf_counter() - t0)
            afford = int(remaining / tdec)
            best_o, best_v = order, v0
            if mode in ("ga_ls", "ga") and afford >= 120:
                pop = min(self.cfg.ga_pop, max(6, afford // 10))
                gens = min(self.cfg.ga_gens, max(2, afford // (2 * pop)))
                best_o, best_v = self._ga(order, now, pop, gens, t0 + budget_s * 0.65)
                used = "ga"
            if mode in ("ga_ls", "greedy_ls") and afford >= 20:
                iters = max(10, min(400, afford // 3))
                best_o, best_v = self._ls(best_o, best_v, now, t0 + budget_s, iters)
                used += "+ls"
            if best_v > v0 + 1e-9:
                _, recs, drop = self.decode(best_o, now, record=True)
        self.commit(recs, drop)
        self.last_obj = sum(a.net for a in recs)
        self.st.log.append(f"plan_all n={len(mids)} mode={used} greedy={v0:.0f} final={sum(a.net for a in recs):.0f} "
                           f"t={time.perf_counter() - t0:.2f}s")
        return used

    def insert(self, mids, now):
        """Incremental greedy insertion on the current frontier (used after events)."""
        if not mids:
            return
        order = self.greedy_order(mids)
        _, recs, drop = self.decode(order, now, record=True)
        self.commit(recs, drop)

    # ------------------------------------------------------------ event support

    def commit(self, recs, drop):
        """Install decoded assignments: queue per ship, route-key index, mission status."""
        touched = set()
        for a in recs:
            self.assign[a.mid] = a
            self.queues[a.sid].append(a)
            for k in a.keys:
                self.key_users.setdefault(k, set()).add(a.mid)
            self.missions[a.mid].status = 1
            touched.add(a.sid)
        for mid in drop:
            self.missions[mid].status = 0
        for sid in touched:
            self.refront(sid)

    def _unlink(self, a):
        for k in a.keys:
            s = self.key_users.get(k)
            if s:
                s.discard(a.mid)

    def cut(self, sid, idx):
        """Remove queue[idx:] of ship `sid`; the freed missions become pending."""
        q = self.queues[sid]
        freed = []
        for a in q[idx:]:
            self._unlink(a)
            self.assign.pop(a.mid, None)
            self.missions[a.mid].status = 0
            freed.append(a.mid)
        del q[idx:]
        self.refront(sid)
        return freed

    def first_unstarted(self, sid, now):
        q = self.queues[sid]
        for i, a in enumerate(q):
            if a.depart >= now and not a.loaded:
                return i
        return len(q)

    def affected_by_keys(self, keys, now):
        """Group assignments that use invalidated routes (not yet departed) by ship."""
        res = {}
        for k in keys:
            for mid in self.key_users.get(k, ()):
                a = self.assign.get(mid)
                if a is None or a.depart < now or a.loaded:
                    continue
                q = self.queues[a.sid]
                i = q.index(a)
                if a.sid not in res or i < res[a.sid]:
                    res[a.sid] = i
        return res

    def pending(self, now):
        return [m.id for m in self.missions if m.status == 0 and m.deadline > now]

    def all_unstarted(self, now):
        freed = []
        for sid in range(len(self.ships)):
            freed += self.cut(sid, self.first_unstarted(sid, now))
        return freed
