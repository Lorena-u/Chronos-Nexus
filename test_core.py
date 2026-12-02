import itertools
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from chronos.config import Config
from chronos.flow import MCMF
from chronos.galaxy import PID
from chronos.generator import DATASETS, generate
from chronos.infra import Facility, _core, _dp, solve
from chronos.planner import ResourcePlanner
from chronos.router import Router
from chronos.sim import Simulation
from chronos.stats import Stats

def small_world(seed=1, sizes=(100, 500, 50)):
    cfg = Config(seed=seed)
    sim = Simulation(cfg, sizes=sizes)
    return sim

class TestRouting(unittest.TestCase):
    def test_astar_equals_dijkstra(self):
        sim = small_world()
        rt, g = sim.rt, sim.g
        rng = random.Random(5)
        for _ in range(60):
            s, d = rng.randrange(g.n), rng.randrange(g.n)
            for pi in range(3):
                a, _ = rt._astar(s, d, pi, False)
                b, _ = rt._astar(s, d, pi, True)
                self.assertEqual(a is None, b is None)
                if a:
                    self.assertAlmostEqual(a.cost, b.cost, places=6)

    def test_alt_stays_admissible_after_deletions_and_insertions(self):
        sim = small_world(2)
        rt, g = sim.rt, sim.g
        rt._ensure_lm(1)
        for e in [i for i in range(g.m) if g.worm[i]]:       # collapse wormholes
            g.avail[e] = False
        rng = random.Random(1)
        for e in rng.sample(range(g.m), 40):                 # block / make routes dangerous
            g.avail[e] = False
        for e in rng.sample(range(g.m), 40):
            g.risk[e] = min(0.9, g.risk[e] * 3 + 0.1); g.refresh_edge(e)
        # insert a new colony with edges and repair landmarks incrementally
        sim._new_colony((500.0, 500.0), 0.0)
        for _ in range(60):
            s, d = rng.randrange(g.n), rng.randrange(g.n)
            a, _ = rt._astar(s, d, 1, False)
            b, _ = rt._astar(s, d, 1, True)
            self.assertEqual(a is None, b is None)
            if a:
                self.assertAlmostEqual(a.cost, b.cost, places=6)

    def test_pareto_is_nondominated(self):
        sim = small_world()
        rt, g = sim.rt, sim.g
        m = sim.sched.missions[0]
        routes = rt.pareto(m.o, m.d)
        self.assertTrue(len(routes) >= 1)
        for a, b in itertools.permutations(routes, 2):
            tol = 1e-9
            dom = a.time <= b.time + tol and a.fuel <= b.fuel + tol and a.psucc >= b.psucc - tol
            strict = a.time < b.time - tol or a.fuel < b.fuel - tol or a.psucc > b.psucc + tol
            self.assertFalse(dom and strict, "returned set contains a dominated route")

class TestFlow(unittest.TestCase):
    def test_mcmf_matches_bruteforce(self):
        rng = random.Random(3)
        for _ in range(25):
            sup = [rng.randint(0, 4) for _ in range(2)]
            dem = [rng.randint(1, 4) for _ in range(2)]
            cost = [[rng.randint(1, 9) for _ in range(2)] for _ in range(2)]
            net = MCMF(6)
            for i in range(2):
                net.add(0, 2 + i, sup[i], 0)
                net.add(4 + i, 1, dem[i], 0)
                for j in range(2):
                    net.add(2 + i, 4 + j, 99, cost[i][j])
            flow, total, _ = net.solve(0, 1)
            best = None
            for f in itertools.product(range(5), repeat=4):
                f00, f01, f10, f11 = f
                if f00 + f01 > sup[0] or f10 + f11 > sup[1] or f00 + f10 > dem[0] or f01 + f11 > dem[1]:
                    continue
                tot, c = f00 + f01 + f10 + f11, f00 * cost[0][0] + f01 * cost[0][1] + f10 * cost[1][0] + f11 * cost[1][1]
                if best is None or (tot, -c) > (best[0], -best[1]):
                    best = (tot, c)
            self.assertEqual((flow, round(total)), best)

def mk(vs, ws):
    out = []
    for v, w in zip(vs, ws):
        f = Facility(); f.value, f.cost = v, float(w); out.append(f)
    return out

class TestKnapsack(unittest.TestCase):
    def brute(self, vs, ws, B):
        best = 0
        for mask in range(1 << len(vs)):
            w = sum(ws[i] for i in range(len(vs)) if mask >> i & 1)
            if w <= B:
                best = max(best, sum(vs[i] for i in range(len(vs)) if mask >> i & 1))
        return best

    def test_core_and_dp_are_optimal_and_feasible(self):
        rng = random.Random(11)
        for _ in range(40):
            n = rng.randint(4, 13)
            ws = [rng.randint(1, 30) for _ in range(n)]
            vs = [rng.randint(1, 50) + w * rng.random() for w in ws]
            B = max(1, sum(ws) // 2)
            facs = mk(vs, ws)
            opt = self.brute(vs, ws, B)
            for mode in ("core", "dp", "bnb"):
                chosen, val, how = solve(facs, B, mode, Stats(), scale=1)
                self.assertLessEqual(sum(facs[i].cost for i in chosen), B + 1e-9)
                self.assertAlmostEqual(val, opt, places=6, msg=f"{mode} {how}")

class TestForecastAndSim(unittest.TestCase):
    def test_spec_example_25_days(self):
        sim = small_world()
        g = sim.g
        r, p = 0, 0
        g.stock[r][p], g.cons[r][p], g.prod[r][p] = 10000.0, 700.0, 300.0
        pl = ResourcePlanner(g, sim.rt, sim.sched, sim.cfg, sim.st)
        self.assertAlmostEqual(pl.first_shortage(r, p, 0.0) / 24.0, 25.0, places=6)

    def test_schedule_feasible_and_events_keep_routes_valid(self):
        sim = small_world(4, (60, 260, 30))
        rep = sim.run()
        g, sc = sim.g, sim.sched
        for sid, q in enumerate(sc.queues):
            sp = sc.ships[sid]
            for a, b in zip(q, q[1:]):
                self.assertLessEqual(a.arrive, b.depart + 1e-9)       # no overlap on one spacecraft
            for a in q:
                m = sc.missions[a.mid]
                self.assertTrue(sp.caps & m.need == m.need)           # capability
                self.assertGreaterEqual(a.load, m.release - 1e-9)     # cannot load before release
        self.assertGreater(rep["missions_completed"], 0)
        self.assertGreater(rep["events_handled"], 0)
        # cached routes never traverse an unavailable edge
        for key, r in sim.rt.cache.items():
            if r is not None:
                for arc in r.arcs:
                    self.assertTrue(g.avail[arc >> 1], "cached route uses an unavailable edge")


    def test_no_mission_is_scheduled_twice_even_with_full_replans(self):
        for replan in ("incremental", "full"):
            sim = Simulation(Config(seed=3, replan=replan), sizes=(60, 260, 30))
            sim.run()
            sc = sim.sched
            seen = {}
            for q in sc.queues:
                for a in q:
                    seen[a.mid] = seen.get(a.mid, 0) + 1
            self.assertTrue(all(v == 1 for v in seen.values()), f"duplicate assignment ({replan})")
            self.assertLessEqual(sim.completed + sim.failed, len(sc.missions))

    def test_invalidation_is_exact(self):
        sim = small_world(6, (60, 260, 30))
        sim.initial_plan()
        g, sc, rt = sim.g, sim.sched, sim.rt
        used = {}
        for key, r in rt.cache.items():
            if r:
                for a in r.arcs:
                    used.setdefault(a >> 1, set()).add(key)
        e = next(iter(used))
        before = set(rt.cache)
        keys = rt.invalidate_edges([e])
        self.assertEqual(keys, used[e])
        self.assertEqual(set(rt.cache), before - keys)   # only dependent routes dropped


if __name__ == "__main__":
    unittest.main()
