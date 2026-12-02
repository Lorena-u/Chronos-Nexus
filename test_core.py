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