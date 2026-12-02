"""Discrete simulation: day loop, dynamic events, incremental re-planning, scoring."""
import heapq
import math
import random
import sys
import time

from .config import Config
from .galaxy import NR, PID, RES, RES_IMP, SURV_W
from .generator import DATASETS, generate, make_mission
from .infra import facility_values, lp_upper_bound, solve as knap_solve
from .meta import Meta
from .planner import ResourcePlanner
from .router import Router
from .scheduler import FUEL_PRICE, Scheduler
from .stats import Stats

try:
    import resource
except ImportError:      # Windows
    resource = None

def peak_mem_mb():
    if resource is None:
        return float("nan")
    v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return v / 1e6 if sys.platform == "darwin" else v / 1024.0

class Simulation:
    def __init__(self, cfg: Config, dataset="small", sizes=None):
        self.cfg = cfg
        n, m, k = sizes or DATASETS[dataset]
        self.dataset = dataset
        self.st = Stats()
        t = time.perf_counter()
        (self.g, ships, missions, self.facs, self.budget, self.events, self.nb) = generate(
            n, m, k, cfg.seed, cfg.horizon_days)
        self.gen_time = time.perf_counter() - t
        self.H = cfg.horizon_days * 24.0
        self.rng = random.Random(cfg.seed + 5)
        self.rt = Router(self.g, cfg, self.st)
        self.sched = Scheduler(self.g, self.rt, cfg, self.st, ships, missions)
        self.planner = ResourcePlanner(self.g, self.rt, self.sched, cfg, self.st)
        self.meta = Meta(cfg, self.st)
        self.cursor = [0] * len(ships)
        self.total_pop = float(sum(self.g.pop))
        self.pop_lost = 0.0
        self.shortage_units = self.shortage_w = self.demand_w = self.waste = 0.0
        self.short_pairs = set()
        self.delivered = [0.0] * NR
        self.completed = self.failed = self.late = 0
        self.lost_cargo = 0.0
        self.dispatched = 0
        self.dist = self.fuel = self.tcost = self.risk = 0.0
        self.value_done = 0.0
        self.built_value = 0.0
        self.new_colonies = []
        self.colony_served = set()
        self.evq = []
        self.seq = 0
        self.replan_times = []
        self.event_counts = {}
        self.predicted = []              # predicted shortages at t=0
        self.proactive_missions = 0
        self.infra_info = {}

    # ------------------------------------------------------------------ helpers
    def push_event(self, t, kind, *args):
        self.seq += 1
        heapq.heappush(self.evq, (t, self.seq, kind, args))    

    # ------------------------------------------------------------------ initial planning
    def initial_plan(self):
        cfg, g, st = self.cfg, self.g, self.st
        t0 = time.perf_counter()
        facility_values(g, self.facs, self.H)
        mode = self.meta.infra(len(self.facs))
        chosen, val, how = knap_solve(self.facs, self.budget, mode, st)
        self.chosen = chosen
        self.lp_bound = lp_upper_bound(self.facs, self.budget)
        self.infra_info = dict(method=how, chosen=len(chosen), value=val, lp_bound=self.lp_bound,
                               spent=sum(self.facs[i].cost for i in chosen), budget=self.budget,
                               candidates=len(self.facs), time=time.perf_counter() - t0)
        for i in chosen:
            self.push_event(self.facs[i].btime, "facility_done", i)
        for (t, k, tgt, sev, rsel) in self.events:
            self.push_event(t, k, tgt, sev, rsel)

        self.planner.build_heap(0.0)
        L = cfg.lookahead_days * 24.0
        demands = self.planner.scan(0.0, L)
        self.predicted = [(RES[r], p, round(ts / 24.0, 1), round(need)) for (r, p, ts, need) in demands]
        t1 = time.perf_counter()
        new = self.planner.allocate(demands, 0.0)
        for m in new:
            self.sched.add_mission(m)
        self.proactive_missions += len(new)
        self.alloc_time = time.perf_counter() - t1
        mids = [m.id for m in self.sched.missions]
        sm = self.meta.scheduling(len(mids), cfg.time_budget_s * 0.5)
        t2 = time.perf_counter()
        self.sched_used = self.sched.plan_all(mids, 0.0, sm, cfg.time_budget_s * 0.5)
        self.sched_time = time.perf_counter() - t2