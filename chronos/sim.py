"""Discrete simulation: day loop, dynamic events, incremental re-planning, scoring."""
import heapq
import math
import random
import threading
import tracemalloc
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

def peak_mem_mb():
    if not tracemalloc.is_tracing():
        return 0.0

    _, peak = tracemalloc.get_traced_memory()
    return peak / (1024 * 1024)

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
        self._memory_measurement = "tracemalloc (Python-tracked peak memory during simulation)"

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

     # ------------------------------------------------------------------ transfers
    def process_transfers(self, upto):
        g, sched = self.g, self.sched
        for sid, q in enumerate(sched.queues):
            i = self.cursor[sid]
            if i > len(q):
                i = len(q)
            sp = sched.ships[sid]
            while i < len(q):
                a = q[i]
                m = sched.missions[a.mid]
                if not a.loaded:
                    if a.load >= upto:
                        break
                    amt = min(m.amt, a.capl, max(0.0, g.stock[m.res][m.o]))
                    g.stock[m.res][m.o] -= amt
                    a.cargo, a.loaded = amt, True
                    a.ok = (self.rng.random() < a.psucc) and amt > 0
                    self.dispatched += 1
                    self.dist += a.dist; self.fuel += a.fuel
                    self.tcost += sp.opc * (a.arrive - a.depart) + FUEL_PRICE * a.fuel
                    self.risk += 1.0 - a.psucc
                if a.done:
                    i += 1
                    continue
                if a.arrive >= upto:
                    break
                a.done = True
                sched.unindex(m)
                if a.ok:
                    cp = g.cap[m.res][m.d]
                    s = g.stock[m.res][m.d] + a.cargo
                    if s > cp:
                        self.waste += s - cp; s = cp
                    g.stock[m.res][m.d] = s
                    m.status = 2
                    self.completed += 1
                    self.delivered[m.res] += a.cargo
                    late = max(0.0, a.arrive - m.deadline)
                    if late > 0:
                        self.late += 1
                    self.value_done += m.prio * m.imp * math.exp(-late / 24.0) * min(1.0, a.cargo / m.amt)
                    if m.d in self.new_colonies_set:
                        self.colony_served.add(m.d)
                else:
                    m.status = 3
                    self.failed += 1
                    self.lost_cargo += a.cargo
                i += 1
            self.cursor[sid] = i

    new_colonies_set = frozenset()

        # ------------------------------------------------------------------ daily dynamics
    def consume_day(self):
        g = self.g
        loss = {}
        for r in range(NR):
            pr, co, sk, cp = g.prod[r], g.cons[r], g.stock[r], g.cap[r]
            self.demand_w += sum(co) * RES_IMP[r]
            for p in range(g.n):
                s = sk[p] + pr[p] - co[p]
                if s < 0:
                    un = -s
                    s = 0.0
                    self.shortage_units += un
                    self.shortage_w += un * RES_IMP[r]
                    self.short_pairs.add((r, p))
                    if SURV_W[r] > 0:
                        loss[p] = loss.get(p, 0.0) + SURV_W[r] * min(1.0, un / co[p])
                elif s > cp[p]:
                    self.waste += s - cp[p]
                    s = cp[p]
                sk[p] = s
        tw = sum(SURV_W)
        for p, acc in loss.items():
            lost = g.pop[p] * 0.02 * acc / tw
            g.pop[p] -= lost
            self.pop_lost += lost

        # ------------------------------------------------------------------ events
    def _reinsert(self, freed, t):
        if freed:
            self.sched.insert(freed, t)

    def _edge_changed(self, e, t):
        keys = self.rt.invalidate_edges([e])
        aff = self.sched.affected_by_keys(keys, t)
        total = sum(len(q) for q in self.sched.queues)
        nassign = sum(len(self.sched.queues[s]) - i for s, i in aff.items())
        decision = self.meta.replan(nassign, total)
        if decision == "full":
            self.rt.clear()
            freed = self.sched.all_unstarted(t)
            self.sched.plan_all(list(dict.fromkeys(freed + self.sched.pending(t))), t, "greedy", self.cfg.time_budget_s * 0.1)
            self.st.add("full_replans")
            return len(freed)
        freed = []
        for sid, idx in aff.items():
            freed += self.sched.cut(sid, idx)
        self._reinsert(freed, t)
        self.st.add("missions_recomputed", len(freed))
        return len(freed)

    def _pairs_check(self, pairs, t):
        L = self.cfg.lookahead_days * 24.0
        demands = []
        for (r, p) in pairs:
            self.planner.touch(r, p, t)
            ts = self.planner.first_shortage(r, p, t)
            if ts is not None and ts <= L:
                need = self.planner.need(r, p, t, self.planner.cover(t, L))
                if need >= 20:
                    demands.append((r, p, ts, need))
        if demands:
            new = self.planner.allocate(demands, t)
            for m in new:
                self.sched.add_mission(m)
            self.proactive_missions += len(new)
            self._reinsert([m.id for m in new], t)

    def _emergency(self, mid, t):
        self.sched.insert([mid], t)
        m = self.sched.missions[mid]
        if m.status == 1:
            return
        g = self.g
        cands = sorted((s for s in self.sched.ships if s.alive and s.caps & m.need == m.need),
                       key=lambda s: g.euclid(s.loc, m.o))[:3]
        for sp in cands:                       # pre-empt unstarted lower-priority work on nearby ships
            freed = self.sched.cut(sp.id, self.sched.first_unstarted(sp.id, t))
            self.sched.insert([mid] + freed, t)
            self.st.add("preemptions")
            if m.status == 1:
                return

    def _new_mission(self, o, res, amt, prio, dl_h, t):
        g = self.g
        d = o
        for _ in range(3):
            adj = g.adj[d]
            d = g.arc_to[self.rng.choice(adj)] if adj else d
        if d == o:
            return None
        m = make_mission(len(self.sched.missions), o, d, res, amt, t, t + dl_h, prio,
                         round(self.rng.uniform(1.0, 2.0), 2))
        self.sched.add_mission(m)
        return m.id

    def handle(self, t, kind, args):
        g, sched = self.g, self.sched
        self.event_counts[kind] = self.event_counts.get(kind, 0) + 1
        touched = []
        if kind in ("wormhole_collapse", "route_blocked", "pirate_blockade"):
            (e, sev, r) = args
            g.avail[e] = False
            if kind != "wormhole_collapse":
                self.push_event(t + 48 + 72 * sev, "route_restored", e, 0, 0)
            self._edge_changed(e, t)
        elif kind == "route_restored":
            g.avail[args[0]] = True
        elif kind == "route_danger":
            (e, sev, r) = args
            g.risk[e] = min(0.9, g.risk[e] * (1 + 2 * sev) + 0.05 * sev)
            g.refresh_edge(e)
            self._edge_changed(e, t)
        elif kind == "ship_destroyed":
            (sid, sev, r) = args
            sp = sched.ships[sid]
            if not sp.alive:
                return
            sp.alive = False
            q = sched.queues[sid]
            idx = len(q)
            for i, a in enumerate(q):
                if not a.done and a.load >= t:
                    idx = i; break
                if not a.done and a.load < t and a.arrive > t:
                    pass
                    # assignments already loaded and in flight are lost with the ship
            for a in q[:idx]:
                if not a.done and a.arrive > t:
                    a.done = True
                    if not a.loaded:
                        self.process_transfers(t)
                    sched.missions[a.mid].status = 3
                    sched.unindex(sched.missions[a.mid])
                    self.failed += 1
                    self.lost_cargo += a.cargo
            freed = sched.cut(sid, idx)
            self._reinsert(freed, t)
        elif kind == "ship_failure":
            (sid, sev, r) = args
            sp = sched.ships[sid]
            if not sp.alive:
                return
            sp.min_t = max(sp.min_t, t + 24 + 48 * sev)
            freed = sched.cut(sid, sched.first_unstarted(sid, t))
            self._reinsert(freed, t)
        elif kind == "production_drop":
            (p, sev, r) = args
            g.prod[r][p] *= (1.0 - 0.6 * sev)
            touched.append((r, p))
        elif kind == "resource_unavailable":
            (p, sev, r) = args
            lost = g.prod[r][p]
            g.prod[r][p] = 0.0
            self.push_event(t + 72, "prod_restore", p, lost, r)
            touched.append((r, p))
        elif kind == "prod_restore":
            (p, lost, r) = args
            g.prod[r][p] += lost
        elif kind == "population_surge":
            (p, sev, r) = args
            f = 1.0 + 0.5 * sev
            g.pop[p] *= f
            self.total_pop += g.pop[p] * (1 - 1 / f)
            for rr in range(NR):
                g.cons[rr][p] *= f
                touched.append((rr, p))
        elif kind == "new_colony":
            (xy, sev, r) = args
            self._new_colony(xy, t)
        elif kind == "priority_mission":
            (p, sev, r) = args
            mid = self._new_mission(p, r, self.rng.randint(100, 400), 9 + (sev > 0.7), 24 + 48 * (1 - sev), t)
            if mid is not None:
                self._emergency(mid, t)
        elif kind == "emergency_medical":
            (p, sev, r) = args
            cand = self.rt.nearest_targets(p, PID["emergency"],
                                           lambda v: self.planner._avail(4, v) > 150, 1, 3000.0)
            if cand:
                m = make_mission(len(sched.missions), cand[0][0], p, 4, self.rng.randint(100, 300), t,
                                 t + 24 + 36 * (1 - sev), 10, 2.0)            # assignments already loaded and in flight are lost with the ship
                sched.add_mission(m)
                self._emergency(m.id, t)
        elif kind == "facility_done":
            f = self.facs[args[0]]
            for rr, imp in f.res.items():
                g.prod[rr][f.pid] = max(0.0, g.prod[rr][f.pid] + imp)
                touched.append((rr, f.pid))
            self.built_value += f.value
        if touched:
            self._pairs_check(touched, t)

    def _new_colony(self, xy, t):
        g, rng = self.g, self.rng
        pop = int(rng.uniform(500, 4000))
        prod, cons, stock, cap = [], [], [], []
        from .generator import CPC
        for r in range(NR):
            c = max(1.0, pop / 1000.0 * CPC[r])
            prod.append(c * 0.5); cons.append(c); stock.append(c * rng.uniform(2, 8)); cap.append(max(500.0, c * 60))
        p = g.add_planet(xy[0], xy[1], pop, 1, 0, 0.5, 1, prod, cons, stock, cap)
        near = sorted(range(p), key=lambda i: g.euclid(i, p))[:4]
        new_edges = []
        for q in near:
            d = g.euclid(p, q) * 1.1
            tm = d / 10.0
            new_edges.append(g.add_edge(p, q, d, tm, tm * 0.8, tm * 1.5, d * 1.3, 0.08, 500, 0.97))
        self.rt.landmarks_insert(new_edges)
        self.rt.drop_failed()
        self.total_pop += pop
        self.new_colonies.append(p)
        self.new_colonies_set = set(self.new_colonies)
        self.cursor_ok = True
        self._pairs_check([(r, p) for r in range(NR)], t)

    # ------------------------------------------------------------------ main loop
    def run(self):
        cfg, sched = self.cfg, self.sched

        tracing_started_here = not tracemalloc.is_tracing()
        if tracing_started_here:
            tracemalloc.start()

        tracemalloc.reset_peak()

        T0 = time.perf_counter()
        self.initial_plan()
        L = cfg.lookahead_days * 24.0
        for day in range(cfg.horizon_days):
            d0, d1 = day * 24.0, (day + 1) * 24.0
            if day > 0:
                for m in sched.missions:                       # expire hopeless pending missions
                    if m.status == 0 and m.deadline < d0:
                        m.status = 4
                        sched.unindex(m)
                demands = self.planner.scan(d0, L)
                if demands:
                    new = self.planner.allocate(demands, d0)
                    for m in new:
                        sched.add_mission(m)
                    self.proactive_missions += len(new)
                    sched.insert([m.id for m in new], d0)
                pend = sched.pending(d0)
                if pend:
                    sched.insert(sorted(pend, key=lambda i: -sched.missions[i].prio)[:300], d0)
            while self.evq and self.evq[0][0] < d1:
                t, _, kind, args = heapq.heappop(self.evq)
                self.process_transfers(t)
                tt = time.perf_counter()
                self.handle(t, kind, args)
                dt = time.perf_counter() - tt
                if kind in self.EXTERNAL:
                    self.replan_times.append(dt)
            self.process_transfers(d1)
            self.consume_day()
        self.exec_time = time.perf_counter() - T0 + self.gen_time * 0

        result = self.report()

        if tracing_started_here:
            tracemalloc.stop()

        return result

    EXTERNAL = {"wormhole_collapse", "route_blocked", "pirate_blockade", "ship_destroyed", "ship_failure",
                "production_drop", "resource_unavailable", "population_surge", "new_colony",
                "priority_mission", "emergency_medical", "route_danger"}

    # ------------------------------------------------------------------ reporting
    def _start_memory_measurement(self):
        """Start per-run peak RSS sampling, with a stdlib fallback."""
        if psutil is not None:
            self._memory_process = psutil.Process()
            self._memory_peak_rss = self._memory_process.memory_info().rss
            self._memory_stop = threading.Event()

            def sample_rss():
                while not self._memory_stop.wait(0.01):
                    try:
                        self._memory_peak_rss = max(
                            self._memory_peak_rss, self._memory_process.memory_info().rss
                        )
                    except psutil.Error:
                        break
            self._memory_thread = threading.Thread(target=sample_rss, daemon=True)
            self._memory_thread.start()
            self._memory_measurement = "process_rss_sampled_mb"
            return
        
        # Portable fallback: measures Python allocations made during run(), not
        # the complete process RSS or allocations made during __init__.
        self._owns_memory_trace = not tracemalloc.is_tracing()
        if self._owns_memory_trace:
            tracemalloc.start()
        self._memory_trace_active = tracemalloc.is_tracing()
        if self._memory_trace_active:
            self._memory_start_current, _ = tracemalloc.get_traced_memory()
        self._memory_measurement = "tracemalloc_run_increment_mb"

    def _measured_peak_memory_mb(self):
        """Stop memory sampling and return the peak memory observed in run()."""
        if self._memory_peak_mb_cache is not None:
            return self._memory_peak_mb_cache
        if self._memory_process is not None:
            if self._memory_stop is not None:
                self._memory_stop.set()
            if self._memory_thread is not None:
                self._memory_thread.join(timeout=0.2)
            try:
                self._memory_peak_rss = max(
                    self._memory_peak_rss, self._memory_process.memory_info().rss
                )
            except psutil.Error:
                pass

            self._memory_peak_mb_cache = self._memory_peak_rss / (1024.0 * 1024.0)
        elif self._memory_trace_active and tracemalloc.is_tracing():
            _, peak = tracemalloc.get_traced_memory()
            incremental_peak = max(0, peak - self._memory_start_current)
            self._memory_peak_mb_cache = incremental_peak / (1024.0 * 1024.0)
            if self._owns_memory_trace:
                tracemalloc.stop()
        else:
            self._memory_peak_mb_cache = 0.0
        return self._memory_peak_mb_cache

    def route_reduction_sample(self, n=60):
        g, rt = self.g, self.rt
        rng = random.Random(3)
        pairs = [(m.o, m.d) for m in rng.sample(self.sched.missions, min(n, len(self.sched.missions)))]
        dij = alt = 0
        for (s, d) in pairs:
            if s == d:
                continue
            _, a = rt._astar(s, d, PID["balanced"], False)
            _, b = rt._astar(s, d, PID["balanced"], True)
            dij += a; alt += b
        return dij, alt
    def report(self):
        st, c = self.st, self.st.c
        M = self.sched.missions
        tot_val = sum(m.prio * m.imp for m in M) or 1.0
        survival = 1.0 - self.pop_lost / max(1.0, self.total_pop)
        security = 1.0 - self.shortage_w / max(1.0, self.demand_w)
        mission = min(1.0, self.value_done / tot_val)
        dev = min(1.0, self.built_value / self.lp_bound) if self.lp_bound > 0 else 0.0
        exp = (len(self.colony_served) / len(self.new_colonies)) if self.new_colonies else 1.0
        gross = 400 * survival + 200 * security + 150 * mission + 150 * dev + 50 * exp
        disp = max(1, self.dispatched)
        pen = (20 * min(1.0, self.tcost / disp / 500.0) + 20 * min(1.0, self.risk / disp / 0.5)
               + 20 * min(1.0, self.waste / max(1.0, sum(sum(s) for s in self.g.cap))) + 30 * self.failed / disp)
        civ = gross - pen
        dij, alt = self.route_reduction_sample()
        ratio = dij / max(1, alt)
        naive_nodes = c["nodes_explored"] * ratio
        states = c["nodes_explored"] + c["cand_evals"] + c["dp_cells"] + c["bnb_nodes"] + c["flow_arcs"] + c["pareto_labels"]
        naive = naive_nodes + c["naive_cand_evals"] + c["naive_knap_cells"] + c["naive_flow_arcs"]
        reduction = 100.0 * (1.0 - states / naive) if naive > 0 else 0.0
        unsched = sum(1 for m in M if m.status in (0, 4))
        incomplete = sum(1 for m in M if m.status == 1)
        mem = peak_mem_mb()
        rp = self.replan_times
        return {
            "dataset": self.dataset, "planets": self.g.n, "routes": self.g.m, "missions_total": len(M),
            "spacecraft": len(self.sched.ships), "events_handled": int(sum(self.event_counts.get(k, 0) for k in self.EXTERNAL)),
            "civilization_score": round(civ, 1), "gross_score": round(gross, 1), "penalties": round(pen, 1),
            "components": {"survival": round(survival, 4), "resource_security": round(security, 4),
                           "mission_success": round(mission, 4), "development": round(dev, 4), "expansion": round(exp, 3)},
            "population_survival_rate": round(survival, 4),
            "resources_delivered_units": round(sum(self.delivered)),
            "delivered_by_resource": {RES[r]: round(self.delivered[r]) for r in range(NR)},
            "shortage_units": round(self.shortage_units), "shortage_planet_resource_pairs": len(self.short_pairs),
            "resource_waste_units": round(self.waste),
            "missions_completed": self.completed, "missions_failed": self.failed, "missions_late": self.late,
            "missions_unscheduled_or_expired": unsched, "missions_incomplete_at_horizon": incomplete,
            "proactive_missions_generated": self.proactive_missions,
            "total_distance": round(self.dist), "total_fuel": round(self.fuel), "total_transport_cost": round(self.tcost),
            "total_risk_expected_failures": round(self.risk, 2),
            "graph_nodes_explored": int(c["nodes_explored"]), "candidate_solutions_evaluated": int(c["decodes"] + c["knap_items"] * 0),
            "candidate_assignments_evaluated": int(c["cand_evals"]), "states_explored": int(states),
            "search_space_reduction_pct": round(reduction, 2),
            "reduction_breakdown_pct": {
                "routing_ALT_vs_Dijkstra": round(100 * (1 - 1 / ratio), 1),
                "scheduling_candidate_pruning": round(100 * (1 - c["cand_evals"] / max(1, c["naive_cand_evals"])), 1),
                "flow_arc_pruning": round(100 * (1 - c["flow_arcs"] / max(1, c["naive_flow_arcs"])), 1),
                "knapsack_core_cells": round(100 * (1 - (c["dp_cells"] + c["bnb_nodes"]) / max(1, c["naive_knap_cells"])), 1),
                "knapsack_items_fixed": round(100 * c["knap_fixed"] / max(1, c["knap_items"]), 1)},
            "route_cache_hits": int(c["route_cache_hits"]), "route_queries": int(c["route_queries"]),
            "missions_recomputed_by_events": int(c["missions_recomputed"]), "full_replans": int(c["full_replans"]),
            "preemptions": int(c["preemptions"]),
            "avg_replan_time_ms": round(1000 * sum(rp) / len(rp), 3) if rp else 0.0,
            "max_replan_time_ms": round(1000 * max(rp), 3) if rp else 0.0,
            "event_counts": dict(self.event_counts),
            "infrastructure": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in self.infra_info.items()},
            "scheduler_used": self.sched_used, "initial_scheduling_s": round(self.sched_time, 3),
            "initial_scheduler_budget_s": round(self.cfg.time_budget_s * 0.5, 3),
            "initial_scheduler_budget_overrun_s": round(
                max(0.0, self.sched_time - self.cfg.time_budget_s * 0.5), 3
            ),
            "planning_budget_scope": (
                "soft budget for initial scheduler optimization; not a hard cap on total simulation runtime"
            ),
            "initial_allocation_s": round(self.alloc_time, 3),
            "total_execution_time_s": round(self.exec_time, 3), "generation_time_s": round(self.gen_time, 3),
            "peak_memory_mb": round(mem, 1),
            "memory_measurement": self._memory_measurement,
            "predicted_shortages_at_t0": len(self.predicted),
            "predicted_examples": self.predicted[:5],
            "final_competition_score": round(civ - 0.5 * self.exec_time - 0.02 * mem - 10 * self.risk / disp, 1),
            "scheduler_objective": round(getattr(self.sched, 'last_obj', 0.0), 1),
            "ga_history": [round(x, 1) for x in self.sched.last_hist][:200],
            "ls_history": [round(x, 1) for x in self.sched.last_ls_hist][::max(1, len(self.sched.last_ls_hist)//100)],
            "decision_log": st.log[:12],
        }

            