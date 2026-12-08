# Chronos Nexus — Autonomous Interstellar Civilization Optimization

Chronos Nexus is a hybrid optimization system that manages a simulated interstellar civilization on a large, dynamic, and uncertain galaxy graph.

The system decides how resources are transported between planets, which spacecraft performs each mission, when missions should be scheduled, which infrastructure should be built, and how to react to unexpected events.

The main goal is to maximize civilization performance while reducing execution time, memory usage, and the number of explored states.

No external optimization libraries are used. The algorithms, including A*/ALT, Pareto search, min-cost flow, knapsack solvers, genetic algorithms, local search, and incremental re-planning, are implemented in this repository.

---

## 1. Quick Start

**Requirements:** Python 3.9 or newer.

No external packages are required for the basic simulation. Optional packages:

- `psutil` — process memory measurement.
- `matplotlib` — benchmark charts.

### Run the simulation

```bash
python3 main.py --dataset small --seed 1
python3 main.py --dataset medium --seed 1
python3 main.py --dataset small --baseline
python3 main.py --dataset small --sched greedy_ls
python3 main.py --dataset small --json results/report.json
```

### Run unit tests

```bash
python3 -m unittest discover -s . -p "test_core.py" -v
```

### Run experiments

```bash
python3 benchmark.py --quick
python3 benchmark.py --only e1,e3
python3 benchmark.py --large
python3 benchmark.py --xl
```

The benchmark generates JSON result files and, when Matplotlib is installed, PNG charts in the `results/` directory.

### Main arguments

| Argument | Description | Default |
|---|---|---|
| `--dataset` | `tiny`, `small`, `medium`, `large`, `extreme` | `small` |
| `--seed` | Random seed | `1` |
| `--time-budget` | Planning time budget in seconds | `60.0` |
| `--baseline` | Uses the baseline configuration | Off |
| `--sched` | Scheduler selection | `auto` |
| `--json` | Saves the simulation report as JSON | None |

### Repository structure

| File | Responsibility |
|---|---|
| `chronos/galaxy.py` | Dynamic galaxy graph and resource model |
| `chronos/router.py` | Dijkstra, A*, ALT, Pareto search, route cache |
| `chronos/flow.py` | Minimum-cost flow |
| `chronos/planner.py` | Shortage forecasting and resource allocation |
| `chronos/scheduler.py` | Mission scheduling, GA, local search |
| `chronos/infra.py` | Knapsack algorithms |
| `chronos/meta.py` | Algorithm selection and re-planning policy |
| `chronos/sim.py` | Simulation, events, scoring and statistics |
| `chronos/generator.py` | Synthetic galaxy and event generation |
| `benchmark.py` | Performance experiments |
| `test_core.py` | Unit tests |

---

## 2. Formal Problem Definition

The system operates on a dynamic weighted graph:

$$
G=(V,E)
$$

where:

- \(V\) represents planets and stations.
- \(E\) represents routes between locations.
- \(R\) represents available resources.
- \(S\) represents spacecraft.
- \(M\) represents missions.
- \(F\) represents candidate infrastructure facilities.
- \(B\) represents the available construction budget.
- \(Ev\) represents dynamic events.

Over a simulation horizon of \(H\) days, the system must:

1. Find suitable routes for missions.
2. Transport resources and prevent shortages.
3. Assign missions to spacecraft and determine departure times.
4. Select infrastructure within the available budget.
5. React to dynamic events and repair affected decisions.
6. Minimize computational cost while maximizing civilization performance.

The main objective is to maximize the Civilization Score while maintaining feasible routes, schedules, resource transfers, and infrastructure decisions.

---

## 3. Assumptions

The simulation uses the following assumptions:

- Routes are undirected and represented by two directed arcs.
- Travel time is uncertain and represented by a minimum and maximum value.
- Planning uses the expected travel time adjusted by part of the uncertainty range.
- Route failures are independent.
- Events are processed at their scheduled timestamps.
- Resource stocks are updated once per simulated day.
- Large resource demands are divided into chunks of 300 units.
- Spacecraft load resources at the origin and unload them at the destination.
- A mission is feasible only if its fuel requirement does not exceed spacecraft capacity.
- Infrastructure value is estimated before construction.
- The galaxy and its events are generated synthetically.
- Score weights are predefined design choices.

---

## 4. Mathematical Formulation

### 4.1 Routing

Each route has a cost depending on the mission profile:

$$
c_\pi(e)=w_1dist(e)+w_2fuel(e)
$$

$$
+w_3\left(time(e)+0.25(t_{max}-t_{min})\right)
+w_4(1-p(e))
$$

where:

$$
p(e)=(1-risk(e))\cdot rel(e)
$$

The mission profile determines the importance of distance, fuel, time, and risk.

| Profile | Distance | Fuel | Time | Risk |
|---|---:|---:|---:|---:|
| Cargo | 1.0 | 1.0 | 0.3 | 40 |
| Balanced | 0.5 | 0.5 | 0.5 | 80 |
| Emergency | 0.1 | 0.1 | 2.0 | 150 |

Emergency missions use Pareto search over travel time, fuel consumption, and route failure probability.

### 4.2 Resource Allocation

For each resource, the system considers supply nodes, demand nodes, and transportation costs.

The objective is to minimize transportation cost and shortage penalties:

$$
\min \sum_{s,d}x_{sd}\frac{c_{sd}}{300}
+\sum_d\pi_du_d
$$

Subject to:

$$
\sum_d x_{sd}\leq a_s
$$

$$
\sum_s x_{sd}+u_d=n_d
$$

$$
x_{sd}\geq0,\quad u_d\geq0
$$

where:

- \(a_s\) is available supply.
- \(n_d\) is demand.
- \(x_{sd}\) is the quantity transported.
- \(u_d\) is unmet demand.
- \(\pi_d\) is the shortage penalty.

Suppliers maintain a reserve of 10 days of their own consumption.

### 4.3 Mission Scheduling

Each mission has an origin, destination, resource, amount, release time, deadline, priority, and importance.

The scheduler evaluates possible spacecraft assignments using mission value, reliability, lateness, operating cost, and fuel consumption.

A simplified objective is:

$$
\max\sum_{m\in M}net(m)
$$

The schedule must respect:

- Spacecraft capability.
- Fuel capacity.
- Cargo capacity.
- Route capacity.
- Mission release times and deadlines.
- Sequential spacecraft availability.

### 4.4 Infrastructure Selection

Infrastructure construction is modeled as a 0/1 knapsack problem:

$$
\max\sum_i v_ix_i
$$

Subject to:

$$
\sum_i c_ix_i\leq B
$$

$$
x_i\in\{0,1\}
$$

where \(v_i\) is facility value and \(c_i\) is construction cost.

### 4.5 Civilization Score

The simulator evaluates civilization performance using survival, security, mission success, development, and expansion.

The score also considers transportation cost, risk, waste, and failed missions.

The final reported score includes computational cost:

$$
FinalScore=Civ-0.5T-0.02Memory-10\frac{risk}{dispatched}
$$

where \(T\) is execution time in seconds and `Memory` is measured in MB.

---

## 5. System Architecture and Data Structures

Chronos Nexus is divided into modules, each responsible for a specific optimization task.

| Structure | Purpose |
|---|---|
| Adjacency lists | Represent connections between planets |
| Edge attribute arrays | Store route distance, fuel, time, and risk |
| Binary heaps | Support priority-based searches |
| Route cache | Reuse previously calculated routes |
| Edge-to-route index | Invalidate routes affected by events |
| ShipGrid | Find nearby candidate spacecraft |
| Assignment queues | Track missions assigned to each spacecraft |
| Event priority queue | Process events in chronological order |
| Landmark tables | Support ALT heuristic calculations |
| Prefix sums | Support knapsack fractional bounds |

The modular architecture allows each algorithm to operate independently while sharing information through the simulation layer.

---

## 6. Algorithm Design

### 6.1 Dijkstra and A* with ALT

Dijkstra is implemented as a baseline shortest-path algorithm.

A* with ALT uses landmark distances to estimate the remaining cost to the destination.

The heuristic is:

$$
h(v)=\max_{L}|d(L,t)-d(L,v)|
$$

Landmark distances are calculated using static base costs. This allows the heuristic to remain a lower bound when routes are removed or their costs increase.

New connections are handled through incremental landmark updates.

**Main steps:**

1. Select landmarks.
2. Calculate distances from landmarks.
3. Initialize the priority queue.
4. Expand the node with the lowest estimated total cost.
5. Update neighboring nodes.
6. Stop when the destination is reached.

#### Pseudocode: A* with ALT

```text
A_STAR_ALT(source, destination):

    initialize distance[source] = 0
    initialize priority queue
    insert source into priority queue

    while priority queue is not empty:

        current = extract node with lowest priority

        if current == destination:
            return reconstruct path

        for each neighbor of current:

            new_cost = distance[current] + edge_cost(current, neighbor)

            if new_cost < distance[neighbor]:

                distance[neighbor] = new_cost
                previous[neighbor] = current

                heuristic = ALT(current, destination)
                priority = new_cost + heuristic

                insert or update neighbor in priority queue

    return no path
```

This pseudocode describes the main A* search process. The ALT heuristic uses precomputed landmark distances.

### 6.2 Bounded Pareto Search

Emergency missions require more than one optimization objective.

Pareto search evaluates:

- Travel time.
- Fuel consumption.
- Failure probability.

To reduce the search space, the implementation uses:

- Epsilon-dominance.
- A maximum number of labels per node.
- A restricted search corridor.
- Destination-based pruning.
- A maximum of 20,000 queue expansions.

The resulting Pareto front is approximate rather than guaranteed to contain every optimal route.

### 6.3 Minimum-Cost Flow

Resource allocation uses the successive shortest path algorithm with Johnson potentials.

The algorithm:

1. Builds a network of suppliers and demand nodes.
2. Selects promising suppliers.
3. Calculates reduced costs.
4. Finds affordable augmenting paths.
5. Updates supply and demand.
6. Stops when no beneficial augmentation remains.

The implementation also limits the number of candidate suppliers per demand.

#### Pseudocode: Minimum-Cost Flow

```text
MIN_COST_FLOW(network):

    initialize total_flow = 0
    initialize total_cost = 0
    initialize node potentials

    while a beneficial augmenting path exists:

        calculate reduced costs using potentials

        find shortest path in residual network

        if no valid path exists:
            break

        determine available capacity on the path

        augment flow along the path

        update residual capacities
        update node potentials

        total_flow = total_flow + augmented_flow
        total_cost = total_cost + path_cost

    return total_flow, total_cost
```

The implementation uses Johnson potentials and reduced costs to find efficient augmenting paths.

### 6.4 Mission Scheduling: Greedy, GA and Local Search

A schedule is represented as a permutation of missions.

A decoder processes the permutation and assigns each mission to a suitable spacecraft.

The implementation uses three approaches:

- **Greedy:** Orders missions by priority and deadline.
- **Genetic Algorithm (GA):** Improves mission ordering using a population of candidate solutions.
- **Local Search (LS):** Improves the best solution through iterative changes.

The hybrid GA+LS approach combines global exploration with local improvement.

The meta-optimization layer can reduce the search effort when the available time budget is limited.

#### Pseudocode: Genetic Algorithm with Local Search

```text
GA_WITH_LOCAL_SEARCH(missions):

    generate initial population

    evaluate all schedules

    repeat for each generation:

        select parent schedules

        create new schedules using crossover

        apply mutation

        evaluate new schedules

        keep the best candidates

    best = best schedule in population

    repeat local search:

        generate a neighboring schedule

        evaluate neighboring schedule

        if neighbor is better:
            best = neighbor

    return best
```

The pseudocode shows the general optimization process. The schedule decoder evaluates feasibility and objective value.

### 6.5 Infrastructure: Knapsack Solvers

The infrastructure module includes:

- Greedy selection.
- Dynamic Programming.
- Branch and Bound.
- A modified core knapsack solver.

The core solver uses fractional bounds to fix variables that cannot improve the current solution. The remaining items are solved using DP or Branch and Bound.

This reduces the number of items that need to be considered on suitable instances.

#### Pseudocode: Core Knapsack

```text
CORE_KNAPSACK(items, budget):

    calculate value-to-cost ratios

    sort items by ratio

    calculate fractional upper bounds

    identify variables that can be fixed

    create reduced problem with remaining items

    if reduced problem is suitable for DP:
        solve using Dynamic Programming
    else:
        solve using Branch and Bound

    combine fixed decisions with reduced solution

    return selected items
```

The exact solving method depends on the reduced instance and the implementation's selection policy.

### 6.6 Other Algorithms

The repository also keeps simpler algorithms for comparison:

- Plain Dijkstra.
- Greedy resource allocation.
- Greedy ratio knapsack.
- Full Dynamic Programming.
- Branch and Bound.

These implementations provide baselines for evaluating the optimized approaches.

---

## 7. Meta-Optimization Layer

The meta-optimization layer selects algorithms based on problem size, urgency, and computational budget.

| Subproblem | Strategy |
|---|---|
| Routing | Dijkstra or A* with ALT |
| Emergency routing | Bounded Pareto search |
| Resource allocation | Min-cost flow |
| Mission scheduling | Greedy, GA and local search |
| Infrastructure | Core knapsack solver |
| Event handling | Incremental or full re-planning |

The system can reduce the scheduling effort when a complex optimization method becomes too expensive.

This allows Chronos Nexus to balance solution quality and execution time.

---

## 8. Dynamic Events and Incremental Re-planning

The simulation supports several types of events:

- Route blockage.
- Wormhole collapse.
- Pirate blockade.
- Increased route danger.
- Spacecraft destruction.
- Spacecraft mechanical failure.
- Production decrease.
- Temporary resource unavailability.
- Population increase.
- New colony.
- Priority mission.
- Emergency medical request.

When an event occurs, the system identifies which decisions are affected.

Instead of rebuilding the entire plan, incremental re-planning updates affected routes and mission assignments.

For example:

| Event | Recalculated information |
|---|---|
| Route blocked | Routes using the affected edge |
| Spacecraft destroyed | Its unstarted missions |
| Spacecraft failure | Affected spacecraft queue |
| Production decrease | Forecasts for affected resources |
| New colony | Landmark distances and new connections |
| Emergency mission | Suitable spacecraft assignments |

Already-started missions are not cancelled by ordinary re-planning.

---

## 9. Prediction and Uncertainty

### Prediction

The system estimates when a planet may run out of a resource.

If daily consumption exceeds production:

$$
\Delta=production-consumption<0
$$

then the estimated time until shortage is:

$$
T_{shortage}=\frac{stock}{|\Delta|}
$$

For example, if a planet has 10,000 units and loses 400 units per day:

$$
T_{shortage}=\frac{10000}{400}=25\ days
$$

Planned incoming deliveries are included in the forecast to avoid ordering the same resources twice.

A priority queue helps process predicted shortages efficiently.

### Uncertainty

The system accounts for uncertainty in route travel time and reliability.

- Travel time includes an uncertainty adjustment.
- Route reliability contributes to mission success probability.
- The simulation samples mission success using the calculated probability.
- Emergency routing considers both travel time and reliability.

---

## 10. Search-Space Reduction

Chronos Nexus uses several techniques to reduce unnecessary computation.

| Technique | Purpose |
|---|---|
| ALT heuristic | Reduces the number of explored routing nodes |
| Route cache | Avoids repeated route calculations |
| Edge-to-route index | Updates only affected cached routes |
| K-nearest spacecraft | Reduces candidate spacecraft evaluations |
| Supplier pruning | Reduces resource allocation connections |
| Core knapsack | Reduces the number of items considered |
| Pareto dominance | Removes inferior route labels |
| Incremental re-planning | Recalculates affected mission assignments |
| Time-aware degradation | Reduces scheduling complexity when needed |

The benchmark experiments measure these reductions using explored nodes, candidate evaluations, flow arcs, and DP cells.

---

## 11. NP-Hard Components

Some optimization problems in Chronos Nexus are computationally difficult.

| Component | Problem | Approach |
|---|---|---|
| Infrastructure | 0/1 Knapsack (NP-hard) | Greedy, DP, B&B and core solver |
| Mission scheduling | Combinatorial scheduling with time windows | Greedy, GA and local search |
| Multi-objective routing | Potentially exponential Pareto front | Bounded Pareto search |
| Resource allocation | Minimum-cost flow | Polynomial-time flow algorithm |

Dynamic Programming is pseudo-polynomial for knapsack, with complexity depending on the number of items and the scaled budget.

Genetic Algorithms and local search are heuristics. They improve solution quality but do not guarantee a global optimum.

Branch and Bound can provide an exact solution if it finishes without reaching its node limit.

---

## 12. Complexity Analysis

Let:

- \(V\) = number of graph nodes.
- \(E\) = number of graph edges.
- \(L\) = number of landmarks.
- \(M\) = number of missions.
- \(S\) = number of spacecraft.
- \(n\) = number of infrastructure items.
- \(B\) = scaled knapsack budget.
- \(K\) = number of candidate spacecraft or suppliers.
- \(A\) = number of flow augmentations.
- \(P\) = population size.
- \(G\) = number of genetic algorithm generations.
- \(D\) = cost of decoding one schedule.
- \(I\) = number of local-search iterations.

The following table presents general theoretical worst-case time and space bounds. Actual performance depends on input structure, pruning, and implementation details.

| Algorithm | Time complexity (worst case) | Space complexity |
|---|---|---|
| Dijkstra (binary heap) | \(O((V+E)\log V)\) | \(O(V+E)\) |
| A* with ALT | \(O((V+E)\log V)\) | \(O(V+E+LV)\) |
| Landmark preprocessing | \(O(L(V+E)\log V)\) | \(O(LV)\) |
| Bounded Pareto search | Depends on label limit and queue expansion limit | Depends on stored labels |
| Successive shortest path (Min-Cost Flow) | \(O(AE\log V)\) with non-negative reduced costs and binary heap | \(O(V+E)\) |
| Greedy knapsack | \(O(n\log n)\) | \(O(n)\) |
| DP knapsack | \(O(nB)\) | \(O(B)\) with a one-dimensional table |
| Branch and Bound | \(O(2^n)\) | \(O(n)\) search depth |
| Mission decoder | Depends on missions and candidate spacecraft | \(O(M+S)\) |
| Genetic Algorithm | \(O(P\cdot G\cdot D)\) | \(O(PM)\) |
| Local Search | \(O(I\cdot D)\) | \(O(M)\) |

### Complexity notes

- Dijkstra has a worst-case bound of \(O((V+E)\log V)\) when implemented with a binary heap.
- A* with ALT has the same worst-case asymptotic bound as Dijkstra, although the heuristic can reduce the number of explored nodes in practice.
- Landmark preprocessing requires running shortest-path calculations from the selected landmarks.
- Min-cost flow complexity depends on the number of augmentations and the size of the residual network. The number of augmentations is not necessarily equal to the total number of transported units.
- DP knapsack is pseudo-polynomial because its complexity depends on the numerical budget \(B\).
- Branch and Bound has exponential worst-case time complexity, although pruning can reduce the search significantly.
- Genetic Algorithm complexity depends on population size, number of generations, and the cost of evaluating each schedule.
- Local Search complexity depends on the number of iterations and the cost of evaluating neighboring schedules.
- The bounded Pareto search limits queue expansions to 20,000. Therefore, it does not guarantee the complete Pareto front.

The average running time of these algorithms depends on the distribution and structure of the input. The worst-case bounds are used here because they provide a general theoretical guarantee.

---

## 13. Correctness Analysis

The implementation is supported by unit tests and algorithmic properties.

| Component | Correctness property |
|---|---|
| Dijkstra | Finds a shortest path with non-negative edge costs |
| A* with ALT | Preserves optimal path cost when the heuristic is admissible and consistent |
| Min-cost flow | Finds an optimal flow for the modeled network when the algorithm completes |
| Knapsack DP | Finds an optimal solution for the scaled instance |
| Branch and Bound | Can find an exact solution when not truncated |
| Scheduler decoder | Enforces spacecraft capability, fuel and cargo constraints |
| Route invalidation | Removes cached routes that use a changed edge |
| Forecasting | Calculates shortage time under the linear model |
| Pareto search | Returns non-dominated routes, but not necessarily the complete front |
| GA and Local Search | Improve candidate schedules without guaranteeing global optimality |

The tests include comparisons between A* and Dijkstra, flow and brute force, and core knapsack and DP.

The scheduler tests also verify feasibility and prevent duplicate mission assignments.

---

## 14. Experimental Methodology

Experiments use synthetic galaxies generated by `generator.py`.

The datasets have the following nominal sizes:

| Dataset | Planets | Routes | Missions |
|---|---:|---:|---:|
| Tiny | 30 | 120 | 15 |
| Small | 100 | 500 | 50 |
| Medium | 1,000 | 10,000 | 500 |
| Large | 10,000 | 100,000 | 5,000 |
| Extreme | 100,000 | 1,000,000 | 50,000 |

The actual number of missions can be higher because the simulation may generate proactive, emergency, and priority missions.

The main evaluation metrics are:

- Civilization score.
- Completed and failed missions.
- Resource shortages.
- Explored states and nodes.
- Re-planning time.
- Execution time.
- Peak memory usage.

The benchmark contains seven experiment groups:

| Experiment | Description |
|---|---|
| E1 | Scalability |
| E2 | Baseline versus optimized system |
| E3 | Routing comparison |
| E4 | Scheduling comparison |
| E5 | Knapsack comparison |
| E6 | Min-cost flow versus greedy allocation |
| E7 | Re-planning and proactive look-ahead |

Execution times are measured on the author's machine and can vary depending on hardware and system load.

---

## 15. Experimental Results

### 15.1 Scalability

The following results are from the recorded reference runs.

| Dataset | Planets | Routes | Missions | Completed | Failed | Score | States explored | Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tiny | 30 | 120 | 21 | 16 | 0 | 911.8 | 66,465 | 0.57 s |
| Small | 102 | 508 | 93 | 74 | 9 | 905.0 | 206,247 | 1.74 s |
| Medium | 1,005 | 10,019 | 751 | 559 | 36 | 869.6 | 1,028,356 | 1.42 s |
| Large | 10,000 | 100,000 | 6,269 | 6,003 | 382 | 880.2 | 32,507,504 | 83.1 s |
| Extreme | 100,000 | 1,000,000 | — | — | — | — | — | Not tested |

The extreme dataset has not been evaluated in the reference experiments.

The large dataset required significantly more computation, especially during infrastructure selection.

### 15.2 Baseline vs. Optimized System

Small dataset:

| Metric | Baseline | Chronos Nexus |
|---|---:|---:|
| Score | 904.2 | 903.1 |
| Execution time | 0.65 s | 1.74 s |
| States explored | 240,827 | 211,033 |
| Average re-planning | 12.46 ms | 0.29 ms |
| Shortage units | 50 | 59 |
| Completed missions | 79 | 73 |

On the small dataset, the baseline is faster and has a slightly higher score.

Chronos Nexus explores fewer states and performs re-planning considerably faster. Its optimization overhead becomes more relevant when the problem size increases.

### 15.3 Routing

| Dataset | Dijkstra nodes/query | ALT nodes/query | Reduction | Dijkstra ms | ALT ms |
|---|---:|---:|---:|---:|---:|
| Small | 53 | 13 | 75.9% | 0.176 | 0.092 |
| Medium | 501 | 98 | 80.5% | 2.905 | 0.937 |

ALT returns the same route costs as Dijkstra in the tested queries.

On the medium dataset, ALT explores approximately 80.5% fewer nodes and is faster per query.

### 15.4 Scheduling

Small dataset, 30-second budget:

| Method | Objective | Gain vs. greedy | Time |
|---|---:|---:|---:|
| Greedy | 21,360.1 | — | 0.02 s |
| Greedy + LS | 23,591.3 | 10.45% | 0.46 s |
| GA | 24,293.9 | 13.74% | 0.70 s |
| GA + LS | 24,514.6 | 14.77% | 1.10 s |

GA + LS produces the highest objective among the tested methods.

Greedy remains the fastest option, making it useful for larger instances where computation time is limited.

### 15.5 Infrastructure

Selected results from the knapsack experiments:

| Instance | n | Greedy | B&B | DP | Core |
|---|---:|---:|---:|---:|---:|
| Random | 200 | 3,295.18 | 3,295.58 | 3,295.58 | 3,295.58 |
| Random | 1,000 | 16,390.58 | 16,392.77 | 16,392.77 | 16,392.77 |
| Random | 3,000 | 48,431.41 | 48,434.12 | Skipped | 48,434.12 |
| Random-ratio | 3,000 | 25,141.94 | 25,147.62 | Skipped | 25,147.62 |
| Strongly correlated | 1,500 | 13,585.18 | 13,606.77* | 13,610.62 | 13,592.27* |

* B&B and Core+B&B were truncated by the node limit.

The core solver reaches the same value as B&B on the tested random instances while reducing the search effort.

The strongly-correlated instance is more difficult. In this case, DP obtains the highest recorded value, while the node-limited B&B approaches are not guaranteed to be optimal.

### 15.6 Resource Allocation

| Supply | Method | Unmet units | Transport cost | Penalty | Total objective |
|---|---|---:|---:|---:|---:|
| Ample | Greedy nearest | 14 | 21,960 | 251 | 22,210 |
| Ample | Min-cost flow | 0 | 21,976 | 241 | 22,217 |
| Scarce | Greedy nearest | 7,991 | 27,404 | 126,331 | 153,735 |
| Scarce | Min-cost flow | 7,933 | 27,477 | 125,472 | 152,949 |

With ample supply, min-cost flow satisfies all demand, although its total objective is slightly higher.

With scarce supply, it reduces unmet demand and improves the total objective compared with greedy allocation.

### 15.7 Dynamic Re-planning

| Method | Average re-plan | Maximum re-plan | Score | Total time |
|---|---:|---:|---:|---:|
| Incremental | 6.07 ms | 807.0 ms | 887.0 | 3.24 s |
| Full | 71.52 ms | 770.3 ms | 892.6 | 9.20 s |

Incremental re-planning is approximately 11.8 times faster on average and reduces total execution time.

Full re-planning achieves a slightly higher score, while incremental re-planning reduces computational overhead.

### Proactive Look-ahead

| Policy | Shortage units | Shortage pairs | Survival | Score |
|---|---:|---:|---:|---:|
| 14-day proactive | 438 | 26 | 1.0000 | 887.0 |
| 3-day look-ahead | 1,425 | 36 | 0.9999 | 888.2 |
| 1-day reactive | 7,772 | 72 | 0.9996 | 878.5 |

The 14-day proactive policy produces the fewest shortage units and the highest survival rate.

The 3-day policy obtains a slightly higher score, showing that early deliveries can also introduce transportation costs and risks.

---

## 16. Algorithm Comparison and Scalability

| Problem | Algorithm | Main advantage | Limitation |
|---|---|---|---|
| Routing | Dijkstra | Exact shortest path | Explores more nodes |
| Routing | A* + ALT | Fewer explored nodes | Requires landmark memory |
| Routing | Pareto | Multiple route trade-offs | Approximate and bounded |
| Allocation | Greedy | Very fast | Local decisions |
| Allocation | Min-cost flow | Global optimization on modeled network | Higher computational cost |
| Scheduling | Greedy | Fast and simple | Lower solution quality |
| Scheduling | GA + LS | Better scheduling objective | More computation |
| Infrastructure | DP | Exact for scaled instance | High memory and time cost |
| Infrastructure | B&B | Strong pruning on suitable instances | Exponential worst case |
| Infrastructure | Core | Reduces the remaining search problem | Less effective on difficult instances |
| Re-planning | Incremental | Faster updates | Can slightly reduce solution quality |

The experiments show that the optimized algorithms can reduce search effort significantly, especially in routing and incremental re-planning.

However, the best algorithm depends on the size and characteristics of the input.

---

## 17. Limitations

- The computational time budget is soft and does not limit every simulation phase.
- The extreme dataset has not been evaluated.
- Pure Python execution becomes expensive on very large graphs.
- On small datasets, the baseline can be faster and achieve a slightly higher score.
- Incremental re-planning can produce a slightly lower score than full re-planning.
- Pareto search is bounded and does not guarantee the complete Pareto front.
- GA and local search do not guarantee a global optimum.
- Branch and Bound may be truncated by a node limit.
- The galaxy and events are synthetic.
- Route failures are modeled as independent events.
- Score weights are predefined and can affect algorithm comparisons.
- Most experiments use a limited number of random seeds.

---

## 18. Conclusions and Future Work

Chronos Nexus combines several algorithmic techniques to manage a dynamic interstellar civilization.

The system uses A* with ALT for efficient routing, Pareto search for emergency missions, min-cost flow for resource allocation, GA and local search for scheduling, and a modified core knapsack solver for infrastructure selection.

Incremental re-planning allows the simulation to react to events without rebuilding every decision.

The experiments demonstrate:

- 76–81% fewer explored routing nodes with ALT.
- Improved scheduling objective using GA + LS.
- Reduced search effort through core knapsack.
- Faster average re-planning with the incremental approach.
- Fewer shortages with proactive resource planning.

### Future Improvements

1. Introduce hard time and memory limits across all optimization phases.
2. Evaluate the extreme dataset.
3. Improve incremental scheduling repair.
4. Run more experiments with different random seeds.
5. Include correlated route failure models.
6. Compare scheduling heuristics against exact solvers on small instances.
7. Add automated testing through CI.
8. Add documentation for optional dependencies.

---

Chronos Nexus demonstrates how different algorithmic techniques can work together to solve a complex dynamic optimization problem while balancing solution quality and computational efficiency.
