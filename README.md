# Chronos-Nexus
Autonomous Interstellar Civilization Optimization


 1. Project Overview

Chronos Nexus is an algorithmic optimization project that simulates and manages an autonomous interstellar civilization distributed across a large, dynamic galaxy.
The system coordinates multiple interconnected components, including planets, colonies, spacecraft, resources, transportation routes, missions, and infrastructure.
It combines graph algorithms, optimization techniques, scheduling strategies, and simulation methods to make decisions under resource, capacity, and time constraints.
The main focus is to improve decision-making efficency while maintaining feasible solution in an environment that continuously charges.


 2. Problem Description

Managing an interstellar civilization involves solving several computationally challenging optimization problems.
The system must determine:

-Which routes spacecraft should use to reach their destinations.
-How limited resources should be distributed among planets and colonies.
-How missions should be assigned and scheduled.
-Which infrastructure investments should be selected under a limited budget.
-How to respond to unexpected events whithout unnecessarily recomputing the entire solution.

The environment includes dynamic conditions such as route blockages, spacecraft failures, resource shortages, population changes, and emergency missions.
Chronos Nexus integrates these problems into a unified simulation and optimization framework.


 3. Project Objectives

The main objectives of Chronos Nexus are:

- Model the galaxy as a large dynamic weighted graph.
- Represent planets, colonies, stations, spacecraft, resources, missions and infrastructure.
-Find efficient routes between locations.
-Support multi-objective route evaluation.
- Optimize resource allocation.
- Schedule missions while respecting operational constraints.
- Optimize infrastructure development using limited resources.
-Select infrastructure investments under a limited budget.
-Respond to dynamic events through re-planning.
- Predict future resource shortages.
- Reduce computational complexity through optimization techniques.
- Evaluate algorithm performance using datasets of increasing size.

 4. Implement Algorithmic Techniques

Chronos Nexus combines several algorithmic approaches.

 Route Planning
Resource Flow: Minimum-Cost Flow and Greedy Allocation.
Infrastructure Optimization: Greedy, Dynamic Programming, Branch and Bound, and Core-based Optimization.
Re-planning: Incremental and Full Re-planning.
- Dijkstra's Algorithm: Finds shortest paths using non-negative edge weights.
- A* Search: Uses heuristic guidance to accelerate route search.
- ALT-based Routing: Uses landmark-based distance information to support efficient routing.
- Pareto Optimization: Evaluates alternative routes with multiple objectives, such as travel time and cost.

The Pareto search uses bounded search techniques and is therefore an approximate, resource-limited approach rather than an exhaustive enumeration of every Pareto-optimal route.

 Resource Allocation
- Minimum-Cost Flow: Models resource distribution as a network optimization problem.
- Network Optimization: Evaluates feasible allocations while considering supply, demand, and transportation costs. 

 Mission Scheduling
- Greedy scheduling.
- Genetic Algorithm-based optimization.
- Local Search
-Hybrid optimization strategies.

These techniques help assign missions to spacecraft while considering operational constraints and mission priorities.

 Infrastructure Optimization

 Infrastructure selection is modeled as a budget-constrained optimization problem related to the 0/1 Knapsack Problem.
Implemented approaches include:
-Greedy selection
- Dynamic Programming
- Core-based optimization using problem reduction and variable fixing.
- Branch and Bound

 Dynamic Simulation and Re-planning

-The simulation supports dynamic events, including:
-Wormhole collapses.
-Route blockages.
-Spacecraft failures and destruction.
-Resource production decreases.
-Resource unavailability.
-Population changes.
-Emergency mission generation.
-New colony discoveries.

The system updates affected decisions and supports re-planning when the environment changes.


 5. System Architecture

The project follows a modular structure that separates the main responsibilities of the simulation.

Its main functional areas include:

Galaxy Model: Represents planets, routes, and connections.
Routing Engine: Performs route searches and evaluates alternative paths.
Scheduler: Assigns and schedules missions.
Resource Planner: Predicts shortages and handles resource allocation.
Infrastructure Planner: Selects infrastructure investments under budget constraints.
Simulation Engine: Processes missions, transfers, and dynamic events.
Statistics and Reporting: Collects performance measurements and simulation results.

This separation makes the system easier to maintain, test, and extend.

 6. Performance Evaluation

 The project includes a benchmark script (benchmark.py) used to evaluate the system through different experiments:
-Scalability: Tests system performance with different dataset sizes.
-Baseline Comparison: Compares the optimized system with a basic configuration.
-Routing: Compares Dijkstra and A* with ALT.
-Scheduling: Evaluates different scheduling algorithms.
-Infrastructure Selection: Tests different knapsack algorithms.
-Resource Allocation: Compares greedy allocation with min-cost flow.
-Dynamic Replanning: Evaluates incremental and full replanning strategies.

How to run:
python3 benchamrk.py

The benchmark generates JSON reports and, when Matplotlib is installed, PNG charts in the results/ directory.
The system supports experiments with datasets of different sizes and complexity.
Performance evaluation considers:

Metric                  | Description
Execution time          | Time required to execute the simulation
Peak Memory             | Peak Python-tracked memory during the simulation
Solution Quality        | Scored and outcomes producted by the simulation
Search-Spacr reduction  | Reduction achived through selected optimization techniques
Routing Performance     | Route queries, cache hits, and explored nodes
Scheduling Performance  | Candidate evaluations and scheduling time
Re-planning efficency   | Time required to process dynamic changes

| Dataset | Planets | Routes | Missions |
|---|---:|---:|---:|
| Tiny | 30 | 120 | 15 |
| Small | 100 | 500 | 50 |
| Medium | 1,000 | 10,000 | 500 |
| Large | 10,000 | 100,000 | 5,000 |
| Extreme | 100,000 | 1,000,000 | 50,000 |

Dataset configurations are used to evaluate how the system behaves as the simulated galaxy grows.
Benchmark results should be reported together with the dataset configuration and execution conditions to ensure meaningful comparisons.

 7. Testing

The project includes automated unit tests for important algorithmic components and simulation behavior.

The current test suite covers:

Minimum-Cost Flow compared with brute-force solutions on test instances.
Knapsack optimization feasibility and optimality.
Routing consistency between A* and Dijkstra.
ALT heuristic admissibility after graph changes.
Pareto route non-dominance.
Resource forecast invalidation.
Mission scheduling feasibility.
Dynamic events and re-planning behavior.
Run the core tests using:
python3 -m unittest discover -s . -p "test_core.py" -v


 8. Technologies

 -Programming Language: Python.
 -Development environment: Visual Studio Code.
 -Version control: Git.
 -Respository Hosting: GitHub.
 -Testing Framework: Python unittest.
 -Memory measurements: tracemalloc.

 9. Installation and Execution

 Requriements
 -Python 3.9 or newer.
 -No external Python packages are required for the basic simulation.

 Running the Simulation 
 Run the project from its root directory:
 python3 main.py
 Run with a specific dataset and random seed:
 python3 main.py --dataset small --seed 1

 Available Command-Line Arguments

 Argument       |  Description                                                 |  Default
 --dataset      | Selects the simulation dataset                               | small
 --seed         | Sets the random seed                                         | 1
 --time-budget  | Sets the scheduler optimization time budget in seconds       | 60.0
 --baseline     | Runs the baseline configuration algorithm                    | Disabled
 --scheduled    | Selects the scheduling algorithm                             | Configuration Default
 --json         | Saves the simulation report to a JSON file                   | Not specified

Examples
Run the optimized configuration:
python3 main.py --dataset medium --seed 1

Run the baseline configuration:
python3 main.py --dataset small --baseline

Select a scheduling strategy:
python3 main.py --dataset small --sched greedy_ls

Save the simulation report as JSON:
python3 main.py --dataset small --json results/report.json

The program prints the main simulation metrics, including civilization score, population survival, resource delivery, mission results, execution time, memory consumption, and optimization statistics.

 10. Limitations

Some optimization techniques use bounded search or heuristic strategies to control computational cost.

In particular:
Pareto route search is bounded and does not guarantee enumeration of every Pareto-optimal route.
The scheduler's time budget is a soft optimization budget for the initial scheduling phase, not a hard limit on total simulation execution time.
Performance measurements depend on dataset size, hardware, and execution conditions.
Results from heuristic methods may differ from globally optimal solutions.
These limitations are considered when interpreting experimental results.


 11. Future Improvements

Potential future improvements include:
Expanding the automated test suite.
Improving scalability for larger datasets.
Refining heuristic search strategies.
Extending benchmark comparisons.
Improving the accuracy of resource forecasting.
Evaluating optimization quality against exact solutions on larger test instances.

 12. Project goal 

 The goal of Chronos Nexus is to demonstrate how multiple algorithmic techniques can be integrated into a unified optimization system for a large, uncertain, and dynamically changing environment.
The project emphasizes algorithm design, data structures, theoretical complexity, practical implementation, and experimental performance evaluation.

